"""Front-end helpers that wire user parameters into PyRth evaluations.

This module exposes the high-level entrypoints (standard, optimization,
bootstrap, etc.) that users invoke from scripts or the CLI.  Each helper
instantiates a ``StructureFunction``, drives the configured pipeline, and
delegates exporting to ``IOManager`` so callers see a simple façade.
"""

import logging
from typing import ClassVar, Dict, Mapping, TYPE_CHECKING, cast
from itertools import pairwise, zip_longest
from operator import index as integer_index

import numpy as np
import scipy.interpolate as ipl
import scipy.optimize as spo
from scipy.signal import fftconvolve

from .utils.perf_monitor import PerformanceMonitor

from . import transient_defaults as dbase

from .exporter.transient_io_manager import IOManager

from ._estimator_strategies import (
    DEFAULT_ESTIMATORS, available_response, bootstrap_comparison, completed_response, optimization_estimator, resolve_estimator,
    validate_optimization_input,
)
from ._execution import Execution
from ._public_workflows import (
    BACKWARD_IMPEDANCE, BOOTSTRAP, COMPARISON, OPTIMIZATION, OPTIMIZATION_FROM_MODEL, PREDICTION,
    PREDICTION_FROM_MODEL, STANDARD, SWEEP, THEORY, linearize_completed_response,
)
from ._workflows import run_cauer_conversion, run_deconvolution
from .transient_core import StructureFunction

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import SupportsIndex

    from ._estimator_strategies import EstimatorStrategy, ProjectComparison
    from ._kernel_types import RealArray, optu, trop, utl
    from ._workflows import SpectrumStage
else:
    from .utils import transient_utils as utl
    from .utils import optimizer_utils as optu
    from . import transient_optimizer as trop

logger = logging.getLogger("PyRthLogger")


def _reserve_reused_label(
    module: StructureFunction, modules: Mapping[str, StructureFunction], counters: dict[str, int],
) -> None:
    """Keep results from completed models clear of subsequent legacy registrations."""
    module._preserve_registration = True
    label = module.label
    if label not in modules and label not in counters:
        return
    suffix = max(1, counters.get(label, 0))
    candidate = f"{label}_{suffix}"
    while candidate in modules or candidate in counters:
        suffix += 1
        candidate = f"{label}_{suffix}"
    suffix += 1
    while f"{label}_{suffix}" in modules:
        suffix += 1
    counters[label] = suffix
    logger.warning("Module label '%s' already exists. Renamed to '%s'.", label, candidate)
    module.label = candidate


def _reuse_workspace(
    parameters: Mapping[str, object], source: StructureFunction,
    workflow_keys: tuple[str, ...], overrides: Mapping[str, object],
) -> StructureFunction:
    import gmpy2 as gp

    keys = (*dbase.std_output_defaults, "label", "output_dir", *workflow_keys)
    options = {key: parameters[key] for key in keys if key in parameters}
    options.update(overrides)
    options["precision"] = source.precision
    context = gp.get_context()
    precision = context.precision
    try:
        output = StructureFunction(options)
        output.selected_deconv_mode = source.selected_deconv_mode
        output.selected_derivative_method = source.selected_derivative_method
        output.ridge_penalty = source.ridge_penalty
        output.ridge_observability_weighted = source.ridge_observability_weighted
        output.step_selection = source.step_selection
        output.step_fit_choice = source.step_fit_choice
        output.taper_radius_ratio = source.taper_radius_ratio
        return output
    finally:
        context.precision = precision


def _bootstrap_structure_intervals(grid, resistances, capacitances):
    # type: (RealArray, list[RealArray], list[RealArray]) -> tuple[RealArray, RealArray, RealArray]
    """Summarize replicate curves with bounded interpolation workspace."""
    first_res = np.array([curve[0] for curve in resistances])
    last_res = np.array([curve[-1] for curve in resistances])
    interp_start = np.searchsorted(grid, first_res)
    plateau_start = np.searchsorted(grid, last_res, side="right")
    interp_start[np.isnan(last_res)] = grid.size
    active_start = np.minimum(interp_start, plateau_start)

    interpolators = [
        ipl.interp1d(resistance, capacitance)
        for resistance, capacitance in zip(resistances, capacitances)
    ]

    median = np.empty(grid.size)
    lower = np.empty(grid.size)
    upper = np.empty(grid.size)
    block_size = 512

    for start in range(0, grid.size, block_size):
        stop = min(start + block_size, grid.size)
        points = grid[start:stop]
        samples = np.empty((len(interpolators), points.size))
        starts = np.clip(interp_start - start, 0, points.size)
        plateaus = np.clip(plateau_start - start, 0, points.size)
        for index, interpolate in enumerate(interpolators):
            left, right = starts[index], plateaus[index]
            if left < right:
                samples[index, left:right] = interpolate(points[left:right])
            samples[index, right:] = capacitances[index][-1]

        # Reduce intervals with the same contributing replicates. Real NaNs
        # still propagate, and even-sized medians still use NumPy's median.
        joins = active_start[(active_start > start) & (active_start < stop)]
        boundaries = np.r_[0, np.unique(joins) - start, points.size]
        for left, right in pairwise(boundaries):
            values = samples[active_start <= start + left, left:right]
            output = slice(start + left, start + right)
            median[output] = np.median(values, axis=0)
            lower[output], upper[output] = np.percentile(values, [10, 90], axis=0)

    return median, lower, upper


class Evaluation:
    """Analyze thermal steps and save related results together.

    Start with one call to ``standard_module``. Keep its return value to
    inspect the fitted network. Call ``save_as_csv`` or ``save_figures``
    on this evaluation to export results. Settings persist between calls.
    """

    _estimators: ClassVar[Mapping[str, "EstimatorStrategy"]] = DEFAULT_ESTIMATORS
    _profile_bootstrap_ridge_level: bool = False

    def __init__(self):
        # type: () -> None
        """
        Initialize an Evaluation instance with default parameters.

        This class manages the evaluation of thermal transient data through
        different processing modules. It maintains a collection of modules
        and their results, and handles saving data to CSV and figures to files.

        The instance is created with default parameters that can be overridden
        when calling individual evaluation methods.
        """
        self.parameters: dict[str, object] = {**dbase.std_eval_defaults, **dbase.std_output_defaults}
        self.modules: Dict[str, StructureFunction] = {}
        self.module_counters: dict[str, int] = {}
        self.set_length = 0
        self.io_manager = IOManager(self.modules)
        self.stored_early_zth: float | None = None

        utl.numba_preloader()
        logger.info("Evaluation initialized with standard defaults and IO manager ready.")

    def save_as_csv(self):
        # type: () -> None
        """
        Export all evaluation results to CSV files.

        For each module stored in this Evaluation instance, saves all relevant
        data arrays (impedance, structure functions, time spectra, etc.) to
        separate CSV files in the configured output directories.
        """
        self.io_manager.export_csv()

    def save_figures(self):
        # type: () -> None
        """
        Generate and save figures for all evaluation results.

        Creates visualizations of the data for each module stored in this
        Evaluation instance. Generates plots for impedance curves, structure
        functions, time constant spectra, etc., based on the output configuration.
        """
        self.io_manager.export_figures()

    def save_all(self):
        # type: () -> None
        """
        Save both CSV data files and figures for all evaluation results.

        Convenience method that calls both save_as_csv() and save_figures().
        """
        self.save_as_csv()
        self.save_figures()

    def _add_module_to_eval_dict(self, module : StructureFunction):
        # type: (...) -> None
        """
        Add a module to the internal storage dictionary with proper labeling.

        If a module with the same label already exists, appends a counter to
        the label to ensure uniqueness.

        Parameters
        ----------
        module : StructureFunction
            The module to add to the internal storage
        """
        original_label = module.label

        counter = self.module_counters.get(module.label, 0)
        if counter > 0:
            module.label = f"{module.label}_{counter}"

        existing = self.modules.get(module.label)
        if existing is not None and getattr(existing, "_preserve_registration", False):
            while module.label in self.modules:
                counter += 1
                module.label = f"{original_label}_{counter}"
            self.module_counters[original_label] = counter + 1

        self.module_counters[module.label] = counter + 1

        # Log a warning if the label changed
        if module.label != original_label:
            logger.warning(
                f"Module label '{original_label}' already exists. Renamed to '{module.label}'."
            )

        self.modules[module.label] = module
        logger.debug(
            "Registered module '%s' (instance #%s)", module.label, self.module_counters[module.label]
        )

    def standard_module(self, parameters):
        # type: (dict[str, object]) -> StructureFunction
        """
        Fit one thermal step and return its equivalent network.

        Parameters
        ----------
        parameters : dict
            For a supplied impedance, set ``input_mode="impedance"`` and give
            ``data`` with columns for elapsed seconds and impedance in K/W.
            Use positive, increasing times. Choose a distinct ``label`` for
            each run in the same evaluation.

        Returns
        -------
        StructureFunction
            With the standard settings, ``predict_step(times)`` gives the
            fitted impedance and its slope against natural log time.
            Read ``int_cau_res`` and ``int_cau_cap`` together for the
            cumulative structure function. A run with ``only_make_z=True``
            stops after preparing the input.
        """

        if not isinstance(parameters, dict):
            raise TypeError("Parameters must be provided as a dictionary.")

        self.parameters = dbase.validate_and_merge_defaults(parameters, self.parameters)

        module = self._standard_module()
        self._add_module_to_eval_dict(module)

        return module

    def _init_perf_monitor(self, module):
        # type: (StructureFunction) -> None
        """Attach an optional performance monitor and configure output flags."""
        enabled = getattr(module, "perf_eval", False)
        module.perf_monitor = PerformanceMonitor(enabled)
        if enabled:
            module.save_perf = True
            module.look_at_perf = True
            module.data_handlers.add("perf")

    def _standard_module(self):
        # type: () -> StructureFunction

        module: StructureFunction = StructureFunction(self.parameters)
        module._profile_bootstrap_ridge_level = self._profile_bootstrap_ridge_level
        self._init_perf_monitor(module)

        if not hasattr(module, "label"):
            raise AttributeError(
                "Module is missing 'label' attribute. It is used to identify the results in CSV and image output."
            )
        if not hasattr(module, "input_mode"):
            raise AttributeError(
                "Module is missing 'input_mode' attribute. It is used for converting input data to the correct thermal impedance."
            )

        logger.info(
            "Starting standard evaluation for '%s' (deconv_mode=%s, calc_struc=%s)",
            module.label,
            getattr(module, "deconv_mode", "unknown"),
            getattr(module, "calc_struc", False),
        )

        if module.normalize_impedance_to_previous:
            if self.stored_early_zth is not None:
                module.stored_early_zth = self.stored_early_zth
                logger.debug(
                    "Normalizing impedance for '%s' using stored early-Zth reference",
                    module.label,
                )
            else:
                logger.info(
                    "Normalization requested for '%s' but no baseline stored; "
                    "capturing this run as the future reference.",
                    module.label,
                )

        result = Execution.run(STANDARD, module, run_deconvolution, run_cauer_conversion)

        if module.normalize_impedance_to_previous and self.stored_early_zth is None:
            self.stored_early_zth = utl.get_early_zth(module)
            logger.debug(
                "Captured early-Zth reference from '%s' for future normalization",
                module.label,
            )

        if not module.only_make_z and (
            module.save_back_impedance or module.save_back_derivative
            or module.look_at_backwards_imp_deriv or module.look_at_backwards_impedance
        ):
            inverse_module = trop.TransientOptimizer()
            logger.debug("Generating backward impedance for '%s'", module.label)
            if TYPE_CHECKING:
                result = cast(SpectrumStage, result)
            Execution.run(BACKWARD_IMPEDANCE, module, result, inverse_module)

        logger.info("Finished standard evaluation for '%s'", module.label)
        return module

    def standard_module_set(self, parameters):
        # type: (dict[str, object]) -> list[StructureFunction]
        """Fit several variants of one analysis and return the results in order.

        Supply a base ``label``, an ``evaluation_type`` and a list of setting
        names in ``iterable_keywords``. Give each named setting a list of
        values of the same length. PyRth takes the first value of every
        list for the first fit, the second value for the next fit and so on.

        For example, to compare two penalties, add
        ``evaluation_type="standard"``, ``iterable_keywords=["ridge_penalty"]``
        and ``ridge_penalty=[0.002, 0.006]`` to a labelled step's settings.
        """

        if not isinstance(parameters, dict):
            raise TypeError("Parameters must be provided as a dictionary.")

        if "iterable_keywords" not in parameters:
            raise ValueError(
                "iterable_keywords must be provided in parameters. It is used to determine the keywords to iterate over."
            )

        if "evaluation_type" not in parameters:
            raise ValueError(
                "evaluation_type must be provided in parameters. It must be either 'standard' or 'optimization'. It is used to determine the type of evaluation to perform."
            )

        if "label" not in parameters:
            raise ValueError(
                "label must be provided in parameters. It is used as the base label for each module."
            )

        self.parameters = dbase.validate_and_merge_defaults(parameters, self.parameters)

        modules = self._standard_module_set()

        for module in modules:
            self._add_module_to_eval_dict(module)

        return modules

    def _standard_module_set(self):
        # type: () -> list[StructureFunction]
        keywords = cast("Sequence[str]", self.parameters.pop("iterable_keywords"))
        evaluation_type = self.parameters.get("evaluation_type")
        base_label = self.parameters.get("label")
        # A plain name is fixed for the sweep. Bind the live Evaluation hook
        # in each row, and leave invalid-name errors until the first row.
        strategy = resolve_estimator(self._estimators, evaluation_type) if type(evaluation_type) is str else None
        bind_estimator = strategy.bind if strategy is not None else None

        def reset() -> None:
            self.set_length = 0

        def bind_row(options: dict[str, object], index: int, variation_count: int) -> "Callable[[], StructureFunction]":
            self.parameters = dbase.validate_and_merge_defaults(options, self.parameters)
            logger.debug(
                "Building variant %d/%d with label '%s'",
                index + 1, variation_count, options["label"],
            )
            if bind_estimator is not None:
                return bind_estimator(self)
            if type(evaluation_type) is not str:
                strategy = resolve_estimator(self._estimators, evaluation_type)
                if strategy is not None:
                    return strategy.bind(self)
            if resolve_estimator(self._estimators, evaluation_type, bootstrap=True) is not None:
                return self._bootstrap_module
            raise ValueError(
                "Invalid evaluation_type. Choose either 'standard', 'optimization', or 'bootstrap_standard' or 'bootstrap_optimization'."
            )

        def row_done() -> None:
            self.set_length += 1

        modules = Execution.run(
            SWEEP, keywords, evaluation_type, base_label, lambda: self.parameters, reset, bind_row, row_done,
        )
        logger.info(
            "Completed module set '%s'; generated %d module(s)", base_label, self.set_length
        )
        return modules

    def bootstrap_module(self, parameters: Dict):  # type: ignore[type-arg]
        # type: (...) -> StructureFunction
        """Repeat a fit with simulated noise to see how its results vary.

        Use ``bootstrap_mode="from_data"`` for a measurement or
        ``"from_theo"`` for a known reference. Choose
        ``evaluation_type="bootstrap_standard"`` or
        ``"bootstrap_optimization"`` and set ``repetitions`` to a positive
        integer. Keep ``calc_struc=True``. The returned percentiles describe
        the noise model used to generate those repetitions.
        """

        self.parameters = dbase.validate_and_merge_defaults(parameters, self.parameters)
        module = self._bootstrap_module()
        self._add_module_to_eval_dict(module)
        return module

    def _bootstrap_module(self):
        # type: () -> StructureFunction

        mode = self.parameters.pop("bootstrap_mode", "from_data")
        if mode not in ["from_theo", "from_data"]:
            raise ValueError(
                f"Invalid mode '{mode}' for bootstrap evaluation. Valid options are: ['from_theo', 'from_data']"
            )
        repetitions = integer_index(cast("SupportsIndex", self.parameters["repetitions"]))
        if repetitions < 1:
            raise ValueError("repetitions must be a positive integer.")
        logger.info(
            "Starting bootstrap evaluation (%s) for '%s' with %d repetitions",
            mode, self.parameters.get("label", "no_label"), repetitions,
        )
        if not self.parameters["calc_struc"]:
            raise ValueError(
                "Structure function calculation must be enabled for bootstrapping."
            )
        strategy = resolve_estimator(self._estimators, self.parameters["evaluation_type"], bootstrap=True)
        if strategy is None:
            raise ValueError(
                f"Invalid evaluation_type specified {self.parameters['evaluation_type']}. Must be 'bootstrap_standard' or 'bootstrap_optimization'."
            )

        evaluate = strategy.bind(self)

        def evaluate_replica(profile_ridge_level: bool) -> StructureFunction:
            previous = self._profile_bootstrap_ridge_level
            self._profile_bootstrap_ridge_level = profile_ridge_level
            try:
                return evaluate()
            finally:
                self._profile_bootstrap_ridge_level = previous

        return Execution.run(
            BOOTSTRAP, repetitions, lambda: self.parameters, evaluate, evaluate_replica, strategy.replica,
            None if mode == "from_theo" else strategy.measured_bootstrap(self),
            lambda: self.theoretical_module(self.parameters), _bootstrap_structure_intervals,
        )

    def optimization_module(self, parameters: dict):  # type: ignore[type-arg]
        # type: (...) -> StructureFunction
        """Fit the resistance and heat capacity of successive thermal sections.

        Set ``identification_type`` to choose the initial fit. To start
        from a completed identification, pass it as ``model``. The new
        result has its own label. Inspect ``optimization_result.success``
        and ``optimization_result.message`` before interpreting the sections.
        """

        if not isinstance(parameters, dict):
            raise TypeError("Parameters must be provided as a dictionary.")

        if "model" in parameters:
            options = dict(parameters)
            model = options.pop("model")
            if not isinstance(model, StructureFunction):
                raise TypeError("model must be a completed StructureFunction.")
            kind = options.get("identification_type", "standard")
            strategy, project = optimization_estimator(self._estimators, kind)
            identification = project(model)
            validate_optimization_input(identification)
            response = available_response(model, strategy.response)
            self.parameters = dbase.validate_and_merge_defaults(options, self.parameters)
            output = _reuse_workspace(
                self.parameters, model,
                ("opt_method", "opt_max_nfev", "struc_init_method", "opt_model_layers",
                 "theo_time", "theo_time_size", "theo_delta"),
                {
                    "evaluation_type": "optimization",
                    "identification_type": kind,
                    "lower_fit_limit": options.get("lower_fit_limit", identification.lower_fit_limit),
                    "opt_use_extrapolate": options.get("opt_use_extrapolate", identification.opt_use_extrapolate),
                },
            )
            module = Execution.run(OPTIMIZATION_FROM_MODEL, output, identification, response, lambda: self.parameters)
            _reserve_reused_label(module, self.modules, self.module_counters)
        else:
            self.parameters = dbase.validate_and_merge_defaults(parameters, self.parameters)
            module = self._optimization_module()

        self._add_module_to_eval_dict(module)

        return module

    def _optimization_module(self):
        # type: () -> StructureFunction

        strategy, project = optimization_estimator(self._estimators, self.parameters.get("identification_type", "standard"))
        project_response = None if strategy is DEFAULT_ESTIMATORS["standard"] else strategy.response
        return Execution.run(OPTIMIZATION, strategy.bind(self), project, project_response, lambda: self.parameters)

    def theoretical_module(self, parameters: dict):  # type: ignore[type-arg]
        # type: (...) -> StructureFunction
        """Calculate a thermal step from known uniform sections in series.

        In the settings dictionary, give one total resistance in K/W and
        one heat capacity in J/K per section. List the sections in order
        from the heat source toward the sink. Each section represents a
        path with storage distributed along its length.

        Examples
        --------
        The first section adds 0.5 K/W. The second adds 1.5 K/W. Read
        the modelled impedance at the times returned by the calculation.

        >>> import numpy as np
        >>> from PyRth import Evaluation
        >>> reference = Evaluation().theoretical_module({
        ...     "theo_resistances": [0.5, 1.5],
        ...     "theo_capacitances": [0.01, 0.5],
        ...     "theo_time": [1e-6, 30.0],
        ...     "theo_time_size": 1000,
        ... })
        >>> seconds = np.exp(reference.theo_log_time)
        >>> impedance = reference.theo_impedance
        """

        if not isinstance(parameters, dict):
            raise TypeError("Parameters must be provided as a dictionary.")

        self.parameters = dbase.validate_and_merge_defaults(parameters, self.parameters)
        return self._theoretical_module()

    def _theoretical_module(self):
        # type: () -> StructureFunction

        saved_parameters = self.parameters.copy()
        if "theo_inverse_specs" in self.parameters and self.parameters["theo_inverse_specs"] is not None:
            logger.debug("Using theoretical inverse specs")
            inverse_specs = self.parameters.pop("theo_inverse_specs")
            self.parameters = dbase.validate_and_merge_defaults(
                cast(Mapping[str, object], inverse_specs), self.parameters
            )

        for key in {"theo_resistances", "theo_capacitances"}:
            if key not in self.parameters or self.parameters[key] is None:
                raise ValueError(f"{key} must be provided in the parameters.")

        module = StructureFunction(self.parameters)
        self._init_perf_monitor(module)
        Execution.run(THEORY, module, module, lambda: self.parameters)
        module.data_handlers.add("theo_structure")
        module.data_handlers.add("theo")
        self._add_module_to_eval_dict(module)
        self.parameters = saved_parameters
        logger.info("Finished theoretical module '%s'", module.label)
        return module

    def comparison_module(self, parameters: dict):  # type: ignore[type-arg]
        # type: (...) -> StructureFunction
        """Compare a sequence of fits with the same known reference.

        Supply the reference section values used by ``theoretical_module``
        and the settings to vary as in ``standard_module_set``. Choose
        ``evaluation_type`` for the fits being tested. The comparison
        reports errors in the structure, spectrum and total resistance.
        """

        if not isinstance(parameters, dict):
            raise TypeError("Parameters must be provided as a dictionary.")

        self.parameters = dbase.validate_and_merge_defaults(parameters, self.parameters)
        evaluation_type = self.parameters["evaluation_type"]
        strategy = resolve_estimator(self._estimators, evaluation_type)
        bootstrap = strategy is None
        project: ProjectComparison
        if strategy is None:
            if resolve_estimator(self._estimators, evaluation_type, bootstrap=True) is None:
                raise ValueError(
                    "evaluation_type must be either 'standard', 'optimization', 'bootstrap_standard', or 'bootstrap_optimization'."
                )
            project = bootstrap_comparison
        else:
            project = strategy.comparison
        results = StructureFunction(self.parameters)
        self._init_perf_monitor(results)
        results.mod_key_display_name = "_".join(cast("Sequence[str]", parameters["iterable_keywords"]))
        iterators = [
            utl.get_iterator(self.parameters.get(keyword, []))
            for keyword in cast("Sequence[str]", parameters["iterable_keywords"])
        ]
        results.mod_value_list = list(iterators[0])
        logger.info(
            "Starting comparison (%s) across %d variation(s) of %s",
            self.parameters["evaluation_type"], len(results.mod_value_list), results.mod_key_display_name,
        )

        results = Execution.run(
            COMPARISON, results, bootstrap, project, lambda: self.parameters,
            lambda: self._theoretical_module(), lambda: self._standard_module_set(),
            lambda module: self._add_module_to_eval_dict(module), lambda: self.set_length,
        )
        results.data_handlers.add("comparison")
        self._add_module_to_eval_dict(results)
        logger.info("Completed comparison across %d module(s)", self.set_length)
        return results

    def temperature_prediction_module(self, parameters):
        # type: (Mapping[str, object]) -> StructureFunction
        """Predict temperature change for a power history.

        Supply ``power_data`` with columns for elapsed seconds and power in
        watts. Pass a completed fit as ``model`` to reuse its response.
        PyRth uses the optimized or theoretical response when available.
        Set ``evaluation_type="standard"`` to use the original identified
        response of an optimized model. Each call registers a separate
        prediction and reads the current response from the supplied model.
        """

        if parameters.get("power_data") is None:
            raise ValueError("power_data must be provided in parameters.")

        if "model" in parameters:
            options = dict(parameters)
            source = options.pop("model")
            if not isinstance(source, StructureFunction):
                raise TypeError("model must be a completed StructureFunction.")
            evaluation_type, response = completed_response(source, self._estimators, options)
            linear_response = linearize_completed_response(response)
            self.parameters = dbase.validate_and_merge_defaults(options, self.parameters)
            output = _reuse_workspace(
                self.parameters, source, ("lin_sampling_period",), {"evaluation_type": evaluation_type},
            )
            output.power_data = cast("RealArray", self.parameters["power_data"])
            model = Execution.run(
                PREDICTION_FROM_MODEL, output, linear_response, evaluation_type, lambda: self.parameters, fftconvolve,
            )
            _reserve_reused_label(model, self.modules, self.module_counters)
        else:
            self.parameters = dbase.validate_and_merge_defaults(parameters, self.parameters)
            evaluation_type = self.parameters["evaluation_type"]
            strategy = resolve_estimator(self._estimators, evaluation_type)
            if strategy is None:
                raise ValueError("evaluation_type must be 'standard' or 'optimization'.")

            model = Execution.run(
                PREDICTION, strategy.bind(self), strategy.response, evaluation_type, lambda: self.parameters, fftconvolve,
            )
        model.data_handlers.add("prediction")
        self._add_module_to_eval_dict(model)
        logger.info(
            "Temperature prediction complete for '%s' (%d samples)",
            model.label,
            len(model.predicted_temperature),
        )
        return model
