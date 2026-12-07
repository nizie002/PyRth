"""Static contracts for unchanged numerical helpers used by the typed core.

These declarations describe only the operations their Python callers use.
Runtime calls still resolve against the original modules and dispatchers.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any
    import numpy as np
    from numpy.typing import NDArray
    from gmpy2 import mpfr

    RealArray = NDArray[np.floating[Any] | np.integer[Any]]
    ComplexArray = NDArray[np.complexfloating[Any, Any]]
    ArrayPair = tuple[RealArray, RealArray]
    MPFRPair = tuple[list[mpfr], list[mpfr]]

    class _Utilities:
        def timer_decorator[F](self, function: F) -> F: ...
        def numba_preloader(self) -> None: ...
        def get_early_zth(self, module: object) -> float: ...
        def get_iterator(self, value: object) -> Iterator[object]: ...
        def first_nonzero_index(self, array: RealArray) -> int: ...
        def volt_to_temp(self, vlt: RealArray | None, calib: RealArray | None, kfac_fit_deg: int) -> RealArray: ...
        def volt_to_temp_t3ster(
            self, dig: RealArray, lsb: float, uref: float, kfac: RealArray,
            span: tuple[float | np.floating[Any], float | np.floating[Any]] = ...,
        ) -> ArrayPair: ...
        def tmp_to_z(
            self, tmp: RealArray | None, t_zero: float | np.floating[Any], power_step: float,
            optical_power: float, power_scale_factor: float, is_heating: bool = ...,
        ) -> RealArray: ...
        def extrapolate_temperature(
            self, time_raw: RealArray | None, temp_raw: RealArray | None,
            lower_fit_index: np.intp, upper_fit_index: np.intp,
        ) -> tuple[RealArray, RealArray, RealArray, float]: ...
        def weight_z(self, x: RealArray) -> RealArray: ...
        def time_const_to_imp(self, log_time: RealArray, time_const: RealArray) -> ArrayPair: ...
        def generalized_gaussian(self, x: RealArray, a: float, sigma: float, mu: float) -> RealArray: ...

    class _MPFRConversions:
        def build_mpfr_foster_impedance(
            self, resistance: RealArray | None, capacitance: RealArray | None,
        ) -> tuple[list[mpfr], list[mpfr], list[mpfr], list[mpfr]]: ...
        def lift_foster_elements(self, resistance: RealArray | None, capacitance: RealArray | None) -> MPFRPair: ...
        def boor_golub_cauer(self, resistance: list[mpfr], capacitance: list[mpfr] | None) -> ArrayPair: ...
        def poly_long_division_to_cauer(
            self, numerator: list[mpfr] | None, denominator: list[mpfr] | None,
        ) -> ArrayPair: ...
        def normalize_rational_polynomials(
            self, numerator: list[mpfr] | None, denominator: list[mpfr] | None,
        ) -> MPFRPair: ...
        def generate_markov_params(self, numerator: list[mpfr], denominator: list[mpfr]) -> list[mpfr]: ...
        def khatwani_method(self, count: int, parameters: list[mpfr]) -> MPFRPair: ...
        def sobhy_method(
            self, count: int, numerator: list[mpfr], denominator: list[mpfr],
        ) -> MPFRPair: ...
        def conti_frac_convers(self, count: int, large_h: list[mpfr], small_h: list[mpfr]) -> ArrayPair: ...

    class _Filters:
        def give_current_filter(
            self, name: str, frequency: RealArray, filter_range: float, filter_parameter: float,
        ) -> RealArray: ...

    class _Engine:
        def solve_bayesian(self, domain: RealArray, observed: RealArray, steps: int, solver: str) -> NDArray[np.float64]: ...
        def lanczos_inner(
            self, capacitance: RealArray | None, resistance: RealArray | None,
        ) -> tuple[list[float], list[float]]: ...

        def rc_line_response(
            self, log_time: RealArray, resistance: RealArray, capacity: RealArray, *, jacobian: bool = ...,
        ) -> tuple[RealArray, RealArray, RealArray]: ...

    utl: _Utilities
    mpu: _MPFRConversions
    flt: _Filters
    eng: _Engine

    class OptimizeResult:
        success: bool
        message: str

    class DirectOptimizeResult(OptimizeResult):
        resistance: RealArray
        capacity: RealArray

    class TransientOptimizer:
        def __init__(self, parameters: object = ...) -> None: ...
        def time_const_to_imp(self, log_time: RealArray, spectrum: RealArray) -> ArrayPair: ...
        def struc_params_to_func(
            self, count: int, resistances: list[float] | RealArray | None,
            capacitances: list[float] | RealArray | None,
        ) -> ArrayPair: ...
        def struc_to_time_const(
            self, log_time: RealArray, delta: float, resistances: list[float] | RealArray | None,
            capacitances: list[float] | RealArray | None,
        ) -> RealArray: ...
        def optimize_theo_struc(
            self, resistance: RealArray, capacitance: RealArray, count: int,
        ) -> tuple[tuple[RealArray, RealArray, RealArray, RealArray], OptimizeResult]: ...
        def struc_x_sample(self, resistance: RealArray, capacitance: RealArray, count: int) -> ArrayPair: ...
        results_obj: list[float]
        def sort_and_lim_diff(self, array: RealArray) -> RealArray: ...
        def optimize_to_imp(
            self, resistance: RealArray, capacitance: RealArray, log_time: RealArray,
            impedance: RealArray, measurement_log_time: RealArray, delta: float, method: str,
            *, opt_max_nfev: int = ...,
        ) -> tuple[RealArray, RealArray, OptimizeResult]: ...

    class _Optimization:
        TransientOptimizer: type[TransientOptimizer]

    class _Metrics:
        def weighted_diff(self, x: RealArray, y_1: RealArray, y_2: RealArray) -> float: ...
        def l2_norm_time_const(
            self, theo_x: RealArray, theo_y: RealArray, compare_x: RealArray, compare_y: RealArray,
            sum_given: bool = ...,
        ) -> float: ...
        def norm_structure(
            self, theo_x: RealArray, theo_y: RealArray, compare_x: RealArray, compare_y: RealArray,
        ) -> float: ...

    trop: _Optimization
    optu: _Metrics
