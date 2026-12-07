"""Structural inputs and scratch outputs of shared modeling stages."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TypedDict

    from ._kernel_types import OptimizeResult, RealArray

    class TheoryGrid(TypedDict):
        theo_time: Sequence[float]
        theo_time_size: int

    class FitOptions(TheoryGrid):
        theo_delta: float
        opt_model_layers: int
        struc_init_method: str
        opt_method: str
        opt_max_nfev: int


class OptimizationSource(Protocol):
    @property
    def impedance(self) -> RealArray | None: ...
    @property
    def int_cau_cap(self) -> RealArray: ...
    @property
    def int_cau_res(self) -> RealArray: ...
    @property
    def label(self) -> str: ...
    @property
    def log_time(self) -> RealArray | None: ...
    @property
    def log_time_pad(self) -> RealArray | None: ...
    @property
    def lower_fit_limit(self) -> float | None: ...
    @property
    def opt_use_extrapolate(self) -> bool: ...
    @property
    def time(self) -> RealArray | None: ...
    @property
    def time_spec(self) -> RealArray | None: ...


class IdentificationInput(NamedTuple):
    """Borrowed arrays that supply the trace, Cauer ladder, and spectrum for refinement."""

    label: str
    time: RealArray
    log_time: RealArray
    impedance: RealArray
    int_cau_res: RealArray
    int_cau_cap: RealArray
    log_time_pad: RealArray
    time_spec: RealArray
    lower_fit_limit: float | None
    opt_use_extrapolate: bool = False
    native_response_axis: RealArray | None = None
    step_offset: float = 0.0


class TheorySource(Protocol):
    @property
    def label(self) -> str: ...
    @property
    def theo_resistances(self) -> list[float] | None: ...
    @property
    def theo_capacitances(self) -> list[float] | None: ...
    @property
    def theo_delta(self) -> float: ...


class TheoryOutput(Protocol):
    theo_diff_struc: RealArray
    theo_imp_deriv: RealArray
    theo_impedance: RealArray
    theo_int_cau_cap: RealArray
    theo_int_cau_res: RealArray
    theo_log_time: RealArray
    theo_time_const: RealArray


class OptimizationOutput(TheoryOutput, Protocol):
    back_imp: RealArray
    back_imp_deriv: RealArray
    cau_cap_opt: RealArray
    cau_res_opt: RealArray
    fin_cap: RealArray
    fin_cap_diff: RealArray
    fin_res: RealArray
    fin_res_diff: RealArray
    init_opt_imp_cap: RealArray
    init_opt_imp_cap_diff: RealArray
    init_opt_imp_res: RealArray
    init_opt_imp_res_diff: RealArray
    init_opt_struc_cap: RealArray
    init_opt_struc_res: RealArray
    init_theo_imp_deriv: RealArray
    init_theo_impedance: RealArray
    init_theo_time_const: RealArray
    opt_imp: RealArray
    opt_log_time: RealArray
    optimization_result: OptimizeResult

class PredictionSource(Protocol):
    @property
    def reference_time(self) -> RealArray: ...
    @property
    def reference_impulse_response(self) -> RealArray: ...
    @property
    def power_t(self) -> RealArray: ...
    @property
    def power_function(self) -> RealArray: ...


class PredictionOutput(Protocol):
    impulse_response_int: RealArray
    lin_time: RealArray
    lin_time_pos: RealArray
    power_function: RealArray
    power_function_int: RealArray
    power_t: RealArray
    predicted_temperature: RealArray
    reference_impulse_response: RealArray
    reference_time: RealArray
