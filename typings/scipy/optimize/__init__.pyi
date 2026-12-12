from typing import Any, Callable, Literal
import numpy as np
from numpy.typing import NDArray

RealArray = NDArray[np.floating[Any] | np.integer[Any]]

def curve_fit(
    function: Callable[[RealArray, float, float, float], RealArray],
    xdata: RealArray, ydata: RealArray, *, p0: tuple[float, float, float],
    full_output: Literal[False],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

class OptimizeResult:
    x: NDArray[np.float64]
    fun: NDArray[np.float64]
    jac: NDArray[np.float64]
    cost: float
    status: int
    nfev: int
    success: bool

def nnls(
    A: RealArray, b: RealArray, *, maxiter: int,
) -> tuple[NDArray[np.float64], float]: ...

def least_squares(
    fun: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x0: NDArray[np.float64], *,
    jac: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    bounds: tuple[NDArray[np.float64], NDArray[np.float64]] | tuple[float, float],
    x_scale: str = ...,
    max_nfev: int, ftol: float, xtol: float, gtol: float,
) -> OptimizeResult: ...

def lsq_linear(
    A: RealArray, b: RealArray, *, bounds: tuple[float, float], method: str, tol: float,
) -> OptimizeResult: ...
