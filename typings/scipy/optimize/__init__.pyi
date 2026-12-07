from typing import Any, Callable, Literal
import numpy as np
from numpy.typing import NDArray

RealArray = NDArray[np.floating[Any] | np.integer[Any]]

def curve_fit(
    function: Callable[[RealArray, float, float, float], RealArray],
    xdata: RealArray, ydata: RealArray, *, p0: tuple[float, float, float],
    full_output: Literal[False],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
