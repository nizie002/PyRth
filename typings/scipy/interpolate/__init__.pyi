from typing import Any
import numpy as np
from numpy.typing import NDArray

RealArray = NDArray[np.floating[Any] | np.integer[Any]]

class interp1d:
    def __init__(self, x: RealArray, y: RealArray) -> None: ...
    def __call__(self, x: RealArray) -> RealArray: ...
