from typing import Any
import numpy as np
from numpy.typing import NDArray

RealArray = NDArray[np.floating[Any] | np.integer[Any]]

def fftconvolve(in1: RealArray, in2: RealArray, mode: str = ...) -> RealArray: ...
