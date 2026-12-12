import numpy as np
from numpy.typing import NDArray

def svd(
    a: NDArray[np.float64], *, lapack_driver: str, check_finite: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]: ...
