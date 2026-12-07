from typing import Sequence
import numpy as np
from numpy.typing import NDArray

class Lasso:
    coef_: NDArray[np.floating | np.integer]
    alpha: float

    def __init__(
        self, *, alpha: float, positive: bool, fit_intercept: bool, max_iter: int,
        tol: float, selection: str, precompute: bool, warm_start: bool,
    ) -> None: ...
    def fit(self, X: object, y: object) -> Lasso: ...

class LassoCV:
    coef_: NDArray[np.floating | np.integer]
    alpha_: float

    def __init__(
        self, *, alphas: float | Sequence[float], cv: int, positive: bool,
        fit_intercept: bool, max_iter: int, tol: float, n_jobs: int, verbose: bool,
        selection: str, precompute: bool,
    ) -> None: ...
    def fit(self, X: object, y: object) -> LassoCV: ...
