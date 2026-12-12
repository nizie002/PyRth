"""Start here for direct identification from a supplied impedance step.

The solvers work on arrays. This module owns method selection. The workflow
decides whether a fitted ladder or a Foster conversion supplies the structure.
"""

from dataclasses import dataclass

import numpy as np

from .adaptive_foster import fit_adaptive_foster
from .bounded_refit import bounded_refit
from .compact_foster import compact_fit
from . import Array
from .direct_cauer import fit_generalized_cauer, fit_smooth_cauer
from .network import IdentifiedNetwork
from .response import FosterFit
from .ridge import StepSelection, ridge_fit, select_ridge_penalty


# A network solver can return either a fitted ladder or free Foster poles.
NETWORK_SOLVERS = {
    "adaptive_foster": fit_adaptive_foster,
    "smooth_cauer": fit_smooth_cauer,
    "generalized_cauer": fit_generalized_cauer,
}
MOVABLE_SPECTRA = frozenset({"bounded_refit", "compact_foster", *NETWORK_SOLVERS})
DIRECT_METHODS = MOVABLE_SPECTRA | {"ridge"}


@dataclass(frozen=True, slots=True)
class DirectFit:
    spectrum: FosterFit
    network: IdentifiedNetwork | None = None
    selection: StepSelection | None = None


def fit_direct(
    method: str, time: Array, log_time: Array, impedance: Array, *,
    penalty: float | None, weighted: bool, profile_level: bool, compact_order: int,
) -> DirectFit:
    """Preserve native times and levels, even if the beginning was masked."""
    if method in NETWORK_SOLVERS:
        network = NETWORK_SOLVERS[method](time, impedance)
        spectrum = FosterFit(np.log(network.tau), network.mass,
                             evaluations=network.evaluations, converged=network.converged)
        return DirectFit(spectrum, network=network)
    if method == "compact_foster":
        return DirectFit(compact_fit(log_time, impedance, compact_order))
    if method not in ("ridge", "bounded_refit"):
        raise ValueError(f"Unknown direct step method {method!r}.")

    selection = None
    if penalty is None:
        selection = select_ridge_penalty(log_time, impedance)
        penalty = selection.penalty
    if method == "bounded_refit":
        spectrum = bounded_refit(time, log_time, impedance, penalty, weighted, fit_offset=profile_level)
    else:
        spectrum = ridge_fit(log_time, impedance, penalty, weighted, fit_offset=profile_level)
    return DirectFit(spectrum, selection=selection)
