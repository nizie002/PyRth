"""Physical truth and matched observations for the six-case step comparison."""

from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from itertools import product
from math import comb

import gmpy2
import numpy as np
from scipy.optimize import brentq, least_squares

from .ridge_reference import ladder, ladder_error, response

FAMILIES = ("ordinary", "split", "relocate", "weak", "line_interface", "terminal")
STRENGTHS_MKW = (1, 3, 9)
NOISE_PERCENT = (0., .05, .10, .20, .50, 1., 1.60, 3.20)
NATIVE_SAMPLES = 8000
GENERATION_SEEDS = {"quick": 8317601, "development": 9815315}


@dataclass(frozen=True)
class Network:
    tau: np.ndarray
    mass: np.ndarray
    resistance: np.ndarray
    capacitance: np.ndarray

    @property
    def total(self):
        return float(self.resistance.sum())


@dataclass(frozen=True)
class Curves(Network):
    time: np.ndarray
    step: np.ndarray
    derivative: np.ndarray


@dataclass(frozen=True)
class Case(Curves):
    case_id: str
    family: str
    background: int
    strength_mkw: int
    side: int


def modal_response(network, time):
    """Evaluate the physical step and its log-time derivative at all queries."""
    # The skipped exponentials are below roundoff. Settle their full DC mass.
    active = time[0] / network.tau < 48
    step = np.full(len(time), network.mass[~active].sum())
    derivative = np.zeros(len(time))
    indices = np.flatnonzero(active)
    blocks = max(1, (len(indices) + 63) // 64)
    for block in np.array_split(indices, blocks):
        z, g = response(time, network.tau[block], network.mass[block])
        step += z
        derivative += g
    return step, derivative


def foster_truth(tau, mass):
    """Obtain physical ladder truth by rational extraction independent of Lanczos."""
    with gmpy2.context(precision=300):
        num, den = [], [gmpy2.mpfr(1)]
        for t, w in zip(tau, mass, strict=True):
            t, w = gmpy2.mpfr(float(t)), gmpy2.mpfr(float(w))
            next_num = [w * d for d in den]
            next_den = [*den, gmpy2.mpfr(0)]
            for j, value in enumerate(num):
                next_num[j] += value
                next_num[j + 1] += t * value
            for j, value in enumerate(den):
                next_den[j + 1] += t * value
            num, den = next_num, next_den
        resistance, capacitance = [], []
        while num:
            cap = den[-1] / num[-1]
            residual_den = [den[0]] + [
                d - cap * n for d, n in zip(den[1:-1], num[:-1], strict=True)
            ]
            resist = num[-1] / residual_den[-1]
            if cap <= 0 or resist <= 0:
                raise ValueError("Nonpositive rational ladder truth.")
            capacitance.append(float(cap))
            resistance.append(float(resist))
            num = [n - resist * d for n, d in zip(num[:-1], residual_den[:-1], strict=True)]
            den = residual_den
    return Network(tau, mass, np.array(resistance), np.array(capacitance))


def equal_transit_line(resistance, capacitance):
    """Two diffusion sections with equal RC transit products and analytic modes."""
    transit = resistance[0] * capacitance[0]
    phase = np.arctan(np.sqrt(resistance[0] / resistance[1]))
    count = int(np.ceil(np.sqrt(transit / np.exp(-20)) / np.pi)) + 2
    roots = np.pi * np.arange(1, count + 1)
    eigenvalues = np.r_[phase, roots + phase, roots - phase] ** 2
    tau = transit / eigenvalues
    mass = resistance[0] / eigenvalues
    # The exact DC remainder is already settled at all native times and
    # lies entirely below the fixed spectral scoring interval.
    return Network(np.r_[tau, tau.min() / 4], np.r_[mass, resistance.sum() - mass.sum()],
                   resistance, capacitance)


def line_material(total, capacity, fraction):
    resistance = total * np.array([fraction, 1 - fraction])
    transit = capacity / np.sum(1 / resistance)
    return equal_transit_line(resistance, transit / resistance)


def line_transfer(frequency, network):
    load = np.zeros_like(frequency, dtype=complex)
    for r, c in zip(network.resistance[::-1], network.capacitance[::-1], strict=True):
        root = np.sqrt(frequency * r * c)
        characteristic = r / root
        ripple = np.tanh(root)
        load = characteristic * (load + characteristic * ripple) / (characteristic + load * ripple)
    return load


def acquisition_clock(*networks):
    return np.geomspace(2e-6, 15 * max(network.tau.max() for network in networks), NATIVE_SAMPLES)


def ordinary(rng, background):
    size = int(rng.integers(4, 10))
    total = rng.uniform(3, 10)
    r = total * rng.dirichlet(np.full(size, 3.))
    density = np.geomspace(.0003, .08, size) * np.exp(rng.normal(0, .55, size))
    if background % 2:
        rng.shuffle(density)
    c = r * density
    return Network(*ladder(r, c), r, c)


def fast_modes(total, fast, slow, share, order, spacing):
    # Alternating binomial weights match the first order-1 moments of the
    # two fast-rate distributions while changing splitting or relocation.
    rates = (1 + spacing * np.arange(order + 1)) / fast
    weights = total * share * np.array([comb(order, k) for k in range(order + 1)]) / 2**(order - 1)
    return tuple(
        foster_truth(np.r_[1 / rates[side::2], slow], np.r_[weights[side::2], total * (1 - share)])
        for side in (0, 1)
    )


def fast_variant(original, order, spacing):
    """Keep the original masses and recover the shared fast scale from the parent."""
    first = original[0]
    rates = (1 + spacing * np.arange(order + 1)) / first.tau[0]
    return tuple(
        foster_truth(np.r_[1 / rates[side::2], first.tau[-1]], base.mass)
        for side, base in enumerate(original)
    )


def weak_mode(total, tau, dominant, share, time):
    present = foster_truth(tau, total * np.array([dominant, share, 1 - dominant - share]))
    clean = response(time, present.tau, present.mass)[0] / total

    def residual(parameters):
        tau = np.exp(parameters[:2])
        mass = np.array([parameters[2], 1 - parameters[2]])
        return response(time, tau, mass)[0] - clean

    fitted = least_squares(
        residual, [np.log(tau[0]), np.log(tau[-1]), dominant],
        bounds=([np.log(tau[0] / 3), np.log(tau[1]), 0.],
                [np.log(tau[1]), np.log(tau[-1] * 3), 1.]),
        ftol=1e-12, gtol=1e-12, xtol=1e-12,
    )
    if not fitted.success:
        raise ValueError("Weak-mode control did not converge.")
    absent = foster_truth(np.exp(fitted.x[:2]), total * np.array([fitted.x[2], 1 - fitted.x[2]]))
    return present, absent


def contrasts(seed, background):
    """Yield the original background clocks and tunable physical contrasts."""
    for order, family in ((2, "split"), (3, "relocate")):
        rng = np.random.default_rng([seed, background, order])
        total, fast = rng.uniform(3, 10), rng.uniform(.0005, .002)
        spacing = (.12, .28, .55, .85)[(background + order - 1) % 4] * rng.uniform(.9, 1.1)
        share, slow = rng.uniform(.12, .27), fast * rng.uniform(35, 90)

        original = fast_modes(total, fast, slow, share, order, spacing)
        variant = partial(fast_variant, original, order)
        yield family, "rate_spacing", (1e-4, 2.), acquisition_clock(*original), variant

    rng = np.random.default_rng([seed, background, 5])
    total, fast = rng.uniform(3, 10), rng.uniform(.00025, .0008)
    tau = fast * rng.uniform(8, 12)**np.arange(3)
    share = (.002, .01, .025, .05)[(background + 1) % 4]
    dominant = rng.uniform(.27, .44)
    full = foster_truth(tau, total * np.array([dominant, share, 1 - dominant - share]))
    time = acquisition_clock(*weak_mode(total, tau, dominant, share, acquisition_clock(full)))

    modal_total = full.mass.sum()
    weak_variant = partial(weak_mode, modal_total, tau, full.mass[0] / modal_total, time=time)
    yield "weak", "middle_resistance_fraction", (1e-5, .15), time, weak_variant

    rng = np.random.default_rng([seed, background, 7])
    total, capacity = rng.uniform(3, 10), rng.uniform(.012, .04)

    material = partial(line_material, total, capacity)
    uniform = material(.5)
    layered = material((.49, .46, .39, .30)[(background + 2) % 4])
    def line_variant(fraction):
        return uniform, line_material(uniform.total, uniform.capacitance.sum(), fraction)

    yield "line_interface", "first_section_resistance_fraction", (.35, .50), \
        acquisition_clock(uniform, layered), line_variant

    rng = np.random.default_rng([seed, background, 8])
    total = rng.uniform(3, 10)
    tau = rng.uniform(.0003, .001) * np.array([1., 12., 130.])
    mass = total * np.array([.22, .33, .45])
    before = foster_truth(tau, mass)

    def vary_terminal(extra_resistance):
        return before, foster_truth(tau, mass + np.array([0., 0., extra_resistance]))

    yield "terminal", "added_slow_resistance", (0., .08), acquisition_clock(before), vary_terminal


def make_case(network, time, background, family, strength, side):
    step, derivative = modal_response(network, time)
    case_id = f"{background:02d}-{strength:02d}-{family}-{side}"
    case = Case(network.tau, network.mass, network.resistance, network.capacitance,
                time, step, derivative, case_id, family, background, strength, side)
    values = np.r_[network.tau, network.mass, network.resistance, network.capacitance]
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"{case_id} has invalid passive components.")
    if not np.isclose(network.mass.sum(), network.total, rtol=5e-10, atol=0.):
        raise ValueError(f"{case_id} does not conserve DC resistance.")
    if np.min(np.diff(step)) < -1e-12 * network.total or derivative.min() < 0:
        raise ValueError(f"{case_id} has a nonmonotone passive step.")
    if abs(1 - step[-1] / network.total) >= 1e-6:
        raise ValueError(f"{case_id} does not cover the terminal plateau.")
    if family == "line_interface":
        frequency = 1j * np.geomspace(.01 / time[-1], 1 / time[0], 60)
        foster = (network.mass / (1 + frequency[:, None] * network.tau)).sum(axis=1)
        error = np.max(np.abs(foster - line_transfer(frequency, network))) / network.total
        tolerance = 1e-5
    else:
        error = ladder_error(network.mass, network.tau, network.resistance, network.capacitance)
        tolerance = 1e-10
    if error is None or not np.isfinite(error) or error >= tolerance:
        raise ValueError(f"{case_id} has a reference port mismatch of {error}.")
    return case


def build_background(seed, background):
    """Calibrate clean RMS in absolute physical units without consulting an estimator."""
    rng = np.random.default_rng([seed, background, 9])
    control = ordinary(rng, background)
    cases = [make_case(control, acquisition_clock(control), background, "ordinary", 0, 0)]
    effects = []
    for family, parameter, bounds, time, variant in contrasts(seed, background):
        for strength in STRENGTHS_MKW:
            def objective(value):
                first, second = (modal_response(model, time)[0] for model in variant(value))
                return 1000 * np.sqrt(np.mean((second - first)**2)) - strength

            try:
                chosen = brentq(objective, *bounds, xtol=5e-14)
            except ValueError as error:
                raise ValueError(f"Cannot calibrate {family}, block {background}, at {strength} mK/W.") from error
            pair = tuple(
                make_case(model, time, background, family, strength, side)
                for side, model in enumerate(variant(chosen))
            )
            difference = pair[1].step - pair[0].step
            rms = float(1000 * np.sqrt(np.mean(difference**2)))
            if abs(rms - strength) >= 5e-9:
                raise ValueError(f"{family}, block {background}: incorrect matched strength {rms}.")
            cases.extend(pair)
            effects.append(dict(
                background=background, family=family, strength_mkw=strength,
                achieved_rms_mkw=rms, achieved_peak_mkw=float(1000 * np.max(np.abs(difference))),
                parameter=parameter, parameter_value=float(chosen),
                final_time_over_slowest_tau=float(time[-1] / max(c.tau.max() for c in pair)),
            ))
    return cases, effects


def observation_labels(draws):
    return ((0., 0), *product(NOISE_PERCENT[1:], range(draws)))


def array_digest(*arrays):
    checksum = sha256()
    for array in arrays:
        checksum.update(np.asarray(array, dtype="<f8").tobytes())
    return checksum.hexdigest()


def observation(case, seed, noise_percent, draw):
    """Draw independent side/level noise, reused in standardized units across strengths."""
    impedance = case.step
    if noise_percent:
        family_code = int.from_bytes(sha256(case.family.encode()).digest()[:4], "little")
        rng = np.random.default_rng([
            seed, 4907, case.background, family_code, case.side, round(noise_percent * 100), draw,
        ])
        impedance = impedance + rng.normal(0., case.total * noise_percent / 100, len(case.time))
    return np.column_stack((case.time, impedance))
