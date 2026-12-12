"""Additional development panels. Each panel has its own roster and summary."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.optimize import brentq

from .ridge_reference import ladder
from .six_case_design import NATIVE_SAMPLES, STRENGTHS_MKW, Network, make_case

PANELS = ("six_case", "graded", "device", "spreading")
# Fitted synthetic parameters only. Trace attribution and fitting rule are in
# docs/theory/algorithms/six_case_benchmark.rst and measured_transients/INVENTORY.md.
DEVICES = Path(__file__).with_name("six_case_devices.json")
RUNG_COUNTS = (32, 40, 48, 56, 64, 80)
WIDTHS = (.075, .145, .10, .12, .085, .13)
SITES = (.20, .50, .75)


def graded_background(index):
    """Integrate a smooth capacity density on links ending exactly at the three sites."""
    rng = np.random.default_rng([71548267, index])
    anchors = np.array([0., *SITES, 1.])
    counts = np.diff(np.rint(anchors * RUNG_COUNTS[index]).astype(int))
    edges = [0.]
    for low, high, size in zip(anchors[:-1], anchors[1:], counts, strict=True):
        widths = rng.uniform(.78, 1.22, size)
        edges.extend(low + (high - low) * np.cumsum(widths[:-1]) / widths.sum())
        edges.append(high)
    edges = np.asarray(edges)
    resistance = np.diff(rng.uniform(4., 9.) * edges)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    query = ((edges[:-1] + edges[1:])[:, None] + np.diff(edges)[:, None] * nodes) / 2
    scale = rng.uniform(.0015, .009)
    grade = rng.uniform(.1, .75) * (-1)**index
    phase = rng.uniform(0, 2 * np.pi)
    log_density = grade * (2 * query - 1) + rng.uniform(.03, .17) * np.sin(2 * np.pi * query + phase)
    density = scale * np.exp(log_density)
    capacity = resistance * (density @ (weights / 2))
    time = np.geomspace(2e-6, 8., NATIVE_SAMPLES)
    base = Network(*ladder(resistance, capacity, driver="stev"), resistance, capacity)
    control = make_case(base, time, index, "graded", 0, 0)
    yield control

    for site in SITES:
        distance = query - site
        profile = .5 * np.sign(distance) * np.exp(-.5 * (distance / WIDTHS[index])**2)
        for direction, label in ((-1, "down"), (1, "up")):
            family = f"{label}_{round(100 * site)}"

            def changed(amplitude):
                altered = density * np.exp(direction * amplitude * profile)
                c = resistance * (altered @ (weights / 2))
                c *= capacity.sum() / c.sum()
                return Network(*ladder(resistance, c, driver="stev"), resistance, c)

            def rms(amplitude):
                network = changed(amplitude)
                step = -np.expm1(-time[:, None] / network.tau) @ network.mass
                return float(1000 * np.sqrt(np.mean((step - control.step)**2)))

            for strength in STRENGTHS_MKW:
                amplitude = brentq(lambda value: rms(value) - strength, 0., 3., xtol=2e-13)
                yield make_case(changed(amplitude), time, index, family, strength, 1)


def finite_volume(layers):
    """Integrate inverse area on each link and area on the adjacent half cells."""
    resistance, capacity = [], []
    for index, (r, c, g) in enumerate(layers):
        cells = 720 // len(layers)
        u = np.linspace(0., 1., cells + 1)
        if index == 0:
            u *= .10 + .90 * u
        radius = 1 + (g - 1) * u
        resistance.extend(r * g * np.diff(u) / (radius[:-1] * radius[1:]))
        q = np.r_[0., (u[:-1] + u[1:]) / 2, 1.]
        cumulative = c * q * (3 + 3 * (g - 1) * q + (g - 1)**2 * q**2) / (g*g + g + 1)
        nodes = np.diff(cumulative)
        if capacity:
            capacity[-1] += nodes[0]
            nodes = nodes[1:]
        capacity.extend(nodes)

    r, c = np.asarray(resistance), np.asarray(capacity[:-1])  # Isothermal sink.
    tau, mass = ladder(r, c, driver="stemr")
    if tau[0] <= 0 or abs(mass.sum() / r.sum() - 1) > 8e-11:
        # A square root of the energy operator avoids squaring its condition number.
        root = np.diag(1 / np.sqrt(r * c)) + np.diag(-1 / np.sqrt(r[:-1] * c[1:]), 1)
        left, singular, _ = svd(root, lapack_driver="gesvd")
        tau = 1 / singular**2
        mass = (left.T @ np.sqrt(r))**2
    keep = mass > 0
    return Network(tau[keep], mass[keep], r, c)


def layouts(device, panel):
    """Return sections (R, C, outlet/inlet radius ratio) and nominal contrast."""
    stack = [(r, c, 1.) for r, c in device["sections"]]
    if panel == "spreading":
        r = sum(layer[0] for layer in stack)
        c = device["slab_capacity"]
        for family, ratio in (("uniform", 1.), ("wide", 2.), ("narrow", .6)):
            yield family, [(r, c, ratio)], 0
        yield "abrupt", [(.5 * r, .2 * c, 1.), (.5 * r, .8 * c, 1.)], 0
        return

    def taper(index, ratio, layers=stack):
        altered = layers.copy()
        r, c, _ = layers[index]
        altered[index] = r, c, ratio
        return altered

    buried = max(range(1, len(stack)), key=lambda i: stack[i][0])
    yield "stack", stack, 0
    yield "early", taper(0, 2.), 0
    yield "deep", taper(buried, 2.), 0
    yield "return_path", taper(buried, .6, taper(0, 2.)), 0
    fixed_material = stack.copy()
    r, c, _ = stack[buried]
    fixed_material[buried] = r / 2, c * 7 / 3, 2.
    yield "geometry", fixed_material, 0
    largest = max(range(len(stack)), key=lambda i: stack[i][0])
    for strength, ratio in zip(STRENGTHS_MKW, device["radius_ratios"], strict=True):
        yield f"matched{strength}", taper(largest, ratio), strength


def device_background(index, device, panel):
    """Give each set a common clock long enough to reach the terminal plateau."""
    variants = list(layouts(device, panel))
    # Bound the slowest time constant by the trace of the inverse diffusion operator.
    end = device["t_max"]
    for _, layers, _ in variants:
        r, c, _ = np.asarray(layers).T
        end = max(end, 16 * (np.cumsum(r[::-1])[::-1] @ c))
    time = np.geomspace(device["t_min"], end, NATIVE_SAMPLES)
    for family, layers, strength in variants:
        side = int(family not in ("stack", "uniform"))
        case = make_case(finite_volume(layers), time, index, family, strength, side)
        yield replace(case, case_id=f"{device['id']}-{family}")


def supplemental_cases(panel, tier):
    """The quick roster is a smoke-test subset of the development truths."""
    if tier == "qualification":
        raise ValueError("Supplementary panels are for quick and development runs only.")
    if panel == "graded":
        groups = (graded_background(i) for i in range(1 if tier == "quick" else len(RUNG_COUNTS)))
    elif panel in ("device", "spreading"):
        devices = json.loads(DEVICES.read_text(encoding="ascii"))
        indices = (0, 2) if tier == "quick" else range(len(devices))
        groups = (device_background(i, devices[i], panel) for i in indices)
    else:
        raise ValueError(f"Unknown supplementary panel {panel!r}.")

    cases, effects = [], []
    for group in groups:
        control = next(group)
        cases.append(control)
        for case in group:
            difference = case.step - control.step
            rms = float(1000 * np.sqrt(np.mean(difference**2)))
            # The frozen device contrasts were calibrated in the continuum.
            tolerance = 2e-7 if panel == "graded" else .00025
            if case.strength_mkw and abs(rms - case.strength_mkw) > tolerance:
                raise ValueError(f"{case.case_id} has incorrect contrast {rms} mK/W.")
            effects.append(dict(
                background=case.background, family=case.family, strength_mkw=case.strength_mkw,
                control=control.case_id, changed=case.case_id, achieved_rms_mkw=rms,
                achieved_peak_mkw=float(1000 * np.max(np.abs(difference))),
            ))
            cases.append(case)
    return cases, effects
