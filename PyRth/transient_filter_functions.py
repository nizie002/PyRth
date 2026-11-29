"""Frequency-domain filter curves for transient processing."""

import numpy as np
from scipy import fftpack
from scipy.special import expit


def give_current_filter(name, frequency, filter_range, filter_parameter):
    """Return the selected filter curve in the original frequency ordering."""

    frequency = fftpack.fftshift(frequency)
    if name == "fermi":
        filter_curve = fermi_filter(frequency, filter_range, filter_parameter)
    elif name == "gauss":
        filter_curve = gauss_filter(frequency, filter_range, filter_parameter)
    elif name == "nuttall":
        filter_curve = nuttall_filter(frequency, filter_range)
    elif name == "blackman_nuttall":
        filter_curve = blackman_nuttall_filter(frequency, filter_range)
    elif name == "hann":
        filter_curve = hann_filter(frequency, filter_range)
    elif name == "blackman_harris":
        filter_curve = blackman_harris_filter(frequency, filter_range)
    elif name == "rectangular":
        filter_curve = rectangular_filter(frequency, filter_range)
    else:
        raise ValueError("Filter not recognised. It is currently set to: " + name)

    return fftpack.ifftshift(filter_curve)


def fermi_filter(vrange, bandw, sigm):
    """Build a Fermi-style roll-off filter curve."""

    if not np.isfinite(sigm) or sigm <= 0:
        raise ValueError("Fermi filter scale must be finite and positive")
    return expit((bandw - np.abs(vrange)) / sigm)


def _window_coordinates(frequency, cutoff):
    """Return in-band bins and their distances from DC in units of window radius."""
    magnitude = np.abs(frequency)
    in_band = magnitude <= abs(cutoff)
    distance = magnitude[in_band]
    radius = distance.max(initial=0)
    if radius > 0:
        distance = distance / radius
    return in_band, distance


def _cosine_filter(frequency, cutoff, coefficients):
    in_band, distance = _window_coordinates(frequency, cutoff)
    # The cosine series is centered at DC, where every harmonic is one.
    gain = np.zeros(np.shape(frequency))
    gain[in_band] = sum(
        weight * np.cos(harmonic * np.pi * distance)
        for harmonic, weight in enumerate(coefficients)
    )
    return gain


def nuttall_filter(vrange, ipt_freq):
    """Build a Nuttall window filter curve within the input frequency bounds."""
    return _cosine_filter(vrange, ipt_freq, (0.355768, 0.487396, 0.144232, 0.012604))


def blackman_nuttall_filter(vrange, ipt_freq):
    """Build a Blackman-Nuttall window filter curve within the input frequency bounds."""
    return _cosine_filter(vrange, ipt_freq, (0.3635819, 0.4891775, 0.1365995, 0.0106411))


def blackman_harris_filter(vrange, ipt_freq):
    """Build a Blackman-Harris window filter curve within the input frequency bounds."""
    return _cosine_filter(vrange, ipt_freq, (0.35875, 0.48829, 0.14128, 0.01168))


def hann_filter(vrange, ipt_freq):
    """Build a Hann window filter curve within the input frequency bounds."""
    return _cosine_filter(vrange, ipt_freq, (0.5, 0.5))


def rectangular_filter(vrange, ipt_freq):
    """Build a rectangular window filter curve within the input frequency bounds."""
    return (np.abs(vrange) <= abs(ipt_freq)).astype(float)


def gauss_filter(vrange, ipt_freq, sigm):
    """Build a Gaussian window filter curve within the input frequency bounds."""
    if not np.isfinite(sigm) or sigm <= 0:
        raise ValueError("Gaussian filter scale must be finite and positive")
    in_band, distance = _window_coordinates(vrange, ipt_freq)
    gain = np.zeros(np.shape(vrange))
    gain[in_band] = np.exp(-0.5 * (distance / sigm) ** 2)
    return gain
