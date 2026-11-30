"""Constant False Alarm Rate (CFAR) detection for SAR intensity images.

Cell-averaging CFAR: each pixel (cell under test) is compared with the mean of a
background ring that excludes a guard window (so the target does not inflate its
own background). For multi-looked intensity, sea clutter is approximately
Gamma(ENL, mean/ENL); the threshold multiplier for a desired false-alarm
probability follows from the Gamma survival function. Sentinel-1 IW GRDH has an
equivalent number of looks (ENL) of about 4.4.
"""
import numpy as np
from scipy import ndimage, stats


def cfar_multiplier(pfa=1e-6, enl=4.4):
    """Threshold / background-mean ratio giving false-alarm probability ``pfa``."""
    return float(stats.gamma.isf(pfa, a=enl, scale=1.0 / enl))


def ca_cfar(intensity, guard=5, background=15, pfa=1e-6, enl=4.4, land_mask=None):
    """Return (detection mask, background mean, CFAR ratio = intensity / background).

    ``guard`` and ``background`` are half-widths (pixels) of the square windows.
    Land pixels (``land_mask`` True) are excluded from both detection and background.
    """
    I = np.asarray(intensity, float).copy()
    valid = np.ones_like(I, bool) if land_mask is None else ~np.asarray(land_mask, bool)
    I[~valid] = 0
    big, small = 2 * background + 1, 2 * guard + 1
    s_big = ndimage.uniform_filter(I, big, mode="reflect") * big ** 2
    s_small = ndimage.uniform_filter(I, small, mode="reflect") * small ** 2
    n_big = ndimage.uniform_filter(valid.astype(float), big, mode="reflect") * big ** 2
    n_small = ndimage.uniform_filter(valid.astype(float), small, mode="reflect") * small ** 2
    bg = (s_big - s_small) / np.maximum(n_big - n_small, 1)
    ratio = np.where(bg > 0, I / bg, 0)
    det = (ratio > cfar_multiplier(pfa, enl)) & valid
    return det, bg, ratio
