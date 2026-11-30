"""Synthetic Sentinel-1 (VV/VH intensity) and Sentinel-2 scenes with known small objects."""
import numpy as np
from scipy import ndimage


def _bar(shape, r0, c0, length_px, width_px, angle_deg):
    rr, cc = np.indices(shape)
    a = np.radians(angle_deg)
    u = (rr - r0) * np.sin(a) + (cc - c0) * np.cos(a)
    v = -(rr - r0) * np.cos(a) + (cc - c0) * np.sin(a)
    return (np.abs(u) <= length_px / 2) & (np.abs(v) <= width_px / 2)


def make_sar_scene(n=400, n_ships=25, enl=4.4, seed=0, pixel_m=10.0):
    """Gamma-speckled sea clutter with a wind gradient, a coastline, ships (bright in VV,
    moderately bright in VH) and static platforms. Returns dict with truth table."""
    rng = np.random.default_rng(seed)
    rr, cc = np.indices((n, n))
    land = cc > n - 40 + 10 * np.sin(rr / 25)
    sigma_vv = 0.02 * (1 + 0.8 * cc / n)        # wind/incidence-angle gradient
    sigma_vh = 0.003 * (1 + 0.5 * cc / n)
    truth = []
    tgt_vv = np.zeros((n, n)); tgt_vh = np.zeros((n, n))
    for k in range(n_ships):
        while True:
            r0, c0 = rng.uniform(20, n - 20), rng.uniform(20, n - 70)
            if not land[int(r0), int(c0)]:
                break
        L = rng.uniform(30, 250); W = L * rng.uniform(0.12, 0.2); ang = rng.uniform(0, 180)
        m = _bar((n, n), r0, c0, max(L / pixel_m, 1.5), max(W / pixel_m, 1.0), ang)
        tgt_vv[m] = rng.uniform(1.0, 10.0); tgt_vh[m] = tgt_vv[m] * rng.uniform(0.05, 0.2)
        truth.append({"row": r0, "col": c0, "length_m": L, "kind": "ship"})
    for _ in range(4):   # small static platforms / buoys: tiny, very bright, compact
        r0, c0 = rng.uniform(20, n - 20), rng.uniform(20, n - 70)
        m = _bar((n, n), r0, c0, 2.5, 2.5, 0); tgt_vv[m] = 15; tgt_vh[m] = 0.5
        truth.append({"row": r0, "col": c0, "length_m": 15, "kind": "platform"})
    speckle = lambda: rng.gamma(enl, 1 / enl, (n, n))
    vv = (sigma_vv + tgt_vv) * speckle(); vh = (sigma_vh + tgt_vh) * speckle()
    vv[land] *= 8; vh[land] *= 8
    import pandas as pd
    return {"vv": vv, "vh": vh, "land": land, "truth": pd.DataFrame(truth), "pixel_m": pixel_m}


def make_optical_scene(n=300, n_objects=30, seed=0):
    """6-band reflectance water scene with small bright objects (boats, 1–3 px) and wakes."""
    rng = np.random.default_rng(seed)
    water = np.array([0.06, 0.05, 0.03, 0.02, 0.01, 0.008])
    boat = np.array([0.20, 0.22, 0.24, 0.26, 0.22, 0.18])
    img = water[:, None, None] * (1 + 0.15 * ndimage.gaussian_filter(rng.normal(size=(6, n, n)), (0, 8, 8)))
    img += rng.normal(0, 0.003, img.shape)
    truth = []
    for _ in range(n_objects):
        r, c = rng.integers(5, n - 5, 2); s = rng.integers(1, 3)
        frac = rng.uniform(0.3, 1.0)       # sub-pixel mixing
        img[:, r:r + s, c:c + s] = (frac * boat + (1 - frac) * water)[:, None, None]
        truth.append({"row": r + (s - 1) / 2, "col": c + (s - 1) / 2})
    import pandas as pd
    return img, pd.DataFrame(truth)
