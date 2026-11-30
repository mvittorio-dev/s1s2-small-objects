"""Connected-component object extraction with shape and radiometric features."""
import numpy as np
import pandas as pd
from scipy import ndimage


def extract_objects(mask, bands: dict, pixel_m=10.0, min_pixels=2):
    """Label detections and compute per-object features.

    bands: {name: 2-D array} (e.g. {"vv": vv, "vh": vh} or optical bands).
    Features: centroid, area_m2, length_m, width_m (from second moments), orientation,
    elongation, per-band max/mean, VH/VV ratio if available.
    """
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    rows = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        m = lab[sl] == i
        npx = int(m.sum())
        if npx < min_pixels:
            continue
        rr, cc = np.nonzero(m)
        rr = rr + sl[0].start; cc = cc + sl[1].start
        cov = np.cov(np.vstack([rr, cc])) if npx > 2 else np.eye(2) * 0.25
        ev, evec = np.linalg.eigh(cov)
        length = 4 * np.sqrt(max(ev[1], 1 / 12)) * pixel_m      # ±2σ ≈ full extent of a uniform bar
        width = 4 * np.sqrt(max(ev[0], 1 / 12)) * pixel_m
        f = {"object_id": i, "row": rr.mean(), "col": cc.mean(), "n_pixels": npx,
             "area_m2": npx * pixel_m ** 2, "length_m": length, "width_m": width,
             "elongation": length / width,
             "orientation_deg": float(np.degrees(np.arctan2(evec[0, 1], evec[1, 1])) % 180)}
        for name, arr in bands.items():
            v = arr[rr, cc]
            f[f"{name}_max"] = float(v.max()); f[f"{name}_mean"] = float(v.mean())
        if "vv" in bands and "vh" in bands:
            f["vh_vv_ratio_db"] = 10 * np.log10(f["vh_mean"] / max(f["vv_mean"], 1e-12))
        rows.append(f)
    return pd.DataFrame(rows)
