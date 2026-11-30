"""Cross-sensor association (SAR ↔ optical ↔ AIS) by nearest neighbour with a gate."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def match_detections(a: pd.DataFrame, b: pd.DataFrame, max_dist, cols=("row", "col")):
    """Globally optimal one-to-one matching (Hungarian algorithm) within ``max_dist``.
    Returns (matches DataFrame[a_idx, b_idx, dist], unmatched_a index, unmatched_b index).
    Unmatched SAR detections versus AIS = candidate 'dark' vessels."""
    if len(a) == 0 or len(b) == 0:
        return pd.DataFrame(columns=["a_idx", "b_idx", "dist"]), a.index, b.index
    D = cdist(a[list(cols)].to_numpy(), b[list(cols)].to_numpy())
    big = D.max() + max_dist + 1
    r, c = linear_sum_assignment(np.where(D <= max_dist, D, big))
    keep = D[r, c] <= max_dist
    m = pd.DataFrame({"a_idx": a.index[r[keep]], "b_idx": b.index[c[keep]], "dist": D[r[keep], c[keep]]})
    return m, a.index.difference(m["a_idx"]), b.index.difference(m["b_idx"])
