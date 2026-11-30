import numpy as np
import pandas as pd
from scipy import stats
from smallobj import (ca_cfar, cfar_multiplier, extract_objects, make_optical_scene, make_sar_scene,
                      match_detections, rx_detector)


def test_cfar_false_alarm_rate():
    rng = np.random.default_rng(0)
    clutter = rng.gamma(4.4, 1 / 4.4, (400, 400))
    det, _, _ = ca_cfar(clutter, pfa=1e-3)
    assert 0.3e-3 < det.mean() < 3e-3


def test_multiplier_monotone():
    assert cfar_multiplier(1e-8) > cfar_multiplier(1e-4) > 1


def test_object_shape_features():
    m = np.zeros((50, 50), bool); m[20:22, 10:40] = True        # 30 x 2 px bar
    o = extract_objects(m, {"vv": m.astype(float)}, pixel_m=10)
    assert len(o) == 1 and 250 < o.length_m[0] < 350 and o.elongation[0] > 8


def test_sar_pipeline_recall():
    S = make_sar_scene(300, n_ships=15, seed=1)
    det, _, _ = ca_cfar(S["vv"], guard=6, background=18, pfa=1e-7, land_mask=S["land"])
    objs = extract_objects(det, {"vv": S["vv"], "vh": S["vh"]})
    m, fa, missed = match_detections(objs, S["truth"], max_dist=10)
    assert len(m) / len(S["truth"]) > 0.85 and len(fa) <= 3


def test_rx_optical():
    img, truth = make_optical_scene(150, n_objects=15, seed=2)
    rx = rx_detector(img, local_window=15)
    o = extract_objects(rx > stats.chi2.isf(1e-5, 6), {"b": img[0]}, min_pixels=1)
    m, fa, _ = match_detections(o, truth, max_dist=2)
    assert len(m) >= 13 and len(fa) <= 3


def test_hungarian_matching():
    a = pd.DataFrame({"row": [0, 10], "col": [0, 10]}); b = pd.DataFrame({"row": [10.5, 50], "col": [10, 50]})
    m, ua, ub = match_detections(a, b, 2)
    assert list(m.a_idx) == [1] and list(ua) == [0] and list(ub) == [1]
