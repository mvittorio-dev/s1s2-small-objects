"""Demo: CFAR ship detection on Sentinel-1-like VV/VH, object features and size estimation,
SAR↔AIS fusion to find 'dark' vessels, and RX small-object detection on Sentinel-2-like data.

    python examples/demo.py [--quick]
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from smallobj import (ca_cfar, extract_objects, make_optical_scene, make_sar_scene, match_detections,
                      rx_detector)

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)

S = make_sar_scene(250 if args.quick else 450, n_ships=12 if args.quick else 30, seed=3)
det, bg, ratio = ca_cfar(S["vv"], guard=6, background=18, pfa=1e-7, land_mask=S["land"])
det = det & ~np.isnan(ratio)
objs = extract_objects(det, {"vv": S["vv"], "vh": S["vh"]}, pixel_m=S["pixel_m"])
truth = S["truth"]
m, fa, missed = match_detections(objs, truth, max_dist=6)
print(f"SAR: {len(objs)} detections, {len(m)} matched to {len(truth)} true objects, "
      f"{len(fa)} false alarms, {len(missed)} missed")
mt = m.merge(objs, left_on="a_idx", right_index=True).merge(truth, left_on="b_idx", right_index=True,
                                                              suffixes=("", "_true"))
ships = mt[mt.kind == "ship"]
print(f"Ship length estimate: MAE {np.abs(ships.length_m - ships.length_m_true).mean():.0f} m, "
      f"r = {np.corrcoef(ships.length_m, ships.length_m_true)[0, 1]:.2f}")
print("Mean elongation: ships {:.1f} vs platforms {:.1f}".format(
    mt[mt.kind == "ship"].elongation.mean(), mt[mt.kind == "platform"].elongation.mean()))

# AIS covers all ships except 5 that switched off their transponder
ais = truth[truth.kind == "ship"].iloc[5:]
_, dark_idx, _ = match_detections(objs[objs.elongation > 1.8], ais, max_dist=6)
print(f"SAR detections with no AIS match (candidate dark vessels): {len(dark_idx)}")

img, otruth = make_optical_scene(200 if args.quick else 300, seed=4)
rx = rx_detector(img, local_window=15)
from scipy import stats
mask = rx > stats.chi2.isf(1e-5, df=img.shape[0])
oo = extract_objects(mask, {"b4": img[2]}, pixel_m=10, min_pixels=1)
om, ofa, omiss = match_detections(oo, otruth, max_dist=2)
print(f"Optical RX: {len(om)}/{len(otruth)} small objects found, {len(ofa)} false alarms")

fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
ax[0].imshow(10 * np.log10(S["vv"]), cmap="gray", vmin=-25, vmax=5); ax[0].set_title("Sentinel-1-like VV (dB)")
ax[1].imshow(10 * np.log10(S["vv"]), cmap="gray", vmin=-25, vmax=5)
ax[1].scatter(objs.col, objs.row, s=60, facecolors="none", edgecolors="lime", label="CFAR detection")
if len(dark_idx):
    d = objs.loc[dark_idx]; ax[1].scatter(d.col, d.row, s=140, facecolors="none", edgecolors="red", lw=2, label="no AIS (dark)")
ax[1].legend(loc="lower left", fontsize=8); ax[1].set_title("CA-CFAR + SAR/AIS fusion")
ax[2].imshow(np.log1p(rx), cmap="magma"); ax[2].scatter(oo.col, oo.row, s=40, facecolors="none", edgecolors="cyan")
ax[2].set_title("Sentinel-2-like RX anomaly score")
for a in ax: a.axis("off")
fig.tight_layout(); fig.savefig(out / "small_objects.png", dpi=120)
print("saved", out / "small_objects.png")
