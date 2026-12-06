"""Write the detections as GIS files and draw a map.

    python examples/gis_outputs.py            # files in docs/sample_outputs, map in docs/figures
    python examples/gis_outputs.py --quick    # small run into a temp folder

Outputs (synthetic Sentinel-1-like scene, 10 m pixels, placed offshore in UTM zone 31N):
  sar_vv_db.tif        VV backscatter in dB, with the land mask as band 2
  detections.gpkg      layer detections: CFAR objects with length, width, elongation and
                       whether an AIS position matched (dark = no match); layer ais: AIS positions
"""
import argparse
import pathlib
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="small run into a temp folder (CI)")
args = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(tempfile.mkdtemp()) if args.quick else ROOT / "docs" / "sample_outputs"
FIG = OUT if args.quick else ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
TAGS = {"synthetic": "true", "source": ROOT.name, "note": "synthetic demo data with a made-up location"}

import pandas as pd

from smallobj import ca_cfar, extract_objects, make_sar_scene, match_detections
from smallobj.geoout import grid_transform, map_panel, points, write_geotiff, write_vector

CRS, X0, Y0 = "EPSG:32631", 520_000.0, 5_800_000.0
S = make_sar_scene(250 if args.quick else 450, n_ships=12 if args.quick else 30, seed=3)
PIX = S["pixel_m"]
det, _, ratio = ca_cfar(S["vv"], guard=6, background=18, pfa=1e-7, land_mask=S["land"])
objs = extract_objects(det & ~np.isnan(ratio), {"vv": S["vv"], "vh": S["vh"]}, pixel_m=PIX)
truth = S["truth"]
ais = truth[truth.kind == "ship"].iloc[5:]        # five ships have AIS switched off
ships = objs[objs.elongation > 1.8]
m, dark_idx, _ = match_detections(ships, ais, max_dist=6)
objs["ais_match"] = objs.index.isin(m.a_idx) if len(m) else False
objs["dark"] = objs.index.isin(dark_idx)
xy = lambda d: d.assign(x=X0 + (d.col + 0.5) * PIX, y=Y0 - (d.row + 0.5) * PIX)
T = grid_transform(X0, Y0, PIX)
vv_db = (10 * np.log10(S["vv"])).astype("float32")
write_geotiff(OUT / "sar_vv_db.tif", np.stack([vv_db, S["land"].astype("float32")]), T, CRS,
              band_names=["vv_db", "land_mask"], tags=TAGS)
o = xy(objs).drop(columns=[c for c in objs.columns if isinstance(objs[c].iloc[0], (list, np.ndarray))] if len(objs) else [])
write_vector(points(o, "x", "y", CRS), OUT / "detections.gpkg", "detections")
write_vector(points(xy(ais.reset_index(drop=True)), "x", "y", CRS), OUT / "detections.gpkg", "ais")

fig, ax = plt.subplots(figsize=(9, 8))
map_panel(ax, vv_db, T, "Sentinel-1-like VV (dB) with CFAR detections", "gray", "dB", vmin=-25, vmax=5)
k = lambda v: v / 1000
a2 = xy(ais)
ax.scatter(k(a2.x), k(a2.y), marker="+", s=60, c="deepskyblue", label="AIS position")
ox = xy(objs)
ax.scatter(k(ox.x), k(ox.y), s=70, facecolors="none", edgecolors="lime", label="CFAR detection")
d = ox[ox.dark]
ax.scatter(k(d.x), k(d.y), s=180, facecolors="none", edgecolors="red", lw=2, label="ship-like, no AIS (dark)")
ax.legend(loc="lower left", fontsize=8)
fig.suptitle("Synthetic scene, 10 m pixels, UTM 31N", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "detections_map.png", dpi=120)
print(f"{len(objs)} detections, {int(objs.dark.sum())} dark candidates")
print("wrote", sorted(p.name for p in OUT.iterdir()))
