# s1s2-small-objects

**Small-object detection and feature extraction from free Copernicus imagery: CFAR ship detection on Sentinel-1 SAR, RX anomaly detection on Sentinel-2, per-object size, shape and polarimetric features, and cross-sensor fusion (SAR ↔ optical ↔ AIS) to find what is not reporting.**

![CI](https://github.com/micvittorio-unh/s1s2-small-objects/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![demo](docs/figures/small_objects.png)

## Why this matters

At 10 m resolution, a ship, an oil-pad compressor, a boat or a cluster of vehicles covers only a few pixels. These objects are still **detectable and measurable** if you use the right statistics. Sentinel-1 radar sees through cloud and darkness, and Sentinel-2 adds spectral detail. Both are free with global coverage every few days. The applications are broad:

- **Maritime security:** detecting non-cooperative ("dark") vessels that do not broadcast AIS, a NATO and coast-guard priority
- **Fisheries enforcement:** IUU fishing fleets (cf. Global Fishing Watch, *Nature* 2024)
- **Environmental monitoring:** offshore platforms, illegal small-scale mining dredges, oil-and-gas infrastructure
- **Humanitarian and OSINT:** vehicle and boat concentrations, port activity

## Pipeline

```
S1 VV/VH ─▶ CA-CFAR (Gamma clutter, ENL-aware, land-masked) ─▶ objects ─▶ length/width/orientation, VH/VV ratio
S2 bands ─▶ local RX anomaly (Mahalanobis, χ² threshold)    ─▶ objects ─▶ spectral features
                                     └──────── Hungarian matching ────────┘ ◀── AIS positions
                                                     ▼
                         unmatched SAR detections = candidate dark vessels
```

Demo results with known ground truth: **33/34 objects detected, 2 false alarms, ship length r = 0.95, 30/30 sub-pixel optical objects found**, and 4 of 5 AIS-silent ships flagged.

## Modules

| Module | Contents |
|---|---|
| `cfar` | Cell-averaging CFAR with guard ring, **Gamma-distribution threshold for multi-look SAR** (Sentinel-1 GRDH ENL ≈ 4.4), land masking |
| `objects` | Connected components → centroid, area, **length/width from second moments**, orientation, elongation, per-band stats, VH/VV ratio (dB) |
| `optical` | Global and **local RX** (Reed–Xiaoli) detector |
| `fusion` | Gated **Hungarian (optimal) assignment** between detection sets |
| `io` | Planetary Computer STAC search for `sentinel-1-grd`, `sentinel-1-rtc`, `sentinel-2-l2a`; windowed COG reading |

## Quick start

```bash
pip install -e ".[dev]"
python examples/demo.py
```

```python
from smallobj import ca_cfar, extract_objects
det, bg, ratio = ca_cfar(vv_linear, guard=6, background=18, pfa=1e-7, land_mask=land)
ships = extract_objects(det, {"vv": vv_linear, "vh": vh_linear}, pixel_m=10)
```

## Tips for real data

- Use **linear** σ⁰ or γ⁰ (not dB) for CFAR, and mask land with a buffered coastline (OSM, GSHHG).
- Azimuth ambiguities ("ghost" ships) and wind turbines are the usual false alarms. Use elongation, VH/VV ratio and a persistence check across dates.
- Size from 10 m GRD is biased by sidelobes and orientation. Calibrate it against AIS-reported lengths.

## References

- Crisp, D. J. (2004). *The state-of-the-art in ship detection in synthetic aperture radar imagery* (DSTO-RR-0272). Defence Science and Technology Organisation, Australia. — *Why here:* Review of SAR ship detection; the CA-CFAR design in `cfar.py` follows its recommendations.
- Reed, I. S., & Yu, X. (1990). Adaptive multiple-band CFAR detection of an optical pattern with unknown spectral distribution. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 38(10), 1760–1770. https://doi.org/10.1109/29.60107 — *Why here:* The RX anomaly detector used in `optical.py` to find small objects in Sentinel-2.
- Paolo, F. S., et al. (2024). Satellite mapping reveals extensive industrial activity at sea. *Nature*, 625(7993), 85–91. https://doi.org/10.1038/s41586-023-06825-8 — *Why here:* Global Sentinel-1/2 vessel and infrastructure mapping; the state-of-the-art benchmark for this repo's use case.
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1–2), 83–97. https://doi.org/10.1002/nav.3800020109 — *Why here:* The Hungarian algorithm used in `fusion.py` to match SAR and optical detections.
- ESA. *Sentinel-1 Level-1 Ground Range Detected products* (technical guide): IW GRD-HR equivalent number of looks ≈ 4.4. — *Why here:* Source of the speckle statistics (ENL) that set the CFAR clutter model for GRD imagery.

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Developed by **Michele Vittorio**, Center for Analytics, University of New Haven.
