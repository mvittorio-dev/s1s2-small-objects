# Learning with s1s2-small-objects

These are the questions and exercises I use when teaching with this repo. They are meant for students, but anyone learning SAR and optical small-object detection is welcome to use them. Each question points to the code where the idea lives. The answer sketches are short and deliberately incomplete: try first, then open them. If you find a better answer or a mistake, please open an issue or a pull request.

**Before you start:** `pip install -e ".[dev]"`, then run `python examples/demo.py --quick`. Everything below runs on the synthetic scenes in `smallobj.synthetic` (Gamma-speckled sea clutter with ships, platforms and a coastline, and a six-band optical water scene with small boats).

**Levels:** ● foundations · ●● working with the code · ●●● open-ended

---

## 1. Signal processing

### 1.1 ● How does CFAR work, and how do CA-, GO- and OS-CFAR differ?

Explain how Constant False Alarm Rate detection works in SAR imagery. What are the differences between CA-CFAR, GO-CFAR and OS-CFAR?

*Look at:* `ca_cfar()` and `cfar_multiplier()` in [`src/smallobj/cfar.py`](src/smallobj/cfar.py).

<details><summary>Answer sketch</summary>

- **The idea.** Sea clutter brightness changes across a scene with wind, incidence angle and currents, so a fixed threshold gives far too many false alarms in some places and misses ships in others. CFAR compares each pixel (the *cell under test*) with an estimate of the *local* clutter. That estimate comes from a ring of background pixels, with a *guard* window between them so the target does not inflate its own background.
- **The threshold.** It is the background estimate times a multiplier chosen so that, *if the clutter model is right*, the probability of a false alarm per pixel is a fixed `pfa`. For multi-looked intensity, clutter is roughly Gamma with shape equal to the equivalent number of looks (ENL, about 4.4 for Sentinel-1 IW GRDH). `cfar_multiplier()` takes the multiplier from the Gamma survival function.
- **CA-CFAR (cell averaging).** The background is the mean of the ring. It is optimal in homogeneous clutter, but it raises the threshold near another ship (masking) and at clutter edges such as coastlines or wind fronts.
- **GO-CFAR (greatest of).** Split the ring into halves (leading and lagging, or four sides) and use the *largest* mean. Fewer false alarms at clutter edges, at the price of more masking of close targets.
- **SO-CFAR (smallest of)** does the opposite: better for targets close together, worse at edges.
- **OS-CFAR (ordered statistic).** Use the *k*-th ranked background value, for example the 75th percentile, instead of the mean. Robust to a few bright interfering targets in the ring, which suits busy waters. It is slower because the values must be sorted.
- **What breaks CFAR.** Heavy-tailed clutter (K-distribution in rough seas), so the Gamma model gives too many false alarms. Azimuth ambiguities ("ghost ships"). Land left in the background, which is why the code takes a `land_mask`.
</details>

### 1.2 ●● Check the false-alarm rate against theory

The CFAR promise is "a fraction `pfa` of clutter pixels will exceed the threshold".

1. Make a scene with **no ships**: `make_sar_scene(n_ships=0, seed=4)`. (The function always adds four small platforms. Mask them out, or accept a handful of true detections.)
2. Run `ca_cfar()` at `pfa` values of 1e-2, 1e-3 and 1e-4. Count the detected sea pixels and divide by the number of sea pixels.
3. Does the measured rate match `pfa`? Repeat with `enl=1.0` in `ca_cfar` while the scene keeps ENL 4.4. What happens, and why does using the wrong clutter model matter on real data?

<details><summary>Hint</summary>

With the right ENL the measured rate should be close to `pfa` away from the coast and the wind gradient. With ENL set too low, the threshold rises (a heavier tail is assumed), so false alarms fall but faint ships are missed. In real data, the ENL varies with the product and the sea state, so measure it on ship-free water patches: ENL = mean² / variance.
</details>

### 1.3 ●●● Implement GO-CFAR and OS-CFAR

Write `go_cfar()` and `os_cfar()` next to `ca_cfar()`.

1. For GO-CFAR, compute the means of four quadrants of the ring with `scipy.ndimage.uniform_filter` and take the maximum.
2. For OS-CFAR, use `scipy.ndimage.generic_filter` with a ring-shaped footprint and `np.percentile`. It is slow, so test it on a 200 × 200 scene.
3. For the multiplier, use simulation: draw a large Gamma(ENL) sample and find the threshold that gives `pfa` for your statistic.
4. Compare the three detectors near the coastline and near pairs of close ships.

---

## 2. Multi-sensor fusion

### 2.1 ● How would you combine Sentinel-1 and Sentinel-2 to detect small objects? What if one sensor is missing or poor?

*Look at:* `rx_detector()` in [`optical.py`](src/smallobj/optical.py), `match_detections()` in [`fusion.py`](src/smallobj/fusion.py).

<details><summary>Answer sketch</summary>

- **What each sensor offers.** SAR works day and night, through cloud, and is very sensitive to metal hulls. Optical gives colour and spectral information: wakes, oil sheen, the difference between a boat and a rock or a whitecap.
- **Three levels of fusion:**
  - *Decision level* (what the repo does): detect in each sensor separately, then associate the detections. `match_detections()` uses the Hungarian algorithm for a globally optimal one-to-one matching within a distance gate.
  - *Feature level:* stack per-object features from both sensors into one classifier.
  - *Pixel level:* co-register and stack the images. This is hard, because the geometries and resolutions differ.
- **Time.** Sentinel-1 and Sentinel-2 rarely pass at the same moment. Ships move about 10-20 km in an hour, so either match only near-simultaneous passes, or predict positions forward using AIS speed and heading before matching.
- **Missing or poor data:**
  - Clouds over the optical image: rely on SAR and record that the optical check was not possible. Do not count it as "optical says no ship".
  - Rough sea in the radar image: raise the CFAR `pfa` margin, or flag low confidence.
  - Keep a per-detection *evidence record* (which sensors saw it, which could have) instead of one fused score.
- **AIS.** A SAR detection with no matching AIS transmission is a *candidate* dark vessel, not proof. AIS coverage and timestamps have gaps too.
</details>

### 2.2 ●● Why Mahalanobis distance for RX, and what changes with `local_window`?

<details><summary>Answer sketch</summary>

RX measures how unusual a pixel's spectrum is relative to the background *covariance*. Correlated bands, such as green and red over water, do not inflate the score twice, and a small deviation in a band that is usually very stable counts for more. Under a Gaussian background the score is about chi-square with as many degrees of freedom as there are bands, which gives a principled threshold. The global version uses one background for the whole scene, so a scene with water, land and cloud produces anomalies everywhere. The local version subtracts a local mean, which handles heterogeneous scenes better, but objects larger than the window start to bias their own background.
</details>

---

## 3. Telling ships from clutter

### 3.1 ● How would you distinguish a real ship from sea clutter, noise or radar artefacts?

*Look at:* `extract_objects()` in [`objects.py`](src/smallobj/objects.py), and the "Tips for real data" section of the README.

<details><summary>Answer sketch</summary>

- **Shape.** Ships are elongated: the `elongation` feature (length over width from second moments) is typically 4-10. Speckle spikes are single pixels, and platforms and buoys are compact.
- **Size.** `min_pixels` removes isolated speckle. Size estimates from 10 m GRD are biased by sidelobes, so calibrate them against AIS lengths.
- **Polarisation.** Ships are bright in VV and moderately bright in VH. The `vh_vv_ratio_db` separates them from some sea features and from ambiguities.
- **Context:**
  - azimuth ambiguities appear at a predictable offset along track from a bright target, with a fraction of its brightness;
  - wind turbines and platforms do not move between dates (persistence check);
  - wakes support a moving vessel.
- **Learning.** With labelled examples (AIS matches as weak labels), train a classifier on these features. Validate it on *other scenes and dates*, not random objects from the same scene. Expect class imbalance and report precision and recall, not accuracy.
</details>

### 3.2 ●● Sweep the threshold and plot the trade-off

Using the synthetic SAR scene, loop over `pfa` from 1e-3 to 1e-9.

1. Call `extract_objects(det, {"vv": s["vv"], "vh": s["vh"]})`, then `match_detections(objects, s["truth"], max_dist=5)`.
2. Plot hits, false alarms and misses.
3. Then set `min_pixels=1` and repeat.

What does the size filter do to the false alarms, and what does it cost for the smallest ships?

---

## 4. Going further

- ●●● **Real data.** Use `io.search()` for a Sentinel-1 GRD scene over a busy strait. Calibrate to σ⁰, mask land with a buffered coastline, run CFAR, and compare with AIS. Write detections with `geoout.write_vector()` and inspect them in QGIS.
- ●●● **Ambiguity filter.** Implement a check that flags detections at the expected azimuth-ambiguity offset from a much brighter target.
- ●●● **Ethics.** "Dark vessel" lists can lead to accusations against crews and companies. What evidence and caveats should accompany a published list? How do AIS coverage gaps (satellite versus terrestrial reception) create false "dark" events?

## Further reading

The references in the [README](README.md#references): Crisp (2004) for a review of SAR ship detection and CFAR design, Reed & Yu (1990) for RX, Kuhn (1955) for the Hungarian algorithm, Paolo et al. (2024) for global vessel and infrastructure mapping with Sentinel-1/2, and ESA's Sentinel-1 GRD technical guide for ENL values.
