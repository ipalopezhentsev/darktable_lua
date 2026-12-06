# Calibration session — film_base_nn

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 05Dec2026, step 2 (film_base) on chain_05Dec2026_1_vignette
- created: 2026-12-05T00:23:35
- git commit: 89b0c0a
- rolls: 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=chain_05Dec2026_1_vignette)
- base preset: chain_05Dec2026_1_vignette (vignette: vignette_05Dec2026 · film_base: nn_base_01Dec2026 · crop: nn_crop_01Dec2026_bw_mono04Dec · inversion: nn_direct_01Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 406.35s (prep 172.38s)
- objective: 0.0000 (analytical base) -> 0.0006 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026_1_vignette` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0033 | 0.0025 | 0.413 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0025 | 0.0018 | 0.527 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0017 | 0.0014 | 0.837 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0079 | 0.0068 | 0.367 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0032 | 0.0019 | 0.573 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0184 | 0.0206 ✗ | 0.632 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0042 | 0.0040 | 0.926 |
| 2512-2601-1 | approved_auto DSC_0001 | DSC_0021 | 0.0046 | 0.0033 | 0.535 |

**Verdict: DO NOT ADOPT** — wrong rolls 0 (baseline) -> 1 (NN), newly wrong 1; median error 0.0037 -> 0.0029 D; max 0.0184 -> 0.0206 D.

Final model (all rolls), IN-SAMPLE for reference:

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0033 | 0.0023 | 0.508 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0025 | 0.0015 | 0.585 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0017 | 0.0014 | 0.827 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0079 | 0.0007 | 0.394 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0032 | 0.0022 | 0.634 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0184 | 0.0196 | 0.601 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0042 | 0.0038 | 0.909 |
| 2512-2601-1 | approved_auto DSC_0001 | DSC_0021 | 0.0046 | 0.0041 | 0.648 |

Final model bias (log10 R, G, B): +0.0073, +0.0056, +0.0089

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 8
- wrong_rolls: 1
- base_wrong_rolls: 0
- new_wrong_rolls: 1
- objective: 0.0006
- base_objective: 0.0000
- median_error_d: 0.0029
- base_median_error_d: 0.0037
- max_error_d: 0.0206
- base_max_error_d: 0.0184
- base_tol_d: 0.0200
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 21.26s)
```
{
  "n": 1,
  "error_d": 0.0025,
  "right": true,
  "base_error_d": 0.0033,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2404-06-1  (prep 16.96s)
```
{
  "n": 1,
  "error_d": 0.0018,
  "right": true,
  "base_error_d": 0.0025,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2406-07-1  (prep 13.93s)
```
{
  "n": 1,
  "error_d": 0.0014,
  "right": true,
  "base_error_d": 0.0017,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 13.92s)
```
{
  "n": 1,
  "error_d": 0.0068,
  "right": true,
  "base_error_d": 0.0079,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 15.69s)
```
{
  "n": 1,
  "error_d": 0.0019,
  "right": true,
  "base_error_d": 0.0032,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2510-11-1  (prep 18.91s)
```
{
  "n": 1,
  "error_d": 0.0206,
  "right": false,
  "base_error_d": 0.0184,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 14.82s)
```
{
  "n": 1,
  "error_d": 0.004,
  "right": true,
  "base_error_d": 0.0042,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2512-2601-1  (prep 12.94s)
```
{
  "n": 1,
  "error_d": 0.0033,
  "right": true,
  "base_error_d": 0.0046,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```

## Worst frames (find where to look)

| roll | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2510-11-1 | DSC_0002 | override | re-measured | DSC_0039 | 0.0184 | True | [85.0527, 47.1262, 25.9335] | [85.3036, 47.1845, 27.0528] | 0.0206 | False | [85.6401, 47.2753, 27.1936] | 0.6320 |
| 2410-1 | DSC_0001 | override | re-measured | DSC_0002 | 0.0079 | True | [26.8261, 15.2904, 8.9332] | [26.5058, 15.0646, 8.7718] | 0.0068 | True | [26.5458, 15.0532, 8.8004] | 0.3670 |
| 2511-12-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0042 | True | [86.6121, 48.1799, 26.5356] | [86.6893, 48.6471, 26.6106] | 0.0040 | True | [86.8886, 48.6249, 26.7059] | 0.9260 |
| 2512-2601-1 | DSC_0001 | approved_auto | re-measured | DSC_0021 | 0.0046 | True | [94.7132, 44.7593, 27.7508] | [93.714, 44.54, 27.7414] | 0.0033 | True | [94.0059, 44.5981, 27.8357] | 0.5350 |
| 2305-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0033 | True | [26.1232, 14.5117, 10.8305] | [26.1029, 14.5171, 10.7491] | 0.0025 | True | [26.1715, 14.5149, 10.7683] | 0.4130 |
| 2506-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0032 | True | [101.6127, 57.6342, 30.5339] | [100.8606, 57.6282, 30.3718] | 0.0019 | True | [101.1806, 57.6462, 30.4962] | 0.5730 |
| 2404-06-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0025 | True | [26.6426, 15.0198, 8.6675] | [26.491, 15.0168, 8.6296] | 0.0018 | True | [26.5315, 15.0154, 8.6588] | 0.5270 |
| 2406-07-1 | DSC_0001 | override | re-measured | DSC_0001 | 0.0017 | True | [28.0861, 15.4801, 9.2852] | [28.0171, 15.427, 9.2498] | 0.0014 | True | [28.0381, 15.4293, 9.2679] | 0.8370 |
