# Calibration session — film_base_nn

- comment: NN film base (the swept default regime: hidden 16, 5 members, mode radius 0.01 D, bias on): leave-one-roll-out verdict vs the analytical film base + the final model trained on all rolls.
- created: 2026-12-01T01:56:52
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1, 2305-1, 2404-06-1, 2406-07-1, 2410-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's analytical film base; with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=default_nn_crop_and_nn_direct_inversion)
- base preset: default_nn_crop_and_nn_direct_inversion (vignette: default · film_base: default · crop: nn_crop_30Nov2026 · inversion: nn_direct_30Nov2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 265.68s (prep 0.12s)
- objective: 0.1776 (analytical base) -> 0.0000 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `default_nn_crop_and_nn_direct_inversion` (its vignette corrects the frames; its analytical film base is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | analytical (frame) | analytical err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0042 | 0.0036 | 0.553 |
| 2510-11-1 | approved_auto DSC_0040 | DSC_0040 | 0.0024 | 0.0089 | 0.636 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0063 | 0.0046 | 0.905 |
| 2512-2601-1 | approved_auto DSC_0001 | DSC_0001 | 0.0042 | 0.0033 | 0.417 |
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0023 | 0.0030 | 0.483 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0048 | 0.0036 | 0.533 |
| 2406-07-1 | override DSC_0001 | DSC_0002 | 0.0106 | 0.0072 | 0.69 |
| 2410-1 | override DSC_0001 | DSC_0030 | 0.1976 ✗ | 0.0092 | 0.307 |

**Verdict: ADOPT** — wrong rolls 1 (analytical) -> 0 (NN), newly wrong 0; median error 0.0045 -> 0.0041 D; max 0.1976 -> 0.0092 D.

Final model (all rolls), IN-SAMPLE for reference:

| roll | approved base | analytical (frame) | analytical err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0042 | 0.0031 | 0.631 |
| 2510-11-1 | approved_auto DSC_0040 | DSC_0040 | 0.0024 | 0.0084 | 0.648 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0063 | 0.0042 | 0.881 |
| 2512-2601-1 | approved_auto DSC_0001 | DSC_0001 | 0.0042 | 0.0043 | 0.642 |
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0023 | 0.0018 | 0.601 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0048 | 0.0034 | 0.594 |
| 2406-07-1 | override DSC_0001 | DSC_0002 | 0.0106 | 0.0066 | 0.664 |
| 2410-1 | override DSC_0001 | DSC_0030 | 0.1976 ✗ | 0.0014 | 0.374 |

Final model bias (log10 R, G, B): +0.0076, +0.0048, +0.0098

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 8
- wrong_rolls: 0
- base_wrong_rolls: 1
- new_wrong_rolls: 0
- objective: 0.0000
- base_objective: 0.1776
- median_error_d: 0.0041
- base_median_error_d: 0.0045
- max_error_d: 0.0092
- base_max_error_d: 0.1976
- base_tol_d: 0.0200
- scored: out-of-fold (held-out)
- verdict: ADOPT

## Per-roll

### 2506-1  (prep 0.02s)
```
{
  "n": 1,
  "error_d": 0.0036,
  "right": true,
  "base_error_d": 0.0042,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2510-11-1  (prep 0.02s)
```
{
  "n": 1,
  "error_d": 0.0089,
  "right": true,
  "base_error_d": 0.0024,
  "approved": "DSC_0040",
  "approved_source": "approved_auto"
}
```
### 2511-12-1  (prep 0.02s)
```
{
  "n": 1,
  "error_d": 0.0046,
  "right": true,
  "base_error_d": 0.0063,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2512-2601-1  (prep 0.02s)
```
{
  "n": 1,
  "error_d": 0.0033,
  "right": true,
  "base_error_d": 0.0042,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2305-1  (prep 0.01s)
```
{
  "n": 1,
  "error_d": 0.003,
  "right": true,
  "base_error_d": 0.0023,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2404-06-1  (prep 0.01s)
```
{
  "n": 1,
  "error_d": 0.0036,
  "right": true,
  "base_error_d": 0.0048,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2406-07-1  (prep 0.01s)
```
{
  "n": 1,
  "error_d": 0.0072,
  "right": true,
  "base_error_d": 0.0106,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 0.01s)
```
{
  "n": 1,
  "error_d": 0.0092,
  "right": true,
  "base_error_d": 0.1976,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```

## Worst frames (find where to look)

| roll | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0001 | override | re-measured | DSC_0030 | 0.1976 | False | [26.8512, 15.3046, 8.9421] | [20.2222, 10.5889, 5.6735] | 0.0092 | True | [26.5005, 15.0709, 8.754] | 0.3070 |
| 2510-11-1 | DSC_0040 | approved_auto | re-measured | DSC_0040 | 0.0024 | True | [84.5347, 46.2777, 26.935] | [84.1194, 46.0249, 26.8771] | 0.0089 | True | [85.3972, 47.2305, 27.1196] | 0.6360 |
| 2406-07-1 | DSC_0001 | override | re-measured | DSC_0002 | 0.0106 | True | [27.7424, 15.2915, 9.1687] | [27.54, 14.923, 9.2191] | 0.0072 | True | [28.1632, 15.4403, 9.3216] | 0.6900 |
| 2511-12-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0063 | True | [86.6121, 48.1799, 26.5356] | [85.3688, 47.5874, 26.2607] | 0.0046 | True | [86.7516, 48.6923, 26.6512] | 0.9050 |
| 2506-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0042 | True | [101.7272, 57.7018, 30.5733] | [100.7373, 57.218, 30.3659] | 0.0036 | True | [100.8847, 57.5581, 30.431] | 0.5530 |
| 2404-06-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0048 | True | [26.718, 15.0635, 8.6933] | [26.4282, 14.8987, 8.618] | 0.0036 | True | [26.4952, 14.9946, 8.6433] | 0.5330 |
| 2512-2601-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0042 | True | [94.7875, 44.7953, 27.7764] | [93.8766, 44.4455, 27.5865] | 0.0033 | True | [94.0769, 44.7235, 27.9401] | 0.4170 |
| 2305-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0023 | True | [26.162, 14.5342, 10.8489] | [26.0217, 14.492, 10.8092] | 0.0030 | True | [26.1229, 14.4344, 10.8385] | 0.4830 |
