# Calibration session — film_base_nn

- comment: diagnosis of retrain chain 05Dec2026: nn_base_01Dec2026 on the OLD vignette (default), to compare with the re-fitted vignette_05Dec2026
- created: 2026-12-05T00:31:42
- git commit: 89b0c0a
- rolls: 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: evaluate(nn_base_01Dec2026, base=default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion)
- base preset: default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion (vignette: default · film_base: nn_base_01Dec2026 · crop: nn_crop_01Dec2026_bw_mono04Dec · inversion: nn_direct_01Dec2026)
- wall time: 139.73s (prep 139.31s)
- objective: 0.0000 (analytical base) -> 0.0000 (this session)

## NN film base — evaluate

- base preset: `default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- scoring: worst-channel density error vs your approved base; right within 0.02 D

Evaluated model `C:\Users\ilyap\AppData\Local\darktable\lua\ilya\auto_negadoctor\presets\stages\film_base\nn_base_01Dec2026` (in-sample if these rolls were in its training set).

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0018 | 0.0018 | 0.601 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0034 | 0.0034 | 0.594 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0066 | 0.0066 | 0.664 |
| 2410-1 | override DSC_0001 | DSC_0001 | 0.0014 | 0.0014 | 0.374 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0031 | 0.0031 | 0.631 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0182 | 0.0182 | 0.648 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0042 | 0.0042 | 0.881 |
| 2512-2601-1 | approved_auto DSC_0001 | DSC_0021 | 0.0043 | 0.0043 | 0.642 |


## Aggregate (all rolls)

- n_rolls: 8
- wrong_rolls: 0
- base_wrong_rolls: 0
- new_wrong_rolls: 0
- objective: 0.0000
- base_objective: 0.0000
- median_error_d: 0.0038
- base_median_error_d: 0.0038
- max_error_d: 0.0182
- base_max_error_d: 0.0182
- base_tol_d: 0.0200
- scored: evaluate

## Per-roll

### 2305-1  (prep 13.66s)
```
{
  "n": 1,
  "error_d": 0.0018,
  "right": true,
  "base_error_d": 0.0018,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2404-06-1  (prep 13.88s)
```
{
  "n": 1,
  "error_d": 0.0034,
  "right": true,
  "base_error_d": 0.0034,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2406-07-1  (prep 13.76s)
```
{
  "n": 1,
  "error_d": 0.0066,
  "right": true,
  "base_error_d": 0.0066,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 13.33s)
```
{
  "n": 1,
  "error_d": 0.0014,
  "right": true,
  "base_error_d": 0.0014,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 14.68s)
```
{
  "n": 1,
  "error_d": 0.0031,
  "right": true,
  "base_error_d": 0.0031,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2510-11-1  (prep 15.22s)
```
{
  "n": 1,
  "error_d": 0.0182,
  "right": true,
  "base_error_d": 0.0182,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 13.65s)
```
{
  "n": 1,
  "error_d": 0.0042,
  "right": true,
  "base_error_d": 0.0042,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2512-2601-1  (prep 13.24s)
```
{
  "n": 1,
  "error_d": 0.0043,
  "right": true,
  "base_error_d": 0.0043,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```

## Worst frames (find where to look)

| roll | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2510-11-1 | DSC_0002 | override | re-measured | DSC_0039 | 0.0182 | True | [85.1443, 47.1774, 25.9636] | [85.3564, 47.1786, 27.0718] | 0.0182 | True | [85.3564, 47.1786, 27.0718] | 0.6480 |
| 2406-07-1 | DSC_0001 | override | re-measured | DSC_0001 | 0.0066 | True | [27.7424, 15.2915, 9.1687] | [28.1365, 15.4143, 9.3095] | 0.0066 | True | [28.1365, 15.4143, 9.3095] | 0.6640 |
| 2512-2601-1 | DSC_0001 | approved_auto | re-measured | DSC_0021 | 0.0043 | True | [94.7875, 44.7953, 27.7764] | [93.8432, 44.5964, 27.7999] | 0.0043 | True | [93.8432, 44.5964, 27.7999] | 0.6420 |
| 2511-12-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0042 | True | [86.6121, 48.1799, 26.5356] | [86.6893, 48.6471, 26.6106] | 0.0042 | True | [86.6893, 48.6471, 26.6106] | 0.8810 |
| 2404-06-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0034 | True | [26.718, 15.0635, 8.6933] | [26.5124, 15.01, 8.6494] | 0.0034 | True | [26.5124, 15.01, 8.6494] | 0.5940 |
| 2506-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0031 | True | [101.7272, 57.7018, 30.5733] | [100.9967, 57.65, 30.4541] | 0.0031 | True | [100.9967, 57.65, 30.4541] | 0.6310 |
| 2305-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0018 | True | [26.162, 14.5342, 10.8489] | [26.1458, 14.4726, 10.8398] | 0.0018 | True | [26.1458, 14.4726, 10.8398] | 0.6010 |
| 2410-1 | DSC_0001 | override | re-measured | DSC_0001 | 0.0014 | True | [26.8512, 15.3046, 8.9421] | [26.8679, 15.3183, 8.9127] | 0.0014 | True | [26.8679, 15.3183, 8.9127] | 0.3740 |
