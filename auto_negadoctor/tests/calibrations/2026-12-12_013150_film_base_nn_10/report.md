# Calibration session — film_base_nn

- comment: new B&W GT roll 2112-2201-1 (PrimeFilm XEs scanner); verdict mode, no adopt-all — retrain chain 12Dec2026, step 2 (film_base) on chain_10Dec2026_orient
- created: 2026-12-12T01:25:30
- git commit: 18af9b4
- rolls: 1905-1, 2112-2201-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=chain_10Dec2026_orient)
- base preset: chain_10Dec2026_orient (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_10Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 380.12s (prep 161.41s)
- objective: 0.0033 (baseline: the base preset's own result) -> 0.0044 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `chain_10Dec2026_orient` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | override DSC_0001 | DSC_0001 | 0.0012 † | 0.0012 | 0.383 |
| 2404-06-1 | override DSC_0001 | DSC_0001 | 0.0001 † | 0.0001 | 0.477 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0089 † | 0.0089 | 0.845 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0071 † | 0.0071 | 0.308 |
| 2506-1 | override DSC_0002 | DSC_0002 | 0.0004 † | 0.0004 | 0.488 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0244 ✗ † | 0.0244 ✗ | 0.63 |
| 2511-12-1 | override DSC_0002 | DSC_0002 | 0.0002 † | 0.0002 | 0.904 |
| 2512-2601-1 | override DSC_0001 | DSC_0001 | 0.0093 † | 0.0093 | 0.489 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-10_003640_film_base_nn_09` (live in-sample 0.0002 D)
- 2404-06-1: from `2026-12-10_003640_film_base_nn_09` (live in-sample 0.0001 D)
- 2406-07-1: from `2026-12-10_003640_film_base_nn_09` (live in-sample 0.0088 D)
- 2410-1: from `2026-12-10_003640_film_base_nn_09` (live in-sample 0.0068 D)
- 2506-1: from `2026-12-10_003640_film_base_nn_09` (live in-sample 0.0001 D)
- 2510-11-1: from `2026-12-10_003640_film_base_nn_09` (live in-sample 0.0233 D)
- 2511-12-1: from `2026-12-10_003640_film_base_nn_09` (live in-sample 0.0002 D)
- 2512-2601-1: from `2026-12-10_003640_film_base_nn_09` (live in-sample 0.0091 D)

**Verdict: ADOPT** — wrong rolls 1 (baseline) -> 1 (NN), newly wrong 0; median error 0.0042 -> 0.0042 D; max 0.0244 -> 0.0244 D.

Final model (all rolls), IN-SAMPLE for reference:

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | override DSC_0001 | DSC_0001 | 0.0002 | 0.0002 | 0.489 |
| 2404-06-1 | override DSC_0001 | DSC_0001 | 0.0001 | 0.0001 | 0.541 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0088 | 0.0088 | 0.808 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0068 | 0.0068 | 0.414 |
| 2506-1 | override DSC_0002 | DSC_0002 | 0.0001 | 0.0001 | 0.585 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0233 ✗ | 0.0233 ✗ | 0.592 |
| 2511-12-1 | override DSC_0002 | DSC_0002 | 0.0002 | 0.0002 | 0.896 |
| 2512-2601-1 | override DSC_0001 | DSC_0001 | 0.0091 | 0.0091 | 0.707 |

Final model bias (log10 R, G, B): +0.0071, +0.0053, +0.0088

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 8
- wrong_rolls: 1
- base_wrong_rolls: 1
- new_wrong_rolls: 0
- objective: 0.0044
- base_objective: 0.0044
- median_error_d: 0.0042
- base_median_error_d: 0.0042
- max_error_d: 0.0244
- base_max_error_d: 0.0244
- base_tol_d: 0.0200
- scored: out-of-fold (held-out)
- verdict: ADOPT

## Per-roll

### 2305-1  (prep 14.59s)
```
{
  "n": 1,
  "error_d": 0.0012,
  "right": true,
  "base_error_d": 0.0012,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2404-06-1  (prep 13.45s)
```
{
  "n": 1,
  "error_d": 0.0001,
  "right": true,
  "base_error_d": 0.0001,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2406-07-1  (prep 13.51s)
```
{
  "n": 1,
  "error_d": 0.0089,
  "right": true,
  "base_error_d": 0.0089,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 13.01s)
```
{
  "n": 1,
  "error_d": 0.0071,
  "right": true,
  "base_error_d": 0.0071,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 13.87s)
```
{
  "n": 1,
  "error_d": 0.0004,
  "right": true,
  "base_error_d": 0.0004,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2510-11-1  (prep 14.47s)
```
{
  "n": 1,
  "error_d": 0.0244,
  "right": false,
  "base_error_d": 0.0244,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 13.36s)
```
{
  "n": 1,
  "error_d": 0.0002,
  "right": true,
  "base_error_d": 0.0002,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2512-2601-1  (prep 12.87s)
```
{
  "n": 1,
  "error_d": 0.0093,
  "right": true,
  "base_error_d": 0.0093,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```

## Worst frames (find where to look)

| roll | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass | gt_digest | fold_model | base_error_d_insample | base_from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2510-11-1 | DSC_0002 | override | as shown | DSC_0039 | 0.0244 | False | [83.9448, 46.5501, 25.7028] | [85.4938, 47.1791, 27.1219] | 0.0244 | False | [85.6068, 47.228, 27.1855] | 0.6300 | a75e09daf017f5eb | folds/2510-11-1 | 0.0233 | 2026-12-10_003640_film_base_nn_09 |
| 2512-2601-1 | DSC_0001 | override | as shown | DSC_0001 | 0.0093 | True | [96.0447, 45.4682, 28.2472] | [94.0607, 44.6214, 27.8512] | 0.0093 | True | [94.0131, 44.5526, 27.8474] | 0.4890 | 12a3f45ef5e0cf3c | folds/2512-2601-1 | 0.0091 | 2026-12-10_003640_film_base_nn_09 |
| 2406-07-1 | DSC_0001 | override | as shown | DSC_0001 | 0.0089 | True | [27.503, 15.1642, 9.1046] | [28.0635, 15.4255, 9.2776] | 0.0089 | True | [28.0709, 15.4335, 9.2786] | 0.8450 | 2b10e40d815c4ef7 | folds/2406-07-1 | 0.0088 | 2026-12-10_003640_film_base_nn_09 |
| 2410-1 | DSC_0001 | override | as shown | DSC_0002 | 0.0071 | True | [27.0356, 15.4332, 9.0629] | [26.9076, 15.3068, 8.9224] | 0.0071 | True | [26.9089, 15.3041, 8.9152] | 0.3080 | 9e7d250a0cc2cf8f | folds/2410-1 | 0.0068 | 2026-12-10_003640_film_base_nn_09 |
| 2305-1 | DSC_0001 | override | as shown | DSC_0001 | 0.0012 | True | [26.1431, 14.5285, 10.7745] | [26.1468, 14.5228, 10.7793] | 0.0012 | True | [26.1332, 14.4875, 10.7815] | 0.3830 | 95215747780f01ce | folds/2305-1 | 0.0002 | 2026-12-10_003640_film_base_nn_09 |
| 2506-1 | DSC_0002 | override | as shown | DSC_0002 | 0.0004 | True | [101.1087, 57.6414, 30.4774] | [101.0836, 57.6377, 30.4742] | 0.0004 | True | [101.0399, 57.6978, 30.4651] | 0.4880 | ae8ff4becbad12c5 | folds/2506-1 | 0.0001 | 2026-12-10_003640_film_base_nn_09 |
| 2511-12-1 | DSC_0002 | override | as shown | DSC_0002 | 0.0002 | True | [86.8221, 48.6049, 26.6879] | [86.8377, 48.6278, 26.6907] | 0.0002 | True | [86.8577, 48.631, 26.6965] | 0.9040 | d26a7aa740714345 | folds/2511-12-1 | 0.0002 | 2026-12-10_003640_film_base_nn_09 |
| 2404-06-1 | DSC_0001 | override | as shown | DSC_0001 | 0.0001 | True | [26.5522, 15.0179, 8.6634] | [26.5485, 15.0189, 8.6618] | 0.0001 | True | [26.5457, 15.0185, 8.6613] | 0.4770 | 1f0ec436f26bd203 | folds/2404-06-1 | 0.0001 | 2026-12-10_003640_film_base_nn_09 |
