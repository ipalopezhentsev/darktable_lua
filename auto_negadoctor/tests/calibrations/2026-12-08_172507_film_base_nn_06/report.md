# Calibration session — film_base_nn

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 08Dec2026, step 2 (film_base) on chain_06Dec2026
- created: 2026-12-08T17:17:27
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=chain_06Dec2026)
- base preset: chain_06Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_bw_06Dec2026 · inversion: nn_direct_06Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 460.51s (prep 154.48s)
- objective: 0.8506 (analytical base) -> 1.4893 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `chain_06Dec2026` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0070 | 0.3225 ✗ | 0.93 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0084 | 0.0263 ✗ | 0.543 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0015 | 0.0179 | 0.925 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.8706 ✗ | 0.8776 ✗ | 0.477 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0067 | 0.0232 ✗ | 0.834 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0206 ✗ † | 0.0162 | 0.884 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0081 | 0.0201 ✗ | 0.369 |
| 2512-2601-1 | override DSC_0001 | DSC_0021 | 0.0107 | 0.3396 ✗ | 0.6 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2510-11-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0196 D)

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2305-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 313c559e7ff8b704 -> 144cd67ce4be8714)
- 2404-06-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 8648d1fea89eae72 -> 95c668da2a00b5c6)
- 2406-07-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 83044da86e4f4e74 -> afae904f27dfc342)
- 2410-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 4992581ccea9560b -> ac9c6a76efd3057c)
- 2506-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 3d7b3eb6115c37ee -> 829db5136a9b018f)
- 2511-12-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 9153f17e289fb770 -> 3ef55fe092fef386)

**Verdict: DO NOT ADOPT** — wrong rolls 2 (baseline) -> 6 (NN), newly wrong 5; median error 0.0083 -> 0.0248 D; max 0.8706 -> 0.8776 D.

Final model (all rolls), IN-SAMPLE for reference:

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0070 | 0.0057 | 0.879 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0084 | 0.0126 | 0.949 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0015 | 0.0120 | 0.807 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.8706 ✗ | 0.4515 ✗ | 0.996 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0067 | 0.0179 | 0.856 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0196 | 0.0132 | 0.922 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0081 | 0.0140 | 0.828 |
| 2512-2601-1 | override DSC_0001 | DSC_0021 | 0.0107 | 0.0066 | 0.737 |

Final model bias (log10 R, G, B): -0.0065, -0.0130, +0.0043

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 8
- wrong_rolls: 6
- base_wrong_rolls: 2
- new_wrong_rolls: 5
- objective: 1.4893
- base_objective: 0.8512
- median_error_d: 0.0248
- base_median_error_d: 0.0083
- max_error_d: 0.8776
- base_max_error_d: 0.8706
- base_tol_d: 0.0200
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 15.21s)
```
{
  "n": 1,
  "error_d": 0.3225,
  "right": false,
  "base_error_d": 0.007,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2404-06-1  (prep 13.74s)
```
{
  "n": 1,
  "error_d": 0.0263,
  "right": false,
  "base_error_d": 0.0084,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2406-07-1  (prep 14.07s)
```
{
  "n": 1,
  "error_d": 0.0179,
  "right": true,
  "base_error_d": 0.0015,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 13.7s)
```
{
  "n": 1,
  "error_d": 0.8776,
  "right": false,
  "base_error_d": 0.8706,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 15.12s)
```
{
  "n": 1,
  "error_d": 0.0232,
  "right": false,
  "base_error_d": 0.0067,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2510-11-1  (prep 15.34s)
```
{
  "n": 1,
  "error_d": 0.0162,
  "right": true,
  "base_error_d": 0.0206,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 13.9s)
```
{
  "n": 1,
  "error_d": 0.0201,
  "right": false,
  "base_error_d": 0.0081,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2512-2601-1  (prep 13.78s)
```
{
  "n": 1,
  "error_d": 0.3396,
  "right": false,
  "base_error_d": 0.0107,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```

## Worst frames (find where to look)

| roll | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass | gt_digest | base_stale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0001 | override | re-measured | DSC_0002 | 0.8706 | False | [7.5924, 3.0528, 1.204] | [26.8698, 15.2821, 8.9374] | 0.8776 | False | [27.2286, 15.4361, 9.0825] | 0.4770 | ac9c6a76efd3057c | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 4992581ccea9560b -> ac9c6a76efd3057c) |
| 2512-2601-1 | DSC_0001 | override | re-measured | DSC_0021 | 0.0107 | True | [96.1492, 45.5316, 28.3296] | [93.8129, 44.4758, 27.7998] | 0.3396 | False | [45.1896, 20.8313, 16.2416] | 0.6000 | 3ca898e7e05c0663 | None |
| 2305-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0070 | True | [26.5068, 14.7641, 10.9407] | [26.1431, 14.5285, 10.7745] | 0.3225 | False | [14.2227, 7.0265, 5.8312] | 0.9300 | 144cd67ce4be8714 | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 313c559e7ff8b704 -> 144cd67ce4be8714) |
| 2404-06-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0084 | True | [27.0057, 15.2348, 8.8334] | [26.5522, 15.0179, 8.6634] | 0.0263 | False | [25.8987, 14.3404, 8.484] | 0.5430 | 95c668da2a00b5c6 | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 8648d1fea89eae72 -> 95c668da2a00b5c6) |
| 2506-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0067 | True | [102.5404, 58.2182, 30.9484] | [101.1087, 57.6414, 30.4774] | 0.0232 | False | [97.2016, 55.5293, 29.5648] | 0.8340 | 829db5136a9b018f | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 3d7b3eb6115c37ee -> 829db5136a9b018f) |
| 2511-12-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0081 | True | [88.0066, 49.0815, 27.1901] | [86.8221, 48.6049, 26.6879] | 0.0201 | False | [84.0186, 46.8667, 26.3671] | 0.3690 | 3ef55fe092fef386 | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 9153f17e289fb770 -> 3ef55fe092fef386) |
| 2406-07-1 | DSC_0001 | override | re-measured | DSC_0001 | 0.0015 | True | [28.0905, 15.483, 9.2874] | [28.0648, 15.4295, 9.2734] | 0.0179 | True | [29.2736, 16.0513, 9.5564] | 0.9250 | afae904f27dfc342 | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 83044da86e4f4e74 -> afae904f27dfc342) |
| 2510-11-1 | DSC_0002 | override | re-measured | DSC_0039 | 0.0206 | False | [85.0527, 47.1262, 25.9335] | [85.5157, 47.1822, 27.1319] | 0.0162 | True | [85.3193, 46.786, 26.9221] | 0.8840 | c7ad3abfae7e0324 | None |
