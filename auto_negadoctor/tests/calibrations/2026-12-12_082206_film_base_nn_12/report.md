# Calibration session — film_base_nn

- comment: experiment: B&W rolls TRAIN the film-base network too (train_bw=1), 2026-12-12
- created: 2026-12-12T08:14:41
- git commit: 18af9b4
- rolls: 1905-1, 2112-2201-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, train_bw=1, base=chain_12Dec2026)
- base preset: chain_12Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_12Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 444.72s (prep 0.72s)
- objective: 0.0033 (baseline: the base preset's own result) -> 0.2470 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `chain_12Dec2026` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- B&W rolls: scored in the model's B&W mode (one correction on every channel) and counted in the verdict; they TRAIN the network too, with their own correction (train_bw)
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 1905-1 (B&W) | override Dslr0089 | Dslr0099 | 0.0022 § | 0.0021 | 0.317 |
| 2112-2201-1 (B&W) | approved_auto raw0013 | raw0013 | 0.0000 § | 0.0039 | 1.0 |
| 2209-3 (B&W) | override 2209-3-0013 | 2209-3-0015 | 0.0158 § | 0.2604 ✗ | 0.047 |
| 2305-1 | override DSC_0001 | DSC_0001 | 0.0012 § | 0.0173 | 0.375 |
| 2306-07-1 (B&W) | override DSC_0004 | DSC_0004 | 0.0149 § | 0.0245 ✗ | 0.482 |
| 2308-10-1 (B&W) | override DSC_0009 | DSC_0010 | 0.0087 § | 0.0093 | 0.853 |
| 2404-06-1 | override DSC_0001 | DSC_0001 | 0.0001 § | 0.0002 | 0.441 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0089 § | 0.0081 | 0.791 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0071 § | 0.0075 | 0.447 |
| 2506-1 | override DSC_0002 | DSC_0002 | 0.0004 § | 0.0039 | 0.476 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0244 ✗ § | 0.0221 ✗ | 0.609 |
| 2511-12-1 | override DSC_0002 | DSC_0002 | 0.0002 § | 0.0006 | 0.878 |
| 2512-2601-1 | override DSC_0001 | DSC_0001 | 0.0093 § | 0.0103 | 0.75 |

§ held-out baseline on TODAY's ground truth: the base model's own fold model for the roll (trained WITHOUT it) scored on the roll's current ground truth and upstream — the same question the retrain answers:

- 1905-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0022 D)
- 2112-2201-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0000 D)
- 2209-3: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0158 D)
- 2305-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0002 D)
- 2306-07-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0149 D)
- 2308-10-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0087 D)
- 2404-06-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0001 D)
- 2406-07-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0088 D)
- 2410-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0068 D)
- 2506-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0001 D)
- 2510-11-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0233 D)
- 2511-12-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0002 D)
- 2512-2601-1: fold model from `2026-12-12_081438_film_base_nn_11` (live in-sample 0.0091 D)

**Verdict: DO NOT ADOPT** — wrong rolls 1 (baseline) -> 3 (NN), newly wrong 2; median error 0.0071 -> 0.0081 D; max 0.0244 -> 0.2604 D.

Of which 8 colour roll(s): wrong 1 -> 1, median 0.0042 -> 0.0078 D; 5 B&W (B&W mode) roll(s): wrong 0 -> 2, median 0.0087 -> 0.0093 D.

Final model (all training rolls), IN-SAMPLE for reference:

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 1905-1 (B&W) | override Dslr0089 | Dslr0099 | 0.0022 | 0.0016 | 0.437 |
| 2112-2201-1 (B&W) | approved_auto raw0013 | raw0013 | 0.0000 | 0.0032 | 1.0 |
| 2209-3 (B&W) | override 2209-3-0013 | 2209-3-0015 | 0.0158 | 0.0162 | 0.223 |
| 2305-1 | override DSC_0001 | DSC_0001 | 0.0002 | 0.0169 | 0.404 |
| 2306-07-1 (B&W) | override DSC_0004 | DSC_0004 | 0.0149 | 0.0222 ✗ | 0.475 |
| 2308-10-1 (B&W) | override DSC_0009 | DSC_0010 | 0.0087 | 0.0094 | 0.842 |
| 2404-06-1 | override DSC_0001 | DSC_0001 | 0.0001 | 0.0002 | 0.497 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0088 | 0.0081 | 0.755 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0068 | 0.0072 | 0.5 |
| 2506-1 | override DSC_0002 | DSC_0002 | 0.0001 | 0.0002 | 0.611 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0233 ✗ | 0.0215 ✗ | 0.586 |
| 2511-12-1 | override DSC_0002 | DSC_0002 | 0.0002 | 0.0004 | 0.876 |
| 2512-2601-1 | override DSC_0001 | DSC_0001 | 0.0091 | 0.0108 | 0.71 |

Final model bias (log10 R, G, B): +0.0076, +0.0059, +0.0096; B&W bias +0.0102 (every channel)

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 13
- wrong_rolls: 3
- base_wrong_rolls: 1
- new_wrong_rolls: 2
- objective: 0.2470
- base_objective: 0.0044
- median_error_d: 0.0081
- base_median_error_d: 0.0071
- max_error_d: 0.2604
- base_max_error_d: 0.0244
- base_tol_d: 0.0200
- colour_n_rolls: 8
- colour_wrong_rolls: 1
- colour_base_wrong_rolls: 1
- colour_median_error_d: 0.0078
- colour_base_median_error_d: 0.0042
- bw_n_rolls: 5
- bw_wrong_rolls: 2
- bw_base_wrong_rolls: 0
- bw_median_error_d: 0.0093
- bw_base_median_error_d: 0.0087
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 1905-1  (prep 0.05s)
```
{
  "n": 1,
  "error_d": 0.0021,
  "right": true,
  "base_error_d": 0.0022,
  "bw": true,
  "approved": "Dslr0089",
  "approved_source": "override"
}
```
### 2112-2201-1  (prep 0.03s)
```
{
  "n": 1,
  "error_d": 0.0039,
  "right": true,
  "base_error_d": 0.0,
  "bw": true,
  "approved": "raw0013",
  "approved_source": "approved_auto"
}
```
### 2209-3  (prep 0.05s)
```
{
  "n": 1,
  "error_d": 0.2604,
  "right": false,
  "base_error_d": 0.0158,
  "bw": true,
  "approved": "2209-3-0013",
  "approved_source": "override"
}
```
### 2305-1  (prep 0.06s)
```
{
  "n": 1,
  "error_d": 0.0173,
  "right": true,
  "base_error_d": 0.0012,
  "bw": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2306-07-1  (prep 0.06s)
```
{
  "n": 1,
  "error_d": 0.0245,
  "right": false,
  "base_error_d": 0.0149,
  "bw": true,
  "approved": "DSC_0004",
  "approved_source": "override"
}
```
### 2308-10-1  (prep 0.06s)
```
{
  "n": 1,
  "error_d": 0.0093,
  "right": true,
  "base_error_d": 0.0087,
  "bw": true,
  "approved": "DSC_0009",
  "approved_source": "override"
}
```
### 2404-06-1  (prep 0.07s)
```
{
  "n": 1,
  "error_d": 0.0002,
  "right": true,
  "base_error_d": 0.0001,
  "bw": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2406-07-1  (prep 0.07s)
```
{
  "n": 1,
  "error_d": 0.0081,
  "right": true,
  "base_error_d": 0.0089,
  "bw": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 0.07s)
```
{
  "n": 1,
  "error_d": 0.0075,
  "right": true,
  "base_error_d": 0.0071,
  "bw": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 0.06s)
```
{
  "n": 1,
  "error_d": 0.0039,
  "right": true,
  "base_error_d": 0.0004,
  "bw": false,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2510-11-1  (prep 0.05s)
```
{
  "n": 1,
  "error_d": 0.0221,
  "right": false,
  "base_error_d": 0.0244,
  "bw": false,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 0.05s)
```
{
  "n": 1,
  "error_d": 0.0006,
  "right": true,
  "base_error_d": 0.0002,
  "bw": false,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2512-2601-1  (prep 0.05s)
```
{
  "n": 1,
  "error_d": 0.0103,
  "right": true,
  "base_error_d": 0.0093,
  "bw": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```

## Worst frames (find where to look)

| roll | bw | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass | gt_digest | fold_model | base_error_d_insample | base_from | base_refold | base_refold_live |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2209-3 | True | 2209-3-0013 | override | as shown | 2209-3-0015 | 0.0158 | True | [27.3189, 26.3282, 30.9561] | [28.3302, 27.1936, 31.5618] | 0.2604 | False | [48.6352, 47.958, 54.0465] | 0.0470 | 68242ee0757b9019 | folds/2209-3 | 0.0158 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0158 D |
| 2306-07-1 | True | DSC_0004 | override | as shown | DSC_0004 | 0.0149 | True | [27.4466, 26.3656, 32.0745] | [28.249, 27.1025, 33.1949] | 0.0245 | False | [28.8688, 27.6702, 33.933] | 0.4820 | bda4386864bff81e | folds/2306-07-1 | 0.0149 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0149 D |
| 2510-11-1 | False | DSC_0002 | override | as shown | DSC_0039 | 0.0244 | False | [83.9448, 46.5501, 25.7028] | [85.4938, 47.1791, 27.1219] | 0.0221 | False | [85.4805, 47.1228, 27.0471] | 0.6090 | a75e09daf017f5eb | folds/2510-11-1 | 0.0233 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0233 D |
| 2305-1 | False | DSC_0001 | override | as shown | DSC_0001 | 0.0012 | True | [26.1431, 14.5285, 10.7745] | [26.1468, 14.5228, 10.7793] | 0.0173 | True | [25.7224, 13.9609, 10.8684] | 0.3750 | 95215747780f01ce | folds/2305-1 | 0.0002 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0002 D |
| 2512-2601-1 | False | DSC_0001 | override | as shown | DSC_0001 | 0.0093 | True | [96.0447, 45.4682, 28.2472] | [94.0607, 44.6214, 27.8512] | 0.0103 | True | [93.7908, 44.4562, 27.7541] | 0.7500 | 12a3f45ef5e0cf3c | folds/2512-2601-1 | 0.0091 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0091 D |
| 2308-10-1 | True | DSC_0009 | override | as shown | DSC_0010 | 0.0087 | True | [31.0619, 29.8514, 37.3704] | [31.6312, 30.4578, 36.7271] | 0.0093 | True | [31.6777, 30.5003, 36.7102] | 0.8530 | add286b95cdc3739 | folds/2308-10-1 | 0.0087 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0087 D |
| 2406-07-1 | False | DSC_0001 | override | as shown | DSC_0001 | 0.0089 | True | [27.503, 15.1642, 9.1046] | [28.0635, 15.4255, 9.2776] | 0.0081 | True | [28.0166, 15.3887, 9.2751] | 0.7910 | 2b10e40d815c4ef7 | folds/2406-07-1 | 0.0088 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0088 D |
| 2410-1 | False | DSC_0001 | override | as shown | DSC_0002 | 0.0071 | True | [27.0356, 15.4332, 9.0629] | [26.9076, 15.3068, 8.9224] | 0.0075 | True | [26.8745, 15.2815, 8.9074] | 0.4470 | 9e7d250a0cc2cf8f | folds/2410-1 | 0.0068 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0068 D |
| 2112-2201-1 | True | raw0013 | approved_auto | as shown | raw0013 | 0.0000 | True | [1.0127, 1.0127, 1.0127] | [1.0127, 1.0128, 1.0126] | 0.0039 | True | [1.0036, 1.0037, 1.0035] | 1.0000 | 9c34768996600373 | folds/2112-2201-1 | 0.0000 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0000 D |
| 2506-1 | False | DSC_0002 | override | as shown | DSC_0002 | 0.0004 | True | [101.1087, 57.6414, 30.4774] | [101.0836, 57.6377, 30.4742] | 0.0039 | True | [101.6307, 58.1559, 30.4816] | 0.4760 | ae8ff4becbad12c5 | folds/2506-1 | 0.0001 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0001 D |
| 1905-1 | True | Dslr0089 | override | as shown | Dslr0099 | 0.0022 | True | [0.2828, 0.2828, 0.3014] | [0.2833, 0.2823, 0.3029] | 0.0021 | True | [0.283, 0.2821, 0.3029] | 0.3170 | 5416285315526550 | folds/1905-1 | 0.0022 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0022 D |
| 2511-12-1 | False | DSC_0002 | override | as shown | DSC_0002 | 0.0002 | True | [86.8221, 48.6049, 26.6879] | [86.8377, 48.6278, 26.6907] | 0.0006 | True | [86.7971, 48.592, 26.6483] | 0.8780 | d26a7aa740714345 | folds/2511-12-1 | 0.0002 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0002 D |
| 2404-06-1 | False | DSC_0001 | override | as shown | DSC_0001 | 0.0001 | True | [26.5522, 15.0179, 8.6634] | [26.5485, 15.0189, 8.6618] | 0.0002 | True | [26.5495, 15.0148, 8.6668] | 0.4410 | 1f0ec436f26bd203 | folds/2404-06-1 | 0.0001 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0001 D |
