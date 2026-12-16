# Calibration session — film_base_nn

- comment: Full from-scratch retrain on all 14 GT rolls re-saved 2026-12-13..16 (bias + shadow colour point approach; new scanner colour roll 2208-1). Vignette check: a flat film-scanner roll is no rejection (fixed 2026-12-16) — retrain chain 16Dec2026, step 2 (film_base) on chain_12Dec2026
- created: 2026-12-16T02:31:03
- git commit: cc74bfe
- rolls: 1905-1, 2112-2201-1, 2208-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=chain_12Dec2026)
- base preset: chain_12Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_12Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 520.14s (prep 231.15s)
- objective: 0.0033 (baseline: the base preset's own result) -> 0.0593 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `chain_12Dec2026` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- B&W rolls: scored in the model's B&W mode (one correction on every channel) and counted in the verdict; the network trains on the colour rolls only, so every model is held out on them (train_bw=0)
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 1905-1 (B&W) | override Dslr0089 | Dslr0099 | 0.0022 § | 0.0027 | 0.326 |
| 2112-2201-1 (B&W) | override raw0013 | raw0013 | 0.0000 § | 0.0003 | 1.0 |
| 2208-1 | override raw0000 | raw0000 | 0.0000 | 0.0066 | 0.822 |
| 2209-3 (B&W) | override 2209-3-0013 | 2209-3-0015 | 0.0158 § | 0.0751 ✗ | 0.056 |
| 2305-1 | override DSC_0001 | DSC_0001 | 0.0012 § | 0.0006 | 0.403 |
| 2306-07-1 (B&W) | override DSC_0004 | DSC_0004 | 0.0149 § | 0.0155 | 0.322 |
| 2308-10-1 (B&W) | override DSC_0009 | DSC_0010 | 0.0087 § | 0.0095 | 0.776 |
| 2404-06-1 | override DSC_0001 | DSC_0001 | 0.0001 § | 0.0137 | 0.492 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0089 § | 0.0092 | 0.855 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0071 § | 0.0069 | 0.313 |
| 2506-1 | override DSC_0002 | DSC_0002 | 0.0004 § | 0.0026 | 0.469 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0244 ✗ § | 0.0242 ✗ | 0.626 |
| 2511-12-1 | override DSC_0002 | DSC_0002 | 0.0002 § | 0.0005 | 0.9 |
| 2512-2601-1 | override DSC_0001 | DSC_0001 | 0.0093 § | 0.0084 | 0.587 |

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

**Verdict: DO NOT ADOPT** — wrong rolls 1 (baseline) -> 2 (NN), newly wrong 1; median error 0.0047 -> 0.0076 D; max 0.0244 -> 0.0751 D.

Of which 9 colour roll(s): wrong 1 -> 1, median 0.0012 -> 0.0069 D; 5 B&W (B&W mode) roll(s): wrong 0 -> 1, median 0.0087 -> 0.0095 D.

Final model (all training rolls), IN-SAMPLE for reference — held out on the B&W rolls:

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 1905-1 (B&W) | override Dslr0089 | Dslr0099 | 0.0022 | 0.0027 | 0.326 |
| 2112-2201-1 (B&W) | override raw0013 | raw0013 | 0.0000 | 0.0003 | 1.0 |
| 2208-1 | override raw0000 | raw0000 | 0.0000 | 0.0061 | 0.86 |
| 2209-3 (B&W) | override 2209-3-0013 | 2209-3-0015 | 0.0158 | 0.0751 ✗ | 0.056 |
| 2305-1 | override DSC_0001 | DSC_0001 | 0.0002 | 0.0004 | 0.502 |
| 2306-07-1 (B&W) | override DSC_0004 | DSC_0004 | 0.0149 | 0.0155 | 0.322 |
| 2308-10-1 (B&W) | override DSC_0009 | DSC_0010 | 0.0087 | 0.0095 | 0.776 |
| 2404-06-1 | override DSC_0001 | DSC_0001 | 0.0001 | 0.0002 | 0.537 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0088 | 0.0091 | 0.819 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0068 | 0.0067 | 0.415 |
| 2506-1 | override DSC_0002 | DSC_0002 | 0.0001 | 0.0000 | 0.567 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0233 ✗ | 0.0234 ✗ | 0.595 |
| 2511-12-1 | override DSC_0002 | DSC_0002 | 0.0002 | 0.0004 | 0.895 |
| 2512-2601-1 | override DSC_0001 | DSC_0001 | 0.0091 | 0.0087 | 0.723 |

Final model bias (log10 R, G, B): +0.0068, +0.0050, +0.0086; B&W mode: their mean

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 14
- wrong_rolls: 2
- base_wrong_rolls: 1
- new_wrong_rolls: 1
- objective: 0.0593
- base_objective: 0.0044
- median_error_d: 0.0076
- base_median_error_d: 0.0047
- max_error_d: 0.0751
- base_max_error_d: 0.0244
- base_tol_d: 0.0200
- colour_n_rolls: 9
- colour_wrong_rolls: 1
- colour_base_wrong_rolls: 1
- colour_median_error_d: 0.0069
- colour_base_median_error_d: 0.0012
- bw_n_rolls: 5
- bw_wrong_rolls: 1
- bw_base_wrong_rolls: 0
- bw_median_error_d: 0.0095
- bw_base_median_error_d: 0.0087
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 1905-1  (prep 11.73s)
```
{
  "n": 1,
  "error_d": 0.0027,
  "right": true,
  "base_error_d": 0.0022,
  "bw": true,
  "approved": "Dslr0089",
  "approved_source": "override"
}
```
### 2112-2201-1  (prep 17.8s)
```
{
  "n": 1,
  "error_d": 0.0003,
  "right": true,
  "base_error_d": 0.0,
  "bw": true,
  "approved": "raw0013",
  "approved_source": "override"
}
```
### 2208-1  (prep 65.48s)
```
{
  "n": 1,
  "error_d": 0.0066,
  "right": true,
  "base_error_d": 0.0,
  "bw": false,
  "approved": "raw0000",
  "approved_source": "override"
}
```
### 2209-3  (prep 9.9s)
```
{
  "n": 1,
  "error_d": 0.0751,
  "right": false,
  "base_error_d": 0.0158,
  "bw": true,
  "approved": "2209-3-0013",
  "approved_source": "override"
}
```
### 2305-1  (prep 13.64s)
```
{
  "n": 1,
  "error_d": 0.0006,
  "right": true,
  "base_error_d": 0.0012,
  "bw": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2306-07-1  (prep 11.22s)
```
{
  "n": 1,
  "error_d": 0.0155,
  "right": true,
  "base_error_d": 0.0149,
  "bw": true,
  "approved": "DSC_0004",
  "approved_source": "override"
}
```
### 2308-10-1  (prep 12.26s)
```
{
  "n": 1,
  "error_d": 0.0095,
  "right": true,
  "base_error_d": 0.0087,
  "bw": true,
  "approved": "DSC_0009",
  "approved_source": "override"
}
```
### 2404-06-1  (prep 12.54s)
```
{
  "n": 1,
  "error_d": 0.0137,
  "right": true,
  "base_error_d": 0.0001,
  "bw": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2406-07-1  (prep 12.65s)
```
{
  "n": 1,
  "error_d": 0.0092,
  "right": true,
  "base_error_d": 0.0089,
  "bw": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 12.28s)
```
{
  "n": 1,
  "error_d": 0.0069,
  "right": true,
  "base_error_d": 0.0071,
  "bw": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 13.27s)
```
{
  "n": 1,
  "error_d": 0.0026,
  "right": true,
  "base_error_d": 0.0004,
  "bw": false,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2510-11-1  (prep 13.73s)
```
{
  "n": 1,
  "error_d": 0.0242,
  "right": false,
  "base_error_d": 0.0244,
  "bw": false,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 12.61s)
```
{
  "n": 1,
  "error_d": 0.0005,
  "right": true,
  "base_error_d": 0.0002,
  "bw": false,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2512-2601-1  (prep 12.02s)
```
{
  "n": 1,
  "error_d": 0.0084,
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
| 2209-3 | True | 2209-3-0013 | override | as shown | 2209-3-0015 | 0.0158 | True | [27.3189, 26.3282, 30.9561] | [28.3302, 27.1936, 31.5618] | 0.0751 | False | [32.4789, 31.2852, 36.2711] | 0.0560 | 68242ee0757b9019 | folds/2209-3 | 0.0158 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0158 D |
| 2510-11-1 | False | DSC_0002 | override | as shown | DSC_0039 | 0.0244 | False | [83.9448, 46.5501, 25.7028] | [85.4938, 47.1791, 27.1219] | 0.0242 | False | [85.6244, 47.2471, 27.1772] | 0.6260 | a75e09daf017f5eb | folds/2510-11-1 | 0.0233 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0233 D |
| 2306-07-1 | True | DSC_0004 | override | as shown | DSC_0004 | 0.0149 | True | [27.4466, 26.3656, 32.0745] | [28.249, 27.1025, 33.1949] | 0.0155 | True | [28.2844, 27.1367, 33.2383] | 0.3220 | bda4386864bff81e | folds/2306-07-1 | 0.0149 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0149 D |
| 2404-06-1 | False | DSC_0001 | override | as shown | DSC_0001 | 0.0001 | True | [26.5522, 15.0179, 8.6634] | [26.5485, 15.0189, 8.6618] | 0.0137 | True | [25.9563, 14.553, 8.5531] | 0.4920 | 1f0ec436f26bd203 | folds/2404-06-1 | 0.0001 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0001 D |
| 2308-10-1 | True | DSC_0009 | override | as shown | DSC_0010 | 0.0087 | True | [31.0619, 29.8514, 37.3704] | [31.6312, 30.4578, 36.7271] | 0.0095 | True | [31.686, 30.511, 36.7716] | 0.7760 | add286b95cdc3739 | folds/2308-10-1 | 0.0087 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0087 D |
| 2406-07-1 | False | DSC_0001 | override | as shown | DSC_0001 | 0.0089 | True | [27.503, 15.1642, 9.1046] | [28.0635, 15.4255, 9.2776] | 0.0092 | True | [28.0893, 15.4465, 9.2826] | 0.8550 | 2b10e40d815c4ef7 | folds/2406-07-1 | 0.0088 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0088 D |
| 2512-2601-1 | False | DSC_0001 | override | as shown | DSC_0001 | 0.0093 | True | [96.0447, 45.4682, 28.2472] | [94.0607, 44.6214, 27.8512] | 0.0084 | True | [94.1988, 44.7075, 27.8853] | 0.5870 | 12a3f45ef5e0cf3c | folds/2512-2601-1 | 0.0091 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0091 D |
| 2410-1 | False | DSC_0001 | override | as shown | DSC_0002 | 0.0071 | True | [27.0356, 15.4332, 9.0629] | [26.9076, 15.3068, 8.9224] | 0.0069 | True | [26.9213, 15.3087, 8.9192] | 0.3130 | 9e7d250a0cc2cf8f | folds/2410-1 | 0.0068 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0068 D |
| 2208-1 | False | raw0000 | override | as shown | raw0000 | 0.0000 | True | [0.8978, 0.432, 0.1894] | [0.8978, 0.432, 0.1894] | 0.0066 | True | [0.8869, 0.4274, 0.1866] | 0.8220 | 2adbe4d03c8f12ae | folds/2208-1 | None | None | None | None |
| 1905-1 | True | Dslr0089 | override | as shown | Dslr0099 | 0.0022 | True | [0.2828, 0.2828, 0.3014] | [0.2833, 0.2823, 0.3029] | 0.0027 | True | [0.2836, 0.2826, 0.3033] | 0.3260 | 5416285315526550 | folds/1905-1 | 0.0022 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0022 D |
| 2506-1 | False | DSC_0002 | override | as shown | DSC_0002 | 0.0004 | True | [101.1087, 57.6414, 30.4774] | [101.0836, 57.6377, 30.4742] | 0.0026 | True | [101.229, 57.8509, 30.661] | 0.4690 | ae8ff4becbad12c5 | folds/2506-1 | 0.0001 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0001 D |
| 2305-1 | False | DSC_0001 | override | as shown | DSC_0001 | 0.0012 | True | [26.1431, 14.5285, 10.7745] | [26.1468, 14.5228, 10.7793] | 0.0006 | True | [26.1529, 14.5079, 10.7861] | 0.4030 | 95215747780f01ce | folds/2305-1 | 0.0002 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0002 D |
| 2511-12-1 | False | DSC_0002 | override | as shown | DSC_0002 | 0.0002 | True | [86.8221, 48.6049, 26.6879] | [86.8377, 48.6278, 26.6907] | 0.0005 | True | [86.9053, 48.6627, 26.7035] | 0.9000 | d26a7aa740714345 | folds/2511-12-1 | 0.0002 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0002 D |
| 2112-2201-1 | True | raw0013 | override | as shown | raw0013 | 0.0000 | True | [1.0127, 1.0128, 1.0126] | [1.0127, 1.0128, 1.0126] | 0.0003 | True | [1.0133, 1.0134, 1.0132] | 1.0000 | 28f34b8ee13ea585 | folds/2112-2201-1 | 0.0000 | 2026-12-12_081438_film_base_nn_11 | 2026-12-12_081438_film_base_nn_11 | 0.0000 D |
