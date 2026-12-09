# Calibration session — film_base_nn

- comment: Rerun of chain 08Dec2026 on all 12 fully-reviewed GT rolls after fixing roll 2410-1 (its fixture TIFFs were a mirrored export of the one annotated in gt_2026-12-07_1740) and the crop trainer's RAM; stops before the inversion (disk: pagefile grew to 64 GB) — retrain chain 08Dec2026b, step 2 (film_base) on chain_06Dec2026
- created: 2026-12-08T20:29:46
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=chain_06Dec2026)
- base preset: chain_06Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_bw_06Dec2026 · inversion: nn_direct_06Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 268.73s (prep 17.92s)
- objective: 0.0000 (analytical base) -> 0.0081 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `chain_06Dec2026` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0070 | 0.0027 | 0.532 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0084 | 0.0016 | 0.72 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0015 | 0.0065 | 0.916 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0080 | 0.0016 | 0.496 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0067 | 0.0009 | 0.729 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0206 ✗ † | 0.0281 ✗ | 0.727 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0081 | 0.0013 | 0.966 |
| 2512-2601-1 | override DSC_0001 | DSC_0021 | 0.0107 | 0.0041 | 0.506 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2510-11-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0196 D)

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2305-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 313c559e7ff8b704 -> 144cd67ce4be8714)
- 2404-06-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 8648d1fea89eae72 -> 95c668da2a00b5c6)
- 2406-07-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 83044da86e4f4e74 -> afae904f27dfc342)
- 2410-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 4992581ccea9560b -> ac9c6a76efd3057c)
- 2506-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 3d7b3eb6115c37ee -> 829db5136a9b018f)
- 2511-12-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 9153f17e289fb770 -> 3ef55fe092fef386)

**Verdict: DO NOT ADOPT** — wrong rolls 1 (baseline) -> 1 (NN), newly wrong 0; median error 0.0080 -> 0.0022 D; max 0.0206 -> 0.0281 D.

Final model (all rolls), IN-SAMPLE for reference:

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0070 | 0.0010 | 0.62 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0084 | 0.0010 | 0.793 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0015 | 0.0064 | 0.91 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0080 | 0.0017 | 0.538 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0067 | 0.0005 | 0.79 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0196 | 0.0277 ✗ | 0.708 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0081 | 0.0009 | 0.968 |
| 2512-2601-1 | override DSC_0001 | DSC_0021 | 0.0107 | 0.0041 | 0.754 |

Final model bias (log10 R, G, B): +0.0019, +0.0013, +0.0021

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 8
- wrong_rolls: 1
- base_wrong_rolls: 1
- new_wrong_rolls: 0
- objective: 0.0081
- base_objective: 0.0006
- median_error_d: 0.0022
- base_median_error_d: 0.0080
- max_error_d: 0.0281
- base_max_error_d: 0.0206
- base_tol_d: 0.0200
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 0.06s)
```
{
  "n": 1,
  "error_d": 0.0027,
  "right": true,
  "base_error_d": 0.007,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2404-06-1  (prep 0.05s)
```
{
  "n": 1,
  "error_d": 0.0016,
  "right": true,
  "base_error_d": 0.0084,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2406-07-1  (prep 0.06s)
```
{
  "n": 1,
  "error_d": 0.0065,
  "right": true,
  "base_error_d": 0.0015,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 17.39s)
```
{
  "n": 1,
  "error_d": 0.0016,
  "right": true,
  "base_error_d": 0.008,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 0.05s)
```
{
  "n": 1,
  "error_d": 0.0009,
  "right": true,
  "base_error_d": 0.0067,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2510-11-1  (prep 0.06s)
```
{
  "n": 1,
  "error_d": 0.0281,
  "right": false,
  "base_error_d": 0.0206,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 0.06s)
```
{
  "n": 1,
  "error_d": 0.0013,
  "right": true,
  "base_error_d": 0.0081,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2512-2601-1  (prep 0.06s)
```
{
  "n": 1,
  "error_d": 0.0041,
  "right": true,
  "base_error_d": 0.0107,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```

## Worst frames (find where to look)

| roll | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass | gt_digest | base_error_d_insample | base_from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2510-11-1 | DSC_0002 | override | re-measured | DSC_0039 | 0.0206 | False | [85.0527, 47.1262, 25.9335] | [85.5157, 47.1822, 27.1319] | 0.0281 | False | [86.9305, 47.7871, 27.6699] | 0.7270 | c7ad3abfae7e0324 | 0.0196 | 2026-12-05_003021_film_base_nn_02 |
| 2406-07-1 | DSC_0001 | override | re-measured | DSC_0001 | 0.0015 | True | [28.0905, 15.483, 9.2874] | [28.0648, 15.4295, 9.2734] | 0.0065 | True | [28.4551, 15.647, 9.4278] | 0.9160 | afae904f27dfc342 | None | None |
| 2512-2601-1 | DSC_0001 | override | re-measured | DSC_0021 | 0.0107 | True | [96.1492, 45.5316, 28.3296] | [93.8129, 44.4758, 27.7998] | 0.0041 | True | [95.2651, 45.1077, 28.3182] | 0.5060 | 3ca898e7e05c0663 | None | None |
| 2305-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0070 | True | [26.5068, 14.7641, 10.9407] | [26.1431, 14.5285, 10.7745] | 0.0027 | True | [26.4784, 14.6735, 10.9567] | 0.5320 | 144cd67ce4be8714 | None | None |
| 2404-06-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0084 | True | [27.0057, 15.2348, 8.8334] | [26.5522, 15.0179, 8.6634] | 0.0016 | True | [26.9103, 15.1794, 8.8059] | 0.7200 | 95c668da2a00b5c6 | None | None |
| 2410-1 | DSC_0001 | override | re-measured | DSC_0002 | 0.0080 | True | [27.1572, 15.4945, 9.087] | [26.9001, 15.2985, 8.9209] | 0.0016 | True | [27.2603, 15.4542, 9.067] | 0.4960 | ac9c6a76efd3057c | None | None |
| 2511-12-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0081 | True | [88.0066, 49.0815, 27.1901] | [86.8221, 48.6049, 26.6879] | 0.0013 | True | [88.0578, 49.2334, 27.1429] | 0.9660 | 3ef55fe092fef386 | None | None |
| 2506-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0067 | True | [102.5404, 58.2182, 30.9484] | [101.1087, 57.6414, 30.4774] | 0.0009 | True | [102.3805, 58.3442, 30.9807] | 0.7290 | 829db5136a9b018f | None | None |
