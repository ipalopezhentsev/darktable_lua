# Calibration session — film_base_nn

- comment: New ground-truth rolls: 1905-1 (B&W; crop + film base + look) and 2305-1 (colour; was film-base-only, now crop + film base + look too). Base: the active chain_05Dec2026. — retrain chain 05Dec2026b, step 2 (film_base) on chain_05Dec2026
- created: 2026-12-05T20:36:11
- git commit: 89b0c0a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=chain_05Dec2026)
- base preset: chain_05Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026 · inversion: nn_direct_05Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 394.52s (prep 160.67s)
- objective: 0.0000 (analytical base) -> 0.0007 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0070 | 0.0074 | 0.413 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0018 † | 0.0012 | 0.55 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0014 † | 0.0012 | 0.858 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0068 † | 0.0065 | 0.375 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0019 † | 0.0014 | 0.581 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0206 ✗ † | 0.0207 ✗ | 0.647 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0040 † | 0.0043 | 0.933 |
| 2512-2601-1 | approved_auto DSC_0001 | DSC_0021 | 0.0033 † | 0.0029 | 0.504 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2404-06-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0015 D)
- 2406-07-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0014 D)
- 2410-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0007 D)
- 2506-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0022 D)
- 2510-11-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0196 D)
- 2511-12-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0038 D)
- 2512-2601-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0041 D)

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2305-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 313c559e7ff8b704 -> 144cd67ce4be8714)

**Verdict: DO NOT ADOPT** — wrong rolls 1 (baseline) -> 1 (NN), newly wrong 0; median error 0.0037 -> 0.0036 D; max 0.0206 -> 0.0207 D.

Final model (all rolls), IN-SAMPLE for reference:

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0070 | 0.0066 | 0.555 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0015 | 0.0006 | 0.603 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0014 | 0.0010 | 0.849 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0007 | 0.0016 | 0.402 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0022 | 0.0013 | 0.639 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0196 | 0.0197 | 0.614 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0038 | 0.0041 | 0.914 |
| 2512-2601-1 | approved_auto DSC_0001 | DSC_0021 | 0.0041 | 0.0032 | 0.657 |

Final model bias (log10 R, G, B): +0.0064, +0.0054, +0.0089

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 8
- wrong_rolls: 1
- base_wrong_rolls: 1
- new_wrong_rolls: 0
- objective: 0.0007
- base_objective: 0.0006
- median_error_d: 0.0036
- base_median_error_d: 0.0037
- max_error_d: 0.0207
- base_max_error_d: 0.0206
- base_tol_d: 0.0200
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 16.12s)
```
{
  "n": 1,
  "error_d": 0.0074,
  "right": true,
  "base_error_d": 0.007,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2404-06-1  (prep 14.24s)
```
{
  "n": 1,
  "error_d": 0.0012,
  "right": true,
  "base_error_d": 0.0018,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2406-07-1  (prep 15.08s)
```
{
  "n": 1,
  "error_d": 0.0012,
  "right": true,
  "base_error_d": 0.0014,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 15.71s)
```
{
  "n": 1,
  "error_d": 0.0065,
  "right": true,
  "base_error_d": 0.0068,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 16.72s)
```
{
  "n": 1,
  "error_d": 0.0014,
  "right": true,
  "base_error_d": 0.0019,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2510-11-1  (prep 15.19s)
```
{
  "n": 1,
  "error_d": 0.0207,
  "right": false,
  "base_error_d": 0.0206,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 14.3s)
```
{
  "n": 1,
  "error_d": 0.0043,
  "right": true,
  "base_error_d": 0.004,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2512-2601-1  (prep 12.99s)
```
{
  "n": 1,
  "error_d": 0.0029,
  "right": true,
  "base_error_d": 0.0033,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```

## Worst frames (find where to look)

| roll | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass | gt_digest | base_error_d_insample | base_from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2510-11-1 | DSC_0002 | override | re-measured | DSC_0039 | 0.0206 | False | [85.0527, 47.1262, 25.9335] | [85.5157, 47.1822, 27.1319] | 0.0207 | False | [85.9471, 47.3068, 27.1973] | 0.6470 | c7ad3abfae7e0324 | 0.0196 | 2026-12-05_003021_film_base_nn_02 |
| 2305-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0070 | True | [26.5068, 14.7641, 10.9407] | [26.1431, 14.5285, 10.7745] | 0.0074 | True | [26.1715, 14.5149, 10.7683] | 0.4130 | 144cd67ce4be8714 | None | None |
| 2410-1 | DSC_0001 | override | re-measured | DSC_0002 | 0.0068 | True | [26.8261, 15.2904, 8.9332] | [26.8698, 15.2821, 8.9374] | 0.0065 | True | [26.6515, 15.0627, 8.8] | 0.3750 | 4992581ccea9560b | 0.0007 | 2026-12-05_003021_film_base_nn_02 |
| 2511-12-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0040 | True | [86.6121, 48.1799, 26.5356] | [86.8221, 48.6049, 26.6879] | 0.0043 | True | [87.1672, 48.6599, 26.7135] | 0.9330 | 9153f17e289fb770 | 0.0038 | 2026-12-05_003021_film_base_nn_02 |
| 2512-2601-1 | DSC_0001 | approved_auto | re-measured | DSC_0021 | 0.0033 | True | [94.7132, 44.7593, 27.7508] | [93.8129, 44.4758, 27.7998] | 0.0029 | True | [94.0745, 44.6183, 27.8384] | 0.5040 | 2f719ce6907c668d | 0.0041 | 2026-12-05_003021_film_base_nn_02 |
| 2506-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0019 | True | [101.6127, 57.6342, 30.5339] | [101.1087, 57.6414, 30.4774] | 0.0014 | True | [101.4554, 57.816, 30.4994] | 0.5810 | 3d7b3eb6115c37ee | 0.0022 | 2026-12-05_003021_film_base_nn_02 |
| 2404-06-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0018 | True | [26.6426, 15.0198, 8.6675] | [26.5522, 15.0179, 8.6634] | 0.0012 | True | [26.5679, 15.0222, 8.6582] | 0.5500 | 8648d1fea89eae72 | 0.0015 | 2026-12-05_003021_film_base_nn_02 |
| 2406-07-1 | DSC_0001 | override | re-measured | DSC_0001 | 0.0014 | True | [28.0861, 15.4801, 9.2852] | [28.0648, 15.4295, 9.2734] | 0.0012 | True | [28.1659, 15.4399, 9.2692] | 0.8580 | 83044da86e4f4e74 | 0.0014 | 2026-12-05_003021_film_base_nn_02 |
