# Calibration session — film_base_nn

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 06Dec2026, step 2 (film_base) on chain_05Dec2026b
- created: 2026-12-06T23:15:28
- git commit: f84022a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=chain_05Dec2026b)
- base preset: chain_05Dec2026b (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026b · inversion: nn_direct_05Dec2026b)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 370.64s (prep 146.23s)
- objective: 0.0000 (analytical base) -> 0.0013 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026b` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0070 | 0.0071 | 0.449 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0084 | 0.0087 | 0.551 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0015 | 0.0019 | 0.881 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0068 † | 0.0031 | 0.419 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0019 † | 0.0019 | 0.669 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0206 ✗ † | 0.0213 ✗ | 0.684 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0040 † | 0.0048 | 0.948 |
| 2512-2601-1 | approved_auto DSC_0001 | DSC_0021 | 0.0033 † | 0.0030 | 0.513 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2410-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0007 D)
- 2506-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0022 D)
- 2510-11-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0196 D)
- 2511-12-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0038 D)
- 2512-2601-1: from `2026-12-05_003021_film_base_nn_02` (live in-sample 0.0041 D)

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2305-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 313c559e7ff8b704 -> 144cd67ce4be8714)
- 2404-06-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 8648d1fea89eae72 -> 95c668da2a00b5c6)
- 2406-07-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 83044da86e4f4e74 -> afae904f27dfc342)

**Verdict: DO NOT ADOPT** — wrong rolls 1 (baseline) -> 1 (NN), newly wrong 0; median error 0.0054 -> 0.0039 D; max 0.0206 -> 0.0213 D.

Final model (all rolls), IN-SAMPLE for reference:

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0070 | 0.0066 | 0.58 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0084 | 0.0080 | 0.678 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0015 | 0.0010 | 0.873 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0007 | 0.0019 | 0.442 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0022 | 0.0010 | 0.7 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0196 | 0.0202 ✗ | 0.642 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0038 | 0.0046 | 0.935 |
| 2512-2601-1 | approved_auto DSC_0001 | DSC_0021 | 0.0041 | 0.0028 | 0.675 |

Final model bias (log10 R, G, B): +0.0062, +0.0051, +0.0088

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 8
- wrong_rolls: 1
- base_wrong_rolls: 1
- new_wrong_rolls: 0
- objective: 0.0013
- base_objective: 0.0006
- median_error_d: 0.0039
- base_median_error_d: 0.0054
- max_error_d: 0.0213
- base_max_error_d: 0.0206
- base_tol_d: 0.0200
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 14.32s)
```
{
  "n": 1,
  "error_d": 0.0071,
  "right": true,
  "base_error_d": 0.007,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2404-06-1  (prep 13.25s)
```
{
  "n": 1,
  "error_d": 0.0087,
  "right": true,
  "base_error_d": 0.0084,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2406-07-1  (prep 13.52s)
```
{
  "n": 1,
  "error_d": 0.0019,
  "right": true,
  "base_error_d": 0.0015,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 13.16s)
```
{
  "n": 1,
  "error_d": 0.0031,
  "right": true,
  "base_error_d": 0.0068,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 13.73s)
```
{
  "n": 1,
  "error_d": 0.0019,
  "right": true,
  "base_error_d": 0.0019,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2510-11-1  (prep 14.37s)
```
{
  "n": 1,
  "error_d": 0.0213,
  "right": false,
  "base_error_d": 0.0206,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 13.27s)
```
{
  "n": 1,
  "error_d": 0.0048,
  "right": true,
  "base_error_d": 0.004,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2512-2601-1  (prep 13.46s)
```
{
  "n": 1,
  "error_d": 0.003,
  "right": true,
  "base_error_d": 0.0033,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```

## Worst frames (find where to look)

| roll | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass | gt_digest | base_error_d_insample | base_from |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2510-11-1 | DSC_0002 | override | re-measured | DSC_0039 | 0.0206 | False | [85.0527, 47.1262, 25.9335] | [85.5157, 47.1822, 27.1319] | 0.0213 | False | [86.1885, 47.3636, 27.2386] | 0.6840 | c7ad3abfae7e0324 | 0.0196 | 2026-12-05_003021_film_base_nn_02 |
| 2404-06-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0084 | True | [27.0057, 15.2348, 8.8334] | [26.5522, 15.0179, 8.6634] | 0.0087 | True | [26.572, 15.0222, 8.6582] | 0.5510 | 95c668da2a00b5c6 | None | None |
| 2305-1 | DSC_0001 | approved_auto | re-measured | DSC_0001 | 0.0070 | True | [26.5068, 14.7641, 10.9407] | [26.1431, 14.5285, 10.7745] | 0.0071 | True | [26.1712, 14.5307, 10.7641] | 0.4490 | 144cd67ce4be8714 | None | None |
| 2511-12-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0040 | True | [86.6121, 48.1799, 26.5356] | [86.8221, 48.6049, 26.6879] | 0.0048 | True | [87.3058, 48.7175, 26.7456] | 0.9480 | 9153f17e289fb770 | 0.0038 | 2026-12-05_003021_film_base_nn_02 |
| 2410-1 | DSC_0001 | override | re-measured | DSC_0002 | 0.0068 | True | [26.8261, 15.2904, 8.9332] | [26.8698, 15.2821, 8.9374] | 0.0031 | True | [27.0181, 15.3102, 8.9504] | 0.4190 | 4992581ccea9560b | 0.0007 | 2026-12-05_003021_film_base_nn_02 |
| 2512-2601-1 | DSC_0001 | approved_auto | re-measured | DSC_0021 | 0.0033 | True | [94.7132, 44.7593, 27.7508] | [93.8129, 44.4758, 27.7998] | 0.0030 | True | [94.058, 44.6678, 27.8908] | 0.5130 | 2f719ce6907c668d | 0.0041 | 2026-12-05_003021_film_base_nn_02 |
| 2406-07-1 | DSC_0001 | override | re-measured | DSC_0001 | 0.0015 | True | [28.0905, 15.483, 9.2874] | [28.0648, 15.4295, 9.2734] | 0.0019 | True | [28.2144, 15.4531, 9.265] | 0.8810 | afae904f27dfc342 | None | None |
| 2506-1 | DSC_0002 | approved_auto | re-measured | DSC_0002 | 0.0019 | True | [101.6127, 57.6342, 30.5339] | [101.1087, 57.6414, 30.4774] | 0.0019 | True | [101.1637, 57.7839, 30.4519] | 0.6690 | 3d7b3eb6115c37ee | 0.0022 | 2026-12-05_003021_film_base_nn_02 |
