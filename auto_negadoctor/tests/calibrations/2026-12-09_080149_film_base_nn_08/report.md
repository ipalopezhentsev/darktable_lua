# Calibration session — film_base_nn

- comment: FULL from-scratch retrain (user, 2026-12-09) on all 12 GT rolls after the 2026-12-08/09 code changes (shown records, as-shown film base, mono CV on B&W rolls only, crop trainer memory, adopt_all incl. a fresh B&W prior): proves the pipeline end to end and compares quality + speed with chain 08Dec2026b — retrain chain 09Dec2026, step 2 (film_base) on chain_06Dec2026
- created: 2026-12-09T07:57:48
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: the film_base metric for the NN film base (the base COLOUR picked from all frames' colours): sum over rolls of the density error beyond base_tol_d vs your approved base, vs the base preset's own film base (its model); with cross-validation every roll is scored by a model that never saw it
- method: train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=chain_06Dec2026)
- base preset: chain_06Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_bw_06Dec2026 · inversion: nn_direct_06Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 240.95s (prep 4.2s)
- objective: 0.0035 (analytical base) -> 0.0044 (this session)

## NN film base — train + leave-one-roll-out CV

- base preset: `chain_06Dec2026` (its vignette corrects the frames; its own film base — its model; none where it names none, every roll then counts wrong — is the baseline)
- network: hidden [16], ensemble 5; 13 features per colour cell (0.01 D cubes, frames at 800 px wide)
- training: 400 full-batch Adam steps, lr 0.01, weight decay 0.001, w_pool 1, labels within 0.015 D; pooling radius 0.01 D; bias on
- scoring: worst-channel density error vs your approved base; right within 0.02 D

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0000 | 0.0012 | 0.383 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0000 | 0.0001 | 0.477 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0088 | 0.0089 | 0.845 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0069 | 0.0071 | 0.308 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0000 | 0.0004 | 0.488 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0235 ✗ | 0.0244 ✗ | 0.63 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0000 | 0.0002 | 0.904 |
| 2512-2601-1 | override DSC_0001 | DSC_0021 | 0.0102 | 0.0093 | 0.489 |

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2305-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 313c559e7ff8b704 -> fe78853f572020d2)
- 2404-06-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 8648d1fea89eae72 -> 0880f2105a69eb8f)
- 2406-07-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 83044da86e4f4e74 -> 2b10e40d815c4ef7)
- 2410-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 4992581ccea9560b -> 9e7d250a0cc2cf8f)
- 2506-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 3d7b3eb6115c37ee -> c5ad6a8dcb26a2d7)
- 2510-11-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest c7ad3abfae7e0324 -> a75e09daf017f5eb)
- 2511-12-1: 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 9153f17e289fb770 -> dcfadf0dde981277)

**Verdict: DO NOT ADOPT** — wrong rolls 1 (baseline) -> 1 (NN), newly wrong 0; median error 0.0034 -> 0.0042 D; max 0.0235 -> 0.0244 D.

Final model (all rolls), IN-SAMPLE for reference:

| roll | approved base | baseline (frame) | baseline err | NN err | NN cluster weight |
|---|---|---|---|---|---|
| 2305-1 | approved_auto DSC_0001 | DSC_0001 | 0.0000 | 0.0002 | 0.489 |
| 2404-06-1 | approved_auto DSC_0001 | DSC_0001 | 0.0000 | 0.0001 | 0.541 |
| 2406-07-1 | override DSC_0001 | DSC_0001 | 0.0088 | 0.0088 | 0.808 |
| 2410-1 | override DSC_0001 | DSC_0002 | 0.0069 | 0.0068 | 0.414 |
| 2506-1 | approved_auto DSC_0002 | DSC_0002 | 0.0000 | 0.0001 | 0.585 |
| 2510-11-1 | override DSC_0002 | DSC_0039 | 0.0235 ✗ | 0.0233 ✗ | 0.592 |
| 2511-12-1 | approved_auto DSC_0002 | DSC_0002 | 0.0000 | 0.0002 | 0.896 |
| 2512-2601-1 | override DSC_0001 | DSC_0021 | 0.0102 | 0.0091 | 0.707 |

Final model bias (log10 R, G, B): +0.0071, +0.0053, +0.0088

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's film_base stage with `FILM_BASE_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/film_base/<name>/` and writes `presets/stages/film_base/<name>.json`), then pick a preset that uses that film_base stage. Retrain the NN crop / inversion on it afterwards — they read the film base.


## Aggregate (all rolls)

- n_rolls: 8
- wrong_rolls: 1
- base_wrong_rolls: 1
- new_wrong_rolls: 0
- objective: 0.0044
- base_objective: 0.0035
- median_error_d: 0.0042
- base_median_error_d: 0.0034
- max_error_d: 0.0244
- base_max_error_d: 0.0235
- base_tol_d: 0.0200
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 0.42s)
```
{
  "n": 1,
  "error_d": 0.0012,
  "right": true,
  "base_error_d": 0.0,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2404-06-1  (prep 0.34s)
```
{
  "n": 1,
  "error_d": 0.0001,
  "right": true,
  "base_error_d": 0.0,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2406-07-1  (prep 0.39s)
```
{
  "n": 1,
  "error_d": 0.0089,
  "right": true,
  "base_error_d": 0.0088,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 0.4s)
```
{
  "n": 1,
  "error_d": 0.0071,
  "right": true,
  "base_error_d": 0.0069,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2506-1  (prep 0.37s)
```
{
  "n": 1,
  "error_d": 0.0004,
  "right": true,
  "base_error_d": 0.0,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2510-11-1  (prep 0.4s)
```
{
  "n": 1,
  "error_d": 0.0244,
  "right": false,
  "base_error_d": 0.0235,
  "approved": "DSC_0002",
  "approved_source": "override"
}
```
### 2511-12-1  (prep 0.32s)
```
{
  "n": 1,
  "error_d": 0.0002,
  "right": true,
  "base_error_d": 0.0,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2512-2601-1  (prep 0.38s)
```
{
  "n": 1,
  "error_d": 0.0093,
  "right": true,
  "base_error_d": 0.0102,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```

## Worst frames (find where to look)

| roll | stem | gt_source | gt_value | analytical_stem | base_error_d | base_right | gt_norm | analytical_norm | error_d | right | nn_norm | mass | gt_digest | base_stale |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2510-11-1 | DSC_0002 | override | as shown | DSC_0039 | 0.0235 | False | [83.9448, 46.5501, 25.7028] | [85.5157, 47.1822, 27.1319] | 0.0244 | False | [85.6068, 47.228, 27.1855] | 0.6300 | a75e09daf017f5eb | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest c7ad3abfae7e0324 -> a75e09daf017f5eb) |
| 2512-2601-1 | DSC_0001 | override | as shown | DSC_0021 | 0.0102 | True | [96.0447, 45.4682, 28.2472] | [93.8129, 44.4758, 27.7998] | 0.0093 | True | [94.0131, 44.5526, 27.8474] | 0.4890 | 12a3f45ef5e0cf3c | None |
| 2406-07-1 | DSC_0001 | override | as shown | DSC_0001 | 0.0088 | True | [27.503, 15.1642, 9.1046] | [28.0648, 15.4295, 9.2734] | 0.0089 | True | [28.0709, 15.4335, 9.2786] | 0.8450 | 2b10e40d815c4ef7 | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 83044da86e4f4e74 -> 2b10e40d815c4ef7) |
| 2410-1 | DSC_0001 | override | as shown | DSC_0002 | 0.0069 | True | [27.0356, 15.4332, 9.0629] | [26.9001, 15.2985, 8.9209] | 0.0071 | True | [26.9089, 15.3041, 8.9152] | 0.3080 | 9e7d250a0cc2cf8f | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 4992581ccea9560b -> 9e7d250a0cc2cf8f) |
| 2305-1 | DSC_0001 | approved_auto | as shown | DSC_0001 | 0.0000 | True | [26.1431, 14.5285, 10.7745] | [26.1431, 14.5285, 10.7745] | 0.0012 | True | [26.1332, 14.4875, 10.7815] | 0.3830 | fe78853f572020d2 | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 313c559e7ff8b704 -> fe78853f572020d2) |
| 2506-1 | DSC_0002 | approved_auto | as shown | DSC_0002 | 0.0000 | True | [101.1087, 57.6414, 30.4774] | [101.1087, 57.6414, 30.4774] | 0.0004 | True | [101.0399, 57.6978, 30.4651] | 0.4880 | c5ad6a8dcb26a2d7 | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 3d7b3eb6115c37ee -> c5ad6a8dcb26a2d7) |
| 2511-12-1 | DSC_0002 | approved_auto | as shown | DSC_0002 | 0.0000 | True | [86.8221, 48.6049, 26.6879] | [86.8221, 48.6049, 26.6879] | 0.0002 | True | [86.8577, 48.631, 26.6965] | 0.9040 | dcfadf0dde981277 | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 9153f17e289fb770 -> dcfadf0dde981277) |
| 2404-06-1 | DSC_0001 | approved_auto | as shown | DSC_0001 | 0.0000 | True | [26.5522, 15.0179, 8.6634] | [26.5522, 15.0179, 8.6634] | 0.0001 | True | [26.5457, 15.0185, 8.6613] | 0.4770 | 0880f2105a69eb8f | 2026-12-05_003021_film_base_nn_02: its ground truth changed since that session (digest 8648d1fea89eae72 -> 0880f2105a69eb8f) |
