# Calibration session — orientation_nn

- comment: NN orientation (frozen MobileNet-v3-large features + logistic regression, C 0.1, prior weight from an inner leave-one-roll-out): leave-one-roll-out verdict vs the base preset's own suggestions (its orientation model; none = as exported) + the final model trained on all rolls whose orientation you reviewed.
- created: 2026-12-10T13:56:37
- git commit: 426427f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: frames whose suggested upright turn differs from your approved one, vs the base preset's own suggestions (its model; none = as exported); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(C=0.1, mirrors=1, prior_alpha=0.5, base=chain_10Dec2026)
- base preset: chain_10Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: inline)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/orientation/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 73.32s (prep 0.65s)
- objective: 37.0000 (baseline: the base preset's own result) -> 5.0000 (this session)

## NN orientation — train + leave-one-roll-out CV

- base preset: `chain_10Dec2026` — baseline: the base preset names no orientation model: baseline = every frame as exported
- 448 frames, approved turns (none / 90° cw / 180° / 90° ccw): [411, 0, 0, 37]
- backbone: `mobilenet_v3_large_imagenet1k_v2` (frozen, ImageNet; features pooled 2x2, input 320x224); classifier: logistic regression C 0.1, 4 turns per frame; prior smoothing 0.5, weight picked by an inner leave-one-roll-out
- scoring: a frame is right when the suggested turn is the approved one; flagged = less sure than 0.9

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | frames | turned | baseline wrong | NN wrong | NN flagged | misses flagged |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 5 | 5 | 3 | 6 | 2/3 |
| 2209-3 | 37 | 5 | 5 | 0 | 3 | 0/0 |
| 2305-1 | 39 | 4 | 4 | 0 | 0 | 0/0 |
| 2306-07-1 | 34 | 3 | 3 | 1 | 4 | 1/1 |
| 2308-10-1 | 38 | 4 | 4 | 0 | 0 | 0/0 |
| 2404-06-1 | 37 | 4 | 4 | 0 | 1 | 0/0 |
| 2406-07-1 | 37 | 7 | 7 | 0 | 3 | 0/0 |
| 2410-1 | 39 | 0 | 0 | 0 | 0 | 0/0 |
| 2506-1 | 38 | 2 | 2 | 0 | 2 | 0/0 |
| 2510-11-1 | 38 | 1 | 1 | 0 | 0 | 0/0 |
| 2511-12-1 | 37 | 0 | 0 | 1 | 3 | 1/1 |
| 2512-2601-1 | 37 | 2 | 2 | 0 | 2 | 0/0 |

**Verdict: ADOPT** — wrong frames 37 (baseline) -> 5 (NN) of 448; newly wrong 1, fixed 33; the NN's misses flagged 4/5, frames flagged 24.

Held-out misses:

- 1905-1 Dslr0099: approved turned 90° counter-clockwise, suggested as scanned, sure 0.66 — FLAGGED
- 1905-1 Dslr0108: approved turned 90° counter-clockwise, suggested as scanned, sure 0.91
- 1905-1 Dslr0109: approved turned 90° counter-clockwise, suggested as scanned, sure 0.65 — FLAGGED
- 2306-07-1 DSC_0018: approved turned 90° counter-clockwise, suggested turned 90° clockwise, sure 0.40 — FLAGGED
- 2511-12-1 DSC_0028: approved as scanned, suggested turned 90° counter-clockwise, sure 0.68 — FLAGGED

Final model (all rolls), IN-SAMPLE for reference: 0 wrong of 448, flagged 0.

Final model: prior weight 1 (errors per weight, inner leave-one-roll-out: {0.0: 21, 0.25: 9, 0.5: 6, 0.75: 5, 1.0: 5, 1.25: 8, 1.5: 8, 2.0: 16, 3.0: 28}).

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's orientation stage with `ORIENTATION_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/orientation/<name>/` and writes `presets/stages/orientation/<name>.json`), then pick a preset that uses that orientation stage. The backbone it was trained on (`presets/backbones/mobilenet_v3_large_imagenet1k_v2.onnx`, SHA-256 `c2c82fce1048…`) must stay.


## Aggregate (all rolls)

- n_frames: 448
- n_rolls: 12
- turned: 37
- errors: 5
- base_errors: 37
- new_errors: 1
- fixed: 33
- accuracy: 0.9888
- flagged: 24
- misses_flagged: 4
- objective: 5.0000
- base_objective: 37.0000
- scored: out-of-fold (held-out)
- verdict: ADOPT

## Per-roll

### 1905-1  (prep 0.06s)
```
{
  "n": 37,
  "errors": 3,
  "base_errors": 5,
  "flagged": 6
}
```
### 2209-3  (prep 0.03s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 5,
  "flagged": 3
}
```
### 2305-1  (prep 0.02s)
```
{
  "n": 39,
  "errors": 0,
  "base_errors": 4,
  "flagged": 0
}
```
### 2306-07-1  (prep 0.02s)
```
{
  "n": 34,
  "errors": 1,
  "base_errors": 3,
  "flagged": 4
}
```
### 2308-10-1  (prep 0.02s)
```
{
  "n": 38,
  "errors": 0,
  "base_errors": 4,
  "flagged": 0
}
```
### 2404-06-1  (prep 0.02s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 4,
  "flagged": 1
}
```
### 2406-07-1  (prep 0.02s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 7,
  "flagged": 3
}
```
### 2410-1  (prep 0.02s)
```
{
  "n": 39,
  "errors": 0,
  "base_errors": 0,
  "flagged": 0
}
```
### 2506-1  (prep 0.02s)
```
{
  "n": 38,
  "errors": 0,
  "base_errors": 2,
  "flagged": 2
}
```
### 2510-11-1  (prep 0.02s)
```
{
  "n": 38,
  "errors": 0,
  "base_errors": 1,
  "flagged": 0
}
```
### 2511-12-1  (prep 0.02s)
```
{
  "n": 37,
  "errors": 1,
  "base_errors": 0,
  "flagged": 3
}
```
### 2512-2601-1  (prep 0.02s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 2,
  "flagged": 2
}
```

## Worst frames (find where to look)

| roll | stem | approved | approved_turn | marked | bw | base_pred | base_right | pred | right | conf | flag | p | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1905-1 | Dslr0108 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 0 | False | 0.9128 | False | [0.9128, 0.0001, 0.0004, 0.0866] | 0.9134 |
| 2511-12-1 | DSC_0028 | 0 | as scanned | False | False | 0 | True | 3 | False | 0.6752 | True | [0.2961, 0.0273, 0.0015, 0.6752] | 0.7039 |
| 1905-1 | Dslr0099 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 0 | False | 0.6562 | True | [0.6562, 0.0022, 0.0001, 0.3415] | 0.6585 |
| 1905-1 | Dslr0109 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 0 | False | 0.6505 | True | [0.6505, 0.0007, 0.0007, 0.3482] | 0.6518 |
| 2306-07-1 | DSC_0018 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 1 | False | 0.4020 | True | [0.2167, 0.402, 0.0251, 0.3562] | 0.6438 |
| 2512-2601-1 | DSC_0036 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 3 | True | 0.5138 | True | [0.4856, 0.0005, 0.0, 0.5138] | 0.4862 |
| 1905-1 | Dslr0086 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.5511 | True | [0.5511, 0.0067, 0.0062, 0.4359] | 0.4489 |
| 2406-07-1 | DSC_0010 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 3 | True | 0.5887 | True | [0.411, 0.0, 0.0003, 0.5887] | 0.4113 |
| 2306-07-1 | DSC_0007 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.6746 | True | [0.6746, 0.0008, 0.0014, 0.3232] | 0.3254 |
| 2511-12-1 | DSC_0005 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.6908 | True | [0.6908, 0.0049, 0.1348, 0.1695] | 0.3092 |
| 2209-3 | 2209-3-0036 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.7131 | True | [0.7131, 0.0005, 0.0006, 0.2858] | 0.2869 |
| 2406-07-1 | DSC_0023 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 3 | True | 0.7171 | True | [0.2792, 0.0, 0.0037, 0.7171] | 0.2829 |
| 2511-12-1 | DSC_0027 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.7581 | True | [0.7581, 0.0174, 0.0193, 0.2051] | 0.2419 |
| 2406-07-1 | DSC_0024 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 3 | True | 0.7681 | True | [0.2312, 0.0, 0.0007, 0.7681] | 0.2319 |
| 2306-07-1 | DSC_0033 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.7819 | True | [0.7819, 0.0006, 0.0308, 0.1867] | 0.2181 |
