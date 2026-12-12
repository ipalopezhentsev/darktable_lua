# Calibration session — orientation_nn

- comment: new B&W GT roll 2112-2201-1 (PrimeFilm XEs scanner); verdict mode, no adopt-all; resumed at crop on chain_10Dec2026_orient (vignette kept: vignette_13; film base retrain film_base_nn_10 = byte-identical weights to nn_base_10Dec2026, kept) — retrain chain 12Dec2026, step 6 (orientation) on chain_10Dec2026_orient
- created: 2026-12-12T05:14:43
- git commit: 18af9b4
- rolls: 1905-1, 2112-2201-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: frames whose suggested upright turn differs from your approved one, vs the base preset's own suggestions (its model; none = as exported); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(C=0.1, mirrors=1, prior_alpha=0.5, base=chain_10Dec2026_orient)
- base preset: chain_10Dec2026_orient (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_10Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/orientation/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 95.9s (prep 10.23s)
- objective: 0.0000 (baseline: the base preset's own result) -> 3.0000 (this session)

## NN orientation — train + leave-one-roll-out CV

- base preset: `chain_10Dec2026_orient` — baseline: the base preset's model `nn_orient_10Dec2026`
- 485 frames, approved turns (none / 90° cw / 180° / 90° ccw): [448, 0, 0, 37]
- backbone: `mobilenet_v3_large_imagenet1k_v2` (frozen, ImageNet; features pooled 2x2, input 320x224); classifier: logistic regression C 0.1, 4 turns per frame; prior smoothing 0.5, weight picked by an inner leave-one-roll-out
- scoring: a frame is right when the suggested turn is the approved one; flagged = less sure than 0.9

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | frames | turned | baseline wrong | NN wrong | NN flagged | misses flagged |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 5 | 3 § | 1 | 6 | 0/1 |
| 2112-2201-1 | 37 | 0 | 0 | 0 | 0 | 0/0 |
| 2209-3 | 37 | 5 | 0 § | 0 | 3 | 0/0 |
| 2305-1 | 39 | 4 | 0 § | 0 | 0 | 0/0 |
| 2306-07-1 | 34 | 3 | 1 § | 0 | 2 | 0/0 |
| 2308-10-1 | 38 | 4 | 0 § | 0 | 0 | 0/0 |
| 2404-06-1 | 37 | 4 | 0 § | 0 | 1 | 0/0 |
| 2406-07-1 | 37 | 7 | 0 § | 1 | 3 | 1/1 |
| 2410-1 | 39 | 0 | 0 § | 0 | 0 | 0/0 |
| 2506-1 | 38 | 2 | 0 § | 0 | 2 | 0/0 |
| 2510-11-1 | 38 | 1 | 0 § | 0 | 0 | 0/0 |
| 2511-12-1 | 37 | 0 | 1 § | 1 | 3 | 1/1 |
| 2512-2601-1 | 37 | 2 | 0 § | 0 | 2 | 0/0 |

§ held-out baseline on TODAY's ground truth: the base model's own fold model for the roll (trained WITHOUT it) scored on the roll's current ground truth and upstream — the same question the retrain answers:

- 1905-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2209-3: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2305-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2306-07-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2308-10-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2404-06-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2406-07-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2410-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2506-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2510-11-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2511-12-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)
- 2512-2601-1: fold model from `2026-12-10_135750_orientation_nn_01` (live in-sample 0 wrong)

**Verdict: ADOPT** — wrong frames 5 (baseline) -> 3 (NN) of 485; newly wrong 1, fixed 3; the NN's misses flagged 2/3, frames flagged 22.

Held-out misses:

- 1905-1 Dslr0108: approved turned 90° counter-clockwise, suggested as scanned, sure 0.91
- 2406-07-1 DSC_0010: approved turned 90° counter-clockwise, suggested as scanned, sure 0.63 — FLAGGED
- 2511-12-1 DSC_0028: approved as scanned, suggested turned 90° counter-clockwise, sure 0.51 — FLAGGED

Final model (all rolls), IN-SAMPLE for reference: 0 wrong of 485, flagged 0.

Final model: prior weight 1 (errors per weight, inner leave-one-roll-out: {0.0: 23, 0.25: 8, 0.5: 3, 0.75: 3, 1.0: 3, 1.25: 6, 1.5: 9, 2.0: 16, 3.0: 28}).

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's orientation stage with `ORIENTATION_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/orientation/<name>/` and writes `presets/stages/orientation/<name>.json`), then pick a preset that uses that orientation stage. The backbone it was trained on (`presets/backbones/mobilenet_v3_large_imagenet1k_v2.onnx`, SHA-256 `c2c82fce1048…`) must stay.


## Aggregate (all rolls)

- n_frames: 485
- n_rolls: 13
- turned: 37
- errors: 3
- base_errors: 5
- new_errors: 1
- fixed: 3
- accuracy: 0.9938
- flagged: 22
- misses_flagged: 2
- objective: 3.0000
- base_objective: 5.0000
- scored: out-of-fold (held-out)
- verdict: ADOPT

## Per-roll

### 1905-1  (prep 0.06s)
```
{
  "n": 37,
  "errors": 1,
  "base_errors": 3,
  "flagged": 6
}
```
### 2112-2201-1  (prep 0.89s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 0,
  "flagged": 0
}
```
### 2209-3  (prep 0.03s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 0,
  "flagged": 3
}
```
### 2305-1  (prep 0.02s)
```
{
  "n": 39,
  "errors": 0,
  "base_errors": 0,
  "flagged": 0
}
```
### 2306-07-1  (prep 0.02s)
```
{
  "n": 34,
  "errors": 0,
  "base_errors": 1,
  "flagged": 2
}
```
### 2308-10-1  (prep 0.02s)
```
{
  "n": 38,
  "errors": 0,
  "base_errors": 0,
  "flagged": 0
}
```
### 2404-06-1  (prep 0.02s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 0,
  "flagged": 1
}
```
### 2406-07-1  (prep 0.02s)
```
{
  "n": 37,
  "errors": 1,
  "base_errors": 0,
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
  "base_errors": 0,
  "flagged": 2
}
```
### 2510-11-1  (prep 0.01s)
```
{
  "n": 38,
  "errors": 0,
  "base_errors": 0,
  "flagged": 0
}
```
### 2511-12-1  (prep 0.01s)
```
{
  "n": 37,
  "errors": 1,
  "base_errors": 1,
  "flagged": 3
}
```
### 2512-2601-1  (prep 0.01s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 0,
  "flagged": 2
}
```

## Worst frames (find where to look)

| roll | stem | approved | approved_turn | marked | bw | base_pred | base_right | pred | right | conf | flag | p | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1905-1 | Dslr0108 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 0 | False | 0.9076 | False | [0.9076, 0.0001, 0.0006, 0.0917] | 0.9083 |
| 2406-07-1 | DSC_0010 | 3 | turned 90° counter-clockwise | True | False | 3 | True | 0 | False | 0.6346 | True | [0.6346, 0.0, 0.0001, 0.3653] | 0.6347 |
| 2306-07-1 | DSC_0018 | 3 | turned 90° counter-clockwise | True | False | 1 | False | 3 | True | 0.4779 | True | [0.4755, 0.0441, 0.0025, 0.4779] | 0.5221 |
| 2511-12-1 | DSC_0028 | 0 | as scanned | False | False | 3 | False | 3 | False | 0.5116 | True | [0.4797, 0.0081, 0.0006, 0.5116] | 0.5203 |
| 1905-1 | Dslr0086 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.5524 | True | [0.5524, 0.0078, 0.0052, 0.4345] | 0.4476 |
| 1905-1 | Dslr0099 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 3 | True | 0.6312 | True | [0.3682, 0.0006, 0.0, 0.6312] | 0.3688 |
| 1905-1 | Dslr0109 | 3 | turned 90° counter-clockwise | True | False | 0 | False | 3 | True | 0.6759 | True | [0.3232, 0.0002, 0.0007, 0.6759] | 0.3241 |
| 2512-2601-1 | DSC_0036 | 3 | turned 90° counter-clockwise | True | False | 3 | True | 3 | True | 0.7154 | True | [0.2833, 0.0012, 0.0001, 0.7154] | 0.2846 |
| 2506-1 | DSC_0029 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.7360 | True | [0.736, 0.0043, 0.0122, 0.2475] | 0.2640 |
| 2506-1 | DSC_0039 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.7532 | True | [0.7532, 0.0029, 0.0014, 0.2426] | 0.2468 |
| 2406-07-1 | DSC_0023 | 3 | turned 90° counter-clockwise | True | False | 3 | True | 3 | True | 0.7935 | True | [0.2024, 0.0, 0.004, 0.7935] | 0.2065 |
| 1905-1 | Dslr0096 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.8051 | True | [0.8051, 0.0006, 0.0118, 0.1824] | 0.1949 |
| 2512-2601-1 | DSC_0037 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.8175 | True | [0.8175, 0.0004, 0.0239, 0.1582] | 0.1825 |
| 2406-07-1 | DSC_0024 | 3 | turned 90° counter-clockwise | True | False | 3 | True | 3 | True | 0.8311 | True | [0.1682, 0.0, 0.0007, 0.8311] | 0.1689 |
| 2209-3 | 2209-3-0028 | 3 | turned 90° counter-clockwise | True | False | 3 | True | 3 | True | 0.8379 | True | [0.1616, 0.0005, 0.0001, 0.8379] | 0.1621 |
