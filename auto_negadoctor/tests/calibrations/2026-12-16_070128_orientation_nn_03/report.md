# Calibration session — orientation_nn

- comment: Full from-scratch retrain on all 14 GT rolls re-saved 2026-12-13..16 (bias + shadow colour point approach; new scanner colour roll 2208-1). Vignette check: a flat film-scanner roll is no rejection (fixed 2026-12-16) — retrain chain 16Dec2026, step 6 (orientation) on chain_16Dec2026_5_inversion
- created: 2026-12-16T06:58:44
- git commit: cc74bfe
- rolls: 1905-1, 2112-2201-1, 2208-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: frames whose suggested upright turn differs from your approved one, vs the base preset's own suggestions (its model; none = as exported); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(C=0.1, mirrors=1, prior_alpha=0.5, base=chain_16Dec2026_5_inversion)
- base preset: chain_16Dec2026_5_inversion (vignette: vignette_05Dec2026 · film_base: nn_base_16Dec2026 · crop: nn_crop_bw_16Dec2026 · inversion: nn_direct_16Dec2026 · orientation: nn_orient_12Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/orientation/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 163.84s (prep 81.99s)
- objective: 0.0000 (baseline: the base preset's own result) -> 2.0000 (this session)

## NN orientation — train + leave-one-roll-out CV

- base preset: `chain_16Dec2026_5_inversion` — baseline: the base preset's model `nn_orient_12Dec2026`
- 523 frames, approved turns (none / 90° cw / 180° / 90° ccw): [486, 0, 0, 37]
- backbone: `mobilenet_v3_large_imagenet1k_v2` (frozen, ImageNet; features pooled 2x2, input 320x224); classifier: logistic regression C 0.1, 4 turns per frame; prior smoothing 0.5, weight picked by an inner leave-one-roll-out
- scoring: a frame is right when the suggested turn is the approved one; flagged = less sure than 0.9

### Leave-one-roll-out (each roll scored by a model that never saw it)

| roll | frames | turned | baseline wrong | NN wrong | NN flagged | misses flagged |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 5 | 1 § | 1 | 5 | 0/1 |
| 2112-2201-1 | 37 | 0 | 0 § | 0 | 1 | 0/0 |
| 2208-1 | 38 | 0 | 0 | 0 | 3 | 0/0 |
| 2209-3 | 37 | 5 | 0 § | 0 | 3 | 0/0 |
| 2305-1 | 39 | 4 | 0 § | 0 | 0 | 0/0 |
| 2306-07-1 | 34 | 3 | 0 § | 1 | 1 | 1/1 |
| 2308-10-1 | 38 | 4 | 0 § | 0 | 0 | 0/0 |
| 2404-06-1 | 37 | 4 | 0 § | 0 | 2 | 0/0 |
| 2406-07-1 | 37 | 7 | 1 § | 0 | 4 | 0/0 |
| 2410-1 | 39 | 0 | 0 § | 0 | 0 | 0/0 |
| 2506-1 | 38 | 2 | 0 § | 0 | 3 | 0/0 |
| 2510-11-1 | 38 | 1 | 0 § | 0 | 0 | 0/0 |
| 2511-12-1 | 37 | 0 | 0 § | 0 | 2 | 0/0 |
| 2512-2601-1 | 37 | 2 | 1 § | 0 | 2 | 0/0 |

§ held-out baseline on TODAY's ground truth: the base model's own fold model for the roll (trained WITHOUT it) scored on the roll's current ground truth and upstream — the same question the retrain answers:

- 1905-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2112-2201-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2209-3: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2305-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2306-07-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2308-10-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2404-06-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2406-07-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2410-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2506-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2510-11-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2511-12-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)
- 2512-2601-1: fold model from `2026-12-12_051619_orientation_nn_02` (live in-sample 0 wrong)

**Verdict: ADOPT** — wrong frames 3 (baseline) -> 2 (NN) of 523; newly wrong 1, fixed 2; the NN's misses flagged 1/2, frames flagged 26.

Held-out misses:

- 1905-1 Dslr0108: approved turned 90° counter-clockwise, suggested as scanned, sure 0.94
- 2306-07-1 DSC_0018: approved turned 90° counter-clockwise, suggested as scanned, sure 0.57 — FLAGGED

Final model (all rolls), IN-SAMPLE for reference: 0 wrong of 523, flagged 0.

Final model: prior weight 0.75 (errors per weight, inner leave-one-roll-out: {0.0: 25, 0.25: 8, 0.5: 3, 0.75: 1, 1.0: 5, 1.25: 10, 1.5: 13, 2.0: 17, 3.0: 29}).

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's orientation stage with `ORIENTATION_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/orientation/<name>/` and writes `presets/stages/orientation/<name>.json`), then pick a preset that uses that orientation stage. The backbone it was trained on (`presets/backbones/mobilenet_v3_large_imagenet1k_v2.onnx`, SHA-256 `c2c82fce1048…`) must stay.


## Aggregate (all rolls)

- n_frames: 523
- n_rolls: 14
- turned: 37
- errors: 2
- base_errors: 3
- new_errors: 1
- fixed: 2
- accuracy: 0.9962
- flagged: 26
- misses_flagged: 1
- objective: 2.0000
- base_objective: 3.0000
- scored: out-of-fold (held-out)
- verdict: ADOPT

## Per-roll

### 1905-1  (prep 0.93s)
```
{
  "n": 37,
  "errors": 1,
  "base_errors": 1,
  "flagged": 5
}
```
### 2112-2201-1  (prep 0.84s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 0,
  "flagged": 1
}
```
### 2208-1  (prep 0.9s)
```
{
  "n": 38,
  "errors": 0,
  "base_errors": 0,
  "flagged": 3
}
```
### 2209-3  (prep 0.94s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 0,
  "flagged": 3
}
```
### 2305-1  (prep 0.98s)
```
{
  "n": 39,
  "errors": 0,
  "base_errors": 0,
  "flagged": 0
}
```
### 2306-07-1  (prep 0.84s)
```
{
  "n": 34,
  "errors": 1,
  "base_errors": 0,
  "flagged": 1
}
```
### 2308-10-1  (prep 0.89s)
```
{
  "n": 38,
  "errors": 0,
  "base_errors": 0,
  "flagged": 0
}
```
### 2404-06-1  (prep 0.94s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 0,
  "flagged": 2
}
```
### 2406-07-1  (prep 0.86s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 1,
  "flagged": 4
}
```
### 2410-1  (prep 0.93s)
```
{
  "n": 39,
  "errors": 0,
  "base_errors": 0,
  "flagged": 0
}
```
### 2506-1  (prep 0.86s)
```
{
  "n": 38,
  "errors": 0,
  "base_errors": 0,
  "flagged": 3
}
```
### 2510-11-1  (prep 0.88s)
```
{
  "n": 38,
  "errors": 0,
  "base_errors": 0,
  "flagged": 0
}
```
### 2511-12-1  (prep 0.87s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 0,
  "flagged": 2
}
```
### 2512-2601-1  (prep 0.84s)
```
{
  "n": 37,
  "errors": 0,
  "base_errors": 1,
  "flagged": 2
}
```

## Worst frames (find where to look)

| roll | stem | approved | approved_turn | marked | bw | base_pred | base_right | pred | right | conf | flag | p | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1905-1 | Dslr0108 | 3 | turned 90° counter-clockwise | False | False | 0 | False | 0 | False | 0.9450 | False | [0.945, 0.0001, 0.0004, 0.0544] | 0.9456 |
| 2306-07-1 | DSC_0018 | 3 | turned 90° counter-clockwise | False | False | 3 | True | 0 | False | 0.5690 | True | [0.569, 0.0288, 0.0009, 0.4013] | 0.5987 |
| 2512-2601-1 | DSC_0036 | 3 | turned 90° counter-clockwise | False | False | 0 | False | 3 | True | 0.5226 | True | [0.472, 0.0053, 0.0001, 0.5226] | 0.4774 |
| 2208-1 | raw0033 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.5567 | True | [0.5567, 0.0004, 0.0182, 0.4247] | 0.4433 |
| 1905-1 | Dslr0109 | 3 | turned 90° counter-clockwise | False | False | 3 | True | 3 | True | 0.5673 | True | [0.4309, 0.0005, 0.0013, 0.5673] | 0.4327 |
| 1905-1 | Dslr0086 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.5959 | True | [0.5959, 0.0074, 0.0033, 0.3935] | 0.4041 |
| 2506-1 | DSC_0039 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.6120 | True | [0.612, 0.0131, 0.0059, 0.3691] | 0.3880 |
| 1905-1 | Dslr0099 | 3 | turned 90° counter-clockwise | False | False | 3 | True | 3 | True | 0.6323 | True | [0.367, 0.0006, 0.0, 0.6323] | 0.3677 |
| 2512-2601-1 | DSC_0037 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.6512 | True | [0.6512, 0.0004, 0.0605, 0.2878] | 0.3488 |
| 2511-12-1 | DSC_0028 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.6594 | True | [0.6594, 0.0075, 0.0005, 0.3326] | 0.3406 |
| 2404-06-1 | DSC_0035 | 3 | turned 90° counter-clockwise | False | False | 3 | True | 3 | True | 0.7086 | True | [0.2914, 0.0, 0.0, 0.7086] | 0.2914 |
| 2506-1 | DSC_0029 | 0 | as scanned | False | False | 0 | True | 0 | True | 0.7308 | True | [0.7308, 0.0174, 0.0287, 0.2231] | 0.2692 |
| 2209-3 | 2209-3-0028 | 3 | turned 90° counter-clockwise | False | False | 3 | True | 3 | True | 0.7317 | True | [0.2594, 0.0084, 0.0004, 0.7317] | 0.2683 |
| 2406-07-1 | DSC_0023 | 3 | turned 90° counter-clockwise | False | False | 3 | True | 3 | True | 0.7446 | True | [0.2513, 0.0, 0.0042, 0.7446] | 0.2554 |
| 2404-06-1 | DSC_0036 | 3 | turned 90° counter-clockwise | False | False | 3 | True | 3 | True | 0.7484 | True | [0.2499, 0.0002, 0.0015, 0.7484] | 0.2516 |
