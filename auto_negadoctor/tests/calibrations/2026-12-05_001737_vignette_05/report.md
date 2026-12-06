# Calibration session — vignette

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 05Dec2026, step 1 (vignette) on default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion: check
- created: 2026-12-05T00:16:40
- git commit: 89b0c0a
- rolls: 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: vignette_fit_rejected_count + median_residual
- base preset: default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion (vignette: default · film_base: nn_base_01Dec2026 · crop: nn_crop_01Dec2026_bw_mono04Dec · inversion: nn_direct_01Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/vignette/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- fit method: none
- fitted params: a, l, l
- trial count: 1
- wall time: 56.91s (prep 55.81s)
- objective: 1000000.0104 (init) -> 1000000.0104 (final)

## Convergence

- method: none  trials: 1
- best-so-far improved 1 time(s); curve (trial: objective):
  - 1: 1000000.0104

## Fitted constants (record-only — adopt by hand)

| constant | init | fitted |
|---|---|---|
| BORDER_DARK_THR | 0.0200 | 0.0200 |
| BORDER_PAD_FRAC | 0.0040 | 0.0040 |
| BORDER_MAX_FRAC | 0.0800 | 0.0800 |
| VIG_DOWNSAMPLE_FRAC | 0.0036 | 0.0036 |
| VIG_INSET_FRAC | 0.0071 | 0.0071 |
| VIG_BINS | 22.0000 | 22.0000 |
| VIG_PROFILE_PCT | 98.7773 | 98.7773 |
| VIG_MIN_BIN_SAMPLES | 25.0000 | 25.0000 |
| VIG_MIN_STRENGTH | 0.0200 | 0.0200 |
| VIG_PEAK_CENTER_FRAC | 0.1500 | 0.1500 |
| VIG_TAIL_CUT_REL | 0.9700 | 0.9700 |
| VIG_TAIL_JUMP_MAX | 1.5000 | 1.5000 |

## Aggregate (all rolls)

- rejected_rolls: 1
- median_residual: 0.0105
- max_residual: 0.0452
- n_frames: 11

## Per-roll

### 2209-3  (prep 5.01s)
```
{
  "n": 1,
  "rejected": true,
  "residual": null,
  "corner_falloff": null
}
```
### 2305-1  (prep 4.84s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0135,
  "corner_falloff": 0.5429
}
```
### 2306-07-1  (prep 4.72s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0176,
  "corner_falloff": 0.4609
}
```
### 2308-10-1  (prep 5.01s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0067,
  "corner_falloff": 0.5833
}
```
### 2404-06-1  (prep 4.9s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0089,
  "corner_falloff": 0.5772
}
```
### 2406-07-1  (prep 5.03s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.025,
  "corner_falloff": 0.6226
}
```
### 2410-1  (prep 5.31s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.012,
  "corner_falloff": 0.5643
}
```
### 2506-1  (prep 4.99s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0452,
  "corner_falloff": 0.5876
}
```
### 2510-11-1  (prep 5.11s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0059,
  "corner_falloff": 0.5175
}
```
### 2511-12-1  (prep 5.45s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.006,
  "corner_falloff": 0.4737
}
```
### 2512-2601-1  (prep 5.44s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0075,
  "corner_falloff": 0.5192
}
```

## Worst frames (find where to look)

| roll | stem | rejected | residual | corner_falloff | reason | strength |
|---|---|---|---|---|---|---|
| 2506-1 | (roll) | False | 0.0452 | 0.5876 | None | 0.7500 |
| 2406-07-1 | (roll) | False | 0.0250 | 0.6226 | None | 1.0000 |
| 2306-07-1 | (roll) | False | 0.0176 | 0.4609 | None | 0.4500 |
| 2305-1 | (roll) | False | 0.0135 | 0.5429 | None | 0.6250 |
| 2410-1 | (roll) | False | 0.0120 | 0.5643 | None | 0.9250 |
| 2404-06-1 | (roll) | False | 0.0089 | 0.5772 | None | 0.9750 |
| 2512-2601-1 | (roll) | False | 0.0075 | 0.5192 | None | 0.6000 |
| 2308-10-1 | (roll) | False | 0.0067 | 0.5833 | None | 1.0000 |
| 2511-12-1 | (roll) | False | 0.0060 | 0.4737 | None | 0.4500 |
| 2510-11-1 | (roll) | False | 0.0059 | 0.5175 | None | 0.5500 |
| 2209-3 | (roll) | True | None | None | profile not vignette-like | None |
