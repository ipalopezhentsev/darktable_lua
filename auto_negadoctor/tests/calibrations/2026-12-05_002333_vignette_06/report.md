# Calibration session — vignette

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 05Dec2026, step 1 (vignette) on default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion: re-fit
- created: 2026-12-05T00:17:41
- git commit: 89b0c0a
- rolls: 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: vignette_fit_rejected_count + median_residual
- base preset: default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion (vignette: default · film_base: nn_base_01Dec2026 · crop: nn_crop_01Dec2026_bw_mono04Dec · inversion: nn_direct_01Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/vignette/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- fit method: coordinate_descent
- method params: epsilon=0.0005, max_iters=10, init_step=per-param/auto, step_min=per-param/auto, step_shrink=0.5
- fitted params: a, l, l
- trial count: 287
- wall time: 351.96s (prep 53.43s)
- objective: 1000000.0104 (init) -> 0.0099 (final)

## Convergence

- method: coordinate_descent  trials: 287
- cycles run: 2 (of max 10); converged early: True (epsilon 0.0005)
- per-cycle objective (improvement):
  - cycle 1: 0.0100 (−1000000.0004)
  - cycle 2: 0.0099 (−0.0001)
- best-so-far improved 4 time(s); curve (trial: objective):
  - 1: 1000000.0104
  - 51: 1000000.0082
  - 59: 0.0100
  - 193: 0.0099

## Main contributors (objective drop credited per param)

Free attribution from coordinate descent's accepted moves — which single params drove convergence.

| param | objective drop | % of total | moves |
|---|---|---|---|
| VIG_BINS | 999999.9982 | 100.0% | 1 |
| VIG_INSET_FRAC | 0.0023 | 0.0% | 2 |

## Fitted constants (record-only — adopt by hand)

| constant | init | fitted |
|---|---|---|
| BORDER_DARK_THR | 0.0200 | 0.0200 |
| BORDER_PAD_FRAC | 0.0040 | 0.0040 |
| BORDER_MAX_FRAC | 0.0800 | 0.0800 |
| VIG_DOWNSAMPLE_FRAC | 0.0036 | 0.0036 |
| VIG_INSET_FRAC | 0.0071 | 0.0056 |
| VIG_BINS | 22.0000 | 18.0000 |
| VIG_PROFILE_PCT | 98.7773 | 98.7773 |
| VIG_MIN_BIN_SAMPLES | 25.0000 | 25.0000 |
| VIG_MIN_STRENGTH | 0.0200 | 0.0200 |
| VIG_PEAK_CENTER_FRAC | 0.1500 | 0.1500 |
| VIG_TAIL_CUT_REL | 0.9700 | 0.9700 |
| VIG_TAIL_JUMP_MAX | 1.5000 | 1.5000 |

## Aggregate (all rolls)

- rejected_rolls: 0
- median_residual: 0.0099
- max_residual: 0.0428
- n_frames: 11

## Per-roll

### 2209-3  (prep 4.6s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0308,
  "corner_falloff": 0.6491
}
```
### 2305-1  (prep 4.58s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.012,
  "corner_falloff": 0.5343
}
```
### 2306-07-1  (prep 4.4s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0202,
  "corner_falloff": 0.4809
}
```
### 2308-10-1  (prep 5.11s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0067,
  "corner_falloff": 0.5794
}
```
### 2404-06-1  (prep 4.77s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0099,
  "corner_falloff": 0.5662
}
```
### 2406-07-1  (prep 4.85s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0079,
  "corner_falloff": 0.5392
}
```
### 2410-1  (prep 5.06s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0134,
  "corner_falloff": 0.5604
}
```
### 2506-1  (prep 4.92s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0428,
  "corner_falloff": 0.5838
}
```
### 2510-11-1  (prep 5.1s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0054,
  "corner_falloff": 0.511
}
```
### 2511-12-1  (prep 4.9s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0076,
  "corner_falloff": 0.4737
}
```
### 2512-2601-1  (prep 5.14s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0085,
  "corner_falloff": 0.5154
}
```

## Worst frames (find where to look)

| roll | stem | rejected | residual | corner_falloff | reason | strength |
|---|---|---|---|---|---|---|
| 2506-1 | (roll) | False | 0.0428 | 0.5838 | None | 0.8250 |
| 2209-3 | (roll) | False | 0.0308 | 0.6491 | None | 1.0000 |
| 2306-07-1 | (roll) | False | 0.0202 | 0.4809 | None | 0.4750 |
| 2410-1 | (roll) | False | 0.0134 | 0.5604 | None | 0.7500 |
| 2305-1 | (roll) | False | 0.0120 | 0.5343 | None | 0.6750 |
| 2404-06-1 | (roll) | False | 0.0099 | 0.5662 | None | 0.7250 |
| 2512-2601-1 | (roll) | False | 0.0085 | 0.5154 | None | 0.9250 |
| 2406-07-1 | (roll) | False | 0.0079 | 0.5392 | None | 0.6500 |
| 2511-12-1 | (roll) | False | 0.0076 | 0.4737 | None | 0.4500 |
| 2308-10-1 | (roll) | False | 0.0067 | 0.5794 | None | 0.9500 |
| 2510-11-1 | (roll) | False | 0.0054 | 0.5110 | None | 0.9500 |
