# Calibration session — vignette

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 06Dec2026, step 1 (vignette) on chain_05Dec2026b: check
- created: 2026-12-06T23:14:33
- git commit: f84022a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: vignette_fit_rejected_count + median_residual
- base preset: chain_05Dec2026b (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026b · inversion: nn_direct_05Dec2026b)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/vignette/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- fit method: none
- fitted params: a, l, l
- trial count: 1
- wall time: 53.59s (prep 52.5s)
- objective: 0.0110 (init) -> 0.0110 (final)

## Convergence

- method: none  trials: 1
- best-so-far improved 1 time(s); curve (trial: objective):
  - 1: 0.0110

## Fitted constants (record-only — adopt by hand)

| constant | init | fitted |
|---|---|---|
| BORDER_DARK_THR | 0.0200 | 0.0200 |
| BORDER_PAD_FRAC | 0.0040 | 0.0040 |
| BORDER_MAX_FRAC | 0.0800 | 0.0800 |
| VIG_DOWNSAMPLE_FRAC | 0.0036 | 0.0036 |
| VIG_INSET_FRAC | 0.0056 | 0.0056 |
| VIG_BINS | 18.0000 | 18.0000 |
| VIG_PROFILE_PCT | 98.7773 | 98.7773 |
| VIG_MIN_BIN_SAMPLES | 25.0000 | 25.0000 |
| VIG_MIN_STRENGTH | 0.0200 | 0.0200 |
| VIG_PEAK_CENTER_FRAC | 0.1500 | 0.1500 |
| VIG_TAIL_CUT_REL | 0.9700 | 0.9700 |
| VIG_TAIL_JUMP_MAX | 1.5000 | 1.5000 |

## Aggregate (all rolls)

- rejected_rolls: 0
- median_residual: 0.0110
- max_residual: 0.0428
- n_frames: 12

## Per-roll

### 1905-1  (prep 4.67s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0302,
  "corner_falloff": 0.1561
}
```
### 2209-3  (prep 4.11s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0308,
  "corner_falloff": 0.6491
}
```
### 2305-1  (prep 4.22s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.012,
  "corner_falloff": 0.5343
}
```
### 2306-07-1  (prep 3.85s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0202,
  "corner_falloff": 0.4809
}
```
### 2308-10-1  (prep 4.34s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0067,
  "corner_falloff": 0.5794
}
```
### 2404-06-1  (prep 4.26s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0099,
  "corner_falloff": 0.5662
}
```
### 2406-07-1  (prep 4.27s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0079,
  "corner_falloff": 0.5392
}
```
### 2410-1  (prep 4.47s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0134,
  "corner_falloff": 0.5604
}
```
### 2506-1  (prep 4.41s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0428,
  "corner_falloff": 0.5838
}
```
### 2510-11-1  (prep 4.35s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0054,
  "corner_falloff": 0.511
}
```
### 2511-12-1  (prep 4.42s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0076,
  "corner_falloff": 0.4737
}
```
### 2512-2601-1  (prep 5.13s)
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
| 1905-1 | (roll) | False | 0.0302 | 0.1561 | None | 0.1000 |
| 2306-07-1 | (roll) | False | 0.0202 | 0.4809 | None | 0.4750 |
| 2410-1 | (roll) | False | 0.0134 | 0.5604 | None | 0.7500 |
| 2305-1 | (roll) | False | 0.0120 | 0.5343 | None | 0.6750 |
| 2404-06-1 | (roll) | False | 0.0099 | 0.5662 | None | 0.7250 |
| 2512-2601-1 | (roll) | False | 0.0085 | 0.5154 | None | 0.9250 |
| 2406-07-1 | (roll) | False | 0.0079 | 0.5392 | None | 0.6500 |
| 2511-12-1 | (roll) | False | 0.0076 | 0.4737 | None | 0.4500 |
| 2308-10-1 | (roll) | False | 0.0067 | 0.5794 | None | 0.9500 |
| 2510-11-1 | (roll) | False | 0.0054 | 0.5110 | None | 0.9500 |
