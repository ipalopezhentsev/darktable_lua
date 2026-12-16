# Calibration session — vignette

- comment: Full from-scratch retrain on all 14 GT rolls re-saved 2026-12-13..16 (bias + shadow colour point approach; new scanner colour roll 2208-1). Vignette check: a flat film-scanner roll is no rejection (fixed 2026-12-16) — retrain chain 16Dec2026, step 1 (vignette) on chain_12Dec2026: check
- created: 2026-12-16T02:29:58
- git commit: cc74bfe
- rolls: 1905-1, 2112-2201-1, 2208-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: vignette_fit_rejected_count + median_residual
- base preset: chain_12Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_12Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/vignette/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- fit method: none
- fitted params: a, l, l
- trial count: 1
- wall time: 63.01s (prep 61.67s)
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
- n_frames: 14

## Per-roll

### 1905-1  (prep 3.53s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0302,
  "corner_falloff": 0.1561
}
```
### 2112-2201-1  (prep 4.61s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0129,
  "corner_falloff": 0.0338
}
```
### 2208-1  (prep 4.8s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0032,
  "corner_falloff": 0.0
}
```
### 2209-3  (prep 4.12s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0308,
  "corner_falloff": 0.6491
}
```
### 2305-1  (prep 4.32s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.012,
  "corner_falloff": 0.5343
}
```
### 2306-07-1  (prep 4.24s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0202,
  "corner_falloff": 0.4809
}
```
### 2308-10-1  (prep 4.36s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0067,
  "corner_falloff": 0.5794
}
```
### 2404-06-1  (prep 4.45s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0099,
  "corner_falloff": 0.5662
}
```
### 2406-07-1  (prep 4.42s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0079,
  "corner_falloff": 0.5392
}
```
### 2410-1  (prep 4.59s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0124,
  "corner_falloff": 0.5643
}
```
### 2506-1  (prep 4.48s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0428,
  "corner_falloff": 0.5838
}
```
### 2510-11-1  (prep 4.55s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0054,
  "corner_falloff": 0.511
}
```
### 2511-12-1  (prep 4.44s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0076,
  "corner_falloff": 0.4737
}
```
### 2512-2601-1  (prep 4.76s)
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
| 2112-2201-1 | (roll) | False | 0.0129 | 0.0338 | None | 0.1000 |
| 2410-1 | (roll) | False | 0.0124 | 0.5643 | None | 0.7000 |
| 2305-1 | (roll) | False | 0.0120 | 0.5343 | None | 0.6750 |
| 2404-06-1 | (roll) | False | 0.0099 | 0.5662 | None | 0.7250 |
| 2512-2601-1 | (roll) | False | 0.0085 | 0.5154 | None | 0.9250 |
| 2406-07-1 | (roll) | False | 0.0079 | 0.5392 | None | 0.6500 |
| 2511-12-1 | (roll) | False | 0.0076 | 0.4737 | None | 0.4500 |
| 2308-10-1 | (roll) | False | 0.0067 | 0.5794 | None | 0.9500 |
| 2510-11-1 | (roll) | False | 0.0054 | 0.5110 | None | 0.9500 |
| 2208-1 | (roll) | False | 0.0032 | 0.0000 | vignette negligible | None |
