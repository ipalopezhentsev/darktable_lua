# Calibration session — vignette

- comment: retrain chain 01Dec2026, step 1 (vignette) on default_nn_base_nn_crop_and_nn_direct_inversion: check
- created: 2026-12-01T08:36:01
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: vignette_fit_rejected_count + median_residual
- base preset: default_nn_base_nn_crop_and_nn_direct_inversion (vignette: default · film_base: nn_base_01Dec2026 · crop: nn_crop_01Dec2026 · inversion: nn_direct_01Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/vignette/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- fit method: none
- fitted params: a, l, l
- trial count: 1
- wall time: 17.58s (prep 17.09s)
- objective: 0.0067 (init) -> 0.0067 (final)

## Convergence

- method: none  trials: 1
- best-so-far improved 1 time(s); curve (trial: objective):
  - 1: 0.0067

## Fitted constants (record-only — adopt by hand)

| constant | init | fitted |
|---|---|---|
| BORDER_DARK_THR | 0.0200 | 0.0200 |
| BORDER_PAD_FRAC | 0.0040 | 0.0040 |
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

- rejected_rolls: 0
- median_residual: 0.0067
- max_residual: 0.0452
- n_frames: 4

## Per-roll

### 2506-1  (prep 4.51s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0452,
  "corner_falloff": 0.5876
}
```
### 2510-11-1  (prep 4.22s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.0059,
  "corner_falloff": 0.5175
}
```
### 2511-12-1  (prep 4.19s)
```
{
  "n": 1,
  "rejected": false,
  "residual": 0.006,
  "corner_falloff": 0.4737
}
```
### 2512-2601-1  (prep 4.17s)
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
| 2512-2601-1 | (roll) | False | 0.0075 | 0.5192 | None | 0.6000 |
| 2511-12-1 | (roll) | False | 0.0060 | 0.4737 | None | 0.4500 |
| 2510-11-1 | (roll) | False | 0.0059 | 0.5175 | None | 0.5500 |
