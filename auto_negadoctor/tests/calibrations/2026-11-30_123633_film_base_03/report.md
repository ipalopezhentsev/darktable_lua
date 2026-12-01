# Calibration session — film_base

- comment: staged-preset provenance check
- created: 2026-11-30T12:36:20
- git commit: 675c750
- rolls: 2512-2601-1
- metric: sum over rolls of the global film base's density error beyond base_tol_d vs the APPROVED base (your override, else the inversion GT session's stored winner)
- base preset: default_better_crop_and_inversion (vignette: default · film_base: default · crop: better_crop · inversion: calib_on_two)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- fit method: none
- trial count: 1
- wall time: 12.59s (prep 11.78s)
- objective: 0.0000 (init) -> 0.0000 (final)

## Convergence

- method: none  trials: 1
- best-so-far improved 1 time(s); curve (trial: objective):
  - 1: 0.0000

## Aggregate (all rolls)

- wrong_rolls: 0
- n_rolls: 1
- max_error_d: 0.0012
- median_error_d: 0.0012
- base_tol_d: 0.0200
- downsample: 2

## Per-roll

### 2512-2601-1  (prep 11.78s)
```
{
  "n": 1,
  "winner": "DSC_0001",
  "error_d": 0.0012,
  "right": true,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```

## Worst frames (find where to look)

| roll | stem | error_d | right | gt_stem | gt_source | gt_value | winner_rect_frac |
|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0001 | 0.0012 | True | DSC_0001 | approved_auto | re-measured | [0.4935, 0.0299, 0.02, 0.8204] |
