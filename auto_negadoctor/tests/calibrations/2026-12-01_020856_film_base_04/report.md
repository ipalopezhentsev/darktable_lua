# Calibration session — film_base

- comment: analytical film base on the 8 film-base ground-truth rolls (4 fixture rolls + 4 film-base-only rolls of 2026-11-30); the baseline of film_base_nn
- created: 2026-12-01T02:07:16
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1, 2305-1, 2404-06-1, 2406-07-1, 2410-1
- metric: sum over rolls of the global film base's density error beyond base_tol_d vs the APPROVED base (your override, else the inversion GT session's stored winner)
- base preset: default_nn_crop_and_nn_direct_inversion (vignette: default · film_base: default · crop: nn_crop_30Nov2026 · inversion: nn_direct_30Nov2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/film_base/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- fit method: none
- trial count: 1
- wall time: 100.45s (prep 93.63s)
- objective: 0.1776 (init) -> 0.1776 (final)

## Convergence

- method: none  trials: 1
- best-so-far improved 1 time(s); curve (trial: objective):
  - 1: 0.1776

## Aggregate (all rolls)

- wrong_rolls: 1
- n_rolls: 8
- max_error_d: 0.1976
- median_error_d: 0.0055
- base_tol_d: 0.0200
- downsample: 2

## Per-roll

### 2506-1  (prep 11.36s)
```
{
  "n": 1,
  "winner": "DSC_0002",
  "error_d": 0.0042,
  "right": true,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2510-11-1  (prep 12.13s)
```
{
  "n": 1,
  "winner": "DSC_0040",
  "error_d": 0.0024,
  "right": true,
  "approved": "DSC_0040",
  "approved_source": "approved_auto"
}
```
### 2511-12-1  (prep 11.36s)
```
{
  "n": 1,
  "winner": "DSC_0002",
  "error_d": 0.0064,
  "right": true,
  "approved": "DSC_0002",
  "approved_source": "approved_auto"
}
```
### 2512-2601-1  (prep 11.33s)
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
### 2305-1  (prep 11.97s)
```
{
  "n": 1,
  "winner": "DSC_0001",
  "error_d": 0.0063,
  "right": true,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2404-06-1  (prep 11.38s)
```
{
  "n": 1,
  "winner": "DSC_0001",
  "error_d": 0.0047,
  "right": true,
  "approved": "DSC_0001",
  "approved_source": "approved_auto"
}
```
### 2406-07-1  (prep 11.62s)
```
{
  "n": 1,
  "winner": "DSC_0002",
  "error_d": 0.0106,
  "right": true,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```
### 2410-1  (prep 12.48s)
```
{
  "n": 1,
  "winner": "DSC_0030",
  "error_d": 0.1976,
  "right": false,
  "approved": "DSC_0001",
  "approved_source": "override"
}
```

## Worst frames (find where to look)

| roll | stem | error_d | right | gt_stem | gt_source | gt_value | winner_rect_frac |
|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0030 | 0.1976 | False | DSC_0001 | override | re-measured | [0.7868, 0.5629, 0.1001, 0.1856] |
| 2406-07-1 | DSC_0002 | 0.0106 | True | DSC_0001 | override | re-measured | [0.6667, 0.7844, 0.2693, 0.1377] |
| 2511-12-1 | DSC_0002 | 0.0064 | True | DSC_0002 | approved_auto | re-measured | [0.0521, 0.0359, 0.4054, 0.9281] |
| 2305-1 | DSC_0001 | 0.0063 | True | DSC_0001 | approved_auto | re-measured | [0.5546, 0.0778, 0.028, 0.8503] |
| 2404-06-1 | DSC_0001 | 0.0047 | True | DSC_0001 | approved_auto | re-measured | [0.6186, 0.0719, 0.028, 0.8503] |
| 2506-1 | DSC_0002 | 0.0042 | True | DSC_0002 | approved_auto | re-measured | [0.4014, 0.0359, 0.02, 0.9281] |
| 2510-11-1 | DSC_0040 | 0.0024 | True | DSC_0040 | approved_auto | re-measured | [0.028, 0.0359, 0.2172, 0.1737] |
| 2512-2601-1 | DSC_0001 | 0.0012 | True | DSC_0001 | approved_auto | re-measured | [0.4935, 0.0299, 0.02, 0.8204] |
