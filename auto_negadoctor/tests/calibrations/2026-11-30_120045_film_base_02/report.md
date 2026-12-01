# Calibration session — film_base

- comment: grid over BASE_REL_DENSITY_TOL: the report's optimal range = every value that gets each roll's approved base right; the fit takes its middle
- created: 2026-11-30T11:57:41
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: sum over rolls of the global film base's density error beyond base_tol_d vs the APPROVED base (your override, else the inversion GT session's stored winner)
- fit method: grid
- downsample (calibration-only): 2x
- method params: grid_step=per-param (see fitted params / config)
- fitted params: BASE_REL_DENSITY_TOL
- trial count: 50
- wall time: 183.66s (prep 39.94s)
- objective: 0.0000 (init) -> 0.0000 (final)

## Convergence

- method: grid  trials: 50
- grid total combinations: 50
- **optimal range of BASE_REL_DENSITY_TOL: 0.02 … 1** (every value in it scores the best objective; it reaches both ends of the search range, so the data doesn't bound it there: the fit keeps the current value when it is inside, else takes the middle)
- every grid point:

| BASE_REL_DENSITY_TOL | objective |
|---|---|
| 0.02 | 0.0000 |
| 0.04 | 0.0000 |
| 0.06 | 0.0000 |
| 0.08 | 0.0000 |
| 0.1 | 0.0000 |
| 0.12 | 0.0000 |
| 0.14 | 0.0000 |
| 0.16 | 0.0000 |
| 0.18 | 0.0000 |
| 0.2 | 0.0000 |
| 0.22 | 0.0000 |
| 0.24 | 0.0000 |
| 0.26 | 0.0000 |
| 0.28 | 0.0000 |
| 0.3 | 0.0000 |
| 0.32 | 0.0000 |
| 0.34 | 0.0000 |
| 0.36 | 0.0000 |
| 0.38 | 0.0000 |
| 0.4 | 0.0000 |
| 0.42 | 0.0000 |
| 0.44 | 0.0000 |
| 0.46 | 0.0000 |
| 0.48 | 0.0000 |
| 0.5 | 0.0000 |
| 0.52 | 0.0000 |
| 0.54 | 0.0000 |
| 0.56 | 0.0000 |
| 0.58 | 0.0000 |
| 0.6 | 0.0000 |
| 0.62 | 0.0000 |
| 0.64 | 0.0000 |
| 0.66 | 0.0000 |
| 0.68 | 0.0000 |
| 0.7 | 0.0000 |
| 0.72 | 0.0000 |
| 0.74 | 0.0000 |
| 0.76 | 0.0000 |
| 0.78 | 0.0000 |
| 0.8 | 0.0000 |
| 0.82 | 0.0000 |
| 0.84 | 0.0000 |
| 0.86 | 0.0000 |
| 0.88 | 0.0000 |
| 0.9 | 0.0000 |
| 0.92 | 0.0000 |
| 0.94 | 0.0000 |
| 0.96 | 0.0000 |
| 0.98 | 0.0000 |
| 1 | 0.0000 |

- best-so-far improved 1 time(s); curve (trial: objective):
  - 1: 0.0000

## Fitted constants (record-only — adopt by hand)

| constant | init | fitted |
|---|---|---|
| BASE_REL_DENSITY_TOL | 0.1000 | 0.1000 |

## Aggregate (all rolls)

- wrong_rolls: 0
- n_rolls: 4
- max_error_d: 0.0064
- median_error_d: 0.0033
- base_tol_d: 0.0200
- downsample: 2

## Per-roll

### 2506-1  (prep 10.33s)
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
### 2510-11-1  (prep 9.87s)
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
### 2511-12-1  (prep 9.43s)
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
### 2512-2601-1  (prep 10.31s)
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
| 2511-12-1 | DSC_0002 | 0.0064 | True | DSC_0002 | approved_auto | re-measured | [0.0521, 0.0359, 0.4054, 0.9281] |
| 2506-1 | DSC_0002 | 0.0042 | True | DSC_0002 | approved_auto | re-measured | [0.4014, 0.0359, 0.02, 0.9281] |
| 2510-11-1 | DSC_0040 | 0.0024 | True | DSC_0040 | approved_auto | re-measured | [0.028, 0.0359, 0.2172, 0.1737] |
| 2512-2601-1 | DSC_0001 | 0.0012 | True | DSC_0001 | approved_auto | re-measured | [0.4935, 0.0299, 0.02, 0.8204] |
