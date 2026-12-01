# Calibration session — crop_nn

- comment: speed study: 100 epochs (seed 0) vs 200 — same regime otherwise (fewer-pass GroupNorm)
- created: 2026-12-01T21:11:23
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's analytical crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=100, ensemble=5, ch=32, q=0.833, base=default_nn_base_and_better_crop)
- base preset: default_nn_base_and_better_crop (vignette: default · film_base: nn_base_01Dec2026 · crop: better_crop · inversion: calib_on_two)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 710.32s (prep 0.43s)
- objective: 2.1692 (analytical base) -> 1.5924 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `default_nn_base_and_better_crop` (its vignette + film base feed the profiles; its analytical crop is the baseline)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate guard ON (an analytical margin past BORDER_MAX_FRAC 0.08 that is deeper than the NN's is kept when the NN gives it ≥ 0.05 probability)
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 100 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the base preset's analytical crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | analytical objective | NN objective | Δ | over-trim (NN / analytical) | under-trim (NN / analytical) | violations (NN / analytical) | median edge error (NN / analytical) |
|---|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.6339 | 0.4944 | -0.1395 | 0.1135 / 0.2172 | 0.0762 / 0.0833 | 19 / 18 | 0.07% / 0.15% |
| 2510-11-1 | 38 | 0.5508 | 0.4638 | -0.0870 | 0.4602 / 0.5040 | 0.0007 / 0.0093 | 0 / 3 | 0.25% / 0.25% |
| 2511-12-1 | 37 | 0.4524 | 0.3130 | -0.1394 | 0.2458 / 0.3845 | 0.0135 / 0.0136 | 5 / 7 | 0.15% / 0.20% |
| 2512-2601-1 | 37 | 0.5321 | 0.3212 | -0.2109 | 0.3048 / 0.3882 | 0.0033 / 0.0288 | 2 / 10 | 0.20% / 0.22% |

**Verdict: ADOPT** — NN better on 4/4 held-out rolls (needs 3); total held-out objective 1.5924 vs analytical 2.1692 (-27%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 2.4206 | 0.3083 | 0.4225 | 87 |
| 0.700 | 1.5881 | 0.6592 | 0.1858 | 43 |
| 0.800 | 1.4999 | 0.9348 | 0.1130 | 28 |
| 0.833 (used) | 1.5924 | 1.1243 | 0.0936 | 26 |
| 0.900 | 2.0504 | 1.7557 | 0.0589 | 15 |
| 0.950 | 2.4618 | 2.2649 | 0.0394 | 10 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| analytical | 0.20% | 0.60% | 4.19% | 92 |
| NN | 0.15% | 0.37% | 8.61% | 24 |

Wide-rebate guard kept the analytical margin (network-supported) on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 150
- objective: 1.5924
- base_objective: 2.1692
- total_overtrim_area: 1.1243
- total_undertrim_area: 0.0936
- base_total_overtrim_area: 1.4939
- base_total_undertrim_area: 0.1351
- containment_violations: 26
- base_containment_violations: 38
- frames_improved: 108
- frames_worse: 42
- median_edge_err: 0.0015
- p90_edge_err: 0.0037
- max_edge_err: 0.0861
- base_median_edge_err: 0.0020
- base_p90_edge_err: 0.0060
- base_max_edge_err: 0.0419
- edges_over_half_pct: 24
- base_edges_over_half_pct: 92
- containment_weight: 5.0000
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 2506-1  (prep 0.12s)
```
{
  "n": 38,
  "median_cost": 0.008017748287209366,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.0938651975328622
    },
    {
      "stem": "DSC_0003",
      "cost": 0.036979344614075156
    },
    {
      "stem": "DSC_0005",
      "cost": 0.027948232663801524
    },
    {
      "stem": "DSC_0010",
      "cost": 0.02766239293185401
    },
    {
      "stem": "DSC_0011",
      "cost": 0.027381048713384044
    }
  ],
  "base_cost_total": 0.633898494302686,
  "cost_total": 0.49444354534174895
}
```
### 2510-11-1  (prep 0.1s)
```
{
  "n": 38,
  "median_cost": 0.010361596626566686,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.08867700035364706
    },
    {
      "stem": "DSC_0016",
      "cost": 0.02138290985596375
    },
    {
      "stem": "DSC_0030",
      "cost": 0.015158871446296596
    },
    {
      "stem": "DSC_0012",
      "cost": 0.01511466556376736
    },
    {
      "stem": "DSC_0035",
      "cost": 0.014869660079240917
    }
  ],
  "base_cost_total": 0.5507715799631967,
  "cost_total": 0.4637882643122164
}
```
### 2511-12-1  (prep 0.1s)
```
{
  "n": 37,
  "median_cost": 0.007538976101850353,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.03579177980375585
    },
    {
      "stem": "DSC_0010",
      "cost": 0.016287619955284625
    },
    {
      "stem": "DSC_0028",
      "cost": 0.01379860399321477
    },
    {
      "stem": "DSC_0013",
      "cost": 0.013710566854279429
    },
    {
      "stem": "DSC_0024",
      "cost": 0.011819454184723646
    }
  ],
  "base_cost_total": 0.45244608380835927,
  "cost_total": 0.3130237273201345
}
```
### 2512-2601-1  (prep 0.11s)
```
{
  "n": 37,
  "median_cost": 0.008242149334963707,
  "worst_frames": [
    {
      "stem": "DSC_0037",
      "cost": 0.01777863192533851
    },
    {
      "stem": "DSC_0011",
      "cost": 0.016296985608362853
    },
    {
      "stem": "DSC_0008",
      "cost": 0.014485293676910444
    },
    {
      "stem": "DSC_0024",
      "cost": 0.01228436520352688
    },
    {
      "stem": "DSC_0029",
      "cost": 0.011797351243459028
    }
  ],
  "base_cost_total": 0.532115948283613,
  "cost_total": 0.32117596638554724
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2506-1 | DSC_0019 | 0.0939 | 0.0014 | 0.0185 | False | 0.0195 | 0.0198 | 0.0014 | 0.0037 | False | 0.0040 | 0.0741 | [0.0, -0.01946, 0.0015, 0.0] | [-0.004, 0.0015, -0.0, 0.0] | False | False |
| 2510-11-1 | DSC_0040 | 0.0887 | 0.0887 | 0.0000 | True | 0.0861 | 0.0271 | 0.0085 | 0.0037 | False | 0.0067 | 0.0615 | [0.0025, 0.08608, 0.00851, 0.00075] | [0.001, 0.00674, -0.004, 0.0015] | False | False |
| 2506-1 | DSC_0003 | 0.0370 | 0.0033 | 0.0067 | False | 0.0045 | 0.0234 | 0.0000 | 0.0047 | False | 0.0040 | 0.0136 | [-0.002, -0.00449, 0.0035, -0.00075] | [-0.001, 0.0, -0.004, -0.0] | False | False |
| 2511-12-1 | DSC_0011 | 0.0358 | 0.0038 | 0.0064 | False | 0.0067 | 0.0140 | 0.0000 | 0.0028 | False | 0.0030 | 0.0218 | [0.0025, -0.00674, 0.0, 0.0015] | [-0.003, 0.0, 0.0, 0.0] | False | False |
| 2506-1 | DSC_0005 | 0.0279 | 0.0033 | 0.0049 | False | 0.0035 | 0.0182 | 0.0182 | 0.0000 | True | 0.0195 | 0.0097 | [-0.0015, -0.0015, 0.0035, -0.00225] | [0.0, 0.0, 0.01952, 0.0] | False | False |
| 2506-1 | DSC_0010 | 0.0277 | 0.0064 | 0.0043 | False | 0.0037 | 0.0212 | 0.0000 | 0.0042 | False | 0.0045 | 0.0065 | [-0.0015, -0.00299, 0.003, 0.00374] | [0.0, 0.0, -0.0045, -0.0] | False | False |
| 2506-1 | DSC_0011 | 0.0274 | 0.0134 | 0.0028 | False | 0.0135 | 0.0311 | 0.0159 | 0.0030 | False | 0.0140 | -0.0037 | [0.01351, -0.00299, -0.0, 0.00075] | [0.01401, -0.00225, -0.001, 0.00299] | False | False |
| 2506-1 | DSC_0020 | 0.0241 | 0.0005 | 0.0047 | False | 0.0022 | 0.0337 | 0.0007 | 0.0066 | False | 0.0040 | -0.0096 | [-0.002, -0.00225, 0.0005, -0.00075] | [-0.004, 0.00075, -0.0015, -0.0015] | False | False |
| 2510-11-1 | DSC_0016 | 0.0214 | 0.0214 | 0.0000 | True | 0.0135 | 0.0146 | 0.0146 | 0.0000 | True | 0.0075 | 0.0068 | [0.0035, 0.01347, 0.002, 0.00374] | [0.003, 0.00749, 0.002, 0.00299] | False | False |
| 2506-1 | DSC_0009 | 0.0203 | 0.0061 | 0.0028 | False | 0.0030 | 0.0076 | 0.0076 | 0.0000 | True | 0.0030 | 0.0128 | [0.003, -0.00299, 0.002, 0.0015] | [0.003, 0.00225, 0.0005, 0.00225] | False | False |
| 2506-1 | DSC_0025 | 0.0181 | 0.0040 | 0.0028 | False | 0.0030 | 0.0066 | 0.0031 | 0.0007 | True | 0.0022 | 0.0115 | [0.0005, -0.00299, 0.0015, 0.00225] | [0.0, -0.00075, 0.001, 0.00225] | False | False |
| 2512-2601-1 | DSC_0037 | 0.0178 | 0.0061 | 0.0023 | False | 0.0030 | 0.0237 | 0.0121 | 0.0023 | False | 0.0067 | -0.0060 | [0.002, 0.00299, -0.0025, 0.0015] | [0.0025, 0.00674, -0.0025, 0.00374] | False | False |
| 2512-2601-1 | DSC_0011 | 0.0163 | 0.0163 | 0.0000 | True | 0.0090 | 0.0087 | 0.0087 | 0.0000 | True | 0.0030 | 0.0076 | [0.002, 0.00898, 0.0025, 0.00374] | [0.003, 0.00299, 0.0025, 0.00075] | False | False |
| 2511-12-1 | DSC_0010 | 0.0163 | 0.0069 | 0.0019 | False | 0.0030 | 0.0111 | 0.0111 | 0.0000 | True | 0.0052 | 0.0052 | [-0.002, 0.00299, 0.0015, 0.00299] | [0.0025, 0.00524, 0.0005, 0.00374] | False | False |
| 2506-1 | DSC_0018 | 0.0153 | 0.0024 | 0.0026 | False | 0.0022 | 0.0122 | 0.0075 | 0.0009 | False | 0.0030 | 0.0031 | [0.001, -0.00225, -0.0005, 0.0015] | [0.002, 0.00299, -0.001, 0.00299] | False | False |
