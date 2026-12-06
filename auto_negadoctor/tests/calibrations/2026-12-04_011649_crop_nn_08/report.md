# Calibration session — crop_nn

- comment: MONO NN crop (reads frames in grey, so it also crops black & white rolls) on the NN film base: same regime and base as crop_nn_cv_nn_base, only mono=1; compare its leave-one-roll-out objective with nn_crop_01Dec2026 (1.4953). B&W rolls join its training once there are B&W crop ground truths.
- created: 2026-12-04T00:25:31
- git commit: 89b0c0a
- rolls: 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's analytical crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=default_nn_base_and_better_crop)
- base preset: default_nn_base_and_better_crop (vignette: default · film_base: nn_base_01Dec2026 · crop: better_crop · inversion: calib_on_two)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 3078.47s (prep 114.06s)
- objective: 5.8186 (analytical base) -> 6.2015 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `default_nn_base_and_better_crop` (its vignette + film base feed the profiles; its analytical crop is the baseline)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate guard ON (an analytical margin past BORDER_MAX_FRAC 0.08 that is deeper than the NN's is kept when the NN gives it ≥ 0.05 probability)
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the base preset's analytical crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | analytical objective | NN objective | Δ | over-trim (NN / analytical) | under-trim (NN / analytical) | violations (NN / analytical) | median edge error (NN / analytical) |
|---|---|---|---|---|---|---|---|---|
| 2306-07-1 | 34 | 1.4323 | 0.6118 | -0.8205 | 0.2261 / 1.1582 | 0.0771 / 0.0548 | 21 / 17 | 0.22% / 0.84% |
| 2308-10-1 | 38 | 2.2170 | 2.0512 | -0.1659 | 1.9998 / 1.6383 | 0.0103 / 0.1157 | 3 / 18 | 0.25% / 1.44% |
| 2506-1 | 38 | 0.6339 | 0.5050 | -0.1289 | 0.1204 / 0.2172 | 0.0769 / 0.0833 | 17 / 18 | 0.07% / 0.15% |
| 2510-11-1 | 38 | 0.5508 | 0.3966 | -0.1542 | 0.3556 / 0.5040 | 0.0082 / 0.0093 | 2 / 3 | 0.25% / 0.25% |
| 2511-12-1 | 37 | 0.4524 | 2.2711 | +1.8187 | 0.2428 / 0.3845 | 0.4057 / 0.0136 | 5 / 7 | 0.15% / 0.20% |
| 2512-2601-1 | 37 | 0.5321 | 0.3658 | -0.1663 | 0.3424 / 0.3882 | 0.0047 / 0.0288 | 2 / 10 | 0.21% / 0.22% |

**Verdict: DO NOT ADOPT** — NN better on 5/6 held-out rolls (needs 5); total held-out objective 6.2015 vs analytical 5.8186 (+7%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 6.2083 | 0.7800 | 1.0857 | 146 |
| 0.700 | 5.6737 | 2.0424 | 0.7263 | 83 |
| 0.800 | 5.8016 | 2.7368 | 0.6130 | 59 |
| 0.833 (used) | 6.2015 | 3.2871 | 0.5829 | 50 |
| 0.900 | 7.0414 | 4.4520 | 0.5179 | 38 |
| 0.950 | 7.7727 | 5.4182 | 0.4709 | 21 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| analytical | 0.30% | 1.80% | 4.19% | 289 |
| NN | 0.20% | 0.45% | 43.64% | 78 |

Wide-rebate guard REJECTED an analytical wide trim the network gave < wide_guard_min_p support on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 222
- objective: 6.2015
- base_objective: 5.8186
- total_overtrim_area: 3.2871
- total_undertrim_area: 0.5829
- base_total_overtrim_area: 4.2904
- base_total_undertrim_area: 0.3056
- containment_violations: 50
- base_containment_violations: 73
- frames_improved: 171
- frames_worse: 50
- median_edge_err: 0.0020
- p90_edge_err: 0.0045
- max_edge_err: 0.4364
- base_median_edge_err: 0.0030
- base_p90_edge_err: 0.0180
- base_max_edge_err: 0.0419
- edges_over_half_pct: 78
- base_edges_over_half_pct: 289
- containment_weight: 5.0000
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 2306-07-1  (prep 51.86s)
```
{
  "n": 34,
  "median_cost": 0.01411441381501262,
  "worst_frames": [
    {
      "stem": "DSC_0014",
      "cost": 0.039502451553349756
    },
    {
      "stem": "DSC_0034",
      "cost": 0.038423153692614766
    },
    {
      "stem": "DSC_0001",
      "cost": 0.03660771549993107
    },
    {
      "stem": "DSC_0011",
      "cost": 0.03475444006881133
    },
    {
      "stem": "DSC_0005",
      "cost": 0.03411270551989115
    }
  ],
  "base_cost_total": 1.4322882013750278,
  "cost_total": 0.611786936637236
}
```
### 2308-10-1  (prep 61.33s)
```
{
  "n": 38,
  "median_cost": 0.015751717286148423,
  "worst_frames": [
    {
      "stem": "DSC_0036",
      "cost": 0.38940737144329957
    },
    {
      "stem": "DSC_0016",
      "cost": 0.3371608884333435
    },
    {
      "stem": "DSC_0014",
      "cost": 0.2928778329227431
    },
    {
      "stem": "DSC_0037",
      "cost": 0.17539582996169822
    },
    {
      "stem": "DSC_0041",
      "cost": 0.14935406963850079
    }
  ],
  "base_cost_total": 2.2170493847140555,
  "cost_total": 2.0511836686986387
}
```
### 2506-1  (prep 0.22s)
```
{
  "n": 38,
  "median_cost": 0.007641249033464602,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.10138731545917175
    },
    {
      "stem": "DSC_0003",
      "cost": 0.034624819430208655
    },
    {
      "stem": "DSC_0005",
      "cost": 0.03102241463019906
    },
    {
      "stem": "DSC_0010",
      "cost": 0.026790263317209424
    },
    {
      "stem": "DSC_0025",
      "cost": 0.02476016435597274
    }
  ],
  "base_cost_total": 0.633898494302686,
  "cost_total": 0.5050035065005125
}
```
### 2510-11-1  (prep 0.19s)
```
{
  "n": 38,
  "median_cost": 0.010127642612672553,
  "worst_frames": [
    {
      "stem": "DSC_0039",
      "cost": 0.026585717453980928
    },
    {
      "stem": "DSC_0035",
      "cost": 0.01999566932201663
    },
    {
      "stem": "DSC_0030",
      "cost": 0.016804978631325938
    },
    {
      "stem": "DSC_0029",
      "cost": 0.01414738091384798
    },
    {
      "stem": "DSC_0012",
      "cost": 0.013937964911018803
    }
  ],
  "base_cost_total": 0.5507715799631967,
  "cost_total": 0.39658370945796095
}
```
### 2511-12-1  (prep 0.22s)
```
{
  "n": 37,
  "median_cost": 0.007567447687208166,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 1.980746090401779
    },
    {
      "stem": "DSC_0011",
      "cost": 0.032754311197424966
    },
    {
      "stem": "DSC_0013",
      "cost": 0.016800857743971515
    },
    {
      "stem": "DSC_0024",
      "cost": 0.01135079690468912
    },
    {
      "stem": "DSC_0032",
      "cost": 0.0111305167442892
    }
  ],
  "base_cost_total": 0.45244608380835927,
  "cost_total": 2.2711472700245157
}
```
### 2512-2601-1  (prep 0.24s)
```
{
  "n": 37,
  "median_cost": 0.008803713893534253,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "cost": 0.03264492036947127
    },
    {
      "stem": "DSC_0037",
      "cost": 0.02102439265612918
    },
    {
      "stem": "DSC_0026",
      "cost": 0.01936292580005155
    },
    {
      "stem": "DSC_0008",
      "cost": 0.01892910874946803
    },
    {
      "stem": "DSC_0029",
      "cost": 0.014387890884896873
    }
  ],
  "base_cost_total": 0.532115948283613,
  "cost_total": 0.36581266895638154
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2511-12-1 | DSC_0002 | 1.9807 | 0.0092 | 0.3943 | False | 0.4204 | 0.0157 | 0.0111 | 0.0009 | True | 0.0195 | 1.9650 | [-0.42042, 0.00599, 0.0045, 0.00449] | [-0.0005, 0.01946, -0.0005, 0.00374] | False | True |
| 2308-10-1 | DSC_0036 | 0.3894 | 0.3894 | 0.0000 | True | 0.4364 | 0.0456 | 0.0456 | 0.0000 | True | 0.0240 | 0.3438 | [0.001, 0.43638, 0.003, 0.00674] | [0.01001, 0.01647, 0.02402, 0.00225] | False | False |
| 2308-10-1 | DSC_0016 | 0.3372 | 0.3372 | 0.0000 | True | 0.3780 | 0.0601 | 0.0601 | 0.0000 | True | 0.0240 | 0.2771 | [0.0015, 0.37799, 0.003, 0.00225] | [0.01752, 0.02395, 0.02252, 0.00599] | False | False |
| 2308-10-1 | DSC_0014 | 0.2929 | 0.2929 | 0.0000 | True | 0.3234 | 0.0388 | 0.0388 | 0.0000 | True | 0.0232 | 0.2541 | [0.003, 0.32335, 0.0015, 0.00599] | [0.01502, 0.0232, 0.0005, 0.00599] | False | False |
| 2308-10-1 | DSC_0037 | 0.1754 | 0.1754 | 0.0000 | True | 0.1909 | 0.0628 | 0.0403 | 0.0045 | False | 0.0315 | 0.1126 | [0.0015, 0.19087, 0.0035, 0.00449] | [-0.003, 0.01497, 0.03153, -0.00225] | False | False |
| 2308-10-1 | DSC_0041 | 0.1494 | 0.1494 | 0.0000 | True | 0.1654 | 0.0550 | 0.0519 | 0.0006 | True | 0.0225 | 0.0943 | [0.0015, 0.16542, 0.0005, 0.00299] | [0.02152, 0.02246, 0.01602, -0.00075] | False | False |
| 2308-10-1 | DSC_0038 | 0.1458 | 0.1458 | 0.0000 | True | 0.1617 | 0.0616 | 0.0616 | 0.0000 | True | 0.0307 | 0.0842 | [0.001, 0.16168, 0.002, 0.00225] | [0.01251, 0.03069, 0.02302, 0.00524] | False | False |
| 2308-10-1 | DSC_0008 | 0.1273 | 0.1153 | 0.0024 | False | 0.1325 | 0.1074 | 0.0418 | 0.0131 | False | 0.0225 | 0.0199 | [0.0005, 0.13249, -0.0015, -0.0015] | [0.02252, 0.02096, -0.01552, 0.00524] | False | False |
| 2506-1 | DSC_0019 | 0.1014 | 0.0018 | 0.0199 | False | 0.0210 | 0.0198 | 0.0014 | 0.0037 | False | 0.0040 | 0.0816 | [0.0005, -0.02096, 0.0015, 0.0] | [-0.004, 0.0015, -0.0, 0.0] | False | False |
| 2306-07-1 | DSC_0014 | 0.0395 | 0.0101 | 0.0059 | False | 0.0075 | 0.0483 | 0.0483 | 0.0000 | True | 0.0210 | -0.0088 | [0.0005, -0.00674, 0.0035, 0.00749] | [0.0005, 0.01347, 0.02102, 0.02096] | False | False |
| 2306-07-1 | DSC_0034 | 0.0384 | 0.0068 | 0.0063 | False | 0.0052 | 0.0581 | 0.0581 | 0.0000 | True | 0.0254 | -0.0197 | [0.004, 0.00374, -0.002, -0.00524] | [0.02352, 0.02545, 0.01502, 0.00374] | False | False |
| 2306-07-1 | DSC_0001 | 0.0366 | 0.0004 | 0.0072 | False | 0.0037 | 0.0431 | 0.0191 | 0.0048 | False | 0.0217 | -0.0065 | [0.0005, -0.00374, -0.0015, -0.00299] | [-0.001, 0.02171, -0.0, -0.00449] | False | False |
| 2306-07-1 | DSC_0011 | 0.0348 | 0.0041 | 0.0061 | False | 0.0060 | 0.0473 | 0.0473 | 0.0000 | True | 0.0230 | -0.0125 | [-0.001, -0.00599, 0.0025, 0.00225] | [0.01552, 0.01497, 0.02302, 0.0015] | False | False |
| 2506-1 | DSC_0003 | 0.0346 | 0.0033 | 0.0063 | False | 0.0045 | 0.0234 | 0.0000 | 0.0047 | False | 0.0040 | 0.0112 | [-0.0015, -0.00449, 0.0035, -0.00075] | [-0.001, 0.0, -0.004, -0.0] | False | False |
| 2306-07-1 | DSC_0005 | 0.0341 | 0.0015 | 0.0065 | False | 0.0075 | 0.0320 | 0.0061 | 0.0052 | False | 0.0060 | 0.0021 | [0.0005, -0.00749, 0.0005, 0.00075] | [0.0035, -0.00599, 0.002, 0.0015] | False | False |
