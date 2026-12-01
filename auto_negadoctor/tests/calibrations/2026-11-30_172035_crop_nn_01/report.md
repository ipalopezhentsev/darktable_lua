# Calibration session — crop_nn

- comment: NN crop (the swept default regime): leave-one-roll-out verdict vs the analytical better_crop + the final model trained on all rolls.
- created: 2026-11-30T16:52:47
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's analytical crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=default_better_crop_and_inversion)
- base preset: default_better_crop_and_inversion (vignette: default · film_base: default · crop: better_crop · inversion: calib_on_two)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 1667.73s (prep 0.28s)
- objective: 2.1477 (analytical base) -> 1.4974 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `default_better_crop_and_inversion` (its vignette + film base feed the profiles; its analytical crop is the baseline)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate guard ON (an analytical margin past BORDER_MAX_FRAC 0.08 that is deeper than the NN's is kept)
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the base preset's analytical crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | analytical objective | NN objective | Δ | over-trim (NN / analytical) | under-trim (NN / analytical) | violations (NN / analytical) | median edge error (NN / analytical) |
|---|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.6072 | 0.4884 | -0.1188 | 0.1157 / 0.1929 | 0.0746 / 0.0829 | 19 / 18 | 0.07% / 0.15% |
| 2510-11-1 | 38 | 0.4978 | 0.3950 | -0.1028 | 0.3950 / 0.4628 | 0.0000 / 0.0070 | 0 / 3 | 0.25% / 0.25% |
| 2511-12-1 | 37 | 0.5064 | 0.3170 | -0.1894 | 0.2437 / 0.4408 | 0.0147 / 0.0131 | 4 / 7 | 0.15% / 0.20% |
| 2512-2601-1 | 37 | 0.5363 | 0.2970 | -0.2393 | 0.2806 / 0.3924 | 0.0033 / 0.0288 | 2 / 10 | 0.15% / 0.22% |

**Verdict: ADOPT** — NN better on 4/4 held-out rolls (needs 3); total held-out objective 1.4974 vs analytical 2.1477 (-30%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 2.3771 | 0.2859 | 0.4182 | 85 |
| 0.700 | 1.5422 | 0.6322 | 0.1820 | 45 |
| 0.800 | 1.4393 | 0.9048 | 0.1069 | 27 |
| 0.833 (used) | 1.4974 | 1.0350 | 0.0925 | 25 |
| 0.900 | 1.7729 | 1.4663 | 0.0613 | 18 |
| 0.950 | 2.2144 | 2.0115 | 0.0406 | 9 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| analytical | 0.20% | 0.60% | 7.63% | 90 |
| NN | 0.15% | 0.37% | 3.40% | 22 |

Wide-rebate guard kept the analytical margin (network-supported) on: 2511-12-1/DSC_0002

Wide-rebate guard REJECTED an analytical wide trim the network gave < wide_guard_min_p support on: 2511-12-1/DSC_0033

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 150
- objective: 1.4974
- base_objective: 2.1477
- total_overtrim_area: 1.0350
- total_undertrim_area: 0.0925
- base_total_overtrim_area: 1.4889
- base_total_undertrim_area: 0.1318
- containment_violations: 25
- base_containment_violations: 38
- frames_improved: 111
- frames_worse: 38
- median_edge_err: 0.0015
- p90_edge_err: 0.0037
- max_edge_err: 0.0340
- base_median_edge_err: 0.0020
- base_p90_edge_err: 0.0060
- base_max_edge_err: 0.0764
- edges_over_half_pct: 22
- base_edges_over_half_pct: 90
- containment_weight: 5.0000
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 2506-1  (prep 0.07s)
```
{
  "n": 38,
  "median_cost": 0.0080175609741478,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.09416527305748863
    },
    {
      "stem": "DSC_0003",
      "cost": 0.04235897574220927
    },
    {
      "stem": "DSC_0010",
      "cost": 0.027201602800405195
    },
    {
      "stem": "DSC_0005",
      "cost": 0.02514078449707192
    },
    {
      "stem": "DSC_0020",
      "cost": 0.022981064897232565
    }
  ],
  "base_cost_total": 0.607225863588139,
  "cost_total": 0.4884476542410674
}
```
### 2510-11-1  (prep 0.07s)
```
{
  "n": 38,
  "median_cost": 0.009575256394118669,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.041808275341209476
    },
    {
      "stem": "DSC_0016",
      "cost": 0.016452830075584568
    },
    {
      "stem": "DSC_0012",
      "cost": 0.01582308356260452
    },
    {
      "stem": "DSC_0030",
      "cost": 0.01444858031684379
    },
    {
      "stem": "DSC_0029",
      "cost": 0.013213063362763962
    }
  ],
  "base_cost_total": 0.4977750954547362,
  "cost_total": 0.3950114036191881
}
```
### 2511-12-1  (prep 0.07s)
```
{
  "n": 37,
  "median_cost": 0.00756182829536123,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.03863893833953714
    },
    {
      "stem": "DSC_0013",
      "cost": 0.017726933520346697
    },
    {
      "stem": "DSC_0028",
      "cost": 0.013330695965426504
    },
    {
      "stem": "DSC_0038",
      "cost": 0.01199627771484059
    },
    {
      "stem": "DSC_0024",
      "cost": 0.011819454184723646
    }
  ],
  "base_cost_total": 0.5064173454892018,
  "cost_total": 0.3169809030587474
}
```
### 2512-2601-1  (prep 0.07s)
```
{
  "n": 37,
  "median_cost": 0.007806459153764543,
  "worst_frames": [
    {
      "stem": "DSC_0037",
      "cost": 0.017309974645303986
    },
    {
      "stem": "DSC_0011",
      "cost": 0.016296985608362853
    },
    {
      "stem": "DSC_0029",
      "cost": 0.012039734345123567
    },
    {
      "stem": "DSC_0024",
      "cost": 0.011106540672408936
    },
    {
      "stem": "DSC_0027",
      "cost": 0.011085936235636834
    }
  ],
  "base_cost_total": 0.5363237488985992,
  "cost_total": 0.29698935462408516
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2506-1 | DSC_0019 | 0.0942 | 0.0016 | 0.0185 | False | 0.0195 | 0.0198 | 0.0014 | 0.0037 | False | 0.0040 | 0.0744 | [0.0, -0.01946, 0.001, 0.00075] | [-0.004, 0.0015, -0.0, 0.0] | False | False |
| 2506-1 | DSC_0003 | 0.0424 | 0.0028 | 0.0079 | False | 0.0045 | 0.0211 | 0.0000 | 0.0042 | False | 0.0040 | 0.0213 | [-0.0025, -0.00449, 0.003, -0.0015] | [-0.0005, 0.0, -0.004, -0.0] | False | False |
| 2510-11-1 | DSC_0040 | 0.0418 | 0.0418 | 0.0000 | True | 0.0340 | 0.0085 | 0.0085 | 0.0000 | True | 0.0067 | 0.0334 | [0.002, 0.00749, 0.03403, 0.0015] | [0.001, 0.00674, -0.0, 0.0015] | False | False |
| 2511-12-1 | DSC_0011 | 0.0386 | 0.0030 | 0.0071 | False | 0.0075 | 0.0140 | 0.0000 | 0.0028 | False | 0.0030 | 0.0246 | [0.0025, -0.00749, 0.0, 0.00075] | [-0.003, 0.0, 0.0, 0.0] | False | False |
| 2506-1 | DSC_0010 | 0.0272 | 0.0059 | 0.0043 | False | 0.0037 | 0.0212 | 0.0000 | 0.0042 | False | 0.0045 | 0.0060 | [-0.0015, -0.00299, 0.0025, 0.00374] | [0.0, 0.0, -0.0045, -0.0] | False | False |
| 2506-1 | DSC_0005 | 0.0251 | 0.0028 | 0.0045 | False | 0.0030 | 0.0182 | 0.0182 | 0.0000 | True | 0.0195 | 0.0069 | [-0.001, -0.0015, 0.003, -0.00225] | [0.0, 0.0, 0.01952, 0.0] | False | False |
| 2506-1 | DSC_0020 | 0.0230 | 0.0005 | 0.0045 | False | 0.0030 | 0.0337 | 0.0007 | 0.0066 | False | 0.0040 | -0.0107 | [-0.001, -0.00299, 0.0005, -0.00075] | [-0.004, 0.00075, -0.0015, -0.0015] | False | False |
| 2506-1 | DSC_0011 | 0.0227 | 0.0122 | 0.0021 | False | 0.0125 | 0.0311 | 0.0159 | 0.0030 | False | 0.0140 | -0.0084 | [0.01251, -0.00225, 0.0005, -0.0] | [0.01401, -0.00225, -0.001, 0.00299] | False | False |
| 2506-1 | DSC_0009 | 0.0210 | 0.0068 | 0.0028 | False | 0.0030 | 0.0076 | 0.0076 | 0.0000 | True | 0.0030 | 0.0135 | [0.003, -0.00299, 0.002, 0.00225] | [0.003, 0.00225, 0.0005, 0.00225] | False | False |
| 2511-12-1 | DSC_0013 | 0.0177 | 0.0071 | 0.0021 | False | 0.0035 | 0.0069 | 0.0069 | 0.0000 | True | 0.0045 | 0.0109 | [0.0035, -0.00225, 0.001, 0.00299] | [0.0015, 0.00075, 0.0005, 0.00449] | False | False |
| 2506-1 | DSC_0025 | 0.0177 | 0.0035 | 0.0028 | False | 0.0030 | 0.0066 | 0.0031 | 0.0007 | True | 0.0022 | 0.0111 | [0.0, -0.00299, 0.0015, 0.00225] | [0.0, -0.00075, 0.001, 0.00225] | False | False |
| 2512-2601-1 | DSC_0037 | 0.0173 | 0.0056 | 0.0023 | False | 0.0030 | 0.0237 | 0.0121 | 0.0023 | False | 0.0067 | -0.0064 | [0.0015, 0.00299, -0.0025, 0.0015] | [0.0025, 0.00674, -0.0025, 0.00374] | False | False |
| 2510-11-1 | DSC_0016 | 0.0165 | 0.0165 | 0.0000 | True | 0.0082 | 0.0146 | 0.0146 | 0.0000 | True | 0.0075 | 0.0019 | [0.0035, 0.00823, 0.002, 0.00374] | [0.003, 0.00749, 0.002, 0.00299] | False | False |
| 2512-2601-1 | DSC_0011 | 0.0163 | 0.0163 | 0.0000 | True | 0.0090 | 0.0087 | 0.0087 | 0.0000 | True | 0.0030 | 0.0076 | [0.002, 0.00898, 0.0025, 0.00374] | [0.003, 0.00299, 0.0025, 0.00075] | False | False |
| 2510-11-1 | DSC_0012 | 0.0158 | 0.0158 | 0.0000 | True | 0.0052 | 0.0149 | 0.0149 | 0.0000 | True | 0.0060 | 0.0009 | [0.004, 0.00524, 0.003, 0.00449] | [0.004, 0.00599, 0.002, 0.00374] | False | False |
