# Calibration session — crop_nn

- comment: Full from-scratch retrain after all 12 GT rolls were re-saved on chain_09Dec2026 with orientation (2026-12-09/10) — retrain chain 10Dec2026, step 3 (crop) on chain_10Dec2026_2_film_base
- created: 2026-12-10T00:36:42
- git commit: 5f3ead4
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_10Dec2026_2_film_base)
- base preset: chain_10Dec2026_2_film_base (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_09Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 5686.66s (prep 433.52s)
- objective: 2.2325 (baseline: the base preset's own result) -> 2.2116 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_10Dec2026_2_film_base` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured band past the holder, kept when the NN gives it ≥ 0.05 probability); roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop)

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.3201 † | 0.3103 | -0.0098 | 0.1395 / 0.1395 | 0.0342 / 0.0361 | 11 / 12 | 0.10% / 0.10% |
| 2404-06-1 | 37 | 0.2729 † | 0.2554 | -0.0175 | 0.2260 / 0.2380 | 0.0059 / 0.0070 | 4 / 4 | 0.15% / 0.15% |
| 2406-07-1 | 37 | 0.3130 † | 0.3119 | -0.0011 | 0.3021 / 0.3032 | 0.0020 / 0.0020 | 1 / 0 | 0.24% / 0.24% |
| 2410-1 | 39 | 0.2588 † | 0.2646 | +0.0058 | 0.2507 / 0.2503 | 0.0028 / 0.0017 | 1 / 1 | 0.15% / 0.15% |
| 2506-1 | 38 | 0.2560 † | 0.2572 | +0.0012 | 0.2196 / 0.2219 | 0.0075 / 0.0068 | 4 / 3 | 0.15% / 0.15% |
| 2510-11-1 | 38 | 0.2841 † | 0.2873 | +0.0033 | 0.2708 / 0.2699 | 0.0033 / 0.0028 | 1 / 1 | 0.15% / 0.15% |
| 2511-12-1 | 37 | 0.2699 † | 0.2636 | -0.0063 | 0.2613 / 0.2628 | 0.0005 / 0.0014 | 0 / 1 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.2578 | 0.2613 | +0.0035 | 0.2518 / 0.2578 | 0.0019 / 0.0000 | 0 / 0 | 0.15% / 0.15% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-09_093645_crop_nn_19` (live in-sample 0.2432)
- 2404-06-1: from `2026-12-09_093645_crop_nn_19` (live in-sample 0.2284)
- 2406-07-1: from `2026-12-09_093645_crop_nn_19` (live in-sample 0.2324)
- 2410-1: from `2026-12-09_093645_crop_nn_19` (live in-sample 0.2415)
- 2506-1: from `2026-12-09_093645_crop_nn_19` (live in-sample 0.2591)
- 2510-11-1: from `2026-12-09_093645_crop_nn_19` (live in-sample 0.2618)
- 2511-12-1: from `2026-12-09_093645_crop_nn_19` (live in-sample 0.2501)

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2512-2601-1: 2026-12-09_093645_crop_nn_19: its ground truth changed since that session (digest 8725633621d2ab36 -> 13bce53fb208df4b)

**Verdict:DO NOT ADOPT** — NN better on 4/8 held-out rolls (needs 6); total held-out objective 2.2116 vs baseline 2.2325 (-1%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 3.1483 | 0.4526 | 0.5391 | 161 |
| 0.700 | 1.9981 | 1.1458 | 0.1705 | 62 |
| 0.800 | 2.0987 | 1.6903 | 0.0817 | 32 |
| 0.833 (used) | 2.2116 | 1.9217 | 0.0580 | 22 |
| 0.900 | 2.6666 | 2.5181 | 0.0297 | 11 |
| 0.950 | 3.2947 | 3.2250 | 0.0139 | 7 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.15% | 0.22% | 0.60% | 1 |
| NN | 0.15% | 0.30% | 1.15% | 13 |

Wide-rebate check (a deliberately scanned rebate band) on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 302
- objective: 2.2116
- base_objective: 2.2325
- total_overtrim_area: 1.9217
- total_undertrim_area: 0.0580
- base_total_overtrim_area: 1.9433
- base_total_undertrim_area: 0.0578
- containment_violations: 22
- base_containment_violations: 22
- frames_improved: 129
- frames_worse: 164
- median_edge_err: 0.0015
- p90_edge_err: 0.0030
- max_edge_err: 0.0115
- base_median_edge_err: 0.0015
- base_p90_edge_err: 0.0022
- base_max_edge_err: 0.0060
- edges_over_half_pct: 13
- base_edges_over_half_pct: 1
- containment_weight: 5.0000
- base_objective_insample: 1.9743
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 32.25s)
```
{
  "n": 39,
  "median_cost": 0.005438447429465394,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 0.024257041472610333
    },
    {
      "stem": "DSC_0008",
      "cost": 0.02349542656428884
    },
    {
      "stem": "DSC_0007",
      "cost": 0.02130835925746106
    },
    {
      "stem": "DSC_0001",
      "cost": 0.021269023514532494
    },
    {
      "stem": "DSC_0004",
      "cost": 0.018489672307037578
    }
  ],
  "base_cost_total": 0.24317094040147932,
  "cost_total": 0.3103076879274484
}
```
### 2404-06-1  (prep 35.56s)
```
{
  "n": 37,
  "median_cost": 0.006739898581215946,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "cost": 0.01461828595062128
    },
    {
      "stem": "DSC_0008",
      "cost": 0.01245032457607308
    },
    {
      "stem": "DSC_0035",
      "cost": 0.011599548650446854
    },
    {
      "stem": "DSC_0034",
      "cost": 0.010708687729645814
    },
    {
      "stem": "DSC_0025",
      "cost": 0.01066373259487032
    }
  ],
  "base_cost_total": 0.22839418760077443,
  "cost_total": 0.2553957400514287
}
```
### 2406-07-1  (prep 36.32s)
```
{
  "n": 37,
  "median_cost": 0.008291225357093621,
  "worst_frames": [
    {
      "stem": "DSC_0023",
      "cost": 0.013550601499703297
    },
    {
      "stem": "DSC_0016",
      "cost": 0.01177974381567196
    },
    {
      "stem": "DSC_0020",
      "cost": 0.01144857432282582
    },
    {
      "stem": "DSC_0004",
      "cost": 0.01093908279537022
    },
    {
      "stem": "DSC_0034",
      "cost": 0.01046817775859692
    }
  ],
  "base_cost_total": 0.23242516468564373,
  "cost_total": 0.3119058429687172
}
```
### 2410-1  (prep 38.23s)
```
{
  "n": 39,
  "median_cost": 0.006557830285375195,
  "worst_frames": [
    {
      "stem": "DSC_0035",
      "cost": 0.011441081800363238
    },
    {
      "stem": "DSC_0028",
      "cost": 0.010722174270078462
    },
    {
      "stem": "DSC_0013",
      "cost": 0.010071448694203185
    },
    {
      "stem": "DSC_0010",
      "cost": 0.009413230595865326
    },
    {
      "stem": "DSC_0031",
      "cost": 0.009410982839126551
    }
  ],
  "base_cost_total": 0.24153270036503569,
  "cost_total": 0.2645785755815696
}
```
### 2506-1  (prep 39.44s)
```
{
  "n": 38,
  "median_cost": 0.005800148951346557,
  "worst_frames": [
    {
      "stem": "DSC_0003",
      "cost": 0.018209077340813867
    },
    {
      "stem": "DSC_0011",
      "cost": 0.01274702846559134
    },
    {
      "stem": "DSC_0018",
      "cost": 0.011603669537801273
    },
    {
      "stem": "DSC_0025",
      "cost": 0.011116280951610293
    },
    {
      "stem": "DSC_0020",
      "cost": 0.010930841020661379
    }
  ],
  "base_cost_total": 0.25907943872015726,
  "cost_total": 0.2572033110955267
}
```
### 2510-11-1  (prep 41.28s)
```
{
  "n": 38,
  "median_cost": 0.006754509000017983,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.021405387423351494
    },
    {
      "stem": "DSC_0025",
      "cost": 0.014672606738475001
    },
    {
      "stem": "DSC_0010",
      "cost": 0.012504645363926802
    },
    {
      "stem": "DSC_0012",
      "cost": 0.009503515491539443
    },
    {
      "stem": "DSC_0036",
      "cost": 0.009241651831472191
    }
  ],
  "base_cost_total": 0.26179772586958217,
  "cost_total": 0.2873423573273873
}
```
### 2511-12-1  (prep 41.8s)
```
{
  "n": 37,
  "median_cost": 0.007371892850934767,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "cost": 0.010428092763422105
    },
    {
      "stem": "DSC_0012",
      "cost": 0.01020106933280586
    },
    {
      "stem": "DSC_0007",
      "cost": 0.009497521473569378
    },
    {
      "stem": "DSC_0002",
      "cost": 0.008912355469241696
    },
    {
      "stem": "DSC_0009",
      "cost": 0.008806336276396157
    }
  ],
  "base_cost_total": 0.2500786714858571,
  "cost_total": 0.263598928269587
}
```
### 2512-2601-1  (prep 43.33s)
```
{
  "n": 37,
  "median_cost": 0.007116397834960709,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.01433431934928941
    },
    {
      "stem": "DSC_0034",
      "cost": 0.011386761012509515
    },
    {
      "stem": "DSC_0011",
      "cost": 0.010670475865086643
    },
    {
      "stem": "DSC_0033",
      "cost": 0.009941453429477382
    },
    {
      "stem": "DSC_0007",
      "cost": 0.008841176505847164
    }
  ],
  "base_cost_total": 0.2577974681268094,
  "cost_total": 0.2612725000449551
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2305-1 | DSC_0002 | 0.0243 | 0.0013 | 0.0046 | False | 0.0037 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0177 | [0.0015, -0.0015, -0.0, -0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0008 | 0.0235 | 0.0039 | 0.0039 | False | 0.0045 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0174 | [-0.0045, 0.0015, 0.003, 0.0] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0040 | 0.0214 | 0.0214 | 0.0000 | True | 0.0105 | 0.0069 | 0.0069 | 0.0000 | True | 0.0022 | 0.0145 | [0.002, 0.01048, 0.00551, 0.00524] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0007 | 0.0213 | 0.0007 | 0.0041 | False | 0.0022 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0148 | [-0.001, -0.00225, -0.0015, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0001 | 0.0213 | 0.0007 | 0.0041 | False | 0.0025 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0148 | [-0.0015, -0.00075, -0.0025, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0004 | 0.0185 | 0.0000 | 0.0037 | False | 0.0020 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0120 | [-0.002, -0.00075, -0.0, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0003 | 0.0182 | 0.0042 | 0.0028 | False | 0.0030 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0117 | [0.0005, -0.00299, 0.0025, 0.0015] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0025 | 0.0147 | 0.0052 | 0.0019 | False | 0.0037 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0076 | [-0.002, 0.00075, 0.001, 0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2404-06-1 | DSC_0033 | 0.0146 | 0.0081 | 0.0013 | False | 0.0040 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0081 | [0.004, -0.0015, 0.003, 0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2512-2601-1 | DSC_0008 | 0.0143 | 0.0143 | 0.0000 | True | 0.0060 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0080 | [0.00601, 0.00599, 0.001, 0.00225] | [0.0015, 0.0015, 0.0015, 0.00225] | False | False | False |
| 2406-07-1 | DSC_0023 | 0.0136 | 0.0136 | 0.0000 | True | 0.0045 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0070 | [0.0035, 0.00449, 0.003, 0.00449] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0011 | 0.0127 | 0.0127 | 0.0000 | True | 0.0115 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0056 | [0.01151, 0.00075, 0.0005, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0010 | 0.0125 | 0.0125 | 0.0000 | True | 0.0075 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0054 | [0.00751, 0.00225, 0.002, 0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2404-06-1 | DSC_0008 | 0.0125 | 0.0059 | 0.0013 | False | 0.0030 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0059 | [-0.0015, 0.00225, 0.0015, 0.00299] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2406-07-1 | DSC_0016 | 0.0118 | 0.0118 | 0.0000 | True | 0.0045 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0057 | [0.002, 0.00299, 0.004, 0.00449] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
