# Calibration session — crop_nn

- comment: new B&W GT roll 2112-2201-1 (PrimeFilm XEs scanner); verdict mode, no adopt-all; resumed at crop on chain_10Dec2026_orient (vignette kept: vignette_13; film base retrain film_base_nn_10 = byte-identical weights to nn_base_10Dec2026, kept) — retrain chain 12Dec2026, step 3 (crop) on chain_10Dec2026_orient
- created: 2026-12-12T01:33:40
- git commit: 18af9b4
- rolls: 1905-1, 2112-2201-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_10Dec2026_orient)
- base preset: chain_10Dec2026_orient (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_10Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 5785.79s (prep 524.14s)
- objective: 2.2116 (baseline: the base preset's own result) -> 2.2350 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_10Dec2026_orient` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured band past the holder, kept when the NN gives it ≥ 0.05 probability); roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop)

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.3103 † | 0.3112 | +0.0009 | 0.1382 / 0.1395 | 0.0346 / 0.0342 | 11 / 11 | 0.10% / 0.10% |
| 2404-06-1 | 37 | 0.2554 † | 0.2567 | +0.0013 | 0.2273 / 0.2260 | 0.0059 / 0.0059 | 4 / 4 | 0.15% / 0.15% |
| 2406-07-1 | 37 | 0.3119 † | 0.3097 | -0.0022 | 0.3021 / 0.3021 | 0.0015 / 0.0020 | 0 / 1 | 0.24% / 0.24% |
| 2410-1 | 39 | 0.2646 † | 0.2654 | +0.0009 | 0.2494 / 0.2507 | 0.0032 / 0.0028 | 1 / 1 | 0.15% / 0.15% |
| 2506-1 | 38 | 0.2572 † | 0.2560 | -0.0012 | 0.2184 / 0.2196 | 0.0075 / 0.0075 | 4 / 4 | 0.15% / 0.15% |
| 2510-11-1 | 38 | 0.2873 † | 0.3139 | +0.0266 | 0.2973 / 0.2708 | 0.0033 / 0.0033 | 1 / 1 | 0.15% / 0.15% |
| 2511-12-1 | 37 | 0.2636 † | 0.2626 | -0.0009 | 0.2603 / 0.2613 | 0.0005 / 0.0005 | 0 / 0 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.2613 † | 0.2594 | -0.0019 | 0.2499 / 0.2518 | 0.0019 / 0.0019 | 0 / 0 | 0.15% / 0.15% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2438)
- 2404-06-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2251)
- 2406-07-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2320)
- 2410-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2439)
- 2506-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2584)
- 2510-11-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2604)
- 2511-12-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2477)
- 2512-2601-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2515)

**Verdict:DO NOT ADOPT** — NN better on 4/8 held-out rolls (needs 6); total held-out objective 2.2350 vs baseline 2.2116 (+1%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 3.1434 | 0.4475 | 0.5392 | 160 |
| 0.700 | 1.9977 | 1.1438 | 0.1708 | 60 |
| 0.800 | 2.0908 | 1.6837 | 0.0814 | 30 |
| 0.833 (used) | 2.2350 | 1.9429 | 0.0584 | 21 |
| 0.900 | 2.6581 | 2.5150 | 0.0286 | 11 |
| 0.950 | 3.2943 | 3.2246 | 0.0139 | 7 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † / § rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.15% | 0.22% | 0.30% | 0 |
| NN | 0.15% | 0.30% | 3.89% | 13 |

Wide-rebate check (a deliberately scanned rebate band) on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 302
- objective: 2.2350
- base_objective: 2.2116
- total_overtrim_area: 1.9429
- total_undertrim_area: 0.0584
- base_total_overtrim_area: 1.9217
- base_total_undertrim_area: 0.0580
- containment_violations: 21
- base_containment_violations: 22
- frames_improved: 130
- frames_worse: 163
- median_edge_err: 0.0015
- p90_edge_err: 0.0030
- max_edge_err: 0.0389
- base_median_edge_err: 0.0015
- base_p90_edge_err: 0.0022
- base_max_edge_err: 0.0030
- edges_over_half_pct: 13
- base_edges_over_half_pct: 0
- containment_weight: 5.0000
- base_objective_insample: 1.9628
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 36.31s)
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
      "cost": 0.02066063069057081
    }
  ],
  "base_cost_total": 0.24381567195938453,
  "cost_total": 0.31116820413227597
}
```
### 2404-06-1  (prep 38.57s)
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
  "base_cost_total": 0.22511658364951778,
  "cost_total": 0.25670917923911934
}
```
### 2406-07-1  (prep 40.49s)
```
{
  "n": 37,
  "median_cost": 0.008121145097193002,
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
  "base_cost_total": 0.23198123272973573,
  "cost_total": 0.3097401293509078
}
```
### 2410-1  (prep 42.51s)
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
      "cost": 0.010288731845618073
    },
    {
      "stem": "DSC_0030",
      "cost": 0.010252767737797678
    },
    {
      "stem": "DSC_0013",
      "cost": 0.010071448694203185
    },
    {
      "stem": "DSC_0010",
      "cost": 0.009413230595865326
    }
  ],
  "base_cost_total": 0.24393180605755455,
  "cost_total": 0.2654308500116883
}
```
### 2506-1  (prep 44.3s)
```
{
  "n": 38,
  "median_cost": 0.005466544388700078,
  "worst_frames": [
    {
      "stem": "DSC_0003",
      "cost": 0.018209077340813867
    },
    {
      "stem": "DSC_0011",
      "cost": 0.013218682754610899
    },
    {
      "stem": "DSC_0018",
      "cost": 0.011603669537801273
    },
    {
      "stem": "DSC_0020",
      "cost": 0.011403619188050326
    },
    {
      "stem": "DSC_0025",
      "cost": 0.010649122176068284
    }
  ],
  "base_cost_total": 0.25836877296458133,
  "cost_total": 0.25601836866806926
}
```
### 2510-11-1  (prep 46.75s)
```
{
  "n": 38,
  "median_cost": 0.007014312216408025,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.04818890747034459
    },
    {
      "stem": "DSC_0025",
      "cost": 0.013967560374746004
    },
    {
      "stem": "DSC_0010",
      "cost": 0.011798849747951545
    },
    {
      "stem": "DSC_0012",
      "cost": 0.009975169780559002
    },
    {
      "stem": "DSC_0036",
      "cost": 0.009713680746614878
    }
  ],
  "base_cost_total": 0.26039400178621736,
  "cost_total": 0.3139011017005029
}
```
### 2511-12-1  (prep 47.52s)
```
{
  "n": 37,
  "median_cost": 0.007368521215826605,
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
  "base_cost_total": 0.24769867172561782,
  "cost_total": 0.26264962567357775
}
```
### 2512-2601-1  (prep 49.92s)
```
{
  "n": 37,
  "median_cost": 0.007116397834960709,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.0133962555369741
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
      "stem": "DSC_0020",
      "cost": 0.008586430742119365
    }
  ],
  "base_cost_total": 0.25145692099284916,
  "cost_total": 0.2594057380734027
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2510-11-1 | DSC_0040 | 0.0482 | 0.0482 | 0.0000 | True | 0.0389 | 0.0069 | 0.0069 | 0.0000 | True | 0.0022 | 0.0412 | [0.002, 0.03892, 0.00651, 0.00524] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0002 | 0.0243 | 0.0013 | 0.0046 | False | 0.0037 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0177 | [0.0015, -0.0015, -0.0, -0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0008 | 0.0235 | 0.0039 | 0.0039 | False | 0.0045 | 0.0055 | 0.0055 | 0.0000 | True | 0.0022 | 0.0180 | [-0.0045, 0.0015, 0.003, 0.0] | [0.0015, 0.00225, 0.001, 0.0015] | False | False | False |
| 2305-1 | DSC_0007 | 0.0213 | 0.0007 | 0.0041 | False | 0.0022 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0148 | [-0.001, -0.00225, -0.0015, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0001 | 0.0213 | 0.0007 | 0.0041 | False | 0.0025 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0148 | [-0.0015, -0.00075, -0.0025, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0004 | 0.0207 | 0.0000 | 0.0041 | False | 0.0020 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0142 | [-0.002, -0.00075, -0.0005, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0003 | 0.0182 | 0.0042 | 0.0028 | False | 0.0030 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0112 | [0.0005, -0.00299, 0.0025, 0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2404-06-1 | DSC_0033 | 0.0146 | 0.0081 | 0.0013 | False | 0.0040 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0081 | [0.004, -0.0015, 0.003, 0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0025 | 0.0140 | 0.0045 | 0.0019 | False | 0.0037 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0069 | [-0.002, 0.0, 0.001, 0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2406-07-1 | DSC_0023 | 0.0136 | 0.0136 | 0.0000 | True | 0.0045 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0070 | [0.0035, 0.00449, 0.003, 0.00449] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2512-2601-1 | DSC_0008 | 0.0134 | 0.0134 | 0.0000 | True | 0.0060 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0070 | [0.00501, 0.00599, 0.001, 0.00225] | [0.0015, 0.0015, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0011 | 0.0132 | 0.0132 | 0.0000 | True | 0.0120 | 0.0059 | 0.0059 | 0.0000 | True | 0.0022 | 0.0073 | [0.01201, 0.00075, 0.0005, 0.00075] | [0.0015, 0.0015, 0.001, 0.00225] | False | False | False |
| 2404-06-1 | DSC_0008 | 0.0125 | 0.0059 | 0.0013 | False | 0.0030 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0059 | [-0.0015, 0.00225, 0.0015, 0.00299] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0010 | 0.0118 | 0.0118 | 0.0000 | True | 0.0075 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0047 | [0.00751, 0.00225, 0.002, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2406-07-1 | DSC_0016 | 0.0118 | 0.0118 | 0.0000 | True | 0.0045 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0057 | [0.002, 0.00299, 0.004, 0.00449] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
