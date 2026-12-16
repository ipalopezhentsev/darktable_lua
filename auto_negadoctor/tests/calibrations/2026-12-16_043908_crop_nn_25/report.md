# Calibration session — crop_nn

- comment: Full from-scratch retrain on all 14 GT rolls re-saved 2026-12-13..16 (bias + shadow colour point approach; new scanner colour roll 2208-1). Vignette check: a flat film-scanner roll is no rejection (fixed 2026-12-16) — retrain chain 16Dec2026, step 3 (crop) on chain_16Dec2026_2_film_base
- created: 2026-12-16T02:39:46
- git commit: cc74bfe
- rolls: 1905-1, 2112-2201-1, 2208-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_16Dec2026_2_film_base)
- base preset: chain_16Dec2026_2_film_base (vignette: vignette_05Dec2026 · film_base: nn_base_16Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_12Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 7161.29s (prep 616.06s)
- objective: 3.4451 (baseline: the base preset's own result) -> 3.5590 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_16Dec2026_2_film_base` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured band past the holder, kept when the NN gives it ≥ 0.05 probability); roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop)

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2208-1 | 38 | 1.2335 | 1.3254 | +0.0919 | 1.2304 / 1.1602 | 0.0190 / 0.0146 | 4 / 3 | 0.40% / 0.40% |
| 2305-1 | 39 | 0.3103 † | 0.3369 | +0.0266 | 0.1323 / 0.1395 | 0.0409 / 0.0342 | 10 / 11 | 0.10% / 0.10% |
| 2404-06-1 | 37 | 0.2554 † | 0.2657 | +0.0103 | 0.2373 / 0.2260 | 0.0057 / 0.0059 | 3 / 4 | 0.15% / 0.15% |
| 2406-07-1 | 37 | 0.3119 † | 0.3003 | -0.0116 | 0.2927 / 0.3021 | 0.0015 / 0.0020 | 0 / 1 | 0.22% / 0.24% |
| 2410-1 | 39 | 0.2646 † | 0.2596 | -0.0050 | 0.2501 / 0.2507 | 0.0019 / 0.0028 | 1 / 1 | 0.20% / 0.15% |
| 2506-1 | 38 | 0.2572 † | 0.2499 | -0.0073 | 0.2193 / 0.2196 | 0.0061 / 0.0075 | 3 / 4 | 0.15% / 0.15% |
| 2510-11-1 | 38 | 0.2873 † | 0.2770 | -0.0104 | 0.2581 / 0.2708 | 0.0038 / 0.0033 | 1 / 1 | 0.15% / 0.15% |
| 2511-12-1 | 37 | 0.2636 † | 0.2749 | +0.0113 | 0.2702 / 0.2613 | 0.0009 / 0.0005 | 0 / 0 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.2613 † | 0.2693 | +0.0080 | 0.2634 / 0.2518 | 0.0012 / 0.0019 | 0 / 0 | 0.15% / 0.15% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2436)
- 2404-06-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2251)
- 2406-07-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2315)
- 2410-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2439)
- 2506-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2584)
- 2510-11-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2609)
- 2511-12-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2477)
- 2512-2601-1: from `2026-12-10_021128_crop_nn_21` (live in-sample 0.2515)

**Verdict:DO NOT ADOPT** — NN better on 4/9 held-out rolls (needs 7); total held-out objective 3.5590 vs baseline 3.4451 (+3%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 4.3218 | 0.9566 | 0.6730 | 183 |
| 0.700 | 3.2222 | 2.1258 | 0.2193 | 77 |
| 0.800 | 3.3731 | 2.8502 | 0.1046 | 28 |
| 0.833 (used) | 3.5590 | 3.1538 | 0.0811 | 22 |
| 0.900 | 4.2432 | 4.0159 | 0.0455 | 14 |
| 0.950 | 5.1663 | 5.0498 | 0.0233 | 9 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † / § rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.15% | 0.22% | 18.47% | 54 |
| NN | 0.15% | 0.37% | 18.47% | 72 |

Wide-rebate check (a deliberately scanned rebate band) on: 2208-1/raw0005, 2511-12-1/DSC_0002

Roll guard (an edge cut far deeper than the roll's median) on: 2208-1/raw0000, 2208-1/raw0004, 2208-1/raw0005, 2208-1/raw0010, 2208-1/raw0019, 2208-1/raw0021, 2208-1/raw0030, 2208-1/raw0033

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 340
- objective: 3.5590
- base_objective: 3.4451
- total_overtrim_area: 3.1538
- total_undertrim_area: 0.0811
- base_total_overtrim_area: 3.0820
- base_total_undertrim_area: 0.0726
- containment_violations: 22
- base_containment_violations: 25
- frames_improved: 143
- frames_worse: 187
- median_edge_err: 0.0015
- p90_edge_err: 0.0037
- max_edge_err: 0.1847
- base_median_edge_err: 0.0015
- base_p90_edge_err: 0.0022
- base_max_edge_err: 0.1847
- edges_over_half_pct: 72
- base_edges_over_half_pct: 54
- containment_weight: 5.0000
- base_objective_insample: 3.1961
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 2208-1  (prep 79.83s)
```
{
  "n": 38,
  "median_cost": 0.020308814819051984,
  "worst_frames": [
    {
      "stem": "raw0005",
      "cost": 0.19523893994474983
    },
    {
      "stem": "raw0032",
      "cost": 0.140526214687707
    },
    {
      "stem": "raw0011",
      "cost": 0.12289614043493206
    },
    {
      "stem": "raw0006",
      "cost": 0.07602540142474798
    },
    {
      "stem": "raw0008",
      "cost": 0.06281078454970279
    }
  ],
  "base_cost_total": 1.2334812532989416,
  "cost_total": 1.3254199462095748
}
```
### 2305-1  (prep 37.28s)
```
{
  "n": 39,
  "median_cost": 0.0058666450882019746,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 0.02971534408660157
    },
    {
      "stem": "DSC_0004",
      "cost": 0.026111440782099465
    },
    {
      "stem": "DSC_0007",
      "cost": 0.024584464704225185
    },
    {
      "stem": "DSC_0001",
      "cost": 0.02391987796179413
    },
    {
      "stem": "DSC_0008",
      "cost": 0.02132072191952431
    }
  ],
  "base_cost_total": 0.2436043828259397,
  "cost_total": 0.33693199187211165
}
```
### 2404-06-1  (prep 39.37s)
```
{
  "n": 37,
  "median_cost": 0.007208555861250472,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "cost": 0.013564088040135945
    },
    {
      "stem": "DSC_0035",
      "cost": 0.011810463157768547
    },
    {
      "stem": "DSC_0025",
      "cost": 0.011747525969082856
    },
    {
      "stem": "DSC_0034",
      "cost": 0.010486534438630247
    },
    {
      "stem": "DSC_0033",
      "cost": 0.010479041916167664
    }
  ],
  "base_cost_total": 0.22511658364951778,
  "cost_total": 0.26566798834762906
}
```
### 2406-07-1  (prep 40.48s)
```
{
  "n": 37,
  "median_cost": 0.007886629144114175,
  "worst_frames": [
    {
      "stem": "DSC_0023",
      "cost": 0.014206197215179251
    },
    {
      "stem": "DSC_0016",
      "cost": 0.011560212907518297
    },
    {
      "stem": "DSC_0004",
      "cost": 0.011161236086385787
    },
    {
      "stem": "DSC_0020",
      "cost": 0.010804217391043739
    },
    {
      "stem": "DSC_0021",
      "cost": 0.010725920531309753
    }
  ],
  "base_cost_total": 0.23154629180078282,
  "cost_total": 0.3003347659036282
}
```
### 2410-1  (prep 43.56s)
```
{
  "n": 39,
  "median_cost": 0.006527485569401737,
  "worst_frames": [
    {
      "stem": "DSC_0028",
      "cost": 0.011379643116170061
    },
    {
      "stem": "DSC_0035",
      "cost": 0.011014008019996043
    },
    {
      "stem": "DSC_0013",
      "cost": 0.01093908279537022
    },
    {
      "stem": "DSC_0010",
      "cost": 0.008981286675897454
    },
    {
      "stem": "DSC_0031",
      "cost": 0.008754263245281209
    }
  ],
  "base_cost_total": 0.24393180605755455,
  "cost_total": 0.25958593323862783
}
```
### 2506-1  (prep 45.5s)
```
{
  "n": 38,
  "median_cost": 0.005680081278883675,
  "worst_frames": [
    {
      "stem": "DSC_0003",
      "cost": 0.017973812135488786
    },
    {
      "stem": "DSC_0011",
      "cost": 0.01203786121450792
    },
    {
      "stem": "DSC_0025",
      "cost": 0.011116280951610293
    },
    {
      "stem": "DSC_0018",
      "cost": 0.01089262915610221
    },
    {
      "stem": "DSC_0023",
      "cost": 0.010149370927814042
    }
  ],
  "base_cost_total": 0.25836877296458133,
  "cost_total": 0.2498688808569048
}
```
### 2510-11-1  (prep 47.76s)
```
{
  "n": 38,
  "median_cost": 0.007106282929636223,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.014853176529823237
    },
    {
      "stem": "DSC_0025",
      "cost": 0.014672606738475001
    },
    {
      "stem": "DSC_0039",
      "cost": 0.011106166046285807
    },
    {
      "stem": "DSC_0036",
      "cost": 0.009713680746614878
    },
    {
      "stem": "DSC_0037",
      "cost": 0.009446572320823817
    }
  ],
  "base_cost_total": 0.26086603070136005,
  "cost_total": 0.2769809480138821
}
```
### 2511-12-1  (prep 48.46s)
```
{
  "n": 37,
  "median_cost": 0.007832682982383581,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "cost": 0.01111740482997968
    },
    {
      "stem": "DSC_0012",
      "cost": 0.01020106933280586
    },
    {
      "stem": "DSC_0007",
      "cost": 0.009968051884219549
    },
    {
      "stem": "DSC_0033",
      "cost": 0.009968051884219549
    },
    {
      "stem": "DSC_0009",
      "cost": 0.009277615939292586
    }
  ],
  "base_cost_total": 0.24769867172561782,
  "cost_total": 0.2749422326518135
}
```
### 2512-2601-1  (prep 50.87s)
```
{
  "n": 37,
  "median_cost": 0.006897990805176434,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.01597255938573304
    },
    {
      "stem": "DSC_0034",
      "cost": 0.011629144114174055
    },
    {
      "stem": "DSC_0026",
      "cost": 0.010795975616334897
    },
    {
      "stem": "DSC_0033",
      "cost": 0.01065099530668393
    },
    {
      "stem": "DSC_0020",
      "cost": 0.009302341263419108
    }
  ],
  "base_cost_total": 0.2514602926279573,
  "cost_total": 0.26930111248973526
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2208-1 | raw0005 | 0.1952 | 0.1952 | 0.0000 | True | 0.1847 | 0.1968 | 0.1948 | 0.0004 | True | 0.1847 | -0.0015 | [0.0005, 0.18472, 0.006, 0.00593] | [-0.0005, 0.18472, 0.005, 0.00668] | True | False | True |
| 2208-1 | raw0032 | 0.1405 | 0.1405 | 0.0000 | True | 0.0807 | 0.1461 | 0.1461 | 0.0000 | True | 0.0750 | -0.0056 | [0.05603, 0.00437, 0.005, 0.0807] | [0.06753, 0.00471, 0.005, 0.07498] | False | False | False |
| 2208-1 | raw0011 | 0.1229 | 0.1229 | 0.0000 | True | 0.1041 | 0.0362 | 0.0362 | 0.0000 | True | 0.0178 | 0.0867 | [0.0, 0.02076, 0.10405, 0.00148] | [0.0, 0.01779, 0.01751, 0.00148] | False | False | False |
| 2208-1 | raw0006 | 0.0760 | 0.0760 | 0.0000 | True | 0.0635 | 0.0774 | 0.0774 | 0.0000 | True | 0.0635 | -0.0014 | [0.06353, 0.00371, 0.004, 0.00593] | [0.06353, 0.00371, 0.004, 0.00742] | False | False | False |
| 2208-1 | raw0008 | 0.0628 | 0.0628 | 0.0000 | True | 0.0535 | 0.0672 | 0.0672 | 0.0000 | True | 0.0580 | -0.0044 | [0.05353, 0.0, 0.0035, 0.00665] | [0.05803, 0.0, 0.0035, 0.00665] | False | False | False |
| 2208-1 | raw0028 | 0.0509 | 0.0291 | 0.0044 | False | 0.0156 | 0.0393 | 0.0211 | 0.0036 | False | 0.0089 | 0.0116 | [0.0075, 0.01564, 0.0065, -0.00447] | [0.0065, 0.00894, 0.006, -0.00372] | False | False | False |
| 2208-1 | raw0010 | 0.0476 | 0.0476 | 0.0000 | True | 0.0245 | 0.0455 | 0.0455 | 0.0000 | True | 0.0245 | 0.0022 | [0.01001, 0.0089, 0.005, 0.02446] | [0.009, 0.00815, 0.0045, 0.02446] | False | False | True |
| 2208-1 | raw0022 | 0.0430 | 0.0430 | 0.0000 | True | 0.0340 | 0.0113 | 0.0113 | 0.0000 | True | 0.0055 | 0.0317 | [0.03402, 0.00518, 0.0045, -0.0] | [0.0, 0.00518, 0.0055, 0.00074] | False | False | False |
| 2208-1 | raw0023 | 0.0383 | 0.0210 | 0.0035 | False | 0.0175 | 0.0395 | 0.0222 | 0.0035 | False | 0.0180 | -0.0012 | [-0.0035, 0.00224, 0.01751, 0.00149] | [-0.0035, 0.00299, 0.01801, 0.00149] | False | False | False |
| 2208-1 | raw0024 | 0.0378 | 0.0105 | 0.0054 | False | 0.0055 | 0.0360 | 0.0113 | 0.0050 | False | 0.0060 | 0.0018 | [-0.0055, 0.00149, 0.004, 0.00522] | [-0.005, 0.00149, 0.004, 0.00597] | False | False | False |
| 2208-1 | raw0001 | 0.0368 | 0.0331 | 0.0007 | True | 0.0295 | 0.0115 | 0.0115 | 0.0000 | True | 0.0081 | 0.0253 | [0.0, -0.00074, 0.004, 0.02948] | [0.0, 0.0, 0.0035, 0.00811] | False | False | False |
| 2208-1 | raw0013 | 0.0331 | 0.0331 | 0.0000 | True | 0.0223 | 0.0417 | 0.0417 | 0.0000 | True | 0.0245 | -0.0086 | [0.002, 0.0052, 0.004, 0.02229] | [0.002, 0.01114, 0.0045, 0.02452] | False | False | False |
| 2208-1 | raw0021 | 0.0330 | 0.0330 | 0.0000 | True | 0.0216 | 0.0318 | 0.0318 | 0.0000 | True | 0.0209 | 0.0012 | [0.003, 0.02164, 0.005, 0.00373] | [0.003, 0.0209, 0.0045, 0.00373] | False | False | True |
| 2305-1 | DSC_0002 | 0.0297 | 0.0013 | 0.0057 | False | 0.0037 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0232 | [0.0015, -0.00225, -0.0005, -0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2208-1 | raw0033 | 0.0291 | 0.0126 | 0.0033 | False | 0.0060 | 0.0202 | 0.0202 | 0.0000 | True | 0.0087 | 0.0089 | [0.003, 0.0037, 0.006, -0.00336] | [0.0025, 0.0037, 0.0055, 0.00874] | False | False | True |
