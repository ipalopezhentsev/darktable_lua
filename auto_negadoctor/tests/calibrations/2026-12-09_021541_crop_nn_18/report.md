# Calibration session — crop_nn

- comment: Chain 08Dec2026b resumed after the user adopted the film base retrain nn_base_08Dec2026b (session 2026-12-08_203415_film_base_nn_07) despite its lost verdict: 7/8 rolls closer, median 0.0080 -> 0.0022 D, 2510-11-1 0.0206 -> 0.0281 D — retrain chain 08Dec2026b, step 4 (crop_bw) on chain_08Dec2026b_3_crop
- created: 2026-12-08T22:47:29
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_08Dec2026b_3_crop)
- base preset: chain_08Dec2026b_3_crop (vignette: vignette_05Dec2026 · film_base: nn_base_08Dec2026b · crop: nn_crop_08Dec2026b · inversion: nn_direct_06Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 12491.59s (prep 509.44s)
- objective: 6.5973 (analytical base) -> 8.4573 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_08Dec2026b_3_crop` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check off; roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop); a MONO model's verdict is judged on the B&W rolls (1905-1, 2209-3, 2306-07-1, 2308-10-1) — it is adopted as their crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 1905-1 | 37 | 2.1287 † | 1.4994 | -0.6293 | 1.4231 / 2.1287 | 0.0153 / 0.0000 | 3 / 0 | 0.86% / 1.10% |
| 2209-3 | 37 | 1.1621 † | 1.5689 | +0.4068 | 0.3328 / 0.3445 | 0.2472 / 0.1635 | 33 / 27 | 0.15% / 0.15% |
| 2305-1 | 39 | 0.3182 † | 0.3203 | +0.0021 | 0.1495 / 0.1408 | 0.0342 / 0.0355 | 11 / 10 | 0.10% / 0.10% |
| 2306-07-1 | 34 | 0.5704 † | 0.4839 | -0.0865 | 0.2213 / 0.2094 | 0.0525 / 0.0722 | 15 / 22 | 0.20% / 0.20% |
| 2308-10-1 | 38 | 0.5109 † | 0.4855 | -0.0255 | 0.3168 / 0.3553 | 0.0337 / 0.0311 | 9 / 11 | 0.15% / 0.20% |
| 2404-06-1 | 37 | 0.2714 † | 0.2908 | +0.0195 | 0.2680 / 0.2354 | 0.0046 / 0.0072 | 4 / 5 | 0.20% / 0.15% |
| 2406-07-1 | 37 | 0.3130 † | 0.3572 | +0.0442 | 0.3464 / 0.2988 | 0.0022 / 0.0028 | 2 / 1 | 0.25% / 0.22% |
| 2410-1 | 39 | 0.2595 † | 0.3236 | +0.0641 | 0.3141 / 0.2500 | 0.0019 / 0.0019 | 1 / 1 | 0.22% / 0.20% |
| 2506-1 | 38 | 0.2598 † | 0.3159 | +0.0561 | 0.2370 / 0.2280 | 0.0158 / 0.0063 | 4 / 3 | 0.15% / 0.15% |
| 2510-11-1 | 38 | 0.2731 † | 0.2846 | +0.0115 | 0.2550 / 0.2660 | 0.0059 / 0.0014 | 2 / 0 | 0.15% / 0.15% |
| 2511-12-1 | 37 | 0.2651 † | 2.2334 | +1.9683 | 0.2588 / 0.2604 | 0.3949 / 0.0009 | 1 / 0 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.2651 † | 0.2938 | +0.0286 | 0.2832 / 0.2464 | 0.0021 / 0.0038 | 1 / 1 | 0.15% / 0.15% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 1905-1: from `2026-12-07_032845_crop_nn_15` (live in-sample 0.2781)
- 2209-3: from `2026-12-07_032845_crop_nn_15` (live in-sample 0.3175)
- 2305-1: from `2026-12-08_224726_crop_nn_17` (live in-sample 0.2445)
- 2306-07-1: from `2026-12-07_032845_crop_nn_15` (live in-sample 0.2177)
- 2308-10-1: from `2026-12-07_032845_crop_nn_15` (live in-sample 0.2464)
- 2404-06-1: from `2026-12-08_224726_crop_nn_17` (live in-sample 0.2232)
- 2406-07-1: from `2026-12-08_224726_crop_nn_17` (live in-sample 0.2313)
- 2410-1: from `2026-12-08_224726_crop_nn_17` (live in-sample 0.2369)
- 2506-1: from `2026-12-08_224726_crop_nn_17` (live in-sample 0.2605)
- 2510-11-1: from `2026-12-08_224726_crop_nn_17` (live in-sample 0.2608)
- 2511-12-1: from `2026-12-08_224726_crop_nn_17` (live in-sample 0.2449)
- 2512-2601-1: from `2026-12-08_224726_crop_nn_17` (live in-sample 0.2526)

**Verdict:ADOPT** — NN better on 3/4 held-out B&W rolls (needs 3); total held-out objective 4.0377 vs baseline 4.3722 (-8%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 11.6630 | 1.4416 | 2.0443 | 270 |
| 0.700 | 8.7959 | 2.8008 | 1.1990 | 137 |
| 0.800 | 8.6006 | 3.9599 | 0.9281 | 96 |
| 0.833 (used) | 8.4573 | 4.4059 | 0.8103 | 86 |
| 0.900 | 8.9286 | 5.4495 | 0.6958 | 65 |
| 0.950 | 9.9508 | 7.0054 | 0.5891 | 47 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.15% | 0.22% | 1.65% | 7 |
| NN | 0.20% | 0.52% | 41.79% | 195 |

Roll guard (an edge cut far deeper than the roll's median) on: 1905-1/Dslr0084, 1905-1/Dslr0086, 1905-1/Dslr0097, 1905-1/Dslr0117, 1905-1/Dslr0118, 2209-3/2209-3-0007

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 448
- objective: 8.4573
- base_objective: 6.5973
- total_overtrim_area: 4.4059
- total_undertrim_area: 0.8103
- base_total_overtrim_area: 4.9637
- base_total_undertrim_area: 0.3267
- containment_violations: 86
- base_containment_violations: 81
- frames_improved: 110
- frames_worse: 333
- median_edge_err: 0.0020
- p90_edge_err: 0.0052
- max_edge_err: 0.4179
- base_median_edge_err: 0.0015
- base_p90_edge_err: 0.0022
- base_max_edge_err: 0.0165
- edges_over_half_pct: 195
- base_edges_over_half_pct: 7
- containment_weight: 5.0000
- base_objective_insample: 3.0145
- base_heldout_rolls: ['1905-1', '2209-3', '2305-1', '2306-07-1', '2308-10-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 1905-1  (prep 51.58s)
```
{
  "n": 37,
  "median_cost": 0.03882999766233299,
  "worst_frames": [
    {
      "stem": "Dslr0083",
      "cost": 0.08433470896045746
    },
    {
      "stem": "Dslr0101",
      "cost": 0.08236117854381328
    },
    {
      "stem": "Dslr0117",
      "cost": 0.07874940809072545
    },
    {
      "stem": "Dslr0098",
      "cost": 0.053715017412622204
    },
    {
      "stem": "Dslr0108",
      "cost": 0.0513721056385727
    }
  ],
  "base_cost_total": 0.27814790838742937,
  "cost_total": 1.4994403085720451
}
```
### 2209-3  (prep 45.7s)
```
{
  "n": 37,
  "median_cost": 0.03740491988994983,
  "worst_frames": [
    {
      "stem": "2209-3-0006",
      "cost": 0.10694039848231465
    },
    {
      "stem": "2209-3-0031",
      "cost": 0.09679027830225435
    },
    {
      "stem": "2209-3-0023",
      "cost": 0.09339092086098075
    },
    {
      "stem": "2209-3-0008",
      "cost": 0.08584932237626848
    },
    {
      "stem": "2209-3-0026",
      "cost": 0.0801999604394814
    }
  ],
  "base_cost_total": 0.3175192407976839,
  "cost_total": 1.5688989888091684
}
```
### 2305-1  (prep 39.5s)
```
{
  "n": 39,
  "median_cost": 0.0061101520682359,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 0.021619673565781348
    },
    {
      "stem": "DSC_0008",
      "cost": 0.02132072191952431
    },
    {
      "stem": "DSC_0001",
      "cost": 0.020628787470104836
    },
    {
      "stem": "DSC_0005",
      "cost": 0.017174734614854376
    },
    {
      "stem": "DSC_0007",
      "cost": 0.01631871392350434
    }
  ],
  "base_cost_total": 0.2444712676748605,
  "cost_total": 0.3202993412574251
}
```
### 2306-07-1  (prep 42.06s)
```
{
  "n": 34,
  "median_cost": 0.011665670161179142,
  "worst_frames": [
    {
      "stem": "DSC_0034",
      "cost": 0.03906114198030366
    },
    {
      "stem": "DSC_0026",
      "cost": 0.03350506194817572
    },
    {
      "stem": "DSC_0031",
      "cost": 0.03182111752471034
    },
    {
      "stem": "DSC_0008",
      "cost": 0.024809240378102653
    },
    {
      "stem": "DSC_0030",
      "cost": 0.023849448250645857
    }
  ],
  "base_cost_total": 0.21768175360989733,
  "cost_total": 0.48393228557899215
}
```
### 2308-10-1  (prep 36.4s)
```
{
  "n": 38,
  "median_cost": 0.010282550514586443,
  "worst_frames": [
    {
      "stem": "DSC_0020",
      "cost": 0.0370673817530105
    },
    {
      "stem": "DSC_0021",
      "cost": 0.030530155904407403
    },
    {
      "stem": "DSC_0008",
      "cost": 0.026400652149155143
    },
    {
      "stem": "DSC_0031",
      "cost": 0.021737306168443892
    },
    {
      "stem": "DSC_0038",
      "cost": 0.020740051428674185
    }
  ],
  "base_cost_total": 0.246396471321621,
  "cost_total": 0.48546413179646714
}
```
### 2404-06-1  (prep 36.15s)
```
{
  "n": 37,
  "median_cost": 0.007657357956759155,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "cost": 0.02826554099009189
    },
    {
      "stem": "DSC_0035",
      "cost": 0.011802221383059707
    },
    {
      "stem": "DSC_0031",
      "cost": 0.011587935240629852
    },
    {
      "stem": "DSC_0025",
      "cost": 0.01152911893929858
    },
    {
      "stem": "DSC_0028",
      "cost": 0.010719177261093428
    }
  ],
  "base_cost_total": 0.22317077556598514,
  "cost_total": 0.29083799368230506
}
```
### 2406-07-1  (prep 37.37s)
```
{
  "n": 37,
  "median_cost": 0.009624145103187019,
  "worst_frames": [
    {
      "stem": "DSC_0023",
      "cost": 0.014429849010687334
    },
    {
      "stem": "DSC_0028",
      "cost": 0.013273752794710878
    },
    {
      "stem": "DSC_0008",
      "cost": 0.012407617198036361
    },
    {
      "stem": "DSC_0004",
      "cost": 0.012251772730814648
    },
    {
      "stem": "DSC_0007",
      "cost": 0.012015758273243303
    }
  ],
  "base_cost_total": 0.23132676089262916,
  "cost_total": 0.3571779114443785
}
```
### 2410-1  (prep 40.54s)
```
{
  "n": 39,
  "median_cost": 0.007890375405345465,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "cost": 0.012684840529151906
    },
    {
      "stem": "DSC_0031",
      "cost": 0.011147749545953139
    },
    {
      "stem": "DSC_0010",
      "cost": 0.011141006275736815
    },
    {
      "stem": "DSC_0035",
      "cost": 0.011014008019996043
    },
    {
      "stem": "DSC_0014",
      "cost": 0.010724422026817237
    }
  ],
  "base_cost_total": 0.23693866021710333,
  "cost_total": 0.32357694520868174
}
```
### 2506-1  (prep 40.82s)
```
{
  "n": 38,
  "median_cost": 0.006532355709002416,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "cost": 0.04645626165087243
    },
    {
      "stem": "DSC_0003",
      "cost": 0.0191359023694353
    },
    {
      "stem": "DSC_0006",
      "cost": 0.014411492330654009
    },
    {
      "stem": "DSC_0011",
      "cost": 0.012275374176571782
    },
    {
      "stem": "DSC_0023",
      "cost": 0.012267881654109199
    }
  ],
  "base_cost_total": 0.2605048911186636,
  "cost_total": 0.31589111566656475
}
```
### 2510-11-1  (prep 42.95s)
```
{
  "n": 38,
  "median_cost": 0.006856969244693796,
  "worst_frames": [
    {
      "stem": "DSC_0039",
      "cost": 0.0259896872920825
    },
    {
      "stem": "DSC_0010",
      "cost": 0.012506893120665576
    },
    {
      "stem": "DSC_0025",
      "cost": 0.01207644770519022
    },
    {
      "stem": "DSC_0040",
      "cost": 0.010155364945784107
    },
    {
      "stem": "DSC_0031",
      "cost": 0.009494524464584346
    }
  ],
  "base_cost_total": 0.26084692476908045,
  "cost_total": 0.28456787625949304
}
```
### 2511-12-1  (prep 43.98s)
```
{
  "n": 37,
  "median_cost": 0.006898740057422692,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 1.9825004645363928
    },
    {
      "stem": "DSC_0010",
      "cost": 0.0102093111075147
    },
    {
      "stem": "DSC_0012",
      "cost": 0.009729040417663173
    },
    {
      "stem": "DSC_0038",
      "cost": 0.009223669777561993
    },
    {
      "stem": "DSC_0011",
      "cost": 0.008808584033134932
    }
  ],
  "base_cost_total": 0.2448575072078066,
  "cost_total": 2.2334276641911375
}
```
### 2512-2601-1  (prep 50.75s)
```
{
  "n": 37,
  "median_cost": 0.00735391079702457,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "cost": 0.031382055708403016
    },
    {
      "stem": "DSC_0006",
      "cost": 0.01191086295876715
    },
    {
      "stem": "DSC_0034",
      "cost": 0.011629144114174055
    },
    {
      "stem": "DSC_0008",
      "cost": 0.011530617443791096
    },
    {
      "stem": "DSC_0011",
      "cost": 0.009958311605018193
    }
  ],
  "base_cost_total": 0.2526336216455977,
  "cost_total": 0.29377656099212984
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2511-12-1 | DSC_0002 | 1.9825 | 0.0102 | 0.3945 | False | 0.4179 | 0.0060 | 0.0060 | 0.0000 | True | 0.0025 | 1.9765 | [-0.41792, 0.00299, 0.00851, 0.0015] | [0.0025, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0006 | 0.1069 | 0.0008 | 0.0212 | False | 0.0172 | 0.0062 | 0.0062 | 0.0000 | True | 0.0037 | 0.1008 | [-0.00751, -0.01722, 0.001, 0.0] | [0.0005, 0.0015, 0.0015, 0.00374] | False | False | False |
| 2209-3 | 2209-3-0031 | 0.0968 | 0.0510 | 0.0092 | False | 0.0614 | 0.0086 | 0.0044 | 0.0009 | False | 0.0022 | 0.0882 | [-0.0005, 0.06138, -0.01101, 0.00075] | [0.0015, 0.0015, -0.001, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0023 | 0.0934 | 0.0934 | 0.0000 | True | 0.1061 | 0.0095 | 0.0095 | 0.0000 | True | 0.0060 | 0.0839 | [0.001, 0.00374, 0.10611, -0.0] | [0.003, 0.0015, 0.0005, 0.00599] | False | False | False |
| 2209-3 | 2209-3-0008 | 0.0858 | 0.0131 | 0.0146 | False | 0.0157 | 0.0184 | 0.0184 | 0.0000 | True | 0.0165 | 0.0675 | [-0.001, -0.01572, -0.0, 0.01497] | [0.002, 0.00075, 0.002, 0.01647] | False | False | False |
| 1905-1 | Dslr0083 | 0.0843 | 0.0843 | 0.0000 | True | 0.0494 | 0.0078 | 0.0078 | 0.0000 | True | 0.0030 | 0.0765 | [0.01802, 0.0494, 0.01351, 0.00674] | [0.002, 0.00299, 0.0015, 0.0015] | False | False | False |
| 1905-1 | Dslr0101 | 0.0824 | 0.0824 | 0.0000 | True | 0.0646 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0751 | [0.00551, 0.01347, 0.06456, 0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0026 | 0.0802 | 0.0772 | 0.0006 | True | 0.0846 | 0.0102 | 0.0102 | 0.0000 | True | 0.0060 | 0.0700 | [0.0045, -0.00075, 0.08458, 0.00075] | [0.00601, 0.00075, 0.002, 0.00299] | False | False | False |
| 1905-1 | Dslr0117 | 0.0787 | 0.0321 | 0.0093 | False | 0.0165 | 0.0080 | 0.0080 | 0.0000 | True | 0.0030 | 0.0708 | [0.01351, 0.01647, 0.0035, -0.00973] | [0.0015, 0.00299, 0.0015, 0.00225] | False | False | True |
| 2209-3 | 2209-3-0007 | 0.0719 | 0.0150 | 0.0114 | False | 0.0175 | 0.0098 | 0.0098 | 0.0000 | True | 0.0052 | 0.0620 | [0.01752, 0.0, -0.01251, -0.00075] | [0.0015, 0.00299, 0.0015, 0.00524] | False | False | True |
| 2209-3 | 2209-3-0016 | 0.0717 | 0.0030 | 0.0137 | False | 0.0120 | 0.0063 | 0.0030 | 0.0007 | True | 0.0020 | 0.0654 | [0.0035, -0.01198, -0.0015, -0.00225] | [0.002, -0.00075, 0.0015, -0.0] | False | False | False |
| 2209-3 | 2209-3-0015 | 0.0590 | 0.0000 | 0.0118 | False | 0.0090 | 0.0115 | 0.0049 | 0.0013 | False | 0.0025 | 0.0476 | [-0.001, -0.00898, -0.0005, -0.00299] | [0.0025, -0.0015, 0.001, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0035 | 0.0583 | 0.0045 | 0.0108 | False | 0.0112 | 0.0072 | 0.0072 | 0.0000 | True | 0.0037 | 0.0511 | [0.003, -0.01123, -0.001, 0.00225] | [0.0015, 0.0015, 0.0015, 0.00374] | False | False | False |
| 2209-3 | 2209-3-0004 | 0.0582 | 0.0000 | 0.0116 | False | 0.0075 | 0.0025 | 0.0025 | 0.0000 | True | 0.0020 | 0.0557 | [0.0, -0.00749, -0.0005, -0.00524] | [0.001, 0.0, 0.002, -0.0] | False | False | False |
| 2209-3 | 2209-3-0030 | 0.0580 | 0.0020 | 0.0112 | False | 0.0110 | 0.0051 | 0.0051 | 0.0000 | True | 0.0015 | 0.0528 | [-0.0015, -0.00075, -0.01101, 0.00225] | [0.0015, 0.0015, 0.0015, 0.0015] | False | False | False |
