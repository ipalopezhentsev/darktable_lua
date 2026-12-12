# Calibration session — crop_nn

- comment: new B&W GT roll 2112-2201-1 (PrimeFilm XEs scanner); verdict mode, no adopt-all; resumed at crop on chain_10Dec2026_orient (vignette kept: vignette_13; film base retrain film_base_nn_10 = byte-identical weights to nn_base_10Dec2026, kept) — retrain chain 12Dec2026, step 4 (crop_bw) on chain_10Dec2026_orient
- created: 2026-12-12T03:10:09
- git commit: 18af9b4
- rolls: 1905-1, 2112-2201-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_10Dec2026_orient)
- base preset: chain_10Dec2026_orient (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_10Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 6354.53s (prep 532.72s)
- objective: 4.3471 (baseline: the base preset's own result) -> 3.8681 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_10Dec2026_orient` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check off; roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop); a MONO model's verdict is judged on the B&W rolls (1905-1, 2112-2201-1, 2209-3, 2306-07-1, 2308-10-1) — it is adopted as their crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

A MONO model crops only B&W rolls, so only they are held out; the colour rolls (in grey) train every fold.

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 1905-1 | 37 | 1.4975 † | 1.2194 | -0.2781 | 0.3788 / 1.4734 | 0.1681 / 0.0048 | 25 / 1 | 0.30% / 0.85% |
| 2112-2201-1 | 37 | 0.8136 | 0.7888 | -0.0248 | 0.7501 / 0.7782 | 0.0077 / 0.0071 | 3 / 3 | 0.37% / 0.37% |
| 2209-3 | 37 | 1.0388 † | 0.7718 | -0.2670 | 0.2368 / 0.3021 | 0.1070 / 0.1473 | 23 / 27 | 0.15% / 0.20% |
| 2306-07-1 | 34 | 0.4645 † | 0.5139 | +0.0493 | 0.2160 / 0.2257 | 0.0596 / 0.0478 | 18 / 13 | 0.20% / 0.20% |
| 2308-10-1 | 38 | 0.5327 † | 0.5743 | +0.0415 | 0.3557 / 0.3346 | 0.0437 / 0.0396 | 12 / 11 | 0.15% / 0.18% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 1905-1: from `2026-12-10_033314_crop_nn_22` (live in-sample 0.2806)
- 2209-3: from `2026-12-10_033314_crop_nn_22` (live in-sample 0.2366)
- 2306-07-1: from `2026-12-10_033314_crop_nn_22` (live in-sample 0.2185)
- 2308-10-1: from `2026-12-10_033314_crop_nn_22` (live in-sample 0.2447)

**Verdict:DO NOT ADOPT** — NN better on 3/5 held-out B&W rolls (needs 4); total held-out objective 3.8681 vs baseline 4.3471 (-11%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 7.3470 | 0.7414 | 1.3211 | 144 |
| 0.700 | 4.9995 | 1.2707 | 0.7458 | 112 |
| 0.800 | 3.9804 | 1.7149 | 0.4531 | 90 |
| 0.833 (used) | 3.8681 | 1.9374 | 0.3861 | 81 |
| 0.900 | 3.8168 | 2.4950 | 0.2644 | 59 |
| 0.950 | 3.8812 | 3.1246 | 0.1513 | 42 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † / § rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.22% | 0.37% | 5.66% | 43 |
| NN | 0.24% | 0.75% | 5.81% | 135 |

Roll guard (an edge cut far deeper than the roll's median) on: 2209-3/2209-3-0007

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 183
- objective: 3.8681
- base_objective: 4.3471
- total_overtrim_area: 1.9374
- total_undertrim_area: 0.3861
- base_total_overtrim_area: 3.1141
- base_total_undertrim_area: 0.2466
- containment_violations: 81
- base_containment_violations: 55
- frames_improved: 37
- frames_worse: 141
- median_edge_err: 0.0024
- p90_edge_err: 0.0075
- max_edge_err: 0.0581
- base_median_edge_err: 0.0022
- base_p90_edge_err: 0.0037
- base_max_edge_err: 0.0566
- edges_over_half_pct: 135
- base_edges_over_half_pct: 43
- containment_weight: 5.0000
- base_objective_insample: 1.7941
- base_heldout_rolls: ['1905-1', '2209-3', '2306-07-1', '2308-10-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 1905-1  (prep 32.22s)
```
{
  "n": 37,
  "median_cost": 0.027754176332020646,
  "worst_frames": [
    {
      "stem": "Dslr0104",
      "cost": 0.10515268262274251
    },
    {
      "stem": "Dslr0101",
      "cost": 0.076580697463931
    },
    {
      "stem": "Dslr0086",
      "cost": 0.07294420168671664
    },
    {
      "stem": "Dslr0103",
      "cost": 0.06786127444810079
    },
    {
      "stem": "Dslr0102",
      "cost": 0.05747888607170044
    }
  ],
  "base_cost_total": 0.2806320542098985,
  "cost_total": 1.2193848039656423
}
```
### 2112-2201-1  (prep 40.11s)
```
{
  "n": 37,
  "median_cost": 0.016668585958412217,
  "worst_frames": [
    {
      "stem": "raw0014",
      "cost": 0.07298125192862034
    },
    {
      "stem": "raw0023",
      "cost": 0.041676482864010496
    },
    {
      "stem": "raw0036",
      "cost": 0.03997487594569154
    },
    {
      "stem": "raw0004",
      "cost": 0.03729605817599852
    },
    {
      "stem": "raw0000",
      "cost": 0.034893375365245775
    }
  ],
  "base_cost_total": 0.8135916222194524,
  "cost_total": 0.7887708238652473
}
```
### 2209-3  (prep 33.49s)
```
{
  "n": 37,
  "median_cost": 0.013801226376076677,
  "worst_frames": [
    {
      "stem": "2209-3-0037",
      "cost": 0.07840924757092423
    },
    {
      "stem": "2209-3-0007",
      "cost": 0.06943882505259752
    },
    {
      "stem": "2209-3-0030",
      "cost": 0.06277085468702234
    },
    {
      "stem": "2209-3-0015",
      "cost": 0.05452608296919674
    },
    {
      "stem": "2209-3-0020",
      "cost": 0.03981751212290134
    }
  ],
  "base_cost_total": 0.2366408324492157,
  "cost_total": 0.7718174761587935
}
```
### 2306-07-1  (prep 34.59s)
```
{
  "n": 34,
  "median_cost": 0.012285301768834703,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.042113970257682834
    },
    {
      "stem": "DSC_0034",
      "cost": 0.03970774666882451
    },
    {
      "stem": "DSC_0026",
      "cost": 0.034810259361157565
    },
    {
      "stem": "DSC_0005",
      "cost": 0.03460346574119029
    },
    {
      "stem": "DSC_0031",
      "cost": 0.024257790724856593
    }
  ],
  "base_cost_total": 0.21854676532820244,
  "cost_total": 0.5138649128170086
}
```
### 2308-10-1  (prep 38.42s)
```
{
  "n": 38,
  "median_cost": 0.01310161209113305,
  "worst_frames": [
    {
      "stem": "DSC_0031",
      "cost": 0.04236871602141063
    },
    {
      "stem": "DSC_0020",
      "cost": 0.0370673817530105
    },
    {
      "stem": "DSC_0021",
      "cost": 0.03599220477962993
    },
    {
      "stem": "DSC_0035",
      "cost": 0.02918112723501945
    },
    {
      "stem": "DSC_0025",
      "cost": 0.028383922845000693
    }
  ],
  "base_cost_total": 0.24465371059682436,
  "cost_total": 0.5742587647527767
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1905-1 | Dslr0104 | 0.1052 | 0.0132 | 0.0184 | False | 0.0187 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0978 | [0.0015, -0.01871, 0.003, 0.00898] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0037 | 0.0784 | 0.0064 | 0.0144 | False | 0.0142 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0720 | [0.003, -0.01422, -0.0025, 0.00449] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0101 | 0.0766 | 0.0078 | 0.0138 | False | 0.0112 | 0.0068 | 0.0068 | 0.0000 | True | 0.0022 | 0.0698 | [0.00601, -0.00299, 0.002, -0.01123] | [0.001, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2112-2201-1 | raw0014 | 0.0730 | 0.0730 | 0.0000 | True | 0.0581 | 0.0701 | 0.0701 | 0.0000 | True | 0.0566 | 0.0029 | [0.002, 0.01053, 0.05806, 0.00376] | [0.002, 0.01128, 0.05656, 0.0015] | False | False | False |
| 1905-1 | Dslr0086 | 0.0729 | 0.0097 | 0.0127 | False | 0.0135 | 0.0084 | 0.0084 | 0.0000 | True | 0.0030 | 0.0646 | [0.00501, 0.00299, 0.002, -0.01347] | [0.0015, 0.00299, 0.002, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0007 | 0.0694 | 0.0204 | 0.0098 | False | 0.0200 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0629 | [0.02002, 0.00299, -0.01151, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | True |
| 1905-1 | Dslr0103 | 0.0679 | 0.0058 | 0.0124 | False | 0.0090 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0606 | [0.004, -0.00374, 0.002, -0.00898] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0030 | 0.0628 | 0.0013 | 0.0123 | False | 0.0125 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0563 | [-0.0005, -0.0015, -0.01251, 0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0102 | 0.0575 | 0.0000 | 0.0115 | False | 0.0060 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0502 | [-0.001, -0.00075, -0.004, -0.00599] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0015 | 0.0545 | 0.0323 | 0.0044 | False | 0.0320 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0480 | [0.03203, -0.00374, -0.0015, 0.00599] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0094 | 0.0519 | 0.0079 | 0.0088 | False | 0.0080 | 0.0074 | 0.0074 | 0.0000 | True | 0.0022 | 0.0446 | [-0.003, -0.00075, 0.00801, -0.00524] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0117 | 0.0500 | 0.0128 | 0.0075 | False | 0.0080 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0428 | [0.00801, -0.00225, -0.00551, 0.00524] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0096 | 0.0470 | 0.0064 | 0.0081 | False | 0.0082 | 0.0086 | 0.0086 | 0.0000 | True | 0.0030 | 0.0384 | [0.0015, 0.00299, 0.002, -0.00823] | [0.0015, 0.00299, 0.002, 0.00225] | False | False | False |
| 1905-1 | Dslr0098 | 0.0441 | 0.0063 | 0.0075 | False | 0.0070 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0368 | [0.0005, -0.00075, -0.00701, 0.00599] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0106 | 0.0433 | 0.0263 | 0.0034 | False | 0.0225 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0360 | [0.02252, 0.0015, -0.0035, 0.00299] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
