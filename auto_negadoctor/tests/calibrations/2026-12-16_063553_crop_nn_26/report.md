# Calibration session — crop_nn

- comment: Full from-scratch retrain on all 14 GT rolls re-saved 2026-12-13..16 (bias + shadow colour point approach; new scanner colour roll 2208-1). Vignette check: a flat film-scanner roll is no rejection (fixed 2026-12-16) — retrain chain 16Dec2026, step 4 (crop_bw) on chain_16Dec2026_3_crop
- created: 2026-12-16T04:39:19
- git commit: cc74bfe
- rolls: 1905-1, 2112-2201-1, 2208-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_16Dec2026_3_crop)
- base preset: chain_16Dec2026_3_crop (vignette: vignette_05Dec2026 · film_base: nn_base_16Dec2026 · crop: nn_crop_16Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_12Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 6994.3s (prep 626.42s)
- objective: 4.3466 (baseline: the base preset's own result) -> 4.1128 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_16Dec2026_3_crop` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check off; roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop); a MONO model's verdict is judged on the B&W rolls (1905-1, 2112-2201-1, 2209-3, 2306-07-1, 2308-10-1) — it is adopted as their crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

A MONO model crops only B&W rolls, so only they are held out; the colour rolls (in grey) train every fold.

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 1905-1 | 37 | 1.4975 † | 1.1413 | -0.3562 | 0.3749 / 1.4734 | 0.1533 / 0.0048 | 24 / 1 | 0.30% / 0.85% |
| 2112-2201-1 | 37 | 0.8131 | 0.8176 | +0.0045 | 0.7888 / 0.7777 | 0.0058 / 0.0071 | 2 / 3 | 0.37% / 0.37% |
| 2209-3 | 37 | 1.0388 † | 1.1291 | +0.0903 | 0.1494 / 0.3021 | 0.1959 / 0.1473 | 34 / 27 | 0.15% / 0.20% |
| 2306-07-1 | 34 | 0.4645 † | 0.4840 | +0.0195 | 0.2320 / 0.2257 | 0.0504 / 0.0478 | 15 / 13 | 0.22% / 0.20% |
| 2308-10-1 | 38 | 0.5327 † | 0.5407 | +0.0080 | 0.3266 / 0.3346 | 0.0428 / 0.0396 | 15 / 11 | 0.18% / 0.18% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 1905-1: from `2026-12-10_033314_crop_nn_22` (live in-sample 0.2806)
- 2209-3: from `2026-12-10_033314_crop_nn_22` (live in-sample 0.2367)
- 2306-07-1: from `2026-12-10_033314_crop_nn_22` (live in-sample 0.2185)
- 2308-10-1: from `2026-12-10_033314_crop_nn_22` (live in-sample 0.2453)

**Verdict:DO NOT ADOPT** — NN better on 1/5 held-out B&W rolls (needs 4); total held-out objective 4.1128 vs baseline 4.3466 (-5%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 7.2954 | 0.6725 | 1.3246 | 142 |
| 0.700 | 5.2460 | 1.2751 | 0.7942 | 114 |
| 0.800 | 4.2040 | 1.6269 | 0.5154 | 95 |
| 0.833 (used) | 4.1128 | 1.8717 | 0.4482 | 90 |
| 0.900 | 3.9544 | 2.4683 | 0.2972 | 65 |
| 0.950 | 4.0524 | 3.1173 | 0.1870 | 42 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † / § rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.22% | 0.40% | 5.66% | 44 |
| NN | 0.25% | 0.67% | 5.76% | 144 |

Roll guard (an edge cut far deeper than the roll's median) on: 2112-2201-1/raw0035, 2209-3/2209-3-0007, 2209-3/2209-3-0024

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 183
- objective: 4.1128
- base_objective: 4.3466
- total_overtrim_area: 1.8717
- total_undertrim_area: 0.4482
- base_total_overtrim_area: 3.1136
- base_total_undertrim_area: 0.2466
- containment_violations: 90
- base_containment_violations: 55
- frames_improved: 36
- frames_worse: 147
- median_edge_err: 0.0025
- p90_edge_err: 0.0067
- max_edge_err: 0.0576
- base_median_edge_err: 0.0022
- base_p90_edge_err: 0.0040
- base_max_edge_err: 0.0566
- edges_over_half_pct: 144
- base_edges_over_half_pct: 44
- containment_weight: 5.0000
- base_objective_insample: 1.7943
- base_heldout_rolls: ['1905-1', '2209-3', '2306-07-1', '2308-10-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 1905-1  (prep 31.67s)
```
{
  "n": 37,
  "median_cost": 0.023837460214705723,
  "worst_frames": [
    {
      "stem": "Dslr0104",
      "cost": 0.10097335359311407
    },
    {
      "stem": "Dslr0103",
      "cost": 0.07693621765478052
    },
    {
      "stem": "Dslr0086",
      "cost": 0.0743910077742413
    },
    {
      "stem": "Dslr0101",
      "cost": 0.06842958227688767
    },
    {
      "stem": "Dslr0117",
      "cost": 0.055820041598484714
    }
  ],
  "base_cost_total": 0.2806320542098985,
  "cost_total": 1.1412936139732548
}
```
### 2112-2201-1  (prep 39.76s)
```
{
  "n": 37,
  "median_cost": 0.015726919108795544,
  "worst_frames": [
    {
      "stem": "raw0014",
      "cost": 0.07368270526165263
    },
    {
      "stem": "raw0036",
      "cost": 0.06467950956610381
    },
    {
      "stem": "raw0023",
      "cost": 0.04366211161693071
    },
    {
      "stem": "raw0033",
      "cost": 0.04266616916317515
    },
    {
      "stem": "raw0012",
      "cost": 0.03456033352940569
    }
  ],
  "base_cost_total": 0.8131006566178691,
  "cost_total": 0.8176450916199005
}
```
### 2209-3  (prep 35.04s)
```
{
  "n": 37,
  "median_cost": 0.019259528990067915,
  "worst_frames": [
    {
      "stem": "2209-3-0020",
      "cost": 0.09807524590458722
    },
    {
      "stem": "2209-3-0006",
      "cost": 0.08790676904449359
    },
    {
      "stem": "2209-3-0015",
      "cost": 0.08519634904365445
    },
    {
      "stem": "2209-3-0007",
      "cost": 0.07621843400286514
    },
    {
      "stem": "2209-3-0008",
      "cost": 0.05425635216054378
    }
  ],
  "base_cost_total": 0.23669927412442382,
  "cost_total": 1.1291040291788794
}
```
### 2306-07-1  (prep 36.06s)
```
{
  "n": 34,
  "median_cost": 0.011801659443875012,
  "worst_frames": [
    {
      "stem": "DSC_0034",
      "cost": 0.041703754652856445
    },
    {
      "stem": "DSC_0026",
      "cost": 0.03457536878195561
    },
    {
      "stem": "DSC_0008",
      "cost": 0.03181886976797157
    },
    {
      "stem": "DSC_0001",
      "cost": 0.02709033884183585
    },
    {
      "stem": "DSC_0031",
      "cost": 0.025328846810882738
    }
  ],
  "base_cost_total": 0.21854676532820244,
  "cost_total": 0.4839997182811554
}
```
### 2308-10-1  (prep 40.16s)
```
{
  "n": 38,
  "median_cost": 0.010819951688215161,
  "worst_frames": [
    {
      "stem": "DSC_0020",
      "cost": 0.04252755749761737
    },
    {
      "stem": "DSC_0008",
      "cost": 0.03398121175067283
    },
    {
      "stem": "DSC_0041",
      "cost": 0.032804136471801144
    },
    {
      "stem": "DSC_0021",
      "cost": 0.027244684804565045
    },
    {
      "stem": "DSC_0036",
      "cost": 0.02417012821204438
    }
  ],
  "base_cost_total": 0.24530818243393093,
  "cost_total": 0.5407338476200751
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1905-1 | Dslr0104 | 0.1010 | 0.0039 | 0.0194 | False | 0.0187 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0937 | [0.0025, -0.01871, -0.001, 0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0020 | 0.0981 | 0.0000 | 0.0196 | False | 0.0172 | 0.0102 | 0.0037 | 0.0013 | False | 0.0022 | 0.0879 | [0.0, -0.01722, -0.0045, -0.00075] | [0.001, -0.0015, 0.001, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0006 | 0.0879 | 0.0023 | 0.0171 | False | 0.0150 | 0.0060 | 0.0060 | 0.0000 | True | 0.0030 | 0.0820 | [-0.00501, -0.01497, 0.002, 0.00075] | [0.001, 0.0015, 0.0015, 0.00299] | False | False | False |
| 2209-3 | 2209-3-0015 | 0.0852 | 0.0047 | 0.0161 | False | 0.0120 | 0.0058 | 0.0058 | 0.0000 | True | 0.0022 | 0.0794 | [0.00551, -0.01198, -0.002, -0.00449] | [0.002, 0.0015, 0.001, 0.00225] | False | False | False |
| 1905-1 | Dslr0103 | 0.0769 | 0.0117 | 0.0131 | False | 0.0100 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0696 | [0.01001, -0.00374, 0.002, -0.00973] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0007 | 0.0762 | 0.0174 | 0.0118 | False | 0.0180 | 0.0078 | 0.0078 | 0.0000 | True | 0.0037 | 0.0684 | [0.01802, 0.00225, -0.01301, -0.00075] | [0.0015, 0.00225, 0.0015, 0.00374] | False | False | True |
| 1905-1 | Dslr0086 | 0.0744 | 0.0075 | 0.0134 | False | 0.0142 | 0.0084 | 0.0084 | 0.0000 | True | 0.0030 | 0.0660 | [0.004, 0.00225, 0.0015, -0.01422] | [0.0015, 0.00299, 0.002, 0.00225] | False | False | False |
| 2112-2201-1 | raw0014 | 0.0737 | 0.0737 | 0.0000 | True | 0.0576 | 0.0701 | 0.0701 | 0.0000 | True | 0.0566 | 0.0036 | [0.0025, 0.01278, 0.05756, 0.00226] | [0.002, 0.01128, 0.05656, 0.0015] | False | False | False |
| 1905-1 | Dslr0101 | 0.0684 | 0.0068 | 0.0123 | False | 0.0097 | 0.0068 | 0.0068 | 0.0000 | True | 0.0022 | 0.0616 | [0.00501, -0.00299, 0.002, -0.00973] | [0.001, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2112-2201-1 | raw0036 | 0.0647 | 0.0647 | 0.0000 | True | 0.0345 | 0.0425 | 0.0425 | 0.0000 | True | 0.0127 | 0.0222 | [0.01351, 0.00995, 0.03452, 0.00755] | [0.006, 0.01269, 0.01151, 0.01269] | False | False | False |
| 1905-1 | Dslr0117 | 0.0558 | 0.0125 | 0.0087 | False | 0.0070 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0486 | [0.00701, -0.00299, -0.00601, 0.00599] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0008 | 0.0543 | 0.0124 | 0.0084 | False | 0.0142 | 0.0151 | 0.0151 | 0.0000 | True | 0.0135 | 0.0391 | [-0.0035, -0.00524, -0.001, 0.01422] | [0.001, 0.0015, 0.0015, 0.01347] | False | False | False |
| 2209-3 | 2209-3-0005 | 0.0536 | 0.0013 | 0.0105 | False | 0.0112 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0475 | [0.001, -0.01123, 0.0005, -0.00075] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 1905-1 | Dslr0102 | 0.0500 | 0.0000 | 0.0100 | False | 0.0055 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0427 | [-0.001, -0.00075, -0.00551, -0.00299] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0017 | 0.0491 | 0.0021 | 0.0094 | False | 0.0082 | 0.0050 | 0.0050 | 0.0000 | True | 0.0022 | 0.0441 | [0.0025, -0.00823, -0.0025, -0.0] | [0.001, 0.0015, 0.001, 0.00225] | False | False | False |
