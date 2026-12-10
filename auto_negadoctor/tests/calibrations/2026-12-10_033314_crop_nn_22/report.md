# Calibration session — crop_nn

- comment: Full from-scratch retrain after all 12 GT rolls were re-saved on chain_09Dec2026 with orientation (2026-12-09/10) — retrain chain 10Dec2026, step 4 (crop_bw) on chain_10Dec2026_3_crop
- created: 2026-12-10T02:11:30
- git commit: 5f3ead4
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_10Dec2026_3_crop)
- base preset: chain_10Dec2026_3_crop (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_10Dec2026 · inversion: nn_direct_09Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 4904.56s (prep 443.58s)
- objective: 3.7040 (baseline: the base preset's own result) -> 3.5335 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_10Dec2026_3_crop` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check off; roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop); a MONO model's verdict is judged on the B&W rolls (1905-1, 2209-3, 2306-07-1, 2308-10-1) — it is adopted as their crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

A MONO model crops only B&W rolls, so only they are held out; the colour rolls (in grey) train every fold.

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 1905-1 | 37 | 1.5211 † | 1.4975 | -0.0236 | 1.4734 / 1.4935 | 0.0048 / 0.0055 | 1 / 1 | 0.85% / 0.90% |
| 2209-3 | 37 | 1.1808 † | 1.0388 | -0.1421 | 0.3021 / 0.3981 | 0.1473 / 0.1566 | 27 / 25 | 0.20% / 0.20% |
| 2306-07-1 | 34 | 0.4728 † | 0.4645 | -0.0083 | 0.2257 / 0.2164 | 0.0478 / 0.0513 | 13 / 15 | 0.20% / 0.20% |
| 2308-10-1 | 38 | 0.5292 † | 0.5327 | +0.0035 | 0.3346 / 0.3323 | 0.0396 / 0.0394 | 11 / 13 | 0.18% / 0.18% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 1905-1: from `2026-12-09_105956_crop_nn_20` (live in-sample 0.2801)
- 2209-3: from `2026-12-09_105956_crop_nn_20` (live in-sample 0.2369)
- 2306-07-1: from `2026-12-09_105956_crop_nn_20` (live in-sample 0.2166)
- 2308-10-1: from `2026-12-09_105956_crop_nn_20` (live in-sample 0.2460)

**Verdict:ADOPT** — NN better on 3/4 held-out B&W rolls (needs 3); total held-out objective 3.5335 vs baseline 3.7040 (-5%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 6.2637 | 1.0562 | 1.0415 | 116 |
| 0.700 | 4.1367 | 1.7185 | 0.4836 | 80 |
| 0.800 | 3.5602 | 2.0952 | 0.2930 | 61 |
| 0.833 (used) | 3.5335 | 2.3359 | 0.2395 | 52 |
| 0.900 | 3.7265 | 3.0517 | 0.1350 | 36 |
| 0.950 | 4.3227 | 3.9587 | 0.0728 | 27 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.15% | 0.22% | 0.45% | 0 |
| NN | 0.25% | 1.35% | 6.71% | 165 |

Roll guard (an edge cut far deeper than the roll's median) on: 1905-1/Dslr0097, 2209-3/2209-3-0007, 2209-3/2209-3-0024, 2209-3/2209-3-0025

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 146
- objective: 3.5335
- base_objective: 3.7040
- total_overtrim_area: 2.3359
- total_undertrim_area: 0.2395
- base_total_overtrim_area: 2.4403
- base_total_undertrim_area: 0.2527
- containment_violations: 52
- base_containment_violations: 54
- frames_improved: 14
- frames_worse: 132
- median_edge_err: 0.0025
- p90_edge_err: 0.0135
- max_edge_err: 0.0671
- base_median_edge_err: 0.0015
- base_p90_edge_err: 0.0022
- base_max_edge_err: 0.0045
- edges_over_half_pct: 165
- base_edges_over_half_pct: 0
- containment_weight: 5.0000
- base_objective_insample: 0.9795
- base_heldout_rolls: ['1905-1', '2209-3', '2306-07-1', '2308-10-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 1905-1  (prep 29.94s)
```
{
  "n": 37,
  "median_cost": 0.0419154184124244,
  "worst_frames": [
    {
      "stem": "Dslr0118",
      "cost": 0.0762154369938801
    },
    {
      "stem": "Dslr0086",
      "cost": 0.06940585795376214
    },
    {
      "stem": "Dslr0083",
      "cost": 0.06011063458668249
    },
    {
      "stem": "Dslr0087",
      "cost": 0.05783028537519556
    },
    {
      "stem": "Dslr0114",
      "cost": 0.055386599174024324
    }
  ],
  "base_cost_total": 0.28013455071838306,
  "cost_total": 1.4974772676868486
}
```
### 2209-3  (prep 31.81s)
```
{
  "n": 37,
  "median_cost": 0.01945995396594199,
  "worst_frames": [
    {
      "stem": "2209-3-0007",
      "cost": 0.07464650279021537
    },
    {
      "stem": "2209-3-0015",
      "cost": 0.07103585621549693
    },
    {
      "stem": "2209-3-0016",
      "cost": 0.06980595865326404
    },
    {
      "stem": "2209-3-0008",
      "cost": 0.06212799625973279
    },
    {
      "stem": "2209-3-0005",
      "cost": 0.06149862437287587
    }
  ],
  "base_cost_total": 0.2368663573753394,
  "cost_total": 1.0387741783699869
}
```
### 2306-07-1  (prep 31.96s)
```
{
  "n": 34,
  "median_cost": 0.010989657321992651,
  "worst_frames": [
    {
      "stem": "DSC_0034",
      "cost": 0.04364356871841901
    },
    {
      "stem": "DSC_0008",
      "cost": 0.035528043013072955
    },
    {
      "stem": "DSC_0026",
      "cost": 0.03047508586430742
    },
    {
      "stem": "DSC_0031",
      "cost": 0.029685748622874368
    },
    {
      "stem": "DSC_0030",
      "cost": 0.02253525981070891
    }
  ],
  "base_cost_total": 0.21658672145199093,
  "cost_total": 0.4645292747837658
}
```
### 2308-10-1  (prep 35.0s)
```
{
  "n": 38,
  "median_cost": 0.011338059616502728,
  "worst_frames": [
    {
      "stem": "DSC_0020",
      "cost": 0.03924208639777502
    },
    {
      "stem": "DSC_0008",
      "cost": 0.035861460262657865
    },
    {
      "stem": "DSC_0021",
      "cost": 0.032704860549171925
    },
    {
      "stem": "DSC_0022",
      "cost": 0.027780400160639686
    },
    {
      "stem": "DSC_0025",
      "cost": 0.020202462941983898
    }
  ],
  "base_cost_total": 0.24596227964491438,
  "cost_total": 0.5327217187247127
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1905-1 | Dslr0118 | 0.0762 | 0.0762 | 0.0000 | True | 0.0524 | 0.0072 | 0.0072 | 0.0000 | True | 0.0022 | 0.0690 | [0.01151, 0.0524, 0.01101, 0.00524] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0007 | 0.0746 | 0.0191 | 0.0111 | False | 0.0200 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0686 | [0.02002, 0.00225, -0.01301, -0.0] | [0.001, 0.00225, 0.0015, 0.00225] | False | False | True |
| 2209-3 | 2209-3-0015 | 0.0710 | 0.0595 | 0.0023 | False | 0.0671 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0646 | [0.06707, 0.00299, -0.002, -0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0016 | 0.0698 | 0.0021 | 0.0135 | False | 0.0112 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0633 | [0.0025, -0.01123, -0.002, -0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0086 | 0.0694 | 0.0694 | 0.0000 | True | 0.0240 | 0.0084 | 0.0084 | 0.0000 | True | 0.0030 | 0.0610 | [0.00851, 0.0232, 0.01802, 0.02395] | [0.0015, 0.00299, 0.002, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0008 | 0.0621 | 0.0132 | 0.0098 | False | 0.0142 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0557 | [0.0005, -0.01123, 0.0005, 0.01422] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0005 | 0.0615 | 0.0004 | 0.0122 | False | 0.0135 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0550 | [0.0005, -0.01347, -0.0005, -0.0] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0083 | 0.0601 | 0.0601 | 0.0000 | True | 0.0225 | 0.0078 | 0.0078 | 0.0000 | True | 0.0030 | 0.0523 | [0.01802, 0.02246, 0.01502, 0.00674] | [0.002, 0.00299, 0.0015, 0.0015] | False | False | False |
| 2209-3 | 2209-3-0006 | 0.0588 | 0.0021 | 0.0113 | False | 0.0090 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0524 | [-0.002, -0.00898, 0.0025, -0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0087 | 0.0578 | 0.0578 | 0.0000 | True | 0.0225 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0505 | [0.01401, 0.02246, 0.00801, 0.01572] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0030 | 0.0555 | 0.0000 | 0.0111 | False | 0.0100 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0490 | [0.0, 0.0, -0.01001, -0.00299] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0114 | 0.0554 | 0.0554 | 0.0000 | True | 0.0240 | 0.0081 | 0.0081 | 0.0000 | True | 0.0030 | 0.0473 | [0.01852, 0.02395, 0.00651, 0.00823] | [0.0015, 0.00299, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0110 | 0.0536 | 0.0536 | 0.0000 | True | 0.0185 | 0.0079 | 0.0079 | 0.0000 | True | 0.0022 | 0.0457 | [0.01852, 0.01647, 0.00801, 0.01198] | [0.002, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0096 | 0.0505 | 0.0505 | 0.0000 | True | 0.0195 | 0.0081 | 0.0081 | 0.0000 | True | 0.0030 | 0.0424 | [0.00651, 0.01946, 0.01602, 0.00973] | [0.0015, 0.00299, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0100 | 0.0470 | 0.0470 | 0.0000 | True | 0.0277 | 0.0072 | 0.0072 | 0.0000 | True | 0.0022 | 0.0398 | [0.01451, 0.02769, 0.004, 0.00299] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
