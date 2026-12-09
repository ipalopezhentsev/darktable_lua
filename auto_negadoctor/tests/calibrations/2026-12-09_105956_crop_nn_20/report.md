# Calibration session — crop_nn

- comment: FULL from-scratch retrain (user, 2026-12-09) on all 12 GT rolls after the 2026-12-08/09 code changes (shown records, as-shown film base, mono CV on B&W rolls only, crop trainer memory, adopt_all incl. a fresh B&W prior): proves the pipeline end to end and compares quality + speed with chain 08Dec2026b — retrain chain 09Dec2026, step 4 (crop_bw) on chain_09Dec2026_3_crop
- created: 2026-12-09T09:36:47
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_09Dec2026_3_crop)
- base preset: chain_09Dec2026_3_crop (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_09Dec2026 · inversion: nn_direct_06Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 4989.28s (prep 515.36s)
- objective: 4.3722 (analytical base) -> 3.7040 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026_3_crop` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check off; roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop); a MONO model's verdict is judged on the B&W rolls (1905-1, 2209-3, 2306-07-1, 2308-10-1) — it is adopted as their crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

A MONO model crops only B&W rolls, so only they are held out; the colour rolls (in grey) train every fold.

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 1905-1 | 37 | 2.1287 † | 1.5211 | -0.6076 | 1.4935 / 2.1287 | 0.0055 / 0.0000 | 1 / 0 | 0.90% / 1.10% |
| 2209-3 | 37 | 1.1621 † | 1.1808 | +0.0188 | 0.3981 / 0.3445 | 0.1566 / 0.1635 | 25 / 27 | 0.20% / 0.15% |
| 2306-07-1 | 34 | 0.5704 † | 0.4728 | -0.0976 | 0.2164 / 0.2094 | 0.0513 / 0.0722 | 15 / 22 | 0.20% / 0.20% |
| 2308-10-1 | 38 | 0.5109 † | 0.5292 | +0.0183 | 0.3323 / 0.3553 | 0.0394 / 0.0311 | 13 / 11 | 0.18% / 0.20% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 1905-1: from `2026-12-07_032845_crop_nn_15` (live in-sample 0.2767)
- 2209-3: from `2026-12-07_032845_crop_nn_15` (live in-sample 0.2382)
- 2306-07-1: from `2026-12-07_032845_crop_nn_15` (live in-sample 0.2183)
- 2308-10-1: from `2026-12-07_032845_crop_nn_15` (live in-sample 0.2451)

**Verdict:DO NOT ADOPT** — NN better on 2/4 held-out B&W rolls (needs 3); total held-out objective 3.7040 vs baseline 4.3722 (-15%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 6.2342 | 1.0984 | 1.0272 | 116 |
| 0.700 | 4.3035 | 1.6208 | 0.5365 | 84 |
| 0.800 | 3.6971 | 2.1253 | 0.3144 | 64 |
| 0.833 (used) | 3.7040 | 2.4403 | 0.2527 | 54 |
| 0.900 | 3.7027 | 2.9716 | 0.1462 | 39 |
| 0.950 | 4.1672 | 3.7058 | 0.0923 | 27 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.15% | 0.22% | 0.45% | 0 |
| NN | 0.25% | 1.27% | 10.70% | 172 |

Roll guard (an edge cut far deeper than the roll's median) on: 1905-1/Dslr0097, 1905-1/Dslr0103, 1905-1/Dslr0118, 2209-3/2209-3-0007, 2209-3/2209-3-0024, 2308-10-1/DSC_0015

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 146
- objective: 3.7040
- base_objective: 4.3722
- total_overtrim_area: 2.4403
- total_undertrim_area: 0.2527
- base_total_overtrim_area: 3.0378
- base_total_undertrim_area: 0.2669
- containment_violations: 54
- base_containment_violations: 60
- frames_improved: 11
- frames_worse: 134
- median_edge_err: 0.0025
- p90_edge_err: 0.0127
- max_edge_err: 0.1070
- base_median_edge_err: 0.0015
- base_p90_edge_err: 0.0022
- base_max_edge_err: 0.0045
- edges_over_half_pct: 172
- base_edges_over_half_pct: 0
- containment_weight: 5.0000
- base_objective_insample: 0.9783
- base_heldout_rolls: ['1905-1', '2209-3', '2306-07-1', '2308-10-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 1905-1  (prep 33.77s)
```
{
  "n": 37,
  "median_cost": 0.03989318659977343,
  "worst_frames": [
    {
      "stem": "Dslr0106",
      "cost": 0.11125684067300834
    },
    {
      "stem": "Dslr0110",
      "cost": 0.058359632087176996
    },
    {
      "stem": "Dslr0083",
      "cost": 0.057258231285177395
    },
    {
      "stem": "Dslr0114",
      "cost": 0.054681178184172195
    },
    {
      "stem": "Dslr0098",
      "cost": 0.051598005190819564
    }
  ],
  "base_cost_total": 0.27671346496196797,
  "cost_total": 1.521064852277427
}
```
### 2209-3  (prep 36.34s)
```
{
  "n": 37,
  "median_cost": 0.02121357884830939,
  "worst_frames": [
    {
      "stem": "2209-3-0015",
      "cost": 0.11950386014757272
    },
    {
      "stem": "2209-3-0025",
      "cost": 0.08183070795346245
    },
    {
      "stem": "2209-3-0007",
      "cost": 0.0733641575707444
    },
    {
      "stem": "2209-3-0006",
      "cost": 0.07231333129536723
    },
    {
      "stem": "2209-3-0016",
      "cost": 0.056664074253894615
    }
  ],
  "base_cost_total": 0.23818204431976886,
  "cost_total": 1.1808402714091337
}
```
### 2306-07-1  (prep 38.6s)
```
{
  "n": 34,
  "median_cost": 0.011311648474822128,
  "worst_frames": [
    {
      "stem": "DSC_0034",
      "cost": 0.04299696402989816
    },
    {
      "stem": "DSC_0026",
      "cost": 0.03415766065466665
    },
    {
      "stem": "DSC_0008",
      "cost": 0.028524033015050982
    },
    {
      "stem": "DSC_0031",
      "cost": 0.027085843328358297
    },
    {
      "stem": "DSC_0019",
      "cost": 0.02435669202136268
    }
  ],
  "base_cost_total": 0.21833023142903382,
  "cost_total": 0.4728190016363669
}
```
### 2308-10-1  (prep 41.07s)
```
{
  "n": 38,
  "median_cost": 0.012457442472412532,
  "worst_frames": [
    {
      "stem": "DSC_0020",
      "cost": 0.03924208639777502
    },
    {
      "stem": "DSC_0008",
      "cost": 0.03371297944651239
    },
    {
      "stem": "DSC_0021",
      "cost": 0.027244684804565045
    },
    {
      "stem": "DSC_0041",
      "cost": 0.02355087123051195
    },
    {
      "stem": "DSC_0035",
      "cost": 0.021874419329509148
    }
  ],
  "base_cost_total": 0.24507928587269906,
  "cost_total": 0.5292283301265337
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2209-3 | 2209-3-0015 | 0.1195 | 0.0447 | 0.0150 | False | 0.0526 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.1130 | [0.05255, -0.01123, -0.003, -0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0106 | 0.1113 | 0.1113 | 0.0000 | True | 0.1070 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.1040 | [0.003, 0.10704, 0.0005, 0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0025 | 0.0818 | 0.0789 | 0.0006 | True | 0.0876 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0753 | [0.001, 0.00299, 0.08759, -0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0007 | 0.0734 | 0.0199 | 0.0107 | False | 0.0210 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0668 | [0.02102, 0.00225, -0.01251, -0.0] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | True |
| 2209-3 | 2209-3-0006 | 0.0723 | 0.0017 | 0.0141 | False | 0.0142 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0659 | [0.0, -0.01422, 0.002, -0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0110 | 0.0584 | 0.0584 | 0.0000 | True | 0.0190 | 0.0074 | 0.0074 | 0.0000 | True | 0.0022 | 0.0510 | [0.01902, 0.01871, 0.00951, 0.01272] | [0.002, 0.00225, 0.001, 0.00225] | False | False | False |
| 1905-1 | Dslr0083 | 0.0573 | 0.0573 | 0.0000 | True | 0.0202 | 0.0078 | 0.0078 | 0.0000 | True | 0.0030 | 0.0494 | [0.01752, 0.02021, 0.01401, 0.00749] | [0.002, 0.00299, 0.0015, 0.0015] | False | False | False |
| 2209-3 | 2209-3-0016 | 0.0567 | 0.0021 | 0.0109 | False | 0.0082 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0502 | [0.0025, -0.00823, -0.002, -0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0020 | 0.0554 | 0.0004 | 0.0110 | False | 0.0060 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0490 | [0.0005, -0.00524, -0.00601, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0114 | 0.0547 | 0.0547 | 0.0000 | True | 0.0247 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0473 | [0.01852, 0.0247, 0.00501, 0.00823] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0019 | 0.0537 | 0.0537 | 0.0000 | True | 0.0556 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0471 | [0.05556, 0.00524, 0.0015, -0.0] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0030 | 0.0530 | 0.0021 | 0.0102 | False | 0.0105 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0466 | [0.001, 0.0015, -0.01051, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0008 | 0.0527 | 0.0137 | 0.0078 | False | 0.0142 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0463 | [0.001, -0.00898, 0.0005, 0.01422] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0098 | 0.0516 | 0.0277 | 0.0048 | False | 0.0127 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0443 | [0.00601, 0.01272, -0.00501, 0.00973] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0086 | 0.0514 | 0.0514 | 0.0000 | True | 0.0217 | 0.0084 | 0.0084 | 0.0000 | True | 0.0030 | 0.0430 | [0.00851, 0.02171, 0.01502, 0.00898] | [0.0015, 0.00299, 0.002, 0.00225] | False | False | False |
