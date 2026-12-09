# Calibration session — crop_nn

- comment: FULL from-scratch retrain (user, 2026-12-09) on all 12 GT rolls after the 2026-12-08/09 code changes (shown records, as-shown film base, mono CV on B&W rolls only, crop trainer memory, adopt_all incl. a fresh B&W prior): proves the pipeline end to end and compares quality + speed with chain 08Dec2026b — retrain chain 09Dec2026, step 3 (crop) on chain_09Dec2026_2_film_base
- created: 2026-12-09T08:01:51
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_09Dec2026_2_film_base)
- base preset: chain_09Dec2026_2_film_base (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_06Dec2026 · inversion: nn_direct_06Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 5693.53s (prep 433.57s)
- objective: 3.8575 (analytical base) -> 2.2418 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026_2_film_base` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured band past the holder, kept when the NN gives it ≥ 0.05 probability); roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop)

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.3316 † | 0.3201 | -0.0115 | 0.1395 / 0.3186 | 0.0361 / 0.0026 | 12 / 1 | 0.10% / 0.25% |
| 2404-06-1 | 37 | 0.3739 | 0.2729 | -0.1010 | 0.2380 / 0.3651 | 0.0070 / 0.0017 | 4 / 1 | 0.15% / 0.30% |
| 2406-07-1 | 37 | 0.3963 | 0.3130 | -0.0833 | 0.3032 / 0.3930 | 0.0020 / 0.0007 | 0 / 0 | 0.24% / 0.30% |
| 2410-1 | 39 | 0.4549 | 0.2588 | -0.1961 | 0.2503 / 0.4517 | 0.0017 / 0.0006 | 1 / 0 | 0.15% / 0.30% |
| 2506-1 | 38 | 0.7033 | 0.2560 | -0.4473 | 0.2219 / 0.6963 | 0.0068 / 0.0014 | 3 / 1 | 0.15% / 0.45% |
| 2510-11-1 | 38 | 0.5007 | 0.2841 | -0.2166 | 0.2699 / 0.5007 | 0.0028 / 0.0000 | 1 / 0 | 0.15% / 0.35% |
| 2511-12-1 | 37 | 0.5708 | 0.2699 | -0.3009 | 0.2628 / 0.5708 | 0.0014 / 0.0000 | 1 / 0 | 0.15% / 0.40% |
| 2512-2601-1 | 37 | 0.5262 | 0.2671 | -0.2591 | 0.2471 / 0.5262 | 0.0040 / 0.0000 | 1 / 0 | 0.15% / 0.37% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2454)

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2506-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest 2637006d0b1fa0c6 -> 51a171e3260ed30d)
- 2510-11-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest ce31978403b1b32a -> a645183e0e11403b)
- 2511-12-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest c31b980d2c4ffedf -> c8246aa2ce918cfc)
- 2512-2601-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest ab84e0c940be1614 -> 8725633621d2ab36)

**Verdict:ADOPT** — NN better on 8/8 held-out rolls (needs 6); total held-out objective 2.2418 vs baseline 3.8575 (-42%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 3.1276 | 0.4598 | 0.5335 | 156 |
| 0.700 | 2.0119 | 1.1549 | 0.1714 | 59 |
| 0.800 | 2.0993 | 1.7070 | 0.0785 | 31 |
| 0.833 (used) | 2.2418 | 1.9326 | 0.0618 | 23 |
| 0.900 | 2.7247 | 2.5926 | 0.0264 | 10 |
| 0.950 | 3.3827 | 3.3152 | 0.0135 | 6 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.35% | 0.52% | 2.47% | 185 |
| NN | 0.15% | 0.30% | 1.25% | 16 |

Wide-rebate check (a deliberately scanned rebate band) on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 302
- objective: 2.2418
- base_objective: 3.8575
- total_overtrim_area: 1.9326
- total_undertrim_area: 0.0618
- base_total_overtrim_area: 3.8224
- base_total_undertrim_area: 0.0070
- containment_violations: 23
- base_containment_violations: 3
- frames_improved: 270
- frames_worse: 31
- median_edge_err: 0.0015
- p90_edge_err: 0.0030
- max_edge_err: 0.0125
- base_median_edge_err: 0.0035
- base_p90_edge_err: 0.0052
- base_max_edge_err: 0.0247
- edges_over_half_pct: 16
- base_edges_over_half_pct: 185
- containment_weight: 5.0000
- base_objective_insample: 3.7712
- base_heldout_rolls: ['2305-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 2305-1  (prep 32.66s)
```
{
  "n": 39,
  "median_cost": 0.005638123153093213,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 0.02467662273051495
    },
    {
      "stem": "DSC_0008",
      "cost": 0.02285781290272308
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
  "base_cost_total": 0.2453527629425833,
  "cost_total": 0.32014686842531154
}
```
### 2404-06-1  (prep 34.21s)
```
{
  "n": 37,
  "median_cost": 0.0074160987334640025,
  "worst_frames": [
    {
      "stem": "DSC_0035",
      "cost": 0.012032991074907243
    },
    {
      "stem": "DSC_0033",
      "cost": 0.011345926765088441
    },
    {
      "stem": "DSC_0025",
      "cost": 0.011313334292376208
    },
    {
      "stem": "DSC_0017",
      "cost": 0.011161610712508915
    },
    {
      "stem": "DSC_0034",
      "cost": 0.011142130154106202
    }
  ],
  "base_cost_total": 0.3738532694371018,
  "cost_total": 0.2728656800513088
}
```
### 2406-07-1  (prep 35.57s)
```
{
  "n": 37,
  "median_cost": 0.008300216384048719,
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
      "stem": "DSC_0004",
      "cost": 0.011595427763092433
    },
    {
      "stem": "DSC_0020",
      "cost": 0.01144857432282582
    },
    {
      "stem": "DSC_0026",
      "cost": 0.010223921526316735
    }
  ],
  "base_cost_total": 0.3963091085097073,
  "cost_total": 0.31298813783843726
}
```
### 2410-1  (prep 37.79s)
```
{
  "n": 39,
  "median_cost": 0.006356656057254859,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "cost": 0.010728542914171657
    },
    {
      "stem": "DSC_0028",
      "cost": 0.010722174270078462
    },
    {
      "stem": "DSC_0031",
      "cost": 0.009633885382388376
    },
    {
      "stem": "DSC_0017",
      "cost": 0.009609909310508112
    },
    {
      "stem": "DSC_0010",
      "cost": 0.008981286675897454
    }
  ],
  "base_cost_total": 0.45488827150503797,
  "cost_total": 0.25879809450168734
}
```
### 2506-1  (prep 38.91s)
```
{
  "n": 38,
  "median_cost": 0.0061524848201494915,
  "worst_frames": [
    {
      "stem": "DSC_0003",
      "cost": 0.018209077340813867
    },
    {
      "stem": "DSC_0011",
      "cost": 0.013690337043630457
    },
    {
      "stem": "DSC_0018",
      "cost": 0.011603669537801273
    },
    {
      "stem": "DSC_0020",
      "cost": 0.010930841020661379
    },
    {
      "stem": "DSC_0023",
      "cost": 0.009913356470242697
    }
  ],
  "base_cost_total": 0.703260521000042,
  "cost_total": 0.25600975226723727
}
```
### 2510-11-1  (prep 40.58s)
```
{
  "n": 38,
  "median_cost": 0.0068781356206505904,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.02122931314548081
    },
    {
      "stem": "DSC_0010",
      "cost": 0.013445706185227143
    },
    {
      "stem": "DSC_0025",
      "cost": 0.010420974867082652
    },
    {
      "stem": "DSC_0036",
      "cost": 0.009951568334801868
    },
    {
      "stem": "DSC_0012",
      "cost": 0.00973428518338698
    }
  ],
  "base_cost_total": 0.5006563449677223,
  "cost_total": 0.2840516414618211
}
```
### 2511-12-1  (prep 41.49s)
```
{
  "n": 37,
  "median_cost": 0.007337427247606889,
  "worst_frames": [
    {
      "stem": "DSC_0028",
      "cost": 0.011029367691044338
    },
    {
      "stem": "DSC_0012",
      "cost": 0.010673098247948548
    },
    {
      "stem": "DSC_0038",
      "cost": 0.009932087776399154
    },
    {
      "stem": "DSC_0002",
      "cost": 0.009270872669076263
    },
    {
      "stem": "DSC_0010",
      "cost": 0.009268250286214358
    }
  ],
  "base_cost_total": 0.570763503023982,
  "cost_total": 0.26985293676910443
}
```
### 2512-2601-1  (prep 45.85s)
```
{
  "n": 37,
  "median_cost": 0.007116397834960709,
  "worst_frames": [
    {
      "stem": "DSC_0006",
      "cost": 0.01517835200469931
    },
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
      "cost": 0.009231911552270834
    }
  ],
  "base_cost_total": 0.5261661361960763,
  "cost_total": 0.267057476638315
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2305-1 | DSC_0002 | 0.0247 | 0.0017 | 0.0046 | False | 0.0037 | 0.0059 | 0.0059 | 0.0000 | True | 0.0022 | 0.0188 | [0.0015, -0.0015, 0.0005, -0.00374] | [0.0015, 0.0015, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0008 | 0.0229 | 0.0033 | 0.0039 | False | 0.0045 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0168 | [-0.0045, 0.00075, 0.003, 0.0] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 2305-1 | DSC_0007 | 0.0213 | 0.0007 | 0.0041 | False | 0.0022 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0148 | [-0.001, -0.00225, -0.0015, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0001 | 0.0213 | 0.0007 | 0.0041 | False | 0.0025 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0152 | [-0.0015, -0.00075, -0.0025, 0.00075] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0040 | 0.0212 | 0.0212 | 0.0000 | True | 0.0080 | 0.0153 | 0.0153 | 0.0000 | True | 0.0067 | 0.0060 | [0.0015, 0.00749, 0.00801, 0.00599] | [0.0025, 0.00225, 0.00501, 0.00674] | False | False | False |
| 2305-1 | DSC_0004 | 0.0207 | 0.0000 | 0.0041 | False | 0.0020 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0142 | [-0.002, -0.00075, -0.0005, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0003 | 0.0182 | 0.0042 | 0.0028 | False | 0.0030 | 0.0194 | 0.0194 | 0.0000 | True | 0.0067 | -0.0012 | [0.0005, -0.00299, 0.0025, 0.0015] | [0.00601, 0.00449, 0.0035, 0.00674] | False | False | False |
| 2512-2601-1 | DSC_0006 | 0.0152 | 0.0047 | 0.0021 | False | 0.0030 | 0.0059 | 0.0059 | 0.0000 | True | 0.0025 | 0.0093 | [0.0005, 0.00299, 0.0015, -0.00225] | [0.0025, 0.00225, 0.0015, 0.0] | False | False | False |
| 2506-1 | DSC_0011 | 0.0137 | 0.0137 | 0.0000 | True | 0.0125 | 0.0170 | 0.0170 | 0.0000 | True | 0.0067 | -0.0033 | [0.01251, 0.00075, 0.0005, 0.00075] | [0.0015, 0.00674, 0.0045, 0.00524] | False | False | False |
| 2406-07-1 | DSC_0023 | 0.0136 | 0.0136 | 0.0000 | True | 0.0045 | 0.0157 | 0.0157 | 0.0000 | True | 0.0060 | -0.0022 | [0.0035, 0.00449, 0.003, 0.00449] | [0.004, 0.00599, 0.0035, 0.00449] | False | False | False |
| 2510-11-1 | DSC_0010 | 0.0134 | 0.0134 | 0.0000 | True | 0.0085 | 0.0158 | 0.0158 | 0.0000 | True | 0.0067 | -0.0024 | [0.00851, 0.00225, 0.002, 0.0015] | [0.002, 0.00449, 0.0035, 0.00674] | False | False | False |
| 2512-2601-1 | DSC_0008 | 0.0134 | 0.0134 | 0.0000 | True | 0.0060 | 0.0185 | 0.0185 | 0.0000 | True | 0.0060 | -0.0051 | [0.00501, 0.00599, 0.001, 0.00225] | [0.004, 0.00599, 0.0045, 0.00524] | False | False | False |
| 2305-1 | DSC_0014 | 0.0131 | 0.0000 | 0.0026 | False | 0.0010 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0065 | [-0.0005, -0.00075, -0.001, -0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2404-06-1 | DSC_0035 | 0.0120 | 0.0120 | 0.0000 | True | 0.0045 | 0.0125 | 0.0125 | 0.0000 | True | 0.0045 | -0.0004 | [0.003, 0.00449, 0.0025, 0.00374] | [0.003, 0.00225, 0.0045, 0.00449] | False | False | False |
| 2406-07-1 | DSC_0016 | 0.0118 | 0.0118 | 0.0000 | True | 0.0045 | 0.0137 | 0.0137 | 0.0000 | True | 0.0052 | -0.0020 | [0.002, 0.00299, 0.004, 0.00449] | [0.0025, 0.00299, 0.00501, 0.00524] | False | False | False |
