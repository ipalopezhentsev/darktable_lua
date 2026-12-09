# Calibration session — crop_nn

- comment: Chain 08Dec2026b resumed after the user adopted the film base retrain nn_base_08Dec2026b (session 2026-12-08_203415_film_base_nn_07) despite its lost verdict: 7/8 rolls closer, median 0.0080 -> 0.0022 D, 2510-11-1 0.0206 -> 0.0281 D — retrain chain 08Dec2026b, step 3 (crop) on chain_08Dec2026b_2_film_base
- created: 2026-12-08T21:07:27
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_08Dec2026b_2_film_base)
- base preset: chain_08Dec2026b_2_film_base (vignette: vignette_05Dec2026 · film_base: nn_base_08Dec2026b · crop: nn_crop_bw_06Dec2026 · inversion: nn_direct_06Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 5998.2s (prep 488.98s)
- objective: 3.8577 (analytical base) -> 2.2251 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_08Dec2026b_2_film_base` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured band past the holder, kept when the NN gives it ≥ 0.05 probability); roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop)

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.3316 † | 0.3182 | -0.0134 | 0.1408 / 0.3186 | 0.0355 / 0.0026 | 10 / 1 | 0.10% / 0.25% |
| 2404-06-1 | 37 | 0.3791 | 0.2714 | -0.1077 | 0.2354 / 0.3682 | 0.0072 / 0.0022 | 5 / 1 | 0.15% / 0.30% |
| 2406-07-1 | 37 | 0.3972 | 0.3130 | -0.0843 | 0.2988 / 0.3939 | 0.0028 / 0.0007 | 1 / 0 | 0.22% / 0.30% |
| 2410-1 | 39 | 0.4540 | 0.2595 | -0.1945 | 0.2500 / 0.4509 | 0.0019 / 0.0006 | 1 / 0 | 0.20% / 0.30% |
| 2506-1 | 38 | 0.6965 | 0.2598 | -0.4367 | 0.2280 / 0.6918 | 0.0063 / 0.0009 | 3 / 1 | 0.15% / 0.45% |
| 2510-11-1 | 38 | 0.5030 | 0.2731 | -0.2300 | 0.2660 / 0.5030 | 0.0014 / 0.0000 | 0 / 0 | 0.15% / 0.35% |
| 2511-12-1 | 37 | 0.5727 | 0.2651 | -0.3075 | 0.2604 / 0.5727 | 0.0009 / 0.0000 | 0 / 0 | 0.15% / 0.40% |
| 2512-2601-1 | 37 | 0.5236 | 0.2651 | -0.2584 | 0.2464 / 0.5236 | 0.0038 / 0.0000 | 1 / 0 | 0.15% / 0.37% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2414)

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2506-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest 2637006d0b1fa0c6 -> 51a171e3260ed30d)
- 2510-11-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest ce31978403b1b32a -> a645183e0e11403b)
- 2511-12-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest c31b980d2c4ffedf -> c8246aa2ce918cfc)
- 2512-2601-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest ab84e0c940be1614 -> 8725633621d2ab36)

**Verdict:ADOPT** — NN better on 8/8 held-out rolls (needs 6); total held-out objective 2.2251 vs baseline 3.8577 (-42%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 3.1472 | 0.4499 | 0.5395 | 156 |
| 0.700 | 2.0235 | 1.1497 | 0.1747 | 60 |
| 0.800 | 2.0953 | 1.6911 | 0.0808 | 28 |
| 0.833 (used) | 2.2251 | 1.9258 | 0.0599 | 21 |
| 0.900 | 2.6923 | 2.5503 | 0.0284 | 10 |
| 0.950 | 3.3382 | 3.2723 | 0.0132 | 6 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.35% | 0.52% | 2.47% | 182 |
| NN | 0.15% | 0.30% | 1.30% | 13 |

Wide-rebate check (a deliberately scanned rebate band) on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 302
- objective: 2.2251
- base_objective: 3.8577
- total_overtrim_area: 1.9258
- total_undertrim_area: 0.0599
- base_total_overtrim_area: 3.8227
- base_total_undertrim_area: 0.0070
- containment_violations: 21
- base_containment_violations: 3
- frames_improved: 269
- frames_worse: 33
- median_edge_err: 0.0015
- p90_edge_err: 0.0030
- max_edge_err: 0.0130
- base_median_edge_err: 0.0035
- base_p90_edge_err: 0.0052
- base_max_edge_err: 0.0247
- edges_over_half_pct: 13
- base_edges_over_half_pct: 182
- containment_weight: 5.0000
- base_objective_insample: 3.7675
- base_heldout_rolls: ['2305-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 2305-1  (prep 38.85s)
```
{
  "n": 39,
  "median_cost": 0.005455305605006204,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 0.02753689318060576
    },
    {
      "stem": "DSC_0004",
      "cost": 0.023938609267950585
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
      "cost": 0.020628787470104836
    }
  ],
  "base_cost_total": 0.24144766023508538,
  "cost_total": 0.3181883230535925
}
```
### 2404-06-1  (prep 41.86s)
```
{
  "n": 37,
  "median_cost": 0.006983780187373002,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "cost": 0.014186716656776536
    },
    {
      "stem": "DSC_0035",
      "cost": 0.012032991074907243
    },
    {
      "stem": "DSC_0034",
      "cost": 0.011364658071244897
    },
    {
      "stem": "DSC_0025",
      "cost": 0.011313334292376208
    },
    {
      "stem": "DSC_0028",
      "cost": 0.011152619685553818
    }
  ],
  "base_cost_total": 0.37907817997638354,
  "cost_total": 0.2713551875228522
}
```
### 2406-07-1  (prep 41.98s)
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
      "stem": "DSC_0004",
      "cost": 0.012251772730814648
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
      "stem": "DSC_0008",
      "cost": 0.010249770728812646
    }
  ],
  "base_cost_total": 0.3972145798493104,
  "cost_total": 0.31296004087920254
}
```
### 2410-1  (prep 40.96s)
```
{
  "n": 39,
  "median_cost": 0.006356656057254859,
  "worst_frames": [
    {
      "stem": "DSC_0035",
      "cost": 0.011014008019996043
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
      "stem": "DSC_0017",
      "cost": 0.009609909310508112
    },
    {
      "stem": "DSC_0014",
      "cost": 0.009410982839126551
    }
  ],
  "base_cost_total": 0.4540408672145199,
  "cost_total": 0.25952636768505033
}
```
### 2506-1  (prep 41.29s)
```
{
  "n": 38,
  "median_cost": 0.005900361439283595,
  "worst_frames": [
    {
      "stem": "DSC_0003",
      "cost": 0.018672489855124586
    },
    {
      "stem": "DSC_0011",
      "cost": 0.01556908705112298
    },
    {
      "stem": "DSC_0020",
      "cost": 0.010691829554105003
    },
    {
      "stem": "DSC_0025",
      "cost": 0.010649122176068284
    },
    {
      "stem": "DSC_0023",
      "cost": 0.010384261507015997
    }
  ],
  "base_cost_total": 0.6964696732660804,
  "cost_total": 0.2597717477956999
}
```
### 2510-11-1  (prep 44.38s)
```
{
  "n": 38,
  "median_cost": 0.006986027944111777,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.016129902357447268
    },
    {
      "stem": "DSC_0010",
      "cost": 0.012975175774576972
    },
    {
      "stem": "DSC_0012",
      "cost": 0.00973428518338698
    },
    {
      "stem": "DSC_0036",
      "cost": 0.009713680746614878
    },
    {
      "stem": "DSC_0037",
      "cost": 0.008974918031804259
    }
  ],
  "base_cost_total": 0.5030288522054989,
  "cost_total": 0.2730582378785972
}
```
### 2511-12-1  (prep 44.84s)
```
{
  "n": 37,
  "median_cost": 0.007356533179886474,
  "worst_frames": [
    {
      "stem": "DSC_0012",
      "cost": 0.01020106933280586
    },
    {
      "stem": "DSC_0010",
      "cost": 0.009957936978895063
    },
    {
      "stem": "DSC_0009",
      "cost": 0.009277615939292586
    },
    {
      "stem": "DSC_0002",
      "cost": 0.009270872669076263
    },
    {
      "stem": "DSC_0038",
      "cost": 0.009223669777561993
    }
  ],
  "base_cost_total": 0.5726568634502767,
  "cost_total": 0.26514688341035647
}
```
### 2512-2601-1  (prep 46.96s)
```
{
  "n": 37,
  "median_cost": 0.006878884872896849,
  "worst_frames": [
    {
      "stem": "DSC_0006",
      "cost": 0.01564176451901003
    },
    {
      "stem": "DSC_0008",
      "cost": 0.014097930265594937
    },
    {
      "stem": "DSC_0034",
      "cost": 0.010916605227982474
    },
    {
      "stem": "DSC_0026",
      "cost": 0.010327318336300371
    },
    {
      "stem": "DSC_0033",
      "cost": 0.009470548392704082
    }
  ],
  "base_cost_total": 0.523553868239497,
  "cost_total": 0.26513601925278574
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2305-1 | DSC_0002 | 0.0275 | 0.0013 | 0.0052 | False | 0.0037 | 0.0059 | 0.0059 | 0.0000 | True | 0.0022 | 0.0217 | [0.0015, -0.00225, -0.0, -0.00374] | [0.0015, 0.0015, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0004 | 0.0239 | 0.0000 | 0.0048 | False | 0.0020 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0174 | [-0.002, -0.0015, -0.0005, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0008 | 0.0229 | 0.0033 | 0.0039 | False | 0.0045 | 0.0059 | 0.0059 | 0.0000 | True | 0.0022 | 0.0170 | [-0.0045, 0.00075, 0.003, 0.0] | [0.0015, 0.0015, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0007 | 0.0213 | 0.0007 | 0.0041 | False | 0.0022 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0148 | [-0.001, -0.00225, -0.0015, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0001 | 0.0206 | 0.0000 | 0.0041 | False | 0.0025 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0145 | [-0.0015, -0.00075, -0.0025, -0.0] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 2506-1 | DSC_0003 | 0.0187 | 0.0047 | 0.0028 | False | 0.0030 | 0.0187 | 0.0187 | 0.0000 | True | 0.0060 | -0.0000 | [0.001, -0.00299, 0.0025, 0.0015] | [0.00601, 0.00449, 0.0035, 0.00599] | False | False | False |
| 2510-11-1 | DSC_0040 | 0.0161 | 0.0161 | 0.0000 | True | 0.0075 | 0.0148 | 0.0148 | 0.0000 | True | 0.0067 | 0.0013 | [0.001, 0.00749, 0.0045, 0.00449] | [0.0025, 0.00225, 0.0045, 0.00674] | False | False | False |
| 2512-2601-1 | DSC_0006 | 0.0156 | 0.0052 | 0.0021 | False | 0.0030 | 0.0059 | 0.0059 | 0.0000 | True | 0.0025 | 0.0098 | [0.001, 0.00299, 0.0015, -0.00225] | [0.0025, 0.00225, 0.0015, 0.0] | False | False | False |
| 2506-1 | DSC_0011 | 0.0156 | 0.0156 | 0.0000 | True | 0.0130 | 0.0165 | 0.0165 | 0.0000 | True | 0.0067 | -0.0010 | [0.01301, 0.0015, 0.0005, 0.0015] | [0.001, 0.00674, 0.0045, 0.00524] | False | False | False |
| 2404-06-1 | DSC_0033 | 0.0142 | 0.0076 | 0.0013 | False | 0.0040 | 0.0087 | 0.0087 | 0.0000 | True | 0.0040 | 0.0055 | [0.004, -0.0015, 0.0025, 0.00225] | [0.004, 0.0, 0.003, 0.00299] | False | False | False |
| 2512-2601-1 | DSC_0008 | 0.0141 | 0.0141 | 0.0000 | True | 0.0067 | 0.0185 | 0.0185 | 0.0000 | True | 0.0060 | -0.0044 | [0.00501, 0.00674, 0.001, 0.00225] | [0.004, 0.00599, 0.0045, 0.00524] | False | False | False |
| 2406-07-1 | DSC_0023 | 0.0136 | 0.0136 | 0.0000 | True | 0.0045 | 0.0157 | 0.0157 | 0.0000 | True | 0.0060 | -0.0022 | [0.0035, 0.00449, 0.003, 0.00449] | [0.004, 0.00599, 0.0035, 0.00449] | False | False | False |
| 2510-11-1 | DSC_0010 | 0.0130 | 0.0130 | 0.0000 | True | 0.0080 | 0.0154 | 0.0154 | 0.0000 | True | 0.0067 | -0.0024 | [0.00801, 0.00225, 0.002, 0.0015] | [0.0015, 0.00449, 0.0035, 0.00674] | False | False | False |
| 2406-07-1 | DSC_0004 | 0.0123 | 0.0123 | 0.0000 | True | 0.0037 | 0.0107 | 0.0107 | 0.0000 | True | 0.0037 | 0.0015 | [0.003, 0.00374, 0.0035, 0.00374] | [0.0025, 0.00299, 0.003, 0.00374] | False | False | False |
| 2404-06-1 | DSC_0035 | 0.0120 | 0.0120 | 0.0000 | True | 0.0045 | 0.0120 | 0.0120 | 0.0000 | True | 0.0045 | 0.0000 | [0.003, 0.00449, 0.0025, 0.00374] | [0.0025, 0.00225, 0.0045, 0.00449] | False | False | False |
