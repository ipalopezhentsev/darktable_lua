# Calibration session — crop_nn

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 06Dec2026, step 3 (crop) on chain_05Dec2026b
- created: 2026-12-06T23:21:42
- git commit: f84022a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_05Dec2026b)
- base preset: chain_05Dec2026b (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026b · inversion: nn_direct_05Dec2026b)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 4532.65s (prep 419.22s)
- objective: 2.5779 (analytical base) -> 2.4330 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026b` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured band past the holder, kept when the NN gives it ≥ 0.05 probability); roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop)

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.3316 † | 0.3560 | +0.0244 | 0.1526 / 0.3186 | 0.0407 / 0.0026 | 11 / 1 | 0.10% / 0.25% |
| 2404-06-1 | 37 | 0.3739 | 0.2874 | -0.0864 | 0.2482 / 0.3651 | 0.0079 / 0.0017 | 3 / 1 | 0.18% / 0.30% |
| 2406-07-1 | 37 | 0.3963 | 0.3145 | -0.0818 | 0.3069 / 0.3930 | 0.0015 / 0.0007 | 0 / 0 | 0.25% / 0.30% |
| 2506-1 | 38 | 0.4927 † | 0.4949 | +0.0022 | 0.1176 / 0.1140 | 0.0755 / 0.0757 | 19 / 21 | 0.07% / 0.07% |
| 2510-11-1 | 38 | 0.3705 † | 0.3709 | +0.0004 | 0.3673 / 0.3705 | 0.0007 / 0.0000 | 0 / 0 | 0.25% / 0.22% |
| 2511-12-1 | 37 | 0.3001 † | 0.3033 | +0.0032 | 0.2429 / 0.2398 | 0.0121 / 0.0121 | 4 / 4 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.3128 † | 0.3060 | -0.0069 | 0.2872 / 0.2965 | 0.0037 / 0.0033 | 2 / 1 | 0.20% / 0.20% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2454)
- 2506-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2667)
- 2510-11-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2562)
- 2511-12-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2493)
- 2512-2601-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2556)

**Verdict:DO NOT ADOPT** — NN better on 3/7 held-out rolls (needs 6); total held-out objective 2.4330 vs baseline 2.5779 (-6%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 3.8051 | 0.5032 | 0.6604 | 153 |
| 0.700 | 2.5805 | 1.0773 | 0.3007 | 84 |
| 0.800 | 2.3837 | 1.5234 | 0.1721 | 51 |
| 0.833 (used) | 2.4330 | 1.7227 | 0.1421 | 39 |
| 0.900 | 2.7152 | 2.2156 | 0.0999 | 25 |
| 0.950 | 3.1791 | 2.8300 | 0.0698 | 16 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.22% | 0.35% | 0.75% | 21 |
| NN | 0.15% | 0.37% | 2.02% | 30 |

Wide-rebate check (a deliberately scanned rebate band) on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 263
- objective: 2.4330
- base_objective: 2.5779
- total_overtrim_area: 1.7227
- total_undertrim_area: 0.1421
- base_total_overtrim_area: 2.0976
- base_total_undertrim_area: 0.0961
- containment_violations: 39
- base_containment_violations: 28
- frames_improved: 136
- frames_worse: 124
- median_edge_err: 0.0015
- p90_edge_err: 0.0037
- max_edge_err: 0.0202
- base_median_edge_err: 0.0022
- base_p90_edge_err: 0.0035
- base_max_edge_err: 0.0075
- edges_over_half_pct: 30
- base_edges_over_half_pct: 21
- containment_weight: 5.0000
- base_objective_insample: 2.0433
- base_heldout_rolls: ['2305-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 34.68s)
```
{
  "n": 39,
  "median_cost": 0.006337924751098404,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 0.026014037990085892
    },
    {
      "stem": "DSC_0004",
      "cost": 0.025002547457637275
    },
    {
      "stem": "DSC_0008",
      "cost": 0.02285781290272308
    },
    {
      "stem": "DSC_0001",
      "cost": 0.022797872723022423
    },
    {
      "stem": "DSC_0039",
      "cost": 0.017582327836818856
    }
  ],
  "base_cost_total": 0.2453527629425833,
  "cost_total": 0.35603829877781973
}
```
### 2404-06-1  (prep 36.14s)
```
{
  "n": 37,
  "median_cost": 0.007631134128140116,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.015732049414684146
    },
    {
      "stem": "DSC_0004",
      "cost": 0.014625403846960733
    },
    {
      "stem": "DSC_0035",
      "cost": 0.012678097258935582
    },
    {
      "stem": "DSC_0025",
      "cost": 0.011747525969082856
    },
    {
      "stem": "DSC_0034",
      "cost": 0.01157557257856659
    }
  ],
  "base_cost_total": 0.3738532694371018,
  "cost_total": 0.2874483765202328
}
```
### 2406-07-1  (prep 38.68s)
```
{
  "n": 37,
  "median_cost": 0.009311706916497336,
  "worst_frames": [
    {
      "stem": "DSC_0023",
      "cost": 0.012685215155275036
    },
    {
      "stem": "DSC_0020",
      "cost": 0.01123653593713474
    },
    {
      "stem": "DSC_0017",
      "cost": 0.010974672277067487
    },
    {
      "stem": "DSC_0021",
      "cost": 0.010725920531309753
    },
    {
      "stem": "DSC_0032",
      "cost": 0.010495150839462217
    }
  ],
  "base_cost_total": 0.3963091085097073,
  "cost_total": 0.314525228821636
}
```
### 2506-1  (prep 41.98s)
```
{
  "n": 38,
  "median_cost": 0.008146806986627345,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.09854315393237549
    },
    {
      "stem": "DSC_0003",
      "cost": 0.04235897574220927
    },
    {
      "stem": "DSC_0010",
      "cost": 0.024852697008385632
    },
    {
      "stem": "DSC_0009",
      "cost": 0.024593455731180283
    },
    {
      "stem": "DSC_0011",
      "cost": 0.024337211462959966
    }
  ],
  "base_cost_total": 0.26671356985728245,
  "cost_total": 0.4949230667793542
}
```
### 2510-11-1  (prep 44.27s)
```
{
  "n": 38,
  "median_cost": 0.010027992063920207,
  "worst_frames": [
    {
      "stem": "DSC_0012",
      "cost": 0.016531501561441682
    },
    {
      "stem": "DSC_0030",
      "cost": 0.01609543675411939
    },
    {
      "stem": "DSC_0035",
      "cost": 0.014403250555945166
    },
    {
      "stem": "DSC_0010",
      "cost": 0.013839063614512717
    },
    {
      "stem": "DSC_0016",
      "cost": 0.013398503293712874
    }
  ],
  "base_cost_total": 0.256177210144276,
  "cost_total": 0.37087761414108716
}
```
### 2511-12-1  (prep 44.94s)
```
{
  "n": 37,
  "median_cost": 0.006846292400184616,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.03579177980375585
    },
    {
      "stem": "DSC_0013",
      "cost": 0.013956696217175258
    },
    {
      "stem": "DSC_0010",
      "cost": 0.01279348210485935
    },
    {
      "stem": "DSC_0024",
      "cost": 0.01135079690468912
    },
    {
      "stem": "DSC_0032",
      "cost": 0.010890381399363436
    }
  ],
  "base_cost_total": 0.2493193043342744,
  "cost_total": 0.3032774541008074
}
```
### 2512-2601-1  (prep 45.52s)
```
{
  "n": 37,
  "median_cost": 0.008012128895362429,
  "worst_frames": [
    {
      "stem": "DSC_0037",
      "cost": 0.020807109504714295
    },
    {
      "stem": "DSC_0026",
      "cost": 0.014247780714846583
    },
    {
      "stem": "DSC_0011",
      "cost": 0.012039734345123567
    },
    {
      "stem": "DSC_0008",
      "cost": 0.010982539425653198
    },
    {
      "stem": "DSC_0029",
      "cost": 0.010847674021326716
    }
  ],
  "base_cost_total": 0.2556092769416123,
  "cost_total": 0.30595603088118056
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2506-1 | DSC_0019 | 0.0985 | 0.0026 | 0.0192 | False | 0.0202 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0915 | [0.001, -0.02021, 0.001, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0003 | 0.0424 | 0.0028 | 0.0079 | False | 0.0045 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0354 | [-0.0025, -0.00449, 0.003, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2511-12-1 | DSC_0011 | 0.0358 | 0.0038 | 0.0064 | False | 0.0067 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0287 | [0.002, -0.00674, 0.0005, 0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0002 | 0.0260 | 0.0009 | 0.0050 | False | 0.0037 | 0.0059 | 0.0059 | 0.0000 | True | 0.0022 | 0.0201 | [0.001, -0.0015, -0.0005, -0.00374] | [0.0015, 0.0015, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0004 | 0.0250 | 0.0000 | 0.0050 | False | 0.0025 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0185 | [-0.0025, -0.00075, -0.001, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0010 | 0.0249 | 0.0059 | 0.0038 | False | 0.0037 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0178 | [-0.001, -0.00299, 0.0025, 0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0009 | 0.0246 | 0.0068 | 0.0036 | False | 0.0037 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0175 | [0.0035, -0.00374, 0.0015, 0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0011 | 0.0243 | 0.0138 | 0.0021 | False | 0.0140 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0173 | [0.01401, -0.00225, -0.0, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0008 | 0.0229 | 0.0033 | 0.0039 | False | 0.0045 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0168 | [-0.0045, 0.00075, 0.003, 0.0] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 2305-1 | DSC_0001 | 0.0228 | 0.0000 | 0.0046 | False | 0.0030 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0167 | [-0.0015, 0.0, -0.003, -0.00075] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 2506-1 | DSC_0005 | 0.0228 | 0.0028 | 0.0040 | False | 0.0030 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0158 | [-0.0005, -0.0015, 0.003, -0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0020 | 0.0213 | 0.0000 | 0.0043 | False | 0.0022 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0142 | [-0.0015, -0.00225, 0.0, -0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2512-2601-1 | DSC_0037 | 0.0208 | 0.0068 | 0.0028 | False | 0.0037 | 0.0063 | 0.0063 | 0.0000 | True | 0.0022 | 0.0145 | [0.002, 0.00374, -0.003, 0.0015] | [0.0015, 0.00225, 0.0015, 0.0015] | False | False | False |
| 2506-1 | DSC_0037 | 0.0180 | 0.0038 | 0.0028 | False | 0.0030 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0109 | [0.0, -0.00299, 0.001, 0.00299] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0039 | 0.0176 | 0.0176 | 0.0000 | True | 0.0097 | 0.0061 | 0.0061 | 0.0000 | True | 0.0022 | 0.0115 | [0.0035, 0.00973, 0.0025, 0.00449] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
