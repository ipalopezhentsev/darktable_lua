# Calibration session — crop_nn

- comment: Resume of retrain chain 05Dec2026 at the B&W mono crop step, on chain_05Dec2026_3_crop (re-fitted vignette for roll 2209-3; film base + colour crop retrains adopted by the user's decision despite borderline verdicts — the crop's loss is one end-of-strip frame, 2510-11-1 DSC_0040). Baselines: the base models' recorded held-out results, re-scored under today's roll guard. — retrain chain 05Dec2026, step 4 (crop_bw) on chain_05Dec2026_3_crop
- created: 2026-12-05T01:30:15
- git commit: 89b0c0a
- rolls: 2209-3, 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_05Dec2026_3_crop)
- base preset: chain_05Dec2026_3_crop (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026 · inversion: nn_direct_01Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 4125.64s (prep 182.94s)
- objective: 4.5265 (analytical base) -> 6.4272 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026_3_crop` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check off; roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop); a MONO model's verdict is judged on the B&W rolls (2209-3, 2306-07-1, 2308-10-1) — it is adopted as their crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2209-3 | 37 | 1.7342 | 1.7783 | +0.0440 | 0.3845 / 0.2801 | 0.2788 / 0.2908 | 33 / 32 | 0.20% / 0.15% |
| 2306-07-1 | 34 | 0.6118 † | 0.5481 | -0.0637 | 0.2529 / 0.2261 | 0.0590 / 0.0771 | 16 / 21 | 0.22% / 0.22% |
| 2308-10-1 | 38 | 0.5446 † | 0.4855 | -0.0592 | 0.4549 / 0.4923 | 0.0061 / 0.0105 | 2 / 3 | 0.22% / 0.25% |
| 2506-1 | 38 | 0.4861 † | 0.5427 | +0.0567 | 0.1288 / 0.1169 | 0.0828 / 0.0738 | 20 / 19 | 0.10% / 0.07% |
| 2510-11-1 | 38 | 0.5264 † | 0.4154 | -0.1110 | 0.3661 / 0.3675 | 0.0099 / 0.0318 | 4 / 1 | 0.25% / 0.24% |
| 2511-12-1 | 37 | 0.3141 † | 2.2835 | +1.9694 | 0.2508 / 0.2421 | 0.4065 / 0.0144 | 6 / 5 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.3093 † | 0.3738 | +0.0644 | 0.3503 / 0.2859 | 0.0047 / 0.0047 | 2 / 2 | 0.22% / 0.15% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2306-07-1: from `2026-12-04_011649_crop_nn_08` (live in-sample 0.2168)
- 2308-10-1: from `2026-12-04_011649_crop_nn_08` (live in-sample 0.2456)
- 2506-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2665)
- 2510-11-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2557)
- 2511-12-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2503)
- 2512-2601-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2545)

Recorded before the roll guard (2026-12-04), so re-scored under today's roll decision from its recorded margins: 2306-07-1 0.6118 → 0.6118 (0 edge(s) guarded); 2308-10-1 2.0512 → 0.5446 (7 edge(s) guarded)

**Verdict:DO NOT ADOPT** — NN better on 2/3 held-out B&W rolls (needs 3); total held-out objective 2.8118 vs baseline 2.8907 (-3%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 10.0221 | 0.7489 | 1.8547 | 186 |
| 0.700 | 7.5585 | 1.3901 | 1.2337 | 119 |
| 0.800 | 6.5925 | 1.8811 | 0.9423 | 89 |
| 0.833 (used) | 6.4272 | 2.1884 | 0.8478 | 83 |
| 0.900 | 6.3954 | 2.9659 | 0.6859 | 59 |
| 0.950 | 6.5000 | 3.6103 | 0.5779 | 47 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.15% | 0.22% | 8.91% | 30 |
| NN | 0.20% | 0.52% | 42.09% | 117 |

Roll guard (an edge cut far deeper than the roll's median) on: 2209-3/2209-3-0007, 2209-3/2209-3-0015, 2209-3/2209-3-0024, 2209-3/2209-3-0028

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 259
- objective: 6.4272
- base_objective: 4.5265
- total_overtrim_area: 2.1884
- total_undertrim_area: 0.8478
- base_total_overtrim_area: 2.0109
- base_total_undertrim_area: 0.5031
- containment_violations: 83
- base_containment_violations: 83
- frames_improved: 62
- frames_worse: 194
- median_edge_err: 0.0020
- p90_edge_err: 0.0052
- max_edge_err: 0.4209
- base_median_edge_err: 0.0015
- base_p90_edge_err: 0.0022
- base_max_edge_err: 0.0891
- edges_over_half_pct: 117
- base_edges_over_half_pct: 30
- containment_weight: 5.0000
- base_objective_insample: 3.2235
- base_heldout_rolls: ['2306-07-1', '2308-10-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 2209-3  (prep 32.64s)
```
{
  "n": 37,
  "median_cost": 0.03955377533221845,
  "worst_frames": [
    {
      "stem": "2209-3-0006",
      "cost": 0.12845817374260488
    },
    {
      "stem": "2209-3-0004",
      "cost": 0.12738786690882498
    },
    {
      "stem": "2209-3-0008",
      "cost": 0.10435884986783192
    },
    {
      "stem": "2209-3-0019",
      "cost": 0.09210857564150977
    },
    {
      "stem": "2209-3-0020",
      "cost": 0.09186656716596837
    }
  ],
  "base_cost_total": 1.7342346088603573,
  "cost_total": 1.778271535008062
}
```
### 2306-07-1  (prep 0.06s)
```
{
  "n": 34,
  "median_cost": 0.013440461419503336,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.03430039320757884
    },
    {
      "stem": "DSC_0034",
      "cost": 0.03276330222438007
    },
    {
      "stem": "DSC_0001",
      "cost": 0.029599209988431546
    },
    {
      "stem": "DSC_0013",
      "cost": 0.028923009836183487
    },
    {
      "stem": "DSC_0026",
      "cost": 0.027364190537843235
    }
  ],
  "base_cost_total": 0.21680175684666703,
  "cost_total": 0.5480615345884807
}
```
### 2308-10-1  (prep 0.08s)
```
{
  "n": 38,
  "median_cost": 0.011803157948367528,
  "worst_frames": [
    {
      "stem": "DSC_0025",
      "cost": 0.023863684043324764
    },
    {
      "stem": "DSC_0031",
      "cost": 0.023483813154471837
    },
    {
      "stem": "DSC_0038",
      "cost": 0.02292224859590129
    },
    {
      "stem": "DSC_0015",
      "cost": 0.02196845048641456
    },
    {
      "stem": "DSC_0008",
      "cost": 0.021392275509041977
    }
  ],
  "base_cost_total": 0.24559477141812472,
  "cost_total": 0.48547836758914603
}
```
### 2506-1  (prep 36.5s)
```
{
  "n": 38,
  "median_cost": 0.007943759627891366,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.09865179550808294
    },
    {
      "stem": "DSC_0003",
      "cost": 0.03887869905833978
    },
    {
      "stem": "DSC_0010",
      "cost": 0.029142915370460282
    },
    {
      "stem": "DSC_0020",
      "cost": 0.028903903903903905
    },
    {
      "stem": "DSC_0025",
      "cost": 0.02546783310256364
    }
  ],
  "base_cost_total": 0.26646931362500226,
  "cost_total": 0.5427321033608459
}
```
### 2510-11-1  (prep 37.43s)
```
{
  "n": 38,
  "median_cost": 0.010143376909843975,
  "worst_frames": [
    {
      "stem": "DSC_0039",
      "cost": 0.032952113790437144
    },
    {
      "stem": "DSC_0035",
      "cost": 0.021396021770273266
    },
    {
      "stem": "DSC_0030",
      "cost": 0.017046987106867348
    },
    {
      "stem": "DSC_0016",
      "cost": 0.01597630564696433
    },
    {
      "stem": "DSC_0029",
      "cost": 0.014375153596710483
    }
  ],
  "base_cost_total": 0.2556958155760551,
  "cost_total": 0.41539256322190454
}
```
### 2511-12-1  (prep 37.18s)
```
{
  "n": 37,
  "median_cost": 0.008029736323149498,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 1.9837487187786589
    },
    {
      "stem": "DSC_0011",
      "cost": 0.03204177231123339
    },
    {
      "stem": "DSC_0013",
      "cost": 0.01278074481667296
    },
    {
      "stem": "DSC_0032",
      "cost": 0.0111305167442892
    },
    {
      "stem": "DSC_0024",
      "cost": 0.011109912307517098
    }
  ],
  "base_cost_total": 0.25027085468702237,
  "cost_total": 2.283502814191437
}
```
### 2512-2601-1  (prep 39.04s)
```
{
  "n": 37,
  "median_cost": 0.00874489759220298,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "cost": 0.033113952275628925
    },
    {
      "stem": "DSC_0026",
      "cost": 0.020293497089904276
    },
    {
      "stem": "DSC_0037",
      "cost": 0.01821694448939958
    },
    {
      "stem": "DSC_0008",
      "cost": 0.014498030965096833
    },
    {
      "stem": "DSC_0029",
      "cost": 0.014387890884896873
    }
  ],
  "base_cost_total": 0.2544546792301283,
  "cost_total": 0.37376523229816644
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2511-12-1 | DSC_0002 | 1.9837 | 0.0115 | 0.3945 | False | 0.4209 | 0.0050 | 0.0050 | 0.0000 | True | 0.0022 | 1.9788 | [-0.42092, 0.00599, 0.00651, 0.00524] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0006 | 0.1285 | 0.0044 | 0.0248 | False | 0.0240 | 0.1166 | 0.0034 | 0.0226 | False | 0.0247 | 0.0119 | [-0.00501, -0.02395, 0.0045, 0.00075] | [-0.001, -0.0247, 0.004, -0.00075] | False | False | False |
| 2209-3 | 2209-3-0004 | 0.1274 | 0.0000 | 0.0255 | False | 0.0254 | 0.1212 | 0.0017 | 0.0239 | False | 0.0254 | 0.0062 | [-0.0005, -0.02545, -0.0015, -0.0015] | [0.002, -0.02545, -0.001, -0.00075] | False | False | False |
| 2209-3 | 2209-3-0008 | 0.1044 | 0.0089 | 0.0191 | False | 0.0210 | 0.0987 | 0.0030 | 0.0191 | False | 0.0210 | 0.0057 | [0.002, -0.02096, -0.001, 0.00823] | [0.0005, -0.02096, -0.001, 0.00299] | False | False | False |
| 2506-1 | DSC_0019 | 0.0987 | 0.0028 | 0.0192 | False | 0.0202 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0916 | [0.0015, -0.02021, 0.0015, 0.0] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0019 | 0.0921 | 0.0921 | 0.0000 | True | 0.1031 | 0.0604 | 0.0573 | 0.0006 | True | 0.0631 | 0.0317 | [0.1031, 0.00075, 0.002, 0.00075] | [0.06306, -0.00075, 0.0025, 0.00075] | False | False | False |
| 2209-3 | 2209-3-0020 | 0.0919 | 0.0004 | 0.0183 | False | 0.0150 | 0.0754 | 0.0004 | 0.0150 | False | 0.0112 | 0.0165 | [0.0005, -0.01497, -0.0045, -0.0015] | [0.0005, -0.01123, -0.0045, -0.0015] | False | False | False |
| 2209-3 | 2209-3-0017 | 0.0884 | 0.0674 | 0.0042 | False | 0.0786 | 0.0339 | 0.0024 | 0.0063 | False | 0.0037 | 0.0545 | [0.07858, -0.00524, 0.0, -0.0] | [-0.0035, -0.00374, 0.002, 0.00075] | False | False | False |
| 2209-3 | 2209-3-0031 | 0.0877 | 0.0013 | 0.0173 | False | 0.0100 | 0.0862 | 0.0004 | 0.0172 | False | 0.0135 | 0.0015 | [0.0015, -0.00973, -0.01001, -0.00075] | [0.0005, -0.01347, -0.00701, -0.0] | False | False | False |
| 2209-3 | 2209-3-0005 | 0.0696 | 0.0081 | 0.0123 | False | 0.0135 | 0.0681 | 0.0064 | 0.0123 | False | 0.0142 | 0.0016 | [0.002, -0.01347, 0.00751, -0.00075] | [0.0, -0.01422, 0.00751, -0.0] | False | False | False |
| 2209-3 | 2209-3-0015 | 0.0684 | 0.0030 | 0.0131 | False | 0.0075 | 0.0472 | 0.0026 | 0.0089 | False | 0.0067 | 0.0212 | [0.0035, -0.00749, -0.0015, -0.00599] | [0.003, -0.0015, -0.002, -0.00674] | False | False | True |
| 2209-3 | 2209-3-0037 | 0.0681 | 0.0543 | 0.0028 | False | 0.0629 | 0.0214 | 0.0000 | 0.0043 | False | 0.0025 | 0.0467 | [-0.001, 0.06287, -0.0025, -0.0] | [-0.001, -0.00075, -0.0025, -0.00075] | False | False | False |
| 2209-3 | 2209-3-0007 | 0.0622 | 0.0171 | 0.0090 | False | 0.0200 | 0.0575 | 0.0167 | 0.0082 | False | 0.0195 | 0.0047 | [0.02002, -0.00075, -0.00901, -0.00075] | [0.01952, -0.00075, -0.00801, -0.00075] | False | False | True |
| 2209-3 | 2209-3-0035 | 0.0620 | 0.0038 | 0.0116 | False | 0.0127 | 0.0616 | 0.0034 | 0.0116 | False | 0.0127 | 0.0004 | [0.0045, -0.01272, -0.0005, 0.0] | [0.004, -0.01272, -0.0005, 0.0] | False | False | False |
| 2209-3 | 2209-3-0036 | 0.0612 | 0.0089 | 0.0105 | False | 0.0105 | 0.0747 | 0.0034 | 0.0143 | False | 0.0157 | -0.0135 | [0.0035, -0.01048, 0.00701, -0.0015] | [0.004, -0.01572, -0.0005, -0.0] | False | False | False |
