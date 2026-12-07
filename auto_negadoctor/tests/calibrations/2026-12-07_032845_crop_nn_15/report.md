# Calibration session — crop_nn

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 06Dec2026, step 4 (crop_bw) on chain_05Dec2026b
- created: 2026-12-07T00:37:17
- git commit: f84022a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_05Dec2026b)
- base preset: chain_05Dec2026b (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026b · inversion: nn_direct_05Dec2026b)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 10287.01s (prep 447.69s)
- objective: 7.2206 (analytical base) -> 8.9953 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026b` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check off; roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop); a MONO model's verdict is judged on the B&W rolls (1905-1, 2209-3, 2306-07-1, 2308-10-1) — it is adopted as their crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 1905-1 | 37 | 1.9366 † | 2.1287 | +0.1921 | 2.1287 / 1.9008 | 0.0000 / 0.0072 | 0 / 1 | 1.10% / 1.05% |
| 2209-3 | 37 | 1.5657 † | 1.1621 | -0.4036 | 0.3445 / 0.3576 | 0.1635 / 0.2416 | 27 / 32 | 0.15% / 0.20% |
| 2305-1 | 39 | 0.3316 † | 0.3216 | -0.0100 | 0.1574 / 0.3186 | 0.0328 / 0.0026 | 10 / 1 | 0.10% / 0.25% |
| 2306-07-1 | 34 | 0.5783 † | 0.5704 | -0.0078 | 0.2094 / 0.2491 | 0.0722 / 0.0658 | 22 / 16 | 0.20% / 0.20% |
| 2308-10-1 | 38 | 0.5622 † | 0.5109 | -0.0512 | 0.3553 / 0.4140 | 0.0311 / 0.0296 | 11 / 8 | 0.20% / 0.22% |
| 2404-06-1 | 37 | 0.3739 | 0.3066 | -0.0672 | 0.2936 / 0.3651 | 0.0026 / 0.0017 | 2 / 1 | 0.21% / 0.30% |
| 2406-07-1 | 37 | 0.3963 | 0.3704 | -0.0259 | 0.3574 / 0.3930 | 0.0026 / 0.0007 | 2 / 0 | 0.30% / 0.30% |
| 2506-1 | 38 | 0.4927 † | 0.4987 | +0.0060 | 0.1178 / 0.1140 | 0.0762 / 0.0757 | 19 / 21 | 0.09% / 0.07% |
| 2510-11-1 | 38 | 0.3705 † | 0.3899 | +0.0193 | 0.3640 / 0.3705 | 0.0052 / 0.0000 | 2 / 0 | 0.25% / 0.22% |
| 2511-12-1 | 37 | 0.3001 † | 2.3947 | +2.0946 | 0.2440 / 0.2398 | 0.4301 / 0.0121 | 3 / 4 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.3128 † | 0.3412 | +0.0284 | 0.3213 / 0.2965 | 0.0040 / 0.0033 | 1 / 1 | 0.20% / 0.20% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 1905-1: from `2026-12-05_231814_crop_nn_13` (live in-sample 0.2785)
- 2209-3: from `2026-12-05_231814_crop_nn_13` (live in-sample 0.2390)
- 2305-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2454)
- 2306-07-1: from `2026-12-05_231814_crop_nn_13` (live in-sample 0.2148)
- 2308-10-1: from `2026-12-05_231814_crop_nn_13` (live in-sample 0.2455)
- 2506-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2667)
- 2510-11-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2562)
- 2511-12-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2493)
- 2512-2601-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2556)

**Verdict:ADOPT** — NN better on 3/4 held-out B&W rolls (needs 3); total held-out objective 4.3722 vs baseline 4.6427 (-6%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 12.3513 | 1.8325 | 2.1038 | 258 |
| 0.700 | 9.3115 | 3.1351 | 1.2353 | 160 |
| 0.800 | 8.6918 | 4.3077 | 0.8768 | 115 |
| 0.833 (used) | 8.9953 | 4.8933 | 0.8204 | 99 |
| 0.900 | 9.2274 | 5.9621 | 0.6531 | 63 |
| 0.950 | 9.9623 | 7.2507 | 0.5423 | 41 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.22% | 0.30% | 0.75% | 21 |
| NN | 0.20% | 0.60% | 44.55% | 220 |

Roll guard (an edge cut far deeper than the roll's median) on: 1905-1/Dslr0084, 1905-1/Dslr0086, 1905-1/Dslr0090, 1905-1/Dslr0101, 1905-1/Dslr0104, 1905-1/Dslr0118, 2209-3/2209-3-0007, 2209-3/2209-3-0024, 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 409
- objective: 8.9953
- base_objective: 7.2206
- total_overtrim_area: 4.8933
- total_undertrim_area: 0.8204
- base_total_overtrim_area: 5.0191
- base_total_undertrim_area: 0.4403
- containment_violations: 99
- base_containment_violations: 85
- frames_improved: 124
- frames_worse: 279
- median_edge_err: 0.0020
- p90_edge_err: 0.0060
- max_edge_err: 0.4455
- base_median_edge_err: 0.0022
- base_p90_edge_err: 0.0030
- base_max_edge_err: 0.0075
- edges_over_half_pct: 220
- base_edges_over_half_pct: 21
- containment_weight: 5.0000
- base_objective_insample: 3.0212
- base_heldout_rolls: ['1905-1', '2209-3', '2305-1', '2306-07-1', '2308-10-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 1905-1  (prep 33.14s)
```
{
  "n": 37,
  "median_cost": 0.05066893240545935,
  "worst_frames": [
    {
      "stem": "Dslr0108",
      "cost": 0.12661201620782458
    },
    {
      "stem": "Dslr0111",
      "cost": 0.10781739823655992
    },
    {
      "stem": "Dslr0104",
      "cost": 0.10687821054587522
    },
    {
      "stem": "Dslr0106",
      "cost": 0.10520700341059623
    },
    {
      "stem": "Dslr0086",
      "cost": 0.0934767102431773
    }
  ],
  "base_cost_total": 0.2784521047994102,
  "cost_total": 2.1287073001144856
}
```
### 2209-3  (prep 37.94s)
```
{
  "n": 37,
  "median_cost": 0.02257871644099189,
  "worst_frames": [
    {
      "stem": "2209-3-0015",
      "cost": 0.11232040423657189
    },
    {
      "stem": "2209-3-0006",
      "cost": 0.08706610802419186
    },
    {
      "stem": "2209-3-0025",
      "cost": 0.08365850880820941
    },
    {
      "stem": "2209-3-0030",
      "cost": 0.06969057380734027
    },
    {
      "stem": "2209-3-0018",
      "cost": 0.06276860693028358
    }
  ],
  "base_cost_total": 0.23903394412376447,
  "cost_total": 1.162071877266488
}
```
### 2305-1  (prep 38.37s)
```
{
  "n": 39,
  "median_cost": 0.006548464632296967,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 0.023792505079930228
    },
    {
      "stem": "DSC_0008",
      "cost": 0.022599695503887123
    },
    {
      "stem": "DSC_0004",
      "cost": 0.021720822619026213
    },
    {
      "stem": "DSC_0001",
      "cost": 0.019577961194727662
    },
    {
      "stem": "DSC_0005",
      "cost": 0.013036989084893277
    }
  ],
  "base_cost_total": 0.2453527629425833,
  "cost_total": 0.3216037894181607
}
```
### 2306-07-1  (prep 35.51s)
```
{
  "n": 34,
  "median_cost": 0.015164678151205098,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.045406933879987774
    },
    {
      "stem": "DSC_0034",
      "cost": 0.038413788039536545
    },
    {
      "stem": "DSC_0026",
      "cost": 0.03066202429974885
    },
    {
      "stem": "DSC_0031",
      "cost": 0.02727652802503102
    },
    {
      "stem": "DSC_0019",
      "cost": 0.026124178070285855
    }
  ],
  "base_cost_total": 0.21484808161454869,
  "cost_total": 0.5704424484364604
}
```
### 2308-10-1  (prep 38.55s)
```
{
  "n": 38,
  "median_cost": 0.011610412808017598,
  "worst_frames": [
    {
      "stem": "DSC_0020",
      "cost": 0.033783783783783786
    },
    {
      "stem": "DSC_0021",
      "cost": 0.027244684804565045
    },
    {
      "stem": "DSC_0008",
      "cost": 0.026599578620536704
    },
    {
      "stem": "DSC_0038",
      "cost": 0.021836956717196238
    },
    {
      "stem": "DSC_0028",
      "cost": 0.021130037222851596
    }
  ],
  "base_cost_total": 0.24552808796820771,
  "cost_total": 0.5109327141512771
}
```
### 2404-06-1  (prep 39.82s)
```
{
  "n": 37,
  "median_cost": 0.00826162989336642,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "cost": 0.0235759711807616
    },
    {
      "stem": "DSC_0025",
      "cost": 0.012396753040465615
    },
    {
      "stem": "DSC_0031",
      "cost": 0.01157557257856659
    },
    {
      "stem": "DSC_0011",
      "cost": 0.011391631152110194
    },
    {
      "stem": "DSC_0035",
      "cost": 0.010933088777400155
    }
  ],
  "base_cost_total": 0.3738532694371018,
  "cost_total": 0.3066356026685368
}
```
### 2406-07-1  (prep 40.3s)
```
{
  "n": 37,
  "median_cost": 0.009832811853769937,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.016723310136483788
    },
    {
      "stem": "DSC_0028",
      "cost": 0.013705696714678752
    },
    {
      "stem": "DSC_0023",
      "cost": 0.013550601499703297
    },
    {
      "stem": "DSC_0004",
      "cost": 0.01290811769853686
    },
    {
      "stem": "DSC_0017",
      "cost": 0.012057716399033764
    }
  ],
  "base_cost_total": 0.3963091085097073,
  "cost_total": 0.37039584494674316
}
```
### 2506-1  (prep 43.48s)
```
{
  "n": 38,
  "median_cost": 0.007817510624396852,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.10261121900343458
    },
    {
      "stem": "DSC_0003",
      "cost": 0.03494137850425275
    },
    {
      "stem": "DSC_0020",
      "cost": 0.02602527677377977
    },
    {
      "stem": "DSC_0011",
      "cost": 0.02437392482302662
    },
    {
      "stem": "DSC_0010",
      "cost": 0.02414427900954847
    }
  ],
  "base_cost_total": 0.26671356985728245,
  "cost_total": 0.49867906828984676
}
```
### 2510-11-1  (prep 46.15s)
```
{
  "n": 38,
  "median_cost": 0.010160047772323221,
  "worst_frames": [
    {
      "stem": "DSC_0039",
      "cost": 0.02962618306929684
    },
    {
      "stem": "DSC_0030",
      "cost": 0.017272886659114205
    },
    {
      "stem": "DSC_0036",
      "cost": 0.013661865458272644
    },
    {
      "stem": "DSC_0012",
      "cost": 0.01300139960319601
    },
    {
      "stem": "DSC_0029",
      "cost": 0.012972553391715068
    }
  ],
  "base_cost_total": 0.256177210144276,
  "cost_total": 0.38985092877308447
}
```
### 2511-12-1  (prep 45.1s)
```
{
  "n": 37,
  "median_cost": 0.007817697937458417,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 2.1015641389892887
    },
    {
      "stem": "DSC_0011",
      "cost": 0.035604466742191296
    },
    {
      "stem": "DSC_0038",
      "cost": 0.01199627771484059
    },
    {
      "stem": "DSC_0007",
      "cost": 0.01110916305527084
    },
    {
      "stem": "DSC_0032",
      "cost": 0.010660735585885286
    }
  ],
  "base_cost_total": 0.2493193043342744,
  "cost_total": 2.3947203191215167
}
```
### 2512-2601-1  (prep 48.17s)
```
{
  "n": 37,
  "median_cost": 0.008488653323982666,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "cost": 0.03264492036947127
    },
    {
      "stem": "DSC_0037",
      "cost": 0.01681322040603478
    },
    {
      "stem": "DSC_0026",
      "cost": 0.015875531219842597
    },
    {
      "stem": "DSC_0012",
      "cost": 0.013882520244795695
    },
    {
      "stem": "DSC_0013",
      "cost": 0.011565832299365234
    }
  ],
  "base_cost_total": 0.2556092769416123,
  "cost_total": 0.34122258486030943
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2511-12-1 | DSC_0002 | 2.1016 | 0.0077 | 0.4188 | False | 0.4454 | 0.0050 | 0.0050 | 0.0000 | True | 0.0022 | 2.0966 | [-0.44545, 0.00599, 0.004, 0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | True |
| 1905-1 | Dslr0108 | 0.1266 | 0.1266 | 0.0000 | True | 0.0988 | 0.0079 | 0.0079 | 0.0000 | True | 0.0022 | 0.1187 | [0.01952, 0.0988, 0.0045, 0.00823] | [0.002, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0015 | 0.1123 | 0.0724 | 0.0080 | False | 0.0851 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.1058 | [0.08509, -0.00749, -0.001, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0111 | 0.1078 | 0.1078 | 0.0000 | True | 0.0823 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.1005 | [0.01301, 0.00674, 0.00951, 0.08234] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0104 | 0.1069 | 0.1069 | 0.0000 | True | 0.0861 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0996 | [0.01351, 0.00299, 0.08609, 0.00898] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | True |
| 1905-1 | Dslr0106 | 0.1052 | 0.1052 | 0.0000 | True | 0.0671 | 0.0073 | 0.0073 | 0.0000 | True | 0.0022 | 0.0979 | [0.0025, 0.03668, 0.06707, 0.00449] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0019 | 0.1026 | 0.0032 | 0.0199 | False | 0.0210 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0956 | [0.0015, -0.02096, 0.002, 0.0] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0086 | 0.0935 | 0.0935 | 0.0000 | True | 0.0442 | 0.0077 | 0.0077 | 0.0000 | True | 0.0022 | 0.0858 | [0.00801, 0.0247, 0.02302, 0.04416] | [0.0015, 0.00225, 0.002, 0.00225] | False | False | True |
| 2209-3 | 2209-3-0006 | 0.0871 | 0.0038 | 0.0167 | False | 0.0150 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0807 | [-0.003, -0.01497, 0.0045, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0025 | 0.0837 | 0.0807 | 0.0006 | True | 0.0876 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0771 | [0.0045, 0.0015, 0.08759, -0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0110 | 0.0806 | 0.0806 | 0.0000 | True | 0.0494 | 0.0079 | 0.0079 | 0.0000 | True | 0.0022 | 0.0727 | [0.01201, 0.0494, 0.00951, 0.01198] | [0.002, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0083 | 0.0727 | 0.0727 | 0.0000 | True | 0.0284 | 0.0081 | 0.0081 | 0.0000 | True | 0.0030 | 0.0646 | [0.02252, 0.02844, 0.01552, 0.00898] | [0.0015, 0.00299, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0109 | 0.0715 | 0.0715 | 0.0000 | True | 0.0479 | 0.0074 | 0.0074 | 0.0000 | True | 0.0022 | 0.0641 | [0.00751, 0.0479, 0.01051, 0.00749] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0030 | 0.0697 | 0.0026 | 0.0134 | False | 0.0100 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0633 | [-0.002, -0.00374, -0.01001, 0.00299] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 1905-1 | Dslr0114 | 0.0666 | 0.0666 | 0.0000 | True | 0.0299 | 0.0081 | 0.0081 | 0.0000 | True | 0.0030 | 0.0586 | [0.01852, 0.02994, 0.00551, 0.01497] | [0.0015, 0.00299, 0.0015, 0.00225] | False | False | False |
