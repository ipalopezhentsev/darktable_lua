# Calibration session — crop_nn

- comment: Resume of retrain chain 05Dec2026 at the crop step, on chain_05Dec2026_2_film_base (re-fitted vignette for roll 2209-3 + the film-base retrain adopted by the user's decision despite its borderline verdict). Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 05Dec2026, step 3 (crop) on chain_05Dec2026_2_film_base
- created: 2026-12-05T00:49:00
- git commit: 89b0c0a
- rolls: 2209-3, 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_05Dec2026_2_film_base)
- base preset: chain_05Dec2026_2_film_base (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_01Dec2026_bw_mono04Dec · inversion: nn_direct_01Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 1479.2s (prep 107.87s)
- objective: 1.0246 (analytical base) -> 1.6359 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026_2_film_base` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured band past the holder, kept when the NN gives it ≥ 0.05 probability); roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop)

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.5000 † | 0.4861 | -0.0139 | 0.1169 / 0.1190 | 0.0738 / 0.0762 | 19 / 19 | 0.07% / 0.10% |
| 2510-11-1 | 38 | 0.3752 † | 0.5264 | +0.1511 | 0.3675 / 0.3752 | 0.0318 / 0.0000 | 1 / 0 | 0.24% / 0.24% |
| 2511-12-1 | 37 | 0.3097 † | 0.3141 | +0.0044 | 0.2421 / 0.2447 | 0.0144 / 0.0130 | 5 / 4 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.3104 † | 0.3093 | -0.0011 | 0.2859 / 0.2893 | 0.0047 / 0.0042 | 2 / 3 | 0.15% / 0.18% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2506-1: from `2026-12-01_023418_crop_nn_02` (live in-sample 0.2644)
- 2510-11-1: from `2026-12-01_023418_crop_nn_02` (live in-sample 0.2583)
- 2511-12-1: from `2026-12-01_023418_crop_nn_02` (live in-sample 0.2470)
- 2512-2601-1: from `2026-12-01_023418_crop_nn_02` (live in-sample 0.2549)

**Verdict: DO NOT ADOPT** — NN better on 2/4 held-out rolls (needs 3); total held-out objective 1.6359 vs baseline 1.4953 (+9%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 2.3172 | 0.2934 | 0.4048 | 85 |
| 0.700 | 1.5487 | 0.6447 | 0.1808 | 47 |
| 0.800 | 1.4820 | 0.9240 | 0.1116 | 30 |
| 0.833 (used) | 1.6359 | 1.0124 | 0.1247 | 27 |
| 0.900 | 1.7708 | 1.3176 | 0.0907 | 18 |
| 0.950 | 2.0426 | 1.6875 | 0.0710 | 9 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.15% | 0.22% | 0.22% | 0 |
| NN | 0.15% | 0.37% | 3.40% | 21 |

Wide-rebate check (a deliberately scanned rebate band) on: 2511-12-1/DSC_0002

Roll guard (an edge cut far deeper than the roll's median) on: 2510-11-1/DSC_0040

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 150
- objective: 1.6359
- base_objective: 1.0246
- total_overtrim_area: 1.0124
- total_undertrim_area: 0.1247
- base_total_overtrim_area: 1.0246
- base_total_undertrim_area: 0.0000
- containment_violations: 27
- base_containment_violations: 0
- frames_improved: 50
- frames_worse: 99
- median_edge_err: 0.0015
- p90_edge_err: 0.0037
- max_edge_err: 0.0340
- base_median_edge_err: 0.0015
- base_p90_edge_err: 0.0022
- base_max_edge_err: 0.0022
- edges_over_half_pct: 21
- base_edges_over_half_pct: 0
- containment_weight: 5.0000
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 2506-1  (prep 0.08s)
```
{
  "n": 38,
  "median_cost": 0.008015125904347461,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.09772422122721523
    },
    {
      "stem": "DSC_0003",
      "cost": 0.04235897574220927
    },
    {
      "stem": "DSC_0010",
      "cost": 0.027201602800405195
    },
    {
      "stem": "DSC_0005",
      "cost": 0.02514078449707192
    },
    {
      "stem": "DSC_0011",
      "cost": 0.024337211462959966
    }
  ],
  "base_cost_total": 0.26436428943913975,
  "cost_total": 0.4860597873322424
}
```
### 2510-11-1  (prep 36.76s)
```
{
  "n": 38,
  "median_cost": 0.010037919656183128,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.16821911732091374
    },
    {
      "stem": "DSC_0016",
      "cost": 0.017157127187067307
    },
    {
      "stem": "DSC_0012",
      "cost": 0.016531501561441682
    },
    {
      "stem": "DSC_0030",
      "cost": 0.015158871446296596
    },
    {
      "stem": "DSC_0035",
      "cost": 0.013452074829320338
    }
  ],
  "base_cost_total": 0.2583350566134997,
  "cost_total": 0.5263673104241967
}
```
### 2511-12-1  (prep 34.71s)
```
{
  "n": 37,
  "median_cost": 0.006864649080217942,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.03935072797348246
    },
    {
      "stem": "DSC_0013",
      "cost": 0.017726933520346697
    },
    {
      "stem": "DSC_0010",
      "cost": 0.014626153099206993
    },
    {
      "stem": "DSC_0028",
      "cost": 0.01215362068655482
    },
    {
      "stem": "DSC_0038",
      "cost": 0.01199627771484059
    }
  ],
  "base_cost_total": 0.24696178214142286,
  "cost_total": 0.31411351471231713
}
```
### 2512-2601-1  (prep 36.1s)
```
{
  "n": 37,
  "median_cost": 0.0075651999304693915,
  "worst_frames": [
    {
      "stem": "DSC_0037",
      "cost": 0.019653261045476614
    },
    {
      "stem": "DSC_0026",
      "cost": 0.015179850509191828
    },
    {
      "stem": "DSC_0008",
      "cost": 0.014952077826329324
    },
    {
      "stem": "DSC_0011",
      "cost": 0.01416835997674321
    },
    {
      "stem": "DSC_0029",
      "cost": 0.011797351243459028
    }
  ],
  "base_cost_total": 0.2549222126317935,
  "cost_total": 0.30933815552079025
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2510-11-1 | DSC_0040 | 0.1682 | 0.0094 | 0.0318 | False | 0.0340 | 0.0058 | 0.0058 | 0.0000 | True | 0.0022 | 0.1625 | [0.002, 0.00749, -0.03403, 0.00075] | [0.0015, 0.00225, 0.001, 0.0015] | False | False | True |
| 2506-1 | DSC_0019 | 0.0977 | 0.0016 | 0.0192 | False | 0.0202 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0907 | [0.0, -0.02021, 0.001, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0003 | 0.0424 | 0.0028 | 0.0079 | False | 0.0045 | 0.0065 | 0.0065 | 0.0000 | True | 0.0022 | 0.0359 | [-0.0025, -0.00449, 0.003, -0.0015] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 2511-12-1 | DSC_0011 | 0.0394 | 0.0038 | 0.0071 | False | 0.0075 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0323 | [0.0025, -0.00749, 0.0, 0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0010 | 0.0272 | 0.0059 | 0.0043 | False | 0.0037 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0201 | [-0.0015, -0.00299, 0.0025, 0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0005 | 0.0251 | 0.0028 | 0.0045 | False | 0.0030 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0186 | [-0.001, -0.0015, 0.003, -0.00225] | [0.001, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0011 | 0.0243 | 0.0138 | 0.0021 | False | 0.0135 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0173 | [0.01351, -0.00225, 0.0005, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0020 | 0.0230 | 0.0005 | 0.0045 | False | 0.0030 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0159 | [-0.001, -0.00299, 0.0005, -0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0009 | 0.0210 | 0.0068 | 0.0028 | False | 0.0030 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0139 | [0.003, -0.00299, 0.002, 0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2512-2601-1 | DSC_0037 | 0.0197 | 0.0056 | 0.0028 | False | 0.0030 | 0.0051 | 0.0051 | 0.0000 | True | 0.0015 | 0.0145 | [0.0015, 0.00299, -0.003, 0.0015] | [0.001, 0.0015, 0.0015, 0.0015] | False | False | False |
| 2511-12-1 | DSC_0013 | 0.0177 | 0.0071 | 0.0021 | False | 0.0035 | 0.0064 | 0.0064 | 0.0000 | True | 0.0022 | 0.0113 | [0.0035, -0.00225, 0.001, 0.00299] | [0.0015, 0.00225, 0.0015, 0.0015] | False | False | False |
| 2506-1 | DSC_0025 | 0.0177 | 0.0035 | 0.0028 | False | 0.0030 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0106 | [0.0, -0.00299, 0.0015, 0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0016 | 0.0172 | 0.0172 | 0.0000 | True | 0.0090 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0106 | [0.0035, 0.00898, 0.002, 0.00374] | [0.001, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0012 | 0.0165 | 0.0165 | 0.0000 | True | 0.0060 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0099 | [0.004, 0.00599, 0.003, 0.00449] | [0.0015, 0.00225, 0.001, 0.00225] | False | False | False |
| 2512-2601-1 | DSC_0026 | 0.0152 | 0.0082 | 0.0014 | False | 0.0037 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0082 | [-0.0015, 0.00299, 0.002, 0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
