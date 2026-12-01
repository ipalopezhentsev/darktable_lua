# Calibration session — crop_nn

- comment: NN crop retrained on the NN film base (nn_base_01Dec2026; otherwise the swept default regime): leave-one-roll-out verdict vs the analytical better_crop on the same film base + the final model trained on all rolls.
- created: 2026-12-01T02:04:02
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's analytical crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=default_nn_base_and_better_crop)
- base preset: default_nn_base_and_better_crop (vignette: default · film_base: nn_base_01Dec2026 · crop: better_crop · inversion: calib_on_two)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 1815.89s (prep 143.76s)
- objective: 2.1692 (analytical base) -> 1.4953 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `default_nn_base_and_better_crop` (its vignette + film base feed the profiles; its analytical crop is the baseline)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate guard ON (an analytical margin past BORDER_MAX_FRAC 0.08 that is deeper than the NN's is kept when the NN gives it ≥ 0.05 probability)
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the base preset's analytical crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | analytical objective | NN objective | Δ | over-trim (NN / analytical) | under-trim (NN / analytical) | violations (NN / analytical) | median edge error (NN / analytical) |
|---|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.6339 | 0.5000 | -0.1339 | 0.1190 / 0.2172 | 0.0762 / 0.0833 | 19 / 18 | 0.10% / 0.15% |
| 2510-11-1 | 38 | 0.5508 | 0.3752 | -0.1755 | 0.3752 / 0.5040 | 0.0000 / 0.0093 | 0 / 3 | 0.24% / 0.25% |
| 2511-12-1 | 37 | 0.4524 | 0.3097 | -0.1427 | 0.2447 / 0.3845 | 0.0130 / 0.0136 | 4 / 7 | 0.15% / 0.20% |
| 2512-2601-1 | 37 | 0.5321 | 0.3104 | -0.2217 | 0.2893 / 0.3882 | 0.0042 / 0.0288 | 3 / 10 | 0.18% / 0.22% |

**Verdict: ADOPT** — NN better on 4/4 held-out rolls (needs 3); total held-out objective 1.4953 vs analytical 2.1692 (-31%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 2.2792 | 0.2957 | 0.3967 | 83 |
| 0.700 | 1.5422 | 0.6454 | 0.1794 | 46 |
| 0.800 | 1.4467 | 0.9041 | 0.1085 | 28 |
| 0.833 (used) | 1.4953 | 1.0283 | 0.0934 | 26 |
| 0.900 | 1.6855 | 1.3930 | 0.0585 | 16 |
| 0.950 | 2.1668 | 1.9652 | 0.0403 | 8 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| analytical | 0.20% | 0.60% | 4.19% | 92 |
| NN | 0.15% | 0.37% | 2.02% | 21 |

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 150
- objective: 1.4953
- base_objective: 2.1692
- total_overtrim_area: 1.0283
- total_undertrim_area: 0.0934
- base_total_overtrim_area: 1.4939
- base_total_undertrim_area: 0.1351
- containment_violations: 26
- base_containment_violations: 38
- frames_improved: 109
- frames_worse: 40
- median_edge_err: 0.0015
- p90_edge_err: 0.0037
- max_edge_err: 0.0202
- base_median_edge_err: 0.0020
- base_p90_edge_err: 0.0060
- base_max_edge_err: 0.0419
- edges_over_half_pct: 21
- base_edges_over_half_pct: 92
- containment_weight: 5.0000
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 2506-1  (prep 34.67s)
```
{
  "n": 38,
  "median_cost": 0.008969485953018887,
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
  "base_cost_total": 0.633898494302686,
  "cost_total": 0.4999771478064891
}
```
### 2510-11-1  (prep 35.88s)
```
{
  "n": 38,
  "median_cost": 0.009465865566164968,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.017793991596386807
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
      "cost": 0.01444858031684379
    },
    {
      "stem": "DSC_0035",
      "cost": 0.013452074829320338
    }
  ],
  "base_cost_total": 0.5507715799631967,
  "cost_total": 0.3752356398314482
}
```
### 2511-12-1  (prep 35.05s)
```
{
  "n": 37,
  "median_cost": 0.007093920267572962,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.03935072797348246
    },
    {
      "stem": "DSC_0013",
      "cost": 0.017263895632159104
    },
    {
      "stem": "DSC_0028",
      "cost": 0.013330695965426504
    },
    {
      "stem": "DSC_0024",
      "cost": 0.011819454184723646
    },
    {
      "stem": "DSC_0009",
      "cost": 0.011593554632476789
    }
  ],
  "base_cost_total": 0.45244608380835927,
  "cost_total": 0.30971915028801256
}
```
### 2512-2601-1  (prep 38.16s)
```
{
  "n": 37,
  "median_cost": 0.008048467629305953,
  "worst_frames": [
    {
      "stem": "DSC_0037",
      "cost": 0.017309974645303986
    },
    {
      "stem": "DSC_0011",
      "cost": 0.014877901853949759
    },
    {
      "stem": "DSC_0026",
      "cost": 0.013547229864595134
    },
    {
      "stem": "DSC_0024",
      "cost": 0.011815707923492355
    },
    {
      "stem": "DSC_0029",
      "cost": 0.011330941720163277
    }
  ],
  "base_cost_total": 0.532115948283613,
  "cost_total": 0.3103972235708763
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2506-1 | DSC_0019 | 0.0977 | 0.0016 | 0.0192 | False | 0.0202 | 0.0198 | 0.0014 | 0.0037 | False | 0.0040 | 0.0779 | [0.0, -0.02021, 0.001, 0.00075] | [-0.004, 0.0015, -0.0, 0.0] | False | False |
| 2506-1 | DSC_0003 | 0.0424 | 0.0028 | 0.0079 | False | 0.0045 | 0.0234 | 0.0000 | 0.0047 | False | 0.0040 | 0.0189 | [-0.0025, -0.00449, 0.003, -0.0015] | [-0.001, 0.0, -0.004, -0.0] | False | False |
| 2511-12-1 | DSC_0011 | 0.0394 | 0.0038 | 0.0071 | False | 0.0075 | 0.0140 | 0.0000 | 0.0028 | False | 0.0030 | 0.0253 | [0.0025, -0.00749, 0.0, 0.0015] | [-0.003, 0.0, 0.0, 0.0] | False | False |
| 2506-1 | DSC_0010 | 0.0272 | 0.0059 | 0.0043 | False | 0.0037 | 0.0212 | 0.0000 | 0.0042 | False | 0.0045 | 0.0060 | [-0.0015, -0.00299, 0.0025, 0.00374] | [0.0, 0.0, -0.0045, -0.0] | False | False |
| 2506-1 | DSC_0005 | 0.0251 | 0.0028 | 0.0045 | False | 0.0030 | 0.0182 | 0.0182 | 0.0000 | True | 0.0195 | 0.0069 | [-0.001, -0.0015, 0.003, -0.00225] | [0.0, 0.0, 0.01952, 0.0] | False | False |
| 2506-1 | DSC_0011 | 0.0243 | 0.0138 | 0.0021 | False | 0.0135 | 0.0311 | 0.0159 | 0.0030 | False | 0.0140 | -0.0068 | [0.01351, -0.00225, 0.0005, 0.00075] | [0.01401, -0.00225, -0.001, 0.00299] | False | False |
| 2506-1 | DSC_0009 | 0.0215 | 0.0073 | 0.0028 | False | 0.0035 | 0.0076 | 0.0076 | 0.0000 | True | 0.0030 | 0.0139 | [0.0035, -0.00299, 0.002, 0.00225] | [0.003, 0.00225, 0.0005, 0.00225] | False | False |
| 2506-1 | DSC_0020 | 0.0206 | 0.0005 | 0.0040 | False | 0.0030 | 0.0337 | 0.0007 | 0.0066 | False | 0.0040 | -0.0131 | [-0.0005, -0.00299, 0.0005, -0.00075] | [-0.004, 0.00075, -0.0015, -0.0015] | False | False |
| 2510-11-1 | DSC_0040 | 0.0178 | 0.0178 | 0.0000 | True | 0.0090 | 0.0271 | 0.0085 | 0.0037 | False | 0.0067 | -0.0093 | [0.002, 0.00749, 0.00901, 0.00075] | [0.001, 0.00674, -0.004, 0.0015] | False | False |
| 2506-1 | DSC_0025 | 0.0177 | 0.0035 | 0.0028 | False | 0.0030 | 0.0066 | 0.0031 | 0.0007 | True | 0.0022 | 0.0111 | [0.0, -0.00299, 0.0015, 0.00225] | [0.0, -0.00075, 0.001, 0.00225] | False | False |
| 2512-2601-1 | DSC_0037 | 0.0173 | 0.0056 | 0.0023 | False | 0.0030 | 0.0237 | 0.0121 | 0.0023 | False | 0.0067 | -0.0064 | [0.0015, 0.00299, -0.0025, 0.0015] | [0.0025, 0.00674, -0.0025, 0.00374] | False | False |
| 2511-12-1 | DSC_0013 | 0.0173 | 0.0066 | 0.0021 | False | 0.0030 | 0.0069 | 0.0069 | 0.0000 | True | 0.0045 | 0.0104 | [0.003, -0.00225, 0.001, 0.00299] | [0.0015, 0.00075, 0.0005, 0.00449] | False | False |
| 2510-11-1 | DSC_0016 | 0.0172 | 0.0172 | 0.0000 | True | 0.0090 | 0.0146 | 0.0146 | 0.0000 | True | 0.0075 | 0.0026 | [0.0035, 0.00898, 0.002, 0.00374] | [0.003, 0.00749, 0.002, 0.00299] | False | False |
| 2510-11-1 | DSC_0012 | 0.0165 | 0.0165 | 0.0000 | True | 0.0060 | 0.0149 | 0.0149 | 0.0000 | True | 0.0060 | 0.0016 | [0.004, 0.00599, 0.003, 0.00449] | [0.004, 0.00599, 0.002, 0.00374] | False | False |
| 2512-2601-1 | DSC_0011 | 0.0149 | 0.0149 | 0.0000 | True | 0.0082 | 0.0087 | 0.0087 | 0.0000 | True | 0.0030 | 0.0062 | [0.002, 0.00823, 0.0025, 0.00299] | [0.003, 0.00299, 0.0025, 0.00075] | False | False |
