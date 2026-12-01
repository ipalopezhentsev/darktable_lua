# Calibration session — crop_nn

- comment: speed study: 100 epochs (seed 1) vs 200 — same regime otherwise (fewer-pass GroupNorm)
- created: 2026-12-01T21:23:15
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's analytical crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=100, ensemble=5, ch=32, q=0.833, base=default_nn_base_and_better_crop)
- base preset: default_nn_base_and_better_crop (vignette: default · film_base: nn_base_01Dec2026 · crop: better_crop · inversion: calib_on_two)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 708.9s (prep 0.27s)
- objective: 2.1692 (analytical base) -> 1.5474 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `default_nn_base_and_better_crop` (its vignette + film base feed the profiles; its analytical crop is the baseline)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate guard ON (an analytical margin past BORDER_MAX_FRAC 0.08 that is deeper than the NN's is kept when the NN gives it ≥ 0.05 probability)
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 100 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the base preset's analytical crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | analytical objective | NN objective | Δ | over-trim (NN / analytical) | under-trim (NN / analytical) | violations (NN / analytical) | median edge error (NN / analytical) |
|---|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.6339 | 0.5040 | -0.1299 | 0.1112 / 0.2172 | 0.0786 / 0.0833 | 18 / 18 | 0.07% / 0.15% |
| 2510-11-1 | 38 | 0.5508 | 0.4369 | -0.1139 | 0.4369 / 0.5040 | 0.0000 / 0.0093 | 0 / 3 | 0.25% / 0.25% |
| 2511-12-1 | 37 | 0.4524 | 0.2986 | -0.1538 | 0.2454 / 0.3845 | 0.0106 / 0.0136 | 4 / 7 | 0.15% / 0.20% |
| 2512-2601-1 | 37 | 0.5321 | 0.3080 | -0.2242 | 0.2845 / 0.3882 | 0.0047 / 0.0288 | 3 / 10 | 0.20% / 0.22% |

**Verdict: ADOPT** — NN better on 4/4 held-out rolls (needs 3); total held-out objective 1.5474 vs analytical 2.1692 (-29%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 2.2784 | 0.2944 | 0.3968 | 83 |
| 0.700 | 1.5300 | 0.6389 | 0.1782 | 43 |
| 0.800 | 1.4858 | 0.9255 | 0.1121 | 30 |
| 0.833 (used) | 1.5474 | 1.0780 | 0.0939 | 25 |
| 0.900 | 1.8791 | 1.6044 | 0.0550 | 15 |
| 0.950 | 2.7841 | 2.5885 | 0.0391 | 9 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| analytical | 0.20% | 0.60% | 4.19% | 92 |
| NN | 0.15% | 0.37% | 6.51% | 18 |

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 150
- objective: 1.5474
- base_objective: 2.1692
- total_overtrim_area: 1.0780
- total_undertrim_area: 0.0939
- base_total_overtrim_area: 1.4939
- base_total_undertrim_area: 0.1351
- containment_violations: 25
- base_containment_violations: 38
- frames_improved: 109
- frames_worse: 40
- median_edge_err: 0.0015
- p90_edge_err: 0.0037
- max_edge_err: 0.0651
- base_median_edge_err: 0.0020
- base_p90_edge_err: 0.0060
- base_max_edge_err: 0.0419
- edges_over_half_pct: 18
- base_edges_over_half_pct: 92
- containment_weight: 5.0000
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 2506-1  (prep 0.07s)
```
{
  "n": 38,
  "median_cost": 0.008049216881552211,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.09101953750157343
    },
    {
      "stem": "DSC_0003",
      "cost": 0.03887869905833978
    },
    {
      "stem": "DSC_0010",
      "cost": 0.02649505793218368
    },
    {
      "stem": "DSC_0011",
      "cost": 0.02457584830339321
    },
    {
      "stem": "DSC_0005",
      "cost": 0.02395696594798391
    }
  ],
  "base_cost_total": 0.633898494302686,
  "cost_total": 0.5040032547517578
}
```
### 2510-11-1  (prep 0.06s)
```
{
  "n": 38,
  "median_cost": 0.010383699567831304,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.07074889260518002
    },
    {
      "stem": "DSC_0016",
      "cost": 0.019974315632998268
    },
    {
      "stem": "DSC_0030",
      "cost": 0.015869162575749402
    },
    {
      "stem": "DSC_0012",
      "cost": 0.01511466556376736
    },
    {
      "stem": "DSC_0033",
      "cost": 0.01371431311551072
    }
  ],
  "base_cost_total": 0.5507715799631967,
  "cost_total": 0.43685489381597165
}
```
### 2511-12-1  (prep 0.07s)
```
{
  "n": 37,
  "median_cost": 0.007331433229636823,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.03579177980375585
    },
    {
      "stem": "DSC_0013",
      "cost": 0.013710566854279429
    },
    {
      "stem": "DSC_0010",
      "cost": 0.01160104715493937
    },
    {
      "stem": "DSC_0024",
      "cost": 0.01135079690468912
    },
    {
      "stem": "DSC_0032",
      "cost": 0.010420225614836394
    }
  ],
  "base_cost_total": 0.45244608380835927,
  "cost_total": 0.2986073648498798
}
```
### 2512-2601-1  (prep 0.07s)
```
{
  "n": 37,
  "median_cost": 0.007789600978223733,
  "worst_frames": [
    {
      "stem": "DSC_0037",
      "cost": 0.018465696235157314
    },
    {
      "stem": "DSC_0026",
      "cost": 0.012849676023328718
    },
    {
      "stem": "DSC_0029",
      "cost": 0.012505769242296188
    },
    {
      "stem": "DSC_0011",
      "cost": 0.01108780936625248
    },
    {
      "stem": "DSC_0027",
      "cost": 0.010847674021326716
    }
  ],
  "base_cost_total": 0.532115948283613,
  "cost_total": 0.307959156761552
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2506-1 | DSC_0019 | 0.0910 | 0.0021 | 0.0178 | False | 0.0187 | 0.0198 | 0.0014 | 0.0037 | False | 0.0040 | 0.0712 | [0.0005, -0.01871, 0.001, 0.00075] | [-0.004, 0.0015, -0.0, 0.0] | False | False |
| 2510-11-1 | DSC_0040 | 0.0707 | 0.0707 | 0.0000 | True | 0.0651 | 0.0271 | 0.0085 | 0.0037 | False | 0.0067 | 0.0436 | [0.002, 0.00823, 0.06507, 0.00075] | [0.001, 0.00674, -0.004, 0.0015] | False | False |
| 2506-1 | DSC_0003 | 0.0389 | 0.0028 | 0.0072 | False | 0.0045 | 0.0234 | 0.0000 | 0.0047 | False | 0.0040 | 0.0155 | [-0.0025, -0.00449, 0.003, -0.00075] | [-0.001, 0.0, -0.004, -0.0] | False | False |
| 2511-12-1 | DSC_0011 | 0.0358 | 0.0038 | 0.0064 | False | 0.0067 | 0.0140 | 0.0000 | 0.0028 | False | 0.0030 | 0.0218 | [0.0025, -0.00674, 0.0, 0.0015] | [-0.003, 0.0, 0.0, 0.0] | False | False |
| 2506-1 | DSC_0010 | 0.0265 | 0.0052 | 0.0043 | False | 0.0030 | 0.0212 | 0.0000 | 0.0042 | False | 0.0045 | 0.0053 | [-0.0015, -0.00299, 0.0025, 0.00299] | [0.0, 0.0, -0.0045, -0.0] | False | False |
| 2506-1 | DSC_0011 | 0.0246 | 0.0141 | 0.0021 | False | 0.0135 | 0.0311 | 0.0159 | 0.0030 | False | 0.0140 | -0.0065 | [0.01351, -0.00225, -0.0, 0.0015] | [0.01401, -0.00225, -0.001, 0.00299] | False | False |
| 2506-1 | DSC_0005 | 0.0240 | 0.0028 | 0.0042 | False | 0.0030 | 0.0182 | 0.0182 | 0.0000 | True | 0.0195 | 0.0057 | [-0.0015, -0.00075, 0.003, -0.00225] | [0.0, 0.0, 0.01952, 0.0] | False | False |
| 2506-1 | DSC_0020 | 0.0213 | 0.0000 | 0.0043 | False | 0.0022 | 0.0337 | 0.0007 | 0.0066 | False | 0.0040 | -0.0124 | [-0.0015, -0.00225, 0.0, -0.00075] | [-0.004, 0.00075, -0.0015, -0.0015] | False | False |
| 2506-1 | DSC_0009 | 0.0210 | 0.0068 | 0.0028 | False | 0.0030 | 0.0076 | 0.0076 | 0.0000 | True | 0.0030 | 0.0135 | [0.003, -0.00299, 0.002, 0.00225] | [0.003, 0.00225, 0.0005, 0.00225] | False | False |
| 2510-11-1 | DSC_0016 | 0.0200 | 0.0200 | 0.0000 | True | 0.0120 | 0.0146 | 0.0146 | 0.0000 | True | 0.0075 | 0.0054 | [0.003, 0.01198, 0.0025, 0.00374] | [0.003, 0.00749, 0.002, 0.00299] | False | False |
| 2512-2601-1 | DSC_0037 | 0.0185 | 0.0068 | 0.0023 | False | 0.0037 | 0.0237 | 0.0121 | 0.0023 | False | 0.0067 | -0.0053 | [0.002, 0.00374, -0.0025, 0.0015] | [0.0025, 0.00674, -0.0025, 0.00374] | False | False |
| 2506-1 | DSC_0025 | 0.0184 | 0.0042 | 0.0028 | False | 0.0030 | 0.0066 | 0.0031 | 0.0007 | True | 0.0022 | 0.0118 | [0.0005, -0.00299, 0.001, 0.00299] | [0.0, -0.00075, 0.001, 0.00225] | False | False |
| 2506-1 | DSC_0037 | 0.0177 | 0.0035 | 0.0028 | False | 0.0030 | 0.0014 | 0.0014 | 0.0000 | True | 0.0010 | 0.0163 | [0.0005, -0.00299, 0.001, 0.00225] | [0.0005, 0.0, 0.001, -0.0] | False | False |
| 2506-1 | DSC_0017 | 0.0159 | 0.0054 | 0.0021 | False | 0.0050 | 0.0122 | 0.0087 | 0.0007 | True | 0.0055 | 0.0038 | [0.00501, 0.00075, -0.0, -0.00225] | [0.00551, 0.00225, 0.0015, -0.00075] | False | False |
| 2510-11-1 | DSC_0030 | 0.0159 | 0.0159 | 0.0000 | True | 0.0082 | 0.0130 | 0.0130 | 0.0000 | True | 0.0060 | 0.0028 | [0.001, 0.00823, 0.003, 0.00449] | [0.001, 0.00599, 0.003, 0.00374] | False | False |
