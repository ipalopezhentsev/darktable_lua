# Calibration session — crop_nn

- comment: MONO NN crop (reads frames in grey, so it also crops black & white rolls) on the NN film base: same regime and base as crop_nn_cv_nn_base, only mono=1 â€” compare its leave-one-roll-out objective with nn_crop_01Dec2026 (1.4953). B&W rolls join its training once there are B&W crop ground truths.
- created: 2026-12-02T06:45:46
- git commit: 89b0c0a
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's analytical crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=default_nn_base_and_better_crop)
- base preset: default_nn_base_and_better_crop (vignette: default · film_base: nn_base_01Dec2026 · crop: better_crop · inversion: calib_on_two)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 1857.06s (prep 180.41s)
- objective: 2.1692 (analytical base) -> 1.9821 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `default_nn_base_and_better_crop` (its vignette + film base feed the profiles; its analytical crop is the baseline)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate guard ON (an analytical margin past BORDER_MAX_FRAC 0.08 that is deeper than the NN's is kept when the NN gives it ≥ 0.05 probability)
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the base preset's analytical crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | analytical objective | NN objective | Δ | over-trim (NN / analytical) | under-trim (NN / analytical) | violations (NN / analytical) | median edge error (NN / analytical) |
|---|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.6339 | 0.9049 | +0.2710 | 0.4936 / 0.2172 | 0.0822 / 0.0833 | 18 / 18 | 0.10% / 0.15% |
| 2510-11-1 | 38 | 0.5508 | 0.4048 | -0.1460 | 0.3544 / 0.5040 | 0.0101 / 0.0093 | 2 / 3 | 0.25% / 0.25% |
| 2511-12-1 | 37 | 0.4524 | 0.2958 | -0.1566 | 0.2295 / 0.3845 | 0.0133 / 0.0136 | 4 / 7 | 0.15% / 0.20% |
| 2512-2601-1 | 37 | 0.5321 | 0.3767 | -0.1554 | 0.3579 / 0.3882 | 0.0037 / 0.0288 | 1 / 10 | 0.22% / 0.22% |

**Verdict: ADOPT** — NN better on 3/4 held-out rolls (needs 3); total held-out objective 1.9821 vs analytical 2.1692 (-9%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 2.4795 | 0.3409 | 0.4277 | 95 |
| 0.700 | 1.8844 | 0.8223 | 0.2124 | 55 |
| 0.800 | 1.7694 | 1.1120 | 0.1315 | 30 |
| 0.833 (used) | 1.9821 | 1.4355 | 0.1093 | 25 |
| 0.900 | 2.1003 | 1.7538 | 0.0693 | 19 |
| 0.950 | 2.5693 | 2.3400 | 0.0459 | 9 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| analytical | 0.20% | 0.60% | 4.19% | 92 |
| NN | 0.15% | 0.37% | 39.44% | 26 |

Wide-rebate guard kept the analytical margin (network-supported) on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 150
- objective: 1.9821
- base_objective: 2.1692
- total_overtrim_area: 1.4355
- total_undertrim_area: 0.1093
- base_total_overtrim_area: 1.4939
- base_total_undertrim_area: 0.1351
- containment_violations: 25
- base_containment_violations: 38
- frames_improved: 108
- frames_worse: 42
- median_edge_err: 0.0015
- p90_edge_err: 0.0037
- max_edge_err: 0.3944
- base_median_edge_err: 0.0020
- base_p90_edge_err: 0.0060
- base_max_edge_err: 0.0419
- edges_over_half_pct: 26
- base_edges_over_half_pct: 92
- containment_weight: 5.0000
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 2506-1  (prep 47.66s)
```
{
  "n": 38,
  "median_cost": 0.008255261249273225,
  "worst_frames": [
    {
      "stem": "DSC_0039",
      "cost": 0.37512549975124826
    },
    {
      "stem": "DSC_0019",
      "cost": 0.10809349768930607
    },
    {
      "stem": "DSC_0003",
      "cost": 0.04123322424220628
    },
    {
      "stem": "DSC_0011",
      "cost": 0.02992401083718449
    },
    {
      "stem": "DSC_0010",
      "cost": 0.026033893174611737
    }
  ],
  "base_cost_total": 0.633898494302686,
  "cost_total": 0.9048524572476668
}
```
### 2510-11-1  (prep 45.48s)
```
{
  "n": 38,
  "median_cost": 0.009929652706598815,
  "worst_frames": [
    {
      "stem": "DSC_0039",
      "cost": 0.032952113790437144
    },
    {
      "stem": "DSC_0035",
      "cost": 0.020226813639987292
    },
    {
      "stem": "DSC_0030",
      "cost": 0.01633707060353767
    },
    {
      "stem": "DSC_0012",
      "cost": 0.013697829566093039
    },
    {
      "stem": "DSC_0005",
      "cost": 0.013005520490550431
    }
  ],
  "base_cost_total": 0.5507715799631967,
  "cost_total": 0.4048022573471675
}
```
### 2511-12-1  (prep 43.07s)
```
{
  "n": 37,
  "median_cost": 0.007093171015326704,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.03346685008361655
    },
    {
      "stem": "DSC_0013",
      "cost": 0.01655322987658317
    },
    {
      "stem": "DSC_0038",
      "cost": 0.012466433499367631
    },
    {
      "stem": "DSC_0033",
      "cost": 0.012088435741130351
    },
    {
      "stem": "DSC_0032",
      "cost": 0.010890381399363436
    }
  ],
  "base_cost_total": 0.45244608380835927,
  "cost_total": 0.29581340322358285
}
```
### 2512-2601-1  (prep 44.2s)
```
{
  "n": 37,
  "median_cost": 0.008904862946779115,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "cost": 0.03427042311772851
    },
    {
      "stem": "DSC_0037",
      "cost": 0.02170995846145547
    },
    {
      "stem": "DSC_0026",
      "cost": 0.02146345447243651
    },
    {
      "stem": "DSC_0008",
      "cost": 0.02033058507609406
    },
    {
      "stem": "DSC_0013",
      "cost": 0.01464788141434848
    }
  ],
  "base_cost_total": 0.532115948283613,
  "cost_total": 0.3766745787703872
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2506-1 | DSC_0039 | 0.3751 | 0.3731 | 0.0004 | True | 0.3944 | 0.0488 | 0.0040 | 0.0090 | False | 0.0095 | 0.3264 | [0.0, -0.00075, 0.39439, 0.0015] | [0.002, 0.0, -0.00951, 0.00225] | False | False |
| 2506-1 | DSC_0019 | 0.1081 | 0.0014 | 0.0213 | False | 0.0217 | 0.0198 | 0.0014 | 0.0037 | False | 0.0040 | 0.0883 | [0.0, -0.02171, 0.0015, -0.00075] | [-0.004, 0.0015, -0.0, 0.0] | False | False |
| 2506-1 | DSC_0003 | 0.0412 | 0.0028 | 0.0077 | False | 0.0045 | 0.0234 | 0.0000 | 0.0047 | False | 0.0040 | 0.0178 | [-0.003, -0.00449, 0.003, -0.00075] | [-0.001, 0.0, -0.004, -0.0] | False | False |
| 2512-2601-1 | DSC_0033 | 0.0343 | 0.0343 | 0.0000 | True | 0.0275 | 0.0158 | 0.0158 | 0.0000 | True | 0.0080 | 0.0185 | [0.02753, 0.00374, 0.003, 0.00225] | [0.002, 0.00374, 0.00801, 0.00299] | False | False |
| 2511-12-1 | DSC_0011 | 0.0335 | 0.0050 | 0.0057 | False | 0.0060 | 0.0140 | 0.0000 | 0.0028 | False | 0.0030 | 0.0194 | [0.0015, -0.00599, 0.0, 0.00374] | [-0.003, 0.0, 0.0, 0.0] | False | False |
| 2510-11-1 | DSC_0039 | 0.0330 | 0.0071 | 0.0052 | False | 0.0055 | 0.0101 | 0.0101 | 0.0000 | True | 0.0052 | 0.0228 | [0.0015, 0.00449, -0.00551, 0.0015] | [0.0015, 0.00524, 0.001, 0.00299] | False | False |
| 2506-1 | DSC_0011 | 0.0299 | 0.0159 | 0.0028 | False | 0.0155 | 0.0311 | 0.0159 | 0.0030 | False | 0.0140 | -0.0012 | [0.01552, -0.00299, -0.0, 0.0015] | [0.01401, -0.00225, -0.001, 0.00299] | False | False |
| 2506-1 | DSC_0010 | 0.0260 | 0.0047 | 0.0043 | False | 0.0030 | 0.0212 | 0.0000 | 0.0042 | False | 0.0045 | 0.0049 | [-0.0015, -0.00299, 0.002, 0.00299] | [0.0, 0.0, -0.0045, -0.0] | False | False |
| 2506-1 | DSC_0005 | 0.0244 | 0.0033 | 0.0042 | False | 0.0035 | 0.0182 | 0.0182 | 0.0000 | True | 0.0195 | 0.0062 | [-0.0015, -0.0015, 0.0035, -0.0015] | [0.0, 0.0, 0.01952, 0.0] | False | False |
| 2506-1 | DSC_0020 | 0.0230 | 0.0089 | 0.0028 | False | 0.0095 | 0.0337 | 0.0007 | 0.0066 | False | 0.0040 | -0.0107 | [0.00951, -0.0015, 0.0, -0.0015] | [-0.004, 0.00075, -0.0015, -0.0015] | False | False |
| 2512-2601-1 | DSC_0037 | 0.0217 | 0.0077 | 0.0028 | False | 0.0045 | 0.0237 | 0.0121 | 0.0023 | False | 0.0067 | -0.0020 | [0.0015, 0.00449, -0.003, 0.00225] | [0.0025, 0.00674, -0.0025, 0.00374] | False | False |
| 2512-2601-1 | DSC_0026 | 0.0215 | 0.0215 | 0.0000 | True | 0.0135 | 0.0136 | 0.0066 | 0.0014 | False | 0.0060 | 0.0079 | [0.01351, 0.00374, 0.002, 0.00374] | [0.0005, 0.00599, 0.0005, -0.0015] | False | False |
| 2506-1 | DSC_0009 | 0.0203 | 0.0061 | 0.0028 | False | 0.0030 | 0.0076 | 0.0076 | 0.0000 | True | 0.0030 | 0.0128 | [0.003, -0.00299, 0.002, 0.0015] | [0.003, 0.00225, 0.0005, 0.00225] | False | False |
| 2512-2601-1 | DSC_0008 | 0.0203 | 0.0203 | 0.0000 | True | 0.0145 | 0.0077 | 0.0077 | 0.0000 | True | 0.0052 | 0.0126 | [0.01451, 0.00449, 0.002, 0.00075] | [0.0015, 0.00524, -0.0, 0.0015] | False | False |
| 2510-11-1 | DSC_0035 | 0.0202 | 0.0062 | 0.0028 | False | 0.0030 | 0.0123 | 0.0123 | 0.0000 | True | 0.0075 | 0.0080 | [0.002, 0.00225, -0.003, 0.00225] | [0.0015, 0.00749, 0.004, -0.0] | False | False |
