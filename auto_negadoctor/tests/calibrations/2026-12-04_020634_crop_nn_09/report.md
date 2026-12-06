# Calibration session — crop_nn

- comment: Trainer smoke after the analytical-free crop (roll decision, baseline = the base preset's own crop): the installed B&W mono model on the B&W GT rolls vs the analytical B&W crop of default_nn_base_and_better_crop. Evaluate only (in-sample for this model).
- created: 2026-12-04T02:05:08
- git commit: 89b0c0a
- rolls: 2306-07-1, 2308-10-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model, else the analytical crop); with cross-validation every frame is scored by a model that never saw its roll
- method: evaluate(nn_crop_01Dec2026_bw_mono04Dec, base=default_nn_base_and_better_crop)
- base preset: default_nn_base_and_better_crop (vignette: default · film_base: nn_base_01Dec2026 · crop: better_crop · inversion: calib_on_two)
- wall time: 86.63s (prep 71.36s)
- objective: 3.6493 (analytical base) -> 0.4617 (this session)

## NN crop — evaluate

- base preset: `default_nn_base_and_better_crop` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else the analytical crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check off; roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop); a MONO model's verdict is judged on the B&W rolls (2306-07-1, 2308-10-1) — it is adopted as their crop

Evaluated model `C:\Users\ilyap\AppData\Local\darktable\lua\ilya\auto_negadoctor\presets\stages\crop\nn_crop_01Dec2026_bw_mono04Dec` (in-sample if these rolls were in its training set).

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 1.20% | 2.36% | 3.15% | 197 |
| NN | 0.15% | 0.22% | 0.37% | 0 |


## Aggregate (all rolls)

- n: 72
- objective: 0.4617
- base_objective: 3.6493
- total_overtrim_area: 0.4617
- total_undertrim_area: 0.0000
- base_total_overtrim_area: 2.7965
- base_total_undertrim_area: 0.1706
- containment_violations: 0
- base_containment_violations: 35
- frames_improved: 72
- frames_worse: 0
- median_edge_err: 0.0015
- p90_edge_err: 0.0022
- max_edge_err: 0.0037
- base_median_edge_err: 0.0120
- base_p90_edge_err: 0.0236
- base_max_edge_err: 0.0315
- edges_over_half_pct: 0
- base_edges_over_half_pct: 197
- containment_weight: 5.0000
- scored: evaluate
- quantile: 0.8333

## Per-roll

### 2306-07-1  (prep 33.02s)
```
{
  "n": 34,
  "median_cost": 0.0065409721098343854,
  "worst_frames": [
    {
      "stem": "DSC_0020",
      "cost": 0.006588175001348654
    },
    {
      "stem": "DSC_0023",
      "cost": 0.0065701929474384566
    },
    {
      "stem": "DSC_0029",
      "cost": 0.0065701929474384566
    },
    {
      "stem": "DSC_0013",
      "cost": 0.006563449677222132
    },
    {
      "stem": "DSC_0022",
      "cost": 0.006563449677222132
    }
  ],
  "base_cost_total": 1.4322882013750278,
  "cost_total": 0.2181062050074026
}
```
### 2308-10-1  (prep 38.35s)
```
{
  "n": 38,
  "median_cost": 0.006551087015158871,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.008517874161586737
    },
    {
      "stem": "DSC_0001",
      "cost": 0.007469295642948338
    },
    {
      "stem": "DSC_0031",
      "cost": 0.006606157055258852
    },
    {
      "stem": "DSC_0039",
      "cost": 0.0066039092985200765
    },
    {
      "stem": "DSC_0032",
      "cost": 0.006588175001348654
    }
  ],
  "base_cost_total": 2.2170493847140555,
  "cost_total": 0.24363060665455874
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2308-10-1 | DSC_0011 | 0.0085 | 0.0085 | 0.0000 | True | 0.0037 | 0.0685 | 0.0196 | 0.0098 | False | 0.0210 | -0.0599 | [0.001, 0.0015, 0.0035, 0.00374] | [-0.00601, -0.00524, 0.02102, 0.0015] | False | False | False |
| 2308-10-1 | DSC_0001 | 0.0075 | 0.0075 | 0.0000 | True | 0.0030 | 0.0776 | 0.0651 | 0.0025 | False | 0.0299 | -0.0702 | [0.0015, 0.0015, 0.0025, 0.00299] | [0.02002, 0.02994, 0.02553, -0.00299] | False | False | False |
| 2308-10-1 | DSC_0031 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0722 | 0.0722 | 0.0000 | True | 0.0240 | -0.0656 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.02202, 0.01572, 0.02202, 0.02395] | False | False | False |
| 2308-10-1 | DSC_0039 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0536 | 0.0536 | 0.0000 | True | 0.0269 | -0.0470 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.02152, 0.02695, 0.0035, 0.00973] | False | False | False |
| 2306-07-1 | DSC_0020 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0660 | 0.0660 | 0.0000 | True | 0.0265 | -0.0594 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.02653, 0.01722, 0.01952, 0.01347] | False | False | False |
| 2308-10-1 | DSC_0032 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0337 | 0.0305 | 0.0006 | True | 0.0200 | -0.0271 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.0015, 0.01347, 0.02002, -0.00075] | False | False | False |
| 2308-10-1 | DSC_0035 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0525 | 0.0525 | 0.0000 | True | 0.0225 | -0.0459 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.02152, 0.02246, 0.00551, 0.01123] | False | False | False |
| 2308-10-1 | DSC_0030 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0615 | 0.0615 | 0.0000 | True | 0.0265 | -0.0549 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.01502, 0.01871, 0.02653, 0.01123] | False | False | False |
| 2308-10-1 | DSC_0041 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0550 | 0.0519 | 0.0006 | True | 0.0225 | -0.0485 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.02152, 0.02246, 0.01602, -0.00075] | False | False | False |
| 2306-07-1 | DSC_0023 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0617 | 0.0522 | 0.0019 | False | 0.0250 | -0.0551 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.02503, -0.00225, 0.01451, 0.02096] | False | False | False |
| 2306-07-1 | DSC_0029 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0315 | 0.0218 | 0.0019 | False | 0.0180 | -0.0249 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.0025, -0.00225, 0.01802, 0.00449] | False | False | False |
| 2308-10-1 | DSC_0037 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0628 | 0.0403 | 0.0045 | False | 0.0315 | -0.0562 | [0.0015, 0.00225, 0.0015, 0.00225] | [-0.003, 0.01497, 0.03153, -0.00225] | False | False | False |
| 2308-10-1 | DSC_0013 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0802 | 0.0407 | 0.0079 | False | 0.0299 | -0.0737 | [0.0015, 0.00225, 0.0015, 0.00225] | [-0.00551, 0.02994, 0.01702, -0.00374] | False | False | False |
| 2308-10-1 | DSC_0033 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0385 | 0.0289 | 0.0019 | False | 0.0172 | -0.0320 | [0.0015, 0.00225, 0.0015, 0.00225] | [-0.0015, 0.01722, 0.01602, -0.00075] | False | False | False |
| 2306-07-1 | DSC_0013 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0456 | 0.0456 | 0.0000 | True | 0.0232 | -0.0390 | [0.0015, 0.00225, 0.0015, 0.00225] | [0.00501, 0.00898, 0.01552, 0.0232] | False | False | False |
