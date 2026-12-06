# Calibration session — crop_nn

- comment: The installed mono B&W crop model on the black & white GT rolls (hand crops) vs the analytical B&W crop. Evaluate only.
- created: 2026-12-04T00:23:13
- git commit: 89b0c0a
- rolls: 2306-07-1, 2308-10-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's analytical crop; with cross-validation every frame is scored by a model that never saw its roll
- method: evaluate(nn_crop_01Dec2026_bw_mono, base=default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion)
- base preset: default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion (vignette: default · film_base: nn_base_01Dec2026 · crop: nn_crop_01Dec2026_bw_mono · inversion: nn_direct_01Dec2026)
- wall time: 104.12s (prep 90.16s)
- objective: 3.6493 (analytical base) -> 3.4993 (this session)

## NN crop — evaluate

- base preset: `default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion` (its vignette + film base feed the profiles; its analytical crop is the baseline)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate guard ON (an analytical margin past BORDER_MAX_FRAC 0.08 that is deeper than the NN's is kept when the NN gives it ≥ 0.05 probability)
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the base preset's analytical crop

Evaluated model `C:\Users\ilyap\AppData\Local\darktable\lua\ilya\auto_negadoctor\presets\stages\crop\nn_crop_01Dec2026_bw_mono` (in-sample if these rolls were in its training set).

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| analytical | 1.20% | 2.36% | 3.15% | 197 |
| NN | 0.20% | 0.75% | 32.26% | 63 |


## Aggregate (all rolls)

- n: 72
- objective: 3.4993
- base_objective: 3.6493
- total_overtrim_area: 2.2176
- total_undertrim_area: 0.2563
- base_total_overtrim_area: 2.7965
- base_total_undertrim_area: 0.1706
- containment_violations: 45
- base_containment_violations: 35
- frames_improved: 55
- frames_worse: 17
- median_edge_err: 0.0020
- p90_edge_err: 0.0075
- max_edge_err: 0.3226
- base_median_edge_err: 0.0120
- base_p90_edge_err: 0.0236
- base_max_edge_err: 0.0315
- edges_over_half_pct: 63
- base_edges_over_half_pct: 197
- containment_weight: 5.0000
- scored: evaluate
- quantile: 0.8333

## Per-roll

### 2306-07-1  (prep 49.35s)
```
{
  "n": 34,
  "median_cost": 0.022711708714702728,
  "worst_frames": [
    {
      "stem": "DSC_0022",
      "cost": 0.06363286939634245
    },
    {
      "stem": "DSC_0011",
      "cost": 0.06354970239700779
    },
    {
      "stem": "DSC_0001",
      "cost": 0.061408714103324887
    },
    {
      "stem": "DSC_0008",
      "cost": 0.06047214879550209
    },
    {
      "stem": "DSC_0026",
      "cost": 0.05167705130279981
    }
  ],
  "base_cost_total": 1.4322882013750278,
  "cost_total": 0.9850273177368986
}
```
### 2308-10-1  (prep 40.8s)
```
{
  "n": 38,
  "median_cost": 0.01901826976677276,
  "worst_frames": [
    {
      "stem": "DSC_0036",
      "cost": 0.30229555903208594
    },
    {
      "stem": "DSC_0016",
      "cost": 0.28681375986765206
    },
    {
      "stem": "DSC_0029",
      "cost": 0.28547896699094305
    },
    {
      "stem": "DSC_0035",
      "cost": 0.21291126455797116
    },
    {
      "stem": "DSC_0008",
      "cost": 0.18143405381429334
    }
  ],
  "base_cost_total": 2.2170493847140555,
  "cost_total": 2.5142268016519513
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2308-10-1 | DSC_0036 | 0.3023 | 0.2371 | 0.0130 | False | 0.2657 | 0.0456 | 0.0456 | 0.0000 | True | 0.0240 | 0.2567 | [-0.02152, 0.26572, 0.0, 0.00524] | [0.01001, 0.01647, 0.02402, 0.00225] | False | False |
| 2308-10-1 | DSC_0016 | 0.2868 | 0.2868 | 0.0000 | True | 0.3226 | 0.0601 | 0.0601 | 0.0000 | True | 0.0240 | 0.2267 | [0.0, 0.3226, 0.0, 0.00299] | [0.01752, 0.02395, 0.02252, 0.00599] | False | False |
| 2308-10-1 | DSC_0029 | 0.2855 | 0.2743 | 0.0022 | False | 0.3114 | 0.0610 | 0.0276 | 0.0067 | False | 0.0172 | 0.2245 | [0.0005, 0.31138, -0.004, 0.0] | [-0.001, 0.01722, 0.01451, -0.00674] | False | False |
| 2308-10-1 | DSC_0035 | 0.2129 | 0.2129 | 0.0000 | True | 0.2305 | 0.0525 | 0.0525 | 0.0000 | True | 0.0225 | 0.1604 | [0.0, 0.23054, 0.0, 0.01048] | [0.02152, 0.02246, 0.00551, 0.01123] | False | False |
| 2308-10-1 | DSC_0008 | 0.1814 | 0.1130 | 0.0137 | False | 0.1302 | 0.1074 | 0.0418 | 0.0131 | False | 0.0225 | 0.0740 | [0.0, 0.13024, -0.01401, -0.00374] | [0.02252, 0.02096, -0.01552, 0.00524] | False | False |
| 2308-10-1 | DSC_0037 | 0.1733 | 0.1733 | 0.0000 | True | 0.1924 | 0.0628 | 0.0403 | 0.0045 | False | 0.0315 | 0.1105 | [0.0, 0.19237, -0.0, 0.00449] | [-0.003, 0.01497, 0.03153, -0.00225] | False | False |
| 2308-10-1 | DSC_0041 | 0.1660 | 0.1427 | 0.0047 | False | 0.1594 | 0.0550 | 0.0519 | 0.0006 | True | 0.0225 | 0.1110 | [0.0, 0.15943, -0.00651, 0.00299] | [0.02152, 0.02246, 0.01602, -0.00075] | False | False |
| 2308-10-1 | DSC_0014 | 0.1571 | 0.1571 | 0.0000 | True | 0.1722 | 0.0388 | 0.0388 | 0.0000 | True | 0.0232 | 0.1183 | [0.001, 0.17216, 0.0, 0.00524] | [0.01502, 0.0232, 0.0005, 0.00599] | False | False |
| 2308-10-1 | DSC_0038 | 0.1437 | 0.1437 | 0.0000 | True | 0.1602 | 0.0616 | 0.0616 | 0.0000 | True | 0.0307 | 0.0820 | [0.0, 0.16018, 0.0, 0.00374] | [0.01251, 0.03069, 0.02302, 0.00524] | False | False |
| 2308-10-1 | DSC_0015 | 0.0981 | 0.0981 | 0.0000 | True | 0.1036 | 0.0471 | 0.0471 | 0.0000 | True | 0.0245 | 0.0509 | [0.1036, 0.00225, 0.0, 0.00749] | [0.01502, 0.0015, 0.02452, 0.01347] | False | False |
| 2306-07-1 | DSC_0022 | 0.0636 | 0.0013 | 0.0125 | False | 0.0120 | 0.0370 | 0.0370 | 0.0000 | True | 0.0195 | 0.0266 | [-0.01201, -0.00225, -0.0, 0.0015] | [0.00501, 0.01946, 0.01752, 0.00075] | False | False |
| 2306-07-1 | DSC_0011 | 0.0635 | 0.0011 | 0.0125 | False | 0.0082 | 0.0473 | 0.0473 | 0.0000 | True | 0.0230 | 0.0163 | [-0.00601, -0.00823, 0.0005, 0.00075] | [0.01552, 0.01497, 0.02302, 0.0015] | False | False |
| 2306-07-1 | DSC_0001 | 0.0614 | 0.0000 | 0.0123 | False | 0.0070 | 0.0431 | 0.0191 | 0.0048 | False | 0.0217 | 0.0183 | [-0.00701, -0.00524, -0.001, -0.00075] | [-0.001, 0.02171, -0.0, -0.00449] | False | False |
| 2306-07-1 | DSC_0008 | 0.0605 | 0.0000 | 0.0121 | False | 0.0067 | 0.0647 | 0.0490 | 0.0031 | False | 0.0255 | -0.0042 | [-0.0035, -0.00674, -0.0005, -0.00299] | [0.02553, 0.01497, 0.01652, -0.00374] | False | False |
| 2308-10-1 | DSC_0002 | 0.0580 | 0.0059 | 0.0104 | False | 0.0120 | 0.0799 | 0.0610 | 0.0038 | False | 0.0299 | -0.0219 | [-0.01201, 0.00674, -0.0, 0.0] | [0.02102, 0.02994, 0.02002, -0.00449] | False | False |
