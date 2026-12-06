# Calibration session — crop_nn

- comment: New ground-truth rolls: 1905-1 (B&W; crop + film base + look) and 2305-1 (colour; was film-base-only, now crop + film base + look too). Base: the active chain_05Dec2026. — retrain chain 05Dec2026b, step 3 (crop) on chain_05Dec2026
- created: 2026-12-05T20:42:48
- git commit: 89b0c0a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_05Dec2026)
- base preset: chain_05Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026 · inversion: nn_direct_05Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 2464.71s (prep 346.8s)
- objective: 1.9634 (analytical base) -> 1.8077 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured band past the holder, kept when the NN gives it ≥ 0.05 probability); roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop)

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.3275 | 0.3316 | +0.0041 | 0.3186 / 0.3167 | 0.0026 / 0.0022 | 1 / 1 | 0.25% / 0.25% |
| 2506-1 | 38 | 0.4861 † | 0.4927 | +0.0066 | 0.1140 / 0.1169 | 0.0757 / 0.0738 | 21 / 19 | 0.07% / 0.07% |
| 2510-11-1 | 38 | 0.5264 † | 0.3705 | -0.1559 | 0.3705 / 0.3675 | 0.0000 / 0.0318 | 0 / 1 | 0.22% / 0.24% |
| 2511-12-1 | 37 | 0.3141 † | 0.3001 | -0.0140 | 0.2398 / 0.2421 | 0.0121 / 0.0144 | 4 / 5 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.3093 † | 0.3128 | +0.0035 | 0.2965 / 0.2859 | 0.0033 / 0.0047 | 1 / 2 | 0.20% / 0.15% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2506-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2665)
- 2510-11-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2557)
- 2511-12-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2503)
- 2512-2601-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2545)

**Verdict:DO NOT ADOPT** — NN better on 2/5 held-out rolls (needs 4); total held-out objective 1.8077 vs baseline 1.9634 (-8%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 2.9069 | 0.4194 | 0.4975 | 104 |
| 0.700 | 1.9198 | 0.8517 | 0.2136 | 55 |
| 0.800 | 1.7755 | 1.1819 | 0.1187 | 29 |
| 0.833 (used) | 1.8077 | 1.3394 | 0.0937 | 27 |
| 0.900 | 2.0526 | 1.7444 | 0.0616 | 16 |
| 0.950 | 2.5006 | 2.2984 | 0.0404 | 9 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.15% | 0.27% | 0.67% | 12 |
| NN | 0.20% | 0.37% | 1.95% | 34 |

Wide-rebate check (a deliberately scanned rebate band) on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 189
- objective: 1.8077
- base_objective: 1.9634
- total_overtrim_area: 1.3394
- total_undertrim_area: 0.0937
- base_total_overtrim_area: 1.3291
- base_total_undertrim_area: 0.1269
- containment_violations: 27
- base_containment_violations: 28
- frames_improved: 53
- frames_worse: 97
- median_edge_err: 0.0020
- p90_edge_err: 0.0037
- max_edge_err: 0.0195
- base_median_edge_err: 0.0015
- base_p90_edge_err: 0.0027
- base_max_edge_err: 0.0067
- edges_over_half_pct: 34
- base_edges_over_half_pct: 12
- containment_weight: 5.0000
- base_objective_insample: 1.3544
- base_heldout_rolls: ['2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 37.29s)
```
{
  "n": 39,
  "median_cost": 0.009395248541955128,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.0203980177782573
    },
    {
      "stem": "DSC_0039",
      "cost": 0.015412867957778138
    },
    {
      "stem": "DSC_0042",
      "cost": 0.014633645621669574
    },
    {
      "stem": "DSC_0028",
      "cost": 0.013974303644962327
    },
    {
      "stem": "DSC_0037",
      "cost": 0.013756271241301181
    }
  ],
  "base_cost_total": 0.32751201800602997,
  "cost_total": 0.33162241582900265
}
```
### 2506-1  (prep 39.35s)
```
{
  "n": 38,
  "median_cost": 0.008154861448274622,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.09416527305748863
    },
    {
      "stem": "DSC_0003",
      "cost": 0.03933386979794166
    },
    {
      "stem": "DSC_0010",
      "cost": 0.027201602800405195
    },
    {
      "stem": "DSC_0020",
      "cost": 0.02487892083700467
    },
    {
      "stem": "DSC_0011",
      "cost": 0.02479987472502443
    }
  ],
  "base_cost_total": 0.26646931362500226,
  "cost_total": 0.49268879658101217
}
```
### 2510-11-1  (prep 41.28s)
```
{
  "n": 38,
  "median_cost": 0.009669100237962514,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "cost": 0.016932351513189836
    },
    {
      "stem": "DSC_0040",
      "cost": 0.016859674045302787
    },
    {
      "stem": "DSC_0030",
      "cost": 0.015869162575749402
    },
    {
      "stem": "DSC_0012",
      "cost": 0.01582308356260452
    },
    {
      "stem": "DSC_0029",
      "cost": 0.013680222138305971
    }
  ],
  "base_cost_total": 0.2556958155760551,
  "cost_total": 0.37050298801795806
}
```
### 2511-12-1  (prep 41.26s)
```
{
  "n": 37,
  "median_cost": 0.0068612774451097805,
  "worst_frames": [
    {
      "stem": "DSC_0011",
      "cost": 0.03863893833953714
    },
    {
      "stem": "DSC_0013",
      "cost": 0.01278074481667296
    },
    {
      "stem": "DSC_0032",
      "cost": 0.011360537183890478
    },
    {
      "stem": "DSC_0010",
      "cost": 0.011132389874904846
    },
    {
      "stem": "DSC_0024",
      "cost": 0.011109912307517098
    }
  ],
  "base_cost_total": 0.25027085468702237,
  "cost_total": 0.30008114401826974
}
```
### 2512-2601-1  (prep 45.11s)
```
{
  "n": 37,
  "median_cost": 0.008031234827642014,
  "worst_frames": [
    {
      "stem": "DSC_0037",
      "cost": 0.02149230068391745
    },
    {
      "stem": "DSC_0008",
      "cost": 0.014018509527491563
    },
    {
      "stem": "DSC_0024",
      "cost": 0.011815707923492355
    },
    {
      "stem": "DSC_0029",
      "cost": 0.011555717394040748
    },
    {
      "stem": "DSC_0026",
      "cost": 0.01145306983630337
    }
  ],
  "base_cost_total": 0.2544546792301283,
  "cost_total": 0.31283004561447675
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2506-1 | DSC_0019 | 0.0942 | 0.0016 | 0.0185 | False | 0.0195 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0871 | [0.0005, -0.01946, 0.0005, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0003 | 0.0393 | 0.0033 | 0.0072 | False | 0.0045 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0324 | [-0.0025, -0.00449, 0.0035, -0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2511-12-1 | DSC_0011 | 0.0386 | 0.0030 | 0.0071 | False | 0.0075 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0316 | [0.0025, -0.00749, 0.0, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0010 | 0.0272 | 0.0059 | 0.0043 | False | 0.0037 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0201 | [-0.0015, -0.00299, 0.0025, 0.00374] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0020 | 0.0249 | 0.0000 | 0.0050 | False | 0.0022 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0178 | [-0.001, -0.00225, -0.0005, -0.0015] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0011 | 0.0248 | 0.0143 | 0.0021 | False | 0.0145 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0177 | [0.01451, -0.00225, -0.0, 0.00075] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0005 | 0.0228 | 0.0028 | 0.0040 | False | 0.0030 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0158 | [-0.0005, -0.0015, 0.003, -0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0009 | 0.0215 | 0.0073 | 0.0028 | False | 0.0035 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0144 | [0.0035, -0.00299, 0.002, 0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2512-2601-1 | DSC_0037 | 0.0215 | 0.0075 | 0.0028 | False | 0.0037 | 0.0051 | 0.0051 | 0.0000 | True | 0.0015 | 0.0164 | [0.002, 0.00374, -0.003, 0.00225] | [0.001, 0.0015, 0.0015, 0.0015] | False | False | False |
| 2506-1 | DSC_0025 | 0.0208 | 0.0031 | 0.0035 | False | 0.0037 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0137 | [0.0, -0.00374, 0.001, 0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2305-1 | DSC_0008 | 0.0204 | 0.0096 | 0.0022 | False | 0.0050 | 0.0204 | 0.0096 | 0.0022 | False | 0.0050 | 0.0000 | [-0.0025, 0.00299, 0.00501, 0.00299] | [-0.0025, 0.00299, 0.00501, 0.00299] | False | False | False |
| 2506-1 | DSC_0037 | 0.0185 | 0.0043 | 0.0028 | False | 0.0030 | 0.0071 | 0.0071 | 0.0000 | True | 0.0022 | 0.0114 | [0.0, -0.00299, 0.0015, 0.00299] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0016 | 0.0169 | 0.0169 | 0.0000 | True | 0.0097 | 0.0066 | 0.0066 | 0.0000 | True | 0.0022 | 0.0103 | [0.0025, 0.00973, 0.002, 0.00374] | [0.001, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2510-11-1 | DSC_0040 | 0.0169 | 0.0169 | 0.0000 | True | 0.0085 | 0.0069 | 0.0069 | 0.0000 | True | 0.0022 | 0.0099 | [0.0015, 0.00823, 0.00851, -0.0] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2506-1 | DSC_0017 | 0.0159 | 0.0054 | 0.0021 | False | 0.0045 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0089 | [0.0045, 0.00075, 0.0005, -0.00225] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
