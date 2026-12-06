# Calibration session — crop_nn

- comment: New ground-truth rolls: 1905-1 (B&W; crop + film base + look) and 2305-1 (colour; was film-base-only, now crop + film base + look too). Base: the active chain_05Dec2026. — retrain chain 05Dec2026b, step 4 (crop_bw) on chain_05Dec2026
- created: 2026-12-05T21:23:55
- git commit: 89b0c0a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_05Dec2026)
- base preset: chain_05Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026 · inversion: nn_direct_05Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 6859.52s (prep 346.07s)
- objective: 6.9438 (analytical base) -> 8.6043 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check off; roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins; MONO (reads frames in grey — crops B&W too)
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop); a MONO model's verdict is judged on the B&W rolls (1905-1, 2209-3, 2306-07-1, 2308-10-1) — it is adopted as their crop

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 1905-1 | 37 | 2.4109 | 1.9366 | -0.4743 | 1.9008 / 2.3157 | 0.0072 / 0.0190 | 1 / 3 | 1.05% / 1.29% |
| 2209-3 | 37 | 1.7246 | 1.5657 | -0.1589 | 0.3576 / 0.2801 | 0.2416 / 0.2889 | 32 / 32 | 0.20% / 0.15% |
| 2305-1 | 39 | 0.3275 | 0.4346 | +0.1070 | 0.3695 / 0.3167 | 0.0130 / 0.0022 | 7 / 1 | 0.30% / 0.25% |
| 2306-07-1 | 34 | 0.6118 † | 0.5783 | -0.0335 | 0.2491 / 0.2261 | 0.0658 / 0.0771 | 16 / 21 | 0.20% / 0.22% |
| 2308-10-1 | 38 | 0.2332 | 0.5622 | +0.3290 | 0.4140 / 0.2332 | 0.0296 / 0.0000 | 8 / 0 | 0.22% / 0.15% |
| 2506-1 | 38 | 0.4861 † | 0.4889 | +0.0028 | 0.1185 / 0.1169 | 0.0741 / 0.0738 | 18 / 19 | 0.07% / 0.07% |
| 2510-11-1 | 38 | 0.5264 † | 0.4038 | -0.1225 | 0.3652 / 0.3675 | 0.0077 / 0.0318 | 2 / 1 | 0.25% / 0.24% |
| 2511-12-1 | 37 | 0.3141 † | 2.2752 | +1.9611 | 0.2362 / 0.2421 | 0.4078 / 0.0144 | 5 / 5 | 0.15% / 0.15% |
| 2512-2601-1 | 37 | 0.3093 † | 0.3591 | +0.0498 | 0.3380 / 0.2859 | 0.0042 / 0.0047 | 2 / 2 | 0.20% / 0.15% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2306-07-1: from `2026-12-04_011649_crop_nn_08` (live in-sample 0.2168)
- 2506-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2665)
- 2510-11-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2557)
- 2511-12-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2503)
- 2512-2601-1: from `2026-12-05_011339_crop_nn_10` (live in-sample 0.2545)

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2308-10-1: 2026-12-04_011649_crop_nn_08: its ground truth changed since that session (digest f6ebccb0cafa6552 -> ca7cf7a13c7194b1)

Recorded before the roll guard (2026-12-04), so re-scored under today's roll decision from its recorded margins: 2306-07-1 0.6118 → 0.6118 (0 edge(s) guarded)

**Verdict:ADOPT** — NN better on 3/4 held-out B&W rolls (needs 3); total held-out objective 4.6427 vs baseline 4.9804 (-7%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 11.7385 | 1.8935 | 1.9690 | 208 |
| 0.700 | 9.6282 | 3.1782 | 1.2900 | 136 |
| 0.800 | 8.7127 | 3.9879 | 0.9450 | 104 |
| 0.833 (used) | 8.6043 | 4.3490 | 0.8511 | 91 |
| 0.900 | 8.6087 | 5.1941 | 0.6829 | 60 |
| 0.950 | 9.1115 | 6.3075 | 0.5608 | 46 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.22% | 0.68% | 10.40% | 168 |
| NN | 0.22% | 0.75% | 42.09% | 243 |

Roll guard (an edge cut far deeper than the roll's median) on: 1905-1/Dslr0085, 1905-1/Dslr0090, 1905-1/Dslr0097, 1905-1/Dslr0106, 1905-1/Dslr0117, 1905-1/Dslr0118, 2209-3/2209-3-0007, 2209-3/2209-3-0028

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 335
- objective: 8.6043
- base_objective: 6.9438
- total_overtrim_area: 4.3490
- total_undertrim_area: 0.8511
- base_total_overtrim_area: 4.3842
- base_total_undertrim_area: 0.5119
- containment_violations: 91
- base_containment_violations: 84
- frames_improved: 108
- frames_worse: 222
- median_edge_err: 0.0022
- p90_edge_err: 0.0075
- max_edge_err: 0.4209
- base_median_edge_err: 0.0022
- base_p90_edge_err: 0.0068
- base_max_edge_err: 0.1040
- edges_over_half_pct: 243
- base_edges_over_half_pct: 168
- containment_weight: 5.0000
- base_objective_insample: 5.9398
- base_heldout_rolls: ['2306-07-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 1905-1  (prep 33.1s)
```
{
  "n": 37,
  "median_cost": 0.05338871805937674,
  "worst_frames": [
    {
      "stem": "Dslr0083",
      "cost": 0.10222385559211906
    },
    {
      "stem": "Dslr0117",
      "cost": 0.07365261968555381
    },
    {
      "stem": "Dslr0086",
      "cost": 0.06715735196274118
    },
    {
      "stem": "Dslr0097",
      "cost": 0.06495155334975694
    },
    {
      "stem": "Dslr0108",
      "cost": 0.06454208699717681
    }
  ],
  "base_cost_total": 2.410905666145187,
  "cost_total": 1.9365593138048227
}
```
### 2209-3  (prep 34.17s)
```
{
  "n": 37,
  "median_cost": 0.03163492834151517,
  "worst_frames": [
    {
      "stem": "2209-3-0028",
      "cost": 0.11907903412394431
    },
    {
      "stem": "2209-3-0037",
      "cost": 0.10202043360725996
    },
    {
      "stem": "2209-3-0025",
      "cost": 0.10086134038229848
    },
    {
      "stem": "2209-3-0008",
      "cost": 0.0996149592706479
    },
    {
      "stem": "2209-3-0006",
      "cost": 0.09593762924601247
    }
  ],
  "base_cost_total": 1.7245527713342086,
  "cost_total": 1.5656933130735526
}
```
### 2305-1  (prep 37.26s)
```
{
  "n": 39,
  "median_cost": 0.011345552138965313,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 0.023264282246318175
    },
    {
      "stem": "DSC_0008",
      "cost": 0.018234551917186648
    },
    {
      "stem": "DSC_0039",
      "cost": 0.017352682023340706
    },
    {
      "stem": "DSC_0028",
      "cost": 0.016593689497881113
    },
    {
      "stem": "DSC_0004",
      "cost": 0.015393387399375423
    }
  ],
  "base_cost_total": 0.32751201800602997,
  "cost_total": 0.43455693717669763
}
```
### 2306-07-1  (prep 34.89s)
```
{
  "n": 34,
  "median_cost": 0.012873277469085852,
  "worst_frames": [
    {
      "stem": "DSC_0001",
      "cost": 0.04936073798349248
    },
    {
      "stem": "DSC_0034",
      "cost": 0.034068874263485045
    },
    {
      "stem": "DSC_0008",
      "cost": 0.03181886976797157
    },
    {
      "stem": "DSC_0005",
      "cost": 0.028927130723537912
    },
    {
      "stem": "DSC_0011",
      "cost": 0.02857910305515096
    }
  ],
  "base_cost_total": 0.21680175684666703,
  "cost_total": 0.5782788776800752
}
```
### 2308-10-1  (prep 38.85s)
```
{
  "n": 38,
  "median_cost": 0.01346406286526047,
  "worst_frames": [
    {
      "stem": "DSC_0020",
      "cost": 0.035997824171476865
    },
    {
      "stem": "DSC_0036",
      "cost": 0.032001312689935446
    },
    {
      "stem": "DSC_0021",
      "cost": 0.027285893678109244
    },
    {
      "stem": "DSC_0022",
      "cost": 0.024889410368452283
    },
    {
      "stem": "DSC_0041",
      "cost": 0.02270608932285579
    }
  ],
  "base_cost_total": 0.23317666468864073,
  "cost_total": 0.5621748245251239
}
```
### 2506-1  (prep 39.79s)
```
{
  "n": 38,
  "median_cost": 0.007581308853763943,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "cost": 0.10179528330725936
    },
    {
      "stem": "DSC_0003",
      "cost": 0.03539842237447028
    },
    {
      "stem": "DSC_0011",
      "cost": 0.027381048713384044
    },
    {
      "stem": "DSC_0009",
      "cost": 0.024133414851977727
    },
    {
      "stem": "DSC_0010",
      "cost": 0.023683114251976528
    }
  ],
  "base_cost_total": 0.26646931362500226,
  "cost_total": 0.48888783993574414
}
```
### 2510-11-1  (prep 42.1s)
```
{
  "n": 38,
  "median_cost": 0.01003998009986034,
  "worst_frames": [
    {
      "stem": "DSC_0039",
      "cost": 0.03313230895566225
    },
    {
      "stem": "DSC_0035",
      "cost": 0.018350686015356676
    },
    {
      "stem": "DSC_0030",
      "cost": 0.01633707060353767
    },
    {
      "stem": "DSC_0029",
      "cost": 0.014387890884896873
    },
    {
      "stem": "DSC_0012",
      "cost": 0.014178849508190825
    }
  ],
  "base_cost_total": 0.2556958155760551,
  "cost_total": 0.4038188637739536
}
```
### 2511-12-1  (prep 41.37s)
```
{
  "n": 37,
  "median_cost": 0.007100663537789286,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 1.9821543099986214
    },
    {
      "stem": "DSC_0011",
      "cost": 0.035604466742191296
    },
    {
      "stem": "DSC_0033",
      "cost": 0.014472181762600924
    },
    {
      "stem": "DSC_0013",
      "cost": 0.013245655835476194
    },
    {
      "stem": "DSC_0007",
      "cost": 0.01110916305527084
    }
  ],
  "base_cost_total": 0.25027085468702237,
  "cost_total": 2.275174875474277
}
```
### 2512-2601-1  (prep 43.71s)
```
{
  "n": 37,
  "median_cost": 0.00874489759220298,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "cost": 0.03499007990025954
    },
    {
      "stem": "DSC_0037",
      "cost": 0.019839824854794914
    },
    {
      "stem": "DSC_0026",
      "cost": 0.018432354510198822
    },
    {
      "stem": "DSC_0013",
      "cost": 0.015357797917678157
    },
    {
      "stem": "DSC_0008",
      "cost": 0.013562964161766557
    }
  ],
  "base_cost_total": 0.2544546792301283,
  "cost_total": 0.3591364568160975
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2511-12-1 | DSC_0002 | 1.9822 | 0.0083 | 0.3948 | False | 0.4209 | 0.0050 | 0.0050 | 0.0000 | True | 0.0022 | 1.9772 | [-0.42092, 0.00599, 0.0035, 0.00449] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0028 | 0.1191 | 0.0020 | 0.0234 | False | 0.0195 | 0.0243 | 0.0076 | 0.0033 | False | 0.0075 | 0.0948 | [-0.0005, -0.01946, -0.00701, 0.00225] | [0.0005, 0.00749, -0.004, 0.00075] | False | False | True |
| 1905-1 | Dslr0083 | 0.1022 | 0.1022 | 0.0000 | True | 0.0629 | 0.0696 | 0.0696 | 0.0000 | True | 0.0262 | 0.0326 | [0.02102, 0.06287, 0.01451, 0.00823] | [0.02202, 0.0262, 0.01502, 0.00898] | False | False | False |
| 2209-3 | 2209-3-0037 | 0.1020 | 0.0041 | 0.0196 | False | 0.0187 | 0.0214 | 0.0000 | 0.0043 | False | 0.0025 | 0.0807 | [0.0025, -0.01871, -0.004, 0.00225] | [-0.001, -0.00075, -0.0025, -0.00075] | False | False | False |
| 2506-1 | DSC_0019 | 0.1018 | 0.0023 | 0.0199 | False | 0.0210 | 0.0070 | 0.0070 | 0.0000 | True | 0.0022 | 0.0948 | [0.001, -0.02096, 0.0015, 0.0] | [0.0015, 0.00225, 0.0015, 0.00225] | False | False | False |
| 2209-3 | 2209-3-0025 | 0.1009 | 0.0951 | 0.0012 | False | 0.1061 | 0.0806 | 0.0806 | 0.0000 | True | 0.0891 | 0.0203 | [0.002, 0.00225, 0.10611, -0.0015] | [0.0035, 0.00075, 0.08909, -0.0] | False | False | False |
| 2209-3 | 2209-3-0008 | 0.0996 | 0.0106 | 0.0178 | False | 0.0180 | 0.0987 | 0.0030 | 0.0191 | False | 0.0210 | 0.0009 | [-0.0025, -0.01796, 0.001, 0.01123] | [0.0005, -0.02096, -0.001, 0.00299] | False | False | False |
| 2209-3 | 2209-3-0006 | 0.0959 | 0.0029 | 0.0186 | False | 0.0135 | 0.1166 | 0.0034 | 0.0226 | False | 0.0247 | -0.0207 | [-0.00601, -0.01347, 0.0035, -0.00225] | [-0.001, -0.0247, 0.004, -0.00075] | False | False | False |
| 2209-3 | 2209-3-0015 | 0.0913 | 0.0687 | 0.0045 | False | 0.0686 | 0.0472 | 0.0026 | 0.0089 | False | 0.0067 | 0.0441 | [0.06857, 0.01272, -0.0025, -0.00299] | [0.003, -0.0015, -0.002, -0.00674] | False | False | False |
| 2209-3 | 2209-3-0012 | 0.0882 | 0.0000 | 0.0176 | False | 0.0090 | 0.0205 | 0.0000 | 0.0041 | False | 0.0022 | 0.0677 | [-0.0015, -0.00898, -0.003, -0.00674] | [-0.001, -0.00225, -0.0015, 0.0] | False | False | False |
| 2209-3 | 2209-3-0024 | 0.0819 | 0.0000 | 0.0164 | False | 0.0075 | 0.0332 | 0.0008 | 0.0065 | False | 0.0037 | 0.0488 | [-0.0025, -0.00599, -0.00751, -0.00299] | [-0.003, -0.00075, 0.001, -0.00374] | False | False | False |
| 1905-1 | Dslr0117 | 0.0737 | 0.0379 | 0.0072 | False | 0.0210 | 0.0664 | 0.0378 | 0.0057 | False | 0.0180 | 0.0073 | [0.01251, 0.02096, 0.00601, -0.00749] | [0.01451, 0.01796, 0.00701, -0.00599] | False | False | True |
| 2209-3 | 2209-3-0021 | 0.0696 | 0.0417 | 0.0056 | False | 0.0485 | 0.0386 | 0.0094 | 0.0058 | False | 0.0110 | 0.0311 | [0.0005, -0.00374, 0.04855, -0.00299] | [0.0, -0.00674, 0.01101, 0.0] | False | False | False |
| 2209-3 | 2209-3-0007 | 0.0685 | 0.0182 | 0.0101 | False | 0.0190 | 0.0575 | 0.0167 | 0.0082 | False | 0.0195 | 0.0110 | [0.01902, 0.00225, -0.01101, -0.00075] | [0.01952, -0.00075, -0.00801, -0.00075] | False | False | True |
| 2209-3 | 2209-3-0005 | 0.0677 | 0.0000 | 0.0135 | False | 0.0135 | 0.0681 | 0.0064 | 0.0123 | False | 0.0142 | -0.0004 | [-0.0005, -0.01347, 0.0, -0.0015] | [0.0, -0.01422, 0.00751, -0.0] | False | False | False |
