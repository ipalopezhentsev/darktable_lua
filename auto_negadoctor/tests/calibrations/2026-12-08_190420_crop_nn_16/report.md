# Calibration session — crop_nn

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 08Dec2026, step 3 (crop) on chain_06Dec2026
- created: 2026-12-08T17:25:09
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: crop objective of the NN crop vs your hand-drawn crop: over-trim + W*under-trim (frame-area fractions; the crop kind's soft containment), vs the base preset's own crop (its model); with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=200, ensemble=5, ch=32, q=0.833, base=chain_06Dec2026)
- base preset: chain_06Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_bw_06Dec2026 · inversion: nn_direct_06Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/crop/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 5950.62s (prep 574.08s)
- objective: 5.8340 (analytical base) -> 4.8024 (this session)

## NN crop — train + leave-one-roll-out CV

- base preset: `chain_06Dec2026` (its vignette + film base feed the profiles; its OWN crop is the baseline — its crop model where it names one (CROP_NN_MODEL, B&W: CROP_NN_MODEL_BW), else no crop)
- decision: margin = the 0.833-quantile of each edge's predicted distribution (containment weight W = 5 → W/(1+W)); wide-rebate check ON (crop_nn.wide_rebate: a solid base-coloured band past the holder, kept when the NN gives it ≥ 0.05 probability); roll guard: an edge cut > 0.1 deeper than the roll's median takes the median
- network: 32 channels, dilations [1, 2, 4, 8, 16, 32, 1], GroupNorm 4, dropout 0.1, ensemble 5; inputs 83 channels x up to 900 bins
- training: 200 epochs, batch 64 edges, AdamW lr 0.002 wd 0.001, target sigma 2.0 bins, 2 film-base jitter view(s), device cuda
- scoring: the crop kind's metric (export px; over-trim + W·under-trim, frame-area fractions) vs the baseline (the base preset's own crop)

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline objective | NN objective | Δ | over-trim (NN / baseline) | under-trim (NN / baseline) | violations (NN / baseline) | median edge error (NN / baseline) |
|---|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.3316 † | 0.3563 | +0.0247 | 0.1560 / 0.3186 | 0.0401 / 0.0026 | 12 / 1 | 0.10% / 0.25% |
| 2404-06-1 | 37 | 0.3739 | 0.3432 | -0.0307 | 0.3116 / 0.3651 | 0.0063 / 0.0017 | 2 / 1 | 0.20% / 0.30% |
| 2406-07-1 | 37 | 0.3963 | 0.3615 | -0.0348 | 0.3571 / 0.3930 | 0.0009 / 0.0007 | 0 / 0 | 0.25% / 0.30% |
| 2410-1 | 39 | 2.4319 | 2.5854 | +0.1535 | 0.6342 / 0.7829 | 0.3902 / 0.3298 | 35 / 33 | 0.33% / 0.45% |
| 2506-1 | 38 | 0.7033 | 0.2421 | -0.4612 | 0.2174 / 0.6963 | 0.0049 / 0.0014 | 2 / 1 | 0.15% / 0.45% |
| 2510-11-1 | 38 | 0.5007 | 0.3561 | -0.1445 | 0.2456 / 0.5007 | 0.0221 / 0.0000 | 2 / 0 | 0.15% / 0.35% |
| 2511-12-1 | 37 | 0.5708 | 0.2814 | -0.2894 | 0.2767 / 0.5708 | 0.0009 / 0.0000 | 1 / 0 | 0.20% / 0.40% |
| 2512-2601-1 | 37 | 0.5257 | 0.2765 | -0.2492 | 0.2589 / 0.5257 | 0.0035 / 0.0000 | 1 / 0 | 0.15% / 0.37% |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-05_212353_crop_nn_12` (live in-sample 0.2454)

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2506-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest 2637006d0b1fa0c6 -> 51a171e3260ed30d)
- 2510-11-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest ce31978403b1b32a -> a645183e0e11403b)
- 2511-12-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest c31b980d2c4ffedf -> c8246aa2ce918cfc)
- 2512-2601-1: 2026-12-05_212353_crop_nn_12: its ground truth changed since that session (digest ab84e0c940be1614 -> 8725633621d2ab36)

**Verdict:ADOPT** — NN better on 6/8 held-out rolls (needs 6); total held-out objective 4.8024 vs baseline 5.8340 (-18%).

Held-out objective at other decision quantiles (diagnostic; not used to pick anything):

| quantile | objective | over-trim | under-trim | violations |
|---|---|---|---|---|
| 0.500 | 6.0436 | 0.9184 | 1.0250 | 186 |
| 0.700 | 4.7241 | 1.6374 | 0.6173 | 96 |
| 0.800 | 4.6921 | 2.1891 | 0.5006 | 65 |
| 0.833 (used) | 4.8024 | 2.4575 | 0.4690 | 55 |
| 0.900 | 5.1959 | 3.1292 | 0.4133 | 48 |
| 0.950 | 5.8475 | 3.9844 | 0.3726 | 39 |

### Edge errors (|crop line − your line|, fraction of the edge's dimension)

(The baseline row here is the base model's LIVE score — in-sample on the † rolls.)

| | median | p90 | max | edges > 0.5% |
|---|---|---|---|---|
| baseline | 0.35% | 0.60% | 3.95% | 237 |
| NN | 0.20% | 0.40% | 3.70% | 87 |

Wide-rebate check (a deliberately scanned rebate band) on: 2511-12-1/DSC_0002

### Model

Written to this session's `model/` folder, and `fitted_stage.json` = the base preset's crop stage with `CROP_NN_MODEL` pointing at it. To USE it: calibration manager → Results → *Adopt as stage preset…* (copies the model to `presets/stages/crop/<name>/` and writes `presets/stages/crop/<name>.json`), then pick a preset that uses that crop stage.


## Aggregate (all rolls)

- n: 302
- objective: 4.8024
- base_objective: 5.8340
- total_overtrim_area: 2.4575
- total_undertrim_area: 0.4690
- base_total_overtrim_area: 4.1530
- base_total_undertrim_area: 0.3362
- containment_violations: 55
- base_containment_violations: 36
- frames_improved: 222
- frames_worse: 79
- median_edge_err: 0.0020
- p90_edge_err: 0.0040
- max_edge_err: 0.0370
- base_median_edge_err: 0.0035
- base_p90_edge_err: 0.0060
- base_max_edge_err: 0.0395
- edges_over_half_pct: 87
- base_edges_over_half_pct: 237
- containment_weight: 5.0000
- base_objective_insample: 5.7478
- base_heldout_rolls: ['2305-1']
- scored: out-of-fold (held-out)
- quantile: 0.8333
- verdict: ADOPT

## Per-roll

### 2305-1  (prep 43.59s)
```
{
  "n": 39,
  "median_cost": 0.006989774205343068,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "cost": 0.0264336192479905
    },
    {
      "stem": "DSC_0004",
      "cost": 0.022831589074104045
    },
    {
      "stem": "DSC_0001",
      "cost": 0.021748919578260896
    },
    {
      "stem": "DSC_0008",
      "cost": 0.02132072191952431
    },
    {
      "stem": "DSC_0007",
      "cost": 0.02130835925746106
    }
  ],
  "base_cost_total": 0.2453527629425833,
  "cost_total": 0.35627880874886864
}
```
### 2404-06-1  (prep 44.91s)
```
{
  "n": 37,
  "median_cost": 0.0076390012767258274,
  "worst_frames": [
    {
      "stem": "DSC_0012",
      "cost": 0.02351153548758339
    },
    {
      "stem": "DSC_0013",
      "cost": 0.022216827606049164
    },
    {
      "stem": "DSC_0011",
      "cost": 0.021376166585747425
    },
    {
      "stem": "DSC_0022",
      "cost": 0.01783520046993101
    },
    {
      "stem": "DSC_0018",
      "cost": 0.015242787697877519
    }
  ],
  "base_cost_total": 0.3738532694371018,
  "cost_total": 0.34318113023202845
}
```
### 2406-07-1  (prep 47.14s)
```
{
  "n": 37,
  "median_cost": 0.009162605719491948,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.03594275413137689
    },
    {
      "stem": "DSC_0034",
      "cost": 0.016108548668428906
    },
    {
      "stem": "DSC_0025",
      "cost": 0.015950081818345292
    },
    {
      "stem": "DSC_0023",
      "cost": 0.014206197215179251
    },
    {
      "stem": "DSC_0016",
      "cost": 0.012427847008685333
    }
  ],
  "base_cost_total": 0.3963091085097073,
  "cost_total": 0.3614816163468858
}
```
### 2410-1  (prep 50.22s)
```
{
  "n": 39,
  "median_cost": 0.05792881204557851,
  "worst_frames": [
    {
      "stem": "DSC_0035",
      "cost": 0.20057707408006809
    },
    {
      "stem": "DSC_0028",
      "cost": 0.17361373349397302
    },
    {
      "stem": "DSC_0037",
      "cost": 0.16483212254170337
    },
    {
      "stem": "DSC_0004",
      "cost": 0.15395372917828007
    },
    {
      "stem": "DSC_0005",
      "cost": 0.15342737947528368
    }
  ],
  "base_cost_total": 2.4318727410044776,
  "cost_total": 2.5853851606097114
}
```
### 2506-1  (prep 51.92s)
```
{
  "n": 38,
  "median_cost": 0.005703308098517679,
  "worst_frames": [
    {
      "stem": "DSC_0003",
      "cost": 0.01564438690187193
    },
    {
      "stem": "DSC_0011",
      "cost": 0.014627276977576379
    },
    {
      "stem": "DSC_0020",
      "cost": 0.010218676760592928
    },
    {
      "stem": "DSC_0023",
      "cost": 0.009206811602021183
    },
    {
      "stem": "DSC_0012",
      "cost": 0.008799967632302962
    }
  ],
  "base_cost_total": 0.703260521000042,
  "cost_total": 0.2420579261896627
}
```
### 2510-11-1  (prep 54.32s)
```
{
  "n": 38,
  "median_cost": 0.006889374404344464,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "cost": 0.10176269083454713
    },
    {
      "stem": "DSC_0025",
      "cost": 0.014672606738475001
    },
    {
      "stem": "DSC_0036",
      "cost": 0.010894876912840985
    },
    {
      "stem": "DSC_0012",
      "cost": 0.01044682406957856
    },
    {
      "stem": "DSC_0031",
      "cost": 0.008782734830639021
    }
  ],
  "base_cost_total": 0.5006563449677223,
  "cost_total": 0.35611547175918434
}
```
### 2511-12-1  (prep 54.84s)
```
{
  "n": 37,
  "median_cost": 0.00784167400933868,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "cost": 0.01418933903963844
    },
    {
      "stem": "DSC_0012",
      "cost": 0.010912484340628054
    },
    {
      "stem": "DSC_0002",
      "cost": 0.010122397846948746
    },
    {
      "stem": "DSC_0011",
      "cost": 0.009995024965084845
    },
    {
      "stem": "DSC_0029",
      "cost": 0.009753391115666565
    }
  ],
  "base_cost_total": 0.570763503023982,
  "cost_total": 0.2813835542128955
}
```
### 2512-2601-1  (prep 58.11s)
```
{
  "n": 37,
  "median_cost": 0.007127636618654583,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "cost": 0.016441216665767564
    },
    {
      "stem": "DSC_0006",
      "cost": 0.014478550406694119
    },
    {
      "stem": "DSC_0026",
      "cost": 0.012664985344626064
    },
    {
      "stem": "DSC_0034",
      "cost": 0.010674596752441064
    },
    {
      "stem": "DSC_0033",
      "cost": 0.009231911552270834
    }
  ],
  "base_cost_total": 0.5256967296637955,
  "cost_total": 0.27649093704482924
}
```

## Worst frames (find where to look)

| roll | stem | cost | overtrim_area | undertrim_area | contained | max_edge_err | base_cost | base_overtrim_area | base_undertrim_area | base_contained | base_max_edge_err | delta | edge_errs | base_edge_errs | wide_guard | wide_rejected | deep_guard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0035 | 0.2006 | 0.0333 | 0.0335 | False | 0.0370 | 0.1892 | 0.0372 | 0.0304 | False | 0.0395 | 0.0114 | [0.03704, 0.0015, -0.03654, -0.00225] | [0.03954, 0.00374, -0.03453, -0.00075] | False | False | False |
| 2410-1 | DSC_0028 | 0.1736 | 0.0370 | 0.0273 | False | 0.0365 | 0.1668 | 0.0389 | 0.0256 | False | 0.0380 | 0.0069 | [-0.03153, 0.00374, 0.03654, 0.00225] | [-0.02953, 0.00449, 0.03804, 0.00225] | False | False | False |
| 2410-1 | DSC_0037 | 0.1648 | 0.0324 | 0.0265 | False | 0.0320 | 0.1591 | 0.0358 | 0.0247 | False | 0.0330 | 0.0057 | [-0.03053, 0.00299, 0.03203, 0.00225] | [-0.02853, 0.00449, 0.03303, 0.00374] | False | False | False |
| 2410-1 | DSC_0004 | 0.1540 | 0.0302 | 0.0247 | False | 0.0310 | 0.1449 | 0.0347 | 0.0220 | False | 0.0325 | 0.0090 | [-0.02853, 0.0015, 0.03103, 0.00225] | [-0.02553, 0.00449, 0.03253, 0.00299] | False | False | False |
| 2410-1 | DSC_0005 | 0.1534 | 0.0296 | 0.0248 | False | 0.0310 | 0.1496 | 0.0349 | 0.0229 | False | 0.0335 | 0.0038 | [-0.02853, 0.00299, 0.03103, 0.0] | [-0.02653, 0.00599, 0.03353, 0.00075] | False | False | False |
| 2410-1 | DSC_0018 | 0.1473 | 0.0303 | 0.0234 | False | 0.0305 | 0.1423 | 0.0320 | 0.0220 | False | 0.0310 | 0.0050 | [-0.02703, 0.00225, 0.03053, 0.00225] | [-0.02553, 0.00299, 0.03103, 0.00299] | False | False | False |
| 2410-1 | DSC_0038 | 0.1450 | 0.0276 | 0.0235 | False | 0.0280 | 0.1376 | 0.0315 | 0.0212 | False | 0.0295 | 0.0074 | [-0.02703, 0.0015, 0.02803, 0.00225] | [-0.02452, 0.00299, 0.02953, 0.00374] | False | False | False |
| 2510-11-1 | DSC_0040 | 0.1018 | 0.0078 | 0.0188 | False | 0.0200 | 0.0153 | 0.0153 | 0.0000 | True | 0.0067 | 0.0865 | [0.001, 0.00449, -0.02002, 0.00299] | [0.0025, 0.00225, 0.00501, 0.00674] | False | False | False |
| 2410-1 | DSC_0011 | 0.1011 | 0.0208 | 0.0161 | False | 0.0210 | 0.0966 | 0.0230 | 0.0147 | False | 0.0220 | 0.0045 | [-0.01852, 0.00075, 0.02102, 0.00225] | [-0.01702, 0.00225, 0.02202, 0.00225] | False | False | False |
| 2410-1 | DSC_0030 | 0.0969 | 0.0211 | 0.0152 | False | 0.0190 | 0.0885 | 0.0237 | 0.0130 | False | 0.0190 | 0.0085 | [-0.01752, 0.00225, 0.01902, 0.00299] | [-0.01502, 0.00524, 0.01902, 0.00299] | False | False | False |
| 2410-1 | DSC_0013 | 0.0903 | 0.0231 | 0.0134 | False | 0.0190 | 0.0834 | 0.0227 | 0.0121 | False | 0.0185 | 0.0069 | [-0.01552, 0.00449, 0.01902, 0.00299] | [-0.01401, 0.00599, 0.01852, 0.0015] | False | False | False |
| 2410-1 | DSC_0027 | 0.0825 | 0.0150 | 0.0135 | False | 0.0165 | 0.0801 | 0.0217 | 0.0117 | False | 0.0190 | 0.0024 | [-0.01552, 0.00075, 0.01652, 0.0] | [-0.01351, 0.00374, 0.01902, 0.00225] | False | False | False |
| 2410-1 | DSC_0024 | 0.0762 | 0.0176 | 0.0117 | False | 0.0165 | 0.0731 | 0.0234 | 0.0099 | False | 0.0195 | 0.0031 | [-0.01351, 0.00299, 0.01652, 0.00075] | [-0.01151, 0.00449, 0.01952, 0.00299] | False | False | False |
| 2410-1 | DSC_0006 | 0.0726 | 0.0161 | 0.0113 | False | 0.0140 | 0.0690 | 0.0191 | 0.0100 | False | 0.0160 | 0.0036 | [0.01401, 0.00299, -0.01301, 0.0015] | [0.01602, 0.00299, -0.01151, 0.00299] | False | False | False |
| 2410-1 | DSC_0017 | 0.0710 | 0.0191 | 0.0104 | False | 0.0160 | 0.0634 | 0.0202 | 0.0086 | False | 0.0165 | 0.0076 | [-0.01201, 0.00299, 0.01602, 0.00299] | [-0.01001, 0.00374, 0.01652, 0.00299] | False | False | False |
