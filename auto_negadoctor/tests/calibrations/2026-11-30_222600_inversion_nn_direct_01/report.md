# Calibration session — inversion_nn_direct

- comment: Direct NN inversion (the swept default regime: linear, anchored tone, gray-world wb, 5 members): leave-one-roll-out verdict vs the analytical inversion + the final model trained on all rolls.
- created: 2026-11-30T22:22:06
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs GT-render — the inversion metric + pixels; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=default_nn_crop_and_inversion)
- base preset: default_nn_crop_and_inversion (vignette: default · film_base: default · crop: nn_crop_30Nov2026 · inversion: calib_on_two)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 234.28s (prep 0.72s)
- objective: 0.0488 (analytical base) -> 0.0376 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `default_nn_crop_and_inversion` — its vignette / film base / crop feed the model; its ANALYTICAL inversion is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: inversion-kind metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | analytical | prior only | NN | Δ vs analytical | frames improved | over clip (NN / analytical) |
|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.0304 | 0.0367 | 0.0363 | +0.0059 | 14/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0511 | 0.0744 | 0.0384 | -0.0127 | 28/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0490 | 0.0449 | 0.0345 | -0.0145 | 24/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0609 | 0.0776 | 0.0516 | -0.0093 | 19/37 | 0 / 0 |

**Verdict: ADOPT** — NN better than the analytical inversion on 3/4 held-out rolls (needs 3), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ -0.0077.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | analytical | NN |
|---|---|---|
| wb_low | 0.4788 | 0.3630 |
| wb_high | 0.0653 | 0.0701 |
| D_max | 0.0000 | 0.0484 |
| offset | 0.0000 | 0.0017 |
| black | 0.0703 | 0.0881 |
| exposure | 0.1010 | 0.1338 |
| gamma | 0.2440 | 0.4469 |
| soft_clip | 0.0690 | 0.1049 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.04, highlights 0.11; D_max 1.913, offset +0.0191, gamma 4.68, soft_clip 0.681; tone (anchored) 0.2584 / 1.0211

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0376
- median_base_total: 0.0488
- median_delta: -0.0052
- frames_improved: 85
- median_luma: 0.0350
- median_color: 0.0222
- median_hi999: 0.0198
- max_clip: 0.0030
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 150
- scored: out-of-fold (held-out)
- verdict: ADOPT

## Per-roll

### 2506-1  (prep 0.16s)
```
{
  "n": 38,
  "median_total": 0.03634561117407596,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.12296872887597461
    },
    {
      "stem": "DSC_0024",
      "total": 0.11835351658417358
    },
    {
      "stem": "DSC_0008",
      "total": 0.07880328207536125
    },
    {
      "stem": "DSC_0013",
      "total": 0.07041587328989912
    },
    {
      "stem": "DSC_0012",
      "total": 0.06872608789901748
    }
  ],
  "median_base_total": 0.03044643635474472,
  "frames_improved": 14
}
```
### 2510-11-1  (prep 0.17s)
```
{
  "n": 38,
  "median_total": 0.03838304375761586,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.11675473033046739
    },
    {
      "stem": "DSC_0005",
      "total": 0.101236313033273
    },
    {
      "stem": "DSC_0007",
      "total": 0.09418640829662762
    },
    {
      "stem": "DSC_0019",
      "total": 0.08402529212014542
    },
    {
      "stem": "DSC_0004",
      "total": 0.07962122282411291
    }
  ],
  "median_base_total": 0.05110954504175984,
  "frames_improved": 28
}
```
### 2511-12-1  (prep 0.17s)
```
{
  "n": 37,
  "median_total": 0.034494284956195005,
  "worst_frames": [
    {
      "stem": "DSC_0015",
      "total": 0.0987198176794179
    },
    {
      "stem": "DSC_0025",
      "total": 0.0862378081715216
    },
    {
      "stem": "DSC_0017",
      "total": 0.08589543709580656
    },
    {
      "stem": "DSC_0030",
      "total": 0.0765567488445915
    },
    {
      "stem": "DSC_0036",
      "total": 0.07391258682288859
    }
  ],
  "median_base_total": 0.04902947788086689,
  "frames_improved": 24
}
```
### 2512-2601-1  (prep 0.2s)
```
{
  "n": 37,
  "median_total": 0.051602984159088254,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.18635214579110784
    },
    {
      "stem": "DSC_0009",
      "total": 0.1689719258810469
    },
    {
      "stem": "DSC_0015",
      "total": 0.14503538316857778
    },
    {
      "stem": "DSC_0013",
      "total": 0.13394222610240997
    },
    {
      "stem": "DSC_0037",
      "total": 0.12003127676007447
    }
  ],
  "median_base_total": 0.06087425796904101,
  "frames_improved": 19
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0008 | 0.1864 | 0.2038 | 0.0247 | 0.0248 | 0.0000 | False | 0.1512 | 0.0000 | 0.0351 | 0.2171 |
| 2512-2601-1 | DSC_0009 | 0.1690 | 0.1833 | 0.0221 | 0.0279 | 0.0001 | False | 0.1227 | 0.0001 | 0.0463 | 0.1896 |
| 2512-2601-1 | DSC_0015 | 0.1450 | 0.1344 | 0.0213 | 0.0684 | 0.0000 | False | 0.1106 | 0.0002 | 0.0344 | 0.1239 |
| 2512-2601-1 | DSC_0013 | 0.1339 | 0.1466 | 0.0228 | 0.0239 | 0.0000 | False | 0.1131 | 0.0001 | 0.0209 | 0.1512 |
| 2506-1 | DSC_0029 | 0.1230 | 0.1374 | 0.0446 | 0.0738 | 0.0000 | False | 0.1812 | 0.0024 | -0.0582 | 0.1160 |
| 2512-2601-1 | DSC_0037 | 0.1200 | 0.1328 | 0.0363 | 0.0292 | 0.0000 | False | 0.1169 | 0.0000 | 0.0031 | 0.1638 |
| 2506-1 | DSC_0024 | 0.1184 | 0.1126 | 0.0367 | 0.0058 | 0.0000 | False | 0.1036 | 0.0000 | 0.0148 | 0.0868 |
| 2510-11-1 | DSC_0010 | 0.1168 | 0.1331 | 0.0510 | 0.0212 | 0.0000 | False | 0.1589 | 0.0001 | -0.0421 | 0.0732 |
| 2512-2601-1 | DSC_0016 | 0.1152 | 0.1051 | 0.0218 | 0.0354 | 0.0000 | False | 0.0507 | 0.0000 | 0.0646 | 0.0900 |
| 2510-11-1 | DSC_0005 | 0.1012 | 0.1233 | 0.0555 | 0.0211 | 0.0000 | False | 0.0954 | 0.0000 | 0.0058 | 0.0552 |
| 2512-2601-1 | DSC_0014 | 0.1002 | 0.1118 | 0.0211 | 0.0246 | 0.0000 | False | 0.0975 | 0.0001 | 0.0027 | 0.1407 |
| 2511-12-1 | DSC_0015 | 0.0987 | 0.0938 | 0.0189 | 0.0115 | 0.0000 | False | 0.0899 | 0.0000 | 0.0088 | 0.0827 |
| 2512-2601-1 | DSC_0035 | 0.0954 | 0.1020 | 0.0407 | 0.0219 | 0.0000 | False | 0.1003 | 0.0000 | -0.0049 | 0.1283 |
| 2510-11-1 | DSC_0007 | 0.0942 | 0.1106 | 0.0415 | 0.0068 | 0.0000 | False | 0.0911 | 0.0000 | 0.0031 | 0.0280 |
| 2512-2601-1 | DSC_0034 | 0.0935 | 0.0994 | 0.0443 | 0.0184 | 0.0000 | False | 0.0723 | 0.0000 | 0.0212 | 0.1102 |
