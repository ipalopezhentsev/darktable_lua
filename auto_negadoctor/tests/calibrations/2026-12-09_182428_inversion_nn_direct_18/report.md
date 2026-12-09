# Calibration session — inversion_nn_direct

- comment: Spatial inputs (user's idea, 2026-12-09: the worst held-out frames come in scene clusters — backlit portraits, fog, people before sunlit foliage — all printed 29-41/255 too dark): the linear model + 6 rotation-free spatial inputs (centre vs frame, outer band, radius of the brightest / darkest tenth); seed 1 (seed-noise check; compare with the plain linear seed-1 run). Verdict only.
- created: 2026-12-09T18:10:01
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_09Dec2026)
- base preset: chain_09Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_09Dec2026)
- wall time: 866.82s (prep 3.26s)
- objective: 0.0259 (baseline: the base preset's own result) -> 0.0340 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 75 features (incl. the 6 spatial ones) x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0321 † | 0.0446 | 0.0324 | +0.0004 | 10/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0355 † | 0.0440 | 0.0320 | -0.0035 | 4/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0323 † | 0.0354 | 0.0290 | -0.0033 | 11/37 | 0 / 0 |
| 2410-1 | 39 | 0.0668 † | 0.0842 | 0.0622 | -0.0045 | 10/39 | 0 / 0 |
| 2506-1 | 38 | 0.0287 † | 0.0343 | 0.0296 | +0.0009 | 8/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0286 † | 0.0513 | 0.0304 | +0.0019 | 5/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0279 † | 0.0371 | 0.0333 | +0.0054 | 14/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0387 † | 0.0661 | 0.0389 | +0.0002 | 8/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0261)
- 2404-06-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0312)
- 2406-07-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0253)
- 2410-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0478)
- 2506-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0146)
- 2510-11-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0218)
- 2511-12-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0225)
- 2512-2601-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0359)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 3/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ -0.0003.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3426 | 0.3365 |
| wb_high | 0.0250 | 0.0315 |
| D_max | 0.0071 | 0.0165 |
| offset | 0.0026 | 0.0037 |
| black | 0.0385 | 0.0535 |
| exposure | 0.0491 | 0.0593 |
| gamma | 0.2488 | 0.2330 |
| soft_clip | 0.0083 | 0.0079 |

### Black & white rolls — the B&W look (`prior_bw`)

146 GT frames over 4 B&W roll(s) (1905-1, 2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 0.0366 † | 0.0366 | +0.0000 | 18/37 | 0 / 0 |
| 2209-3 | 37 | 0.0232 † | 0.0232 | +0.0000 | 21/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0145 † | 0.0145 | +0.0000 | 16/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0179 † | 0.0179 | +0.0000 | 16/38 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 1905-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0391)
- 2209-3: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0246)
- 2306-07-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0154)
- 2308-10-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0202)

**B&W verdict: DO NOT ADOPT** — the B&W prior beats the baseline B&W inversion on 0/4 held-out B&W rolls (needs 3), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 4 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.88, soft_clip 0.750, tone 0.2365 / 1.0348 — NOT written: B&W rolls keep their current inversion.


## Aggregate (all rolls)

- median_total: 0.0340
- median_base_total: 0.0259
- median_delta: 0.0060
- frames_improved: 70
- median_luma: 0.0307
- median_color: 0.0108
- median_hi999: 0.0098
- max_clip: 0.0042
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 302
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 0.16s)
```
{
  "n": 39,
  "median_total": 0.03243529650100755,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.10623197276000736
    },
    {
      "stem": "DSC_0018",
      "total": 0.10330797616487324
    },
    {
      "stem": "DSC_0007",
      "total": 0.08404159572090898
    },
    {
      "stem": "DSC_0003",
      "total": 0.07428959639430753
    },
    {
      "stem": "DSC_0002",
      "total": 0.05938369198246838
    }
  ],
  "median_base_total": 0.026111246436181696,
  "frames_improved": 10
}
```
### 2404-06-1  (prep 0.15s)
```
{
  "n": 37,
  "median_total": 0.03204217244334218,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.1415294103785457
    },
    {
      "stem": "DSC_0033",
      "total": 0.12701436641003327
    },
    {
      "stem": "DSC_0015",
      "total": 0.11734470533473884
    },
    {
      "stem": "DSC_0034",
      "total": 0.09447138846618887
    },
    {
      "stem": "DSC_0035",
      "total": 0.09354794392383953
    }
  ],
  "median_base_total": 0.031153505992045392,
  "frames_improved": 4
}
```
### 2406-07-1  (prep 0.17s)
```
{
  "n": 37,
  "median_total": 0.029036003921615382,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.1452314704390945
    },
    {
      "stem": "DSC_0012",
      "total": 0.12207545807039051
    },
    {
      "stem": "DSC_0011",
      "total": 0.08962209847031198
    },
    {
      "stem": "DSC_0018",
      "total": 0.08561288486912938
    },
    {
      "stem": "DSC_0003",
      "total": 0.08059168029772111
    }
  ],
  "median_base_total": 0.02533880842051585,
  "frames_improved": 11
}
```
### 2410-1  (prep 0.19s)
```
{
  "n": 39,
  "median_total": 0.062237142399482116,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.1893971421064864
    },
    {
      "stem": "DSC_0034",
      "total": 0.15715602040837687
    },
    {
      "stem": "DSC_0005",
      "total": 0.15689433661790705
    },
    {
      "stem": "DSC_0004",
      "total": 0.15220622437404652
    },
    {
      "stem": "DSC_0013",
      "total": 0.13418566032588172
    }
  ],
  "median_base_total": 0.047758949041889896,
  "frames_improved": 10
}
```
### 2506-1  (prep 0.19s)
```
{
  "n": 38,
  "median_total": 0.029593347115281936,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.12295413826617595
    },
    {
      "stem": "DSC_0017",
      "total": 0.12011680632742709
    },
    {
      "stem": "DSC_0008",
      "total": 0.11375526730068437
    },
    {
      "stem": "DSC_0024",
      "total": 0.09395986184719629
    },
    {
      "stem": "DSC_0013",
      "total": 0.08861918125190409
    }
  ],
  "median_base_total": 0.014570584597919167,
  "frames_improved": 8
}
```
### 2510-11-1  (prep 0.21s)
```
{
  "n": 38,
  "median_total": 0.030426039308461203,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.08644196965423541
    },
    {
      "stem": "DSC_0005",
      "total": 0.07913605785889376
    },
    {
      "stem": "DSC_0004",
      "total": 0.07733084891967452
    },
    {
      "stem": "DSC_0019",
      "total": 0.07388678293131395
    },
    {
      "stem": "DSC_0026",
      "total": 0.06011718355281533
    }
  ],
  "median_base_total": 0.02175345647225965,
  "frames_improved": 5
}
```
### 2511-12-1  (prep 0.21s)
```
{
  "n": 37,
  "median_total": 0.033313109920725316,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "total": 0.0795590707065243
    },
    {
      "stem": "DSC_0030",
      "total": 0.07020267548972159
    },
    {
      "stem": "DSC_0015",
      "total": 0.0673291112692598
    },
    {
      "stem": "DSC_0003",
      "total": 0.06459075185878559
    },
    {
      "stem": "DSC_0032",
      "total": 0.06109639005085362
    }
  ],
  "median_base_total": 0.02245942419401546,
  "frames_improved": 14
}
```
### 2512-2601-1  (prep 0.2s)
```
{
  "n": 37,
  "median_total": 0.03894848591389127,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.1510388016197779
    },
    {
      "stem": "DSC_0009",
      "total": 0.14347824968716383
    },
    {
      "stem": "DSC_0001",
      "total": 0.1276401470572088
    },
    {
      "stem": "DSC_0016",
      "total": 0.11785867882411731
    },
    {
      "stem": "DSC_0034",
      "total": 0.11231504827620736
    }
  ],
  "median_base_total": 0.03589811708083646,
  "frames_improved": 8
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.1894 | 0.1712 | 0.0343 | 0.0118 | 0.0000 | False | 0.1410 | 0.0000 | 0.0484 | 0.2946 |
| 2410-1 | DSC_0034 | 0.1572 | 0.1433 | 0.0285 | 0.0194 | 0.0000 | False | 0.1238 | 0.0000 | 0.0334 | 0.2194 |
| 2410-1 | DSC_0005 | 0.1569 | 0.1481 | 0.0170 | 0.0113 | 0.0000 | False | 0.1338 | 0.0000 | 0.0231 | 0.2313 |
| 2410-1 | DSC_0004 | 0.1522 | 0.1447 | 0.0144 | 0.0173 | 0.0000 | False | 0.1295 | 0.0000 | 0.0227 | 0.2243 |
| 2512-2601-1 | DSC_0008 | 0.1510 | 0.1518 | 0.0015 | 0.0001 | 0.0042 | False | 0.1495 | 0.0042 | 0.0016 | 0.2305 |
| 2406-07-1 | DSC_0013 | 0.1452 | 0.1499 | 0.0139 | 0.0021 | 0.0000 | False | 0.1374 | 0.0000 | 0.0079 | 0.1042 |
| 2512-2601-1 | DSC_0009 | 0.1435 | 0.1455 | 0.0060 | 0.0019 | 0.0000 | False | 0.1259 | 0.0000 | 0.0176 | 0.1938 |
| 2404-06-1 | DSC_0016 | 0.1415 | 0.1437 | 0.0096 | 0.0208 | 0.0000 | False | 0.1287 | 0.0000 | 0.0129 | 0.1406 |
| 2410-1 | DSC_0013 | 0.1342 | 0.1356 | 0.0043 | 0.0164 | 0.0000 | False | 0.1142 | 0.0000 | 0.0200 | 0.1256 |
| 2410-1 | DSC_0007 | 0.1306 | 0.1327 | 0.0037 | 0.0259 | 0.0000 | False | 0.0950 | 0.0000 | 0.0356 | 0.1882 |
| 2410-1 | DSC_0027 | 0.1280 | 0.1165 | 0.0251 | 0.0180 | 0.0000 | False | 0.1563 | 0.0000 | -0.0283 | 0.2464 |
| 2512-2601-1 | DSC_0001 | 0.1276 | 0.1227 | 0.0110 | 0.0318 | 0.0000 | False | 0.1111 | 0.0000 | 0.0166 | 0.1045 |
| 2404-06-1 | DSC_0033 | 0.1270 | 0.1364 | 0.0200 | 0.0045 | 0.0000 | False | 0.1326 | 0.0000 | -0.0055 | 0.0927 |
| 2506-1 | DSC_0029 | 0.1230 | 0.1435 | 0.0340 | 0.0809 | 0.0000 | False | 0.0960 | 0.0000 | 0.0270 | 0.1131 |
| 2406-07-1 | DSC_0012 | 0.1221 | 0.1300 | 0.0175 | 0.0033 | 0.0000 | False | 0.1133 | 0.0000 | 0.0088 | 0.0952 |
