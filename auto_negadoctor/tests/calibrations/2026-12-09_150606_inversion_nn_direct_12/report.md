# Calibration session — inversion_nn_direct

- comment: Hidden-layer sweep (spec 09: re-test a hidden layer at ~8 rolls; now 8 colour look rolls, ~265 training frames per fold vs ~112 when hidden 32 overfit on 2026-11-30): hidden 16, otherwise the default regime; verdict only (no final fit). Yardstick = nn_direct_09Dec2026's recorded held-out scores.
- created: 2026-12-09T14:45:36
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=16, tone=anchored, wb_gray=1, base=chain_09Dec2026)
- base preset: chain_09Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_09Dec2026)
- wall time: 1230.54s (prep 287.49s)
- objective: 0.0259 (baseline: the base preset's own result) -> 0.0365 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [16], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0321 † | 0.0446 | 0.0328 | +0.0007 | 12/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0355 † | 0.0440 | 0.0381 | +0.0026 | 9/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0323 † | 0.0354 | 0.0258 | -0.0065 | 13/37 | 0 / 0 |
| 2410-1 | 39 | 0.0668 † | 0.0842 | 0.0743 | +0.0075 | 8/39 | 0 / 0 |
| 2506-1 | 38 | 0.0287 † | 0.0343 | 0.0296 | +0.0009 | 8/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0286 † | 0.0513 | 0.0331 | +0.0046 | 7/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0279 † | 0.0371 | 0.0345 | +0.0065 | 12/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0387 † | 0.0661 | 0.0417 | +0.0030 | 8/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0261)
- 2404-06-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0312)
- 2406-07-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0253)
- 2410-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0478)
- 2506-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0146)
- 2510-11-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0218)
- 2511-12-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0225)
- 2512-2601-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0359)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 1/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0024.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3426 | 0.3358 |
| wb_high | 0.0250 | 0.0386 |
| D_max | 0.0071 | 0.0259 |
| offset | 0.0026 | 0.0269 |
| black | 0.0385 | 0.0883 |
| exposure | 0.0491 | 0.0801 |
| gamma | 0.2488 | 0.2752 |
| soft_clip | 0.0083 | 0.0094 |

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

- median_total: 0.0365
- median_base_total: 0.0259
- median_delta: 0.0076
- frames_improved: 77
- median_luma: 0.0326
- median_color: 0.0122
- median_hi999: 0.0109
- max_clip: 0.0042
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 302
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 23.99s)
```
{
  "n": 39,
  "median_total": 0.03276920041950679,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.09532221235713467
    },
    {
      "stem": "DSC_0018",
      "total": 0.09224947341983336
    },
    {
      "stem": "DSC_0039",
      "total": 0.072019258597482
    },
    {
      "stem": "DSC_0003",
      "total": 0.07122770073071272
    },
    {
      "stem": "DSC_0015",
      "total": 0.06086392906464758
    }
  ],
  "median_base_total": 0.026111246436181696,
  "frames_improved": 12
}
```
### 2404-06-1  (prep 23.99s)
```
{
  "n": 37,
  "median_total": 0.03812491489287037,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.14532718294285243
    },
    {
      "stem": "DSC_0015",
      "total": 0.1253333609565909
    },
    {
      "stem": "DSC_0033",
      "total": 0.11812259031888524
    },
    {
      "stem": "DSC_0010",
      "total": 0.08944056313968622
    },
    {
      "stem": "DSC_0034",
      "total": 0.07674733715284147
    }
  ],
  "median_base_total": 0.031153505992045392,
  "frames_improved": 9
}
```
### 2406-07-1  (prep 24.27s)
```
{
  "n": 37,
  "median_total": 0.025782985888554308,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.15859156519981862
    },
    {
      "stem": "DSC_0012",
      "total": 0.1310626591551929
    },
    {
      "stem": "DSC_0011",
      "total": 0.09140563402804165
    },
    {
      "stem": "DSC_0018",
      "total": 0.08164459446830918
    },
    {
      "stem": "DSC_0003",
      "total": 0.05838301560412614
    }
  ],
  "median_base_total": 0.02533880842051585,
  "frames_improved": 13
}
```
### 2410-1  (prep 24.86s)
```
{
  "n": 39,
  "median_total": 0.0743253093896279,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.20810930161298927
    },
    {
      "stem": "DSC_0005",
      "total": 0.19077677175488927
    },
    {
      "stem": "DSC_0004",
      "total": 0.18428316623892968
    },
    {
      "stem": "DSC_0034",
      "total": 0.17080287626272408
    },
    {
      "stem": "DSC_0007",
      "total": 0.1613110697967422
    }
  ],
  "median_base_total": 0.047758949041889896,
  "frames_improved": 8
}
```
### 2506-1  (prep 25.92s)
```
{
  "n": 38,
  "median_total": 0.029591254662261715,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.11578205919522501
    },
    {
      "stem": "DSC_0029",
      "total": 0.10929284871367655
    },
    {
      "stem": "DSC_0012",
      "total": 0.09738157218738792
    },
    {
      "stem": "DSC_0024",
      "total": 0.08392662991357674
    },
    {
      "stem": "DSC_0008",
      "total": 0.07844408144816785
    }
  ],
  "median_base_total": 0.014570584597919167,
  "frames_improved": 8
}
```
### 2510-11-1  (prep 25.82s)
```
{
  "n": 38,
  "median_total": 0.03312996642495615,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.07739099515780506
    },
    {
      "stem": "DSC_0005",
      "total": 0.07640694524722338
    },
    {
      "stem": "DSC_0026",
      "total": 0.06883102273924319
    },
    {
      "stem": "DSC_0004",
      "total": 0.06266194516009908
    },
    {
      "stem": "DSC_0040",
      "total": 0.059357920454725856
    }
  ],
  "median_base_total": 0.02175345647225965,
  "frames_improved": 7
}
```
### 2511-12-1  (prep 24.72s)
```
{
  "n": 37,
  "median_total": 0.03445869157328529,
  "worst_frames": [
    {
      "stem": "DSC_0032",
      "total": 0.07370710457505393
    },
    {
      "stem": "DSC_0002",
      "total": 0.0692989468563716
    },
    {
      "stem": "DSC_0003",
      "total": 0.06618651806963471
    },
    {
      "stem": "DSC_0024",
      "total": 0.06526697428363122
    },
    {
      "stem": "DSC_0035",
      "total": 0.06343030128750558
    }
  ],
  "median_base_total": 0.02245942419401546,
  "frames_improved": 12
}
```
### 2512-2601-1  (prep 24.32s)
```
{
  "n": 37,
  "median_total": 0.04166080911148872,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.20189719794103514
    },
    {
      "stem": "DSC_0009",
      "total": 0.1528383676233693
    },
    {
      "stem": "DSC_0034",
      "total": 0.1406271231697407
    },
    {
      "stem": "DSC_0037",
      "total": 0.1278193931885476
    },
    {
      "stem": "DSC_0013",
      "total": 0.12431431606722347
    }
  ],
  "median_base_total": 0.03589811708083646,
  "frames_improved": 8
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.2081 | 0.1850 | 0.0437 | 0.0105 | 0.0000 | False | 0.1410 | 0.0000 | 0.0671 | 0.2946 |
| 2512-2601-1 | DSC_0008 | 0.2019 | 0.2010 | 0.0155 | 0.0002 | 0.0042 | False | 0.1495 | 0.0042 | 0.0524 | 0.2305 |
| 2410-1 | DSC_0005 | 0.1908 | 0.1785 | 0.0223 | 0.0112 | 0.0000 | False | 0.1338 | 0.0000 | 0.0570 | 0.2313 |
| 2410-1 | DSC_0004 | 0.1843 | 0.1737 | 0.0194 | 0.0182 | 0.0000 | False | 0.1295 | 0.0000 | 0.0548 | 0.2243 |
| 2410-1 | DSC_0034 | 0.1708 | 0.1527 | 0.0357 | 0.0196 | 0.0000 | False | 0.1238 | 0.0000 | 0.0471 | 0.2194 |
| 2410-1 | DSC_0007 | 0.1613 | 0.1538 | 0.0110 | 0.0250 | 0.0000 | False | 0.0950 | 0.0000 | 0.0663 | 0.1882 |
| 2406-07-1 | DSC_0013 | 0.1586 | 0.1651 | 0.0198 | 0.0053 | 0.0000 | False | 0.1374 | 0.0000 | 0.0212 | 0.1042 |
| 2410-1 | DSC_0027 | 0.1569 | 0.1393 | 0.0367 | 0.0192 | 0.0000 | False | 0.1563 | 0.0000 | 0.0006 | 0.2464 |
| 2410-1 | DSC_0036 | 0.1536 | 0.1379 | 0.0334 | 0.0164 | 0.0000 | False | 0.0592 | 0.0000 | 0.0944 | 0.2079 |
| 2512-2601-1 | DSC_0009 | 0.1528 | 0.1548 | 0.0165 | 0.0018 | 0.0000 | False | 0.1259 | 0.0000 | 0.0270 | 0.1938 |
| 2410-1 | DSC_0035 | 0.1488 | 0.1303 | 0.0408 | 0.0219 | 0.0000 | False | 0.0799 | 0.0000 | 0.0689 | 0.1993 |
| 2404-06-1 | DSC_0016 | 0.1453 | 0.1502 | 0.0106 | 0.0229 | 0.0000 | False | 0.1287 | 0.0000 | 0.0167 | 0.1406 |
| 2512-2601-1 | DSC_0034 | 0.1406 | 0.1456 | 0.0076 | 0.0126 | 0.0001 | False | 0.0983 | 0.0001 | 0.0423 | 0.1777 |
| 2410-1 | DSC_0013 | 0.1334 | 0.1328 | 0.0018 | 0.0161 | 0.0000 | False | 0.1142 | 0.0000 | 0.0192 | 0.1256 |
| 2406-07-1 | DSC_0012 | 0.1311 | 0.1388 | 0.0195 | 0.0024 | 0.0000 | False | 0.1133 | 0.0000 | 0.0178 | 0.0952 |
