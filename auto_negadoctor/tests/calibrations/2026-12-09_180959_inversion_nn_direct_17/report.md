# Calibration session — inversion_nn_direct

- comment: Spatial inputs (user's idea, 2026-12-09: the worst held-out frames come in scene clusters — backlit portraits, fog, people before sunlit foliage — all printed 29-41/255 too dark): the linear model + 6 rotation-free spatial inputs (centre vs frame, outer band, radius of the brightest / darkest tenth); seed 0, vs nn_direct_09Dec2026 (seed 0). Verdict only.
- created: 2026-12-09T17:50:56
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_09Dec2026)
- base preset: chain_09Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_09Dec2026)
- wall time: 1143.19s (prep 287.96s)
- objective: 0.0259 (baseline: the base preset's own result) -> 0.0333 (this session)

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
| 2305-1 | 39 | 0.0321 † | 0.0446 | 0.0311 | -0.0010 | 11/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0355 † | 0.0440 | 0.0325 | -0.0030 | 3/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0323 † | 0.0354 | 0.0293 | -0.0030 | 12/37 | 0 / 0 |
| 2410-1 | 39 | 0.0668 † | 0.0842 | 0.0632 | -0.0036 | 10/39 | 0 / 0 |
| 2506-1 | 38 | 0.0287 † | 0.0343 | 0.0298 | +0.0011 | 8/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0286 † | 0.0513 | 0.0297 | +0.0011 | 6/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0279 † | 0.0371 | 0.0325 | +0.0046 | 15/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0387 † | 0.0661 | 0.0385 | -0.0002 | 8/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0261)
- 2404-06-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0312)
- 2406-07-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0253)
- 2410-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0478)
- 2506-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0146)
- 2510-11-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0218)
- 2511-12-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0225)
- 2512-2601-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0359)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 5/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ -0.0005.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3426 | 0.3371 |
| wb_high | 0.0250 | 0.0326 |
| D_max | 0.0071 | 0.0173 |
| offset | 0.0026 | 0.0033 |
| black | 0.0385 | 0.0542 |
| exposure | 0.0491 | 0.0612 |
| gamma | 0.2488 | 0.2388 |
| soft_clip | 0.0083 | 0.0084 |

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

- median_total: 0.0333
- median_base_total: 0.0259
- median_delta: 0.0056
- frames_improved: 73
- median_luma: 0.0302
- median_color: 0.0109
- median_hi999: 0.0099
- max_clip: 0.0042
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 302
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 24.97s)
```
{
  "n": 39,
  "median_total": 0.031119926912715878,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.10383674561420086
    },
    {
      "stem": "DSC_0018",
      "total": 0.10156458326930777
    },
    {
      "stem": "DSC_0007",
      "total": 0.08237625326532967
    },
    {
      "stem": "DSC_0003",
      "total": 0.07268768153079508
    },
    {
      "stem": "DSC_0002",
      "total": 0.05840083720038771
    }
  ],
  "median_base_total": 0.026111246436181696,
  "frames_improved": 11
}
```
### 2404-06-1  (prep 23.91s)
```
{
  "n": 37,
  "median_total": 0.032537929997298244,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.14479238714950315
    },
    {
      "stem": "DSC_0033",
      "total": 0.12710406105807528
    },
    {
      "stem": "DSC_0015",
      "total": 0.12091667663611162
    },
    {
      "stem": "DSC_0034",
      "total": 0.09474184698661144
    },
    {
      "stem": "DSC_0035",
      "total": 0.09420127905385471
    }
  ],
  "median_base_total": 0.031153505992045392,
  "frames_improved": 3
}
```
### 2406-07-1  (prep 23.81s)
```
{
  "n": 37,
  "median_total": 0.0292766531992017,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.14565897547540543
    },
    {
      "stem": "DSC_0012",
      "total": 0.12114747552539022
    },
    {
      "stem": "DSC_0011",
      "total": 0.08892376396474595
    },
    {
      "stem": "DSC_0018",
      "total": 0.08547348119794733
    },
    {
      "stem": "DSC_0003",
      "total": 0.08108574063730604
    }
  ],
  "median_base_total": 0.02533880842051585,
  "frames_improved": 12
}
```
### 2410-1  (prep 24.03s)
```
{
  "n": 39,
  "median_total": 0.06317146082743878,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.19115509083894558
    },
    {
      "stem": "DSC_0034",
      "total": 0.15797591676002196
    },
    {
      "stem": "DSC_0005",
      "total": 0.15758317136098773
    },
    {
      "stem": "DSC_0004",
      "total": 0.1529256022213745
    },
    {
      "stem": "DSC_0013",
      "total": 0.13528182039348033
    }
  ],
  "median_base_total": 0.047758949041889896,
  "frames_improved": 10
}
```
### 2506-1  (prep 24.42s)
```
{
  "n": 38,
  "median_total": 0.02979527137810231,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.11946511625751681
    },
    {
      "stem": "DSC_0029",
      "total": 0.11815591509089261
    },
    {
      "stem": "DSC_0008",
      "total": 0.11082893408487406
    },
    {
      "stem": "DSC_0024",
      "total": 0.09246954061661576
    },
    {
      "stem": "DSC_0013",
      "total": 0.08792310117619136
    }
  ],
  "median_base_total": 0.014570584597919167,
  "frames_improved": 8
}
```
### 2510-11-1  (prep 24.72s)
```
{
  "n": 38,
  "median_total": 0.029705738181594617,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.08680682623509335
    },
    {
      "stem": "DSC_0005",
      "total": 0.08088644614707123
    },
    {
      "stem": "DSC_0004",
      "total": 0.08000991224929915
    },
    {
      "stem": "DSC_0019",
      "total": 0.072439312593363
    },
    {
      "stem": "DSC_0026",
      "total": 0.05995061274704878
    }
  ],
  "median_base_total": 0.02175345647225965,
  "frames_improved": 6
}
```
### 2511-12-1  (prep 23.88s)
```
{
  "n": 37,
  "median_total": 0.03250016824905941,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "total": 0.07831299820141781
    },
    {
      "stem": "DSC_0030",
      "total": 0.06846082470629399
    },
    {
      "stem": "DSC_0015",
      "total": 0.06663934865315502
    },
    {
      "stem": "DSC_0003",
      "total": 0.06307786550392308
    },
    {
      "stem": "DSC_0032",
      "total": 0.06011246146274607
    }
  ],
  "median_base_total": 0.02245942419401546,
  "frames_improved": 15
}
```
### 2512-2601-1  (prep 23.61s)
```
{
  "n": 37,
  "median_total": 0.0385458087624626,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.15224569392632073
    },
    {
      "stem": "DSC_0009",
      "total": 0.14355268548970593
    },
    {
      "stem": "DSC_0001",
      "total": 0.1269056926494466
    },
    {
      "stem": "DSC_0016",
      "total": 0.12009157147384897
    },
    {
      "stem": "DSC_0034",
      "total": 0.11349933550299846
    }
  ],
  "median_base_total": 0.03589811708083646,
  "frames_improved": 8
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.1912 | 0.1737 | 0.0339 | 0.0117 | 0.0000 | False | 0.1410 | 0.0000 | 0.0501 | 0.2946 |
| 2410-1 | DSC_0034 | 0.1580 | 0.1442 | 0.0287 | 0.0193 | 0.0000 | False | 0.1238 | 0.0000 | 0.0342 | 0.2194 |
| 2410-1 | DSC_0005 | 0.1576 | 0.1487 | 0.0174 | 0.0116 | 0.0000 | False | 0.1338 | 0.0000 | 0.0238 | 0.2313 |
| 2410-1 | DSC_0004 | 0.1529 | 0.1453 | 0.0148 | 0.0175 | 0.0000 | False | 0.1295 | 0.0000 | 0.0234 | 0.2243 |
| 2512-2601-1 | DSC_0008 | 0.1522 | 0.1529 | 0.0013 | 0.0001 | 0.0042 | False | 0.1495 | 0.0042 | 0.0028 | 0.2305 |
| 2406-07-1 | DSC_0013 | 0.1457 | 0.1505 | 0.0146 | 0.0021 | 0.0000 | False | 0.1374 | 0.0000 | 0.0083 | 0.1042 |
| 2404-06-1 | DSC_0016 | 0.1448 | 0.1468 | 0.0097 | 0.0210 | 0.0000 | False | 0.1287 | 0.0000 | 0.0161 | 0.1406 |
| 2512-2601-1 | DSC_0009 | 0.1436 | 0.1458 | 0.0063 | 0.0019 | 0.0000 | False | 0.1259 | 0.0000 | 0.0177 | 0.1938 |
| 2410-1 | DSC_0013 | 0.1353 | 0.1369 | 0.0042 | 0.0160 | 0.0000 | False | 0.1142 | 0.0000 | 0.0211 | 0.1256 |
| 2410-1 | DSC_0007 | 0.1308 | 0.1335 | 0.0044 | 0.0261 | 0.0000 | False | 0.0950 | 0.0000 | 0.0358 | 0.1882 |
| 2410-1 | DSC_0027 | 0.1281 | 0.1164 | 0.0259 | 0.0184 | 0.0000 | False | 0.1563 | 0.0000 | -0.0283 | 0.2464 |
| 2404-06-1 | DSC_0033 | 0.1271 | 0.1367 | 0.0203 | 0.0043 | 0.0000 | False | 0.1326 | 0.0000 | -0.0055 | 0.0927 |
| 2512-2601-1 | DSC_0001 | 0.1269 | 0.1220 | 0.0112 | 0.0319 | 0.0000 | False | 0.1111 | 0.0000 | 0.0158 | 0.1045 |
| 2406-07-1 | DSC_0012 | 0.1211 | 0.1292 | 0.0180 | 0.0034 | 0.0000 | False | 0.1133 | 0.0000 | 0.0079 | 0.0952 |
| 2404-06-1 | DSC_0015 | 0.1209 | 0.1256 | 0.0087 | 0.0156 | 0.0000 | False | 0.1063 | 0.0000 | 0.0147 | 0.1218 |
