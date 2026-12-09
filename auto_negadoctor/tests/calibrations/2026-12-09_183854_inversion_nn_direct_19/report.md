# Calibration session — inversion_nn_direct

- comment: Plain linear model, seed 1: the like-for-like yardstick of the seed-1 spatial-inputs run. Verdict only.
- created: 2026-12-09T18:24:29
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_09Dec2026)
- base preset: chain_09Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_09Dec2026)
- wall time: 865.1s (prep 2.93s)
- objective: 0.0259 (baseline: the base preset's own result) -> 0.0332 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0321 † | 0.0446 | 0.0316 | -0.0005 | 11/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0355 † | 0.0440 | 0.0358 | +0.0003 | 1/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0323 † | 0.0354 | 0.0310 | -0.0014 | 12/37 | 0 / 0 |
| 2410-1 | 39 | 0.0668 † | 0.0842 | 0.0670 | +0.0002 | 11/39 | 0 / 0 |
| 2506-1 | 38 | 0.0287 † | 0.0343 | 0.0277 | -0.0010 | 9/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0286 † | 0.0513 | 0.0285 | -0.0001 | 5/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0279 † | 0.0371 | 0.0301 | +0.0022 | 10/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0387 † | 0.0661 | 0.0390 | +0.0003 | 8/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0261)
- 2404-06-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0312)
- 2406-07-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0253)
- 2410-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0478)
- 2506-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0146)
- 2510-11-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0218)
- 2511-12-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0225)
- 2512-2601-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0359)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 4/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0000.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3426 | 0.3351 |
| wb_high | 0.0250 | 0.0308 |
| D_max | 0.0071 | 0.0141 |
| offset | 0.0026 | 0.0044 |
| black | 0.0385 | 0.0514 |
| exposure | 0.0491 | 0.0571 |
| gamma | 0.2488 | 0.2430 |
| soft_clip | 0.0083 | 0.0090 |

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

- median_total: 0.0332
- median_base_total: 0.0259
- median_delta: 0.0064
- frames_improved: 67
- median_luma: 0.0299
- median_color: 0.0107
- median_hi999: 0.0098
- max_clip: 0.0042
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 302
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 0.15s)
```
{
  "n": 39,
  "median_total": 0.03158069345275922,
  "worst_frames": [
    {
      "stem": "DSC_0018",
      "total": 0.10242853445030786
    },
    {
      "stem": "DSC_0017",
      "total": 0.09624956660777201
    },
    {
      "stem": "DSC_0003",
      "total": 0.0823048733512736
    },
    {
      "stem": "DSC_0002",
      "total": 0.06744766922174368
    },
    {
      "stem": "DSC_0007",
      "total": 0.06723628821567318
    }
  ],
  "median_base_total": 0.026111246436181696,
  "frames_improved": 11
}
```
### 2404-06-1  (prep 0.14s)
```
{
  "n": 37,
  "median_total": 0.035819937548667795,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.13286570868280487
    },
    {
      "stem": "DSC_0016",
      "total": 0.13159171538788966
    },
    {
      "stem": "DSC_0015",
      "total": 0.10965697528951661
    },
    {
      "stem": "DSC_0034",
      "total": 0.09014674726281319
    },
    {
      "stem": "DSC_0035",
      "total": 0.08718117180593633
    }
  ],
  "median_base_total": 0.031153505992045392,
  "frames_improved": 1
}
```
### 2406-07-1  (prep 0.14s)
```
{
  "n": 37,
  "median_total": 0.030961771916130743,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.14802880129940893
    },
    {
      "stem": "DSC_0012",
      "total": 0.12292231102501243
    },
    {
      "stem": "DSC_0011",
      "total": 0.09752967045225351
    },
    {
      "stem": "DSC_0003",
      "total": 0.07735758090930202
    },
    {
      "stem": "DSC_0018",
      "total": 0.07666080044152195
    }
  ],
  "median_base_total": 0.02533880842051585,
  "frames_improved": 12
}
```
### 2410-1  (prep 0.18s)
```
{
  "n": 39,
  "median_total": 0.06700568379927417,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.19024547424017602
    },
    {
      "stem": "DSC_0005",
      "total": 0.16162644732175785
    },
    {
      "stem": "DSC_0034",
      "total": 0.1573194582148397
    },
    {
      "stem": "DSC_0004",
      "total": 0.1566429117778632
    },
    {
      "stem": "DSC_0013",
      "total": 0.14024592302276867
    }
  ],
  "median_base_total": 0.047758949041889896,
  "frames_improved": 11
}
```
### 2506-1  (prep 0.17s)
```
{
  "n": 38,
  "median_total": 0.027673852477421768,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.12360222560715384
    },
    {
      "stem": "DSC_0008",
      "total": 0.11365417186299531
    },
    {
      "stem": "DSC_0017",
      "total": 0.09802417194468839
    },
    {
      "stem": "DSC_0024",
      "total": 0.0956686536871101
    },
    {
      "stem": "DSC_0012",
      "total": 0.09006132981856106
    }
  ],
  "median_base_total": 0.014570584597919167,
  "frames_improved": 9
}
```
### 2510-11-1  (prep 0.17s)
```
{
  "n": 38,
  "median_total": 0.02848668725599704,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.08260982374754251
    },
    {
      "stem": "DSC_0004",
      "total": 0.07882511943143986
    },
    {
      "stem": "DSC_0005",
      "total": 0.07619457770850811
    },
    {
      "stem": "DSC_0026",
      "total": 0.06214180701731987
    },
    {
      "stem": "DSC_0019",
      "total": 0.062078179492415425
    }
  ],
  "median_base_total": 0.02175345647225965,
  "frames_improved": 5
}
```
### 2511-12-1  (prep 0.2s)
```
{
  "n": 37,
  "median_total": 0.030112693992004877,
  "worst_frames": [
    {
      "stem": "DSC_0030",
      "total": 0.06992435951520333
    },
    {
      "stem": "DSC_0002",
      "total": 0.0696816741670959
    },
    {
      "stem": "DSC_0015",
      "total": 0.06719250620717304
    },
    {
      "stem": "DSC_0032",
      "total": 0.06422606237589513
    },
    {
      "stem": "DSC_0026",
      "total": 0.06179683058091181
    }
  ],
  "median_base_total": 0.02245942419401546,
  "frames_improved": 10
}
```
### 2512-2601-1  (prep 0.18s)
```
{
  "n": 37,
  "median_total": 0.03897039393924441,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.16144423719475576
    },
    {
      "stem": "DSC_0009",
      "total": 0.15127740391817585
    },
    {
      "stem": "DSC_0001",
      "total": 0.12469136851382767
    },
    {
      "stem": "DSC_0016",
      "total": 0.12285411724687374
    },
    {
      "stem": "DSC_0034",
      "total": 0.11455363066454653
    }
  ],
  "median_base_total": 0.03589811708083646,
  "frames_improved": 8
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.1902 | 0.1719 | 0.0347 | 0.0113 | 0.0000 | False | 0.1410 | 0.0000 | 0.0492 | 0.2946 |
| 2410-1 | DSC_0005 | 0.1616 | 0.1525 | 0.0171 | 0.0134 | 0.0000 | False | 0.1338 | 0.0000 | 0.0278 | 0.2313 |
| 2512-2601-1 | DSC_0008 | 0.1614 | 0.1614 | 0.0003 | 0.0001 | 0.0042 | False | 0.1495 | 0.0042 | 0.0120 | 0.2305 |
| 2410-1 | DSC_0034 | 0.1573 | 0.1431 | 0.0285 | 0.0205 | 0.0000 | False | 0.1238 | 0.0000 | 0.0336 | 0.2194 |
| 2410-1 | DSC_0004 | 0.1566 | 0.1489 | 0.0146 | 0.0197 | 0.0000 | False | 0.1295 | 0.0000 | 0.0271 | 0.2243 |
| 2512-2601-1 | DSC_0009 | 0.1513 | 0.1530 | 0.0058 | 0.0002 | 0.0000 | False | 0.1259 | 0.0000 | 0.0254 | 0.1938 |
| 2406-07-1 | DSC_0013 | 0.1480 | 0.1529 | 0.0148 | 0.0032 | 0.0000 | False | 0.1374 | 0.0000 | 0.0107 | 0.1042 |
| 2410-1 | DSC_0013 | 0.1402 | 0.1412 | 0.0035 | 0.0172 | 0.0000 | False | 0.1142 | 0.0000 | 0.0261 | 0.1256 |
| 2404-06-1 | DSC_0033 | 0.1329 | 0.1424 | 0.0198 | 0.0056 | 0.0000 | False | 0.1326 | 0.0000 | 0.0003 | 0.0927 |
| 2410-1 | DSC_0007 | 0.1318 | 0.1331 | 0.0019 | 0.0269 | 0.0000 | False | 0.0950 | 0.0000 | 0.0368 | 0.1882 |
| 2404-06-1 | DSC_0016 | 0.1316 | 0.1340 | 0.0099 | 0.0187 | 0.0000 | False | 0.1287 | 0.0000 | 0.0029 | 0.1406 |
| 2410-1 | DSC_0027 | 0.1276 | 0.1163 | 0.0243 | 0.0192 | 0.0000 | False | 0.1563 | 0.0000 | -0.0287 | 0.2464 |
| 2512-2601-1 | DSC_0001 | 0.1247 | 0.1199 | 0.0108 | 0.0323 | 0.0000 | False | 0.1111 | 0.0000 | 0.0136 | 0.1045 |
| 2506-1 | DSC_0029 | 0.1236 | 0.1431 | 0.0327 | 0.0858 | 0.0000 | False | 0.0960 | 0.0000 | 0.0276 | 0.1131 |
| 2406-07-1 | DSC_0012 | 0.1229 | 0.1311 | 0.0187 | 0.0024 | 0.0000 | False | 0.1133 | 0.0000 | 0.0097 | 0.0952 |
