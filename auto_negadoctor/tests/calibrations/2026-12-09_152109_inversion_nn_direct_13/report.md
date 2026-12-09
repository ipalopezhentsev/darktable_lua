# Calibration session — inversion_nn_direct

- comment: Hidden-layer sweep (spec 09: re-test a hidden layer at ~8 rolls; now 8 colour look rolls, ~265 training frames per fold vs ~112 when hidden 32 overfit on 2026-11-30): hidden 8, otherwise the default regime; verdict only (no final fit). Yardstick = nn_direct_09Dec2026's recorded held-out scores.
- created: 2026-12-09T15:06:08
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=8, tone=anchored, wb_gray=1, base=chain_09Dec2026)
- base preset: chain_09Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_09Dec2026)
- wall time: 901.2s (prep 3.38s)
- objective: 0.0259 (baseline: the base preset's own result) -> 0.0355 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [8], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0321 † | 0.0446 | 0.0352 | +0.0032 | 7/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0355 † | 0.0440 | 0.0382 | +0.0027 | 6/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0323 † | 0.0354 | 0.0249 | -0.0074 | 14/37 | 0 / 0 |
| 2410-1 | 39 | 0.0668 † | 0.0842 | 0.0723 | +0.0055 | 8/39 | 0 / 0 |
| 2506-1 | 38 | 0.0287 † | 0.0343 | 0.0301 | +0.0014 | 6/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0286 † | 0.0513 | 0.0340 | +0.0054 | 7/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0279 † | 0.0371 | 0.0318 | +0.0038 | 14/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0387 † | 0.0661 | 0.0448 | +0.0061 | 6/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0261)
- 2404-06-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0312)
- 2406-07-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0253)
- 2410-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0478)
- 2506-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0146)
- 2510-11-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0218)
- 2511-12-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0225)
- 2512-2601-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0359)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 1/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0026.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3426 | 0.3339 |
| wb_high | 0.0250 | 0.0408 |
| D_max | 0.0071 | 0.0301 |
| offset | 0.0026 | 0.0334 |
| black | 0.0385 | 0.1072 |
| exposure | 0.0491 | 0.1002 |
| gamma | 0.2488 | 0.3017 |
| soft_clip | 0.0083 | 0.0099 |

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

- median_total: 0.0355
- median_base_total: 0.0259
- median_delta: 0.0075
- frames_improved: 68
- median_luma: 0.0323
- median_color: 0.0126
- median_hi999: 0.0112
- max_clip: 0.0042
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 302
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 0.17s)
```
{
  "n": 39,
  "median_total": 0.035240594088121524,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.09490038729571244
    },
    {
      "stem": "DSC_0018",
      "total": 0.09267104254870678
    },
    {
      "stem": "DSC_0039",
      "total": 0.08067030469226559
    },
    {
      "stem": "DSC_0003",
      "total": 0.07969118742490489
    },
    {
      "stem": "DSC_0015",
      "total": 0.06603897837328117
    }
  ],
  "median_base_total": 0.026111246436181696,
  "frames_improved": 7
}
```
### 2404-06-1  (prep 0.17s)
```
{
  "n": 37,
  "median_total": 0.03824485493067634,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.1472925236915142
    },
    {
      "stem": "DSC_0015",
      "total": 0.12754292922352053
    },
    {
      "stem": "DSC_0033",
      "total": 0.11671639790357836
    },
    {
      "stem": "DSC_0010",
      "total": 0.09462042702472227
    },
    {
      "stem": "DSC_0034",
      "total": 0.07435370172667188
    }
  ],
  "median_base_total": 0.031153505992045392,
  "frames_improved": 6
}
```
### 2406-07-1  (prep 0.16s)
```
{
  "n": 37,
  "median_total": 0.024906742260056392,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.15261962938682636
    },
    {
      "stem": "DSC_0012",
      "total": 0.12721058877955752
    },
    {
      "stem": "DSC_0011",
      "total": 0.08678303410641149
    },
    {
      "stem": "DSC_0018",
      "total": 0.08589804488342877
    },
    {
      "stem": "DSC_0003",
      "total": 0.0616133759298067
    }
  ],
  "median_base_total": 0.02533880842051585,
  "frames_improved": 14
}
```
### 2410-1  (prep 0.21s)
```
{
  "n": 39,
  "median_total": 0.07232403833132993,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.21410371856230528
    },
    {
      "stem": "DSC_0005",
      "total": 0.19814319016866752
    },
    {
      "stem": "DSC_0004",
      "total": 0.1914105495682398
    },
    {
      "stem": "DSC_0034",
      "total": 0.17565722227257807
    },
    {
      "stem": "DSC_0027",
      "total": 0.16920412084420233
    }
  ],
  "median_base_total": 0.047758949041889896,
  "frames_improved": 8
}
```
### 2506-1  (prep 0.19s)
```
{
  "n": 38,
  "median_total": 0.03006110330463056,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.11770560014835939
    },
    {
      "stem": "DSC_0029",
      "total": 0.1100367662787226
    },
    {
      "stem": "DSC_0012",
      "total": 0.09643815542318886
    },
    {
      "stem": "DSC_0024",
      "total": 0.085727078134387
    },
    {
      "stem": "DSC_0008",
      "total": 0.07944576432534033
    }
  ],
  "median_base_total": 0.014570584597919167,
  "frames_improved": 6
}
```
### 2510-11-1  (prep 0.23s)
```
{
  "n": 38,
  "median_total": 0.03401536233281437,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.0796822642900283
    },
    {
      "stem": "DSC_0005",
      "total": 0.07654754381448085
    },
    {
      "stem": "DSC_0026",
      "total": 0.07034868808394822
    },
    {
      "stem": "DSC_0004",
      "total": 0.06607715882294408
    },
    {
      "stem": "DSC_0040",
      "total": 0.06316621427226883
    }
  ],
  "median_base_total": 0.02175345647225965,
  "frames_improved": 7
}
```
### 2511-12-1  (prep 0.17s)
```
{
  "n": 37,
  "median_total": 0.031789270008038016,
  "worst_frames": [
    {
      "stem": "DSC_0032",
      "total": 0.0728068676656164
    },
    {
      "stem": "DSC_0002",
      "total": 0.06721158666539498
    },
    {
      "stem": "DSC_0020",
      "total": 0.0623007113872201
    },
    {
      "stem": "DSC_0026",
      "total": 0.05999062317627041
    },
    {
      "stem": "DSC_0030",
      "total": 0.05784881781913171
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
  "median_total": 0.04475330283745407,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.2024556766120558
    },
    {
      "stem": "DSC_0009",
      "total": 0.1502612366913236
    },
    {
      "stem": "DSC_0034",
      "total": 0.13670526040406644
    },
    {
      "stem": "DSC_0037",
      "total": 0.128193412468788
    },
    {
      "stem": "DSC_0013",
      "total": 0.12483630205944816
    }
  ],
  "median_base_total": 0.03589811708083646,
  "frames_improved": 6
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.2141 | 0.1902 | 0.0445 | 0.0114 | 0.0000 | False | 0.1410 | 0.0000 | 0.0731 | 0.2946 |
| 2512-2601-1 | DSC_0008 | 0.2025 | 0.2023 | 0.0211 | 0.0002 | 0.0042 | False | 0.1495 | 0.0042 | 0.0530 | 0.2305 |
| 2410-1 | DSC_0005 | 0.1981 | 0.1855 | 0.0230 | 0.0108 | 0.0000 | False | 0.1338 | 0.0000 | 0.0644 | 0.2313 |
| 2410-1 | DSC_0004 | 0.1914 | 0.1806 | 0.0197 | 0.0180 | 0.0001 | False | 0.1295 | 0.0000 | 0.0619 | 0.2243 |
| 2410-1 | DSC_0034 | 0.1757 | 0.1589 | 0.0329 | 0.0206 | 0.0000 | False | 0.1238 | 0.0000 | 0.0519 | 0.2194 |
| 2410-1 | DSC_0027 | 0.1692 | 0.1496 | 0.0387 | 0.0205 | 0.0000 | False | 0.1563 | 0.0000 | 0.0129 | 0.2464 |
| 2410-1 | DSC_0007 | 0.1649 | 0.1563 | 0.0125 | 0.0247 | 0.0000 | False | 0.0950 | 0.0000 | 0.0698 | 0.1882 |
| 2410-1 | DSC_0036 | 0.1630 | 0.1467 | 0.0338 | 0.0177 | 0.0000 | False | 0.0592 | 0.0000 | 0.1037 | 0.2079 |
| 2410-1 | DSC_0035 | 0.1569 | 0.1382 | 0.0406 | 0.0225 | 0.0000 | False | 0.0799 | 0.0000 | 0.0769 | 0.1993 |
| 2406-07-1 | DSC_0013 | 0.1526 | 0.1589 | 0.0178 | 0.0052 | 0.0000 | False | 0.1374 | 0.0000 | 0.0153 | 0.1042 |
| 2512-2601-1 | DSC_0009 | 0.1503 | 0.1524 | 0.0226 | 0.0016 | 0.0000 | False | 0.1259 | 0.0000 | 0.0244 | 0.1938 |
| 2404-06-1 | DSC_0016 | 0.1473 | 0.1525 | 0.0110 | 0.0230 | 0.0000 | False | 0.1287 | 0.0000 | 0.0186 | 0.1406 |
| 2512-2601-1 | DSC_0034 | 0.1367 | 0.1420 | 0.0111 | 0.0125 | 0.0001 | False | 0.0983 | 0.0001 | 0.0384 | 0.1777 |
| 2512-2601-1 | DSC_0037 | 0.1282 | 0.1317 | 0.0079 | 0.0110 | 0.0000 | False | 0.0688 | 0.0000 | 0.0594 | 0.1574 |
| 2410-1 | DSC_0032 | 0.1281 | 0.1179 | 0.0197 | 0.0200 | 0.0000 | False | 0.0853 | 0.0000 | 0.0428 | 0.1583 |
