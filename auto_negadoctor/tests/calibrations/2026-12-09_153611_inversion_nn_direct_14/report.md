# Calibration session — inversion_nn_direct

- comment: Hidden-layer sweep (spec 09: re-test a hidden layer at ~8 rolls; now 8 colour look rolls, ~265 training frames per fold vs ~112 when hidden 32 overfit on 2026-11-30): hidden 32, otherwise the default regime; verdict only (no final fit). Yardstick = nn_direct_09Dec2026's recorded held-out scores.
- created: 2026-12-09T15:21:11
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=32, tone=anchored, wb_gray=1, base=chain_09Dec2026)
- base preset: chain_09Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_09Dec2026)
- wall time: 900.47s (prep 3.02s)
- objective: 0.0259 (baseline: the base preset's own result) -> 0.0363 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [32], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0321 † | 0.0446 | 0.0302 | -0.0019 | 12/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0355 † | 0.0440 | 0.0361 | +0.0005 | 12/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0323 † | 0.0354 | 0.0272 | -0.0051 | 16/37 | 0 / 0 |
| 2410-1 | 39 | 0.0668 † | 0.0842 | 0.0744 | +0.0076 | 7/39 | 0 / 0 |
| 2506-1 | 38 | 0.0287 † | 0.0343 | 0.0349 | +0.0062 | 7/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0286 † | 0.0513 | 0.0329 | +0.0043 | 9/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0279 † | 0.0371 | 0.0384 | +0.0105 | 11/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0387 † | 0.0661 | 0.0402 | +0.0015 | 7/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0261)
- 2404-06-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0312)
- 2406-07-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0253)
- 2410-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0478)
- 2506-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0146)
- 2510-11-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0218)
- 2511-12-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0225)
- 2512-2601-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0359)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 2/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0030.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3426 | 0.3315 |
| wb_high | 0.0250 | 0.0387 |
| D_max | 0.0071 | 0.0241 |
| offset | 0.0026 | 0.0233 |
| black | 0.0385 | 0.0780 |
| exposure | 0.0491 | 0.0738 |
| gamma | 0.2488 | 0.2749 |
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

- median_total: 0.0363
- median_base_total: 0.0259
- median_delta: 0.0072
- frames_improved: 81
- median_luma: 0.0342
- median_color: 0.0114
- median_hi999: 0.0110
- max_clip: 0.0042
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 302
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 0.14s)
```
{
  "n": 39,
  "median_total": 0.03021065289316348,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.09450256947198939
    },
    {
      "stem": "DSC_0018",
      "total": 0.09088804492524212
    },
    {
      "stem": "DSC_0003",
      "total": 0.07113874982556766
    },
    {
      "stem": "DSC_0039",
      "total": 0.06841641884347306
    },
    {
      "stem": "DSC_0015",
      "total": 0.059857150741535414
    }
  ],
  "median_base_total": 0.026111246436181696,
  "frames_improved": 12
}
```
### 2404-06-1  (prep 0.16s)
```
{
  "n": 37,
  "median_total": 0.03606557435834507,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.14438755398736616
    },
    {
      "stem": "DSC_0015",
      "total": 0.12416919733597198
    },
    {
      "stem": "DSC_0033",
      "total": 0.11851661957181864
    },
    {
      "stem": "DSC_0010",
      "total": 0.08708577179339999
    },
    {
      "stem": "DSC_0034",
      "total": 0.0807524943377731
    }
  ],
  "median_base_total": 0.031153505992045392,
  "frames_improved": 12
}
```
### 2406-07-1  (prep 0.18s)
```
{
  "n": 37,
  "median_total": 0.027209211999687274,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.1665942753457628
    },
    {
      "stem": "DSC_0012",
      "total": 0.1333036504235043
    },
    {
      "stem": "DSC_0011",
      "total": 0.09521074918869003
    },
    {
      "stem": "DSC_0018",
      "total": 0.08104114700061882
    },
    {
      "stem": "DSC_0022",
      "total": 0.05944259802535828
    }
  ],
  "median_base_total": 0.02533880842051585,
  "frames_improved": 16
}
```
### 2410-1  (prep 0.17s)
```
{
  "n": 39,
  "median_total": 0.07440518345169977,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.20821610709414706
    },
    {
      "stem": "DSC_0005",
      "total": 0.1933509758625034
    },
    {
      "stem": "DSC_0004",
      "total": 0.18733487308886473
    },
    {
      "stem": "DSC_0034",
      "total": 0.17716432605038826
    },
    {
      "stem": "DSC_0007",
      "total": 0.16128396423924135
    }
  ],
  "median_base_total": 0.047758949041889896,
  "frames_improved": 7
}
```
### 2506-1  (prep 0.18s)
```
{
  "n": 38,
  "median_total": 0.034905800600857656,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.12034183978902278
    },
    {
      "stem": "DSC_0029",
      "total": 0.1090159503980941
    },
    {
      "stem": "DSC_0012",
      "total": 0.10064599026961506
    },
    {
      "stem": "DSC_0024",
      "total": 0.08797324518336948
    },
    {
      "stem": "DSC_0008",
      "total": 0.08595908223754177
    }
  ],
  "median_base_total": 0.014570584597919167,
  "frames_improved": 7
}
```
### 2510-11-1  (prep 0.2s)
```
{
  "n": 38,
  "median_total": 0.03287590649929109,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.07578157589365588
    },
    {
      "stem": "DSC_0005",
      "total": 0.07357591117258297
    },
    {
      "stem": "DSC_0026",
      "total": 0.06227218286627351
    },
    {
      "stem": "DSC_0004",
      "total": 0.05663845412615268
    },
    {
      "stem": "DSC_0040",
      "total": 0.05634254961187157
    }
  ],
  "median_base_total": 0.02175345647225965,
  "frames_improved": 9
}
```
### 2511-12-1  (prep 0.17s)
```
{
  "n": 37,
  "median_total": 0.03840558701061217,
  "worst_frames": [
    {
      "stem": "DSC_0032",
      "total": 0.06974377070520314
    },
    {
      "stem": "DSC_0019",
      "total": 0.0651049330389066
    },
    {
      "stem": "DSC_0002",
      "total": 0.06383128442962831
    },
    {
      "stem": "DSC_0020",
      "total": 0.06350149170992146
    },
    {
      "stem": "DSC_0029",
      "total": 0.0599344753590921
    }
  ],
  "median_base_total": 0.02245942419401546,
  "frames_improved": 11
}
```
### 2512-2601-1  (prep 0.19s)
```
{
  "n": 37,
  "median_total": 0.04022486744535476,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.20085694654820255
    },
    {
      "stem": "DSC_0009",
      "total": 0.15217743465998257
    },
    {
      "stem": "DSC_0034",
      "total": 0.1396148317071051
    },
    {
      "stem": "DSC_0016",
      "total": 0.12840442771810234
    },
    {
      "stem": "DSC_0037",
      "total": 0.12496191722790673
    }
  ],
  "median_base_total": 0.03589811708083646,
  "frames_improved": 7
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.2082 | 0.1865 | 0.0410 | 0.0108 | 0.0000 | False | 0.1410 | 0.0000 | 0.0672 | 0.2946 |
| 2512-2601-1 | DSC_0008 | 0.2009 | 0.2004 | 0.0116 | 0.0002 | 0.0042 | False | 0.1495 | 0.0042 | 0.0514 | 0.2305 |
| 2410-1 | DSC_0005 | 0.1934 | 0.1819 | 0.0203 | 0.0119 | 0.0000 | False | 0.1338 | 0.0000 | 0.0596 | 0.2313 |
| 2410-1 | DSC_0004 | 0.1873 | 0.1775 | 0.0176 | 0.0191 | 0.0000 | False | 0.1295 | 0.0000 | 0.0578 | 0.2243 |
| 2410-1 | DSC_0034 | 0.1772 | 0.1599 | 0.0338 | 0.0208 | 0.0000 | False | 0.1238 | 0.0000 | 0.0534 | 0.2194 |
| 2406-07-1 | DSC_0013 | 0.1666 | 0.1728 | 0.0201 | 0.0044 | 0.0000 | False | 0.1374 | 0.0000 | 0.0292 | 0.1042 |
| 2410-1 | DSC_0007 | 0.1613 | 0.1550 | 0.0092 | 0.0255 | 0.0000 | False | 0.0950 | 0.0000 | 0.0663 | 0.1882 |
| 2512-2601-1 | DSC_0009 | 0.1522 | 0.1542 | 0.0155 | 0.0023 | 0.0000 | False | 0.1259 | 0.0000 | 0.0263 | 0.1938 |
| 2410-1 | DSC_0027 | 0.1519 | 0.1361 | 0.0339 | 0.0193 | 0.0000 | False | 0.1563 | 0.0000 | -0.0044 | 0.2464 |
| 2410-1 | DSC_0036 | 0.1514 | 0.1368 | 0.0312 | 0.0169 | 0.0000 | False | 0.0592 | 0.0000 | 0.0921 | 0.2079 |
| 2410-1 | DSC_0035 | 0.1494 | 0.1318 | 0.0388 | 0.0226 | 0.0000 | False | 0.0799 | 0.0000 | 0.0695 | 0.1993 |
| 2404-06-1 | DSC_0016 | 0.1444 | 0.1482 | 0.0087 | 0.0232 | 0.0000 | False | 0.1287 | 0.0000 | 0.0157 | 0.1406 |
| 2512-2601-1 | DSC_0034 | 0.1396 | 0.1455 | 0.0085 | 0.0128 | 0.0001 | False | 0.0983 | 0.0001 | 0.0413 | 0.1777 |
| 2406-07-1 | DSC_0012 | 0.1333 | 0.1415 | 0.0205 | 0.0027 | 0.0000 | False | 0.1133 | 0.0000 | 0.0200 | 0.0952 |
| 2410-1 | DSC_0032 | 0.1309 | 0.1204 | 0.0202 | 0.0209 | 0.0000 | False | 0.0853 | 0.0000 | 0.0456 | 0.1583 |
