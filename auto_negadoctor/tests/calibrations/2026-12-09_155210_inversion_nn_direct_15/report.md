# Calibration session — inversion_nn_direct

- comment: Hidden-layer sweep phase 2: hidden 16 with stronger regularization (dropout 0.3 -> 0.5, weight decay 0.1 -> 0.5); phase 1 (sessions _12 / _13 / _14: hidden 16 / 8 / 32) lost 1/8, 1/8, 2/8 with a growing train / held-out gap. Verdict only (no final fit).
- created: 2026-12-09T15:37:10
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=16, tone=anchored, wb_gray=1, base=chain_09Dec2026)
- base preset: chain_09Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_09Dec2026)
- wall time: 900.06s (prep 3.18s)
- objective: 0.0259 (baseline: the base preset's own result) -> 0.0361 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [16], dropout 0.5/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.5, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0321 † | 0.0446 | 0.0352 | +0.0032 | 7/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0355 † | 0.0440 | 0.0379 | +0.0024 | 7/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0323 † | 0.0354 | 0.0265 | -0.0058 | 15/37 | 0 / 0 |
| 2410-1 | 39 | 0.0668 † | 0.0842 | 0.0678 | +0.0010 | 7/39 | 0 / 0 |
| 2506-1 | 38 | 0.0287 † | 0.0343 | 0.0275 | -0.0012 | 7/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0286 † | 0.0513 | 0.0335 | +0.0050 | 6/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0279 † | 0.0371 | 0.0319 | +0.0040 | 12/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0387 † | 0.0661 | 0.0439 | +0.0052 | 5/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0261)
- 2404-06-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0312)
- 2406-07-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0253)
- 2410-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0478)
- 2506-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0146)
- 2510-11-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0218)
- 2511-12-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0225)
- 2512-2601-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0359)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 2/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0017.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3426 | 0.3286 |
| wb_high | 0.0250 | 0.0415 |
| D_max | 0.0071 | 0.0310 |
| offset | 0.0026 | 0.0334 |
| black | 0.0385 | 0.1059 |
| exposure | 0.0491 | 0.0993 |
| gamma | 0.2488 | 0.2842 |
| soft_clip | 0.0083 | 0.0092 |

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

- median_total: 0.0361
- median_base_total: 0.0259
- median_delta: 0.0076
- frames_improved: 66
- median_luma: 0.0326
- median_color: 0.0122
- median_hi999: 0.0110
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
  "median_total": 0.03524392922047368,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.094631188934635
    },
    {
      "stem": "DSC_0018",
      "total": 0.09396886125497528
    },
    {
      "stem": "DSC_0003",
      "total": 0.08056367961512144
    },
    {
      "stem": "DSC_0039",
      "total": 0.07837594094750806
    },
    {
      "stem": "DSC_0015",
      "total": 0.06666691073485932
    }
  ],
  "median_base_total": 0.026111246436181696,
  "frames_improved": 7
}
```
### 2404-06-1  (prep 0.18s)
```
{
  "n": 37,
  "median_total": 0.03790325059949384,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.1420581888918198
    },
    {
      "stem": "DSC_0015",
      "total": 0.12209023086306918
    },
    {
      "stem": "DSC_0033",
      "total": 0.11683583021159132
    },
    {
      "stem": "DSC_0010",
      "total": 0.09402536018541574
    },
    {
      "stem": "DSC_0034",
      "total": 0.07702062289886184
    }
  ],
  "median_base_total": 0.031153505992045392,
  "frames_improved": 7
}
```
### 2406-07-1  (prep 0.19s)
```
{
  "n": 37,
  "median_total": 0.02652154317170656,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.15527901504052588
    },
    {
      "stem": "DSC_0012",
      "total": 0.1290070991472709
    },
    {
      "stem": "DSC_0011",
      "total": 0.0903124638062216
    },
    {
      "stem": "DSC_0018",
      "total": 0.08377428938175384
    },
    {
      "stem": "DSC_0003",
      "total": 0.06074461356483302
    }
  ],
  "median_base_total": 0.02533880842051585,
  "frames_improved": 15
}
```
### 2410-1  (prep 0.17s)
```
{
  "n": 39,
  "median_total": 0.06777502353347896,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.2152940894057426
    },
    {
      "stem": "DSC_0005",
      "total": 0.19372299370096488
    },
    {
      "stem": "DSC_0004",
      "total": 0.18699661487916808
    },
    {
      "stem": "DSC_0034",
      "total": 0.1747829685897456
    },
    {
      "stem": "DSC_0027",
      "total": 0.16556528150679203
    }
  ],
  "median_base_total": 0.047758949041889896,
  "frames_improved": 7
}
```
### 2506-1  (prep 0.19s)
```
{
  "n": 38,
  "median_total": 0.02745247320948203,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.11667484940710914
    },
    {
      "stem": "DSC_0017",
      "total": 0.1104541537667495
    },
    {
      "stem": "DSC_0012",
      "total": 0.09368735445030445
    },
    {
      "stem": "DSC_0008",
      "total": 0.08678542821165391
    },
    {
      "stem": "DSC_0024",
      "total": 0.08619934707045777
    }
  ],
  "median_base_total": 0.014570584597919167,
  "frames_improved": 7
}
```
### 2510-11-1  (prep 0.18s)
```
{
  "n": 38,
  "median_total": 0.03353619358091005,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.079269706915297
    },
    {
      "stem": "DSC_0005",
      "total": 0.07778989645795792
    },
    {
      "stem": "DSC_0004",
      "total": 0.07110983308342915
    },
    {
      "stem": "DSC_0026",
      "total": 0.06962166240719973
    },
    {
      "stem": "DSC_0040",
      "total": 0.06336532044498593
    }
  ],
  "median_base_total": 0.02175345647225965,
  "frames_improved": 6
}
```
### 2511-12-1  (prep 0.17s)
```
{
  "n": 37,
  "median_total": 0.03191905210285553,
  "worst_frames": [
    {
      "stem": "DSC_0002",
      "total": 0.06553205759749313
    },
    {
      "stem": "DSC_0032",
      "total": 0.06539889768718027
    },
    {
      "stem": "DSC_0003",
      "total": 0.0586174120244291
    },
    {
      "stem": "DSC_0020",
      "total": 0.056236010233247
    },
    {
      "stem": "DSC_0029",
      "total": 0.05273385556540925
    }
  ],
  "median_base_total": 0.02245942419401546,
  "frames_improved": 12
}
```
### 2512-2601-1  (prep 0.2s)
```
{
  "n": 37,
  "median_total": 0.0439401210370132,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.20074588778997746
    },
    {
      "stem": "DSC_0009",
      "total": 0.14605395468575835
    },
    {
      "stem": "DSC_0034",
      "total": 0.13212791295146026
    },
    {
      "stem": "DSC_0037",
      "total": 0.12455340511068637
    },
    {
      "stem": "DSC_0013",
      "total": 0.1212047589030792
    }
  ],
  "median_base_total": 0.03589811708083646,
  "frames_improved": 5
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.2153 | 0.1913 | 0.0457 | 0.0115 | 0.0000 | False | 0.1410 | 0.0000 | 0.0743 | 0.2946 |
| 2512-2601-1 | DSC_0008 | 0.2007 | 0.2017 | 0.0192 | 0.0002 | 0.0042 | False | 0.1495 | 0.0042 | 0.0513 | 0.2305 |
| 2410-1 | DSC_0005 | 0.1937 | 0.1817 | 0.0217 | 0.0115 | 0.0000 | False | 0.1338 | 0.0000 | 0.0599 | 0.2313 |
| 2410-1 | DSC_0004 | 0.1870 | 0.1768 | 0.0185 | 0.0187 | 0.0000 | False | 0.1295 | 0.0000 | 0.0575 | 0.2243 |
| 2410-1 | DSC_0034 | 0.1748 | 0.1581 | 0.0330 | 0.0210 | 0.0000 | False | 0.1238 | 0.0000 | 0.0510 | 0.2194 |
| 2410-1 | DSC_0027 | 0.1656 | 0.1470 | 0.0381 | 0.0202 | 0.0000 | False | 0.1563 | 0.0000 | 0.0092 | 0.2464 |
| 2410-1 | DSC_0007 | 0.1601 | 0.1526 | 0.0108 | 0.0251 | 0.0000 | False | 0.0950 | 0.0000 | 0.0651 | 0.1882 |
| 2410-1 | DSC_0036 | 0.1600 | 0.1438 | 0.0345 | 0.0178 | 0.0000 | False | 0.0592 | 0.0000 | 0.1007 | 0.2079 |
| 2406-07-1 | DSC_0013 | 0.1553 | 0.1611 | 0.0187 | 0.0052 | 0.0000 | False | 0.1374 | 0.0000 | 0.0179 | 0.1042 |
| 2410-1 | DSC_0035 | 0.1541 | 0.1354 | 0.0409 | 0.0230 | 0.0000 | False | 0.0799 | 0.0000 | 0.0742 | 0.1993 |
| 2512-2601-1 | DSC_0009 | 0.1461 | 0.1493 | 0.0202 | 0.0024 | 0.0000 | False | 0.1259 | 0.0000 | 0.0202 | 0.1938 |
| 2404-06-1 | DSC_0016 | 0.1421 | 0.1478 | 0.0119 | 0.0228 | 0.0000 | False | 0.1287 | 0.0000 | 0.0134 | 0.1406 |
| 2410-1 | DSC_0013 | 0.1364 | 0.1357 | 0.0032 | 0.0174 | 0.0000 | False | 0.1142 | 0.0000 | 0.0222 | 0.1256 |
| 2512-2601-1 | DSC_0034 | 0.1321 | 0.1385 | 0.0111 | 0.0118 | 0.0001 | False | 0.0983 | 0.0001 | 0.0338 | 0.1777 |
| 2406-07-1 | DSC_0012 | 0.1290 | 0.1356 | 0.0174 | 0.0036 | 0.0000 | False | 0.1133 | 0.0000 | 0.0157 | 0.0952 |
