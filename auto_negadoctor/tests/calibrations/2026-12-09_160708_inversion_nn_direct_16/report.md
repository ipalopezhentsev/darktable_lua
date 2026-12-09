# Calibration session — inversion_nn_direct

- comment: Hidden-layer sweep phase 2: hidden 32 with stronger regularization (dropout 0.3 -> 0.5, weight decay 0.1 -> 0.5); phase 1 (sessions _12 / _13 / _14: hidden 16 / 8 / 32) lost 1/8, 1/8, 2/8 with a growing train / held-out gap. Verdict only (no final fit).
- created: 2026-12-09T15:52:11
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=32, tone=anchored, wb_gray=1, base=chain_09Dec2026)
- base preset: chain_09Dec2026 (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_09Dec2026)
- wall time: 896.33s (prep 3.19s)
- objective: 0.0259 (baseline: the base preset's own result) -> 0.0361 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [32], dropout 0.5/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.5, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0321 † | 0.0446 | 0.0317 | -0.0004 | 8/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0355 † | 0.0440 | 0.0355 | -0.0001 | 11/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0323 † | 0.0354 | 0.0282 | -0.0041 | 14/37 | 0 / 0 |
| 2410-1 | 39 | 0.0668 † | 0.0842 | 0.0694 | +0.0026 | 6/39 | 0 / 0 |
| 2506-1 | 38 | 0.0287 † | 0.0343 | 0.0323 | +0.0036 | 7/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0286 † | 0.0513 | 0.0319 | +0.0033 | 7/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0279 † | 0.0371 | 0.0360 | +0.0081 | 13/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0387 † | 0.0661 | 0.0421 | +0.0034 | 6/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0261)
- 2404-06-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0312)
- 2406-07-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0253)
- 2410-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0478)
- 2506-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0146)
- 2510-11-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0218)
- 2511-12-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0225)
- 2512-2601-1: from `2026-12-09_111930_inversion_nn_direct_11` (live in-sample 0.0359)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 3/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0021.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3426 | 0.3385 |
| wb_high | 0.0250 | 0.0379 |
| D_max | 0.0071 | 0.0277 |
| offset | 0.0026 | 0.0269 |
| black | 0.0385 | 0.0888 |
| exposure | 0.0491 | 0.0804 |
| gamma | 0.2488 | 0.2747 |
| soft_clip | 0.0083 | 0.0093 |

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
- frames_improved: 72
- median_luma: 0.0330
- median_color: 0.0119
- median_hi999: 0.0107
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
  "median_total": 0.03169518753803654,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.09471233916395565
    },
    {
      "stem": "DSC_0018",
      "total": 0.09197929737125131
    },
    {
      "stem": "DSC_0003",
      "total": 0.07861618456198509
    },
    {
      "stem": "DSC_0039",
      "total": 0.06748690948598694
    },
    {
      "stem": "DSC_0015",
      "total": 0.06356390027598811
    }
  ],
  "median_base_total": 0.026111246436181696,
  "frames_improved": 8
}
```
### 2404-06-1  (prep 0.2s)
```
{
  "n": 37,
  "median_total": 0.03546214993294737,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.14151386220883805
    },
    {
      "stem": "DSC_0015",
      "total": 0.12123251155753094
    },
    {
      "stem": "DSC_0033",
      "total": 0.11724285369044685
    },
    {
      "stem": "DSC_0010",
      "total": 0.09059801635156668
    },
    {
      "stem": "DSC_0034",
      "total": 0.08050628364889197
    }
  ],
  "median_base_total": 0.031153505992045392,
  "frames_improved": 11
}
```
### 2406-07-1  (prep 0.2s)
```
{
  "n": 37,
  "median_total": 0.02824047971654216,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.16110149724678943
    },
    {
      "stem": "DSC_0012",
      "total": 0.12974059225854578
    },
    {
      "stem": "DSC_0011",
      "total": 0.09481110527971827
    },
    {
      "stem": "DSC_0018",
      "total": 0.08222924162848788
    },
    {
      "stem": "DSC_0003",
      "total": 0.06185010127272217
    }
  ],
  "median_base_total": 0.02533880842051585,
  "frames_improved": 14
}
```
### 2410-1  (prep 0.16s)
```
{
  "n": 39,
  "median_total": 0.06938456984910658,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.21017958102283385
    },
    {
      "stem": "DSC_0005",
      "total": 0.19241037812909922
    },
    {
      "stem": "DSC_0004",
      "total": 0.18596401334590285
    },
    {
      "stem": "DSC_0034",
      "total": 0.17525261638080214
    },
    {
      "stem": "DSC_0027",
      "total": 0.15906986495037256
    }
  ],
  "median_base_total": 0.047758949041889896,
  "frames_improved": 6
}
```
### 2506-1  (prep 0.22s)
```
{
  "n": 38,
  "median_total": 0.03226892874383966,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.11778003160795804
    },
    {
      "stem": "DSC_0029",
      "total": 0.11319757637061371
    },
    {
      "stem": "DSC_0012",
      "total": 0.0973269638768361
    },
    {
      "stem": "DSC_0008",
      "total": 0.08994776405856868
    },
    {
      "stem": "DSC_0024",
      "total": 0.08973417759703443
    }
  ],
  "median_base_total": 0.014570584597919167,
  "frames_improved": 7
}
```
### 2510-11-1  (prep 0.19s)
```
{
  "n": 38,
  "median_total": 0.031904599099673366,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.07851682934070676
    },
    {
      "stem": "DSC_0005",
      "total": 0.07682301189496599
    },
    {
      "stem": "DSC_0004",
      "total": 0.06620666245728081
    },
    {
      "stem": "DSC_0026",
      "total": 0.06351074485711762
    },
    {
      "stem": "DSC_0040",
      "total": 0.05905046462090383
    }
  ],
  "median_base_total": 0.02175345647225965,
  "frames_improved": 7
}
```
### 2511-12-1  (prep 0.16s)
```
{
  "n": 37,
  "median_total": 0.03603330121487184,
  "worst_frames": [
    {
      "stem": "DSC_0032",
      "total": 0.06793241236314126
    },
    {
      "stem": "DSC_0002",
      "total": 0.0666730771236848
    },
    {
      "stem": "DSC_0017",
      "total": 0.060419923114073466
    },
    {
      "stem": "DSC_0003",
      "total": 0.06039806945895585
    },
    {
      "stem": "DSC_0029",
      "total": 0.057598823096012386
    }
  ],
  "median_base_total": 0.02245942419401546,
  "frames_improved": 13
}
```
### 2512-2601-1  (prep 0.17s)
```
{
  "n": 37,
  "median_total": 0.04208336832851614,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.20013243266279526
    },
    {
      "stem": "DSC_0009",
      "total": 0.15009434402725055
    },
    {
      "stem": "DSC_0034",
      "total": 0.13621346410766577
    },
    {
      "stem": "DSC_0037",
      "total": 0.1238541224184068
    },
    {
      "stem": "DSC_0016",
      "total": 0.1231984714346001
    }
  ],
  "median_base_total": 0.03589811708083646,
  "frames_improved": 6
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.2102 | 0.1876 | 0.0434 | 0.0110 | 0.0000 | False | 0.1410 | 0.0000 | 0.0691 | 0.2946 |
| 2512-2601-1 | DSC_0008 | 0.2001 | 0.1998 | 0.0151 | 0.0002 | 0.0042 | False | 0.1495 | 0.0042 | 0.0507 | 0.2305 |
| 2410-1 | DSC_0005 | 0.1924 | 0.1808 | 0.0203 | 0.0115 | 0.0000 | False | 0.1338 | 0.0000 | 0.0586 | 0.2313 |
| 2410-1 | DSC_0004 | 0.1860 | 0.1761 | 0.0173 | 0.0187 | 0.0000 | False | 0.1295 | 0.0000 | 0.0564 | 0.2243 |
| 2410-1 | DSC_0034 | 0.1753 | 0.1586 | 0.0325 | 0.0207 | 0.0000 | False | 0.1238 | 0.0000 | 0.0515 | 0.2194 |
| 2406-07-1 | DSC_0013 | 0.1611 | 0.1672 | 0.0192 | 0.0051 | 0.0000 | False | 0.1374 | 0.0000 | 0.0237 | 0.1042 |
| 2410-1 | DSC_0027 | 0.1591 | 0.1419 | 0.0356 | 0.0198 | 0.0000 | False | 0.1563 | 0.0000 | 0.0027 | 0.2464 |
| 2410-1 | DSC_0007 | 0.1586 | 0.1525 | 0.0091 | 0.0250 | 0.0000 | False | 0.0950 | 0.0000 | 0.0636 | 0.1882 |
| 2410-1 | DSC_0036 | 0.1544 | 0.1393 | 0.0328 | 0.0171 | 0.0000 | False | 0.0592 | 0.0000 | 0.0952 | 0.2079 |
| 2410-1 | DSC_0035 | 0.1507 | 0.1329 | 0.0393 | 0.0226 | 0.0000 | False | 0.0799 | 0.0000 | 0.0708 | 0.1993 |
| 2512-2601-1 | DSC_0009 | 0.1501 | 0.1523 | 0.0162 | 0.0028 | 0.0000 | False | 0.1259 | 0.0000 | 0.0242 | 0.1938 |
| 2404-06-1 | DSC_0016 | 0.1415 | 0.1459 | 0.0099 | 0.0224 | 0.0000 | False | 0.1287 | 0.0000 | 0.0128 | 0.1406 |
| 2512-2601-1 | DSC_0034 | 0.1362 | 0.1422 | 0.0087 | 0.0118 | 0.0001 | False | 0.0983 | 0.0001 | 0.0379 | 0.1777 |
| 2410-1 | DSC_0013 | 0.1359 | 0.1352 | 0.0028 | 0.0166 | 0.0000 | False | 0.1142 | 0.0000 | 0.0217 | 0.1256 |
| 2406-07-1 | DSC_0012 | 0.1297 | 0.1375 | 0.0192 | 0.0029 | 0.0000 | False | 0.1133 | 0.0000 | 0.0165 | 0.0952 |
