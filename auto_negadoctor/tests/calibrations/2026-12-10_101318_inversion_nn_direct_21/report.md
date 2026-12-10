# Calibration session — inversion_nn_direct

- comment: Rebuild the fold models of nn_direct_09Dec2026's training session on the GT it had (user, 2026-12-10: score old and new model held out on the NEW GT)
- created: 2026-12-10T09:56:45
- git commit: 5f3ead4
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: refold(2026-12-09_111930_inversion_nn_direct_11, base=chain_09Dec2026_4_crop_bw)
- base preset: chain_09Dec2026_4_crop_bw (vignette: vignette_05Dec2026 · film_base: nn_base_09Dec2026 · crop: nn_crop_bw_09Dec2026 · inversion: nn_direct_06Dec2026)
- wall time: 993.21s (prep 220.57s)
- objective: 0.0282 (baseline: the base preset's own result) -> 0.0335 (this session)

### Rebuilt the fold models of `2026-12-09_111930_inversion_nn_direct_11`

Its own config + base preset, the ground truth as of 2026-12-09T10:59:58; recorded vs rebuilt held-out `median_total` per roll:

| roll | recorded | rebuilt | |Δ| | ground truth |
|---|---|---|---|---|
| 2305-1 | 0.0321 | 0.0321 | 0.0000 | same |
| 2404-06-1 | 0.0355 | 0.0355 | 0.0000 | same |
| 2406-07-1 | 0.0323 | 0.0323 | 0.0000 | same |
| 2410-1 | 0.0668 | 0.0668 | 0.0000 | same |
| 2506-1 | 0.0287 | 0.0287 | 0.0000 | same |
| 2510-11-1 | 0.0286 | 0.0286 | 0.0000 | same |
| 2511-12-1 | 0.0279 | 0.0279 | 0.0000 | same |
| 2512-2601-1 | 0.0387 | 0.0387 | 0.0000 | same |
| 1905-1 (B&W) | 0.0366 | 0.0366 | 0.0000 | same |
| 2209-3 (B&W) | 0.0232 | 0.0232 | 0.0000 | same |
| 2306-07-1 (B&W) | 0.0145 | 0.0145 | 0.0000 | same |
| 2308-10-1 (B&W) | 0.0179 | 0.0179 | 0.0000 | same |

**The fold models stand for that session's: verdicts on its model now score them on today's ground truth (§).**

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_09Dec2026_4_crop_bw` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0251 | 0.0446 | 0.0321 | +0.0069 | 9/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0266 | 0.0440 | 0.0355 | +0.0089 | 11/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0218 | 0.0354 | 0.0323 | +0.0106 | 9/37 | 0 / 0 |
| 2410-1 | 39 | 0.0722 | 0.0842 | 0.0668 | -0.0054 | 29/39 | 0 / 0 |
| 2506-1 | 38 | 0.0191 | 0.0343 | 0.0287 | +0.0096 | 10/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0222 | 0.0513 | 0.0286 | +0.0064 | 11/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0289 | 0.0371 | 0.0279 | -0.0010 | 23/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0475 | 0.0661 | 0.0387 | -0.0088 | 16/37 | 0 / 0 |

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2305-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest ad6e58861d51b30b -> 4552d97f21531815)
- 2404-06-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest b155618e1728f3cb -> d56bbf646996ab3b)
- 2406-07-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest 1fb50b208e36a980 -> c825bc479e47bdf3)
- 2506-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest 907d218a241c99fa -> 800c712315532c45)
- 2510-11-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest 8078371e1f0462d9 -> d1d7df3986fc2f4f)
- 2511-12-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest c97b5a331fc77254 -> bfcce299284e0683)
- 2512-2601-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest 3a2201a1dd23449d -> f3059cf378da3efb)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 3/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0034.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3264 | 0.3344 |
| wb_high | 0.0245 | 0.0307 |
| D_max | 0.0015 | 0.0151 |
| offset | 0.0005 | 0.0041 |
| black | 0.0346 | 0.0531 |
| exposure | 0.0310 | 0.0579 |
| gamma | 0.2351 | 0.2421 |
| soft_clip | 0.0024 | 0.0092 |

### Black & white rolls — the B&W look (`prior_bw`)

146 GT frames over 4 B&W roll(s) (1905-1, 2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 0.0384 | 0.0366 | -0.0018 | 18/37 | 0 / 0 |
| 2209-3 | 37 | 0.0251 | 0.0232 | -0.0019 | 22/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0147 | 0.0145 | -0.0002 | 16/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0205 | 0.0179 | -0.0026 | 18/38 | 0 / 0 |

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 1905-1: 2026-12-05_235325_inversion_nn_direct_08: its ground truth changed since that session (digest e1fa73c97b0db097 -> 7451d3f982580c00)
- 2209-3: 2026-12-05_235325_inversion_nn_direct_08: its ground truth changed since that session (digest f377a9f0307be28e -> 3add459340493dcb)
- 2306-07-1: 2026-12-05_235325_inversion_nn_direct_08: its ground truth changed since that session (digest 3328d9242ceaed20 -> 5293068cf154095d)
- 2308-10-1: 2026-12-05_235325_inversion_nn_direct_08: its ground truth changed since that session (digest a7222a79a74d1bb2 -> 201eebc3c51df298)

**B&W verdict: ADOPT** — the B&W prior beats the baseline B&W inversion on 4/4 held-out B&W rolls (needs 3), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 4 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.88, soft_clip 0.750, tone 0.2365 / 1.0348 — written to the model (`prior_bw`): darktable runs B&W rolls on it.


## Aggregate (all rolls)

- median_total: 0.0335
- median_base_total: 0.0282
- median_delta: 0.0037
- frames_improved: 118
- median_luma: 0.0300
- median_color: 0.0108
- median_hi999: 0.0098
- max_clip: 0.0042
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 302
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 20.12s)
```
{
  "n": 39,
  "median_total": 0.032072869869410464,
  "worst_frames": [
    {
      "stem": "DSC_0018",
      "total": 0.10462476736506769
    },
    {
      "stem": "DSC_0017",
      "total": 0.09731152058642094
    },
    {
      "stem": "DSC_0003",
      "total": 0.0831670785196575
    },
    {
      "stem": "DSC_0007",
      "total": 0.06889399293541451
    },
    {
      "stem": "DSC_0002",
      "total": 0.06880224357290103
    }
  ],
  "median_base_total": 0.025148539362931186,
  "frames_improved": 9
}
```
### 2404-06-1  (prep 17.8s)
```
{
  "n": 37,
  "median_total": 0.03553639666640992,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.13367713162555908
    },
    {
      "stem": "DSC_0033",
      "total": 0.13350393556077422
    },
    {
      "stem": "DSC_0015",
      "total": 0.11182637537942025
    },
    {
      "stem": "DSC_0034",
      "total": 0.09168617146135975
    },
    {
      "stem": "DSC_0035",
      "total": 0.08908187857837124
    }
  ],
  "median_base_total": 0.026598775779091786,
  "frames_improved": 11
}
```
### 2406-07-1  (prep 17.82s)
```
{
  "n": 37,
  "median_total": 0.0323207455907998,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.15153583696287865
    },
    {
      "stem": "DSC_0012",
      "total": 0.1253501264302166
    },
    {
      "stem": "DSC_0011",
      "total": 0.09831742823809382
    },
    {
      "stem": "DSC_0003",
      "total": 0.08048878703206036
    },
    {
      "stem": "DSC_0018",
      "total": 0.07564660627157781
    }
  ],
  "median_base_total": 0.021757831320428578,
  "frames_improved": 9
}
```
### 2410-1  (prep 18.37s)
```
{
  "n": 39,
  "median_total": 0.06678588037808303,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.19052947284978042
    },
    {
      "stem": "DSC_0005",
      "total": 0.1619800979104082
    },
    {
      "stem": "DSC_0004",
      "total": 0.1568643765301105
    },
    {
      "stem": "DSC_0034",
      "total": 0.15659279839277182
    },
    {
      "stem": "DSC_0013",
      "total": 0.1377398265742776
    }
  ],
  "median_base_total": 0.0721622929130525,
  "frames_improved": 29
}
```
### 2506-1  (prep 18.56s)
```
{
  "n": 38,
  "median_total": 0.02867800108831465,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.12346659591176012
    },
    {
      "stem": "DSC_0008",
      "total": 0.11523793863020304
    },
    {
      "stem": "DSC_0017",
      "total": 0.09953557271423803
    },
    {
      "stem": "DSC_0024",
      "total": 0.09612994941838919
    },
    {
      "stem": "DSC_0012",
      "total": 0.0924691790535533
    }
  ],
  "median_base_total": 0.01907153132053986,
  "frames_improved": 10
}
```
### 2510-11-1  (prep 18.72s)
```
{
  "n": 38,
  "median_total": 0.02857044755912975,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.08248394010944095
    },
    {
      "stem": "DSC_0004",
      "total": 0.07946750415939959
    },
    {
      "stem": "DSC_0005",
      "total": 0.07756696388729234
    },
    {
      "stem": "DSC_0026",
      "total": 0.061551732384827335
    },
    {
      "stem": "DSC_0019",
      "total": 0.06093267399414714
    }
  ],
  "median_base_total": 0.02220255137892421,
  "frames_improved": 11
}
```
### 2511-12-1  (prep 17.73s)
```
{
  "n": 37,
  "median_total": 0.027940702361689922,
  "worst_frames": [
    {
      "stem": "DSC_0030",
      "total": 0.07052802746655494
    },
    {
      "stem": "DSC_0002",
      "total": 0.06922539884997043
    },
    {
      "stem": "DSC_0015",
      "total": 0.0683508536847215
    },
    {
      "stem": "DSC_0032",
      "total": 0.06413232376248174
    },
    {
      "stem": "DSC_0026",
      "total": 0.06209508563921198
    }
  ],
  "median_base_total": 0.028914310780367686,
  "frames_improved": 23
}
```
### 2512-2601-1  (prep 17.88s)
```
{
  "n": 37,
  "median_total": 0.03870315520420242,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.1581851379183458
    },
    {
      "stem": "DSC_0009",
      "total": 0.1503123981129395
    },
    {
      "stem": "DSC_0001",
      "total": 0.12576561502693362
    },
    {
      "stem": "DSC_0016",
      "total": 0.12476951156014866
    },
    {
      "stem": "DSC_0034",
      "total": 0.11136880901258216
    }
  ],
  "median_base_total": 0.047455720245312395,
  "frames_improved": 16
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.1905 | 0.1724 | 0.0346 | 0.0110 | 0.0000 | False | 0.2044 | 0.0000 | -0.0139 | 0.2946 |
| 2410-1 | DSC_0005 | 0.1620 | 0.1531 | 0.0167 | 0.0134 | 0.0000 | False | 0.1789 | 0.0000 | -0.0169 | 0.2313 |
| 2512-2601-1 | DSC_0008 | 0.1582 | 0.1587 | 0.0014 | 0.0001 | 0.0042 | False | 0.1768 | 0.0042 | -0.0186 | 0.2305 |
| 2410-1 | DSC_0004 | 0.1569 | 0.1494 | 0.0141 | 0.0198 | 0.0000 | False | 0.1737 | 0.0000 | -0.0168 | 0.2243 |
| 2410-1 | DSC_0034 | 0.1566 | 0.1427 | 0.0282 | 0.0204 | 0.0000 | False | 0.1747 | 0.0000 | -0.0181 | 0.2194 |
| 2406-07-1 | DSC_0013 | 0.1515 | 0.1561 | 0.0140 | 0.0036 | 0.0000 | False | 0.1371 | 0.0000 | 0.0144 | 0.1042 |
| 2512-2601-1 | DSC_0009 | 0.1503 | 0.1525 | 0.0059 | 0.0004 | 0.0000 | False | 0.1216 | 0.0000 | 0.0287 | 0.1938 |
| 2410-1 | DSC_0013 | 0.1377 | 0.1389 | 0.0035 | 0.0172 | 0.0000 | False | 0.1570 | 0.0000 | -0.0192 | 0.1256 |
| 2404-06-1 | DSC_0016 | 0.1337 | 0.1361 | 0.0096 | 0.0190 | 0.0000 | False | 0.1316 | 0.0000 | 0.0021 | 0.1406 |
| 2404-06-1 | DSC_0033 | 0.1335 | 0.1433 | 0.0202 | 0.0055 | 0.0000 | False | 0.1390 | 0.0000 | -0.0055 | 0.0927 |
| 2410-1 | DSC_0007 | 0.1315 | 0.1332 | 0.0026 | 0.0268 | 0.0000 | False | 0.1445 | 0.0000 | -0.0131 | 0.1882 |
| 2410-1 | DSC_0027 | 0.1306 | 0.1192 | 0.0245 | 0.0192 | 0.0000 | False | 0.1456 | 0.0000 | -0.0149 | 0.2464 |
| 2512-2601-1 | DSC_0001 | 0.1258 | 0.1209 | 0.0109 | 0.0327 | 0.0000 | False | 0.0856 | 0.0000 | 0.0402 | 0.1045 |
| 2406-07-1 | DSC_0012 | 0.1254 | 0.1334 | 0.0181 | 0.0020 | 0.0000 | False | 0.1151 | 0.0000 | 0.0103 | 0.0952 |
| 2512-2601-1 | DSC_0016 | 0.1248 | 0.1204 | 0.0134 | 0.0268 | 0.0000 | False | 0.0771 | 0.0000 | 0.0477 | 0.0777 |
