# Calibration session — inversion_nn_direct

- comment: Rebuild the fold models of nn_direct_10Dec2026's training session (chain 10Dec2026) â€” and re-score its verdict fairly: nn_direct_09Dec2026's rebuilt fold models on today's GT (§) as the baseline (user, 2026-12-10)
- created: 2026-12-10T10:13:29
- git commit: 5f3ead4
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: refold(2026-12-10_034943_inversion_nn_direct_20, base=chain_10Dec2026_4_crop_bw)
- base preset: chain_10Dec2026_4_crop_bw (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_09Dec2026)
- wall time: 848.79s (prep 4.21s)
- objective: 0.0255 (baseline: the base preset's own result) -> 0.0318 (this session)

### Rebuilt the fold models of `2026-12-10_034943_inversion_nn_direct_20`

Its own config + base preset, the ground truth as of 2026-12-10T03:33:16; recorded vs rebuilt held-out `median_total` per roll:

| roll | recorded | rebuilt | |Δ| | ground truth |
|---|---|---|---|---|
| 2305-1 | 0.0291 | 0.0291 | 0.0000 | same |
| 2404-06-1 | 0.0243 | 0.0243 | 0.0000 | same |
| 2406-07-1 | 0.0307 | 0.0307 | 0.0000 | same |
| 2410-1 | 0.0690 | 0.0690 | 0.0000 | same |
| 2506-1 | 0.0299 | 0.0299 | 0.0000 | same |
| 2510-11-1 | 0.0258 | 0.0258 | 0.0000 | same |
| 2511-12-1 | 0.0289 | 0.0289 | 0.0000 | same |
| 2512-2601-1 | 0.0383 | 0.0383 | 0.0000 | same |
| 1905-1 (B&W) | 0.0416 | 0.0416 | 0.0000 | same |
| 2209-3 (B&W) | 0.0227 | 0.0227 | 0.0000 | same |
| 2306-07-1 (B&W) | 0.0131 | 0.0131 | 0.0000 | same |
| 2308-10-1 (B&W) | 0.0222 | 0.0222 | 0.0000 | same |

**The fold models stand for that session's: verdicts on its model now score them on today's ground truth (§).**

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_10Dec2026_4_crop_bw` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0320 § | 0.0450 | 0.0291 | -0.0029 | 9/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0238 § | 0.0437 | 0.0243 | +0.0005 | 4/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0303 § | 0.0330 | 0.0307 | +0.0004 | 12/37 | 0 / 0 |
| 2410-1 | 39 | 0.0668 § | 0.0834 | 0.0690 | +0.0022 | 9/39 | 0 / 0 |
| 2506-1 | 38 | 0.0282 § | 0.0327 | 0.0299 | +0.0017 | 8/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0265 § | 0.0474 | 0.0258 | -0.0007 | 4/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0277 § | 0.0350 | 0.0289 | +0.0012 | 8/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0387 § | 0.0665 | 0.0383 | -0.0004 | 9/37 | 0 / 0 |

§ held-out baseline on TODAY's ground truth: the base model's own fold model for the roll (trained WITHOUT it) scored on the roll's current ground truth and upstream — the same question the retrain answers:

- 2305-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0261)
- 2404-06-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0198)
- 2406-07-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0266)
- 2410-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0477)
- 2506-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0146)
- 2510-11-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0207)
- 2511-12-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0216)
- 2512-2601-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0359)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 3/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0003.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.2923 | 0.3016 |
| wb_high | 0.0229 | 0.0285 |
| D_max | 0.0065 | 0.0145 |
| offset | 0.0025 | 0.0038 |
| black | 0.0367 | 0.0539 |
| exposure | 0.0469 | 0.0553 |
| gamma | 0.2375 | 0.2315 |
| soft_clip | 0.0075 | 0.0103 |

### Black & white rolls — the B&W look (`prior_bw`)

146 GT frames over 4 B&W roll(s) (1905-1, 2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 0.0449 § | 0.0416 | -0.0032 | 20/37 | 0 / 0 |
| 2209-3 | 37 | 0.0216 § | 0.0227 | +0.0012 | 14/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0135 § | 0.0131 | -0.0004 | 14/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0229 § | 0.0222 | -0.0008 | 14/38 | 0 / 0 |

§ held-out baseline on TODAY's ground truth: the base model's own fold model for the roll (trained WITHOUT it) scored on the roll's current ground truth and upstream — the same question the retrain answers:

- 1905-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0479)
- 2209-3: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0212)
- 2306-07-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0143)
- 2308-10-1: fold model from `2026-12-10_101318_inversion_nn_direct_21` (live in-sample 0.0223)

**B&W verdict: ADOPT** — the B&W prior beats the baseline B&W inversion on 3/4 held-out B&W rolls (needs 3), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 4 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.88, soft_clip 0.750, tone 0.2382 / 1.0372 — written to the model (`prior_bw`): darktable runs B&W rolls on it.


## Aggregate (all rolls)

- median_total: 0.0318
- median_base_total: 0.0255
- median_delta: 0.0057
- frames_improved: 63
- median_luma: 0.0300
- median_color: 0.0099
- median_hi999: 0.0097
- max_clip: 0.0042
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 302
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 0.2s)
```
{
  "n": 39,
  "median_total": 0.029065559904933074,
  "worst_frames": [
    {
      "stem": "DSC_0018",
      "total": 0.10115505272845926
    },
    {
      "stem": "DSC_0017",
      "total": 0.09474874134169485
    },
    {
      "stem": "DSC_0003",
      "total": 0.08333837219517463
    },
    {
      "stem": "DSC_0007",
      "total": 0.06965836000120863
    },
    {
      "stem": "DSC_0002",
      "total": 0.06902143079923038
    }
  ],
  "median_base_total": 0.026061561030605047,
  "frames_improved": 9
}
```
### 2404-06-1  (prep 0.21s)
```
{
  "n": 37,
  "median_total": 0.02425336785486934,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.13316215843620408
    },
    {
      "stem": "DSC_0033",
      "total": 0.13078549221764643
    },
    {
      "stem": "DSC_0015",
      "total": 0.11133312323809837
    },
    {
      "stem": "DSC_0034",
      "total": 0.08928248073750454
    },
    {
      "stem": "DSC_0035",
      "total": 0.08636170745724031
    }
  ],
  "median_base_total": 0.019775647814850677,
  "frames_improved": 4
}
```
### 2406-07-1  (prep 0.21s)
```
{
  "n": 37,
  "median_total": 0.030705740075206808,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.150148387950597
    },
    {
      "stem": "DSC_0012",
      "total": 0.124131827724424
    },
    {
      "stem": "DSC_0011",
      "total": 0.09587985123462302
    },
    {
      "stem": "DSC_0018",
      "total": 0.07695375587434812
    },
    {
      "stem": "DSC_0003",
      "total": 0.07658929750346462
    }
  ],
  "median_base_total": 0.026557557207472052,
  "frames_improved": 12
}
```
### 2410-1  (prep 0.23s)
```
{
  "n": 39,
  "median_total": 0.06898167313476496,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.19006005336205198
    },
    {
      "stem": "DSC_0005",
      "total": 0.16494324085926335
    },
    {
      "stem": "DSC_0004",
      "total": 0.15981617545264606
    },
    {
      "stem": "DSC_0034",
      "total": 0.1585196404207889
    },
    {
      "stem": "DSC_0013",
      "total": 0.13863814779243164
    }
  ],
  "median_base_total": 0.04765237727553661,
  "frames_improved": 9
}
```
### 2506-1  (prep 0.21s)
```
{
  "n": 38,
  "median_total": 0.02989715337353291,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.12677542442657433
    },
    {
      "stem": "DSC_0008",
      "total": 0.11545299106892039
    },
    {
      "stem": "DSC_0017",
      "total": 0.10233096344981514
    },
    {
      "stem": "DSC_0024",
      "total": 0.09643760572912778
    },
    {
      "stem": "DSC_0012",
      "total": 0.09386045347815179
    }
  ],
  "median_base_total": 0.014572914003793111,
  "frames_improved": 8
}
```
### 2510-11-1  (prep 0.25s)
```
{
  "n": 38,
  "median_total": 0.025815359290546534,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.08258524144122391
    },
    {
      "stem": "DSC_0004",
      "total": 0.08000095198544
    },
    {
      "stem": "DSC_0005",
      "total": 0.0783706454606077
    },
    {
      "stem": "DSC_0008",
      "total": 0.05682940050717187
    },
    {
      "stem": "DSC_0026",
      "total": 0.05638228297732293
    }
  ],
  "median_base_total": 0.020695734296264735,
  "frames_improved": 4
}
```
### 2511-12-1  (prep 0.26s)
```
{
  "n": 37,
  "median_total": 0.028943145894955946,
  "worst_frames": [
    {
      "stem": "DSC_0030",
      "total": 0.07067548339307302
    },
    {
      "stem": "DSC_0015",
      "total": 0.06932973599563991
    },
    {
      "stem": "DSC_0002",
      "total": 0.06898613101694283
    },
    {
      "stem": "DSC_0026",
      "total": 0.06351693938917082
    },
    {
      "stem": "DSC_0003",
      "total": 0.051534494432341905
    }
  ],
  "median_base_total": 0.021649442841411053,
  "frames_improved": 8
}
```
### 2512-2601-1  (prep 0.22s)
```
{
  "n": 37,
  "median_total": 0.03834238411358642,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.15891141056095723
    },
    {
      "stem": "DSC_0009",
      "total": 0.15070541452286523
    },
    {
      "stem": "DSC_0016",
      "total": 0.12501525702125063
    },
    {
      "stem": "DSC_0001",
      "total": 0.12467387931304875
    },
    {
      "stem": "DSC_0034",
      "total": 0.1121028997799053
    }
  ],
  "median_base_total": 0.03589297329688469,
  "frames_improved": 9
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.1901 | 0.1724 | 0.0346 | 0.0115 | 0.0000 | False | 0.1410 | 0.0000 | 0.0490 | 0.2926 |
| 2410-1 | DSC_0005 | 0.1649 | 0.1558 | 0.0173 | 0.0136 | 0.0000 | False | 0.1338 | 0.0000 | 0.0312 | 0.2303 |
| 2410-1 | DSC_0004 | 0.1598 | 0.1521 | 0.0146 | 0.0200 | 0.0000 | False | 0.1295 | 0.0000 | 0.0303 | 0.2233 |
| 2512-2601-1 | DSC_0008 | 0.1589 | 0.1589 | 0.0015 | 0.0001 | 0.0042 | False | 0.1495 | 0.0042 | 0.0094 | 0.2309 |
| 2410-1 | DSC_0034 | 0.1585 | 0.1447 | 0.0283 | 0.0210 | 0.0000 | False | 0.1238 | 0.0000 | 0.0348 | 0.2183 |
| 2512-2601-1 | DSC_0009 | 0.1507 | 0.1520 | 0.0044 | 0.0002 | 0.0000 | False | 0.1271 | 0.0000 | 0.0236 | 0.1933 |
| 2406-07-1 | DSC_0013 | 0.1501 | 0.1546 | 0.0139 | 0.0031 | 0.0000 | False | 0.1375 | 0.0000 | 0.0127 | 0.1069 |
| 2410-1 | DSC_0013 | 0.1386 | 0.1399 | 0.0039 | 0.0173 | 0.0000 | False | 0.1142 | 0.0000 | 0.0245 | 0.1244 |
| 2404-06-1 | DSC_0016 | 0.1332 | 0.1353 | 0.0098 | 0.0190 | 0.0000 | False | 0.1287 | 0.0000 | 0.0045 | 0.1405 |
| 2410-1 | DSC_0007 | 0.1329 | 0.1348 | 0.0029 | 0.0272 | 0.0000 | False | 0.0950 | 0.0000 | 0.0379 | 0.1873 |
| 2410-1 | DSC_0027 | 0.1312 | 0.1195 | 0.0255 | 0.0196 | 0.0000 | False | 0.1565 | 0.0000 | -0.0253 | 0.2445 |
| 2404-06-1 | DSC_0033 | 0.1308 | 0.1401 | 0.0195 | 0.0051 | 0.0000 | False | 0.1326 | 0.0000 | -0.0018 | 0.0926 |
| 2506-1 | DSC_0029 | 0.1268 | 0.1473 | 0.0344 | 0.0867 | 0.0000 | False | 0.0960 | 0.0000 | 0.0308 | 0.1131 |
| 2512-2601-1 | DSC_0016 | 0.1250 | 0.1210 | 0.0128 | 0.0269 | 0.0000 | False | 0.0997 | 0.0000 | 0.0253 | 0.0769 |
| 2512-2601-1 | DSC_0001 | 0.1247 | 0.1203 | 0.0102 | 0.0332 | 0.0000 | False | 0.1111 | 0.0000 | 0.0136 | 0.1040 |
