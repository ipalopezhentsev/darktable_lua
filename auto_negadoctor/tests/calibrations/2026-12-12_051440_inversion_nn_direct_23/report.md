# Calibration session — inversion_nn_direct

- comment: new B&W GT roll 2112-2201-1 (PrimeFilm XEs scanner); verdict mode, no adopt-all; resumed at crop on chain_10Dec2026_orient (vignette kept: vignette_13; film base retrain film_base_nn_10 = byte-identical weights to nn_base_10Dec2026, kept) — retrain chain 12Dec2026, step 5 (inversion) on chain_10Dec2026_orient
- created: 2026-12-12T04:56:06
- git commit: 18af9b4
- rolls: 1905-1, 2112-2201-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_10Dec2026_orient)
- base preset: chain_10Dec2026_orient (vignette: vignette_05Dec2026 · film_base: nn_base_10Dec2026 · crop: nn_crop_bw_10Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_10Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 1114.78s (prep 251.76s)
- objective: 0.0249 (baseline: the base preset's own result) -> 0.0318 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_10Dec2026_orient` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0291 § | 0.0450 | 0.0291 | -0.0000 | 10/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0243 § | 0.0437 | 0.0243 | -0.0000 | 2/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0307 § | 0.0330 | 0.0307 | +0.0000 | 13/37 | 0 / 0 |
| 2410-1 | 39 | 0.0690 § | 0.0834 | 0.0690 | +0.0000 | 10/39 | 0 / 0 |
| 2506-1 | 38 | 0.0299 § | 0.0327 | 0.0299 | -0.0000 | 8/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0258 § | 0.0474 | 0.0258 | -0.0000 | 1/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0289 § | 0.0350 | 0.0289 | +0.0000 | 9/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0383 § | 0.0665 | 0.0383 | -0.0000 | 11/37 | 0 / 0 |

§ held-out baseline on TODAY's ground truth: the base model's own fold model for the roll (trained WITHOUT it) scored on the roll's current ground truth and upstream — the same question the retrain answers:

- 2305-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0267)
- 2404-06-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0207)
- 2406-07-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0243)
- 2410-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0474)
- 2506-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0151)
- 2510-11-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0212)
- 2511-12-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0238)
- 2512-2601-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0389)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 5/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ -0.0000.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3077 | 0.3016 |
| wb_high | 0.0226 | 0.0285 |
| D_max | 0.0066 | 0.0145 |
| offset | 0.0027 | 0.0038 |
| black | 0.0348 | 0.0539 |
| exposure | 0.0468 | 0.0553 |
| gamma | 0.2373 | 0.2315 |
| soft_clip | 0.0088 | 0.0103 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.00, highlights 0.11; D_max 1.990, offset +0.0132, gamma 5.00, soft_clip 0.677; tone (anchored) 0.2991 / 1.0251

### Black & white rolls — the B&W look (`prior_bw`)

183 GT frames over 5 B&W roll(s) (1905-1, 2112-2201-1, 2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 0.0416 § | 0.0452 | +0.0036 | 17/37 | 0 / 0 |
| 2112-2201-1 | 37 | 0.0037 | 0.0037 | +0.0000 | 0/37 | 0 / 0 |
| 2209-3 | 37 | 0.0227 § | 0.0237 | +0.0009 | 14/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0131 § | 0.0140 | +0.0008 | 14/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0222 § | 0.0241 | +0.0019 | 18/38 | 0 / 0 |

§ held-out baseline on TODAY's ground truth: the base model's own fold model for the roll (trained WITHOUT it) scored on the roll's current ground truth and upstream — the same question the retrain answers:

- 1905-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0447)
- 2209-3: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0231)
- 2306-07-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0134)
- 2308-10-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0247)

**B&W verdict: DO NOT ADOPT** — the B&W prior beats the baseline B&W inversion on 0/5 held-out B&W rolls (needs 4), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 5 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.88, soft_clip 0.750, tone 0.2385 / 1.0373 — NOT written: B&W rolls keep their current inversion.

- the base model's B&W prior is CARRIED into this model (from `nn_direct_10Dec2026`, its held-out record in `2026-12-10_034943_inversion_nn_direct_20`): B&W rolls keep exactly their current B&W look.

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0318
- median_base_total: 0.0249
- median_delta: 0.0051
- frames_improved: 64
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

### 2305-1  (prep 19.33s)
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
  "median_base_total": 0.02668605905486719,
  "frames_improved": 10
}
```
### 2404-06-1  (prep 18.58s)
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
  "median_base_total": 0.020655807480512604,
  "frames_improved": 2
}
```
### 2406-07-1  (prep 18.77s)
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
  "median_base_total": 0.02430957757467526,
  "frames_improved": 13
}
```
### 2410-1  (prep 19.07s)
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
  "median_base_total": 0.047422774705768646,
  "frames_improved": 10
}
```
### 2506-1  (prep 19.33s)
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
  "median_base_total": 0.015135696591628445,
  "frames_improved": 8
}
```
### 2510-11-1  (prep 19.18s)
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
  "median_base_total": 0.02123701460633126,
  "frames_improved": 1
}
```
### 2511-12-1  (prep 18.65s)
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
  "median_base_total": 0.023779278429100586,
  "frames_improved": 9
}
```
### 2512-2601-1  (prep 19.01s)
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
  "median_base_total": 0.038862427918759344,
  "frames_improved": 11
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.1901 | 0.1724 | 0.0346 | 0.0115 | 0.0000 | False | 0.1433 | 0.0000 | 0.0468 | 0.2926 |
| 2410-1 | DSC_0005 | 0.1649 | 0.1558 | 0.0173 | 0.0136 | 0.0000 | False | 0.1366 | 0.0000 | 0.0283 | 0.2303 |
| 2410-1 | DSC_0004 | 0.1598 | 0.1521 | 0.0146 | 0.0200 | 0.0000 | False | 0.1322 | 0.0000 | 0.0276 | 0.2233 |
| 2512-2601-1 | DSC_0008 | 0.1589 | 0.1589 | 0.0015 | 0.0001 | 0.0042 | False | 0.1519 | 0.0042 | 0.0070 | 0.2309 |
| 2410-1 | DSC_0034 | 0.1585 | 0.1447 | 0.0283 | 0.0210 | 0.0000 | False | 0.1257 | 0.0000 | 0.0329 | 0.2183 |
| 2512-2601-1 | DSC_0009 | 0.1507 | 0.1520 | 0.0044 | 0.0002 | 0.0000 | False | 0.1287 | 0.0000 | 0.0220 | 0.1933 |
| 2406-07-1 | DSC_0013 | 0.1501 | 0.1546 | 0.0139 | 0.0031 | 0.0000 | False | 0.1378 | 0.0000 | 0.0123 | 0.1069 |
| 2410-1 | DSC_0013 | 0.1386 | 0.1399 | 0.0039 | 0.0173 | 0.0000 | False | 0.1139 | 0.0000 | 0.0248 | 0.1244 |
| 2404-06-1 | DSC_0016 | 0.1332 | 0.1353 | 0.0098 | 0.0190 | 0.0000 | False | 0.1305 | 0.0000 | 0.0027 | 0.1405 |
| 2410-1 | DSC_0007 | 0.1329 | 0.1348 | 0.0029 | 0.0272 | 0.0000 | False | 0.0971 | 0.0000 | 0.0358 | 0.1873 |
| 2410-1 | DSC_0027 | 0.1312 | 0.1195 | 0.0255 | 0.0196 | 0.0000 | False | 0.1548 | 0.0000 | -0.0236 | 0.2445 |
| 2404-06-1 | DSC_0033 | 0.1308 | 0.1401 | 0.0195 | 0.0051 | 0.0000 | False | 0.1294 | 0.0000 | 0.0014 | 0.0926 |
| 2506-1 | DSC_0029 | 0.1268 | 0.1473 | 0.0344 | 0.0867 | 0.0000 | False | 0.0972 | 0.0000 | 0.0296 | 0.1131 |
| 2512-2601-1 | DSC_0016 | 0.1250 | 0.1210 | 0.0128 | 0.0269 | 0.0000 | False | 0.0993 | 0.0000 | 0.0257 | 0.0769 |
| 2512-2601-1 | DSC_0001 | 0.1247 | 0.1203 | 0.0102 | 0.0332 | 0.0000 | False | 0.1121 | 0.0000 | 0.0125 | 0.1040 |
