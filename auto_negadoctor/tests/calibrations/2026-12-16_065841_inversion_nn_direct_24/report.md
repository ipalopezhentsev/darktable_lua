# Calibration session — inversion_nn_direct

- comment: Full from-scratch retrain on all 14 GT rolls re-saved 2026-12-13..16 (bias + shadow colour point approach; new scanner colour roll 2208-1). Vignette check: a flat film-scanner roll is no rejection (fixed 2026-12-16) — retrain chain 16Dec2026, step 5 (inversion) on chain_16Dec2026_4_crop_bw
- created: 2026-12-16T06:35:55
- git commit: cc74bfe
- rolls: 1905-1, 2112-2201-1, 2208-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_16Dec2026_4_crop_bw)
- base preset: chain_16Dec2026_4_crop_bw (vignette: vignette_05Dec2026 · film_base: nn_base_16Dec2026 · crop: nn_crop_bw_16Dec2026 · inversion: nn_direct_10Dec2026 · orientation: nn_orient_12Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 1365.78s (prep 312.11s)
- objective: 0.0392 (baseline: the base preset's own result) -> 0.0457 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_16Dec2026_4_crop_bw` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2208-1 | 38 | 0.0823 | 0.0648 | 0.0760 | -0.0062 | 32/38 | 0 / 0 |
| 2305-1 | 39 | 0.0540 § | 0.0517 | 0.0489 | -0.0051 | 14/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0441 § | 0.0477 | 0.0355 | -0.0087 | 21/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0370 § | 0.0431 | 0.0342 | -0.0027 | 17/37 | 0 / 0 |
| 2410-1 | 39 | 0.0635 § | 0.0787 | 0.0774 | +0.0139 | 8/39 | 0 / 0 |
| 2506-1 | 38 | 0.0307 § | 0.0448 | 0.0354 | +0.0047 | 5/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0299 § | 0.0472 | 0.0437 | +0.0138 | 17/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0312 § | 0.0417 | 0.0347 | +0.0035 | 16/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0492 § | 0.0799 | 0.0576 | +0.0084 | 19/37 | 0 / 0 |

§ held-out baseline on TODAY's ground truth: the base model's own fold model for the roll (trained WITHOUT it) scored on the roll's current ground truth and upstream — the same question the retrain answers:

- 2305-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0471)
- 2404-06-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0397)
- 2406-07-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0340)
- 2410-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0474)
- 2506-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0152)
- 2510-11-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0255)
- 2511-12-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0262)
- 2512-2601-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0479)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 4/9 held-out rolls (needs 7), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0024.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.1981 | 0.2238 |
| wb_high | 0.0271 | 0.0361 |
| D_max | 0.0056 | 0.0153 |
| offset | 0.0091 | 0.0176 |
| black | 0.0413 | 0.0835 |
| exposure | 0.0710 | 0.0870 |
| gamma | 0.3061 | 0.4413 |
| soft_clip | 0.0167 | 0.0550 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.00, highlights 0.09; D_max 1.990, offset +0.0166, gamma 4.79, soft_clip 0.667; tone (anchored) 0.2728 / 1.0459

### Black & white rolls — the B&W look (`prior_bw`)

183 GT frames over 5 B&W roll(s) (1905-1, 2112-2201-1, 2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 0.0416 § | 0.0496 | +0.0080 | 18/37 | 0 / 0 |
| 2112-2201-1 | 37 | 0.0108 | 0.0387 | +0.0279 | 9/37 | 0 / 0 |
| 2209-3 | 37 | 0.0489 § | 0.0431 | -0.0058 | 24/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0376 § | 0.0263 | -0.0113 | 27/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0555 § | 0.0386 | -0.0169 | 34/38 | 0 / 0 |

§ held-out baseline on TODAY's ground truth: the base model's own fold model for the roll (trained WITHOUT it) scored on the roll's current ground truth and upstream — the same question the retrain answers:

- 1905-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0451)
- 2209-3: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0489)
- 2306-07-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0385)
- 2308-10-1: fold model from `2026-12-10_102737_inversion_nn_direct_22` (live in-sample 0.0523)

**B&W verdict: DO NOT ADOPT** — the B&W prior beats the baseline B&W inversion on 3/5 held-out B&W rolls (needs 4), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 5 B&W roll(s)): D_max 1.913, offset +0.0520, gamma 4.64, soft_clip 0.750, tone 0.2035 / 1.0830 — written to the model (`prior_bw`) DESPITE the lost verdict (`bw_prior_always`): darktable runs B&W rolls on it.

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0457
- median_base_total: 0.0392
- median_delta: 0.0037
- frames_improved: 149
- median_luma: 0.0440
- median_color: 0.0122
- median_hi999: 0.0120
- max_clip: 0.0041
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 340
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2305-1', '2404-06-1', '2406-07-1', '2410-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2208-1  (prep 66.58s)
```
{
  "n": 38,
  "median_total": 0.07604796910198036,
  "worst_frames": [
    {
      "stem": "raw0008",
      "total": 0.21631949460720634
    },
    {
      "stem": "raw0006",
      "total": 0.20640127847817724
    },
    {
      "stem": "raw0033",
      "total": 0.18631387589124315
    },
    {
      "stem": "raw0007",
      "total": 0.15030609919847135
    },
    {
      "stem": "raw0005",
      "total": 0.1442828960296512
    }
  ],
  "median_base_total": 0.08225231780748962,
  "frames_improved": 32
}
```
### 2305-1  (prep 18.68s)
```
{
  "n": 39,
  "median_total": 0.0488659785881704,
  "worst_frames": [
    {
      "stem": "DSC_0006",
      "total": 0.17420359272111854
    },
    {
      "stem": "DSC_0003",
      "total": 0.16844211006846518
    },
    {
      "stem": "DSC_0004",
      "total": 0.16629828475807562
    },
    {
      "stem": "DSC_0002",
      "total": 0.15511790541135514
    },
    {
      "stem": "DSC_0005",
      "total": 0.15161165888861133
    }
  ],
  "median_base_total": 0.047125425193920656,
  "frames_improved": 14
}
```
### 2404-06-1  (prep 18.33s)
```
{
  "n": 37,
  "median_total": 0.03546090961543641,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.1436491767131805
    },
    {
      "stem": "DSC_0015",
      "total": 0.13248184728604545
    },
    {
      "stem": "DSC_0033",
      "total": 0.12357234847699035
    },
    {
      "stem": "DSC_0014",
      "total": 0.12038765921686573
    },
    {
      "stem": "DSC_0034",
      "total": 0.10980032674921253
    }
  ],
  "median_base_total": 0.039694543106548484,
  "frames_improved": 21
}
```
### 2406-07-1  (prep 18.02s)
```
{
  "n": 37,
  "median_total": 0.034237611113791686,
  "worst_frames": [
    {
      "stem": "DSC_0012",
      "total": 0.14096534508128636
    },
    {
      "stem": "DSC_0013",
      "total": 0.11785288325881356
    },
    {
      "stem": "DSC_0018",
      "total": 0.09650065636536494
    },
    {
      "stem": "DSC_0028",
      "total": 0.08094646971357447
    },
    {
      "stem": "DSC_0011",
      "total": 0.07992357172313609
    }
  ],
  "median_base_total": 0.034004444264842636,
  "frames_improved": 17
}
```
### 2410-1  (prep 18.38s)
```
{
  "n": 39,
  "median_total": 0.07737057455157893,
  "worst_frames": [
    {
      "stem": "DSC_0034",
      "total": 0.2059391146659264
    },
    {
      "stem": "DSC_0033",
      "total": 0.2045244271237154
    },
    {
      "stem": "DSC_0035",
      "total": 0.17989152860714896
    },
    {
      "stem": "DSC_0036",
      "total": 0.178639334781261
    },
    {
      "stem": "DSC_0013",
      "total": 0.17390052035749037
    }
  ],
  "median_base_total": 0.04742517004120245,
  "frames_improved": 8
}
```
### 2506-1  (prep 18.95s)
```
{
  "n": 38,
  "median_total": 0.03541042836549836,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.12868533863399795
    },
    {
      "stem": "DSC_0029",
      "total": 0.12680573920174018
    },
    {
      "stem": "DSC_0024",
      "total": 0.10716062922251089
    },
    {
      "stem": "DSC_0038",
      "total": 0.10067427030282217
    },
    {
      "stem": "DSC_0012",
      "total": 0.09243163398226373
    }
  ],
  "median_base_total": 0.015166056135563408,
  "frames_improved": 5
}
```
### 2510-11-1  (prep 19.46s)
```
{
  "n": 38,
  "median_total": 0.04369392111204,
  "worst_frames": [
    {
      "stem": "DSC_0040",
      "total": 0.10110508720535115
    },
    {
      "stem": "DSC_0026",
      "total": 0.07862873498879953
    },
    {
      "stem": "DSC_0007",
      "total": 0.07588691822960371
    },
    {
      "stem": "DSC_0010",
      "total": 0.06954742081985188
    },
    {
      "stem": "DSC_0013",
      "total": 0.06903198969475477
    }
  ],
  "median_base_total": 0.025461051890838256,
  "frames_improved": 17
}
```
### 2511-12-1  (prep 18.69s)
```
{
  "n": 37,
  "median_total": 0.034714668738358,
  "worst_frames": [
    {
      "stem": "DSC_0015",
      "total": 0.07774870892411269
    },
    {
      "stem": "DSC_0026",
      "total": 0.06768364745550666
    },
    {
      "stem": "DSC_0022",
      "total": 0.06654972259050268
    },
    {
      "stem": "DSC_0036",
      "total": 0.06627225773521316
    },
    {
      "stem": "DSC_0011",
      "total": 0.06450433684683085
    }
  ],
  "median_base_total": 0.026245077099925962,
  "frames_improved": 16
}
```
### 2512-2601-1  (prep 18.62s)
```
{
  "n": 37,
  "median_total": 0.05761086174249389,
  "worst_frames": [
    {
      "stem": "DSC_0015",
      "total": 0.1736355442843258
    },
    {
      "stem": "DSC_0016",
      "total": 0.16386599731502624
    },
    {
      "stem": "DSC_0008",
      "total": 0.15921089874944816
    },
    {
      "stem": "DSC_0009",
      "total": 0.15043690072367574
    },
    {
      "stem": "DSC_0001",
      "total": 0.14143291719117532
    }
  ],
  "median_base_total": 0.04794889225679993,
  "frames_improved": 19
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2208-1 | raw0008 | 0.2163 | 0.2257 | 0.0247 | 0.0153 | 0.0000 | False | 0.2339 | 0.0000 | -0.0175 | 0.1849 |
| 2208-1 | raw0006 | 0.2064 | 0.2306 | 0.0411 | 0.0150 | 0.0000 | False | 0.2176 | 0.0000 | -0.0112 | 0.2058 |
| 2410-1 | DSC_0034 | 0.2059 | 0.1918 | 0.0303 | 0.0223 | 0.0000 | False | 0.1516 | 0.0000 | 0.0544 | 0.2369 |
| 2410-1 | DSC_0033 | 0.2045 | 0.1901 | 0.0285 | 0.0163 | 0.0000 | False | 0.1665 | 0.0000 | 0.0380 | 0.3033 |
| 2208-1 | raw0033 | 0.1863 | 0.1860 | 0.0283 | 0.0155 | 0.0000 | False | 0.1997 | 0.0000 | -0.0134 | 0.1428 |
| 2410-1 | DSC_0035 | 0.1799 | 0.1677 | 0.0319 | 0.0240 | 0.0000 | False | 0.1207 | 0.0000 | 0.0592 | 0.2295 |
| 2410-1 | DSC_0036 | 0.1786 | 0.1718 | 0.0212 | 0.0209 | 0.0000 | False | 0.1152 | 0.0000 | 0.0635 | 0.2541 |
| 2305-1 | DSC_0006 | 0.1742 | 0.1681 | 0.0113 | 0.0262 | 0.0000 | False | 0.1711 | 0.0000 | 0.0031 | 0.1828 |
| 2410-1 | DSC_0013 | 0.1739 | 0.1813 | 0.0153 | 0.0265 | 0.0000 | False | 0.1315 | 0.0000 | 0.0424 | 0.1321 |
| 2512-2601-1 | DSC_0015 | 0.1736 | 0.1700 | 0.0106 | 0.0619 | 0.0000 | False | 0.1414 | 0.0000 | 0.0322 | 0.1385 |
| 2410-1 | DSC_0005 | 0.1733 | 0.1641 | 0.0186 | 0.0120 | 0.0000 | False | 0.1373 | 0.0000 | 0.0361 | 0.2195 |
| 2305-1 | DSC_0003 | 0.1684 | 0.1673 | 0.0146 | 0.0256 | 0.0000 | False | 0.1678 | 0.0000 | 0.0006 | 0.1525 |
| 2410-1 | DSC_0004 | 0.1675 | 0.1595 | 0.0167 | 0.0177 | 0.0000 | False | 0.1323 | 0.0000 | 0.0352 | 0.2118 |
| 2305-1 | DSC_0004 | 0.1663 | 0.1663 | 0.0046 | 0.0191 | 0.0000 | False | 0.1688 | 0.0000 | -0.0025 | 0.1630 |
| 2512-2601-1 | DSC_0016 | 0.1639 | 0.1620 | 0.0143 | 0.0264 | 0.0000 | False | 0.1179 | 0.0000 | 0.0460 | 0.1070 |
