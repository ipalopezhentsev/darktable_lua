# Calibration session — inversion_nn_direct

- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict. — retrain chain 06Dec2026, step 5 (inversion) on chain_06Dec2026_4_crop_bw
- created: 2026-12-07T03:28:47
- git commit: f84022a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_06Dec2026_4_crop_bw)
- base preset: chain_06Dec2026_4_crop_bw (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_bw_06Dec2026 · inversion: nn_direct_05Dec2026b)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 876.74s (prep 210.73s)
- objective: 0.0299 (analytical base) -> 0.0361 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_06Dec2026_4_crop_bw` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0570 † | 0.0422 | 0.0299 | -0.0271 | 10/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0381 | 0.0433 | 0.0361 | -0.0020 | 17/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0275 | 0.0296 | 0.0275 | +0.0000 | 24/37 | 0 / 0 |
| 2506-1 | 38 | 0.0560 † | 0.0306 | 0.0289 | -0.0270 | 10/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0483 † | 0.0673 | 0.0471 | -0.0012 | 5/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0388 † | 0.0401 | 0.0361 | -0.0026 | 8/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0633 † | 0.0725 | 0.0557 | -0.0076 | 5/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2305-1: from `2026-12-05_235325_inversion_nn_direct_08` (live in-sample 0.0245)
- 2506-1: from `2026-12-05_235325_inversion_nn_direct_08` (live in-sample 0.0244)
- 2510-11-1: from `2026-12-05_235325_inversion_nn_direct_08` (live in-sample 0.0356)
- 2511-12-1: from `2026-12-05_235325_inversion_nn_direct_08` (live in-sample 0.0334)
- 2512-2601-1: from `2026-12-05_235325_inversion_nn_direct_08` (live in-sample 0.0408)

**Verdict: ADOPT** — NN better than the baseline inversion on 6/7 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ -0.0096.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3775 | 0.3685 |
| wb_high | 0.0376 | 0.0437 |
| D_max | 0.0593 | 0.0454 |
| offset | 0.0074 | 0.0048 |
| black | 0.0573 | 0.0714 |
| exposure | 0.0617 | 0.0759 |
| gamma | 0.3393 | 0.3568 |
| soft_clip | 0.0374 | 0.0273 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.00, highlights 0.14; D_max 1.988, offset +0.0155, gamma 5.00, soft_clip 0.674; tone (anchored) 0.2922 / 1.0214

### Black & white rolls — the B&W look (`prior_bw`)

146 GT frames over 4 B&W roll(s) (1905-1, 2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 0.0418 † | 0.0440 | +0.0021 | 17/37 | 0 / 0 |
| 2209-3 | 37 | 0.0233 † | 0.0233 | +0.0000 | 19/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0146 † | 0.0145 | -0.0001 | 14/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0192 † | 0.0192 | +0.0000 | 18/38 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 1905-1: from `2026-12-05_235325_inversion_nn_direct_08` (live in-sample 0.0445)
- 2209-3: from `2026-12-05_235325_inversion_nn_direct_08` (live in-sample 0.0252)
- 2306-07-1: from `2026-12-05_235325_inversion_nn_direct_08` (live in-sample 0.0141)
- 2308-10-1: from `2026-12-05_235325_inversion_nn_direct_08` (live in-sample 0.0205)

**B&W verdict: DO NOT ADOPT** — the B&W prior beats the baseline B&W inversion on 1/4 held-out B&W rolls (needs 3), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 4 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.88, soft_clip 0.750, tone 0.2376 / 1.0349 — NOT written: B&W rolls keep their current inversion.

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0361
- median_base_total: 0.0299
- median_delta: 0.0037
- frames_improved: 79
- median_luma: 0.0301
- median_color: 0.0153
- median_hi999: 0.0146
- max_clip: 0.0018
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 263
- scored: out-of-fold (held-out)
- verdict: ADOPT
- base_heldout_rolls: ['2305-1', '2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 20.2s)
```
{
  "n": 39,
  "median_total": 0.029880468712562048,
  "worst_frames": [
    {
      "stem": "DSC_0018",
      "total": 0.09310704925090292
    },
    {
      "stem": "DSC_0017",
      "total": 0.09131648947976685
    },
    {
      "stem": "DSC_0003",
      "total": 0.07559048942248392
    },
    {
      "stem": "DSC_0007",
      "total": 0.06327779701323445
    },
    {
      "stem": "DSC_0002",
      "total": 0.0615075867287028
    }
  ],
  "median_base_total": 0.024456110448216443,
  "frames_improved": 10
}
```
### 2404-06-1  (prep 19.38s)
```
{
  "n": 37,
  "median_total": 0.03605771608875446,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.1420497341430811
    },
    {
      "stem": "DSC_0016",
      "total": 0.1402561545910577
    },
    {
      "stem": "DSC_0015",
      "total": 0.11921401891852401
    },
    {
      "stem": "DSC_0034",
      "total": 0.09877490269897782
    },
    {
      "stem": "DSC_0035",
      "total": 0.09425231895201341
    }
  ],
  "median_base_total": 0.038098917908813666,
  "frames_improved": 17
}
```
### 2406-07-1  (prep 19.03s)
```
{
  "n": 37,
  "median_total": 0.027511234742557317,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.1467920622711404
    },
    {
      "stem": "DSC_0012",
      "total": 0.12381264221346706
    },
    {
      "stem": "DSC_0011",
      "total": 0.09373505706947009
    },
    {
      "stem": "DSC_0003",
      "total": 0.07360491909037488
    },
    {
      "stem": "DSC_0018",
      "total": 0.07115104627863751
    }
  ],
  "median_base_total": 0.02746450338342248,
  "frames_improved": 24
}
```
### 2506-1  (prep 19.8s)
```
{
  "n": 38,
  "median_total": 0.028927261341770545,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.10329828702545017
    },
    {
      "stem": "DSC_0024",
      "total": 0.09950631667172548
    },
    {
      "stem": "DSC_0008",
      "total": 0.08525589628348129
    },
    {
      "stem": "DSC_0013",
      "total": 0.06916000131814647
    },
    {
      "stem": "DSC_0018",
      "total": 0.06623717510607284
    }
  ],
  "median_base_total": 0.02443203382632498,
  "frames_improved": 10
}
```
### 2510-11-1  (prep 20.06s)
```
{
  "n": 38,
  "median_total": 0.04706136796767031,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "total": 0.10617044755923483
    },
    {
      "stem": "DSC_0032",
      "total": 0.0957599439939234
    },
    {
      "stem": "DSC_0006",
      "total": 0.0861043775872813
    },
    {
      "stem": "DSC_0024",
      "total": 0.08559195099898913
    },
    {
      "stem": "DSC_0036",
      "total": 0.08144432042348636
    }
  ],
  "median_base_total": 0.03562389691314325,
  "frames_improved": 5
}
```
### 2511-12-1  (prep 19.99s)
```
{
  "n": 37,
  "median_total": 0.03610949513675579,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.0877489068970491
    },
    {
      "stem": "DSC_0015",
      "total": 0.07509981933255436
    },
    {
      "stem": "DSC_0025",
      "total": 0.07312980966525223
    },
    {
      "stem": "DSC_0036",
      "total": 0.06753806384009911
    },
    {
      "stem": "DSC_0030",
      "total": 0.06468083946878798
    }
  ],
  "median_base_total": 0.03344910385704233,
  "frames_improved": 8
}
```
### 2512-2601-1  (prep 19.17s)
```
{
  "n": 37,
  "median_total": 0.05573372237332247,
  "worst_frames": [
    {
      "stem": "DSC_0009",
      "total": 0.2000744558315827
    },
    {
      "stem": "DSC_0008",
      "total": 0.1942841603451578
    },
    {
      "stem": "DSC_0013",
      "total": 0.14336620616441145
    },
    {
      "stem": "DSC_0037",
      "total": 0.13013798841774699
    },
    {
      "stem": "DSC_0015",
      "total": 0.12618273324845208
    }
  ],
  "median_base_total": 0.040807272736285614,
  "frames_improved": 5
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0009 | 0.2001 | 0.2038 | 0.0136 | 0.0309 | 0.0001 | False | 0.1133 | 0.0001 | 0.0867 | 0.2032 |
| 2512-2601-1 | DSC_0008 | 0.1943 | 0.2058 | 0.0247 | 0.0278 | 0.0000 | False | 0.1449 | 0.0000 | 0.0493 | 0.2215 |
| 2406-07-1 | DSC_0013 | 0.1468 | 0.1511 | 0.0138 | 0.0026 | 0.0000 | False | 0.1386 | 0.0000 | 0.0082 | 0.1157 |
| 2512-2601-1 | DSC_0013 | 0.1434 | 0.1564 | 0.0333 | 0.0284 | 0.0000 | False | 0.1105 | 0.0000 | 0.0328 | 0.1504 |
| 2404-06-1 | DSC_0033 | 0.1420 | 0.1514 | 0.0186 | 0.0037 | 0.0000 | False | 0.1433 | 0.0000 | -0.0012 | 0.1006 |
| 2404-06-1 | DSC_0016 | 0.1403 | 0.1427 | 0.0079 | 0.0234 | 0.0000 | False | 0.1445 | 0.0000 | -0.0042 | 0.1474 |
| 2512-2601-1 | DSC_0037 | 0.1301 | 0.1358 | 0.0216 | 0.0296 | 0.0000 | False | 0.0872 | 0.0000 | 0.0429 | 0.1676 |
| 2512-2601-1 | DSC_0015 | 0.1262 | 0.1188 | 0.0195 | 0.0670 | 0.0000 | False | 0.1183 | 0.0000 | 0.0079 | 0.1233 |
| 2406-07-1 | DSC_0012 | 0.1238 | 0.1304 | 0.0162 | 0.0041 | 0.0000 | False | 0.1110 | 0.0000 | 0.0128 | 0.1086 |
| 2404-06-1 | DSC_0015 | 0.1192 | 0.1242 | 0.0084 | 0.0183 | 0.0000 | False | 0.1244 | 0.0000 | -0.0052 | 0.1292 |
| 2512-2601-1 | DSC_0014 | 0.1113 | 0.1173 | 0.0170 | 0.0254 | 0.0000 | False | 0.0934 | 0.0000 | 0.0179 | 0.1415 |
| 2512-2601-1 | DSC_0034 | 0.1069 | 0.1088 | 0.0260 | 0.0182 | 0.0000 | False | 0.0343 | 0.0000 | 0.0727 | 0.1237 |
| 2512-2601-1 | DSC_0035 | 0.1068 | 0.1066 | 0.0243 | 0.0220 | 0.0000 | False | 0.0549 | 0.0000 | 0.0518 | 0.1404 |
| 2510-11-1 | DSC_0019 | 0.1062 | 0.1057 | 0.0224 | 0.0355 | 0.0000 | False | 0.0709 | 0.0000 | 0.0353 | 0.1329 |
| 2506-1 | DSC_0029 | 0.1033 | 0.1248 | 0.0304 | 0.0785 | 0.0000 | False | 0.0880 | 0.0000 | 0.0153 | 0.1055 |
