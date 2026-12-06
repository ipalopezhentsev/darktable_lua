# Calibration session — inversion_nn_direct

- comment: DIAGNOSTIC (2026-12-05): the direct inversion retrain on the OLD upstream (the active preset: default vignette, nn_base_01Dec2026, nn_crop_01Dec2026_bw_mono04Dec) with today's code + ground truth, to compare roll by roll with the chain's retrain on the new upstream (session 2026-12-05_024536_inversion_nn_direct_04) — did the re-fitted vignette / new film base / new crop hurt the inversion, or did the verdict fail on stale recorded baselines (2510-11-1's ground truth was re-saved on 2026-12-01 23:24, after nn_direct_01Dec2026 was trained)? Also the B&W prior held out on the old upstream. Not for adoption.
- created: 2026-12-05T02:47:24
- git commit: 89b0c0a
- rolls: 2209-3, 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs GT-render — the inversion metric + pixels; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion)
- base preset: default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion (vignette: default · film_base: nn_base_01Dec2026 · crop: nn_crop_01Dec2026_bw_mono04Dec · inversion: nn_direct_01Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 387.55s (prep 137.32s)
- objective: 0.0310 (analytical base) -> 0.0410 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion` — its vignette / film base / crop feed the model; its OWN inversion (its direct model where it names one, else the analytical inversion) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: inversion-kind metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.0344 † | 0.0374 | 0.0355 | +0.0011 | 8/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0386 † | 0.0731 | 0.0447 | +0.0061 | 6/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0352 † | 0.0411 | 0.0372 | +0.0020 | 6/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0520 † | 0.0756 | 0.0493 | -0.0028 | 6/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2506-1: from `2026-12-01_024149_inversion_nn_direct_02` (live in-sample 0.0226)
- 2510-11-1: from `2026-12-01_024149_inversion_nn_direct_02` (live in-sample 0.0345)
- 2511-12-1: from `2026-12-01_024149_inversion_nn_direct_02` (live in-sample 0.0323)
- 2512-2601-1: from `2026-12-01_024149_inversion_nn_direct_02` (live in-sample 0.0370)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 1/4 held-out rolls (needs 3), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0016.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3544 | 0.3697 |
| wb_high | 0.0345 | 0.0764 |
| D_max | 0.0500 | 0.0623 |
| offset | 0.0061 | 0.0043 |
| black | 0.0642 | 0.0787 |
| exposure | 0.0866 | 0.1201 |
| gamma | 0.3330 | 0.3414 |
| soft_clip | 0.0676 | 0.1080 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.04, highlights 0.12; D_max 1.919, offset +0.0191, gamma 4.75, soft_clip 0.667; tone (anchored) 0.2738 / 1.0235

### Black & white rolls — the B&W look (`prior_bw`)

109 GT frames over 3 B&W roll(s) (2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 2209-3 | 37 | 0.0375 | 0.0275 | -0.0100 | 22/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0193 | 0.0363 | +0.0170 | 17/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0485 | 0.0149 | -0.0336 | 34/38 | 0 / 0 |

**B&W verdict: DO NOT ADOPT** — the B&W prior beats the baseline B&W inversion on 2/3 held-out B&W rolls (needs 3), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 3 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.77, soft_clip 0.750, tone 0.2235 / 1.0261 — NOT written: B&W rolls keep their current inversion.

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0410
- median_base_total: 0.0310
- median_delta: 0.0113
- frames_improved: 26
- median_luma: 0.0362
- median_color: 0.0255
- median_hi999: 0.0196
- max_clip: 0.0030
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 150
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2506-1  (prep 18.93s)
```
{
  "n": 38,
  "median_total": 0.03551406496307554,
  "worst_frames": [
    {
      "stem": "DSC_0024",
      "total": 0.11679098143247914
    },
    {
      "stem": "DSC_0029",
      "total": 0.1162678416451456
    },
    {
      "stem": "DSC_0013",
      "total": 0.07662440480347459
    },
    {
      "stem": "DSC_0008",
      "total": 0.07167520816920415
    },
    {
      "stem": "DSC_0012",
      "total": 0.06590072429679678
    }
  ],
  "median_base_total": 0.022636705399334288,
  "frames_improved": 8
}
```
### 2510-11-1  (prep 19.22s)
```
{
  "n": 38,
  "median_total": 0.0447343095510412,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.11565512679630474
    },
    {
      "stem": "DSC_0005",
      "total": 0.09889667682434661
    },
    {
      "stem": "DSC_0003",
      "total": 0.09786761139643003
    },
    {
      "stem": "DSC_0009",
      "total": 0.09782260707605417
    },
    {
      "stem": "DSC_0004",
      "total": 0.0854473354717194
    }
  ],
  "median_base_total": 0.034539818804823784,
  "frames_improved": 6
}
```
### 2511-12-1  (prep 18.82s)
```
{
  "n": 37,
  "median_total": 0.03720752209254349,
  "worst_frames": [
    {
      "stem": "DSC_0015",
      "total": 0.09508246973980294
    },
    {
      "stem": "DSC_0017",
      "total": 0.0874544361688393
    },
    {
      "stem": "DSC_0025",
      "total": 0.08553947934367041
    },
    {
      "stem": "DSC_0030",
      "total": 0.07429536200963341
    },
    {
      "stem": "DSC_0036",
      "total": 0.07200752435082423
    }
  ],
  "median_base_total": 0.03232641054604111,
  "frames_improved": 6
}
```
### 2512-2601-1  (prep 18.35s)
```
{
  "n": 37,
  "median_total": 0.04926381104956415,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.18437501708640902
    },
    {
      "stem": "DSC_0009",
      "total": 0.16908172610832298
    },
    {
      "stem": "DSC_0015",
      "total": 0.1493619729747002
    },
    {
      "stem": "DSC_0013",
      "total": 0.13257436520713975
    },
    {
      "stem": "DSC_0016",
      "total": 0.11691432568486149
    }
  ],
  "median_base_total": 0.0369865293389055,
  "frames_improved": 6
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0008 | 0.1844 | 0.2040 | 0.0288 | 0.0271 | 0.0000 | False | 0.1401 | 0.0000 | 0.0442 | 0.2148 |
| 2512-2601-1 | DSC_0009 | 0.1691 | 0.1867 | 0.0303 | 0.0314 | 0.0001 | False | 0.1047 | 0.0001 | 0.0644 | 0.1873 |
| 2512-2601-1 | DSC_0015 | 0.1494 | 0.1368 | 0.0250 | 0.0679 | 0.0000 | False | 0.1290 | 0.0000 | 0.0203 | 0.1273 |
| 2512-2601-1 | DSC_0013 | 0.1326 | 0.1473 | 0.0277 | 0.0262 | 0.0000 | False | 0.1125 | 0.0000 | 0.0201 | 0.1472 |
| 2512-2601-1 | DSC_0016 | 0.1169 | 0.1052 | 0.0250 | 0.0333 | 0.0000 | False | 0.0950 | 0.0000 | 0.0219 | 0.0938 |
| 2506-1 | DSC_0024 | 0.1168 | 0.1043 | 0.0278 | 0.0050 | 0.0000 | False | 0.0857 | 0.0000 | 0.0311 | 0.0873 |
| 2506-1 | DSC_0029 | 0.1163 | 0.1249 | 0.0304 | 0.0740 | 0.0000 | False | 0.0919 | 0.0000 | 0.0244 | 0.1172 |
| 2510-11-1 | DSC_0010 | 0.1157 | 0.1355 | 0.0628 | 0.0214 | 0.0000 | False | 0.0893 | 0.0000 | 0.0263 | 0.0741 |
| 2512-2601-1 | DSC_0037 | 0.1152 | 0.1299 | 0.0341 | 0.0322 | 0.0000 | False | 0.0826 | 0.0000 | 0.0325 | 0.1620 |
| 2510-11-1 | DSC_0005 | 0.0989 | 0.1193 | 0.0678 | 0.0235 | 0.0000 | False | 0.0662 | 0.0000 | 0.0327 | 0.0575 |
| 2510-11-1 | DSC_0003 | 0.0979 | 0.1138 | 0.0664 | 0.0345 | 0.0000 | False | 0.0752 | 0.0000 | 0.0227 | 0.0577 |
| 2510-11-1 | DSC_0009 | 0.0978 | 0.1184 | 0.0509 | 0.0188 | 0.0000 | False | 0.0794 | 0.0000 | 0.0185 | 0.0545 |
| 2512-2601-1 | DSC_0014 | 0.0976 | 0.1116 | 0.0259 | 0.0273 | 0.0000 | False | 0.0906 | 0.0000 | 0.0070 | 0.1381 |
| 2511-12-1 | DSC_0015 | 0.0951 | 0.0877 | 0.0164 | 0.0116 | 0.0000 | False | 0.0854 | 0.0000 | 0.0097 | 0.0945 |
| 2512-2601-1 | DSC_0034 | 0.0916 | 0.1020 | 0.0384 | 0.0215 | 0.0000 | False | 0.0297 | 0.0000 | 0.0619 | 0.1079 |
