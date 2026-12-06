# Calibration session — inversion_nn_direct

- comment: Diagnosis of retrain chain 05Dec2026b's lost inversion step: same training WITHOUT the new rolls 2305-1 / 1905-1 (= the 05Dec rolls) — does it reproduce session 2026-12-05_024536_inversion_nn_direct_04's held-out scores?
- created: 2026-12-05T23:28:19
- git commit: 89b0c0a
- rolls: 2209-3, 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_05Dec2026b_4_crop_bw)
- base preset: chain_05Dec2026b_4_crop_bw (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_bw_05Dec2026b · inversion: nn_direct_05Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 252.52s (prep 1.52s)
- objective: 0.0307 (analytical base) -> 0.0400 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026b_4_crop_bw` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.0357 † | 0.0377 | 0.0357 | +0.0000 | 8/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0439 † | 0.0731 | 0.0439 | +0.0000 | 5/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0380 † | 0.0438 | 0.0380 | +0.0000 | 6/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0502 † | 0.0753 | 0.0502 | +0.0000 | 6/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2506-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0235)
- 2510-11-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0329)
- 2511-12-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0312)
- 2512-2601-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0363)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 0/4 held-out rolls (needs 3), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0000.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3603 | 0.3676 |
| wb_high | 0.0403 | 0.0776 |
| D_max | 0.0538 | 0.0619 |
| offset | 0.0040 | 0.0040 |
| black | 0.0645 | 0.0796 |
| exposure | 0.0929 | 0.1235 |
| gamma | 0.3172 | 0.3323 |
| soft_clip | 0.0727 | 0.1074 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.04, highlights 0.12; D_max 1.919, offset +0.0191, gamma 4.75, soft_clip 0.667; tone (anchored) 0.2768 / 1.0238

### Black & white rolls — the B&W look (`prior_bw`)

109 GT frames over 3 B&W roll(s) (2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 2209-3 | 37 | 0.0250 | 0.0256 | +0.0005 | 18/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0156 | 0.0149 | -0.0007 | 13/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0187 | 0.0198 | +0.0012 | 18/38 | 0 / 0 |

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2209-3: 2026-12-05_024536_inversion_nn_direct_04: its ground truth changed since that session (digest 8de69050a0d42aad -> f377a9f0307be28e)
- 2306-07-1: 2026-12-05_024536_inversion_nn_direct_04: its ground truth changed since that session (digest 692599930076cdae -> 3328d9242ceaed20)
- 2308-10-1: 2026-12-05_024536_inversion_nn_direct_04: its ground truth changed since that session (digest 79dd55116ccdef2d -> a7222a79a74d1bb2)

**B&W verdict: DO NOT ADOPT** — the B&W prior beats the baseline B&W inversion on 1/3 held-out B&W rolls (needs 3), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 3 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.78, soft_clip 0.750, tone 0.2358 / 1.0328 — NOT written: B&W rolls keep their current inversion.

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0400
- median_base_total: 0.0307
- median_delta: 0.0106
- frames_improved: 25
- median_luma: 0.0363
- median_color: 0.0254
- median_hi999: 0.0198
- max_clip: 0.0030
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 150
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2506-1  (prep 0.17s)
```
{
  "n": 38,
  "median_total": 0.035706121619093964,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.11378692013295189
    },
    {
      "stem": "DSC_0024",
      "total": 0.11097379860436525
    },
    {
      "stem": "DSC_0013",
      "total": 0.07396171953012129
    },
    {
      "stem": "DSC_0008",
      "total": 0.06943867991125487
    },
    {
      "stem": "DSC_0018",
      "total": 0.06750072247364164
    }
  ],
  "median_base_total": 0.023502065136342676,
  "frames_improved": 8
}
```
### 2510-11-1  (prep 0.18s)
```
{
  "n": 38,
  "median_total": 0.04385524048836403,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.11885121621116806
    },
    {
      "stem": "DSC_0005",
      "total": 0.10145116937322746
    },
    {
      "stem": "DSC_0009",
      "total": 0.10126830751785387
    },
    {
      "stem": "DSC_0003",
      "total": 0.10066999163198592
    },
    {
      "stem": "DSC_0004",
      "total": 0.08954121184995574
    }
  ],
  "median_base_total": 0.03286151489649601,
  "frames_improved": 5
}
```
### 2511-12-1  (prep 0.17s)
```
{
  "n": 37,
  "median_total": 0.038003727919900254,
  "worst_frames": [
    {
      "stem": "DSC_0015",
      "total": 0.09331787965834741
    },
    {
      "stem": "DSC_0017",
      "total": 0.08880884763192569
    },
    {
      "stem": "DSC_0025",
      "total": 0.08445945231417924
    },
    {
      "stem": "DSC_0030",
      "total": 0.0738856183625154
    },
    {
      "stem": "DSC_0036",
      "total": 0.07072589582194931
    }
  ],
  "median_base_total": 0.03123842407611903,
  "frames_improved": 6
}
```
### 2512-2601-1  (prep 0.17s)
```
{
  "n": 37,
  "median_total": 0.05022960996310915,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.18725213793831316
    },
    {
      "stem": "DSC_0009",
      "total": 0.1732071826204633
    },
    {
      "stem": "DSC_0015",
      "total": 0.1483482685365336
    },
    {
      "stem": "DSC_0013",
      "total": 0.13362565552123729
    },
    {
      "stem": "DSC_0037",
      "total": 0.11707332032404695
    }
  ],
  "median_base_total": 0.03626296819312217,
  "frames_improved": 6
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0008 | 0.1873 | 0.2062 | 0.0283 | 0.0272 | 0.0000 | False | 0.1467 | 0.0000 | 0.0406 | 0.2145 |
| 2512-2601-1 | DSC_0009 | 0.1732 | 0.1902 | 0.0298 | 0.0315 | 0.0001 | False | 0.1124 | 0.0001 | 0.0608 | 0.1872 |
| 2512-2601-1 | DSC_0015 | 0.1483 | 0.1358 | 0.0247 | 0.0675 | 0.0000 | False | 0.1309 | 0.0000 | 0.0175 | 0.1289 |
| 2512-2601-1 | DSC_0013 | 0.1336 | 0.1481 | 0.0268 | 0.0257 | 0.0000 | False | 0.1107 | 0.0000 | 0.0229 | 0.1459 |
| 2510-11-1 | DSC_0010 | 0.1189 | 0.1396 | 0.0632 | 0.0215 | 0.0000 | False | 0.0893 | 0.0000 | 0.0295 | 0.0748 |
| 2512-2601-1 | DSC_0037 | 0.1171 | 0.1310 | 0.0337 | 0.0320 | 0.0000 | False | 0.0791 | 0.0000 | 0.0379 | 0.1604 |
| 2512-2601-1 | DSC_0016 | 0.1164 | 0.1047 | 0.0249 | 0.0332 | 0.0000 | False | 0.0940 | 0.0000 | 0.0224 | 0.0957 |
| 2506-1 | DSC_0029 | 0.1138 | 0.1227 | 0.0312 | 0.0726 | 0.0000 | False | 0.0861 | 0.0000 | 0.0277 | 0.1173 |
| 2506-1 | DSC_0024 | 0.1110 | 0.0991 | 0.0272 | 0.0040 | 0.0000 | False | 0.0841 | 0.0000 | 0.0269 | 0.0868 |
| 2510-11-1 | DSC_0005 | 0.1015 | 0.1234 | 0.0687 | 0.0234 | 0.0000 | False | 0.0632 | 0.0000 | 0.0383 | 0.0584 |
| 2510-11-1 | DSC_0009 | 0.1013 | 0.1227 | 0.0515 | 0.0187 | 0.0000 | False | 0.0794 | 0.0000 | 0.0219 | 0.0553 |
| 2510-11-1 | DSC_0003 | 0.1007 | 0.1184 | 0.0672 | 0.0345 | 0.0000 | False | 0.0752 | 0.0000 | 0.0255 | 0.0589 |
| 2512-2601-1 | DSC_0014 | 0.0997 | 0.1134 | 0.0260 | 0.0273 | 0.0000 | False | 0.0881 | 0.0000 | 0.0116 | 0.1367 |
| 2512-2601-1 | DSC_0034 | 0.0941 | 0.1045 | 0.0381 | 0.0216 | 0.0000 | False | 0.0330 | 0.0000 | 0.0612 | 0.1074 |
| 2511-12-1 | DSC_0015 | 0.0933 | 0.0860 | 0.0163 | 0.0113 | 0.0000 | False | 0.0843 | 0.0000 | 0.0090 | 0.0913 |
