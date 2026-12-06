# Calibration session — inversion_nn_direct

- comment: Resumed after the user adopted the colour-crop retrain (2026-12-05_212353_crop_nn_12, lost 2/5) and the chain's B&W mono crop: preset chain_05Dec2026b_4_crops. New GT rolls 1905-1 (B&W) + 2305-1 (colour, Kodak Vision 250D; the other colour rolls are Kodak Gold 200). — retrain chain 05Dec2026b, step 5 (inversion) on chain_05Dec2026b_4_crops
- created: 2026-12-05T23:44:30
- git commit: 89b0c0a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_05Dec2026b_4_crops)
- base preset: chain_05Dec2026b_4_crops (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026b · inversion: nn_direct_05Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 534.76s (prep 166.49s)
- objective: 0.0337 (analytical base) -> 0.0527 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026b_4_crops` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0567 | 0.0437 | 0.0570 | +0.0002 | 1/39 | 0 / 0 |
| 2506-1 | 38 | 0.0357 † | 0.0315 | 0.0560 | +0.0203 | 6/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0439 † | 0.0671 | 0.0483 | +0.0044 | 10/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0380 † | 0.0407 | 0.0388 | +0.0007 | 12/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0502 † | 0.0750 | 0.0633 | +0.0131 | 6/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2506-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0235)
- 2510-11-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0329)
- 2511-12-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0313)
- 2512-2601-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0363)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 0/5 held-out rolls (needs 4), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0077.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3731 | 0.3860 |
| wb_high | 0.0446 | 0.0710 |
| D_max | 0.0530 | 0.0691 |
| offset | 0.0034 | 0.0039 |
| black | 0.0741 | 0.0726 |
| exposure | 0.0859 | 0.0977 |
| gamma | 0.3452 | 0.3716 |
| soft_clip | 0.0647 | 0.0800 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.00, highlights 0.13; D_max 1.963, offset +0.0191, gamma 4.95, soft_clip 0.665; tone (anchored) 0.2881 / 1.0239

### Black & white rolls — the B&W look (`prior_bw`)

146 GT frames over 4 B&W roll(s) (1905-1, 2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 0.0506 | 0.0418 | -0.0087 | 22/37 | 0 / 0 |
| 2209-3 | 37 | 0.0250 | 0.0233 | -0.0017 | 20/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0156 | 0.0146 | -0.0010 | 16/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0187 | 0.0192 | +0.0005 | 22/38 | 0 / 0 |

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2209-3: 2026-12-05_024536_inversion_nn_direct_04: its ground truth changed since that session (digest 8de69050a0d42aad -> f377a9f0307be28e)
- 2306-07-1: 2026-12-05_024536_inversion_nn_direct_04: its ground truth changed since that session (digest 692599930076cdae -> 3328d9242ceaed20)
- 2308-10-1: 2026-12-05_024536_inversion_nn_direct_04: its ground truth changed since that session (digest 79dd55116ccdef2d -> a7222a79a74d1bb2)

**B&W verdict: ADOPT** — the B&W prior beats the baseline B&W inversion on 3/4 held-out B&W rolls (needs 3), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 4 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.88, soft_clip 0.750, tone 0.2376 / 1.0349 — written to the model (`prior_bw`): darktable runs B&W rolls on it.

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0527
- median_base_total: 0.0337
- median_delta: 0.0074
- frames_improved: 35
- median_luma: 0.0490
- median_color: 0.0184
- median_hi999: 0.0182
- max_clip: 0.0020
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 189
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 20.14s)
```
{
  "n": 39,
  "median_total": 0.056954295214113736,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.1356692186188813
    },
    {
      "stem": "DSC_0018",
      "total": 0.13471602661444657
    },
    {
      "stem": "DSC_0015",
      "total": 0.11262669990283802
    },
    {
      "stem": "DSC_0003",
      "total": 0.11034355460083078
    },
    {
      "stem": "DSC_0039",
      "total": 0.10945572182232471
    }
  ],
  "median_base_total": 0.05672039509356149,
  "frames_improved": 1
}
```
### 2506-1  (prep 18.94s)
```
{
  "n": 38,
  "median_total": 0.055976810732303,
  "worst_frames": [
    {
      "stem": "DSC_0018",
      "total": 0.1382299973871258
    },
    {
      "stem": "DSC_0032",
      "total": 0.11310339127691589
    },
    {
      "stem": "DSC_0031",
      "total": 0.09820069007094172
    },
    {
      "stem": "DSC_0006",
      "total": 0.09701671778898169
    },
    {
      "stem": "DSC_0026",
      "total": 0.09072650982145765
    }
  ],
  "median_base_total": 0.023501413781890197,
  "frames_improved": 6
}
```
### 2510-11-1  (prep 20.06s)
```
{
  "n": 38,
  "median_total": 0.04825223852618224,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "total": 0.10058779249461373
    },
    {
      "stem": "DSC_0032",
      "total": 0.09557498070442853
    },
    {
      "stem": "DSC_0006",
      "total": 0.0940985105555227
    },
    {
      "stem": "DSC_0024",
      "total": 0.0876635325429788
    },
    {
      "stem": "DSC_0010",
      "total": 0.08146243833836032
    }
  ],
  "median_base_total": 0.03290317428125054,
  "frames_improved": 10
}
```
### 2511-12-1  (prep 18.83s)
```
{
  "n": 37,
  "median_total": 0.03875027146029831,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.10286499416231765
    },
    {
      "stem": "DSC_0016",
      "total": 0.06718694199948913
    },
    {
      "stem": "DSC_0015",
      "total": 0.06538005174641744
    },
    {
      "stem": "DSC_0008",
      "total": 0.06238690263470852
    },
    {
      "stem": "DSC_0025",
      "total": 0.06057153279860305
    }
  ],
  "median_base_total": 0.031300839667549464,
  "frames_improved": 12
}
```
### 2512-2601-1  (prep 18.6s)
```
{
  "n": 37,
  "median_total": 0.06329293453388722,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.21014932334121342
    },
    {
      "stem": "DSC_0009",
      "total": 0.21005421345960817
    },
    {
      "stem": "DSC_0013",
      "total": 0.14531348512304823
    },
    {
      "stem": "DSC_0037",
      "total": 0.14364553048210407
    },
    {
      "stem": "DSC_0034",
      "total": 0.12414938476126715
    }
  ],
  "median_base_total": 0.03627445753904023,
  "frames_improved": 6
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0008 | 0.2101 | 0.2173 | 0.0144 | 0.0260 | 0.0000 | False | 0.1467 | 0.0000 | 0.0635 | 0.2174 |
| 2512-2601-1 | DSC_0009 | 0.2101 | 0.2082 | 0.0092 | 0.0317 | 0.0001 | False | 0.1124 | 0.0001 | 0.0977 | 0.1961 |
| 2512-2601-1 | DSC_0013 | 0.1453 | 0.1552 | 0.0237 | 0.0248 | 0.0000 | False | 0.1107 | 0.0000 | 0.0346 | 0.1473 |
| 2512-2601-1 | DSC_0037 | 0.1436 | 0.1431 | 0.0316 | 0.0309 | 0.0000 | False | 0.0798 | 0.0000 | 0.0639 | 0.1632 |
| 2506-1 | DSC_0018 | 0.1382 | 0.1354 | 0.0086 | 0.0560 | 0.0000 | False | 0.0690 | 0.0000 | 0.0692 | 0.0452 |
| 2305-1 | DSC_0017 | 0.1357 | 0.1485 | 0.0307 | 0.0172 | 0.0000 | False | 0.1355 | 0.0000 | 0.0002 | 0.0803 |
| 2305-1 | DSC_0018 | 0.1347 | 0.1528 | 0.0371 | 0.0414 | 0.0000 | False | 0.1345 | 0.0000 | 0.0002 | 0.0605 |
| 2512-2601-1 | DSC_0034 | 0.1241 | 0.1173 | 0.0371 | 0.0209 | 0.0000 | False | 0.0330 | 0.0000 | 0.0912 | 0.1167 |
| 2512-2601-1 | DSC_0014 | 0.1237 | 0.1292 | 0.0147 | 0.0264 | 0.0000 | False | 0.0880 | 0.0000 | 0.0356 | 0.1398 |
| 2512-2601-1 | DSC_0035 | 0.1224 | 0.1155 | 0.0351 | 0.0230 | 0.0000 | False | 0.0537 | 0.0000 | 0.0687 | 0.1338 |
| 2512-2601-1 | DSC_0015 | 0.1168 | 0.1083 | 0.0187 | 0.0665 | 0.0000 | False | 0.1300 | 0.0000 | -0.0133 | 0.1235 |
| 2506-1 | DSC_0032 | 0.1131 | 0.1045 | 0.0125 | 0.0041 | 0.0000 | False | 0.0375 | 0.0003 | 0.0756 | 0.0285 |
| 2305-1 | DSC_0015 | 0.1126 | 0.1231 | 0.0204 | 0.0103 | 0.0000 | False | 0.1125 | 0.0000 | 0.0002 | 0.0497 |
| 2305-1 | DSC_0003 | 0.1103 | 0.1139 | 0.0328 | 0.0411 | 0.0000 | False | 0.1101 | 0.0000 | 0.0003 | 0.0602 |
| 2305-1 | DSC_0039 | 0.1095 | 0.1019 | 0.0138 | 0.0212 | 0.0000 | False | 0.1088 | 0.0000 | 0.0006 | 0.0929 |
