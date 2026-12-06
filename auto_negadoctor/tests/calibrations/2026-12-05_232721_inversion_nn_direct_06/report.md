# Calibration session — inversion_nn_direct

- comment: New ground-truth rolls: 1905-1 (B&W; crop + film base + look) and 2305-1 (colour; was film-base-only, now crop + film base + look too). Base: the active chain_05Dec2026. — retrain chain 05Dec2026b, step 5 (inversion) on chain_05Dec2026b_4_crop_bw
- created: 2026-12-05T23:18:20
- git commit: 89b0c0a
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_05Dec2026b_4_crop_bw)
- base preset: chain_05Dec2026b_4_crop_bw (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_bw_05Dec2026b · inversion: nn_direct_05Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 540.75s (prep 172.08s)
- objective: 0.0337 (analytical base) -> 0.0535 (this session)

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
| 2305-1 | 39 | 0.0583 | 0.0444 | 0.0583 | -0.0000 | 12/39 | 0 / 0 |
| 2506-1 | 38 | 0.0357 † | 0.0321 | 0.0558 | +0.0201 | 6/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0439 † | 0.0669 | 0.0478 | +0.0039 | 10/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0380 † | 0.0408 | 0.0391 | +0.0011 | 11/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0502 † | 0.0751 | 0.0632 | +0.0130 | 6/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2506-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0235)
- 2510-11-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0329)
- 2511-12-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0312)
- 2512-2601-1: from `2026-12-05_024536_inversion_nn_direct_04` (live in-sample 0.0363)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 1/5 held-out rolls (needs 4), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0076.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3731 | 0.3857 |
| wb_high | 0.0446 | 0.0708 |
| D_max | 0.0530 | 0.0697 |
| offset | 0.0034 | 0.0033 |
| black | 0.0729 | 0.0729 |
| exposure | 0.0856 | 0.0971 |
| gamma | 0.3452 | 0.3638 |
| soft_clip | 0.0647 | 0.0806 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.00, highlights 0.12; D_max 1.963, offset +0.0191, gamma 4.95, soft_clip 0.665; tone (anchored) 0.2881 / 1.0239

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

- median_total: 0.0535
- median_base_total: 0.0337
- median_delta: 0.0072
- frames_improved: 45
- median_luma: 0.0488
- median_color: 0.0183
- median_hi999: 0.0184
- max_clip: 0.0020
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 189
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT
- base_heldout_rolls: ['2506-1', '2510-11-1', '2511-12-1', '2512-2601-1']

## Per-roll

### 2305-1  (prep 20.01s)
```
{
  "n": 39,
  "median_total": 0.05832594913363764,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.13534825291911576
    },
    {
      "stem": "DSC_0018",
      "total": 0.13342457781542158
    },
    {
      "stem": "DSC_0015",
      "total": 0.11255687763739852
    },
    {
      "stem": "DSC_0003",
      "total": 0.10878502047240912
    },
    {
      "stem": "DSC_0039",
      "total": 0.10799378219423743
    }
  ],
  "median_base_total": 0.05832594949715855,
  "frames_improved": 12
}
```
### 2506-1  (prep 19.56s)
```
{
  "n": 38,
  "median_total": 0.055833274467004076,
  "worst_frames": [
    {
      "stem": "DSC_0018",
      "total": 0.13798480023890777
    },
    {
      "stem": "DSC_0032",
      "total": 0.1126764254957987
    },
    {
      "stem": "DSC_0031",
      "total": 0.098094834150191
    },
    {
      "stem": "DSC_0006",
      "total": 0.09754687154910795
    },
    {
      "stem": "DSC_0026",
      "total": 0.09020372577116671
    }
  ],
  "median_base_total": 0.023502065136342676,
  "frames_improved": 6
}
```
### 2510-11-1  (prep 19.8s)
```
{
  "n": 38,
  "median_total": 0.04776421191537702,
  "worst_frames": [
    {
      "stem": "DSC_0019",
      "total": 0.10088965459292176
    },
    {
      "stem": "DSC_0032",
      "total": 0.09734846896618621
    },
    {
      "stem": "DSC_0006",
      "total": 0.09446645868793664
    },
    {
      "stem": "DSC_0024",
      "total": 0.08840739200545994
    },
    {
      "stem": "DSC_0010",
      "total": 0.08112659535531219
    }
  ],
  "median_base_total": 0.03286151489649601,
  "frames_improved": 10
}
```
### 2511-12-1  (prep 18.95s)
```
{
  "n": 37,
  "median_total": 0.03910825193814538,
  "worst_frames": [
    {
      "stem": "DSC_0017",
      "total": 0.1031340164461616
    },
    {
      "stem": "DSC_0016",
      "total": 0.0663406748835605
    },
    {
      "stem": "DSC_0015",
      "total": 0.06585294110521302
    },
    {
      "stem": "DSC_0008",
      "total": 0.06199182831116492
    },
    {
      "stem": "DSC_0003",
      "total": 0.06102436539168557
    }
  ],
  "median_base_total": 0.03123842407611903,
  "frames_improved": 11
}
```
### 2512-2601-1  (prep 19.18s)
```
{
  "n": 37,
  "median_total": 0.06320610354989924,
  "worst_frames": [
    {
      "stem": "DSC_0009",
      "total": 0.21049148857960157
    },
    {
      "stem": "DSC_0008",
      "total": 0.21010260641633804
    },
    {
      "stem": "DSC_0013",
      "total": 0.14483105235810986
    },
    {
      "stem": "DSC_0037",
      "total": 0.14274171916997955
    },
    {
      "stem": "DSC_0034",
      "total": 0.12366820029306895
    }
  ],
  "median_base_total": 0.03626296819312217,
  "frames_improved": 6
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0009 | 0.2105 | 0.2088 | 0.0103 | 0.0320 | 0.0001 | False | 0.1124 | 0.0001 | 0.0981 | 0.1961 |
| 2512-2601-1 | DSC_0008 | 0.2101 | 0.2174 | 0.0149 | 0.0263 | 0.0000 | False | 0.1467 | 0.0000 | 0.0634 | 0.2175 |
| 2512-2601-1 | DSC_0013 | 0.1448 | 0.1550 | 0.0237 | 0.0249 | 0.0000 | False | 0.1107 | 0.0000 | 0.0341 | 0.1474 |
| 2512-2601-1 | DSC_0037 | 0.1427 | 0.1426 | 0.0313 | 0.0312 | 0.0000 | False | 0.0791 | 0.0000 | 0.0636 | 0.1624 |
| 2506-1 | DSC_0018 | 0.1380 | 0.1352 | 0.0087 | 0.0562 | 0.0000 | False | 0.0690 | 0.0000 | 0.0690 | 0.0444 |
| 2305-1 | DSC_0017 | 0.1353 | 0.1481 | 0.0305 | 0.0169 | 0.0000 | False | 0.1353 | 0.0000 | 0.0000 | 0.0801 |
| 2305-1 | DSC_0018 | 0.1334 | 0.1513 | 0.0366 | 0.0407 | 0.0000 | False | 0.1334 | 0.0000 | -0.0000 | 0.0596 |
| 2512-2601-1 | DSC_0034 | 0.1237 | 0.1174 | 0.0368 | 0.0211 | 0.0000 | False | 0.0330 | 0.0000 | 0.0907 | 0.1167 |
| 2512-2601-1 | DSC_0014 | 0.1235 | 0.1292 | 0.0150 | 0.0267 | 0.0000 | False | 0.0881 | 0.0000 | 0.0354 | 0.1399 |
| 2512-2601-1 | DSC_0035 | 0.1221 | 0.1157 | 0.0347 | 0.0236 | 0.0000 | False | 0.0546 | 0.0000 | 0.0675 | 0.1348 |
| 2512-2601-1 | DSC_0015 | 0.1181 | 0.1095 | 0.0187 | 0.0668 | 0.0000 | False | 0.1309 | 0.0000 | -0.0128 | 0.1245 |
| 2506-1 | DSC_0032 | 0.1127 | 0.1041 | 0.0121 | 0.0042 | 0.0000 | False | 0.0375 | 0.0003 | 0.0751 | 0.0276 |
| 2305-1 | DSC_0015 | 0.1126 | 0.1231 | 0.0201 | 0.0102 | 0.0000 | False | 0.1126 | 0.0000 | 0.0000 | 0.0499 |
| 2305-1 | DSC_0003 | 0.1088 | 0.1119 | 0.0317 | 0.0412 | 0.0000 | False | 0.1088 | 0.0000 | 0.0000 | 0.0611 |
| 2305-1 | DSC_0039 | 0.1080 | 0.1003 | 0.0145 | 0.0207 | 0.0000 | False | 0.1080 | 0.0000 | 0.0000 | 0.0910 |
