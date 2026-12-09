# Calibration session — inversion_nn_direct

- comment: Chain 08Dec2026b, inversion step re-run after a Windows restart killed it at 02:29 (session 2026-12-09_022929_retrain_chain_09); adopt_all per the user ('yes adopt'), so its B&W prior is the freshly fitted one — retrain chain 08Dec2026b, step 5 (inversion) on chain_08Dec2026b_4_crop_bw
- created: 2026-12-09T07:43:21
- git commit: 835017f
- rolls: 1905-1, 2209-3, 2305-1, 2306-07-1, 2308-10-1, 2404-06-1, 2406-07-1, 2410-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs your edit's render, picture vs picture over your crop; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_08Dec2026b_4_crop_bw)
- base preset: chain_08Dec2026b_4_crop_bw (vignette: vignette_05Dec2026 · film_base: nn_base_08Dec2026b · crop: nn_crop_bw_08Dec2026b · inversion: nn_direct_06Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 773.36s (prep 3.65s)
- objective: 0.0279 (analytical base) -> 0.0340 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_08Dec2026b_4_crop_bw` — its vignette / film base / crop feed the model; its OWN inversion (its direct model) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: the picture metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2305-1 | 39 | 0.0269 | 0.0446 | 0.0331 | +0.0062 | 10/39 | 0 / 0 |
| 2404-06-1 | 37 | 0.0290 | 0.0504 | 0.0357 | +0.0067 | 10/37 | 0 / 0 |
| 2406-07-1 | 37 | 0.0233 | 0.0399 | 0.0330 | +0.0097 | 10/37 | 0 / 0 |
| 2410-1 | 39 | 0.0688 | 0.0775 | 0.0676 | -0.0012 | 28/39 | 0 / 0 |
| 2506-1 | 38 | 0.0167 | 0.0409 | 0.0283 | +0.0116 | 10/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0225 | 0.0575 | 0.0286 | +0.0061 | 10/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0290 | 0.0376 | 0.0277 | -0.0013 | 21/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0443 | 0.0594 | 0.0387 | -0.0056 | 16/37 | 0 / 0 |

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 2305-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest ad6e58861d51b30b -> 4552d97f21531815)
- 2404-06-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest b155618e1728f3cb -> d56bbf646996ab3b)
- 2406-07-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest 1fb50b208e36a980 -> c825bc479e47bdf3)
- 2506-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest 907d218a241c99fa -> 800c712315532c45)
- 2510-11-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest 8078371e1f0462d9 -> d1d7df3986fc2f4f)
- 2511-12-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest c97b5a331fc77254 -> bfcce299284e0683)
- 2512-2601-1: 2026-12-07_034324_inversion_nn_direct_09: its ground truth changed since that session (digest 3a2201a1dd23449d -> f3059cf378da3efb)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 3/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0040.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3262 | 0.3334 |
| wb_high | 0.0244 | 0.0321 |
| D_max | 0.0018 | 0.0201 |
| offset | 0.0006 | 0.0033 |
| black | 0.0391 | 0.0540 |
| exposure | 0.0300 | 0.0585 |
| gamma | 0.2464 | 0.2377 |
| soft_clip | 0.0024 | 0.0068 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.00, highlights 0.11; D_max 1.991, offset +0.0131, gamma 5.01, soft_clip 0.677; tone (anchored) 0.3130 / 1.0270

### Black & white rolls — the B&W look (`prior_bw`)

146 GT frames over 4 B&W roll(s) (1905-1, 2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 1905-1 | 37 | 0.0384 | 0.0366 | -0.0018 | 18/37 | 0 / 0 |
| 2209-3 | 37 | 0.0277 | 0.0299 | +0.0022 | 22/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0147 | 0.0145 | -0.0002 | 16/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0205 | 0.0179 | -0.0026 | 16/38 | 0 / 0 |

‡ recorded held-out result NOT used: the roll's ground truth changed since the base model's training session, so its baseline is the live score:

- 1905-1: 2026-12-05_235325_inversion_nn_direct_08: its ground truth changed since that session (digest e1fa73c97b0db097 -> 7451d3f982580c00)
- 2209-3: 2026-12-05_235325_inversion_nn_direct_08: its ground truth changed since that session (digest f377a9f0307be28e -> 3add459340493dcb)
- 2306-07-1: 2026-12-05_235325_inversion_nn_direct_08: its ground truth changed since that session (digest 3328d9242ceaed20 -> 5293068cf154095d)
- 2308-10-1: 2026-12-05_235325_inversion_nn_direct_08: its ground truth changed since that session (digest a7222a79a74d1bb2 -> 201eebc3c51df298)

**B&W verdict: ADOPT** — the B&W prior beats the baseline B&W inversion on 3/4 held-out B&W rolls (needs 3), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 4 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.88, soft_clip 0.750, tone 0.2364 / 1.0348 — written to the model (`prior_bw`): darktable runs B&W rolls on it.

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0340
- median_base_total: 0.0279
- median_delta: 0.0050
- frames_improved: 115
- median_luma: 0.0302
- median_color: 0.0108
- median_hi999: 0.0098
- max_clip: 0.0042
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 302
- scored: out-of-fold (held-out)
- verdict: DO NOT ADOPT

## Per-roll

### 2305-1  (prep 0.39s)
```
{
  "n": 39,
  "median_total": 0.03311529744298849,
  "worst_frames": [
    {
      "stem": "DSC_0018",
      "total": 0.10547117847987064
    },
    {
      "stem": "DSC_0017",
      "total": 0.0981814920524689
    },
    {
      "stem": "DSC_0003",
      "total": 0.08484652406826786
    },
    {
      "stem": "DSC_0002",
      "total": 0.07064640635527576
    },
    {
      "stem": "DSC_0007",
      "total": 0.07057517762828379
    }
  ],
  "median_base_total": 0.026936892530090174,
  "frames_improved": 10
}
```
### 2404-06-1  (prep 0.36s)
```
{
  "n": 37,
  "median_total": 0.03570349846584915,
  "worst_frames": [
    {
      "stem": "DSC_0016",
      "total": 0.13344884420009392
    },
    {
      "stem": "DSC_0033",
      "total": 0.13286213229688892
    },
    {
      "stem": "DSC_0015",
      "total": 0.111748908614004
    },
    {
      "stem": "DSC_0034",
      "total": 0.09144276799458538
    },
    {
      "stem": "DSC_0035",
      "total": 0.08887207303313455
    }
  ],
  "median_base_total": 0.028965568721326575,
  "frames_improved": 10
}
```
### 2406-07-1  (prep 0.37s)
```
{
  "n": 37,
  "median_total": 0.033017886102166306,
  "worst_frames": [
    {
      "stem": "DSC_0013",
      "total": 0.15235727955112477
    },
    {
      "stem": "DSC_0012",
      "total": 0.1260864973897751
    },
    {
      "stem": "DSC_0011",
      "total": 0.09881197344422603
    },
    {
      "stem": "DSC_0003",
      "total": 0.08230986840945996
    },
    {
      "stem": "DSC_0018",
      "total": 0.07523739888721169
    }
  ],
  "median_base_total": 0.02331250418756382,
  "frames_improved": 10
}
```
### 2410-1  (prep 0.43s)
```
{
  "n": 39,
  "median_total": 0.06756560212571583,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.19205147265265543
    },
    {
      "stem": "DSC_0005",
      "total": 0.16310801306942135
    },
    {
      "stem": "DSC_0004",
      "total": 0.15791124268428305
    },
    {
      "stem": "DSC_0034",
      "total": 0.15744181814587277
    },
    {
      "stem": "DSC_0013",
      "total": 0.13840540082208422
    }
  ],
  "median_base_total": 0.06880064539530437,
  "frames_improved": 28
}
```
### 2506-1  (prep 0.21s)
```
{
  "n": 38,
  "median_total": 0.028347561190955682,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.12289271931514466
    },
    {
      "stem": "DSC_0008",
      "total": 0.11444628870259661
    },
    {
      "stem": "DSC_0017",
      "total": 0.10081331312362514
    },
    {
      "stem": "DSC_0024",
      "total": 0.09598523890196599
    },
    {
      "stem": "DSC_0012",
      "total": 0.09216412529061628
    }
  ],
  "median_base_total": 0.0167298398589592,
  "frames_improved": 10
}
```
### 2510-11-1  (prep 0.2s)
```
{
  "n": 38,
  "median_total": 0.028603512814817492,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.08224527777222264
    },
    {
      "stem": "DSC_0004",
      "total": 0.0793818918348596
    },
    {
      "stem": "DSC_0005",
      "total": 0.07732640621860513
    },
    {
      "stem": "DSC_0026",
      "total": 0.06254122002113092
    },
    {
      "stem": "DSC_0019",
      "total": 0.06170193882596823
    }
  ],
  "median_base_total": 0.022466392350049977,
  "frames_improved": 10
}
```
### 2511-12-1  (prep 0.23s)
```
{
  "n": 37,
  "median_total": 0.027695872569752655,
  "worst_frames": [
    {
      "stem": "DSC_0030",
      "total": 0.0706133446052918
    },
    {
      "stem": "DSC_0002",
      "total": 0.06988972286620045
    },
    {
      "stem": "DSC_0015",
      "total": 0.06723269554202384
    },
    {
      "stem": "DSC_0032",
      "total": 0.06423207056156995
    },
    {
      "stem": "DSC_0026",
      "total": 0.06210764252114836
    }
  ],
  "median_base_total": 0.029007878675255425,
  "frames_improved": 21
}
```
### 2512-2601-1  (prep 0.2s)
```
{
  "n": 37,
  "median_total": 0.03866393891973373,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.15857382623035152
    },
    {
      "stem": "DSC_0009",
      "total": 0.15123476361355115
    },
    {
      "stem": "DSC_0001",
      "total": 0.12607153553338568
    },
    {
      "stem": "DSC_0016",
      "total": 0.12344100564088452
    },
    {
      "stem": "DSC_0034",
      "total": 0.1130239402098922
    }
  ],
  "median_base_total": 0.0442967274403921,
  "frames_improved": 16
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2410-1 | DSC_0033 | 0.1921 | 0.1736 | 0.0350 | 0.0110 | 0.0000 | False | 0.2011 | 0.0000 | -0.0091 | 0.2878 |
| 2410-1 | DSC_0005 | 0.1631 | 0.1540 | 0.0166 | 0.0135 | 0.0000 | False | 0.1758 | 0.0000 | -0.0127 | 0.2235 |
| 2512-2601-1 | DSC_0008 | 0.1586 | 0.1587 | 0.0009 | 0.0001 | 0.0042 | False | 0.1737 | 0.0042 | -0.0151 | 0.2214 |
| 2410-1 | DSC_0004 | 0.1579 | 0.1502 | 0.0141 | 0.0199 | 0.0000 | False | 0.1707 | 0.0000 | -0.0128 | 0.2164 |
| 2410-1 | DSC_0034 | 0.1574 | 0.1434 | 0.0283 | 0.0205 | 0.0000 | False | 0.1712 | 0.0000 | -0.0138 | 0.2111 |
| 2406-07-1 | DSC_0013 | 0.1524 | 0.1570 | 0.0141 | 0.0036 | 0.0000 | False | 0.1348 | 0.0000 | 0.0176 | 0.0967 |
| 2512-2601-1 | DSC_0009 | 0.1512 | 0.1529 | 0.0057 | 0.0002 | 0.0000 | False | 0.1166 | 0.0000 | 0.0347 | 0.1853 |
| 2410-1 | DSC_0013 | 0.1384 | 0.1396 | 0.0038 | 0.0174 | 0.0000 | False | 0.1537 | 0.0000 | -0.0153 | 0.1175 |
| 2404-06-1 | DSC_0016 | 0.1334 | 0.1359 | 0.0096 | 0.0191 | 0.0000 | False | 0.1285 | 0.0000 | 0.0050 | 0.1330 |
| 2410-1 | DSC_0007 | 0.1330 | 0.1344 | 0.0020 | 0.0268 | 0.0000 | False | 0.1415 | 0.0000 | -0.0085 | 0.1802 |
| 2404-06-1 | DSC_0033 | 0.1329 | 0.1427 | 0.0204 | 0.0056 | 0.0000 | False | 0.1356 | 0.0000 | -0.0027 | 0.0845 |
| 2410-1 | DSC_0027 | 0.1300 | 0.1181 | 0.0249 | 0.0193 | 0.0000 | False | 0.1408 | 0.0000 | -0.0108 | 0.2388 |
| 2406-07-1 | DSC_0012 | 0.1261 | 0.1341 | 0.0181 | 0.0018 | 0.0000 | False | 0.1123 | 0.0000 | 0.0138 | 0.0879 |
| 2512-2601-1 | DSC_0001 | 0.1261 | 0.1214 | 0.0106 | 0.0326 | 0.0000 | False | 0.0889 | 0.0000 | 0.0372 | 0.1133 |
| 2512-2601-1 | DSC_0016 | 0.1234 | 0.1192 | 0.0130 | 0.0268 | 0.0000 | False | 0.0790 | 0.0000 | 0.0444 | 0.0859 |
