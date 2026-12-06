# Calibration session — inversion_nn_direct

- comment: Resume of retrain chain 05Dec2026 at the B&W mono crop step, on chain_05Dec2026_3_crop (re-fitted vignette for roll 2209-3; film base + colour crop retrains adopted by the user's decision despite borderline verdicts — the crop's loss is one end-of-strip frame, 2510-11-1 DSC_0040). Baselines: the base models' recorded held-out results, re-scored under today's roll guard. — retrain chain 05Dec2026, step 5 (inversion) on chain_05Dec2026_3_crop
- created: 2026-12-05T02:39:02
- git commit: 89b0c0a
- rolls: 2209-3, 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs GT-render — the inversion metric + pixels; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=chain_05Dec2026_3_crop)
- base preset: chain_05Dec2026_3_crop (vignette: vignette_05Dec2026 · film_base: nn_base_05Dec2026 · crop: nn_crop_05Dec2026 · inversion: nn_direct_01Dec2026)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 393.86s (prep 140.93s)
- objective: 0.0315 (analytical base) -> 0.0400 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `chain_05Dec2026_3_crop` — its vignette / film base / crop feed the model; its OWN inversion (its direct model where it names one, else the analytical inversion) is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: inversion-kind metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | baseline | prior only | NN | Δ vs baseline | frames improved | over clip (NN / baseline) |
|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.0344 † | 0.0377 | 0.0357 | +0.0013 | 7/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0386 † | 0.0731 | 0.0439 | +0.0052 | 10/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0352 † | 0.0438 | 0.0380 | +0.0028 | 7/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0520 † | 0.0753 | 0.0502 | -0.0018 | 6/37 | 0 / 0 |

† held-out baseline: the base model was TRAINED on this roll, so its baseline is its own held-out result recorded in its training session (measured on that session's upstream stages + ground truth), not its in-sample score:

- 2506-1: from `2026-12-01_024149_inversion_nn_direct_02` (live in-sample 0.0225)
- 2510-11-1: from `2026-12-01_024149_inversion_nn_direct_02` (live in-sample 0.0349)
- 2511-12-1: from `2026-12-01_024149_inversion_nn_direct_02` (live in-sample 0.0321)
- 2512-2601-1: from `2026-12-01_024149_inversion_nn_direct_02` (live in-sample 0.0376)

**Verdict: DO NOT ADOPT** — NN better than the baseline inversion on 1/4 held-out rolls (needs 3), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0019.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | baseline | NN |
|---|---|---|
| wb_low | 0.3544 | 0.3676 |
| wb_high | 0.0342 | 0.0776 |
| D_max | 0.0498 | 0.0619 |
| offset | 0.0061 | 0.0040 |
| black | 0.0633 | 0.0796 |
| exposure | 0.0848 | 0.1235 |
| gamma | 0.3332 | 0.3323 |
| soft_clip | 0.0675 | 0.1074 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.04, highlights 0.12; D_max 1.919, offset +0.0191, gamma 4.75, soft_clip 0.667; tone (anchored) 0.2768 / 1.0238

### Black & white rolls — the B&W look (`prior_bw`)

109 GT frames over 3 B&W roll(s) (2209-3, 2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | baseline B&W | B&W prior | Δ | frames improved | over clip (prior / baseline) |
|---|---|---|---|---|---|---|
| 2209-3 | 37 | 0.0376 | 0.0291 | -0.0085 | 22/37 | 0 / 0 |
| 2306-07-1 | 34 | 0.0237 | 0.0343 | +0.0106 | 18/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0490 | 0.0150 | -0.0341 | 34/38 | 0 / 0 |

**B&W verdict: DO NOT ADOPT** — the B&W prior beats the baseline B&W inversion on 2/3 held-out B&W rolls (needs 3), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 3 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.77, soft_clip 0.750, tone 0.2239 / 1.0282 — NOT written: B&W rolls keep their current inversion.

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0400
- median_base_total: 0.0315
- median_delta: 0.0102
- frames_improved: 30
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

### 2506-1  (prep 19.11s)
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
  "median_base_total": 0.022530526262823314,
  "frames_improved": 7
}
```
### 2510-11-1  (prep 19.55s)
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
  "median_base_total": 0.03490526104794594,
  "frames_improved": 10
}
```
### 2511-12-1  (prep 18.5s)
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
  "median_base_total": 0.03212750182256671,
  "frames_improved": 7
}
```
### 2512-2601-1  (prep 18.14s)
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
  "median_base_total": 0.03758750354464574,
  "frames_improved": 6
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0008 | 0.1873 | 0.2062 | 0.0283 | 0.0272 | 0.0000 | False | 0.1407 | 0.0000 | 0.0465 | 0.2145 |
| 2512-2601-1 | DSC_0009 | 0.1732 | 0.1902 | 0.0298 | 0.0315 | 0.0001 | False | 0.1056 | 0.0001 | 0.0676 | 0.1872 |
| 2512-2601-1 | DSC_0015 | 0.1483 | 0.1358 | 0.0247 | 0.0675 | 0.0000 | False | 0.1294 | 0.0000 | 0.0190 | 0.1289 |
| 2512-2601-1 | DSC_0013 | 0.1336 | 0.1481 | 0.0268 | 0.0257 | 0.0000 | False | 0.1126 | 0.0000 | 0.0210 | 0.1459 |
| 2510-11-1 | DSC_0010 | 0.1189 | 0.1396 | 0.0632 | 0.0215 | 0.0000 | False | 0.0894 | 0.0000 | 0.0294 | 0.0748 |
| 2512-2601-1 | DSC_0037 | 0.1171 | 0.1310 | 0.0337 | 0.0320 | 0.0000 | False | 0.0828 | 0.0000 | 0.0342 | 0.1604 |
| 2512-2601-1 | DSC_0016 | 0.1164 | 0.1047 | 0.0249 | 0.0332 | 0.0000 | False | 0.0957 | 0.0000 | 0.0207 | 0.0957 |
| 2506-1 | DSC_0029 | 0.1138 | 0.1227 | 0.0312 | 0.0726 | 0.0000 | False | 0.0922 | 0.0000 | 0.0216 | 0.1173 |
| 2506-1 | DSC_0024 | 0.1110 | 0.0991 | 0.0272 | 0.0040 | 0.0000 | False | 0.0853 | 0.0000 | 0.0257 | 0.0868 |
| 2510-11-1 | DSC_0005 | 0.1015 | 0.1234 | 0.0687 | 0.0234 | 0.0000 | False | 0.0663 | 0.0000 | 0.0351 | 0.0584 |
| 2510-11-1 | DSC_0009 | 0.1013 | 0.1227 | 0.0515 | 0.0187 | 0.0000 | False | 0.0789 | 0.0000 | 0.0223 | 0.0553 |
| 2510-11-1 | DSC_0003 | 0.1007 | 0.1184 | 0.0672 | 0.0345 | 0.0000 | False | 0.0755 | 0.0000 | 0.0252 | 0.0589 |
| 2512-2601-1 | DSC_0014 | 0.0997 | 0.1134 | 0.0260 | 0.0273 | 0.0000 | False | 0.0907 | 0.0000 | 0.0090 | 0.1367 |
| 2512-2601-1 | DSC_0034 | 0.0941 | 0.1045 | 0.0381 | 0.0216 | 0.0000 | False | 0.0303 | 0.0000 | 0.0638 | 0.1074 |
| 2511-12-1 | DSC_0015 | 0.0933 | 0.0860 | 0.0163 | 0.0113 | 0.0000 | False | 0.0833 | 0.0000 | 0.0100 | 0.0913 |
