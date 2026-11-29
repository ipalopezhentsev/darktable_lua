# Calibration session — inversion_nn

- comment: NN inversion (the swept default regime): leave-one-roll-out verdict + the final model trained on all rolls. Compact features, no image embedding.
- created: 2026-11-29T19:16:30
- git commit: db21516
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the NN-CORRECTED render vs GT-render (the inversion metric + pixels; with cross-validation every frame is scored by a model that never saw its roll)
- method: train+cv(epochs=80, ensemble=5, hidden=32, emb=off, base=default_better_crop_and_inversion)
- wall time: 320.92s (prep 1.32s)
- objective: 0.0480 (analytical base) -> 0.0433 (this session)

## NN inversion — train + leave-one-roll-out CV

- base preset: `default_better_crop_and_inversion` (analytical result the corrections start from)
- corrected params: wb_low [-0.5, 0.5], wb_high [-0.5, 0.5], D_max [-0.4, 0.4], offset [-0.15, 0.15], black [-0.3, 0.3], exposure [-0.5, 0.5], gamma [-0.5, 0.5], soft_clip [-0.45, 0.25]
- features: analytic, render, roll (59 dims, 5 views); no image embedding
- network: hidden [32], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 0.5
- training: 80 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: inversion-kind metric (14-bit histogram EMD over the user's crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | analytical median EMD | NN median EMD | Δ | frames improved | over clip (NN / analytical) |
|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.0347 | 0.0299 | -0.0048 | 16/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0532 | 0.0457 | -0.0074 | 24/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0457 | 0.0413 | -0.0044 | 20/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0592 | 0.0552 | -0.0040 | 19/37 | 0 / 0 |

**Verdict: ADOPT** — NN better on 4/4 held-out rolls (needs 3), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ -0.0052.

### Mean |correction| applied (param units)

| param | mean | max |
|---|---|---|
| wb_low | 0.0819 | 0.1586 |
| wb_high | 0.0275 | 0.1276 |
| D_max | 0.0113 | 0.0520 |
| offset | 0.0085 | 0.0376 |
| black | 0.0089 | 0.0429 |
| exposure | 0.0308 | 0.0727 |
| gamma | 0.0344 | 0.1233 |
| soft_clip | 0.0494 | 0.1031 |

### Model

Written to this session's `model/` folder. To USE it: copy that folder to `auto_negadoctor/presets/<name>/` — it then appears in the debug UI's preset dropdown as `nn: <name>`.


## Aggregate (all rolls)

- median_total: 0.0433
- median_base_total: 0.0480
- median_delta: -0.0025
- frames_improved: 79
- median_luma: 0.0396
- median_color: 0.0186
- median_hi999: 0.0170
- max_clip: 0.0002
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 150
- scored: out-of-fold (held-out)
- verdict: ADOPT

## Per-roll

### 2506-1  (prep 0.21s)
```
{
  "n": 38,
  "median_total": 0.029866640083614924,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.18906493992229575
    },
    {
      "stem": "DSC_0032",
      "total": 0.10368679122067333
    },
    {
      "stem": "DSC_0008",
      "total": 0.09722530220312897
    },
    {
      "stem": "DSC_0013",
      "total": 0.09708305438085806
    },
    {
      "stem": "DSC_0024",
      "total": 0.09689726842290348
    }
  ],
  "median_base_total": 0.034674513578390576,
  "frames_improved": 16
}
```
### 2510-11-1  (prep 0.24s)
```
{
  "n": 38,
  "median_total": 0.0457491798335264,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.13981847862023677
    },
    {
      "stem": "DSC_0019",
      "total": 0.12031702354256983
    },
    {
      "stem": "DSC_0007",
      "total": 0.09720711524185549
    },
    {
      "stem": "DSC_0005",
      "total": 0.08817490470740964
    },
    {
      "stem": "DSC_0016",
      "total": 0.08699623567554615
    }
  ],
  "median_base_total": 0.05319730969035014,
  "frames_improved": 24
}
```
### 2511-12-1  (prep 0.21s)
```
{
  "n": 37,
  "median_total": 0.041278391891406474,
  "worst_frames": [
    {
      "stem": "DSC_0020",
      "total": 0.18112658422505223
    },
    {
      "stem": "DSC_0008",
      "total": 0.0954635918767232
    },
    {
      "stem": "DSC_0009",
      "total": 0.08897567624745152
    },
    {
      "stem": "DSC_0003",
      "total": 0.08605974165187208
    },
    {
      "stem": "DSC_0015",
      "total": 0.0781957897483337
    }
  ],
  "median_base_total": 0.04569982439745121,
  "frames_improved": 20
}
```
### 2512-2601-1  (prep 0.23s)
```
{
  "n": 37,
  "median_total": 0.0551853117507369,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.1971362638741704
    },
    {
      "stem": "DSC_0009",
      "total": 0.17901972427223525
    },
    {
      "stem": "DSC_0037",
      "total": 0.16035662159594552
    },
    {
      "stem": "DSC_0013",
      "total": 0.1600463234473031
    },
    {
      "stem": "DSC_0035",
      "total": 0.12483429365935432
    }
  ],
  "median_base_total": 0.0591517704190534,
  "frames_improved": 19
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta |
|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0008 | 0.1971 | 0.1944 | 0.0126 | 0.0263 | 0.0000 | False | 0.1449 | 0.0000 | 0.0522 |
| 2506-1 | DSC_0029 | 0.1891 | 0.2058 | 0.0526 | 0.1155 | 0.0000 | False | 0.1855 | 0.0016 | 0.0035 |
| 2511-12-1 | DSC_0020 | 0.1811 | 0.0860 | 0.1751 | 0.0670 | 0.0000 | False | 0.2474 | 0.0023 | -0.0662 |
| 2512-2601-1 | DSC_0009 | 0.1790 | 0.1704 | 0.0146 | 0.0362 | 0.0001 | False | 0.1272 | 0.0001 | 0.0518 |
| 2512-2601-1 | DSC_0037 | 0.1604 | 0.1517 | 0.0138 | 0.0283 | 0.0000 | False | 0.1163 | 0.0000 | 0.0441 |
| 2512-2601-1 | DSC_0013 | 0.1600 | 0.1595 | 0.0213 | 0.0301 | 0.0000 | False | 0.1081 | 0.0001 | 0.0519 |
| 2510-11-1 | DSC_0010 | 0.1398 | 0.1661 | 0.0742 | 0.0283 | 0.0000 | False | 0.1590 | 0.0001 | -0.0192 |
| 2512-2601-1 | DSC_0035 | 0.1248 | 0.1099 | 0.0251 | 0.0190 | 0.0000 | False | 0.0813 | 0.0000 | 0.0435 |
| 2512-2601-1 | DSC_0015 | 0.1233 | 0.1188 | 0.0158 | 0.0665 | 0.0000 | False | 0.0890 | 0.0000 | 0.0343 |
| 2510-11-1 | DSC_0019 | 0.1203 | 0.1174 | 0.0316 | 0.0549 | 0.0000 | False | 0.1337 | 0.0000 | -0.0134 |
| 2512-2601-1 | DSC_0034 | 0.1150 | 0.0976 | 0.0331 | 0.0176 | 0.0000 | False | 0.0700 | 0.0000 | 0.0450 |
| 2512-2601-1 | DSC_0029 | 0.1144 | 0.1141 | 0.0042 | 0.0136 | 0.0000 | False | 0.1068 | 0.0000 | 0.0076 |
| 2512-2601-1 | DSC_0014 | 0.1050 | 0.1026 | 0.0107 | 0.0175 | 0.0000 | False | 0.0944 | 0.0001 | 0.0105 |
| 2512-2601-1 | DSC_0011 | 0.1039 | 0.1010 | 0.0153 | 0.0289 | 0.0000 | False | 0.0485 | 0.0000 | 0.0555 |
| 2506-1 | DSC_0032 | 0.1037 | 0.1055 | 0.0142 | 0.0271 | 0.0000 | False | 0.0871 | 0.0000 | 0.0166 |
