# Calibration session — inversion_nn_direct

- comment: Direct NN inversion retrained on the NN film base + the retrained NN crop (nn_base_01Dec2026 / nn_crop_01Dec2026; otherwise the swept default regime): leave-one-roll-out verdict vs the analytical inversion + the final model trained on all rolls.
- created: 2026-12-01T02:34:49
- git commit: 675c750
- rolls: 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs GT-render — the inversion metric + pixels; with cross-validation every frame is scored by a model that never saw its roll
- method: train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=default_nn_base_nn_crop_and_inversion)
- base preset: default_nn_base_nn_crop_and_inversion (vignette: default · film_base: nn_base_01Dec2026 · crop: nn_crop_01Dec2026 · inversion: calib_on_two)
- the fitted stage is written alone to `fitted_stage.json` — adopt it as `presets/stages/inversion/<name>.json` (calibration manager: Results → Adopt as stage preset…)
- wall time: 419.67s (prep 147.42s)
- objective: 0.0478 (analytical base) -> 0.0384 (this session)

## Direct NN inversion — train + leave-one-roll-out CV

- base preset: `default_nn_base_nn_crop_and_inversion` — its vignette / film base / crop feed the model; its ANALYTICAL inversion is the baseline (the model never reads it)
- decision space: tone `anchored`, wb gray-world on; 69 features x 5 crop views
- network: hidden [], dropout 0.3/0.2, ensemble 5 (agree_kappa 1.0), shrink 1.0
- training: 60 epochs, 16 frames x 16384 px per batch, AdamW lr 0.002 wd 0.1, EMA 0.99, device cuda
- loss weights: {"total": 1.0, "luma": 0.5, "color": 0.5, "hi999": 0.25, "pixel": 0.0, "clip": 5.0, "clip_budget": 0.003}
- scoring: inversion-kind metric (14-bit histogram EMD over your crop), clip budget 0.01

### Leave-one-roll-out (each roll scored by a model that never saw it)

| held-out roll | frames | analytical | prior only | NN | Δ vs analytical | frames improved | over clip (NN / analytical) |
|---|---|---|---|---|---|---|---|
| 2506-1 | 38 | 0.0300 | 0.0391 | 0.0344 | +0.0044 | 16/38 | 0 / 0 |
| 2510-11-1 | 38 | 0.0519 | 0.0739 | 0.0386 | -0.0132 | 28/38 | 0 / 0 |
| 2511-12-1 | 37 | 0.0475 | 0.0441 | 0.0352 | -0.0123 | 23/37 | 0 / 0 |
| 2512-2601-1 | 37 | 0.0606 | 0.0742 | 0.0520 | -0.0085 | 20/37 | 0 / 0 |

**Verdict: ADOPT** — NN better than the analytical inversion on 3/4 held-out rolls (needs 3), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ -0.0074.

### How far the params land from your edits (held-out, median |Δ|; wb = largest per-channel log ratio)

| param | analytical | NN |
|---|---|---|
| wb_low | 0.4789 | 0.3579 |
| wb_high | 0.0676 | 0.0714 |
| D_max | 0.0000 | 0.0530 |
| offset | 0.0000 | 0.0013 |
| black | 0.0715 | 0.0872 |
| exposure | 0.1024 | 0.1317 |
| gamma | 0.2440 | 0.4541 |
| soft_clip | 0.0690 | 0.1074 |

### The final model's prior (the best single setting)

- gray-world strength: shadows 0.04, highlights 0.11; D_max 1.913, offset +0.0191, gamma 4.68, soft_clip 0.681; tone (anchored) 0.2685 / 1.0222

### Model

Written to this session's `model/` folder. To USE it: Results → *Adopt as stage preset…* in the calibration manager (copies it to `presets/stages/inversion/<name>/` and points an inversion stage preset's `INVERSION_NN_MODEL` at it).


## Aggregate (all rolls)

- median_total: 0.0384
- median_base_total: 0.0478
- median_delta: -0.0057
- frames_improved: 87
- median_luma: 0.0360
- median_color: 0.0225
- median_hi999: 0.0200
- max_clip: 0.0030
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 150
- scored: out-of-fold (held-out)
- verdict: ADOPT

## Per-roll

### 2506-1  (prep 33.71s)
```
{
  "n": 38,
  "median_total": 0.03438784497062279,
  "worst_frames": [
    {
      "stem": "DSC_0029",
      "total": 0.11576758746058717
    },
    {
      "stem": "DSC_0024",
      "total": 0.10842468696097889
    },
    {
      "stem": "DSC_0008",
      "total": 0.07290773348048987
    },
    {
      "stem": "DSC_0018",
      "total": 0.06994301463629914
    },
    {
      "stem": "DSC_0013",
      "total": 0.06476752479373878
    }
  ],
  "median_base_total": 0.030035547335715194,
  "frames_improved": 16
}
```
### 2510-11-1  (prep 39.32s)
```
{
  "n": 38,
  "median_total": 0.038613686973888596,
  "worst_frames": [
    {
      "stem": "DSC_0010",
      "total": 0.11801039604497314
    },
    {
      "stem": "DSC_0005",
      "total": 0.10280103329540502
    },
    {
      "stem": "DSC_0007",
      "total": 0.09566658338143708
    },
    {
      "stem": "DSC_0019",
      "total": 0.08357481134517902
    },
    {
      "stem": "DSC_0004",
      "total": 0.0814937535599818
    }
  ],
  "median_base_total": 0.0518506097685759,
  "frames_improved": 28
}
```
### 2511-12-1  (prep 36.81s)
```
{
  "n": 37,
  "median_total": 0.035207114442824504,
  "worst_frames": [
    {
      "stem": "DSC_0015",
      "total": 0.09726532212996797
    },
    {
      "stem": "DSC_0017",
      "total": 0.08782146797872438
    },
    {
      "stem": "DSC_0025",
      "total": 0.0845627640302179
    },
    {
      "stem": "DSC_0030",
      "total": 0.07457019500134505
    },
    {
      "stem": "DSC_0036",
      "total": 0.07224309944303373
    }
  ],
  "median_base_total": 0.047465746780111534,
  "frames_improved": 23
}
```
### 2512-2601-1  (prep 37.56s)
```
{
  "n": 37,
  "median_total": 0.05203461333968131,
  "worst_frames": [
    {
      "stem": "DSC_0008",
      "total": 0.18844689416908192
    },
    {
      "stem": "DSC_0009",
      "total": 0.16853186922481758
    },
    {
      "stem": "DSC_0015",
      "total": 0.14251927538817513
    },
    {
      "stem": "DSC_0013",
      "total": 0.13483909468232277
    },
    {
      "stem": "DSC_0037",
      "total": 0.12015364952678838
    }
  ],
  "median_base_total": 0.060578229421860696,
  "frames_improved": 20
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta | prior_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0008 | 0.1884 | 0.2065 | 0.0272 | 0.0251 | 0.0000 | False | 0.1502 | 0.0000 | 0.0382 | 0.2115 |
| 2512-2601-1 | DSC_0009 | 0.1685 | 0.1832 | 0.0239 | 0.0285 | 0.0001 | False | 0.1216 | 0.0001 | 0.0469 | 0.1837 |
| 2512-2601-1 | DSC_0015 | 0.1425 | 0.1312 | 0.0233 | 0.0685 | 0.0000 | False | 0.1123 | 0.0001 | 0.0303 | 0.1300 |
| 2512-2601-1 | DSC_0013 | 0.1348 | 0.1483 | 0.0258 | 0.0243 | 0.0000 | False | 0.1126 | 0.0001 | 0.0222 | 0.1446 |
| 2512-2601-1 | DSC_0037 | 0.1202 | 0.1325 | 0.0359 | 0.0299 | 0.0000 | False | 0.1168 | 0.0000 | 0.0033 | 0.1584 |
| 2510-11-1 | DSC_0010 | 0.1180 | 0.1342 | 0.0511 | 0.0216 | 0.0000 | False | 0.1566 | 0.0001 | -0.0386 | 0.0712 |
| 2506-1 | DSC_0029 | 0.1158 | 0.1306 | 0.0428 | 0.0728 | 0.0000 | False | 0.1818 | 0.0025 | -0.0660 | 0.1191 |
| 2512-2601-1 | DSC_0016 | 0.1126 | 0.1019 | 0.0236 | 0.0353 | 0.0000 | False | 0.0563 | 0.0000 | 0.0563 | 0.0959 |
| 2506-1 | DSC_0024 | 0.1084 | 0.1036 | 0.0328 | 0.0043 | 0.0000 | False | 0.1040 | 0.0000 | 0.0044 | 0.0889 |
| 2510-11-1 | DSC_0005 | 0.1028 | 0.1246 | 0.0557 | 0.0216 | 0.0000 | False | 0.0923 | 0.0000 | 0.0105 | 0.0517 |
| 2512-2601-1 | DSC_0014 | 0.1028 | 0.1151 | 0.0240 | 0.0250 | 0.0000 | False | 0.0972 | 0.0001 | 0.0055 | 0.1347 |
| 2511-12-1 | DSC_0015 | 0.0973 | 0.0914 | 0.0173 | 0.0119 | 0.0000 | False | 0.0912 | 0.0000 | 0.0061 | 0.0805 |
| 2512-2601-1 | DSC_0035 | 0.0966 | 0.1034 | 0.0397 | 0.0223 | 0.0000 | False | 0.0989 | 0.0000 | -0.0023 | 0.1222 |
| 2510-11-1 | DSC_0007 | 0.0957 | 0.1121 | 0.0423 | 0.0068 | 0.0000 | False | 0.0885 | 0.0000 | 0.0072 | 0.0274 |
| 2512-2601-1 | DSC_0034 | 0.0920 | 0.0988 | 0.0418 | 0.0187 | 0.0000 | False | 0.0716 | 0.0000 | 0.0204 | 0.1041 |
