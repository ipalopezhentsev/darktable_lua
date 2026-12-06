# Calibration session — inversion_nn_direct

- comment: B&W look (prior_bw) for darktable's current direct model nn_direct_01Dec2026, fitted on the black & white GT rolls; leave-one-B&W-roll-out vs the analytical B&W inversion. The colour part of the model is unchanged. Base = darktable's active preset (NN film base, mono B&W crop).
- created: 2026-12-04T00:21:03
- git commit: 89b0c0a
- rolls: 2306-07-1, 2308-10-1, 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1
- metric: histogram_emd_total of the DIRECT NN's render (params predicted from the negative alone) vs GT-render — the inversion metric + pixels; with cross-validation every frame is scored by a model that never saw its roll
- method: bw_prior(nn_direct_01Dec2026, base=default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion)
- base preset: default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion (vignette: default · film_base: nn_base_01Dec2026 · crop: nn_crop_01Dec2026_bw_mono · inversion: nn_direct_01Dec2026)
- wall time: 72.78s (prep 57.19s)
- objective: 0.0361 (analytical base) -> 0.0254 (this session)

## Direct NN inversion — B&W prior for `nn_direct_01Dec2026` + leave-one-B&W-roll-out

- base preset: `default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion` — its vignette / film base / crop feed the B&W frames; its ANALYTICAL B&W inversion is the baseline
- the model's colour part is unchanged; tone mode `anchored`

### Black & white rolls — the B&W look (`prior_bw`)

72 GT frames over 2 B&W roll(s) (2306-07-1, 2308-10-1). A B&W frame gets the prior alone: neutral per-frame wb, and its own thin / dense ends set black + exposure. `prior_bw` is fitted in closed form on the B&W GT; the network (colour inputs) is not used.

| held-out B&W roll | frames | analytical B&W | B&W prior | Δ | frames improved | over clip (prior / analytical) |
|---|---|---|---|---|---|---|
| 2306-07-1 | 34 | 0.0166 | 0.0342 | +0.0177 | 17/34 | 0 / 0 |
| 2308-10-1 | 38 | 0.0444 | 0.0188 | -0.0256 | 35/38 | 0 / 0 |

**B&W verdict: DO NOT ADOPT** — the B&W prior beats the analytical B&W inversion on 1/2 held-out B&W rolls (needs 2), 0 new frame(s) over the clip budget (needs 0).

- the B&W prior (all 2 B&W roll(s)): D_max 1.913, offset +0.0191, gamma 4.74, soft_clip 0.750, tone 0.2207 / 1.0200 — NOT written: B&W rolls keep the analytical inversion.


## Aggregate (all rolls)

- median_total: 0.0254
- median_base_total: 0.0361
- median_delta: -0.0166
- frames_improved: 52
- frames_over_clip_budget: 0
- clip_budget: 0.0100
- n_frames: 72
- scored: out-of-fold (held-out B&W rolls)
- verdict: DO NOT ADOPT

## Per-roll

### 2306-07-1  (prep 25.73s)
```
{
  "n": 34,
  "median_total": 0.03423296393283431,
  "worst_frames": [
    {
      "stem": "DSC_0028",
      "total": 0.0715599993900399
    },
    {
      "stem": "DSC_0030",
      "total": 0.06879117893099966
    },
    {
      "stem": "DSC_0031",
      "total": 0.05958067469599274
    },
    {
      "stem": "DSC_0029",
      "total": 0.05427141313570341
    },
    {
      "stem": "DSC_0026",
      "total": 0.0530332792953972
    }
  ]
}
```
### 2308-10-1  (prep 31.45s)
```
{
  "n": 38,
  "median_total": 0.01876248182798329,
  "worst_frames": [
    {
      "stem": "DSC_0033",
      "total": 0.07805921969960965
    },
    {
      "stem": "DSC_0032",
      "total": 0.07545716880956849
    },
    {
      "stem": "DSC_0029",
      "total": 0.062338847473577576
    },
    {
      "stem": "DSC_0037",
      "total": 0.05502408402845261
    },
    {
      "stem": "DSC_0031",
      "total": 0.05124384462339215
    }
  ]
}
```

## Worst frames (find where to look)

| roll | stem | total | luma | color | hi999 | clip | over_clip | base_total | base_clip | delta |
|---|---|---|---|---|---|---|---|---|---|---|
| 2308-10-1 | DSC_0033 | 0.0781 | 0.0781 | 0.0001 | 0.0187 | 0.0000 | False | 0.0983 | 0.0000 | -0.0203 |
| 2308-10-1 | DSC_0032 | 0.0755 | 0.0755 | 0.0001 | 0.0172 | 0.0000 | False | 0.0894 | 0.0000 | -0.0139 |
| 2306-07-1 | DSC_0028 | 0.0716 | 0.0715 | 0.0001 | 0.0046 | 0.0000 | False | 0.1085 | 0.0000 | -0.0370 |
| 2306-07-1 | DSC_0030 | 0.0688 | 0.0688 | 0.0001 | 0.0022 | 0.0000 | False | 0.0890 | 0.0000 | -0.0202 |
| 2308-10-1 | DSC_0029 | 0.0623 | 0.0627 | 0.0008 | 0.0015 | 0.0000 | False | 0.0898 | 0.0000 | -0.0274 |
| 2306-07-1 | DSC_0031 | 0.0596 | 0.0596 | 0.0001 | 0.0047 | 0.0000 | False | 0.0830 | 0.0000 | -0.0234 |
| 2308-10-1 | DSC_0037 | 0.0550 | 0.0552 | 0.0003 | 0.0104 | 0.0000 | False | 0.0719 | 0.0000 | -0.0169 |
| 2306-07-1 | DSC_0029 | 0.0543 | 0.0542 | 0.0001 | 0.0041 | 0.0000 | False | 0.0863 | 0.0000 | -0.0320 |
| 2306-07-1 | DSC_0026 | 0.0530 | 0.0530 | 0.0001 | 0.0087 | 0.0000 | False | 0.0142 | 0.0000 | 0.0388 |
| 2308-10-1 | DSC_0031 | 0.0512 | 0.0512 | 0.0001 | 0.0061 | 0.0000 | False | 0.0678 | 0.0000 | -0.0165 |
| 2308-10-1 | DSC_0024 | 0.0507 | 0.0507 | 0.0000 | 0.0102 | 0.0000 | False | 0.0570 | 0.0000 | -0.0063 |
| 2306-07-1 | DSC_0025 | 0.0494 | 0.0495 | 0.0001 | 0.0096 | 0.0003 | False | 0.0101 | 0.0001 | 0.0393 |
| 2306-07-1 | DSC_0018 | 0.0484 | 0.0484 | 0.0002 | 0.0071 | 0.0001 | False | 0.0041 | 0.0001 | 0.0443 |
| 2308-10-1 | DSC_0041 | 0.0483 | 0.0485 | 0.0002 | 0.0132 | 0.0000 | False | 0.0689 | 0.0000 | -0.0205 |
| 2306-07-1 | DSC_0016 | 0.0482 | 0.0482 | 0.0000 | 0.0081 | 0.0001 | False | 0.0009 | 0.0001 | 0.0474 |
