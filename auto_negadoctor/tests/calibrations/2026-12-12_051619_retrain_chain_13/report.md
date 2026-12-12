# Retrain chain `12Dec2026`

- started: 2026-12-12T01:33:40
- base preset: `chain_10Dec2026_orient`
- steps: crop → orientation
- status: **done**
- comment: new B&W GT roll 2112-2201-1 (PrimeFilm XEs scanner); verdict mode, no adopt-all; resumed at crop on chain_10Dec2026_orient (vignette kept: vignette_13; film base retrain film_base_nn_10 = byte-identical weights to nn_base_10Dec2026, kept)

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| NN crop | `crop_nn_cv_nn_base` | `chain_10Dec2026_orient` | [2026-12-12_031007_crop_nn_23](../2026-12-12_031007_crop_nn_23/report.md) | Verdict:DO NOT ADOPT — NN better on 4/8 held-out rolls (needs 6); total held-out objective 2.2350 vs baseline 2.2116 (+1%). | NOT adopted — kept crop 'nn_crop_bw_10Dec2026' (it still sits on the upstream it was trained on) |
| NN crop for B&W rolls (mono) | `crop_nn_cv_nn_base_mono` | `chain_10Dec2026_orient` | [2026-12-12_045604_crop_nn_24](../2026-12-12_045604_crop_nn_24/report.md) | Verdict:DO NOT ADOPT — NN better on 3/5 held-out B&W rolls (needs 4); total held-out objective 3.8681 vs baseline 4.3471 (-11%). | NOT adopted — kept crop 'nn_crop_bw_10Dec2026' (it still sits on the upstream it was trained on) |
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_10Dec2026_orient` | [2026-12-12_051440_inversion_nn_direct_23](../2026-12-12_051440_inversion_nn_direct_23/report.md) | Verdict: DO NOT ADOPT — NN better than the baseline inversion on 5/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ -0.0000. | NOT adopted — kept inversion 'nn_direct_10Dec2026' (it still sits on the upstream it was trained on) |
| NN orientation (independent of the steps before) | `orientation_nn_cv` | `chain_10Dec2026_orient` | [2026-12-12_051619_orientation_nn_02](../2026-12-12_051619_orientation_nn_02/report.md) | Verdict: ADOPT — wrong frames 5 (baseline) -> 3 (NN) of 485; newly wrong 1, fixed 3; the NN's misses flagged 2/3, frames flagged 22. | ADOPTED as stage preset nn_orient_12Dec2026 -> preset chain_12Dec2026 |

Final preset: **`chain_12Dec2026`**.

Not activated: put its name in `presets/active.txt` to make darktable use it.
