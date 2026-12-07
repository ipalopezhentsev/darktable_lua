# Retrain chain `06Dec2026`

- started: 2026-12-06T23:14:32
- base preset: `chain_05Dec2026b`
- steps: vignette → inversion
- status: **done**
- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict.

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| vignette (check; re-fit only when a roll is rejected) | `vignette_default` | `chain_05Dec2026b` | [2026-12-06_231526_vignette_08](../2026-12-06_231526_vignette_08/report.md) | rejected rolls 0, median residual 0.010950000000000001 | kept: every roll's vignette fits — no re-fit needed |
| NN film base | `film_base_nn_cv` | `chain_05Dec2026b` | [2026-12-06_232139_film_base_nn_05](../2026-12-06_232139_film_base_nn_05/report.md) | Verdict: DO NOT ADOPT — wrong rolls 1 (baseline) -> 1 (NN), newly wrong 0; median error 0.0054 -> 0.0039 D; max 0.0206 -> 0.0213 D. | NOT adopted — kept film_base 'nn_base_05Dec2026' (it still sits on the upstream it was trained on) |
| NN crop | `crop_nn_cv_nn_base` | `chain_05Dec2026b` | [2026-12-07_003715_crop_nn_14](../2026-12-07_003715_crop_nn_14/report.md) | Verdict:DO NOT ADOPT — NN better on 3/7 held-out rolls (needs 6); total held-out objective 2.4330 vs baseline 2.5779 (-6%). | NOT adopted — kept crop 'nn_crop_05Dec2026b' (it still sits on the upstream it was trained on) |
| NN crop for B&W rolls (mono) | `crop_nn_cv_nn_base_mono` | `chain_05Dec2026b` | [2026-12-07_032845_crop_nn_15](../2026-12-07_032845_crop_nn_15/report.md) | Verdict:ADOPT — NN better on 3/4 held-out B&W rolls (needs 3); total held-out objective 4.3722 vs baseline 4.6427 (-6%). | ADOPTED as stage preset nn_crop_bw_06Dec2026 -> preset chain_06Dec2026_4_crop_bw |
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_06Dec2026_4_crop_bw` | [2026-12-07_034324_inversion_nn_direct_09](../2026-12-07_034324_inversion_nn_direct_09/report.md) | Verdict: ADOPT — NN better than the baseline inversion on 6/7 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ -0.0096. | ADOPTED as stage preset nn_direct_06Dec2026 -> preset chain_06Dec2026 |

Final preset: **`chain_06Dec2026`**.

Not activated: put its name in `presets/active.txt` to make darktable use it.
