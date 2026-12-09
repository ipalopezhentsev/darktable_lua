# Retrain chain `08Dec2026`

- started: 2026-12-08T17:16:23
- base preset: `chain_06Dec2026`
- steps: vignette → inversion
- status: **error: crop_nn_cv_nn_base_mono exited with code 1**
- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict.

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| vignette (check; re-fit only when a roll is rejected) | `vignette_default` | `chain_06Dec2026` | [2026-12-08_171725_vignette_09](../2026-12-08_171725_vignette_09/report.md) | rejected rolls 0, median residual 0.010950000000000001 | kept: every roll's vignette fits — no re-fit needed |
| NN film base | `film_base_nn_cv` | `chain_06Dec2026` | [2026-12-08_172507_film_base_nn_06](../2026-12-08_172507_film_base_nn_06/report.md) | Verdict: DO NOT ADOPT — wrong rolls 2 (baseline) -> 6 (NN), newly wrong 5; median error 0.0083 -> 0.0248 D; max 0.8706 -> 0.8776 D. | NOT adopted — kept film_base 'nn_base_05Dec2026' (it still sits on the upstream it was trained on) |
| NN crop | `crop_nn_cv_nn_base` | `chain_06Dec2026` | [2026-12-08_190420_crop_nn_16](../2026-12-08_190420_crop_nn_16/report.md) | Verdict:ADOPT — NN better on 6/8 held-out rolls (needs 6); total held-out objective 4.8024 vs baseline 5.8340 (-18%). | ADOPTED as stage preset nn_crop_08Dec2026 -> preset chain_08Dec2026_3_crop |
| NN crop for B&W rolls (mono) | `crop_nn_cv_nn_base_mono` | `chain_08Dec2026_3_crop` |  |  | ERROR: crop_nn_cv_nn_base_mono exited with code 1 |

Error: crop_nn_cv_nn_base_mono exited with code 1. darktable unchanged. Presets made so far end at `chain_08Dec2026_3_crop`. To resume: start_at = `crop_bw`, base preset = `chain_08Dec2026_3_crop`, tag = `08Dec2026`.
