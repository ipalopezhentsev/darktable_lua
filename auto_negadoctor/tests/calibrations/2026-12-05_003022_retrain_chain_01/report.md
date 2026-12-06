# Retrain chain `05Dec2026`

- started: 2026-12-05T00:16:39
- base preset: `default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion`
- steps: vignette → inversion
- status: **stopped**
- comment: Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict.

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| vignette (check; re-fit only when a roll is rejected) | `vignette_default` | `default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion` | [2026-12-05_001737_vignette_05](../2026-12-05_001737_vignette_05/report.md)<br>[2026-12-05_002333_vignette_06](../2026-12-05_002333_vignette_06/report.md) | rejected rolls 0, median residual 0.0099 | ADOPTED as stage preset vignette_05Dec2026 -> preset chain_05Dec2026_1_vignette |
| NN film base | `film_base_nn_cv` | `chain_05Dec2026_1_vignette` | [2026-12-05_003021_film_base_nn_02](../2026-12-05_003021_film_base_nn_02/report.md) | Verdict: DO NOT ADOPT — wrong rolls 0 (baseline) -> 1 (NN), newly wrong 1; median error 0.0037 -> 0.0029 D; max 0.0184 -> 0.0206 D. | NOT adopted, and film_base 'nn_base_01Dec2026' can't be kept: it was trained on a different upstream than chain_05Dec2026_1_vignette gives it |

Stopped. darktable unchanged. Presets made so far end at `chain_05Dec2026_1_vignette`. To resume: start_at = `film_base`, base preset = `chain_05Dec2026_1_vignette`, tag = `05Dec2026`.
