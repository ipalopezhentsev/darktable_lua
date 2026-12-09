# Retrain chain `08Dec2026b`

- started: 2026-12-08T21:07:26
- base preset: `chain_08Dec2026b_2_film_base`
- steps: crop → inversion
- status: **error: inversion_nn_direct_cv_nn_base exited with code 1073807364**
- comment: Chain 08Dec2026b resumed after the user adopted the film base retrain nn_base_08Dec2026b (session 2026-12-08_203415_film_base_nn_07) despite its lost verdict: 7/8 rolls closer, median 0.0080 -> 0.0022 D, 2510-11-1 0.0206 -> 0.0281 D

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| NN crop | `crop_nn_cv_nn_base` | `chain_08Dec2026b_2_film_base` | [2026-12-08_224726_crop_nn_17](../2026-12-08_224726_crop_nn_17/report.md) | Verdict:ADOPT — NN better on 8/8 held-out rolls (needs 6); total held-out objective 2.2251 vs baseline 3.8577 (-42%). | ADOPTED as stage preset nn_crop_08Dec2026b -> preset chain_08Dec2026b_3_crop |
| NN crop for B&W rolls (mono) | `crop_nn_cv_nn_base_mono` | `chain_08Dec2026b_3_crop` | [2026-12-09_021541_crop_nn_18](../2026-12-09_021541_crop_nn_18/report.md) | Verdict:ADOPT — NN better on 3/4 held-out B&W rolls (needs 3); total held-out objective 4.0377 vs baseline 4.3722 (-8%). | ADOPTED as stage preset nn_crop_bw_08Dec2026b -> preset chain_08Dec2026b_4_crop_bw |
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_08Dec2026b_4_crop_bw` |  |  | ERROR: inversion_nn_direct_cv_nn_base exited with code 1073807364 |

Error: inversion_nn_direct_cv_nn_base exited with code 1073807364. darktable unchanged. Presets made so far end at `chain_08Dec2026b_4_crop_bw`. To resume: start_at = `inversion`, base preset = `chain_08Dec2026b_4_crop_bw`, tag = `08Dec2026b`.
