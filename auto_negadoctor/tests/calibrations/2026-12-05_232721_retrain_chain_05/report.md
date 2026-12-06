# Retrain chain `05Dec2026b`

- started: 2026-12-05T20:35:13
- base preset: `chain_05Dec2026`
- steps: vignette → inversion
- status: **stopped**
- comment: New ground-truth rolls: 1905-1 (B&W; crop + film base + look) and 2305-1 (colour; was film-base-only, now crop + film base + look too). Base: the active chain_05Dec2026.

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| vignette (check; re-fit only when a roll is rejected) | `vignette_default` | `chain_05Dec2026` | [2026-12-05_203610_vignette_07](../2026-12-05_203610_vignette_07/report.md) | rejected rolls 0, median residual 0.010950000000000001 | kept: every roll's vignette fits — no re-fit needed |
| NN film base | `film_base_nn_cv` | `chain_05Dec2026` | [2026-12-05_204246_film_base_nn_04](../2026-12-05_204246_film_base_nn_04/report.md) | Verdict: DO NOT ADOPT — wrong rolls 1 (baseline) -> 1 (NN), newly wrong 0; median error 0.0037 -> 0.0036 D; max 0.0206 -> 0.0207 D. | NOT adopted — kept film_base 'nn_base_05Dec2026' (it still sits on the upstream it was trained on) |
| NN crop | `crop_nn_cv_nn_base` | `chain_05Dec2026` | [2026-12-05_212353_crop_nn_12](../2026-12-05_212353_crop_nn_12/report.md) | Verdict:DO NOT ADOPT — NN better on 2/5 held-out rolls (needs 4); total held-out objective 1.8077 vs baseline 1.9634 (-8%). | NOT adopted — kept crop 'nn_crop_05Dec2026' (it still sits on the upstream it was trained on) |
| NN crop for B&W rolls (mono) | `crop_nn_cv_nn_base_mono` | `chain_05Dec2026` | [2026-12-05_231814_crop_nn_13](../2026-12-05_231814_crop_nn_13/report.md) | Verdict:ADOPT — NN better on 3/4 held-out B&W rolls (needs 3); total held-out objective 4.6427 vs baseline 4.9804 (-7%). | ADOPTED as stage preset nn_crop_bw_05Dec2026b -> preset chain_05Dec2026b_4_crop_bw |
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_05Dec2026b_4_crop_bw` | [2026-12-05_232721_inversion_nn_direct_06](../2026-12-05_232721_inversion_nn_direct_06/report.md) | Verdict: DO NOT ADOPT — NN better than the baseline inversion on 1/5 held-out rolls (needs 4), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0076. | NOT adopted, and inversion 'nn_direct_05Dec2026' can't be kept: INVERSION_NN_MODEL model 'nn_direct_05Dec2026' was trained on a different crop than chain_05Dec2026b_4_crop_bw gives it |

Stopped. darktable unchanged. Presets made so far end at `chain_05Dec2026b_4_crop_bw`. To resume: start_at = `inversion`, base preset = `chain_05Dec2026b_4_crop_bw`, tag = `05Dec2026b`.
