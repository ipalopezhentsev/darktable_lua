# Retrain chain `05Dec2026b`

- started: 2026-12-05T23:44:30
- base preset: `chain_05Dec2026b_4_crops`
- steps: inversion → inversion
- status: **stopped**
- comment: Resumed after the user adopted the colour-crop retrain (2026-12-05_212353_crop_nn_12, lost 2/5) and the chain's B&W mono crop: preset chain_05Dec2026b_4_crops. New GT rolls 1905-1 (B&W) + 2305-1 (colour, Kodak Vision 250D; the other colour rolls are Kodak Gold 200).

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_05Dec2026b_4_crops` | [2026-12-05_235325_inversion_nn_direct_08](../2026-12-05_235325_inversion_nn_direct_08/report.md) | Verdict: DO NOT ADOPT — NN better than the baseline inversion on 0/5 held-out rolls (needs 4), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0077. | NOT adopted, and inversion 'nn_direct_05Dec2026' can't be kept: INVERSION_NN_MODEL model 'nn_direct_05Dec2026' was trained on a different crop than chain_05Dec2026b_4_crops gives it |

Stopped. darktable unchanged. Presets made so far end at `chain_05Dec2026b_4_crops`. To resume: start_at = `inversion`, base preset = `chain_05Dec2026b_4_crops`, tag = `05Dec2026b`.
