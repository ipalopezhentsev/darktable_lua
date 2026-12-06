# Retrain chain `05Dec2026`

- started: 2026-12-05T01:30:14
- base preset: `chain_05Dec2026_3_crop`
- steps: crop_bw → inversion
- status: **stopped**
- comment: Resume of retrain chain 05Dec2026 at the B&W mono crop step, on chain_05Dec2026_3_crop (re-fitted vignette for roll 2209-3; film base + colour crop retrains adopted by the user's decision despite borderline verdicts — the crop's loss is one end-of-strip frame, 2510-11-1 DSC_0040). Baselines: the base models' recorded held-out results, re-scored under today's roll guard.

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| NN crop for B&W rolls (mono) | `crop_nn_cv_nn_base_mono` | `chain_05Dec2026_3_crop` | [2026-12-05_023900_crop_nn_11](../2026-12-05_023900_crop_nn_11/report.md) | Verdict:DO NOT ADOPT — NN better on 2/3 held-out B&W rolls (needs 3); total held-out objective 2.8118 vs baseline 2.8907 (-3%). | NOT adopted — kept crop 'nn_crop_05Dec2026' (it still sits on the upstream it was trained on) |
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_05Dec2026_3_crop` | [2026-12-05_024536_inversion_nn_direct_04](../2026-12-05_024536_inversion_nn_direct_04/report.md) | Verdict: DO NOT ADOPT — NN better than the baseline inversion on 1/4 held-out rolls (needs 3), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0019. | NOT adopted, and inversion 'nn_direct_01Dec2026' can't be kept: it was trained on a different upstream than chain_05Dec2026_3_crop gives it |

Stopped. darktable unchanged. Presets made so far end at `chain_05Dec2026_3_crop`. To resume: start_at = `inversion`, base preset = `chain_05Dec2026_3_crop`, tag = `05Dec2026`.
