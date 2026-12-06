# Retrain chain `05Dec2026`

- started: 2026-12-05T00:48:59
- base preset: `chain_05Dec2026_2_film_base`
- steps: crop → inversion
- status: **stopped**
- comment: Resume of retrain chain 05Dec2026 at the crop step, on chain_05Dec2026_2_film_base (re-fitted vignette for roll 2209-3 + the film-base retrain adopted by the user's decision despite its borderline verdict). Retrain the NN pipeline on every ground-truth roll: vignette check (re-fit only if a roll is rejected) -> NN film base -> NN crop -> the B&W rolls' mono crop (skipped without B&W crop ground truth) -> direct NN inversion (+ its B&W prior), each step on the preset the step before produced, adopted when it wins its held-out verdict.

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| NN crop | `crop_nn_cv_nn_base` | `chain_05Dec2026_2_film_base` | [2026-12-05_011339_crop_nn_10](../2026-12-05_011339_crop_nn_10/report.md) | Verdict: DO NOT ADOPT — NN better on 2/4 held-out rolls (needs 3); total held-out objective 1.6359 vs baseline 1.4953 (+9%). | NOT adopted, and crop 'nn_crop_01Dec2026_bw_mono04Dec' can't be kept: it was trained on a different upstream than chain_05Dec2026_2_film_base gives it |

Stopped. darktable unchanged. Presets made so far end at `chain_05Dec2026_2_film_base`. To resume: start_at = `crop`, base preset = `chain_05Dec2026_2_film_base`, tag = `05Dec2026`.
