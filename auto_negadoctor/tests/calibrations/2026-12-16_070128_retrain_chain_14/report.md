# Retrain chain `16Dec2026`

- started: 2026-12-16T02:29:57
- base preset: `chain_12Dec2026`
- steps: vignette → orientation; adopt_all: every retrained step adopted, whatever its verdict
- status: **done**
- comment: Full from-scratch retrain on all 14 GT rolls re-saved 2026-12-13..16 (bias + shadow colour point approach; new scanner colour roll 2208-1). Vignette check: a flat film-scanner roll is no rejection (fixed 2026-12-16)

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| vignette (check; re-fit only when a roll is rejected) | `vignette_default` | `chain_12Dec2026` | [2026-12-16_023101_vignette_15](../2026-12-16_023101_vignette_15/report.md) | rejected rolls 0, median residual 0.010950000000000001 | kept: every roll's vignette fits — no re-fit needed |
| NN film base | `film_base_nn_cv` | `chain_12Dec2026` | [2026-12-16_023943_film_base_nn_14](../2026-12-16_023943_film_base_nn_14/report.md) | Verdict: DO NOT ADOPT — wrong rolls 1 (baseline) -> 2 (NN), newly wrong 1; median error 0.0047 -> 0.0076 D; max 0.0244 -> 0.0751 D. | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_base_16Dec2026 -> preset chain_16Dec2026_2_film_base |
| NN crop | `crop_nn_cv_nn_base` | `chain_16Dec2026_2_film_base` | [2026-12-16_043908_crop_nn_25](../2026-12-16_043908_crop_nn_25/report.md) | Verdict:DO NOT ADOPT — NN better on 4/9 held-out rolls (needs 7); total held-out objective 3.5590 vs baseline 3.4451 (+3%). | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_crop_16Dec2026 -> preset chain_16Dec2026_3_crop |
| NN crop for B&W rolls (mono) | `crop_nn_cv_nn_base_mono` | `chain_16Dec2026_3_crop` | [2026-12-16_063553_crop_nn_26](../2026-12-16_063553_crop_nn_26/report.md) | Verdict:DO NOT ADOPT — NN better on 1/5 held-out B&W rolls (needs 4); total held-out objective 4.1128 vs baseline 4.3466 (-5%). | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_crop_bw_16Dec2026 -> preset chain_16Dec2026_4_crop_bw |
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_16Dec2026_4_crop_bw` | [2026-12-16_065841_inversion_nn_direct_24](../2026-12-16_065841_inversion_nn_direct_24/report.md) | Verdict: DO NOT ADOPT — NN better than the baseline inversion on 4/9 held-out rolls (needs 7), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0024. | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_direct_16Dec2026 -> preset chain_16Dec2026_5_inversion |
| NN orientation (independent of the steps before) | `orientation_nn_cv` | `chain_16Dec2026_5_inversion` | [2026-12-16_070128_orientation_nn_03](../2026-12-16_070128_orientation_nn_03/report.md) | Verdict: ADOPT — wrong frames 3 (baseline) -> 2 (NN) of 523; newly wrong 1, fixed 2; the NN's misses flagged 1/2, frames flagged 26. | ADOPTED as stage preset nn_orient_16Dec2026 -> preset chain_16Dec2026 |

Final preset: **`chain_16Dec2026`**.

Not activated: put its name in `presets/active.txt` to make darktable use it.
