# Retrain chain `10Dec2026`

- started: 2026-12-10T00:30:18
- base preset: `chain_09Dec2026`
- steps: vignette → inversion; adopt_all: every retrained step adopted, whatever its verdict
- status: **done**
- comment: Full from-scratch retrain after all 12 GT rolls were re-saved on chain_09Dec2026 with orientation (2026-12-09/10)

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| vignette (check; re-fit only when a roll is rejected) | `vignette_default` | `chain_09Dec2026` | [2026-12-10_003100_vignette_12](../2026-12-10_003100_vignette_12/report.md) | rejected rolls 0, median residual 0.010950000000000001 | kept: every roll's vignette fits — no re-fit needed |
| NN film base | `film_base_nn_cv` | `chain_09Dec2026` | [2026-12-10_003640_film_base_nn_09](../2026-12-10_003640_film_base_nn_09/report.md) | Verdict: DO NOT ADOPT — wrong rolls 1 (baseline) -> 1 (NN), newly wrong 0; median error 0.0037 -> 0.0042 D; max 0.0244 -> 0.0244 D. | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_base_10Dec2026 -> preset chain_10Dec2026_2_film_base |
| NN crop | `crop_nn_cv_nn_base` | `chain_10Dec2026_2_film_base` | [2026-12-10_021128_crop_nn_21](../2026-12-10_021128_crop_nn_21/report.md) | Verdict:DO NOT ADOPT — NN better on 4/8 held-out rolls (needs 6); total held-out objective 2.2116 vs baseline 2.2325 (-1%). | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_crop_10Dec2026 -> preset chain_10Dec2026_3_crop |
| NN crop for B&W rolls (mono) | `crop_nn_cv_nn_base_mono` | `chain_10Dec2026_3_crop` | [2026-12-10_033314_crop_nn_22](../2026-12-10_033314_crop_nn_22/report.md) | Verdict:ADOPT — NN better on 3/4 held-out B&W rolls (needs 3); total held-out objective 3.5335 vs baseline 3.7040 (-5%). | ADOPTED as stage preset nn_crop_bw_10Dec2026 -> preset chain_10Dec2026_4_crop_bw |
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_10Dec2026_4_crop_bw` | [2026-12-10_034943_inversion_nn_direct_20](../2026-12-10_034943_inversion_nn_direct_20/report.md) | Verdict: DO NOT ADOPT — NN better than the baseline inversion on 0/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0079. | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_direct_10Dec2026 -> preset chain_10Dec2026 |

Final preset: **`chain_10Dec2026`**.

Not activated: put its name in `presets/active.txt` to make darktable use it.
