# Retrain chain `09Dec2026`

- started: 2026-12-09T07:56:56
- base preset: `chain_06Dec2026`
- steps: vignette → inversion; adopt_all: every retrained step adopted, whatever its verdict
- status: **done**
- comment: FULL from-scratch retrain (user, 2026-12-09) on all 12 GT rolls after the 2026-12-08/09 code changes (shown records, as-shown film base, mono CV on B&W rolls only, crop trainer memory, adopt_all incl. a fresh B&W prior): proves the pipeline end to end and compares quality + speed with chain 08Dec2026b

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| vignette (check; re-fit only when a roll is rejected) | `vignette_default` | `chain_06Dec2026` | [2026-12-09_075747_vignette_11](../2026-12-09_075747_vignette_11/report.md) | rejected rolls 0, median residual 0.010950000000000001 | kept: every roll's vignette fits — no re-fit needed |
| NN film base | `film_base_nn_cv` | `chain_06Dec2026` | [2026-12-09_080149_film_base_nn_08](../2026-12-09_080149_film_base_nn_08/report.md) | Verdict: DO NOT ADOPT — wrong rolls 1 (baseline) -> 1 (NN), newly wrong 0; median error 0.0034 -> 0.0042 D; max 0.0235 -> 0.0244 D. | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_base_09Dec2026 -> preset chain_09Dec2026_2_film_base |
| NN crop | `crop_nn_cv_nn_base` | `chain_09Dec2026_2_film_base` | [2026-12-09_093645_crop_nn_19](../2026-12-09_093645_crop_nn_19/report.md) | Verdict:ADOPT — NN better on 8/8 held-out rolls (needs 6); total held-out objective 2.2418 vs baseline 3.8575 (-42%). | ADOPTED as stage preset nn_crop_09Dec2026 -> preset chain_09Dec2026_3_crop |
| NN crop for B&W rolls (mono) | `crop_nn_cv_nn_base_mono` | `chain_09Dec2026_3_crop` | [2026-12-09_105956_crop_nn_20](../2026-12-09_105956_crop_nn_20/report.md) | Verdict:DO NOT ADOPT — NN better on 2/4 held-out B&W rolls (needs 3); total held-out objective 3.7040 vs baseline 4.3722 (-15%). | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_crop_bw_09Dec2026 -> preset chain_09Dec2026_4_crop_bw |
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_09Dec2026_4_crop_bw` | [2026-12-09_111930_inversion_nn_direct_11](../2026-12-09_111930_inversion_nn_direct_11/report.md) | Verdict: DO NOT ADOPT — NN better than the baseline inversion on 3/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0034. | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_direct_09Dec2026 -> preset chain_09Dec2026 |

Final preset: **`chain_09Dec2026`**.

Not activated: put its name in `presets/active.txt` to make darktable use it.
