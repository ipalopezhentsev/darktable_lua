# Retrain chain `08Dec2026b`

- started: 2026-12-09T07:43:20
- base preset: `chain_08Dec2026b_4_crop_bw`
- steps: inversion → inversion; adopt_all: every retrained step adopted, whatever its verdict
- status: **done**
- comment: Chain 08Dec2026b, inversion step re-run after a Windows restart killed it at 02:29 (session 2026-12-09_022929_retrain_chain_09); adopt_all per the user ('yes adopt'), so its B&W prior is the freshly fitted one

| step | config | base | sessions | verdict | action |
|---|---|---|---|---|---|
| direct NN inversion | `inversion_nn_direct_cv_nn_base` | `chain_08Dec2026b_4_crop_bw` | [2026-12-09_075614_inversion_nn_direct_10](../2026-12-09_075614_inversion_nn_direct_10/report.md) | Verdict: DO NOT ADOPT — NN better than the baseline inversion on 3/8 held-out rolls (needs 6), 0 new frame(s) over the clip budget (needs 0). Mean held-out Δ +0.0040. | verdict lost, ADOPTED anyway (adopt_all) as stage preset nn_direct_08Dec2026b -> preset chain_08Dec2026b |

Final preset: **`chain_08Dec2026b`**.

Not activated: put its name in `presets/active.txt` to make darktable use it.
