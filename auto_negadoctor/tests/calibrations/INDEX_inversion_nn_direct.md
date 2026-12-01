# Calibration history — inversion_nn_direct

Comparable rows (one metric per kind; see calibrations/README.md).

| session | comment | rolls | method | objective | headline | wall_s | commit |
|---|---|---|---|---|---|---|---|
| [2026-11-30_222600_inversion_nn_direct_01](2026-11-30_222600_inversion_nn_direct_01/report.md) | Direct NN inversion (the swept default regime: linear, anchored tone, gray-world wb, 5 members): leave-one-roll-out verdict vs the analytical inversion + the final model trained on all rolls. | 2506-1,2510-11-1,2511-12-1,2512-2601-1 | train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=default_nn_crop_and_inversion) | 0.0376 | EMD 0.0488->0.0376 (out-of-fold (held-out); 85/150 better) clip 0 ADOPT | 234.28 | 675c750 |
| [2026-12-01_024149_inversion_nn_direct_02](2026-12-01_024149_inversion_nn_direct_02/report.md) | Direct NN inversion retrained on the NN film base + the retrained NN crop (nn_base_01Dec2026 / nn_crop_01Dec2026; otherwise the swept default regime): leave-one-roll-out verdict vs the analytical inversion + the final model trained on all rolls. | 2506-1,2510-11-1,2511-12-1,2512-2601-1 | train+cv(epochs=60, ensemble=5, hidden=, tone=anchored, wb_gray=1, base=default_nn_base_nn_crop_and_inversion) | 0.0384 | EMD 0.0478->0.0384 (out-of-fold (held-out); 87/150 better) clip 0 ADOPT | 419.67 | 675c750 |
