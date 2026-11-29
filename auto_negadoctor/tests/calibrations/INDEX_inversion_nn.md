# Calibration history — inversion_nn

Comparable rows (one metric per kind; see calibrations/README.md).

| session | comment | rolls | method | objective | headline | wall_s | commit |
|---|---|---|---|---|---|---|---|
| [2026-11-29_192151_inversion_nn_01](2026-11-29_192151_inversion_nn_01/report.md) | NN inversion (the swept default regime): leave-one-roll-out verdict + the final model trained on all rolls. Compact features, no image embedding. | 2506-1,2510-11-1,2511-12-1,2512-2601-1 | train+cv(epochs=80, ensemble=5, hidden=32, emb=off, base=default_better_crop_and_inversion) | 0.0433 | EMD 0.0480->0.0433 (out-of-fold (held-out); 79/150 better) clip 0 ADOPT | 320.92 | db21516 |
