# Calibration history — dust_nn

Comparable rows (one metric per kind; see calibrations/README.md).

| session | comment | rolls | method | objective | headline | wall_s | commit |
|---|---|---|---|---|---|---|---|
| [2026-12-10_222458_dust_nn_01](2026-12-10_222458_dust_nn_01/report.md) | Baseline: the first stacked dust model on the June GT roll (its GT = the cascade's own output), before any corrected session. | 2512-2601-1 | train+cv(gbm, trees=300, leaves=31, lr=0.03, base=default) | 1488.0690 | picture 1439 (base) -> 1488 (NN, held-out); regions missed 8 -> 4, fp 21 -> 25; DO NOT ADOPT | 602.86 | 14eafa1 |
