# Calibration history — orientation_nn

Comparable rows (one metric per kind; see calibrations/README.md).

| session | comment | rolls | method | objective | headline | wall_s | commit |
|---|---|---|---|---|---|---|---|
| [2026-12-10_135750_orientation_nn_01](2026-12-10_135750_orientation_nn_01/report.md) | NN orientation (frozen MobileNet-v3-large features + logistic regression, C 0.1, prior weight from an inner leave-one-roll-out): leave-one-roll-out verdict vs the base preset's own suggestions (its orientation model; none = as exported) + the final model trained on all rolls whose orientation you reviewed. | 1905-1,2209-3,2305-1,2306-07-1,2308-10-1,2404-06-1,2406-07-1,2410-1,2506-1,2510-11-1,2511-12-1,2512-2601-1 | train+cv(C=0.1, mirrors=1, prior_alpha=0.5, base=chain_10Dec2026) | 5.0000 | wrong 37->5/448 frames (out-of-fold (held-out)), misses flagged 4/5, flagged 24 ADOPT | 73.32 | 426427f |
