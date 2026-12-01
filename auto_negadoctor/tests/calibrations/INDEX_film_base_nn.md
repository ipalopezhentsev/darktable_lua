# Calibration history — film_base_nn

Comparable rows (one metric per kind; see calibrations/README.md).

| session | comment | rolls | method | objective | headline | wall_s | commit |
|---|---|---|---|---|---|---|---|
| [2026-12-01_020118_film_base_nn_01](2026-12-01_020118_film_base_nn_01/report.md) | NN film base (the swept default regime: hidden 16, 5 members, mode radius 0.01 D, bias on): leave-one-roll-out verdict vs the analytical film base + the final model trained on all rolls. | 2506-1,2510-11-1,2511-12-1,2512-2601-1,2305-1,2404-06-1,2406-07-1,2410-1 | train+cv(hidden=[16], ensemble=5, epochs=400, radius=0.01, bias=1, base=default_nn_crop_and_nn_direct_inversion) | 0.0000 | wrong 1->0/8 rolls (out-of-fold (held-out)), median err 0.0045->0.0041 D, max 0.1976->0.0092 D ADOPT | 265.68 | 675c750 |
