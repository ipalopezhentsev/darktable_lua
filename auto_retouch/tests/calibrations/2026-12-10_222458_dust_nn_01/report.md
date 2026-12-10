# Calibration session — dust_nn

- comment: Baseline: the first stacked dust model on the June GT roll (its GT = the cascade's own output), before any corrected session.
- created: 2026-12-10T22:14:55
- git commit: 14eafa1
- rolls: 2512-2601-1
- metric: the same healed-picture score, held out (frames detected by a model that never saw them) vs the base preset's detection
- method: train+cv(gbm, trees=300, leaves=31, lr=0.03, base=default)
- base preset: default
- wall time: 602.86s (prep 0.3s)
- objective: 1438.7420 (baseline: the base preset's own result) -> 1488.0690 (this session)

## NN dust dots — train + cross-validation

- base preset: `default` — its detection is the baseline (the gate cascade + RF post-filter)
- 36 frames on 1 roll(s) (2512-2601-1); 417300 stage-1 candidates, 987 under an approved dot brush
- model: boosted trees (300 trees, 31 leaves, learning rate 0.03, ≥ 20 per leaf, l2 0), non-dust candidates sampled 0.15; threshold fitted for W_FP 3 : W_MISS 1
- scoring: production's detector (threads, brushes, sources as in darktable) with the model's dots, the healed picture vs the approved one (retouch_gt.score_frame; lower = better)

ONE roll: held out 6 interleaved frame folds — weaker evidence than leave-one-roll-out (the folds share the roll's film, scanner and dust).

### Held out (each frame detected by a model that never saw it)

| held out | frames | approved dots | base: score (left / lost) | base dots | NN: score (left / lost) | NN dots | regions missed base → NN | fp base → NN |
|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 fold 1/6 | 6 | 150 | 216 (49 / 56) | 143 | 218 (51 / 56) | 142 | 0 → 0 | 6 → 6 |
| 2512-2601-1 fold 2/6 | 6 | 251 | 98 (11 / 29) | 252 | 98 (11 / 29) | 252 | 0 → 0 | 1 → 1 |
| 2512-2601-1 fold 3/6 | 6 | 93 | 34 (34 / 0) | 86 | 35 (12 / 8) | 92 | 3 → 1 | 0 → 1 |
| 2512-2601-1 fold 4/6 | 6 | 115 | 7 (5 / 1) | 115 | 7 (5 / 1) | 115 | 0 → 0 | 0 → 0 |
| 2512-2601-1 fold 5/6 | 6 | 204 | 946 (64 / 294) | 210 | 992 (46 / 315) | 216 | 5 → 3 | 13 → 16 |
| 2512-2601-1 fold 6/6 | 6 | 129 | 138 (3 / 45) | 129 | 138 (3 / 45) | 129 | 0 → 0 | 1 → 1 |

**Verdict: DO NOT ADOPT** — picture score 1439 (base) → 1488 (NN); no worse on 3/6 held-out groups (needs 5); frames better 0, worse 3.

Held-out frames the model made worse:

- 2512-2601-1 DSC_0030: 141 → 186 (dots 51 → 57, approved 53; missed 3 → 1, fp 2 → 5)
- 2512-2601-1 DSC_0026: 38 → 41 (dots 42 → 41, approved 43; missed 0 → 0, fp 1 → 1)
- 2512-2601-1 DSC_0022: 26 → 28 (dots 56 → 62, approved 62; missed 2 → 0, fp 0 → 1)

Final model: threshold p 0.999 (out-of-fold over 3 inner frame folds).

### Model

Written to this session's `model/` folder, and `fitted_preset.json` = the base preset with `DOT_NN_MODEL` naming this session. To USE it: copy the `model/` folder to `auto_retouch/presets/dust_nn/<name>/`, copy fitted_preset.json to `auto_retouch/presets/<preset>.json` with `DOT_NN_MODEL` = `<name>`, and pick that preset ('Detect with:' in the debug UI, or RETOUCH_PRESET).


## Aggregate (all rolls)

- score: 1488.0690
- base_score: 1438.7420
- left: 127.9210
- lost: 453.3840
- base_left: 164.8190
- base_lost: 424.6420
- missed: 4
- fp: 25
- base_missed: 8
- base_fp: 21
- dots: 946
- base_dots: 935
- gt_dots: 942
- n_frames: 36
- frames_better: 0
- frames_worse: 3
- objective: 1488.0690
- scored: held-out
- verdict: DO NOT ADOPT

## Per-roll

### 2512-2601-1 fold 1/6  (prep Nones)
```
{
  "score": 218.011,
  "base_score": 215.733,
  "left": 51.077,
  "lost": 55.645,
  "base_left": 48.8,
  "base_lost": 55.645,
  "missed": 0,
  "fp": 6,
  "base_missed": 0,
  "base_fp": 6,
  "dots": 142,
  "base_dots": 143,
  "gt_dots": 150,
  "n_frames": 6,
  "frames_better": 0,
  "frames_worse": 1,
  "objective": 218.011
}
```
### 2512-2601-1 fold 2/6  (prep Nones)
```
{
  "score": 98.304,
  "base_score": 98.304,
  "left": 10.516,
  "lost": 29.262,
  "base_left": 10.516,
  "base_lost": 29.262,
  "missed": 0,
  "fp": 1,
  "base_missed": 0,
  "base_fp": 1,
  "dots": 252,
  "base_dots": 252,
  "gt_dots": 251,
  "n_frames": 6,
  "frames_better": 0,
  "frames_worse": 0,
  "objective": 98.304
}
```
### 2512-2601-1 fold 3/6  (prep Nones)
```
{
  "score": 35.119,
  "base_score": 33.545,
  "left": 11.781,
  "lost": 7.78,
  "base_left": 33.545,
  "base_lost": 0.0,
  "missed": 1,
  "fp": 1,
  "base_missed": 3,
  "base_fp": 0,
  "dots": 92,
  "base_dots": 86,
  "gt_dots": 93,
  "n_frames": 6,
  "frames_better": 0,
  "frames_worse": 1,
  "objective": 35.119
}
```
### 2512-2601-1 fold 4/6  (prep Nones)
```
{
  "score": 6.889,
  "base_score": 6.889,
  "left": 4.826,
  "lost": 0.688,
  "base_left": 4.826,
  "base_lost": 0.688,
  "missed": 0,
  "fp": 0,
  "base_missed": 0,
  "base_fp": 0,
  "dots": 115,
  "base_dots": 115,
  "gt_dots": 115,
  "n_frames": 6,
  "frames_better": 0,
  "frames_worse": 0,
  "objective": 6.889
}
```
### 2512-2601-1 fold 5/6  (prep Nones)
```
{
  "score": 991.581,
  "base_score": 946.106,
  "left": 46.31,
  "lost": 315.091,
  "base_left": 63.721,
  "base_lost": 294.129,
  "missed": 3,
  "fp": 16,
  "base_missed": 5,
  "base_fp": 13,
  "dots": 216,
  "base_dots": 210,
  "gt_dots": 204,
  "n_frames": 6,
  "frames_better": 0,
  "frames_worse": 1,
  "objective": 991.581
}
```
### 2512-2601-1 fold 6/6  (prep Nones)
```
{
  "score": 138.165,
  "base_score": 138.165,
  "left": 3.411,
  "lost": 44.918,
  "base_left": 3.411,
  "base_lost": 44.918,
  "missed": 0,
  "fp": 1,
  "base_missed": 0,
  "base_fp": 1,
  "dots": 129,
  "base_dots": 129,
  "gt_dots": 129,
  "n_frames": 6,
  "frames_better": 0,
  "frames_worse": 0,
  "objective": 138.165
}
```

## Worst frames (find where to look)

| roll | stem | group | base_score | base_left | base_lost | base_missed | base_fp | base_dots | gt_dots | gt_strokes | score | left | lost | missed | fp | dots |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2512-2601-1 | DSC_0024 | 2512-2601-1 fold 5/6 | 581.8450 | 17.3750 | 188.1570 | 1 | 8 | 11 | 5 | 0 | 581.8450 | 17.3750 | 188.1570 | 1 | 8 | 11 |
| 2512-2601-1 | DSC_0012 | 2512-2601-1 fold 5/6 | 187.1580 | 9.8740 | 59.0950 | 1 | 2 | 126 | 124 | 6 | 187.1580 | 9.8740 | 59.0950 | 1 | 2 | 126 |
| 2512-2601-1 | DSC_0030 | 2512-2601-1 fold 5/6 | 140.5600 | 32.2300 | 36.1100 | 3 | 2 | 51 | 53 | 1 | 186.0350 | 14.8190 | 57.0720 | 1 | 5 | 57 |
| 2512-2601-1 | DSC_0002 | 2512-2601-1 fold 1/6 | 153.7310 | 41.9360 | 37.2650 | 0 | 4 | 80 | 87 | 2 | 153.7310 | 41.9360 | 37.2650 | 0 | 4 | 80 |
| 2512-2601-1 | DSC_0007 | 2512-2601-1 fold 6/6 | 131.6340 | 0.0000 | 43.8780 | 0 | 1 | 2 | 1 | 1 | 131.6340 | 0.0000 | 43.8780 | 0 | 1 | 2 |
| 2512-2601-1 | DSC_0021 | 2512-2601-1 fold 2/6 | 62.9080 | 0.2770 | 20.8770 | 0 | 1 | 70 | 69 | 1 | 62.9080 | 0.2770 | 20.8770 | 0 | 1 | 70 |
| 2512-2601-1 | DSC_0026 | 2512-2601-1 fold 1/6 | 38.4180 | 6.5260 | 10.6310 | 0 | 1 | 42 | 43 | 5 | 40.6960 | 8.8030 | 10.6310 | 0 | 1 | 41 |
| 2512-2601-1 | DSC_0022 | 2512-2601-1 fold 3/6 | 26.2390 | 26.2390 | 0.0000 | 2 | 0 | 56 | 62 | 4 | 27.8130 | 4.4750 | 7.7800 | 0 | 1 | 62 |
| 2512-2601-1 | DSC_0009 | 2512-2601-1 fold 2/6 | 27.4250 | 9.4330 | 5.9970 | 0 | 0 | 22 | 22 | 9 | 27.4250 | 9.4330 | 5.9970 | 0 | 0 | 22 |
| 2512-2601-1 | DSC_0008 | 2512-2601-1 fold 1/6 | 23.5840 | 0.3380 | 7.7490 | 0 | 1 | 9 | 8 | 2 | 23.5840 | 0.3380 | 7.7490 | 0 | 1 | 9 |
| 2512-2601-1 | DSC_0036 | 2512-2601-1 fold 5/6 | 23.0140 | 0.5800 | 7.4780 | 0 | 1 | 0 | 0 | 1 | 23.0140 | 0.5800 | 7.4780 | 0 | 1 | 0 |
| 2512-2601-1 | DSC_0018 | 2512-2601-1 fold 5/6 | 13.5290 | 3.6620 | 3.2890 | 0 | 0 | 21 | 21 | 6 | 13.5290 | 3.6620 | 3.2890 | 0 | 0 | 21 |
| 2512-2601-1 | DSC_0027 | 2512-2601-1 fold 2/6 | 7.9270 | 0.8060 | 2.3730 | 0 | 0 | 50 | 50 | 5 | 7.9270 | 0.8060 | 2.3730 | 0 | 0 | 50 |
| 2512-2601-1 | DSC_0028 | 2512-2601-1 fold 3/6 | 7.3060 | 7.3060 | 0.0000 | 1 | 0 | 6 | 7 | 1 | 7.3060 | 7.3060 | 0.0000 | 1 | 0 | 6 |
| 2512-2601-1 | DSC_0011 | 2512-2601-1 fold 4/6 | 6.8890 | 4.8260 | 0.6880 | 0 | 0 | 13 | 13 | 3 | 6.8890 | 4.8260 | 0.6880 | 0 | 0 | 13 |
