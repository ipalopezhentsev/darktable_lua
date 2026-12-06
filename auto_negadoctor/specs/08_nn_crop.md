# 08 — NN crop stage (a crop learned from the hand-drawn crops)

Status: implemented 2026-11-30. A crop STAGE PRESET selects a model with
`CROP_NN_MODEL`. Additive at first (the analytical crop stayed the default);
since 2026-12-04 the ONLY crop — the analytical one was deleted.

**Update 2026-12-05: superseded models + presets deleted.** The crop models `nn_crop_30Nov2026`, `nn_crop_01Dec2026` and `nn_crop_01Dec2026_bw_mono` (the 04Dec mono model's folder stays, for B&W rolls) were deleted with every older preset (git history has them); the model in use is `nn_crop_05Dec2026` (preset `chain_05Dec2026`). The names below are the record. See auto_negadoctor/CLAUDE.md "Slimmed to the newest models". **Update 2026-12-06:** retrain chain 05Dec2026b (new GT rolls 1905-1 + 2305-1) replaced both crop models — colour `nn_crop_05Dec2026b` (lost 2/5, total −8%, adopted by the user's decision) and B&W mono `nn_crop_bw_05Dec2026b` (won 3/4) — in preset `chain_05Dec2026b`; `nn_crop_05Dec2026` and the mono `nn_crop_01Dec2026_bw_mono04Dec` were deleted. See auto_negadoctor/CLAUDE.md "Retrain chain 05Dec2026b".

**Update 2026-12-04: the analytical crop was DELETED.** The NN crop is the only
crop. It decides per roll with its own guards (a small wide-rebate check on its
scan-line features, a roll-median deep-trim guard, a roll-median fallback), and
a roll no model applies to fails. Below, "analytical crop" / `better_crop` is
history: the baseline these results were measured against. See
auto_negadoctor/CLAUDE.md "Analytical code — what is left".

## What the user asked for

"A neural network based crop stage that would significantly improve accuracy
compared to the currently calibrated algorithmic crop in `better_crop`."

## Why a network can beat the calibrated rules

`better_crop` (session crop_06: coordinate descent, soft containment W = 5) holds
the 4 fixture rolls / 150 hand-drawn crops at a median edge error of 0.2% of the
dimension, with 38 frames leaving a sliver outside the user's crop. Its error is
NOT a bias: the best per-edge constant shift of its output only improves the
objective 2.15 → 2.03. It is per-frame scatter (p90 0.6%, 13 edges off by more
than 1%), from rules whose thresholds must fit every frame. The user's line is
consistent and local: just inside the holder edge, past the rebate/penumbra
(see the edge strips in the 2026-11-30 audit). That is a pattern a small
translation-equivariant network can learn per edge.

## Design

```
vignette-corrected frame + Dmin (base preset's upstream stages)
      │  resample: short side = 1000 bins (resolution independence)
      ▼
4 edge PROFILES: per scan line, edge → inward (≤ 0.6 of the dimension):
   line statistics (full line + its middle half): fractions past density /
   leak / darkness / base-hue thresholds, mean density per channel, luma
   density mean/std/percentiles; + shadow vs interior, band hue from the edge,
   band means, depth codes, edge one-hot            → 83 channels × ≤ 900 bins
      │
      ▼
EdgeNet (shared by all 4 edges): 1x1 conv → 7 residual blocks [masked
GroupNorm, GELU, dilated k=3 conv (1,2,4,8,16,32,1), GroupNorm, GELU,
dropout, 1x1] → 1 logit per bin → softmax over the profile    (5-net ensemble)
      │
      ▼
margin = the W/(1+W) quantile of the distribution (W = containment weight)
      │  wide-rebate guard: an analytical margin past BORDER_MAX_FRAC (its wide
      │  tier fired) that is deeper than the NN's is kept IF the network gives
      │  ≥ 5% probability to the line being there or deeper
      ▼
(left, top, right, bottom) px
```

- **1-D per edge, not a 2-D image regressor.** 150 frames are 600 edges; a
  shared 1-D net over line statistics is translation-equivariant along the
  depth axis and needs no positional memorization. Precision: one bin = 0.1% of
  the short side (≈1.3 px at the 2000 px export).
- **Decision = a quantile.** The objective is over-trim + W·under-trim (the crop
  kind's soft containment). For an asymmetric linear loss the Bayes-optimal
  point is the W/(1+W) quantile of the predictive distribution (W 5 → 0.833),
  so uncertainty automatically moves the line inward. The sweep confirms the
  predicted optimum: 0.833 beat 0.7 and 0.9.
- **Trained with** cross-entropy against a Gaussian (sigma 2 bins) around the
  hand-drawn line; AdamW + one-cycle LR, dropout, 2 film-base jitter views
  (±0.03 D per channel: the line must not move with a slightly-off base).
- **Inference is numpy.** The trainer exports the weights (`weights.npz`) and
  `crop_nn.forward` re-implements the net (masked GroupNorm ⇒ the padded torch
  batch and the unpadded numpy profile agree to 1e-8 — tested). darktable runs
  need no torch.
- **Shared decision code.** Production (`CropModel.predict`) and the trainer's
  scoring both go through `crop_nn.decide`, so held-out numbers are production's
  numbers.

### Wide rebate

One frame of 150 (2511-12-1 DSC_0002) has a deliberately scanned half-frame of
rebate (left margin 47%). Held out with its roll, no training roll has anything
like it, and a single such miss costs more (5 × 0.45 of a frame) than all other
frames' errors together. The analytical crop's wide-rebate tier is built for
exactly this case and is conservative (band-hue guard). So `decide` keeps an
analytical margin above BORDER_MAX_FRAC when it is deeper than the network's
(knob `wide_guard`, default on) — but only when the network SUPPORTS it: at
least `wide_guard_min_p` (5%) of its probability at or past that line (less 1%
of the dimension). The first version without that check also kept the
analytical tier's one false alarm, 2511-12-1 DSC_0033 bottom (a band of
base-coloured scene; analytical 10.3% vs the user's 2.7% — the data set's
largest error), unchanged. The network's own distribution separates the two
cases by three orders of magnitude: DSC_0002 (held out with its roll) 0.53 of
the mass at the analytical line — the network is bimodal there — DSC_0033
0.0001. The guard only ever trims further in.

## Integration

- **`CROP_NN_MODEL`** (tuning.py, crop stage, sub-group `nn`; a `str` schema
  field, default `""`) — the model a crop stage uses: a folder name under
  `presets/stages/crop/`, a model / session path, or a session's name (a fresh
  session's fitted_stage.json points at its own model this way).
- **`auto_negadoctor.content_crop`** — stage B1's crop call: the analytical crop,
  then the NN crop when the preset names a model. The frame keeps
  `border_analytical` + `crop_nn` (margins, p10–p90 spread per edge, which edges
  the guard kept) in its session file. B&W rolls, a model error or a degenerate
  prediction keep the analytical crop. `main()` stops with an error when the
  preset's model can't be loaded (no silent fallback in darktable runs).
- **Calibration kind `crop_nn`** (a TRAINER of the crop stage: the runner's
  `trainer_stage`). Methods `train` (+ cross-validate → ADOPT if better on ≥ ¾
  held-out rolls and in total; + cv final fit → `<session>/model/`) and
  `evaluate` (a saved model, or the analytical crop; torch-free). Sessions record
  base preset + upstream digests and write `fitted_stage.json` (the base
  preset's crop stage with `CROP_NN_MODEL` → the session); the manager's *Adopt
  as stage preset…* copies the model to `presets/stages/crop/<name>/` and points
  the stage at it. Help text: `crop_nn.METHOD_DOCS` / `KNOB_DOCS` / … and
  `docs/calibration_crop_nn.md`. Bundled configs `crop_nn_cv`, `crop_nn_evaluate`.
- **Review**: FITTED = the base preset with its crop stage switched to the
  session's model (`ui_kind` crop); the debug UI draws the analytical crop in
  violet under an NN crop and lists the per-edge uncertainty.
- **Files**: `crop_nn.py` (torch-free runtime: features, numpy net, decision,
  model I/O, knobs + docs), `tests/crop_nn_dataset.py` (per-roll cache under
  `tests/nn_cache/crop/`, torch-free), `tests/crop_nn_net.py` (torch: EdgeNet,
  training, export), `tests/crop_nn_train.py` (sessions: CV / final fit /
  evaluate / report), `tests/test_crop_nn.py`.

## Results (2026-11-30, 4 rolls / 150 hand-drawn crops, base `default_better_crop_and_inversion`)

Recorded session `tests/calibrations/2026-11-30_172035_crop_nn_01` (default
regime, 5-net ensemble, 28 min on the RTX 3060 incl. the final fit). Every number
is LEAVE-ONE-ROLL-OUT: each roll scored by a model trained without it, through
production's decision code. Objective = over-trim + 5·under-trim (frame-area
fractions summed over frames — the metric better_crop was fitted on).

| held-out roll | analytical (better_crop) | NN | Δ | violations (analytical → NN) |
|---|---|---|---|---|
| 2506-1 | 0.607 | 0.488 | −20% | 18 → 19 |
| 2510-11-1 | 0.498 | 0.395 | −21% | 3 → 0 |
| 2511-12-1 | 0.506 | 0.317 | −37% | 7 → 4 |
| 2512-2601-1 | 0.536 | 0.297 | −45% | 10 → 2 |
| **all 150** | **2.148** | **1.497** | **−30%** | **38 → 25** |

| edge error (fraction of the dimension) | analytical | NN |
|---|---|---|
| median | 0.20% | 0.15% |
| p90 | 0.60% | 0.37% |
| max | 7.63% | 3.40% |
| edges off by > 0.5% | 90 / 600 | 22 / 600 |

Over-trim (picture cut) 1.489 → 1.035 and under-trim (holder left in) 0.132 →
0.093 — both better, not a trade. 111 frames better, 38 worse. Verdict ADOPT
(4/4 rolls). Adopted as `presets/stages/crop/nn_crop_30Nov2026` (+ preset
`default_nn_crop_and_inversion` = better_crop's preset with this crop stage).
Production == training verified: `process_roll` under that preset reproduces
the trainer's decisions on 37/37 frames of 2512-2601-1.

Decision-quantile check (diagnostic only, the session used the fixed 0.833):
0.5 → 2.38, 0.7 → 1.54, 0.8 → 1.44, 0.833 → 1.50, 0.9 → 1.77 — the predicted
Bayes-optimal point sits at the minimum's shoulder, as it should with a slightly
under-dispersed ensemble.

**Sweep that picked the defaults** (single network, LORO objective; seed noise
≈ ±0.1): sigma 2 bins 1.61 vs 1 → 3.26 / 4 → 3.97 (both dominated by the wide-
rebate frame, and worse on the other rolls: 1.26 vs 1.46 / 1.51);
analytical-crop channel as input 1.70 (worse — and it would couple the model to
the analytical constants, so it was dropped); depth-scale augmentation 1.80;
400 epochs 1.88; 48 channels 1.58 (≈ noise). Then ensemble 5 + 2 film-base
jitter views + the guard: 1.60, and with the network-supported guard 1.50.

**Where the remaining error is.** 2506-1 keeps most of the under-trim; its
largest miss, DSC_0019 top (user 4.79%, NN 2.81%), is a crop the user REDREW in
the inversion session — their first crop said 2.92%, which the network matches.
The rule "the later session's crop wins" keeps such compositional redraws in the
ground truth (4 frames of 2506-1, 2 of 2511-12-1 differ between sessions by up to
~2%); they bound how low this metric can go.

**Unseen roll, different lens (2410-2503-1, NOT ground truth — 4/35 frames
cropped so far).** The roll's holder margins are wider (5–8%) than any training
roll's. The analytical crop runs into its BORDER_MAX_FRAC cap (8%) on several
right edges, ~3% into the picture; the network stops at the holder edge. On
DSC_0010 the analytical crop leaves the wide white rebate band inside (4.9%), the
network cuts past it (10.6%). Of the 4 hand-cropped frames: 3 agree within
~0.1–0.4%, DSC_0008 right is 2.1% short of the user's line.

**In production (2026-11-30):** the active NN inversion model `nn: 29Nov2026`
was rebased onto this crop stage (its base copy became the staged preset
`default_nn_crop_and_inversion`; presets/README.md "Rebasing a model"). Its
picture score barely moves — in-sample median EMD 0.0256 → 0.0260, within seed
noise — so the crop change neither helps nor hurts the inversion measurably
(the inversion metric is scored over the user's crop either way; the crop only
reaches it through the params). Retraining `inversion_nn` on the new base is the
clean follow-up.

**As rolls accrue:** annotate crops, add the roll as a fixture, re-run
`crop_nn_cv` (each roll is a new fold); `crop_nn_evaluate` scores the adopted
model on a roll it never saw first.
