# 07 — NN dust dots (phase 1)

Status: implemented 2026-12-10 (runtime, trainer, tests). Not adopted: no
preset names a model yet (see "Evidence").

## Goal

Bring auto_retouch onto the same footing as auto_negadoctor: a model learned
from the user's ground truth (GT) instead of hand-tuned gates. The GT came first
(2026-12-10: `common/gt_store.py`, `retouch_gt.py`, the `shown` record = the
brushes the screen showed, read-only saved sessions, the healed-picture score).
Phase 1 learns ONE decision: which stage-1 candidates are dust DOTS.

Kept rule-based (unchanged): stage 1, the dot gate cascade + RF post-filter
(the `default` preset's detector and every model's baseline), threads /
scratches, the dot → thread conversion, the brush radius, the healing source.

## Design: stacked on the cascade

The model does not replace the cascade; it CORRECTS it. The cascade runs as
always and records its verdict on every candidate; the model sees that verdict
next to its own features and decides:

```
export ─► stage1 ─► cascade gates ─► isolation ─► stroke stage ─► RF verdict
                       │ verdict per candidate (kept / the gate / pass that
                       ▼ dropped it / turned into a thread)
             dust_nn.stacked_features (own features + verdict one-hot)
                       ▼
             dust_nn.decide ─► dots (+ the strokes) ─► brushes, sources
```

- With the cascade's own output as GT (the June roll: approved as detected), it
  learns "kept → dust" and reproduces the cascade.
- With corrected GT it learns the corrections: dots the cascade keeps that the
  user marked false positives, dust it drops that the user added (tested on
  synthetic frames: tinted specks the cascade drops as `color` are added, pale
  specks it keeps are dropped — `test_stacked_corrections`).
- Dust with no stage-1 candidate (below the detection threshold) is out of
  reach; it stays a hand-added spot.

Why stacked: see "Evidence" — a stand-alone model lost 33× to the cascade.

### Where in detect_dust

`detect_dust_spots(…, dot_model=, rf=, stack_probe=)`. With a model
(`cfg.DOT_NN_MODEL` or `dot_model`):

- every reject in the gate loop goes through `reject_as(reason)`, which counts it
  (as before) and records `verdict[label] = reason`; `log_reject` tags the
  listed reject with its label (stripped again later);
- the isolation pass runs as always and records `isolation`;
- the stroke stage runs as always; the labels it turned into threads are
  `stroke` (they stay threads — the model can't make them dots);
- the RF post-filter (`rf` = (model, scaler), loaded by `detect()`) judges the
  cascade's remaining dots where `detect_dust_spots_ml` would: `rf` below
  `ML_POSTFILTER_THRESHOLD`, else `accepted`;
- `dust_nn.stacked_features(s1, verdict)` → `dust_nn.decide(...)`: the cascade's
  dots the model keeps stay exactly as the cascade made them (in their order);
  then the candidates it accepts that the cascade dropped (a new dot inside a
  kept brush is skipped); the cascade's dots it dropped are listed as rejects,
  reason `nn` ("the cascade kept it"); the cascade's listed rejects the model
  accepted are taken off the list;
- `stack_probe` (the trainer's dataset) gets (s1, ids, X, meas) instead and the
  detection stops there.

Then the healing sources are found for the final set (as always). Without a
model nothing changes: A/B against git HEAD on real frames (spots, rejects,
region detects) is IDENTICAL.

## Candidates and features (`dust_nn.py`)

Candidates = components with area in [`CAND_MIN_AREA_FRAC`,
`CAND_MAX_AREA_FRAC`] × min_dim² (0.9× / 2× the cascade's size gate) + every
component that passed the cascade's gates. About 11 000 a frame on the GT roll.

`FEATURE_NAMES` = 25 OWN features + 20 `cascade_<reason>` one-hots
(`CASCADE_REASONS`: accepted, rf, isolation, stroke, the 15 gate reasons,
other). The RF's p is not a feature: its inputs are pixel sizes (not
resolution-free); only its verdict, which production applies anyway.

Own features, all resolution-free (sizes as fractions of the short side,
levels as ratios to the noise / threshold / bright reference), from whole-frame
maps read at or around each candidate:

- shape: log area, log extent, aspect, fill;
- contrast: vs the threshold, vs the noise, peak shape (mean / peak);
- brightness: spot, background, peak (vs the frame's 95th percentile);
- grain at 3 scales (`TEX_SCALES`): the std of the background-subtracted frame
  with every above-threshold pixel left out, pooled over `RING_POINTS` windows
  on a ring just outside the candidate; the wider scales on a
  `grid_for(min_dim)`-times smaller copy made of whole cells; + the contrast
  against each;
- the background gradient, saturation + excess saturation;
- the darkest surroundings at 2 scales (`DARK_SCALES`, after a Gaussian of
  `DARK_SMOOTH_FRAC`);
- crowding: candidates within 2 radii, strong candidates nearby;
- distance to the frame edge (saturates at `EDGE_NEAR`).

`tests/test_dust_nn.py` checks a scene against its exact 2× copy (every
feature, the verdict one-hots included, within 0.3; median within 0.15).
Region detects stay faithful: with a model the context margin is at least
`CONTEXT_FRAC` × min_dim and the crop starts on the downsample grid.

## Model

`arch` (model.json):
- **gbm** (default): scikit-learn `HistGradientBoostingClassifier` (300 trees,
  learning rate 0.03, 31 leaves, no early stopping), exported to flat node
  arrays (`export_gbm`) and walked in numpy (`gbm_raw`; == sklearn to 1e-13).
- **mlp**: tanh MLP ensemble on standardized features, L-BFGS.

Class-balanced (non-dust sampled by `neg_frac`, weighted back). No sklearn /
torch / pickle at run time. A candidate is a dot at p ≥ the model's threshold
(`DOT_NN_MIN_P` > 0 overrides; the boost tool lowers it). Models live in
`presets/dust_nn/<name>/` (model.json + weights.npz); `DOT_NN_MODEL` also
accepts a model folder, a session folder or a session name.
`FEATURE_VERSION` (2 = stacked) bump → old models refuse to load. A preset
naming a model must keep the gate values it was trained with (the session's
`fitted_preset.json` = the base preset + `DOT_NN_MODEL`).

## Labels + prices

From the roll's newest dust session at load time (`dust_nn_dataset.labels_for`):
1 = centre inside an approved dot brush; -1 = under an approved thread brush
(left out); 0 = the rest. Features are cached per frame
(`tests/nn_cache/dust/`, `detector_key`: the export, every value of the base
preset, detect_dust.py's + dust_nn.py's source, the RF model, the dataset
version), so a new GT session needs no rebuild.

Each candidate also carries its heal COST (`dust_nn_dataset.heal_costs`): the
structure peak over it less the structure just outside its brush, less the
score's tolerance (retouch_gt's `structure_map` / `TOLERANCE_LEVEL`) — what
`score_frame` charges for leaving it (a speck) or healing it (a detail). Self-
test: a speck's price / the score's charge for leaving it = 0.98, the same on
a 2× copy.

## Trainer (`tests/dust_nn_train.py`, calibration kind `dust_nn`)

- **train**: the threshold is fitted out-of-fold over `thr_folds` inner frame
  folds, minimizing W_FP × Σ price(false dots) + W_MISS × Σ price(missed dust)
  (prices floored at `COST_FLOOR` 0.25; the score's weights 3 : 1). With
  `cross_validate`: leave-one-roll-out, or with one roll `frame_folds`
  interleaved frame folds (weaker: same film, scanner, dust). Each held-out
  frame is DETECTED by production's detector with the fold's model and scored
  with `retouch_gt.score_frame` next to the base preset's detection (cached by
  `detector_key`). Verdict ADOPT = lower total and no worse on ≥ ¾ of the
  held-out groups. Fold models kept (`folds/<group>/`); `cv_final_fit` →
  `model/` + `fitted_preset.json` (the runner sets `DOT_NN_MODEL` to the
  session name: the `preset_model_field` result key of
  `runner.run_trainer_session`, for features without staged presets).
- **evaluate**: a saved model (or the base alone) on the GT rolls.
- Base preset: `fit.base_preset`, else `RETOUCH_PRESET` / `default`.

## Debug UI

A model's dot shows `dust model p=…` and its governing params (the model + the
gates that feed it); a cascade dot the model dropped lists as rejected with
reason `nn` → `DOT_NN_MIN_P`; the cascade's other rejects keep their gate
reasons. The boost relaxes the gates AND divides the model's threshold by ×.
"Detect with:" picks a preset naming a model like any other.

## Evidence

GT roll 2512-2601-1 (36 frames, 942 approved dots; its GT = the cascade's June
output approved as detected). One roll → 6 interleaved frame folds. Picture
score, held out, lower = better.

1. **Stand-alone model** (own features only, the cascade replaced), threshold
   fitted counting every candidate alike: base 1439 → NN 12 122, DO NOT ADOPT
   (291 of 942 dots; fitted cut p 0.9998 = logit 8.3, the dust's median logit
   on a held-out frame 5.2). The features were not at fault: the detector's
   features == the cached training features to the last bit.
2. **Its threshold swept** on fold 2 (6 frames; cascade 98):

   | cut (logit) | score | missed regions | false positives | dots |
   |---|---|---|---|---|
   | +8 | 3582 | 172 | 1 | 36 |
   | +6 | 3262 | 103 | 18 | 140 |
   | +4 | 3921 | 49 | 41 | 232 |
   | +2 | 5254 | 23 | 72 | 307 |
   | 0 | 9350 | 15 | 117 | 401 |

   No cut comes near the cascade: its candidate-level ranking (average
   precision 0.77 against the cascade's own decisions) can't reproduce them.
   → the counted-alike threshold was ALSO wrong (priced candidates since), but
   the real fix is stacking.
3. **Stacked model, priced threshold** (the design above): base 1439 → NN
   1488 (+3%), DO NOT ADOPT (no worse on 3 of 6 folds, needs 5; frames
   better 0, worse 3, the other 33 the same score). Dots 935 → 946 (approved
   942); missed regions 8 → 4, false positives 21 → 25. Fitted cuts p
   0.958–0.999 per fold. It reproduces the cascade, as it should on a GT that
   IS the cascade's output; where it differs it partly recovers June's
   approved dots that today's cascade misses (DSC_0022: 56 → 62 dots, approved
   62, missed 2 → 0) at the price of a few false dots (DSC_0030: 141 → 186).
   Nothing to learn beyond the cascade here; corrected sessions are what can
   move it.

## Next (phase 2+)

- More GT: corrected sessions (false positives marked, missed dust added) and
  more rolls (leave-one-roll-out) — that is what the stacked model learns from.
- Then: threads by a model too; the brush radius / healing source learned.
