# 11 — NN orientation (which way up each frame goes)

Status: integrated and active 2026-12-10. Model `nn_orient_10Dec2026` (preset
`chain_10Dec2026_orient` = `presets/active.txt` + `default.json`; revert:
`chain_10Dec2026` in `active.txt`).

## What the user asked for

"Now all my negadoctor's GTs have orientation markings. Let's try building NN
model via pytorch for predicting the correct orientation?" After the experiment
(below), the user's decisions:

1. An ImageNet-pretrained backbone is acceptable under the "from scratch" rule:
   it is a fixed outside network, not one of our older models.
2. The backbone file (11.9 MB ONNX) is stored once in the repo, in
   `presets/backbones/`. Every model records its SHA-256.
3. "Just like everything — model suggests on opening the UI, then I have
   ability to override. Applied are what I see on screen."
4. Flag low-confidence frames in the debug UI.
5. "I pre-rotated and mirrored most of the rolls myself, leaving just subject
   matter orientation to decide". So a prior that makes 180° unlikely is fine.

## Ground truth

The orientation GT kind (2026-12-09, see auto_negadoctor/CLAUDE.md
"Orientation"). `rqt._load_gt_orientation` returns, per frame of the last
session that reviewed "orientation", the turn the screen showed:
- the `shown` record's orientation;
- else your marking (`orientation.corrected`);
- else darktable's own turn at that session (`orientation_state.txt`);
- else the model's suggestion stored with the frame (`orientation_nn` in its
  `_debug_nega.json`, since this spec);
- else as exported.

On 2026-12-10 all 12 rolls were marked: 448 frames, 411 as exported and 37
needing 90° counter-clockwise (portraits). None needed 90° clockwise or 180°.

The picture the model learns from is the APPROVED one: the `shown` record's
params, crop and vignette, rendered small (`orientation_nn_dataset.py`; cache
`tests/nn_cache/orientation/`, gitignored: private photos).

## Experiment (2026-12-10)

Instruments: `tests/orientation_nn_experiment.py` (frozen torchvision backbones
plus a logistic head) and `tests/orientation_nn_finetune.py` (trained networks).
Each frame's upright picture, turned 0..3 quarters, gives four samples with
known answers. A frame is judged as exported: the export's four turns vote
(test-time augmentation), and a prior over the turns is added, its weight
chosen by an inner leave-one-roll-out. Every number is leave-one-roll-out.

| approach | wrong of 448 |
|---|---|
| never turn | 37 |
| small CNN trained from scratch on these frames | 27 |
| EfficientNet-B0 / RegNet-Y-800MF / ResNet18 frozen + logistic head | 7–15 |
| ConvNeXt-tiny frozen + logistic head (2×2 pooled) | 5 |
| **MobileNet-v3-large frozen + logistic head (2×2 pooled)** | **5** |
| ConvNeXt-tiny fine-tuned, or a conv head on it frozen | 6 |
| two models averaged | 3–4 (best of many pairs: optimistic) |

Findings:
- Pretrained features are necessary: 448 frames can't teach orientation alone.
- Training the backbone gains nothing.
- Every pretrained approach misses the same frames, portraits a person reads at
  once (1905-1 Dslr0086/0108/0109, 2306-07-1 DSC_0018, 2406-07-1
  DSC_0010/0024). The limit is the 37 portrait examples.
- The misses are mostly low-confidence.
- A 2×2 pooled grid beats global pooling: it keeps where things are (sky at
  the top).

**Chosen:** MobileNet-v3-large. ConvNeXt-tiny ties on errors, but its file is
111 MB and it runs ~200 ms per view, against 11.9 MB and 16 ms.

## Design

- **Picture** (`orientation_nn.render_small`): the frame's linear,
  vignette-corrected negative inside its crop, downsampled in linear light to
  long side 384 (resolution-independent), rendered with the frame's params to
  8-bit sRGB. In production these are the frame's auto params + auto crop; in
  training, the approved ones.
- **Backbone** (`Backbone`, cv2.dnn on
  `presets/backbones/mobilenet_v3_large_imagenet1k_v2.onnx`): input resized to
  320×224 in the picture's own orientation (portrait 224×320), ImageNet
  normalization. The last feature map is averaged over a 2×2 grid
  (`adaptive_avg_pool` = torch's `adaptive_avg_pool2d`), giving 3840 numbers.
  Exported once by `tests/export_orientation_backbone.py` (torch + a throwaway
  onnx exporter; it never overwrites, `--force` does). cv2.dnn equals torch
  within 6e-5. A model records the file + its SHA-256; `get_backbone` refuses
  another file.
- **Classifier**: StandardScaler + multinomial logistic regression (C 0.1),
  trained with sklearn and run in numpy (float32 weights). Class a = "this view
  needs a more clockwise quarters".
- **Decision** (`OrientationModel.predict_features`): view r = the export
  turned r quarters clockwise; its log p over a votes for h = (a + r) mod 4
  (`export_logp`: the mean of the four votes, normalized). Then add
  `prior_weight × log prior` (turn counts of the training frames, +0.5 each).
  The suggestion is the most likely turn, with conf = its probability; flag =
  conf < `flag_below` (0.9).
- **Training samples**: upright view q of each approved frame, labelled
  `ANSWER[q] = (4 − q) mod 4`. A frame approved mirrored is skipped.
- **Prior weight**: from `PRIOR_GRID`, the one with the fewest inner
  leave-one-roll-out errors (ties: the one closest to 1).

## Integration

- **Stage**: `orientation` is a 5th pipeline stage, last, with one setting,
  `ORIENTATION_NN_MODEL` ("" = no model, no suggestions). It is **independent**
  (`tuning.INDEPENDENT`, `TuningSchema(independent=)`): it learns from the
  approved pictures, whatever stages made them, so `upstream_of` gives it none.
  A retrained film base / crop / inversion never flags it, and its model
  records `upstream_digests: {}`.
  - A preset may leave it out ("not set", `schema.may_omit`): every preset
    written before it still loads, with no model.
  - `resolve` marks such a stage `omitted`, and `schema.ref_label` shows it as
    "not set" (manager, debug UI tooltips, reports).
  - `adopt.composite_stages` keeps it out; the manager's New preset offers
    "(not set)".
- **process_roll**: with a model, each frame gets `orientation_nn` = {quarters,
  turn (orientation code), p[4], conf, flag, model_ref} in stage B2, after its
  params. It is written into the session (`frame_session_dict`).
  - A suggestion that fails is recorded as {error} and doesn't fail the frame.
  - A named model that can't load fails the roll, like every stage; `main()`
    stops on it first.
- **Debug UI**: the frame's automatic turn (`_auto_turn`) = darktable's turn
  when it shows one, else the model's suggestion, else as exported. Your
  marking overrides it, and apply writes what the screen shows.
  - An unsure suggestion: an orange thumbnail frame + "⟳? turn", and the status
    strip says "CHECK ORIENTATION: model suggests X, unsure (NN%)". **O** jumps
    to the next one.
  - A confident one: "X (model's suggestion, NN%)".
  - A saved GT session keeps its approved turns: a preset switch that changes
    the suggestion turns the approved turn into your marking
    (`_gt_materialize`).
- **GT loader**: the stored suggestion is part of what the screen showed (see
  Ground truth). The orientation GT digest (`heldout_baseline.gt_digest`,
  `orientation_nn`) hashes each frame's approved turn + approved picture.

## Calibration kind `orientation_nn`

A trainer of the `orientation` stage (`tests/orientation_nn_train.py`).
Methods:
- **train**, with cross-validate (leave-one-roll-out; each fold's model kept in
  `folds/<roll>/`) and/or cv final fit;
- **evaluate** (a saved model, or the baseline alone);
- **refold** (CLI; rebuild an older session's fold models on the GT it had).

Configs: `orientation_nn_cv`, `orientation_nn_evaluate`. Manager number 5.

- Backbone features are cached per roll in
  `tests/nn_cache/orientation/features/`, keyed by the dataset, the backbone's
  SHA-256 and the input settings.
- **Verdict**: ADOPT when strictly fewer frames are wrong than the baseline (a
  tie keeps the base model). The baseline is the base preset's own orientation
  model (none: every frame as exported). On rolls that model was trained on:
  § its fold model on today's GT, else † its recorded held-out suggestions (GT
  unchanged), else ‡ live.
- **Retrain chain**: the 6th step `orientation` (`orientation_config`, prefix
  `nn_orient`). The final preset name moved to it, so the inversion's step
  preset is now `chain_<tag>_5_inversion`. A chain whose last step is the
  inversion still writes `chain_<tag>` (`reaches_end`: only independent stages
  follow), keeping the base's orientation model. A losing orientation step
  keeps the base's model: no upstream to outgrow.

## Results (session `2026-12-10_135750_orientation_nn_01`, base chain_10Dec2026)

Production path (cv2.dnn), 12 rolls held out one at a time: **5 wrong of 448**
(never turning: 37). Newly wrong 1, fixed 33. 4 of the 5 misses are flagged; 24
frames flagged in all. 73 s on CPU.

| roll | turned | NN wrong | flagged |
|---|---|---|---|
| 1905-1 | 5 | 3 (Dslr0099 0.66 ⚑, 0108 0.91, 0109 0.65 ⚑) | 6 |
| 2306-07-1 | 3 | 1 (DSC_0018: suggested clockwise, 0.40 ⚑) | 4 |
| 2511-12-1 | 0 | 1 (DSC_0028: suggested counter-clockwise, 0.68 ⚑) | 3 |
| the 9 others | 29 | 0 | 11 |

The final model (all rolls) has prior weight 1, picked by a leave-one-roll-out
over all 12 rolls; held-out errors per weight:
{0: 21, 0.25: 9, 0.5: 6, 0.75: 5, 1: 5, 1.25: 8, 1.5: 8, 2: 16, 3: 28}
(ties go to the weight nearest 1). In-sample it gets 0 of 448 wrong.
Adopted as `presets/stages/orientation/nn_orient_10Dec2026` → preset
`chain_10Dec2026_orient` (= `chain_10Dec2026` + that stage; no other value
differs).

## Limits / next

- Portraits are the misses; more marked rolls with portraits should help.
- 180° and 90° clockwise were never approved, so the prior suppresses them. A
  strip scanned upside down needs marking by hand until such rolls are in the
  ground truth.
- The suggestion runs on the AUTO picture (params + crop) in production but was
  trained on the approved ones. They are close; the held-out numbers above are
  on the approved pictures.

Tests: `tests/test_orientation_nn.py` (pool == torch, views / votes algebra,
backbone batch == single + SHA refusal, model I/O, numpy head == sklearn,
render 2× invariance, the independent stage, process_roll, the GT loader + its
digest, an end-to-end session + § retrain + adopt);
`test_retrain_chain.test_orientation_step`.
