# orientation_nn — which way up each frame goes

A model that suggests each frame's upright turn: as scanned, 90° clockwise,
180°, or 90° counter-clockwise. It learns from the frames whose orientation you
marked in the debug UI (Ctrl+] / Ctrl+[) and approved (the ground-truth kind
"orientation", ticked when you save a GT session).

The model only suggests. In the debug UI:
- your own marking wins;
- then a turn darktable already shows;
- then the model's suggestion;
- otherwise the frame stays as scanned.

What the screen shows is what gets applied to darktable. A frame the model is
unsure about is flagged: an orange thumbnail frame with "⟳? turn", and a "CHECK
ORIENTATION" line in the status strip. **O** jumps to the next flagged frame.

## How it works

- **The picture.** Each frame's positive, cropped and rendered small (long side
  384 px), as you approved it in the GT.
- **Features.** A fixed network, MobileNet-v3-large, pretrained on ImageNet (a
  public photo collection), turns the picture into 3840 numbers. Its file is
  `presets/backbones/mobilenet_v3_large_imagenet1k_v2.onnx` (11.9 MB, in the
  repo). OpenCV runs it, so darktable runs need no torch. Every model records
  the file's SHA-256 and refuses to load on another file.
- **Classifier.** A logistic regression on those numbers says how far a picture
  is turned from upright. It is the only part trained on your frames (seconds,
  no GPU).
- **Training samples.** Each approved frame is turned upright, then turned 0,
  90, 180 and 270°: four samples with known answers.
- **Prediction.** The frame as exported is turned four ways, and the four
  answers vote. A prior is then added: how often your rolls needed each turn,
  scaled by a weight picked by an inner leave-one-roll-out.

## The prior

Your rolls were pre-rotated and mirrored when scanned, so nearly every frame is
upright as exported. The rest need 90° counter-clockwise (portraits). No roll
needed 180° or 90° clockwise, so the prior makes those turns unlikely. A roll
scanned upside down would need very strong evidence to get a 180° suggestion.
Mark it by hand, and once such rolls are in the ground truth the prior learns
them.

## The verdict

The score is the number of frames whose suggested turn is not the approved
one. Cross-validation is leave-one-roll-out: each roll is scored by a model
trained without it. The baseline is the base preset's own orientation model.
Without one, every frame stays as exported. ADOPT needs strictly fewer wrong
frames than the baseline, so an identical retrain doesn't replace the model.

When the base model was trained on a roll, its in-sample score is no fair
baseline. As in the other trainers, it is replaced by:
- **§** its kept fold model for that roll, scored on today's ground truth;
- **†** without fold models, its held-out suggestions recorded in its training
  session, while that roll's orientation GT is unchanged;
- **‡** otherwise, its live score.

## What it achieved (2026-12-10, 12 rolls, 448 frames, 37 turned)

| | wrong of 448 |
|---|---|
| never turn | 37 |
| the model, each roll held out | **5** |

- Newly wrong: 1 (2511-12-1 DSC_0028, approved as scanned, suggested 90°
  counter-clockwise).
- Fixed: 33.
- 4 of the 5 misses were flagged. 24 frames were flagged in all (5%).
- The misses: 1905-1 Dslr0099 / 0108 / 0109 and 2306-07-1 DSC_0018 (portraits),
  plus 2511-12-1 DSC_0028.

Session `2026-12-10_135750_orientation_nn_01`. Adopted as
`presets/stages/orientation/nn_orient_10Dec2026` in preset
`chain_10Dec2026_orient`. Details: `specs/11_nn_orientation.md`.

## Using it

1. Mark orientation while you review a roll. Tick "orientation (every frame
   upright)" when you save the GT session, and only once you checked every
   frame.
2. Run `orientation_nn_cv` (cross-validate + cv final fit). Use darktable's
   preset as the base preset, so the verdict compares with the model you use.
3. If the verdict is ADOPT: Results → *Adopt as stage preset…*, then make a
   preset with that orientation stage.

The orientation stage is **independent**: it learns from the pictures you
approved, whatever film base, crop or inversion made them. Retraining those
stages never makes it stale, and it never warns about them. The retrain chain
runs it as its last step (`orientation_config`), and a chain that stops after
the inversion still ends in `chain_<tag>`, keeping the base's orientation model.

Knobs (method train): `C` (classifier regularization, 0.1), `mirrors` (1; 2
adds mirrored samples, no gain in the experiment), `prior_alpha` (0.5) and
`flag_below` (0.9: frames less sure than this are flagged).
