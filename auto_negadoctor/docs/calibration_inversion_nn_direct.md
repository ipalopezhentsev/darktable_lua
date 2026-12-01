# inversion_nn_direct — negadoctor params straight from the negative

The analytical inversion (`inversion` stage) turns each negative into negadoctor
params with hand-written steps: darktable's pickers on density percentiles, a
neutral-patch / gray-world white balance, a print tune that pushes brightness to
the clip boundary. Its constants are calibrated, but one setting has to fit every
frame.

`inversion_nn` (the other NN kind) *corrects* that analytical result. This kind,
`inversion_nn_direct`, *replaces* it. A small network reads the negative and
sets all 8 params you edit (shadows/highlights wheels, D max, offset, paper
black, grade, gloss, print exposure) per frame. Nothing of the analytical
inversion is used, neither as input nor as a starting point.

## What it reads

Only what the stages before it produced:
- the vignette-corrected frame (vignette stage);
- the film base, Dmin (film_base stage);
- the content crop (crop stage, analytical or NN).

Inside the crop it measures the density above the film base: per-channel
percentiles, the colour difference between channels, and five tonal bands (each
band's level and colour). It also gets the roll's typical densities and how this
frame was exposed relative to the base frame. The pixels are sampled at a stride
that is a fraction of the frame width, so the export width doesn't matter.

## What it outputs

The network doesn't output darktable's numbers directly. It outputs choices that
mean the same look on every frame, and darktable's own maths turns them into
params:
- **Tone.** Where the frame's thin end (1st density percentile) and dense end
  (99.5th) should print. Darktable's forward model is inverted to get the black
  and exposure that put them there. This is the auto-picker idea, with targets
  learned from your edits. (`tone_mode` free = predict black and exposure
  directly, for comparison.)
- **White balance.** Darktable's wb pickers run on the frame's thinnest and
  densest bands (a gray-world estimate of the cast). The network decides how
  strongly to apply that, plus its own colour shift.
- **D max, offset, grade, gloss** directly.

Each output is a **prior** (the single best setting for the training rolls,
fitted in closed form from your edits) plus a bounded per-frame move learned by
the network. An untrained network gives the prior.

Darktable runs need **no torch**: inference is a few numpy matrix products.

## The score

Exactly the `inversion` metric on the same pixels: the 14-bit histogram distance
between the model's picture and your edit's picture, over your hand-drawn crop.
Frames clipping past the budget count against it. With cross-validation, each
roll is scored by a model that never saw it, against the base preset's
analytical inversion on the same frames. The fold table also shows **prior
only**: how far the single best setting gets without the per-frame network.

## What it achieved (2026-11-30, 4 rolls, each scored by a model that never saw it)

| roll | analytical | corrective NN (`inversion_nn`) | direct NN |
|---|---|---|---|
| 2506-1 | 0.0304 | 0.0293 | 0.0363 |
| 2510-11-1 | 0.0511 | 0.0446 | **0.0384** |
| 2511-12-1 | 0.0490 | 0.0406 | **0.0345** |
| 2512-2601-1 | 0.0609 | 0.0593 | **0.0516** |
| all 150 frames | 0.0488 | 0.0440 | **0.0376** |

The default settings come from that comparison:
- a **linear** map with no hidden layer (a hidden layer memorized the ~112
  training frames of a fold);
- **anchored** tone;
- 5 networks.

2506-1 is the one roll where it loses. That is the only roll where you broadly
edited offset and D max, a style the other rolls don't teach. Details:
`specs/09_nn_inversion_direct.md`.

## Using it

1. Run `inversion_nn_direct_cv` (cross-validate + cv final fit) with the base
   preset whose vignette, film base and crop you use.
2. If the verdict is ADOPT: Results → *Adopt as stage preset…*. The model is
   copied to `presets/stages/inversion/<name>/`, and a preset with that
   inversion stage can be created on the spot.
3. Select that preset in the debug UI's dropdown, or in `presets/active.txt`
   for darktable runs.

Retrain after changing an upstream stage (vignette, film base, crop): the model
learned on what those stages produced, and the preset will warn about it.

B&W rolls always use the analytical inversion (the model is trained on colour).
