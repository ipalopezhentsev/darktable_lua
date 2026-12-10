# inversion_nn_direct — negadoctor params straight from the negative

This kind trains the inversion stage: a small network reads the negative and
sets all 8 params you edit (shadows/highlights wheels, D max, offset, paper
black, grade, gloss, print exposure) per frame. Since 2026-12-05 it is the only
inversion. The analytical one was deleted that day, and with it spec 07's
`inversion_nn`, which corrected the analytical result. A preset without a
direct model can't invert a roll.

The analytical inversion used hand-written steps: darktable's pickers on
density percentiles, a neutral-patch / gray-world white balance, and a print
tune that pushed brightness to the clip boundary. One calibrated setting had to
fit every frame. The tables below still compare against it, as the baseline of
their time.

## What it reads

Only what the stages before it produced:
- the vignette-corrected frame (vignette stage);
- the film base, Dmin (film_base stage);
- the content crop (the NN crop stage).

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
roll is scored by a model that never saw it, against the base preset's own
direct model on the same frames, so a retrain must beat it. A base preset
without one is refused. On a roll the adopted model was trained on, the verdict
uses that model's held-out score for the roll, recorded in its training
session, not its in-sample one (marked † in the fold table). That score is used
only while the roll's ground truth is unchanged since that session. Every cross-validated session keeps its fold models (one per roll, each trained without that roll; since 2026-12-10). So when you re-saved a roll, the old model's fold model for it is scored on your NEW ground truth (marked §): both sides are then held out on the same target. Only when no fold models exist does the live score stand (marked ‡); method `refold` rebuilds an older session's fold models. The fold table also shows **prior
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
  training frames of a fold; re-tested on 8 colour rolls on 2026-12-09 —
  8, 16 and 32 units all lost);
- **anchored** tone;
- 5 networks;
- no spatial inputs. **`spatial` = 1** also feeds where the light sits in the
  frame (the centre and the outer band vs the whole crop, how far from the
  centre the brightest / darkest tenth sit; the same for a turned or flipped
  scan). Tried on 2026-12-09: a small, mixed gain (4–5 of 8 rolls better, mean
  −0.0005) — not enough to adopt. Worth re-trying as rolls accrue.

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

## Looking at the misses

The numbers say how far off a held-out roll is; `tests/heldout_examples.py`
shows it. For a colour look roll it trains the roll's held-out model (all the
other colour rolls; with the same knobs it is exactly the cross-validation's
fold model, so you get that session's numbers), then draws contact sheets: your
approved picture on top, that model's picture below, each frame captioned with
its error and how much brighter or darker the model printed it.

    uv run python auto_negadoctor/tests/heldout_examples.py 2404-06-1
    uv run python auto_negadoctor/tests/heldout_examples.py 2404-06-1:DSC_0015,DSC_0016 --current
    uv run python auto_negadoctor/tests/heldout_examples.py 2410-1 --set spatial=1

- Without frames it picks the roll's worst runs of neighbouring frames (a
  frame is a miss at ≥ 2× the roll's median; `--factor`), one sheet each
  (`--clusters 3`), with a neighbour on each side (`--context 1`).
- `--current` adds a row with the base preset's own model. That model was
  usually trained on this roll (the row label says so), which shows how much
  of a miss is the model not having seen the roll.
- The knobs are the trainer defaults. `--config NAME|PATH` takes a calibration
  config's knobs (a recorded session's `config.json` reproduces its folds), and
  `--set KEY=VALUE` changes one, to see what a variant does to these frames.
  The base preset is `presets/active.txt`'s unless `--base-preset` or the config
  names one.
- The sheets are your photos, so they go to a temp folder
  (`%TEMP%/negadoctor_heldout_examples/<date_time>/`; `--out` to choose),
  never into the repo, with `errors_<roll>.txt` (every frame's held-out error).
- Colour rolls only: B&W rolls have no network. Needs `uv sync --group nn`; one
  roll takes a few minutes (one fold's 5 members).

## Black & white rolls

The network never trains on B&W rolls: its inputs are colour. A B&W frame gets
the model's **B&W mode** instead:

- each frame's own neutral wb and Dmin (set by the analysis);
- the model's **B&W prior**: a single look (D_max, offset, gamma, gloss, and the
  print levels of the frame's thinnest and densest parts). Black and exposure
  then follow from each frame's own pixels.

Only a model that carries a B&W prior runs it. Without one, a B&W roll fails,
saying why (before 2026-12-05 it fell back to the analytical inversion).

The B&W prior comes from your B&W ground-truth rolls, in closed form (no
training):

- **`train`** fits it on top of a new colour model.
- **`bw_prior`** gives an EXISTING model a B&W prior, leaving its colour part
  alone (config `inversion_nn_direct_bw_prior`). Adopt the result like a trained
  model.

With *cross-validate*, each B&W roll is scored by a prior fitted on the OTHER
B&W rolls, against the base preset's own B&W inversion: its model's B&W prior,
else its colour prior in B&W mode (before 2026-12-05: the analytical one). The prior is written only when
it wins on at least 3/4 of them with no new clipping frames, so it needs at
least 2 B&W rolls. When it loses, `train` copies the base model's B&W prior
into the new model instead, so B&W rolls keep their current look.

The knob **`bw_prior_always`** = 1 writes the freshly fitted prior even when it
loses (the verdict is still scored and reported). The retrain chain sets it under
*adopt_all*: a retrain from scratch must not inherit the old model's B&W look.
From a terminal: `--set bw_prior_always=1`.

First run (2026-12-04, 2 B&W rolls): DO NOT ADOPT. A prior fitted on 2306-07-1
beat the analytical on 2308-10-1 (median EMD 0.0444 → 0.0188, 35/38 frames).
The reverse lost on 2306-07-1 (0.0166 → 0.0342). Your edits go the same way on
both rolls (more black, less exposure, more gamma than the analytical), but
further on 2308-10-1. A third B&W roll decides it.

Third roll (2026-12-05, 2209-3; 3 B&W rolls, so all 3 must win): DO NOT ADOPT,
2/3. Held out: 2209-3 0.0376 → 0.0291, 2308-10-1 0.0490 → 0.0150, but 2306-07-1
0.0237 → 0.0343. Your 2306-07-1 look stays close to the analytical one, and one
prior can't serve it and the other two at once. You adopted it anyway: the prior
fitted on all 3 rolls is in `nn_direct_05Dec2026` (preset `chain_05Dec2026`,
darktable's since 2026-12-05). Its `model.json` records why, under
`bw_prior_override`.

Fourth roll (2026-12-05, 1905-1; 4 B&W rolls, 3 must win): ADOPT, 3/4. Held out: 1905-1 0.0506 → 0.0418, 2209-3 0.0250 → 0.0233, 2306-07-1 0.0156 → 0.0146; 2308-10-1 0.0187 → 0.0192. The prior fitted on all 4 rolls is in `nn_direct_05Dec2026b` (preset `chain_05Dec2026b`, darktable's since 2026-12-06).
