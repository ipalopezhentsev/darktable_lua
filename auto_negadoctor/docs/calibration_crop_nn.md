# crop_nn — a crop learned from your hand-drawn crops

`crop_nn` trains a small neural network on the crops you drew. It then places
each of the four crop lines per frame, wherever your hand would. It is the only
crop: the analytical crop it replaced (hand-written rules and ~18 thresholds,
calibration kind `crop`) was deleted on 2026-12-04. A preset whose crop stage
names no model can't analyse a roll.

## How it works

- **Input.** For each edge of the frame, the network reads a *profile*: per scan
  line, from the frame edge inward, statistics of that line. These are how dark
  it is (holder), how close to the film base in density and colour (rebate), how
  much brighter than the base (light leak), the band colour from the edge so far,
  and the same over the line's middle half.
  - It reads the vignette-corrected frame, against the film base, both from the
    base preset.
  - Frames are resampled to a fixed size first (short side = 1000 bins), so the
    export width doesn't matter.
- **Output.** A probability for every position of where the picture starts.
- **Crop line.** The line goes where the probability of being *outside* your crop
  drops to 1/(1+W). W is the *containment weight*: how much worse leaving
  holder/rebate in the picture is than cutting the same area of picture.
  - With W = 5 (the weight the old analytical crop was fitted with), that is the
    83rd percentile.
  - When the network is unsure, the line moves inward; when it's sure, the line
    sits on the edge.
- **Guards.** A deliberately scanned wide rebate band and frames that cut far
  deeper than the rest of the roll get special handling (see *A model decides a
  whole roll* below).

Darktable runs need **no torch**: inference is a few numpy matrix products.

## The score

The metric the old analytical crop was fitted on, against your hand-drawn crop:

- **over-trim**: the area of picture the crop cut away.
- **under-trim**: holder or rebate the crop left in.

Both are measured as a fraction of the frame. **Objective = over-trim + W ·
under-trim**, summed over frames. Every session also scores the base preset's
own crop on the same frames, so the report always shows both. That is its
adopted model, so a retrain must beat it. A base preset with no crop model
scores as no crop at all. On a roll the adopted model was trained on, the
verdict uses that model's held-out score for the roll, recorded in its training
session, instead of its in-sample one (marked † in the fold table). A score
recorded before the roll guard existed (2026-12-04) is re-scored with it, so
both sides follow today's rules. Every cross-validated session keeps its fold models (one per roll, each trained without that roll; since 2026-12-10). So when you re-saved a roll, the old model's fold model for it is scored on your NEW ground truth (marked §): both sides are then held out on the same target. Only when no fold models exist does the live score stand (marked ‡); method `refold` rebuilds an older session's fold models.

## Training a model

1. Use the bundled config **`crop_nn_cv_nn_base`**: method `train`,
   *cross-validate* and *cv final fit* both ticked, base preset
   `chain_09Dec2026` (the NN film base the crop reads against comes from it).
2. Run it (about 15 minutes on the GPU for 4 rolls; ~75 minutes for the 7 colour crop rolls of 2026-12-07).
   - **Cross-validation** trains one model per roll *without* that roll and
     scores it there. That is the honest estimate for a new roll.
   - **Verdict: ADOPT** when the network beats the base preset's own crop on at
     least ¾ of the rolls and in total.
   - **The final fit** trains the model you adopt, on all rolls.
3. **Review** (the manager's Review button). **R** flips between the session's NN
   crop (FITTED), your crop (GT) and the live preset. Select the crop (key 8):
   - the auto rect reads *auto (NN)*;
   - the info panel shows how unsure the network was on each edge.
4. **Adopt.** Results → *Adopt as stage preset…*:
   - copies the model to `presets/stages/crop/<name>/`;
   - writes `presets/stages/crop/<name>.json`: the base preset's crop stage with
     `CROP_NN_MODEL` = `<name>`;
   - offers a preset = the base preset with that crop stage.

   Choose that preset in the debug UI dropdown, or put it in
   `presets/active.txt` for darktable.

**A model decides a whole roll** at once, with its own guards:
- **Wide rebate:** a deliberately scanned rebate band (one frame in 150, too rare
  to learn) is found by a small check on the model's own scan-line features: a
  solid band of film-base colour right past the holder, ending between 8% and
  55% of the frame. When the network gives that line some support, the crop goes
  there. Colour models only.
- **Roll guard:** the same holder frames every frame, so an edge cut more than 10%
  of the frame deeper than the roll's median for that edge takes the median
  (`guard:` in the per-edge sources).
- **A collapsed crop** takes the roll's median crop.

A roll no model applies to fails with an error: a B&W roll without a mono
model (below), or a preset without a crop model. So does a model that is missing
or broken.

## Black & white rolls: mono models

A normal (colour) model reads the frame's colour. On a black & white roll every
pixel has the grey film base's hue, which it reads as "rebate everywhere", so it is
never run on B&W.

Set the knob **`mono` = 1** to train a MONO model. It reads every frame in grey
(the channel mean, against the film base's channel mean), in training and when
darktable runs, so a B&W roll looks to it like any other roll. B&W rolls with
hand-drawn crops join its training data.

- **Adopt** a mono session and it lands in the crop stage's `CROP_NN_MODEL_BW`:
  the B&W rolls' crop. The colour model in `CROP_NN_MODEL` stays.
- To crop colour rolls with it too, set `CROP_NN_MODEL` to it as well.
- With `CROP_NN_MODEL_BW` empty, B&W rolls use `CROP_NN_MODEL` when that is a
  mono model; otherwise a B&W roll can't be cropped and fails.

What grey costs on colour rolls: the colour model wins on deliberately wide
rebate, where hue is the decisive cue. To see how a mono model does on colour
before using it there, run a mono session on colour rolls only (then every roll
is held out) and compare its leave-one-roll-out table with the colour model's.

The roll guard exists for very dense B&W skies, which look dark in grey like
the holder: a mono model cut 13–44% into the top of 7 frames of roll
2308-10-1. On the ground truth it fires only there.

A mono session's verdict is judged on the B&W rolls: it is adopted as their
crop. So when B&W rolls are among its rolls, its cross-validation holds out only
them. Each fold still trains on every other roll, colour ones in grey: the
holder, its shadow, the rebate and the frame gaps look the same on any film, and
the B&W rolls alone are too few. (Until 2026-12-09 it held out the colour rolls
too, about 2 hours per retrain chain for scores the verdict never used.)

## When a new roll crops badly

1. Fix its crops in the debug UI (key 8).
2. Save the session as a fixture roll: `tests/fixtures/rolls/<roll>/` with its
   TIFFs.
3. Run **`crop_nn_evaluate`** with `model` = your adopted model. This scores it on
   the new roll, which it never saw.
4. Re-run `crop_nn_cv_nn_base` (or the whole `retrain_chain`): the new roll is
   one more fold and more training data.
5. Adopt the new model if the verdict holds.

## Knobs (method parameters)

The defaults won a leave-one-roll-out sweep on the 4 fixture rolls
(specs/08_nn_crop.md):

- **Target width (`sigma_bins`).** 2 beat both 1 and 4.
- **Analytical crop as an extra input.** Hurt (and that crop is gone now).
- **Depth-scale augmentation.** Hurt.
- **400 epochs.** Hurt.
- **Film-base jitter views and the 5-network ensemble.** Kept. They make the
  distributions smoother, which the percentile decision relies on.

Change knobs only with cross-validation on. In-sample numbers are flattering.
