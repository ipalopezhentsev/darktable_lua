# crop_nn — a crop learned from your hand-drawn crops

The analytical crop (`crop` stage) finds the content rectangle with hand-written
rules and ~18 thresholds: holder darkness, rebate density/hue, shadow depth. The
`crop` kind tunes those thresholds, but one setting has to fit every frame, and
the rules can't see what a frame edge looks like as a whole.

`crop_nn` instead trains a small neural network on the crops you drew. It then
places each of the four crop lines per frame, wherever your hand would.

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
  - With W = 5 (what `better_crop` was fitted with), that is the 83rd percentile.
  - When the network is unsure, the line moves inward; when it's sure, the line
    sits on the edge.
- **Wide-rebate guard.** If you scrolled the film to scan a half-frame of rebate,
  the analytical crop's wide-rebate rule still applies. That case appears once in
  150 frames, too rarely to trust the network's line alone.
  - The analytical wide trim is kept only if the network gives it at least 5%
    probability.
  - The real wide rebate got 53% (with its roll held out). The analytical rule's
    one false alarm (2511-12-1 DSC_0033, a band of base-coloured scene that would
    cut 7.6% too deep) got 0.01%, so the network's line is used there.

Darktable runs need **no torch**: inference is a few numpy matrix products.

## The score

The same metric as the `crop` kind, against your hand-drawn crop:

- **over-trim**: the area of picture the crop cut away.
- **under-trim**: holder or rebate the crop left in.

Both are measured as a fraction of the frame. **Objective = over-trim + W ·
under-trim**, summed over frames. Every session also scores the base preset's
analytical crop on the same frames, so the report always shows both.

## Training a model

1. Use the bundled config **`crop_nn_cv`**: method `train`, *cross-validate* and
   *cv final fit* both ticked, base preset `default_better_crop_and_inversion`.
2. Run it (about 15 minutes on the GPU for 4 rolls).
   - **Cross-validation** trains one model per roll *without* that roll and
     scores it there. That is the honest estimate for a new roll.
   - **Verdict: ADOPT** when the network beats the analytical crop on at least
     ¾ of the rolls and in total.
   - **The final fit** trains the model you adopt, on all rolls.
3. **Review** (the manager's Review button). **R** flips between the session's NN
   crop (FITTED), your crop (GT) and the live preset. Select the crop (key 8):
   - the auto rect reads *auto (NN)*;
   - the analytical crop it replaced is drawn in violet;
   - the info panel shows how unsure the network was on each edge.
4. **Adopt.** Results → *Adopt as stage preset…*:
   - copies the model to `presets/stages/crop/<name>/`;
   - writes `presets/stages/crop/<name>.json`: the base preset's crop stage with
     `CROP_NN_MODEL` = `<name>`;
   - offers a preset = the base preset with that crop stage.

   Choose that preset in the debug UI dropdown, or put it in
   `presets/active.txt` for darktable.

The analytical crop constants stay in the stage preset. The analytical crop still
runs: it is the wide-rebate guard's input and the fallback.

**Which frames keep the analytical crop:**
- B&W rolls (the model is colour-only);
- a model error;
- a degenerate prediction.

A model that is missing when darktable runs **stops the run** with an error,
rather than silently cropping analytically.

## When a new roll crops badly

1. Fix its crops in the debug UI (key 8).
2. Save the session as a fixture roll: `tests/fixtures/rolls/<roll>/` with its
   TIFFs.
3. Run **`crop_nn_evaluate`** with `model` = your adopted model. This scores it on
   the new roll, which it never saw.
4. Re-run `crop_nn_cv`: the new roll is one more fold and more training data.
5. Adopt the new model if the verdict holds.

## Knobs (method parameters)

The defaults won a leave-one-roll-out sweep on the 4 fixture rolls
(specs/08_nn_crop.md):

- **Target width (`sigma_bins`).** 2 beat both 1 and 4.
- **Analytical crop as an extra input.** Hurt.
- **Depth-scale augmentation.** Hurt.
- **400 epochs.** Hurt.
- **Film-base jitter views and the 5-network ensemble.** Kept. They make the
  distributions smoother, which the percentile decision relies on.

Change knobs only with cross-validation on. In-sample numbers are flattering.
