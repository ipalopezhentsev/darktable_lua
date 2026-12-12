# film_base_nn — the film base colour, picked by a network

The film base used to be found analytically (calibration kind `film_base`,
deleted on 2026-12-04):
- on every frame it looked for the largest uniform orange **rectangle** among
  the brightest pixels;
- across the roll it took the brightest of those big enough to trust.

That failed when the base was only visible as a strip too thin for the search.
On roll 2410-1 the only clean base was a frame-divider strip about 1.4% of the
frame wide. That is narrower than the search's uniformity window, so the strip
was never found, and a scene area 0.20 D away won instead.

`film_base_nn` replaced that search with a network that picks the base
**colour** directly. It is now the only film base: a preset whose film_base
stage names no model can't analyse a roll unless you set the base by hand. Where the base sits and how big a patch it forms are never asked. Your
approved colour is the target, and the error against it is the score.

## What it reads

Every frame of the roll, after the vignette stage:
- resampled to a fixed width (so the export width doesn't matter);
- lightly smoothed;
- divided by its exposure (so all frames are on one scale, as the roll-wide base
  is).

The brightest pixels of all frames are pooled into **colour cells** of 0.01 D.
For each cell the network sees 13 numbers about it, relative to the roll:
- how much of the roll is brighter, overall and among similar colours;
- its colour vs the roll's bright-orange colour, and how neutral it is;
- how much of the roll has this colour, and how much has nearby colours;
- how textured its pixels are;
- on how many frames it appears.

That's enough to tell the three things that compete for "brightest":
- **The base:** uniform and orange, and it shows on most frames (rebate, frame
  dividers, the leader).
- **Backlight leaks:** brighter still, but NEUTRAL (white light) and seen on
  only a few frames.
- **Thin scene areas:** orange too, but a little denser and textured.

## What it outputs

A score per cell. The base is the score-weighted colour of the strongest cluster:
the cells within 0.01 D of the best one. A small constant colour correction,
learned with the model, is subtracted last. Darktable runs need **no torch**
(numpy inference).

The frame carrying most of the winning cluster's weight is the **film-base
frame**. The debug UI opens the roll on it, marks it ★ in the thumbnail strip,
and its toolbar's **★ Film base** button (or **G**) jumps back to it.

A B&W roll (detected from the bright pixels' colour) goes through the same
model in a B&W mode: one correction on every channel, so it adds no tint. That
correction is the B&W rolls' own when they trained the model (`train_bw`), else
the colour correction averaged over the channels. Your override (*Set global
film base from this frame*) still wins.

## B&W rolls in the check (since 2026-12-12)

Every B&W roll with an approved base is **scored** in the model's B&W mode and
counts in the verdict; the report marks them (B&W) and adds a colour / B&W split
under the verdict. Before that the trainer left B&W rolls out entirely.

- `train_bw` = 0 (default): only the colour rolls train the network, so every
  model is held out on the B&W rolls.
- `train_bw` = 1 (config `film_base_nn_cv_bw`): the B&W rolls train it too (in
  leave-one-roll-out each one is left out of its own fold) and B&W rolls get
  their own constant correction.
- `train_bw` = 2 (config `film_base_nn_cv_bw_sep`): a SEPARATE B&W network,
  trained on the B&W rolls only and run only on B&W rolls; the colour network
  is the same as with 0. Both live in one model folder.

Tried on 2026-12-12 (13 rolls held out): with `train_bw` = 0 all 5 B&W rolls are
right (worst 0.016 D). With `train_bw` = 1 two of them went wrong, one by 0.26 D:
it picked light leaking past the film. The colour rolls got worse too (median
0.0042 → 0.0078 D). The network tells leaks from the base by their neutral
colour; on B&W film the base is neutral too, so training on it blunts that.
With `train_bw` = 2 the colour rolls stay exactly as with 0, but the B&W network
got two of the five B&W rolls wrong (0.09 and 0.56 D off): four B&W rolls per
fold are too few to learn it. So the default stays 0.

## Ground truth: your approved bases

Per roll, the rule the old `film_base` kind used: your **override** if you set
one, otherwise the base of a session where you tuned the look (you'd have
noticed a wrong base). This kind also reads the **film-base-only rolls** (in
`tests/fixtures/rolls/`, ground truth for the film base alone). Those are rolls where you set or approved the
base but haven't marked crops or the look. No other kind sees them.

## What it achieved (2026-12-01, 8 rolls, each scored by a model that never saw it)

| roll | approved base | analytical (deleted since) | NN |
|---|---|---|---|
| 2506-1 | stored | 0.0042 | 0.0036 |
| 2510-11-1 | stored | 0.0024 | 0.0089 |
| 2511-12-1 | stored | 0.0063 | 0.0046 |
| 2512-2601-1 | stored | 0.0042 | 0.0033 |
| 2305-1 | stored | 0.0023 | 0.0030 |
| 2404-06-1 | stored | 0.0048 | 0.0036 |
| 2406-07-1 | your override | 0.0106 | 0.0072 |
| 2410-1 | your override | **0.1976** (wrong) | **0.0092** |

All errors are worst-channel density, in D. A roll is right within 0.02 D.

Wrong rolls drop from 1 to 0; the median error goes from 0.0045 to 0.0041 D. On
six rolls the "stored" ground truth *is* the analytical's own pick, so there the
analytical is exact by construction and the network can at best tie. Details:
`specs/10_nn_film_base.md`.

## Using it

1. Run `film_base_nn_cv` (cross-validate + cv final fit). Use the base preset
   whose vignette you use.
2. If the verdict is ADOPT: Results → *Adopt as stage preset…*. The model is
   copied to `presets/stages/film_base/<name>/`.
   The verdict compares with the base preset's own model. On a roll that model
   was trained on, its baseline is its own held-out error, taken from the
   session it was trained in (marked † in the report), not its in-sample score.
   A roll whose approved base changed since then gets the model's fold model
   for it (kept by its session, trained without the roll) scored on the new
   base (§); without fold models it keeps its live score.
3. **Retrain the NN crop and NN inversion on it.** Both read the film base; the
   preset warns about the changed upstream until you do.

When a new roll gets a wrong base: set the right one in the debug UI (Adjust →
*Set global film base from this frame*). Save the session as a fixture: under
`fixtures/rolls/` (Ground truth → "Save as ground-truth roll…"; tick only "I
reviewed the film base" if that's all you checked). Then re-run `film_base_nn_cv`.
