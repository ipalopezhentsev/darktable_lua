# film_base — the roll-wide film base (Dmin)

Every frame is divided by the film base, so a wrong base throws off the whole
roll. On each frame the algorithm looks for the brightest uniform orange region
(usually the unexposed rebate or the strip between two frames). The brightest of
those across the roll, after exposure compensation, becomes the **global film
base**. This kind tunes the constants of that search (`BASE_*`) so the search picks
the right base on **every** roll you have marked.

## What counts as "right" — the approved base

For each roll the target is the base you approved in that roll's **inversion GT
session** (the folder where you tuned the look):

1. **Your override**, if you set one there (Adjust → *Set global film base from
   this frame*). Its location is that frame's film-base patch.
2. Otherwise **the base that session ran with**. You tuned the inversion on top
   of it and didn't override it, so it counts as approved.

Crop-only sessions are ignored: their stored base was never reviewed.

Besides the fully annotated rolls (`tests/fixtures/rolls/`), this kind also reads
the **film-base-only rolls** (in `tests/fixtures/rolls/`, ground truth for the film base alone). Those are rolls
where you set or approved the base but haven't marked crops or the look. Only
this kind and `film_base_nn` see them.

The approved base is **re-measured** on the current vignette-corrected frame
(median over its patch). Vignette comes earlier in the pipeline, so re-tuning it
doesn't silently turn a right base into a "wrong" one. The prep log shows when the
stored value and the re-measured one disagree.

## The score

Per roll: the density error of the chosen global base against the approved base,
on the worst of the three channels. A roll is **right** when the error is at most
`base_tol_d` (default 0.02 D; picking the same region again differs by under
0.005 D, while picking a wrong region is 0.1–0.7 D off).

**Objective = the sum, over rolls, of the error beyond `base_tol_d`.** It is
**zero when every roll is right**, so among settings that get every roll right,
nothing moves: a constant changes only when some roll needs it to.

## When a new roll gets the wrong base

1. Open the roll in the debug UI, put the film-base patch on the real base and use
   Adjust → *Set global film base from this frame*. Tune the inversion as usual and
   save the session into `tests/fixtures/rolls/<roll>/` with its TIFFs (see that
   folder's README).
2. Run this kind with `none` first: the report shows that roll as wrong and how
   far off it is.
3. Fit. With one suspect constant, run **`grid`** over it (the bundled
   `film_base_tol_grid` config does this for `BASE_REL_DENSITY_TOL`). The report
   lists every grid point and the **optimal range**, i.e. all values that get every
   roll right.
   - If the range has a failing value on **both** sides, the fit takes its middle,
     so the value has margin both ways.
   - If the range runs into the edge of the search range, the data doesn't bound
     it on that side. The fit then keeps your current value when it's inside the
     range, and otherwise takes the middle.

   With several constants, `coordinate_descent` from the current values moves only
   what's needed.
4. Review the session (`--review`, or the manager's Review button): **R** flips
   between the fitted constants, your GT and the live preset.
5. Adopt it: Results → *Adopt as stage preset…* saves the session's
   `fitted_stage.json` as `presets/stages/film_base/<name>.json` and offers a
   preset = the base preset with this film base swapped in. Then re-check crop
   and inversion on that preset: they run after the film base.

The thin-strip case (a base visible only as a strip narrower than
`BASE_WIN_FRAC`, e.g. roll 2410-1's 1.4%-wide frame divider) can't be fixed by
these constants without breaking the other rolls. The NN film base,
`film_base_nn` (guide: `calibration_film_base_nn.md`), handles it.

Pick the **base preset** (config editor) whose *vignette* you've settled on: the
film base is measured on its vignette-corrected frames, and the adopted stage
records which vignette that was.

## Speed and memory

Prep decodes every frame once (under the base preset's vignette) and caches it at
half size (`downsample` 2, ~0.3 GB per 37-frame roll). Per trial only the base
search runs, in parallel: about 2–3 s per trial for 4 rolls. `downsample` 1 runs at
full size, exactly like production; use it to confirm a result before adopting.

## Fittable constants

| constant | what it does |
|---|---|
| `BASE_REL_DENSITY_TOL` | only pixels within this density of the frame's brightest base-like level count (stops a big uniform orange sky or wall from out-sizing a narrow rebate) |
| `BASE_AREA_MIN_FRAC` | smallest base rectangle (fraction of the frame) for a frame to compete for the roll's base; also how much area the brightness reference must cover |
| `BASE_MIN_LUMA` | darker windows aren't base |
| `BASE_MIN_RG_RATIO`, `BASE_GB_TOL` | how orange the base must be (R ≥ ratio·G, G·tol ≥ B) |
| `BASE_UNIFORMITY_MAX` | textured windows aren't base |
| `BASE_WIN_FRAC` | uniformity window size; must fit inside a thin rebate strip |
| `BASE_SCAN_STRIDE_FRAC`, `BASE_MASK_SOLID_FRAC` | coarse grid for the largest-rectangle search |
| `CLIP_FRAC_MAX` | white-clipped windows aren't base (inactive on the float TIFF exports) |

Black & white rolls use a different search (the brightest region, no orange
mask), so most of these constants don't affect them.
