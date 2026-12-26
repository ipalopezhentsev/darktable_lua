# 10 — NN film base (the base colour, picked from all frames' colours)

Status: implemented 2026-12-01, selected per preset by the film_base stage
(`FILM_BASE_NN_MODEL`). Additive at first ("" = the analytical film base); since
2026-12-04 the ONLY film base — the analytical search was deleted.

**Update 2026-12-05: superseded models + presets deleted.** `nn_base_01Dec2026` were deleted with every older preset (git history has them); the model in use is `nn_base_05Dec2026` (preset `chain_05Dec2026`). The names below are the record. See auto_negadoctor/CLAUDE.md "Slimmed to the newest models". **Update 2026-12-06:** retrain chain 05Dec2026b's film-base retrain tied (same wrong roll, median 0.0037 → 0.0036 D), so `nn_base_05Dec2026` stays, now in preset `chain_05Dec2026b`.

**Update 2026-12-04: the analytical film-base search was DELETED.** The NN film
base is the only one ("" = no model: the roll fails unless the base was set by
hand); B&W rolls go through its B&W mode. Below, the analytical search is
history: the baseline these results were measured against. See
auto_negadoctor/CLAUDE.md "Analytical code — what is left".

## What the user asked for

> Can you now try building direct-nn based version of finding film base? We don't
> care about geometry of the zone but about closeness to manually marked color of
> the base. And then retrain nn crop and direct nn inversion on it. (Create new
> preset)

## The problem it fixes

The analytical film base runs in two steps:
1. **Per frame:** find the largest uniform orange RECTANGLE among the frame's
   brightest base-like pixels. Uniformity is measured in a `BASE_WIN_FRAC`
   (1.6% of the width) window.
2. **Per roll:** take the brightest candidate whose rectangle covers at least
   `BASE_AREA_MIN_FRAC` (0.8%) of its frame.

On the night of 2026-11-30 the user ran seven older rolls. On two of them they
set the base by hand:

- **2410-1.** The only clean base was a frame-divider strip on DSC_0001, about
  1.4% of the width. That is narrower than the 1.6% uniformity window, which
  always straddles the strip into the scene, so the strip never counts as
  uniform. The pixels closest to the base colour (DSC_0015, DSC_0013: 0.025 and
  0.048 D off) formed rectangles under the area gate. A scene area on DSC_0030
  won, **0.20 D off**. That was a wrong roll.
- **2406-07-1.** The analytical DSC_0002 was 0.007–0.011 D from the marked strip
  on DSC_0001, which is within tolerance.

## Ground truth

The film_base kind's rule (`run_quality_tests._load_gt_film_base`): per roll,
your override, else the stored base of a session where you tuned the look. The
approved base is re-measured on the current vignette-corrected frame.

Eight rolls carry one:

| roll | lens | approved base | where |
|---|---|---|---|
| 2506-1, 2510-11-1, 2511-12-1, 2512-2601-1 | 60 mm | stored winner of the inversion GT session | `fixtures/rolls/` |
| 2410-1 | 50 mm | override (DSC_0001 divider strip) | `fixtures/rolls/` (film base only) |
| 2406-07-1 | 50 mm | override (DSC_0001 divider strip) | `fixtures/rolls/` (film base only) |
| 2404-06-1 | 50 mm | stored winner (wb / print edits on 2 frames) | `fixtures/rolls/` (film base only) |
| 2305-1 | 50 mm | stored winner (wb / print edits on 5 frames) | `fixtures/rolls/` (film base only) |

The four night rolls are **film-base-only** fixtures. Their crops and looks
aren't marked, so they must not feed the crop or inversion kinds.
Each roll's folder holds:
- TIFFs hard-linked to the darktable temp folders;
- the session's annotations + debug JSONs.

Only `film_base` and `film_base_nn` see these rolls:
- the adapter's `discover_rolls_for(kind)`, a new optional hook of the shared
  runner (default = `discover_rolls`);
- the manager's roll list follows the selected kind.

(Update, 2026-12-01 evening: they first had a folder of their own,
`fixtures/film_base_rolls/`. Since then every roll lives in `fixtures/rolls/`.
Each kind takes the rolls that are ground truth for it, from what the sessions'
`gt_session.json` reviewed (`run_quality_tests.roll_gt_kinds`). These four
reviewed the film base only.)

Not used:
- **2410-2503-1:** not marked yet (memory: not a fixture until the user says so).
- **2407-08-1, 2404-1:** opened without any edit, so the base was never reviewed.

Caveat: on six rolls the target IS the analytical search's own pick (re-measured).
There the analytical is exact by construction (0.002–0.006 D, re-measurement
noise), and a model can at best tie.

## What the data says (8 rolls, exposure-normalized, pooled per roll)

| relative to the approved base | what it is |
|---|---|
| more than 0.03 D brighter | only white BACKLIGHT leaks. Chroma 0.25–0.37 less orange (≈ neutral), mostly textured, ≤ 0.07% of the pixels, on 1–4 frames |
| within ±0.01 D | uniform pixels of the base's colour on **15–29 frames** per roll: rebate edges, dividers, leader. The base is visible far more often than the rectangle search admits |
| 0.03–0.10 D denser | the bulk of the bright scene; slightly shifted hue, more texture |

So "the base = the brightest ORANGE, uniform, widespread colour" is learnable
from the colours alone; where it sits never matters.

## Design

```
every frame (vignette-corrected, full uncropped) ─► resample to 800 px wide ─►
3-px box mean + local luma std/mean ─► ÷ exposure factor ─► log10 ─► keep pixels
within 0.8 D of the frame's P99.9
        │  (pool the roll)
        ▼
colour cells: 0.01 D cubes of log10 RGB, kept from the roll's top-1% level −0.3 D
up (no upper cut: leaks stay in, the model must reject them)
        │  13 roll-relative features per cell
        ▼
MLP (13 → 16 → 1, GELU) × 5 seeds, mean logit ─► p = softmax(score + log mass)
        │
        ▼
mode-seeking pool: the top cell whose 0.01-D neighbourhood carries the most p ─►
p-weighted mean colour of that neighbourhood ─► − bias ─► the roll's base
```

The 13 features (`film_base_nn.FEATURE_NAMES`):
- **How much is brighter:** the log fraction of the roll brighter than the cell;
  the same among similar colours (±0.03 in both chroma axes).
- **Colour:**
  - chroma (R−G, G−B, in log10) relative to the median chroma of the roll's
    brightest 1%;
  - the same chroma absolute;
  - min(chroma), the neutral-ness.
- **How much there is:** log mass of the cell; log mass of its ±0.02 D
  neighbourhood.
- **Texture:** mean log texture of the cell's pixels.
- **Spread:** number of frames the cell appears on, itself and in its ±0.01
  neighbourhood.
- **Level:** relative to the roll's top-1% anchor.

Every size is a fraction of the frame (canonical width), so the cells don't
depend on the export width (tested with an exact 2× frame).

**Training** (`tests/film_base_nn_train.py`, torch, full batch, deterministic on
CPU). Loss per roll:
- a class-balanced BCE, where a cell is positive when it lies within 0.015 D
  (worst channel) of the approved colour;
- plus the squared error of the softmax-pooled colour (in units of 0.01 D).

Adam (lr 1e-2, wd 1e-3), 400 steps. The **bias** is the median, over the training
rolls, of (pooled colour − approved colour). It is fitted after the networks and
subtracted at inference. Both the scaling and the bias are fitted on the training
rolls only, so the held-out roll never leaks in.

**Inference** (`film_base_nn.FilmBaseModel`, numpy): the same cells, two matrix
products per member, the same pooling. The trainer scores with this numpy model,
so held-out numbers are production numbers (verified: production == cached cells
to 0.0 D on all 8 rolls).

## How it got there (prototype, leave-one-roll-out over the 8 rolls)

| step | wrong rolls | median | max |
|---|---|---|---|
| analytical | 1 | 0.0045 | 0.198 |
| linear scorer, cells anchored at the roll's brightest pixels | 7 | 0.40 | 1.00 |
| (the anchor sat on backlight leaks: on 2510-11-1 the base fell outside the window; elsewhere the leak won) | | | |
| anchor = top 1%, no upper cut; + absolute chroma / neutral-ness | | | |
| … linear | 7 | 0.044 | 0.28 |
| … hidden 16 | 2 | 0.015 | 0.115 |
| + mode-seeking pool (radius 0.02) | 0 | 0.010 | 0.019 |
| + bias, radius 0.01 (the default) | **0** | **0.0039** | **0.0095** |

A linear scorer can't express "bright AND orange". The softmax-weighted MEAN mixed
the base with denser scene and leak mass. Mode-seeking fixed that: half the mass
sat on true-base cells, the rest spread far away.

Sweep (3 seeds, mode pooling, 8 folds), wrong / median / max D:

| | radius 0.01 | 0.015 | 0.02 | 0.03 |
|---|---|---|---|---|
| hidden 8, no bias | 0 / .0115 / .018 | 0 / .0105 / .019 | 1 / .0094 / .023 | 1 / .0104 / .020 |
| hidden 8, bias | 1 / .0077 / .021 | 0 / .0069 / .013 | 0 / .0087 / .015 | 0 / .0110 / .017 |
| **hidden 16**, no bias | 0 / .0102 / .017 | 0 / .0099 / .020 | 0 / .0101 / .019 | 1 / .0099 / .021 |
| **hidden 16, bias** | **0 / .0039 / .0095** | 0 / .0057 / .012 | 0 / .0074 / .014 | 0 / .0092 / .015 |
| hidden 32, no bias | 1 / .0099 / .042 | 1 / .0095 / .041 | 1 / .0096 / .032 | 1 / .0085 / .027 |
| hidden 32, bias | 1 / .0033 / .032 | 1 / .0049 / .033 | 1 / .0054 / .023 | 0 / .0075 / .018 |

Hidden 16 + bias is right on every roll at every radius, so the choice isn't a
lucky cell. Hidden 32 starts to memorize (2512-2601-1 goes wrong).

## Results (session `2026-12-01_020118_film_base_nn_01`, 5 members, leave-one-roll-out)

| roll | approved base | analytical | NN (held out) |
|---|---|---|---|
| 2506-1 | stored DSC_0002 | 0.0042 | 0.0036 |
| 2510-11-1 | stored DSC_0040 | 0.0024 | 0.0089 |
| 2511-12-1 | stored DSC_0002 | 0.0063 | 0.0046 |
| 2512-2601-1 | stored DSC_0001 | 0.0042 | 0.0033 |
| 2305-1 | stored DSC_0001 | 0.0023 | 0.0030 |
| 2404-06-1 | stored DSC_0001 | 0.0048 | 0.0036 |
| 2406-07-1 | override DSC_0001 | 0.0106 | 0.0072 |
| 2410-1 | override DSC_0001 | **0.1976 ✗** | **0.0092** |

Wrong rolls 1 → 0, median 0.0045 → 0.0041 D, max 0.198 → 0.009 D: **ADOPT**.
Even where the target is the analytical's own pick, the NN is within 0.009 D. On
2410-1 the base rect it draws is the strip the user marked: x 41.4%, 1.5% wide,
full height.

The final model (all 8 rolls), in-sample: every roll within 0.0084 D
(2410-1: 0.0014). Bias (log10 R, G, B) is +0.0076 / +0.0048 / +0.0098: the
pooled cluster sits slightly brighter than the approved patch's median.

The recorded analytical baseline on the same 8 rolls is
`2026-12-01_020856_film_base_04` (wrong 1/8, 2410-1 0.198 D).

## Integration

- **`tuning.FILM_BASE_NN_MODEL`** (film_base group `nn`, str, default ""): a model
  name under `presets/stages/film_base/<name>/`, a model / session path, or a
  session name.
- **`process_roll_prefix`:**
  - Stage A also computes each frame's `frame_pixels` when the model is set (no
    second decode).
  - After `choose_global_base` (and the B&W decision), `_nn_film_base` predicts
    and REPLACES the winner (stem / rgb / factor / rect). The analytical winner
    is kept in `prep["base_nn"]["analytical"]` → `roll["base_nn"]` →
    `film_base.nn` in the session JSON.
  - The winner stem is the frame carrying most of the pooled weight. The rect is
    the largest rectangle (`_largest_mask_rect`) of that frame's pixels within
    0.02 D of the predicted colour. Later GT sessions re-measure "the approved
    base" over this rect.
  - **Non-film reference frames on a colour roll (2026-12-26, roll 2103-1):** a
    blank lightfield / light-box shot through the empty scanner has no orange
    film mask, so it is not a film frame and cannot be the film base.
    `frame_rg` = a frame's own median log10(R/G) (+0.3…+0.6 on every colour
    negative frame, ~0 on the neutral reference shot); `non_film_frame_mask`
    skips frames below `BW_RG_MAX` on colour rolls only (never on B&W, never all
    frames). The cells are rebuilt over the film frames only, and the skipped
    stems are recorded in `film_base.nn.ignored_frames`. The Rust pipeline +
    `--film-base-predict` mirror it; `film_base_nn_dataset` VERSION 5 filters the
    same way.
- **Fallbacks:**
  - B&W rolls skip the model (`skipped`).
  - A model error keeps the analytical base (`error`, plus a warning).
  - A user override still wins; `auto_base` = the NN's base.
  - `main()` stops when the preset's model can't load.
- **Debug UI:** "film base: NN model X (analytical was STEM, Δ D)" in the frame
  info, and "(NN)" on the global-base badge.
- **Stage digest rule** (`schema.stage_digest`): an unset optional setting (a str
  field at its "" default) is left out of the digest. Adding
  `FILM_BASE_NN_MODEL` then kept the film_base digests that `nn_crop_30Nov2026` /
  `nn_direct_30Nov2026` recorded as their upstream, so no false "different
  upstream" warning. A set model name changes the digest.
- **Dataset caches:** `crop_nn_dataset` / `nn_direct_dataset` also hash the film
  base model's files, so a retrain under the same name rebuilds them.
- Guarded by `tests/test_film_base_nn.py`:
  - numpy == torch;
  - 2× resolution invariance;
  - cell separability (base vs neutral leak);
  - model I/O + guards;
  - process_roll parity, provenance, override, fallbacks and B&W;
  - the schema field + digest rule;
  - kind-aware discovery;
  - an end-to-end synthetic session + manager adopt.

## Downstream: NN crop + direct NN inversion retrained on it

The crop and the inversion read the film base:
- the crop classifies rebate / leak lines against Dmin;
- the inversion's densities are measured above Dmin.

So both were retrained on the NN base. On the 4 crop/inversion ground-truth rolls
the NN base is 0.003–0.011 D from the old analytical base, so little was expected
to change, and little did. Its benefit is the rolls the analytical search gets
wrong, which no crop/inversion fixture has yet.

**NN crop** (session `2026-12-01_023418_crop_nn_02`):
- base preset `default_nn_base_and_better_crop` (vignette default · film_base
  nn_base_01Dec2026 · crop better_crop · inversion calib_on_two);
- same regime as `crop_nn_01`;
- held out, objective = over-trim + 5 × under-trim.

| roll | analytical | NN | old base: analytical / NN (crop_nn_01) |
|---|---|---|---|
| 2506-1 | 0.6339 | 0.5000 | 0.6072 / 0.4884 |
| 2510-11-1 | 0.5508 | 0.3752 | 0.4978 / 0.3950 |
| 2511-12-1 | 0.4524 | 0.3097 | 0.5064 / 0.3170 |
| 2512-2601-1 | 0.5321 | 0.3104 | 0.5363 / 0.2970 |
| total | 2.1692 | **1.4953** | 2.1477 / 1.4974 |

ADOPT (4/4, −31%); violations 38 → 26 (old: 25). Level with the old model.
Adopted as `presets/stages/crop/nn_crop_01Dec2026` (analytical constants =
better_crop).

**Direct NN inversion** (session `2026-12-01_024149_inversion_nn_direct_02`):
- base preset `default_nn_base_nn_crop_and_inversion` (film_base
  nn_base_01Dec2026 · crop nn_crop_01Dec2026 · inversion calib_on_two);
- same regime as `inversion_nn_direct_01`;
- held out, median histogram EMD.

| roll | analytical | NN | old upstream: analytical / NN (inversion_nn_direct_01) |
|---|---|---|---|
| 2506-1 | 0.0300 | 0.0344 | 0.0304 / 0.0363 |
| 2510-11-1 | 0.0519 | 0.0386 | 0.0511 / 0.0384 |
| 2511-12-1 | 0.0475 | 0.0352 | 0.0490 / 0.0345 |
| 2512-2601-1 | 0.0606 | 0.0520 | 0.0609 / 0.0516 |
| all 150 frames | 0.0478 | **0.0384** | 0.0488 / 0.0376 |

ADOPT (3/4, 0 clip). The +0.0008 vs the old model is inside the seed noise
measured in spec 09 (one seed moved a roll 0.044 → 0.053). Adopted as
`presets/stages/inversion/nn_direct_01Dec2026`.

## Production (2026-12-01)

New preset **`default_nn_base_nn_crop_and_nn_direct_inversion`** = vignette
`default` · film_base `nn_base_01Dec2026` · crop `nn_crop_01Dec2026` · inversion
`nn_direct_01Dec2026`. No upstream warnings. Verified end to end:
- the real CLI with `--preset` loads the three models and analyzes;
- even from 4 frames of roll 2410-1 the NN base lands on the user's DSC_0001
  strip (1.3588 / 0.7761 / 0.4532 vs the hand-set 1.3572 / 0.7743 / 0.4530).

`presets/active.txt` was first left on `default_nn_crop_and_nn_direct_inversion`;
the user switched darktable to `default_nn_base_nn_crop_and_nn_direct_inversion`
on 2026-12-01.

Intermediate presets (training bases, kept for provenance):
- `default_nn_base_and_better_crop` (the NN crop's base);
- `default_nn_base_nn_crop_and_inversion` (the direct inversion's base).

On the three unmarked night rolls (no ground truth) the NN base and the analytical
base pick the same frame, 0.007–0.015 D apart:
- 2410-2503-1: DSC_0010's rebate;
- 2407-08-1: DSC_0003;
- 2404-1: DSC_0001.

So the NN doesn't override a search that already works.

**As rolls accrue:** set / approve the base in the debug UI and save the session.
- A fully marked roll goes under `fixtures/rolls/`.
- A base-only roll is saved with only "I reviewed the film base" ticked (it goes
  to `fixtures/rolls/` like every roll; only the film-base kinds use it).

Then re-run `film_base_nn_cv`. After adopting a new film base model, retrain
`crop_nn_cv` and `inversion_nn_direct_cv` on it (their `*_nn_base` configs show
how).

## B&W rolls in the check, and in training (2026-12-12)

The user asked how a B&W roll's base is chosen. The model runs on B&W rolls in
its B&W mode (one correction on every channel), but until now the trainer
dropped them: not trained on, NOT SCORED. No verdict had ever looked at the B&W
mode, and the four hand-set B&W bases taught the model nothing.

- **Scored (always):** every B&W roll with an approved base is scored in B&W mode
  and counts in the verdict; the report splits colour / B&W. Dataset version 4
  builds their cells (production's input).
- **Trained (knob `train_bw`, default 0):** 1 = the B&W rolls train the network
  too; B&W mode then gets its own one-value correction (`bias_bw`), and the
  colour bias stays the colour rolls'. 2 (the user's follow-up) = a SEPARATE
  B&W network trained on the B&W rolls only and run only on B&W rolls, kept in
  the same model (meta `bw_net`); the colour network is the one of 0.

Held out on the 13 GT rolls (worst-channel D; right within 0.02):

| roll | `train_bw` 0 (= today's model) | `train_bw` 1 (mixed) | `train_bw` 2 (separate) |
|---|---|---|---|
| 1905-1 (B&W) | 0.0022 | 0.0021 | **0.0880** ✗ |
| 2112-2201-1 (B&W) | 0.0000 | 0.0039 | 0.0029 |
| 2209-3 (B&W) | 0.0158 | **0.2604** ✗ | **0.5618** ✗ |
| 2306-07-1 (B&W) | 0.0149 | 0.0245 ✗ | 0.0136 |
| 2308-10-1 (B&W) | 0.0087 | 0.0093 | 0.0084 |
| colour median (8 rolls) | 0.0042 | 0.0078 | 0.0042 (identical to 0) |
| colour wrong | 1 (2510-11-1, 0.0244) | 1 (0.0221) | 1 (0.0244) |

`train_bw` 2 = session `2026-12-12_084613_film_base_nn_13` (DO NOT ADOPT, wrong
1 → 3): 2209-3's pick is 0.56 D brighter than the base (light past the film),
1905-1's 0.09 D denser. Four B&W rolls per fold are too few to learn leaks vs
base, while the colour-trained network (8 rolls) transfers to B&W well.

Sessions `2026-12-12_081438_film_base_nn_11` (0; its colour numbers equal
`film_base_nn_10`'s exactly) and `2026-12-12_082206_film_base_nn_12` (1: DO NOT
ADOPT, wrong 1 → 3). With B&W training, 2209-3's pick is 0.25 D BRIGHTER than
the base, i.e. light past the film. The colour network rejects bright NEUTRAL
patches (backlight leaks; a colour base is orange), and on B&W film the base
is neutral too, so B&W training blunts that signal for both film types (colour
2305-1 0.0012 → 0.0173). `train_bw` stays 0; nothing adopted.
