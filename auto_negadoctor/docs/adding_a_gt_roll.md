# Adding a ground-truth roll and retraining on it

Three things, and only the first is manual:

1. **Mark the roll** in the debug UI: fix only what is wrong — base, crops, look.
   Whatever you leave untouched counts as correct.
2. **Ground truth → Save as ground-truth roll…** in the same window: the files go
   where the calibrations read them.
3. **Calibration manager → Configs → `retrain_chain` → Enqueue ▶**: vignette (only if needed) → NN
   film base → NN crop → direct NN inversion, each step trained on the previous
   step's result, then the NN orientation (independent of the others), each
   adopted when it wins. A few hours, unattended.

Then switch darktable to the new preset: set the config's `activate` to yes, or
edit `presets/active.txt`.

**Why this order.** Each stage works on what the stages before it produced:

- the film base is read from vignette-corrected frames;
- the crop finds the picture's edges by comparing pixels with the film base;
- the inversion reads the negative inside the crop, relative to the film base.

A model sees the inputs its upstream stages give it. Change an upstream stage
and the model gets inputs it was never trained on, so retrain every stage after
the one you changed.

The vignette is the exception: it is estimated per roll, from that roll's own
frames, at run time. Its calibration only tunes the estimator so it never gives
up on a roll. So it is checked, and re-fitted only when the new roll fails.

**Nothing analytical is left to retrain:** the analytical film base and crop
were deleted on 2026-12-04, the analytical inversion on 2026-12-05. The ADOPT
verdicts compare against the base preset's own (adopted) models. On a roll a
model was trained on, that is its held-out score recorded in its training
session, as long as the roll's ground truth is unchanged since. On a roll you
re-saved, the old model's fold model for that roll (trained without it, kept by
its session) is scored on your new ground truth (§ in the report); without fold
models (sessions before 2026-12-10 that were not rebuilt with method `refold`)
the live score stands (‡).

---

## 1. Mark the roll in darktable

**Untouched = correct.** Review every frame, and fix only what is wrong. For
whatever you say you reviewed when saving (step 2), a frame you didn't touch
counts as right exactly as the UI showed it: its auto crop, its auto look, the
roll's film base.

1. In lighttable, select every frame of the new roll.
2. Run **AutoNegadoctor**. The debug UI opens with the active preset's result.
3. Review in this order. Each later item is computed from the earlier ones, and
   the UI re-analyzes as you go.
   1. **Film base.** Check the gold GLOBAL box and the `film base:` info line.
      If the base is wrong: go to a frame where the true base is visible (a
      divider strip, the rebate) and press `1`. Drag a rectangle around the true
      base, then choose **Adjust → Set global film base from this frame**. The
      whole roll is re-analyzed on that base.
   2. **Crops.** Where a crop is wrong, press `8` and drag a rectangle around
      the true picture content, or drag single edges.
   3. **Look.** Where a frame looks wrong, use the wb wheels and the print
      parameters (`4`–`7`).
   4. **Orientation** (optional, any time). Where a frame isn't upright, turn
      it with **Ctrl+]** (90° clockwise) or **Ctrl+[** (counter-clockwise);
      **Adjust → Orientation** also has 180° and *Back to darktable's
      orientation*. It only turns the view, so crops and patches stay put. On
      apply, darktable gets the turn as well. No model learns it yet: the
      marking is kept for a future one.

**Marking everything in one session is fine.** The chain still trains the stages
in pipeline order, because each marking is stored as a target that doesn't
depend on which models produced the starting point:

| marking | stored as | what a training step compares it with |
|---|---|---|
| vignette | nothing (no marking) | — |
| film base | a location: your override patch, or the base shown | re-measured on the frames as corrected by the vignette of that step |
| crop | the true content rectangle (fractions of the frame): yours, or the auto crop shown | the crop predicted from that step's vignette + film base |
| look | the picture you approved: your final settings (or the auto ones shown), incl. the base on screen | the picture rendered from that step's vignette + film base + crop |

Each trainer takes its inputs from the preset the previous chain step produced,
and its target from your markings. The only ordering that matters is while
marking: fix the film base before tuning the look. A base override re-analyzes
the roll, so look edits made before it would need redoing.

If the vignette is re-fitted, the look target is rendered on the newly corrected
frames. It then differs slightly from what you saw, in the corners only.

You can split the work over two darktable runs, for example crops one evening
and the look another. Do step 2 at the end of each run: each save adds its own
session folder to the roll.

## 2. Save it as a ground-truth roll

In the same debug UI window, choose **Ground truth → Save as ground-truth roll…**
(the menu only appears in a window opened by the AutoNegadoctor action). The
dialog asks for:

- **roll id**: pre-filled from the folder your raws sit in, e.g. `2603-1`;
- **session folder**: `gt_<date>_<time>`;
- **I reviewed the film base / crops / look**: all ticked by default. For each
  ticked kind, an untouched frame counts as correct as shown. Untick what you
  didn't look at, e.g. the look on a crops-only evening.
- **orientation (every frame upright)**: NOT ticked by default. Tick it only
  when every frame is shown upright: an untouched frame then counts as upright
  as shown (darktable's orientation, or the model's suggestion, or the
  export's).

  The ticks also decide which calibrations use the roll: film base → the film
  base ones, crops → the crop ones, look → the inversion ones, orientation →
  the orientation one (`orientation_nn`). The vignette check uses every
  roll. Every roll goes to `tests/fixtures/rolls/<roll>/`.

It then:

- **hard-links** the TIFF exports into the roll folder. They are stored on disk
  only once, and they survive deleting the darktable temp folder. darktable never
  rewrites an export: a fresh export goes to a new temp folder.
- merges `exif_params.txt` and `source_paths.txt` into the roll folder;
- **copies** every frame's `*_debug_nega.json` (the settings shown) and
  `*_annotations.json` (your edits; an empty one for an untouched frame) into
  the session folder, plus `gt_session.json`, which records what you reviewed.
  The UI keeps rewriting its own copies, so later edits don't leak into the
  ground truth.
- shows what the calibrations will get from the roll, and flags (`!`) the
  frames that fall out and why. A full roll should show:
  - crop ground truth N/N (it says how many are "approved as shown");
  - look ground truth N/N;
  - a film base (`override` or `approved_auto`);
  - no `!` lines.

It refuses rather than overwrites:
- a session folder that already exists;
- a TIFF of the same name but a different picture: a re-export at another width,
  or after mirroring, rotating or cropping the raw in darktable. A re-export
  whose pixels are identical passes. Until 2026-12-08 only the file SIZE was
  compared. A mirrored re-export of 2410-1 kept its size, so the old TIFFs
  stayed, and the markings sat on a mirrored image. If you changed the raw on
  purpose, move the roll's old TIFFs out first. Its older sessions were marked
  on them, so they no longer match.
- missing EXIF;
- missing settings files.

A second pass, for example the look after the crops, reuses the TIFFs already
there. A saved session's verdict covers every frame for what it reviewed: when
two sessions judge the same thing, the folder whose name sorts last wins. The
dated default names keep that chronological. A crops-only pass therefore
replaces the earlier crops, edited or not, but leaves the look and film base of
the earlier session alone.

Every ground-truth roll is in this format since 2026-12-01: the eight older
ones were converted, see below. A session folder without `gt_session.json`
still keeps the old meaning: only explicit edits count, plus the base a look
was tuned on.

Close the window as usual afterwards. Apply back to darktable as you like; the
temp folder can now be deleted.

**Without the UI**, for a temp folder you kept:

```
uv run python auto_negadoctor/tests/add_gt_roll.py "%TEMP%\darktable_autonegadoctor_<n>" [--roll 2603-1] [--reviewed film_base,crop,look[,orientation]]
```

To check every ground-truth roll at any time:

```
uv run python auto_negadoctor/tests/check_gt_rolls.py [roll_id]
```

## 3. Retrain the chain

The chain is a calibration kind of its own, `retrain_chain`. Open the
calibration manager (darktable action **AutoNegadoctor_Calibration**). In the
**Configs** tab, its group **▶ retrain_chain** sits above the stages and holds
the config `retrain_chain`. Select it, adjust it, and click **Enqueue ▶**. Save
a variant with **Save As…** like any config.

- **method**: `run`, or `plan`, which only prints the base, the tag and every
  name it would write.
- **base preset** (the dropdown): the preset the chain starts from. Empty means
  darktable's active preset.
- **tag**: empty means today's date, e.g. `02Dec2026`, with `b`, `c`, … when
  taken.
- **start_at / stop_after**: the first and last step; all of them by default.
- **activate**: yes switches `presets/active.txt` to the final preset, when it
  is consistent.
- **adopt_all**: yes adopts every retrained step even when its held-out verdict
  loses (the report still shows each verdict, and marks such a step "verdict
  lost, ADOPTED anyway"), and the inversion's B&W prior is the one fitted now,
  never the old model's. Use it to retrain from scratch. No (the default) adopts
  only the winners.
- **vignette_config / film_base_config / crop_config / crop_bw_config /
  inversion_config / orientation_config**: which
  config each step runs. Each dropdown offers that kind's configs; **Open ▸**
  beside it loads the chosen config into the editor, asking first if you have
  unsaved edits. The chain sets each step's base preset itself.

It runs as one queue job with its live output, and needs `uv sync --group nn`
(PyTorch for training). From a terminal:

```
uv run python auto_negadoctor/tests/run_calibration.py --config auto_negadoctor/tests/calibrations/configs/retrain_chain.json [--method plan]
```

### What it does

| step | session (config) | wins when | adopted as |
|---|---|---|---|
| 1. vignette | `vignette_default`, method `none` | no roll rejected → **no re-fit**, the vignette stays | — |
| | otherwise `vignette_default` re-fitted | then 0 rolls rejected | `vignette_<tag>` |
| 2. film base | `film_base_nn_cv` (every roll whose film base was reviewed, incl. the film-base-only ones) | no roll newly wrong (> 0.02 D) and fewer wrong than the baseline (or as few, no larger error) | `nn_base_<tag>` |
| 3. crop | `crop_nn_cv_nn_base` | lower held-out total than the baseline **and** better on ¾ of the rolls | `nn_crop_<tag>` |
| 4. B&W crop | `crop_nn_cv_nn_base_mono` — skipped when no roll is black & white with reviewed crops | judged on the B&W rolls: lower total than the baseline and better on ¾ of them | `nn_crop_bw_<tag>` (the B&W rolls' `CROP_NN_MODEL_BW`) |
| 5. inversion | `inversion_nn_direct_cv_nn_base` (also fits the B&W look on the B&W rolls) | better than the baseline on ¾ of the rolls and no new clipping frames (the B&W look has its own ¾ verdict on the B&W rolls: when it loses, the new model gets the base model's B&W look, so B&W rolls keep theirs) | `nn_direct_<tag>` |
| 6. orientation | `orientation_nn_cv` (every roll whose orientation was reviewed) — independent of the steps before: it learns from the approved pictures | fewer frames wrong held out than the baseline (a tie keeps the base model) | `nn_orient_<tag>` |

The **baseline** of every step is what the base preset does now: its model where
it names one, so a retrain must beat the adopted model. On a roll that model was
trained on, its live score would be in-sample, which a held-out retrain almost
never beats. So there the baseline is the model's own held-out result for the
roll, recorded in the session it was trained in (marked † in the reports, with
the live number beside it). Rolls it never saw, like a new roll, are scored
live. Since 2026-12-05; before that the chain stopped at almost every step
after an upstream change. A roll whose ground truth you changed since gets the
model's fold model for it scored on the new ground truth (§, since 2026-12-10).

Every step:
- is an ordinary recorded session in `tests/calibrations/`, listed in the Results
  tab like any other;
- runs on the preset the step before produced;
- when it wins, is adopted exactly like **Results → Adopt as stage preset…**: the
  stage preset plus its model folder, and a preset with that stage swapped in —
  `chain_<tag>_1_vignette`, `chain_<tag>_2_film_base`, `chain_<tag>_3_crop`,
  `chain_<tag>_4_crop_bw`, `chain_<tag>_5_inversion`.

The result of step 6 is **`chain_<tag>`**. A chain you stop after the inversion
still ends in `chain_<tag>`, with the base preset's orientation model.

**When a step doesn't win**, the chain keeps the stage the base preset already
has, but only if nothing upstream of it changed in this run. If something
upstream did change, keeping the stage would mean running it on inputs it never
saw, so the chain **stops** and darktable stays unchanged. Example: the vignette
was re-fitted, then the film base loses, so the old film base model can't stay.

The chain never overwrites an existing preset or model; it stops with an error
instead. It switches `active.txt` only when asked, and only when `chain_<tag>`
has no upstream warnings, i.e. every stage sits on what it was trained on.

**Results.**
- **Summary:** the chain records a session of its own,
  `tests/calibrations/<date>_retrain_chain_NN/`. It shows in the **Results** tab
  under the ▶ retrain_chain group; double-clicking the finished job jumps there.
  Its report has one row per step: config, base, session links, the verdict line
  and what was done. `chain.log` holds the full output, and
  `INDEX_retrain_chain.md` gets a row.
- **Final preset:** `chain_<tag>` appears in the manager's Presets tab and the
  debug UI's preset dropdown. To compare old and new, run AutoNegadoctor on any
  roll and switch between the two.
- **Resume after a stop or error:** the report says how. Set start_at to the
  step that stopped, the base preset to the last preset made, and keep the same
  tag.

**Did the new roll help?** Each verdict compares the retrained model, held out
roll by roll, with the model darktable runs now (the base preset's), on the
same frames. A win therefore means it does better than what you use today. To
see whether the new roll also helped the OLD rolls, compare their held-out
numbers with the previous session of the same kind
(`tests/calibrations/INDEX_<kind>.md` → `report.md`). In both, each roll is
scored by a model that never saw it.

**When a step loses, look before you override.** Find what decided the verdict
in the session's `report.md` fold table and `results.json` per-frame records.
On 2026-12-05 the losses were:
- one frame (the crop: the last frame of a strip, where the film ends);
- a borderline roll (the film base: 0.0206 D against a 0.02 D tolerance);
- stale baselines (the inversion: a roll's ground truth was re-saved after the
  old model was trained).

To check the last one, re-run the base model's own training config on its own
base preset: same code, same ground truth.

**The disk.** A full drive kills the run mid-step ("No space left on device").
Each retrain writes new caches (~50 MB per roll for the crop, ~300 MB for the
inversion) into `tests/nn_cache/`, which keeps the caches of older presets too.

**Budget** (chain 06Dec2026: 12 rolls, 7 colour + 4 B&W with crop and look ground
truth): **about 4.5 hours** in all.

| step | time |
|---|---|
| vignette check | ~5 min |
| NN film base | ~5 min |
| NN crop (colour: 7 folds × ~8.5 min) | ~75 min |
| NN crop for B&W rolls (the mono model holds out every crop roll: 11 folds × ~13.5 min) | ~2 h 50 min |
| direct NN inversion | ~15 min |
| NN orientation (CPU) | ~1.5 min (+ ~10 min the first time a roll's frames go through the backbone) |

Each new crop roll adds a fold to both crop steps, and every fold trains on more
frames.

`tests/nn_cache/` holds the training caches, per roll for each base preset trained
on: about 0.3 GB for the inversion, 55 MB for the crop and 10 MB for the film base.
It never drops the caches of older presets. Delete those you no longer train
on; they're rebuilt when needed.

---

## By hand (what the chain automates)

Same steps in the calibration manager:
1. In the Configs tab, pick the config from the table above and set its base
   preset (the dropdown).
2. Click **Enqueue ▶**.
3. Read the verdict in the Results tab.
4. Click **Adopt as stage preset…** and answer **Yes** to "Also create a preset
   that uses it". That preset is the next step's base.

For the vignette, run with method **none** first and re-fit only when a roll is
rejected. Finally, write the last preset into `presets/active.txt`.

Manual file placement, equivalent to step 2:

| from the darktable temp folder | to |
|---|---|
| `*.tif`, `exif_params.txt`, `source_paths.txt` | `auto_negadoctor/tests/fixtures/rolls/<roll_id>/` |
| `*_annotations.json`, `*_debug_nega.json` | `…/<roll_id>/<session name>/` |

If you copy by hand between two darktable runs on the same frames, copy the first
run's files out before starting the second. A re-run may reuse the temp folder
and replace its annotation files.

## Converting the older rolls to the new format

**Done on 2026-12-01 for all eight rolls.** Each now holds a single
`gt_0_converted_2026-12-01/` session:
- the four full rolls: film base, crops and look reviewed;
- the night rolls: film base reviewed.

The ground truth was verified identical before the old folders were removed:
`correct-crops/` + `correct-inversion/`, and `darktable-session/` on the night
rolls. They're in git history, and all of them are also in
`C:\tmp\gt_legacy_backup_2026-12-01.zip`.

For any other roll you still have in the old layout:

1. **Check:** run `uv run python auto_negadoctor/tests/convert_legacy_gt.py`.
   It's a dry run: for every roll it builds the converted session in a temp copy
   and checks that it gives exactly the same ground truth, both alone and next to
   the old folders. That covers crops, look, the settings each look renders
   from, and the film base.
2. **Convert:** run it again with `--write`. Each roll gets
   `gt_0_converted_<date>/`, holding every frame's merged edits, the settings its
   look was tuned on, and `gt_session.json`. A kind is declared reviewed only
   where every frame already has explicit ground truth: film base, crops and
   look on the four full rolls; film base only on the night rolls. So nothing
   new gets approved.
3. **Delete the old folders** once you're happy, e.g.
   `git rm -r <roll>/correct-crops <roll>/correct-inversion`. Until then they're
   harmless: the converted session sorts after them and wins.

Afterwards:
- The next training run rebuilds its caches for these rolls, because the file
  layout changed. Results are identical.
- Crop training stops counting the 6 frames cropped in both folders (on 2506-1
  and 2511-12-1) twice.

**Reviewing a saved roll again:**
1. In the calibration manager's **Ground truth** tab, select the roll. It shows
   what the roll is ground truth for and which calibrations use it.
2. Click **Open in debug UI ▸**, or double-click the roll. This opens the
   roll's newest session; the session dropdown picks an older one.
3. Fix what's wrong. A saved session never changes: the window edits a copy of
   it in the temp folder (the title says "read-only"). To keep your changes,
   use **Ground truth → Save as new ground-truth session…** (below). If you close
   with unsaved changes, the window asks: **Save as new session…**, **Discard
   edits** or **Cancel**. Looking around without changing anything closes
   without a question. Nothing is applied to darktable. When you close the
   debug UI, the tab refreshes.

Why read-only: calibrations were run on the session as it is. Until 2026-12-09
the window saved every edit straight into it, so just opening a roll, trying
something and closing changed that ground truth, and the recorded results of
those calibrations no longer matched it.

If the window crashes, the next open of that session offers its unsaved edits
back (**Yes** recovers them into the window, still unsaved; **No** discards
them).

Without the manager, the same thing from a terminal:
`uv run python auto_negadoctor/debug_ui.py <roll>/<session>`.

**A saved session keeps the picture you approved.** Every frame's film base, crop
and look are stored in the session, including the values you never touched.
Switching the preset doesn't change the picture:
- The new preset's values go in the **auto** column, and **X** shows its look.
- Every approved value that differs from the new auto value becomes **your
  override**: the film base becomes your global film base, crops become your
  crop, and print params and both wheels become your overrides. Reset an
  override to take the preset's value; where your crop differs from the
  preset's, that is what the preset suggests for your crop.
- An override the new auto value already equals is dropped.
- Two things have no override and are kept from the approved frames: the
  vignette, and a B&W frame's own neutralization.
- **Setting or clearing the film base** keeps your crops as approved. The look
  follows the new base, as it does anywhere else; retune what then looks off.
- The **B&W / colour** switch is refused: the film type is part of what you
  approved.
- In a session that reviewed only part (for example the film base), only that
  part is kept. The preset fills in the rest, computed on the approved film base.

Until 2026-12-08, a preset switch re-saved every frame's stored settings under
that preset. Every value you hadn't edited, the film base and uncorrected crops
included, became the new preset's output, and the approved picture changed.
Checked on copies of real sessions (2506-1, a legacy converted 2506-1, 2410-1, and
B&W 2209-3): after a switch, every frame's params, crop and vignette are the same
as before, also after reopening. The film-base ground truth is unchanged.

**Calibration trains on exactly what you saw.** Every save writes, into each
frame's annotation file, a record (`shown`) of the picture on screen: every
negadoctor value, the crop, the vignette and the roll's film base. The
calibrations take their ground truth from that record. Before 2026-12-08 they
rebuilt the look from the stored settings plus your overrides, which missed
what a corrected crop does on screen: it re-runs the inversion model inside your
crop, and black / exposure / wb move even where you set no override. On roll
2209-3 that put one frame 19 levels off the picture you approved. The record was
added to the latest session of all 12 rolls (values unchanged, crops and film
bases identical). The vignette correction is always ON in the record, whatever
**N** shows, because darktable applies it. The film base is trained to the
colour the screen used too, not re-measured on the pixels (unless the vignette
has been re-fitted since).

After a preset switch, a frame the window can't rebuild exactly under the new
preset (the message names them) keeps its saved record until you edit it, so
a save never records a picture you didn't approve.

**Starting a frame's look over:** **Adjust → Reset look on this frame** (or **on
ALL frames…**, which asks first) removes every print-param and wheel edit, as
**C** on each would, so the preset's look shows. Your crop, film base and notes
stay. **Z** brings a frame's look back.

Old models can be deleted. Calibration only reads the record. The debug UI
re-runs a session's inversion model inside your corrected crops, so when you
open a session whose model is gone, it moves the session onto darktable's active
preset by itself. That works like a preset switch: the picture stays exactly as
recorded and your approved values become overrides. It happens in the window's
copy only and counts as no change of yours: closing asks nothing, the next open
moves it again, and **Save as new** keeps it moved. Only a frame without a
record still needs its model. Every frame
of the latest sessions has one, and `tests/check_gt_rolls.py` lists any that don't.

**Saving a new session** (the only way to keep edits; the old one stays), e.g.
to rework a roll's look:
1. Open the roll from the **Ground truth** tab as above.
2. Review the frames and fix what's wrong. Everything you don't touch stays
   as the opened session approved it.
3. **Ground truth → Save as new ground-truth session…**: name and "I reviewed"
   ticks as in step 2, pre-ticked like the session you opened.

The old session is never written. The window then shows the new session, which
is read-only too: later edits need another **Save as new**. The new session's
name sorts last, so it's the roll's ground truth now. Run `retrain_chain`
afterwards.

From inside darktable, **AutoNegadoctor_Apply_From_Folder** opens a session too.
It needs at least one image selected. On close its "apply annotations back to
darktable" is ticked by default, which writes the window's picture into the
selected images, matched only by file name. Untick it if you only reviewed. The
same read-only rule holds: your edits reach darktable, but the session keeps
them only through **Save as new**.

## Variants

- **Film base only**: you checked the base but not crops or the look. Save with
  only "I reviewed the film base" ticked. Only step 2 learns from it, but still run the whole
  chain: crop and inversion must be retrained on a new film base model.
- **B&W roll**: it goes through the same chain. The film base model, trained
  on colour rolls only, runs on it in its B&W mode. The crop step `crop_bw`
  retrains the mono crop model with it, and the inversion step refits the
  model's B&W prior. Both are judged held out, so they need at least 2 B&W
  rolls.
- **Several new rolls**: save them all, then run the chain once.

## Afterwards

Commit:
- the roll's JSON files plus `exif_params.txt` and `source_paths.txt` (the TIFFs
  are git-ignored);
- the new presets and `presets/stages/*/<name>.json` with their model folders;
- the sessions under `tests/calibrations/` (the chain's own included);
- `active.txt`.

Keep the intermediate `chain_<tag>_<n>_*` presets: the sessions record them as
their base. After a fresh checkout, get the TIFFs back as described in
`tests/fixtures/rolls/README.md`.
