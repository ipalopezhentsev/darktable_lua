# fixtures/rolls — per-roll dust ground truth (auto_retouch)

Same layout as `auto_negadoctor/tests/fixtures/rolls/`, through the SHARED
`common/gt_store.py` (`retouch_gt.STORE`). Each ground-truth roll has ONE folder
here, named by its roll id:

```
fixtures/rolls/<roll_id>/
    DSC_0001.jpg ... DSC_00NN.jpg     (gitignored) the JPEG exports, hard-linked
    transform_params.txt              (tracked)    flip / crop / ashift per frame
    source_paths.txt                  (tracked)    stem|raw path per frame
    gt_<date>_<time>/                              one folder per saved session
        DSC_0001_debug_spots.json     (tracked)    the detections the frame showed
        DSC_0001_annotations.json     (tracked)    your marking + its `shown` record
        ...
        gt_session.json               (tracked)    reviewed: ["dust"], saved, from
```

## The ground truth = the healed picture you approved

- **Untouched = approved.** Every frame of a saved session is ground truth: one
  you didn't touch counts as correct exactly as the window showed it.
- **What the screen showed** is recorded in each marking as `shown`: the brushes
  darktable gets on apply (detections − false positives, with your radius /
  source / path edits, + the dust and threads you added), normalized (positions
  as frame fractions, radii as fractions of the short side).
- **Scored by the healed picture** (`retouch_gt.score_frame`): a calibration
  trial's detections and the ground truth are both healed with darktable's heal
  (`heal_render.py`, checked against darktable-cli) and compared — dust LEFT
  where you healed, detail LOST where the trial healed differently or where you
  didn't heal. Two brush sets that heal a speck to the same clean sky are equally
  right.
- A roll's NEWEST session that reviewed the dust is its ground truth.

## Adding a ground-truth roll

1. Run **AutoRetouch** on the roll in darktable; the debug UI opens and detects.
2. Review every frame: mark false positives, add missed dust / threads, fix
   sources and sizes. What the window shows is what you approve. **V** (or the
   toolbar's ○ Original / ◐ Healed button) shows the frame healed with the
   brushes as they stand; **H** hides the markers.
3. **Ground truth → Save as ground-truth roll…** (once every frame is
   detected): roll id (guessed from the raws' folder) + session folder name.
   It hard-links the JPEGs here and writes the session. CLI equivalent for an
   UNEDITED session: `uv run python auto_retouch/retouch_gt.py --save <folder>
   --roll <id>`; `--check` summarizes the rolls.

## Reviewing / editing a saved session — it is READ-ONLY

Open it from the calibration manager's **Ground truth** tab (**Open in debug
UI ▸**, or double-click; the session dropdown + description say what it saved,
approves and edits, and which newer session overrides it), or with darktable's
**AutoRetouch_Apply_From_Folder** (the edits then also go to darktable).

- The window edits a **working copy** in the temp folder
  (`%TEMP%/retouch_gt_edit/`); the title says "read-only". The saved session
  never changes.
- **Ground truth → Save as new ground-truth session…** is the only way to keep
  edits: it writes a new session next to it (`from: <roll>/<old>`), which then
  becomes the roll's ground truth (the newest dust session), and the window
  shows the new one. Closing with unsaved edits asks **Save as new / Discard /
  Cancel**.
- A window that crashed leaves its copy behind: the next open of that session
  offers its edits back.
- **'Detect with:' keeps the approved picture.** Re-detecting a frame with
  another preset changes its detections (the auto column), not what it heals:
  a new detection that is an approved brush stays, one healed differently gets
  your radius / source / path as an override, a new one you never approved is
  marked false positive, an approved brush the preset doesn't find stays as
  missed dust / a missed thread. The info panel says how many of each.
- Apply From Folder's hand-off files (`dust_results.txt`, `close_choices.txt`)
  land in the chosen session folder (git-ignored here). The flip / crop come
  from the roll's `transform_params.txt`.

## Images are NOT committed

The JPEGs are regenerable exports, so `*.jpg` / `*.jpeg` under
`fixtures/rolls/` is `.gitignore`d — the sessions are tracked. Everything here
is resolution-independent (normalized records, fraction-of-frame constants).

## The rolls

- **2512-2601-1** — `gt_0_converted_2026-12-10/`: the June 2026 approved
  baseline (`tests/baseline_session/` + `tests/images/`), converted by
  `tests/convert_baseline_gt.py`: 36 frames, 942 dots + 73 threads, approved as
  detected. Its JPEGs are hard links to `tests/images/`. The June baseline
  recorded no `transform_params.txt` / `source_paths.txt`, so the roll has none:
  calibration doesn't need them (it works in the exports' pixels), but Apply From
  Folder on it heals every frame as neither turned nor cropped (it warns).
