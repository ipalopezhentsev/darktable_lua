### Input specs for features are in `specs`

### Data Flow

1. `auto_retouch/auto_retouch.lua` exports selected images as full-resolution JPEGs to a temp folder (`%TEMP%/darktable_autoretouch_<timestamp>/`)
2. Lua reads each image's XMP sidecar to extract flip/crop transform params, writes `transform_params.txt`.
 The flip (orientation) comes from the SHARED `common/dt_flip.lua` (`state(xmp).now`, darktable's
 rule: the latest flip entry below history_end; a disabled one = 0; none = -1 "autodetect" = the
 raw's EXIF orientation, written as -1 and resolved by `parse_transform_params` from the raw named
 in `source_paths.txt`, 0 with a warning when unreadable).
3. Lua calls `auto_retouch/detect_dust.py` via the repo's uv venv interpreter (`dt_utils.python_command`) with file paths as arguments
4. Python detects bright dust spots using local background subtraction (OpenCV), generates darktable retouch module binary data (brush masks, group mask, retouch params, blendop params), writes `dust_results.txt`
5. Python applies inverse coordinate transforms (undo crop, undo flip, undo ashift when the
 "rotate and perspective" module is active) so mask coords are in darktable's raw image space.
 The flip part is the SHARED `common/orientation.py` (`map_point` / `unmap_point` in the unit
 square), which auto_negadoctor's tests prove against darktable-cli renders. **Fixed 2026-12-09:**
 the old private copy mirrored AFTER the transpose, so codes 5 and 6 (the plain 90° turns) were
 swapped; -1 was written as 0; and the Lua took the last ENABLED flip entry up to AND INCLUDING
 history_end. Harmless on the user's scans so far (mirrored: code 1; turned frames 4 / 7, where
 both agree). Guarded by `tests/test_flip_transform.py`.
 NOTE: lens correction is not yet inverted (small constant offset, present on all frames).
6. Lua parses results, injects retouch history entry + mask entries into each source image's XMP sidecar
7. Lua calls `image:apply_sidecar(xmp_path)` to reload the modified XMP into darktable

### Testing approach

The `tests` folder holds a saved baseline of 'reasonably good detection' plus checks that run
against it. **Two obligations, not one** — running the suite is necessary but not sufficient:

1. **RUN it after any change to `detect_dust.py`.** `uv run python
   tests/run_quality_tests.py` — confirm no large regression vs the baseline. Also run the
   focused tests: `tests/test_source_invariants.py`, `tests/test_ashift_transform.py`.

2. **EXTEND it whenever you add a feature.** The suite only checks what someone taught it to
   check — a passing run on an un-extended suite is a false sense of safety. This is exactly how
   stroke healing shipped unverified: `run_quality_tests` only diffed *dots* against the baseline,
   so stroke sources/paths/radii were invisible to it. When you add anything, ask "what new data
   or property did I just create, and what here would catch it regressing?" and add that:
   - **New detected data** (new spot kind / field): make sure the baseline diff covers it, OR add
     a check. Regenerate the baseline (`generate_baseline.py`) ONLY after the user approves the
     new detections — the baseline is ground truth, don't bake in unreviewed output.
   - **New correctness property / invariant** (e.g. "healing source must not overlap the defect",
     "a coordinate transform must round-trip"): add it to `check_spot_invariants()` in
     run_quality_tests, or a dedicated `tests/test_*.py`. Invariants are better than baseline diffs
     where possible — they need no baseline and state the actual requirement. Give a non-trivial
     check its own self-test (a "test for the test") so it can't silently degrade into a no-op.

What the suite currently covers: dot match/missing/FP + source/radius mismatch vs baseline;
stroke match/missing/new counts vs baseline; per-spot source-clearance + geometry invariants
(`check_spot_invariants`, baseline-independent); ashift inverse transform (round-trip + bbox);
the flip transform = darktable's for all 8 codes + autodetect resolved from the raw's EXIF
(`tests/test_flip_transform.py`); the heal renderer vs darktable-cli
(`tests/test_heal_render.py`); the dust ground truth — `shown` record, the picture
score (with its own self-tests), the loaders, the UI's Save as ground-truth roll,
read-only saved sessions (view-only, Discard, crash recovery, a 'Detect with:'
re-detect keeping the approved result — by the healed picture (`same_picture`'s own checks on a grain-free frame) or brush by brush, a mode switch re-matching, Save as new, the Apply From Folder
hand-off with the roll's transforms), the manager's Ground truth tab and the
debug UI's healed preview (`tests/test_retouch_gt.py`); the NN dust model
(`tests/test_dust_nn.py`: labels, the exported trees == sklearn, save / load,
the MLP gradient, features + heal prices on an exact 2x copy, the priced
threshold, detection with a model incl. region + boost, the stacked
corrections both ways, the trainer through the shared runner). After touching
the cascade loop, A/B the no-model path against git HEAD (spots + rejects +
region): it must stay identical.

### Calibration (presets + recorded sessions) — shares auto_negadoctor's engine

The detection thresholds are no longer hardcoded: they live as VALUES in
`presets/*.json` and as a documented SCHEMA in `tuning.py` (126 fittable
constants, grouped by KIND → pipeline sub-stage: `dust`/`stroke`/`sensor`).
`detect_dust.py` loads `DEFAULT_TUNING = tuning.load($RETOUCH_PRESET or "default")`,
mirrors it onto module globals (back-compat) AND threads an immutable `cfg`
(a `tuning.Tuning`) through the detection call tree — every detection function
takes `cfg=None` (default `DEFAULT_TUNING`) and reads `cfg.NAME`, so a calibration
trial passes its own cfg with NO global mutation (thread-safe parallel trials).
`presets/default.json` is **byte-identical** to the old hardcoded constants
(verified value-for-value); format/structural constants (brush/mask byte layout,
the blendop template, mask versions, ML feature-name lists) stay inline.

This is the SAME architecture as auto_negadoctor — the feature-agnostic machinery
is the shared base `common/calibration/` (`schema.TuningSchema`, `registry.Registry`,
`runner.run_main`/optimizers/recorded-session lifecycle). Each feature supplies only
its schema (`tuning.py`), its fittable catalog (`tests/calibration_registry.py`,
generated from the schema with default-relative ranges; bools + the sigma tuple are
not line-searched) and its per-kind EVALUATORS + roll discovery
(`tests/run_calibration.py`).

- **Ground truth (2026-12-10: the negadoctor way, `retouch_gt.py` + the SHARED
  `common/gt_store.py`)** — user doc `tests/fixtures/rolls/README.md`:
  - `tests/fixtures/rolls/<roll_id>/` holds the roll's JPEG exports (hard-linked,
    gitignored) + `transform_params.txt` / `source_paths.txt`, and one
    `gt_<date>_<time>/` folder per saved session: every frame's
    `_debug_spots.json` + `_annotations.json` + `gt_session.json` (reviewed:
    `["dust"]`, the only review kind). The roll's NEWEST dust session is its GT
    (`retouch_gt.gt_frames`).
  - **Untouched = approved; GT = what the screen showed.** Every annotation
    save (`serialize_annotations` → `_shown_record`) records `shown` = the
    brushes darktable gets on apply (`_final_spots_for_apply`: detected − FP
    with the radius / source / path overrides + missed dust + missed strokes),
    normalized (`retouch_gt.shown_record`: positions / frame size, radii / short
    side; `spots_from_record` back). `gs.has_edits` ignores it (`NOT_EDITS`).
    `_final_spots_for_apply` builds the source buffers only for a hand-added
    dust still lacking its radius or source (a full-frame pass).
  - **Save:** debug UI **Ground truth → Save as ground-truth roll…**
    (`_save_as_gt_roll`; dialog `_gt_roll_dialog` = roll id guessed from
    `source_paths.txt` + session name). Refused (`_gt_save_refusal`) in a
    review / sensor session, on a saved GT session, and while any frame's
    detection is pending. It persists the detections + every marking first, then
    `STORE.save_gt_roll(..., shown=_shown_records())`. CLI `retouch_gt.py --save
    <folder> --roll <id>` (refuses edited frames: only the UI records what the
    screen shows) / `--check`.
  - **Calibration manager → Ground truth tab** (`RetouchAdapter.gt_rolls` /
    `gt_edit_argv` / `gt_signature` / `gt_session_info`): every dust GT roll
    with all its sessions (`retouch_gt.roll_sessions`) + its summary
    (`roll_check_lines`); the picked session is described by
    `retouch_gt.session_text` (saved / from / reviewed, frames, detected vs
    approved dots + strokes, what the markings edit, which newer session
    overrides it); **Open in debug UI ▸** runs `debug_ui.py <session>`.
  - **A saved session is READ-ONLY** (as negadoctor's, 2026-12-10): opening one
    (`STORE.gt_session_roll(..., ROLLS_DIR)` — the Ground truth tab or Apply
    From Folder) edits a working copy in `%TEMP%/retouch_gt_edit/`
    (`_open_gt_working_copy`; `retouch_gt.WORK_ROOT` repoints it for tests);
    `_gt_source` = the saved session (the JPEGs + `transform_params.txt` are
    found there or in its roll folder: `load_session`'s image lookup,
    `_folder_file`), the title says "read-only". **Ground truth → Save as new
    ground-truth session…** (`_save_as_new_gt_session` →
    `STORE.save_gt_session_as(..., source=, shown=)`, then `_gt_repoint`) is the
    only way to keep edits; closing with changes (`_gt_changed` =
    `STORE.work_changed`) asks Save as new / Discard / Cancel
    (`_ask_unsaved_gt`); a crashed window's copy is offered back on the next open
    (`leftover_copies` → `_ask_recover` → `recover_into`). darktable's hand-off
    files go to the chosen folder (`handoff_dir` → `_gt_opened`, also after a
    Save as new on that close). "Save as ground-truth roll…"
    is greyed there. `GT_UNSAVED_CHOICE` / `GT_RECOVER_CHOICE` /
    `GT_NEW_SESSION_NAME` answer the dialogs in tests.
  - **'Detect with:' on a saved frame keeps the approved result**
    (`_redetect_current` captures the approved set — `_gt_capture`: what the
    last re-detect kept while the frame is unedited since (`_gt_installed`,
    the marking's text as signature), else `_final_spots_for_apply` — + the spot
    notes; `_poll_detect` → `_install_gt_approved` → `_gt_keep_approved`).
    TWO MODES (user, 2026-12-10: "why are we still comparing brushes and not
    results of their application … useful to have both modes"), **Ground truth
    → Re-detect keeps the approved result by** (`_gt_match_var`):
    - **Healed picture** (default): `retouch_gt.same_picture(gray, approved,
      detected)` — both sets healed (heal_render), the score's regions
      (`_region_diffs`, shared with `score_frame`, byte-identical scores); a
      region where the two pictures' structure differs by at most
      TOLERANCE_LEVEL on every pixel either set heals is the SAME picture: its
      new brushes show as detected, the approved ones there need nothing.
      Other regions go brush by brush (below). Computed off the GUI thread
      (in the detection worker / a thread for a cached detection, ~1 s full
      res); a failure falls back to brush by brush, said in the note.
    - **Brushes**: brush by brush over the whole frame.
    Brush by brush: a new detection that IS an approved brush (`_brush_key`:
    kind, radius, centre / path, source; `_same_brush`: the radii within
    `GT_SAME_BRUSH_REL` 3% of each other, the centre / path points / source
    within 3% of the radius — 2026-12-10, user: a GT frame re-detected showed
    a blue "RADIUS CORRECTED: 5.0px (detected: 5.0px)": the June baseline
    floored brushes at a fixed size, today's floor is 0.132% of the short side,
    −2.0%..+0.3% of the radius off on its frames, up to 308 dots; its threads'
    sources were saved rounded. A wheel step is 10%; DSC_0024 / DSC_0036, much
    smaller crops, differ by −29% and keep the override) stays detected; the
    same spot (kind + centre) healed another way gets radius / source / path
    overrides (each only past that tolerance; a correction shows enough
    decimals to differ, `_two_sizes`); an approved brush no detection
    reproduces becomes missed dust / a missed thread (its radius + source +
    path kept; `missed_dust_to_spot` lifts a dot below today's smallest brush
    to it — darktable heals nothing smaller); every other detection is a false
    positive. The frame is then checked to show those brushes (within the
    tolerance; only their order can differ — it matters only where two
    overlap) and the info panel says how it compared and how many of each.
    Switching the mode re-matches every re-detected frame not edited since
    from its ORIGINAL approved set (`_reapply_gt_match` / `_poll_rematch`;
    an edited one keeps its marks — the mode applies to its next re-detect;
    also after a detection when switched meanwhile); Save as new clears the
    record (the saved picture is the approved one from then). On
    2512-2601-1 with the NN preset: DSC_0004 all 4 approved brushes the same
    picture (nothing marked); DSC_0002 1 real source move, 5 NN dots false
    positive, 2 approved dots it drops kept as missed. Notes follow spots
    detected at the same place; detection-param
    edits stay. **Fixed 2026-12-10** (user: switched a GT frame to the NN
    preset, then a thumbnail click did nothing): a false positive is the
    detector's spot dict, whose `area` is a numpy int, and the base
    `_auto_save` used plain `json.dump` — it raised in `_install_gt_approved`
    (the frame never redrew: "nothing changes") and on every frame change after
    (each saves the frame it leaves first), leaving a truncated annotation
    file. The base now writes numpy values as numbers (`_json_default`) and
    builds the text before opening the file. `tests/test_retouch_gt.py`'s fake
    detection now returns the detector's numpy types.
  - **A frame's detections are written when they change in the window**
    (`_frame_spots_changed`: a re-detect, a boost) — in a working copy and in a
    darktable temp session — so the markings (which index into them) and the
    `_debug_spots.json` on disk agree; Save as new and a reopen need that. Other
    folders keep the files they had.
  - **Hand-drawn threads** (T: click points or drag freehand, Enter): their
    default width is `DEFAULT_MISSED_STROKE_WIDTH_FRAC` (0.21% of the short
    side; a fixed 8 px until 2026-12-11 — converted at the fixtures' ~3780
    short side); the wheel over a selected one resizes its brush 10% a step,
    the width along, not below `STROKE_MIN_BORDER_FRAC`
    (`_adjust_missed_stroke_width`; the info panel says the size as a share of
    the short side). `tests/test_missed_spots.py` (`test_drawn_thread_width`).
  - **A thread's healing source is picked by a click anywhere on its dashed
    copy** (2026-12-11, user: "I can select a thread clicking only it, not on
    its healing brush copy. unlike simple spots" — only the copy's anchor
    square was hit-tested). The copy = the path moved by (source anchor −
    path[0]) (`_source_copy`, also what `_draw_stroke_marker` draws);
    `_find_nearest_marker` measures the distance to it, within the click
    tolerance or the brush radius (a dot's source likewise within its brush
    circle) — detected threads → `source`, hand-drawn → `missed_stroke_source`
    (`_missed_stroke_source_dist`). A hand-drawn thread's copy is dragged from
    any point of it (moved BY the drag, `_src_grab`); Ctrl+Click with its
    source selected places the copy's start (as a detected thread's). Nearest
    marker wins, so the thread itself still selects the thread.
    `tests/test_missed_spots.py` (`test_click_source_copy`).
  - `detect_dust.missed_stroke_to_spot` honours a stored `brush_radius_px` (what
    the UI drew; `_seed_missed_stroke` stores it): before, apply re-derived it
    from the width, so a kept approved thread could change size.
  - **Fixed on the way:** Apply From Folder on a saved session read
    `transform_params.txt` from the SESSION folder, which has none (it lives in
    the roll folder), so every frame healed as unturned / uncropped; it now finds
    the roll's (warns when there is none — roll 2512-2601-1 has none).
  - **2512-2601-1** = `gt_0_converted_2026-12-10/`: the June approved baseline
    (`tests/baseline_session/`, all annotations empty → approved as detected;
    36 frames, 942 dots + 73 strokes), converted by
    `tests/convert_baseline_gt.py` (dry run / `--write`, verifies the session
    gives back every baseline spot). The old layout (`baseline-2026-06/` = JPEG
    copies of `tests/images/`, empty `correct-dust/` folders) was removed.
- **The metric = the HEALED PICTURE, not brush positions** (the user's idea,
  2026-12-10: like negadoctor's look GT, many brush sets heal a speck to the
  same clean sky). `retouch_gt.score_frame(FrameTruth(gray, gt_spots), cand)`:
  both sets healed on the frame's gray with `heal_render.py`; brushes of either
  set within `MERGE_FRAC` grouped into regions; local STRUCTURE = |difference of
  Gaussians| (`BAND_FINE_FRAC`..`BAND_COARSE_FRAC`) averaged over `ENERGY_FRAC`;
  per region: LEFT = the largest excess of the candidate's structure over the
  GT's on the pixels the GT heals (w_miss), LOST = the largest shortfall on
  the pixels the candidate heals (w_fp); a candidate-only region costs its
  largest change (w_fp); each less `TOLERANCE_LEVEL` (gray levels). Counts past
  `VISIBLE_LEVEL` are the diagnostics (`n_missed` / `n_fp`). Both kinds
  (`dust` / `stroke`) fit their own constants against this SAME objective
  (the whole detection set heals the frame), over EVERY frame of the GT rolls.
  W_FP:W_MISS 3:1 (`fit.tolerances`). On baseline DSC_0012 (130 spots):
  identical 0, no brushes 2016 (122 regions missed), 10 dropped 173 (10
  missed), +20 random brushes 190 (3 FP), ~1 s per full-res frame. Self-tests
  in `tests/test_retouch_gt.py` (identical 0, every speck left, an equally good
  heal ~0, a brush on flat ~0 vs on detail = 1 FP, the same at 2x size).
  The old count helpers (`dust_score_per_frame` / `stroke_score_per_frame`)
  stay for the `run_quality_tests` gate only.
- **The heal renderer `heal_render.py`** (darktable 5.6.2's retouch heal,
  `src/common/heal.c` + retouch.c): integer source offset = darktable's
  float32 `(target − source)·size` TRUNCATED (an exact 200 px can come out 199;
  0 = no heal), diff = dest − source, a Laplace fill of diff inside the mask
  (direct sparse solve; darktable iterates SOR to the same solution), healed =
  source + diff; forms one after the other. Our brushes are hard, so the mask
  is all-or-nothing (measured). The brush raster is modelled as discs moved
  `DT_GRID_SHIFT` 0.9 px up-left, radius − `DT_GRID_SHRINK` 0.15 (darktable's
  pixel-grid convention, measured: a CLONE from white into black reads the mask
  back); strokes = discs along the Catmull-Rom Bezier the encoder writes.
  `tests/test_heal_render.py` (darktable-cli on PNGs, skipped when absent):
  given darktable's own mask our heal == darktable's to 8-bit rounding on every
  spot (dots, a stroke); our raster differs in boundary pixels only (93 of 1511),
  so the healed picture stays close (mean 1.1 where the heal changed 19.7); on a
  real baseline window 1.5 vs 10.3. DOMAIN: darktable heals the negative, we
  heal the exported positive — the same yardstick for GT and candidate.
- **NN dust dots (spec 07, 2026-12-10; `specs/07_nn_dust_spec.md`, guide
  `docs/calibration_dust_nn.md`):** a model (`dust_nn.py`, numpy only —
  boosted trees exported from sklearn, or a tanh MLP) decides the dust DOTS,
  STACKED on the cascade: with `cfg.DOT_NN_MODEL` (or `detect(dot_model=)`)
  the cascade still runs and records each candidate's verdict
  (`reject_as(reason)` in the gate loop, `isolation`, `stroke` = turned
  into a thread, `rf` / `accepted` = the RF post-filter's verdict, applied
  inside `detect_dust_spots` via its `rf=` arg), and after the stroke stage
  `dust_nn.decide` keeps / drops the cascade's dots and adds candidates it
  dropped (its own 25 resolution-free features + the verdict one-hot). The
  cascade's dots it drops list as rejects, reason `nn` (→ `DOT_NN_MIN_P`).
  Without a model the cascade is byte-identical (A/B vs HEAD). Why stacked: a
  stand-alone model (own features only) lost 33x held out on 2512-2601-1,
  whose GT IS the cascade's June output. Trainer = calibration kind
  `dust_nn` (`tests/dust_nn_train.py`, a TRAINER like negadoctor's:
  leave-one-roll-out, or `frame_folds` frame folds on one roll; each held-out
  frame detected by production with the fold's model and scored by the picture
  score vs the base preset; fold models kept; the threshold fitted out-of-fold
  with each candidate PRICED by what healing it changes in the score's terms —
  `dust_nn_dataset.heal_costs`, ~ the score's own charge (0.98) — counting
  them alike put the cut at p 0.9998). Its dataset (`tests/dust_nn_dataset.py`)
  runs `detect_dust_spots(stack_probe=)` — production's path stopped where
  the model would decide — cached in `tests/nn_cache/dust/` (gitignored) by
  `detector_key` (export, every preset value, detect_dust.py + dust_nn.py
  source, the RF model). A session writes `model/` + `fitted_preset.json`
  (the shared runner points its `DOT_NN_MODEL` at the session: result key
  `preset_model_field`); models live in `presets/dust_nn/<name>/`:
  `dust_nn_train.py --adopt <session> --name <name>` copies one there + writes
  `presets/<name>.json` (refuses to overwrite). With a
  model, `detect_region`'s margin is at least `dust_nn.CONTEXT_FRAC` and its
  crop starts on `dust_nn.grid_for`'s grid (the in-rectangle dots then equal
  the full detect's). Debug UI: a model's dot shows `dust model p=…`; the
  boost divides its threshold by × (`DOT_NN_MIN_P`) on top of relaxing the
  gates. `retouch_gt.structure_map` / `structure_scales` expose the score's
  structure measure.
- **Cost:** detection is re-run full-res per frame per trial (no cacheable invariant
  like negadoctor's prefix), so keep `fit.params` small and/or export smaller; the
  score adds ~1 s per frame. `RETOUCH_CALIB_WORKERS` (default 3) caps the
  per-frame fan-out.
- **Adopt** a result by hand: `cp <session>/fitted_preset.json presets/<name>.json`
  then `RETOUCH_PRESET=<name>` — never edit `detect_dust.py`.
- Run: `python tests/run_calibration.py --config tests/calibrations/configs/dust_default.json
  --method none|coordinate_descent|random_search|cmaes|spsa`; review:
  `--review <session_dir>`. Self-test (fast, image-free): `tests/test_calibration_runner.py`.
- **Dust debug UI** (`DustDebugUI`) gained a `Detect with:` **preset combo** (toolbar):
  selecting a preset re-runs `detect()` on the CURRENT frame under that preset's
  `Tuning` on a background thread and swaps its spots. (2026-12-10, user: "I
  switch back to default, it starts recalculating again - but why if I just was
  on it?") Every detection is CACHED in the window (`_detect_cache`, keyed by
  `_detect_key`: the export, every value of the effective preset incl. the
  frame's param edits, the RF model + the NN dust model's files), so a switch
  back or a revisit is instant; a frame reached after a switch is detected with
  the selection on arrival (`img['_detected_with']` vs the combo →
  `_ensure_preset_for_current`, from `reset_for_new_image` and after each
  detection lands; a failed one isn't retried automatically); a session opened
  with saved detections starts at **(as saved)** (`SAVED_PRESET`: its
  detections as loaded, restored without detecting — the window's initial view
  is NOT a '(live default)' detection; with param edits on the frame, Re-detect
  under it detects with the default + the edits). Tested in
  `tests/test_retouch_gt.py` (4b).
- **Healed preview (V, 2026-12-10; user: "should be toggleable so I can see how
  your proposed brushes work on fixing the dust"):** View → *Healed preview (the
  brushes applied)*, key **V** or the toolbar button (○ Original / ◐ Healing… /
  ◐ Healed) shows the frame healed with exactly the brushes darktable gets on
  apply (`_final_spots_for_apply`), healed by `heal_render.heal_one` one after
  the other on a worker thread (`_start_heal` / `_poll_heal`; only the healed
  windows are written back into the 8-bit copy). `_redraw_markers` →
  `_heal_sync` re-heals whenever the brush set changes (`_brush_key` per
  brush; 150 ms debounce, so a drag heals once it rests; the last heal stays
  on screen meanwhile); the canvas bitmap comes through the base's
  `view_image` / `_view_key` hooks. H hides the markers to see it bare. Real
  full-res frame: 89 brushes in ~0.4 s, changed pixels only inside the
  brushes. Close, not bit-exact: darktable heals the negative, this heals the
  export (the same caveat as the GT score). Thumbnails, histogram and
  detection stay on the original. Tested in `tests/test_retouch_gt.py`
  (`test_heal_preview`).
- **Boost-region tool (2026-07-02):** the params are tuned for precision (few FPs),
  so they miss some genuine dust. The toolbar `⊕ Boost region` button (or **G**,
  or the Annotate-menu item) arms a modal tool: **drag a rectangle** over dust the
  detector missed and it re-detects THAT RECTANGLE at RAISED sensitivity, appending
  the new spots to `img["detected"]` tagged `boosted=True` + `boost_factor`. The
  **× entry** next to the button is the adjustable sensitivity multiplier (1–10,
  default 2). Sensitivity = a COPY of the effective cfg with the acceptance GATES
  relaxed — dust-dot (`BOOST_RELAX_DIV` divided, `BOOST_RELAX_MUL` caps multiplied)
  AND thread/stroke (`BOOST_STROKE_DIV` / `BOOST_STROKE_MUL`; a boost must reach
  stroke gates too or a missed thread can never surface), with caps/floors
  (`BOOST_CAP` `MAX_SPOTS`≤300 / `STROKE_MAX_FILL_RATIO`<1; `BOOST_FLOOR`
  `STROKE_MIN_ELONGATION`≥1.8 so a thread stays a LINE) — never persisted to the
  frame's params. **The detection THRESHOLD is deliberately NOT relaxed**
  (`NOISE_THRESHOLD_MULTIPLIER` / `MIN_ABSOLUTE_THRESHOLD` stay at base): lowering
  it floods the binary → components merge into noise → a thread stops being an
  elongated component and dots fragment, so ×10 found FEWER than ×3 (non-monotonic).
  Dust a human can see almost always already crosses the threshold and was dropped
  by a precision gate, so gate-only relaxation makes yield rise MONOTONICALLY with ×
  for both dots and strokes (verified: a dusty region 1→2→3→4 dots over ×1→5,
  recovering all 4 user-marked missed dots; a marked edge-thread t0 surfaces at
  higher ×). Genuinely sub-threshold dust stays a hand Ctrl+click / Draw-thread (T).
  - **AUTO-boost — a ONE-CLICK ⚡ Auto toolbar button** (also an Annotate-menu item;
    `_toggle_boost_region(auto=True)` sets `_boost_auto`): the user draws the
    rectangle because they can SEE dust there, so auto-mode ESCALATES through
    `BOOST_AUTO_LEVELS` (2→3→…→32→…→256) and STOPS at the first level that
    yields a new in-region spot — the minimal boost (fewest FPs). No need to type
    anything (a blank / "auto" × field, `_boost_is_auto`, is a secondary trigger).
    ⊕ Boost region (G) and ⚡ Auto are two flavours of the SAME armed tool: clicking
    the same one again disarms, clicking the other switches while staying armed
    (only the active one lights up; Esc force-disarms either). The whole sweep runs
    on the boost worker thread (`_boost_detect_region` builds `levels`; `has_new`
    dedups each level vs the on-screen spots via `_spot_rep_point`); the queue item
    carries the level used so `_poll_boost_detect` tags + reports it ("Auto-boost
    stopped at ×N" / "nothing new up to ×256 — add by hand"). The × field (for ⊕) is
    UNCAPPED now (was clamped to 10; `_boost_factor` only floors at 1).
  - **Gate attribution:** selecting a boosted spot lists WHICH relaxed gates let it
    in, each NAMING the tuning.py constant (so it maps onto the right-panel params
    table) — `_boost_responsible_params` compares the spot's stored features to the
    base (un-boosted) cfg and reports the gates it would FAIL at base (dot:
    MIN_CONTRAST_TEXTURE_RATIO, MIN_SPOT_AREA_FRAC, LARGE_SPOT_MIN_CONTRAST,
    MAX_LOCAL_TEXTURE_*; stroke: STROKE_MIN_ELONGATION/_LENGTH_FRAC, STROKE_MAX_WIDTH_
    FRAC, STROKE_MIN_CRISPNESS, STROKE_MAX_BAND/CONTEXT_TEXTURE, STROKE_MAX_EXCESS_SAT).
    When the deciding relaxation isn't a recorded feature the panel names the likely
    candidates instead (dot: ML_POSTFILTER_THRESHOLD / MIN_BRIGHTNESS_FRAC_* /
    MAX_NEARBY_ACCEPTED; stroke: STROKE_MIN_BRIGHTNESS_FRAC / STROKE_MIN_RIDGE_DROP).
    Shown on ALL selection paths (spot body, stroke node, healing source) via the
    shared `_boost_note_for`. Guarded by `tests/test_boost_region.py`.
  - **Rejected-candidate reason → param:** selecting a rejected candidate now also
    prints the tuning.py constant(s) behind its `reason` (`_reject_params_for` +
    the `_REJECT_PARAMS` / `_REJECT_SHAPE_PARAMS` maps; "shape"/"dark_bg" refined by
    the detail string) — e.g. `reason=ratio` → `MIN_CONTRAST_TEXTURE_RATIO`,
    `reason=texture` → `MAX_LOCAL_TEXTURE_SMALL/LARGE` — so the user knows which
    right-panel param to relax to recover it. A test asserts EVERY reason emitted by
    `detect_dust.log_reject` (+ the counter-only too_small/too_large/isolation) has
    a mapping, so a newly-added reason can't silently miss one.
  - **Detected-spot governing params:** selecting a single accepted spot appends a
    compact "governing params" line (`_detected_param_hint`, kind-aware) mapping its
    shown metrics to the controlling constants (dot: area↔MIN/MAX_SPOT_AREA_FRAC,
    contrast↔threshold/LARGE_SPOT_MIN_CONTRAST, texture↔MAX_LOCAL_TEXTURE_*,
    ratio↔MIN_CONTRAST_TEXTURE_RATIO, excess_sat↔MAX_EXCESS_SATURATION; stroke: the
    STROKE_* equivalents) — so every marker class (boosted / rejected / accepted)
    now cross-references the right-panel params table. Omitted on multi-select.
  - **Region-only detection (`detect_dust.detect_region`) — the key to speed.** A
    full-frame boosted detect was unusable (~25s; raised sensitivity explodes the
    per-candidate reject loop across the whole frame). `detect_region(image_path,
    roi, …)` instead analyses only a CROP = rectangle + context margin (~1s, **~25×
    faster** on the 5726×3783 fixture) while staying FAITHFUL to a full detect:
    `detect`/`detect_dust_spots[_ml]` gained injection params `image` (a pre-loaded
    crop), `frac_min_dim` (the FULL frame's min_dim, so every `*_FRAC` threshold
    resolves as if on the whole image — NOT the crop's smaller min_dim), and
    `global_stats=(noise_std, bright_ref)` measured on the FULL frame (so a locally
    bright/quiet rectangle can't move the detection threshold / brightness floor —
    "the region is not 100% of the image"). The margin ≥ the background-blur /
    context-texture / isolation radii, so every in-rect candidate sees the same
    neighbourhood a full detect would; `detect_region` offsets crop-local coords
    back to full-frame (`_offset_spot_coords`) and keeps only spots whose centre is
    inside `roi`. The non-region path (all injection args None) is byte-identical.
    Note the region detect MAY surface a few EXTRA spots vs full-frame (a tighter
    crop sees fewer isolation neighbours) — desirable here; the user keeps or FPs
    them. Guarded by `tests/test_region_detect.py` (fixture-gated, SLOW: one full
    detect — asserts every full-detect dot inside the rect is reproduced by the
    region detect + in-rect/full-frame coords + determinism).
  - Boosted spots render **teal** (`#20d0ff`, vs green), get a `boosted` table tag +
    legend entry, and a `⚡ BOOSTED …` note in the info panel; they are otherwise
    normal detected spots (healable, Mark-FP, scroll-resize). **Del removes a
    selected boosted spot** (2026-12-11, user: "I cannot delete things found by
    auto boosting" — Del knew only hand-added dust / threads): `_remove_missed`
    → `_remove_detected` drops it from `img['detected']` and re-indexes every
    marking that indexes the detections (false positives, radius / source / path
    overrides, notes, the mismatch lists, `_auto_source`), then rewrites the
    detections (`_frame_spots_changed`); a plain detection is still marked FP
    (M) — Del says so. Guarded by `tests/test_boost_region.py`
    (`test_remove_boosted`). The tool is modal via
    `handle_press/drag/release_override` gated on `_boost_drag_active` and CLAIMS
    only a PLAIN drag, so **Ctrl+drag still zooms** and plain rubber-band select is
    unaffected (Esc/G exits). Background detect + merge = `_boost_detect_region` /
    `_poll_boost_detect` / `_merge_boost_spots` (dedups against spots already
    present). The `boosted` field flows through the canonical spot dict →
    `debug_spots.json` + `_final_spots_for_apply` for free. UI-logic guarded by
    `tests/test_boost_region.py` (image-free: cfg relaxation + merge).
- **UI chrome (2026-06-24) — unified with auto_negadoctor:** the dust UI is now
  fully menu/toolbar-driven, no lower-left button column (`SHOW_BOTTOM_BUTTONS =
  False`). The edit actions (Rejected→Missed, Mark/Clear FP, Remove (hand-added
  / boosted), Draw thread, Clear selection) live on an **`Annotate` menu cascade**
  (`build_feature_menus`); the formerly-stateful `Remove missed` button's
  enable/disable is driven through `self.remove_missed_btn`, which IS that
  menu's `QAction` (`remove_missed_btn.setEnabled(…)`, on the detected-spot
  selection paths `_removable_selected()`). The **FP/Missed count label** moved to the toolbar.
  The marker legend + full mouse/key reference are NOT in the left panel — they're
  **non-modal popups** on the **Help menu** (`_show_legend` / `_show_shortcuts`,
  both now SHARED in `common/debug_ui_base.py`, driven by each UI's
  `_LEGEND_ENTRIES` / `_SHORTCUTS_TEXT` class attrs). The **top toolbar** is the
  shared base skeleton too: the common ◀ ▶ / － ＋ / Fit buttons come from the base
  `build_toolbar`, and the dust UI adds its widgets via `build_feature_toolbar`
  (FP/Missed count label left; the review fitted/live toggle + 'Detect with:'
  preset combo right). The **`Show rejected candidates` toggle moved from a
  left-panel checkbox to a View-menu checkbutton** (its BooleanVar is created in
  `init_selection_state` so the menu can bind it). (The former `Show source brush`
  toggle is gone — the source patch circle is now ALWAYS drawn, uniform for
  detected and hand-added spots.)
  and the **per-frame status (dims / detected / rejected / timings) moved from the
  hidden left status label into the bottom "Selected" box** via `default_info_text`
  (refreshed in `update_counts` so run-mode streaming counts stay live). The View /
  Navigate / Help bar + `P` colour-management toggle come from the base skeleton;
  the dust UI adds `extend_view_menu` (toggles + Review source) + `extend_help_menu`
  + `build_feature_menus` + `build_feature_toolbar`. The left panel keeps only the
  image list.
- **UI-FIRST + streaming (run mode, 2026-06-23):** the darktable **Debug** action no
  longer detects the whole batch and *then* opens the UI (which left the window blank
  for minutes). `detect_dust.py --debug-ui` now **launches the UI immediately** on the
  export dir (JPGs only, no `*_debug_spots.json`) and exits; the UI's `load_session`
  sees no precomputed spots → builds img_dicts from the JPGs (`_run_mode`) and
  `_start_background_detect` **detects every frame on a small pool**
  (`RETOUCH_UI_WORKERS`, default 3 — full-res is memory-heavy), **streaming each
  frame's spots in as it finalizes** (`_poll_bg_detect`) with the **SHARED centered
  canvas progress overlay** (`_show_canvas_message` etc., now in
  `common/debug_ui_base.py` — negadoctor's machinery). The first frame is visible at
  once; spots appear progressively; the overlay shows `detecting X/N`. The
  ad-hoc preset combo can also load a `(fitted — review)` entry from
  `RETOUCH_REVIEW_PRESET` (`RETOUCH_ML_MODEL` carries the model path). The
  **InPlace/apply** flow and **sensor-dust** debug path are unchanged (they keep the
  batch — sensor is multi-frame consensus, can't stream per-frame).
- **Calibration review: FITTED → GT → LIVE cycle (negadoctor-style, 2026-06-24;
  3-way since 2026-06-26):** `run_calibration.py --review <session>` **precomputes
  the fitted (session result) and live (current source-code) detection** for every
  roll frame (`review_session` detects twice via `ADAPTER.map_frames`) PLUS a third
  **GT** payload from the user's annotation (`_gt_review_payload`: the
  user-corrected output = fitted detections minus the ones reproducing an annotated
  `false_positive`, plus the hand-added `missed_dust`/`missed_strokes` as spots via
  `missed_dust_to_spot`/`missed_stroke_to_spot`; the dropped FPs become GT
  `rejected`). It writes a throwaway session dir of `*_debug_spots.json` whose
  frames carry `detected`/`rejected` = fitted plus a `review={"fitted":…, "gt"?:…,
  "live":…}` payload + `review_kind`, and opens the dust UI. The UI detects
  `review_mode` in `init_selection_state` and key **R** CYCLES the active source IN
  PLACE FITTED → GT → live → FITTED (`_apply_review_source` swaps each frame's
  detected/rejected lists; instant, no re-detection; sources a frame lacks — e.g.
  GT on an un-annotated frame — are skipped). A RIGHT-aligned toolbar button
  (`Src: FITTED`/`Src: GT`/`Src: live`) + a View-menu item show the CURRENT source.
  **R is a dispatcher** (`_on_r_key`): review session → source cycle; otherwise the
  normal "rejected → missed" annotation action. Toggling rebuilds the (empty)
  per-frame annotation state because spot indices differ between sources. **The
  `live` source TRACKS the 'Detect with:' dropdown** (default = `(live default)` =
  default.json): selecting a preset redetects under it (`_on_review_preset_changed`
  → `_redetect_current`, which in review mode stores into `review['live']` tagged
  with `live_preset` rather than overwriting the base frame); other frames refresh
  their live LAZILY on navigation (`_ensure_live_for_current`, detection is
  full-res + slow), and `(live default)` restores the precomputed `live_default`.
  **The 'Detect with:' combo is DISABLED unless `live` is the source on screen**
  (`_update_preset_combo_state`, called from `_refresh_review_display` / toolbar
  build / `_install_roll`): GT and fitted are unmovable, so the preset has no
  effect there (mirrors auto_negadoctor; smoke-tested in `review_cycle`). GT here
  is ALREADY unmovable by the preset — selecting one only redetects into
  `review['live']`, never GT.

### Canonical Data Principle (auto_retouch)

The spot dicts produced by `detect_spots()` are the **single source of truth** for all detected data (location, radius, etc.). Any algorithm change — whether to detection logic, brush sizing, coordinate transforms, whatever — must be reflected in the spot dict fields themselves. All four consumers read from the same dict and must stay in sync automatically:

1. **`{stem}_debug_spots.json`** — serializes spot dicts wholesale per image; new fields appear for free
2. **`_dust_overlay.jpg`** — `save_visualization()` draws from spot dict fields
3. **Debug UI** — `debug_ui.py` draws circles and shows info from spot dict fields
4. **XMP output** — `generate_xmp_data_for_spots()` reads spot dict fields

**Consequence:** never put a tunable parameter only inside `generate_xmp_data_for_spots()` — the debug pipeline never calls it, so the change is invisible during testing. Compute everything meaningful at `spots.append()` time in `detect_spots()`.

Current key fields: `cx`, `cy`, `radius_px` (raw detected, for algorithm internals), `brush_radius_px` (scaled effective size, for display and XMP brush).

### Registered Actions

CONSOLIDATED (2026-07-02): the per-mode Debug / InPlace / InPlace_KeepTemp trios
were removed. Each mode now has ONE **unified continuous-edit action** that always
opens the debug UI **BLOCKING**; on close the shared finish dialog (see root
CLAUDE.md / `common/debug_ui_base.py` — two checkboxes: apply annotations back /
delete temp folder) decides what happens, and Lua reads `close_choices.txt` after
the UI exits. Surviving actions: **AutoRetouch** (film), **AutoRetouch_SensorDust**,
**AutoRetouch_Apply_From_Folder**, **AutoRetouch_Remove** (2026-12-09, below), plus **AutoRetouch_Calibration** (2026-11-29:
launches `tests/calibration_ui.py`, the Qt calibration manager, DETACHED + hidden
via `dt_utils.launch_detached`; no selection needed, darktable not blocked).

**Export reuse (2026-11-29, same shared helpers as auto_negadoctor).** Re-running
**AutoRetouch** on the same selection after a kept session reuses its clean
export (full-res export is the slow part): `reuse_frames` fingerprints each XMP's
pipeline WITHOUT retouch (all retouch is disabled for the clean export) and
WITHOUT mask shapes (`pipeline_signature(..., {masks=false})` — retouch forms
share the cumulative masks snapshots, so they'd change on every apply; gap:
reshaping another module's drawn mask isn't noticed), salted with the JPEG
quality; index `%TEMP%/darktable_autoretouch_index.txt`. Reuse requires the
exact same frame set, every JPEG present, every fingerprint matching. On reuse:
`write_frame_manifests` (split out of `export_frames`) refreshes
transform_params/source_paths, and the previous `*_debug_spots.json`,
`close_choices.txt`, `dust_results.txt`, `import_changed.txt`,
`import_baseline.json` are deleted so the UI re-detects (current algorithm) and
captures THIS run's import baseline ("apply only changed frames" depends on it);
annotations are re-seeded from the XMP as on a fresh run.

Film dust:
- **AutoRetouch** (`export_import_and_edit`) — the unified film-dust action (the
  former Edit_Existing flow, which now subsumes plain Debug/InPlace: on a fresh
  frame the disable-existing-retouch step is a no-op). Full flow below. On close it
  reads `close_choices.txt`; the apply step (disable prior dust + add edited set for
  the frames the user CHANGED or that had no film-dust retouch yet — step 5 below)
  runs only if "apply" is checked, and the temp/GT folder is
  deleted only if "delete temp" is checked (default keep — it's calibration GT).
  Detailed continuous-edit / import-GT description (still current) — **import
  existing retouch as ground truth** (2026-07-01; the auto_retouch analog
  of negadoctor's continuous edit). Run it on frames that already carry retouch
  (drawn by hand, or applied by us with the temp folder since deleted) to keep
  editing AND to rebuild the temp GT folder for calibration. Flow
  (foreground/blocking, like Apply_From_Folder):
  1. `disable_all_retouch_for_export` temporarily forces `enabled="0"` on EVERY
     retouch history entry of each frame and reloads, so the export is the CLEAN,
     un-healed scan (mirrors negadoctor's `disable_modules_for_clean_export`;
     crop/flip/ashift stay ON so the export geometry matches `transform_params`).
  2. `export_frames` (the export + `transform_params.txt` + `source_paths.txt`
     block factored out of `export_and_detect`) exports the clean JPEGs; the flow
     also writes `source_xmp.txt` (`SENSOR_LABEL|…` / `DUST_LABEL|…` header lines +
     `stem|<original sidecar path>`).
  3. `restore_xmps` puts the user's retouch back immediately (the clean export is
     already on disk; Python then reads the REAL masks from the restored XMP).
  4. Launches `debug_ui.py <dir> --import-gt --apply` (run mode). On launch
     `DustDebugUI.load_session` calls `import_retouch.seed_import_annotations(dir)`,
     which decodes each frame's ACTIVE film-dust retouch out of its source XMP and
     writes seed `{stem}_annotations.json` (the imported dots → `missed_dust`,
     strokes → `missed_strokes`) + `import_baseline.json`. Run-mode detection then
     streams in and `_poll_bg_detect` → `_load_existing_annotations_for` picks up
     the seeds, so the user sees a **fresh detection with their existing shapes
     pre-marked as missed** (one combined editable set).
  5. On close the finish dialog fires; if "apply" is checked the base hook
     `write_apply_results` (was `_write_apply_results`; now gated by the dialog,
     not the raw `apply_mode` flag) writes `dust_results.txt` (final set =
     detected − FP + missed) AND `import_changed.txt` = the frames to write,
     decided per frame by `import_retouch.needs_apply`: (a) the user EDITED it —
     the committed set differs (`spots_differ`) from the INITIAL committed set
     snapshotted in `_poll_bg_detect` when its detection landed (fresh detection +
     seeded imports; NOT `import_baseline.json`, else detection merely adding
     spots would re-apply every untouched retouched frame); or (b) darktable shows
     NO film-dust retouch on it (`import_retouch.unretouched_stems` /
     `has_dust_retouch`: no enabled non-sensor retouch instance, whatever its
     forms) and the set is non-empty — everything on screen is new there, and
     untouched = approved. **Fixed 2026-12-09:** (b) was missing, so a roll with
     no retouch yet, reviewed without edits and closed with "apply", wrote NOTHING
     (`import_changed.txt` empty, every frame "unchanged"). An untouched frame
     that already carries retouch is still left as it is. Guarded by
     `tests/test_import_retouch.py` (`test_unretouched_stems`, `test_needs_apply`).
  6. Lua reads `close_choices.txt`; if apply, it applies ONLY the frames in
     `import_changed.txt` (and logs the applied / unchanged summary to the log file):
     `apply_retouch_in_place(…, dust_label,
     sensor_label)` disables every existing **non-sensor** retouch instance
     (`disable_retouch_entries`, keeping their history entries) and adds the edited
     set as a new instance; an emptied frame goes through `disable_prior_dust_in_place`
     (disable, add nothing). **Sensor-dust instances are never touched** (excluded
     from both the import decode and the apply-back — identified by their
     `multi_name` label, passed to Python via `source_xmp.txt`). The temp folder is
     **KEPT by default** (it becomes calibration ground truth) — deleted only if the
     user ticks "delete temp" in the finish dialog. The XMP helpers this apply uses
     for the new instance — `find_max_multi_priority`, the v4 `IOP_ORDER_TEMPLATES`,
     `add_instance_to_iop_order` and the masks_history insertion
     (`insert_masks_rows`) — live in `common/dt_utils.lua` since 2026-12-11
     (auto_negadoctor's scanner-banding instance uses them too);
     `auto_retouch.lua` keeps thin logging wrappers. `test_remove_retouch` reads
     the template from there.
  - **The decoder** (`import_retouch.decode_xmp_masks`) is the inverse of
    `generate_xmp_data_for_spots`: it unions the active form ids of every enabled
    non-sensor retouch instance (clone/heal algos 1/2; consecutive applications
    stack as several instances), reads their brush/circle masks from the latest
    cumulative `mask_num` snapshot, and maps raw-buffer coords → export pixels with
    `detect_dust._original_to_export` (extended 2026-07-01 with a forward-ashift
    branch `_do_ashift`, the exact inverse of `_undo_ashift`). Brush dots/strokes
    + circles are decoded; ellipse/path/gradient masks are skipped with a notice
    (add by hand in the UI). Guarded by `tests/test_import_retouch.py` (encode →
    synthesize XMP → decode round-trip across flip/crop/ashift + sensor exclusion;
    end-to-end `seed_import_annotations`; `spots_differ` self-test).
- **AutoRetouch_Apply_From_Folder** (`apply_retouch_from_folder`) - apply SAVED
  annotations from a user-picked ground-truth folder (NO export/detect). Launches
  `debug_ui.py --choose-dir --apply` foreground: the base pops a native
  `QFileDialog.getExistingDirectory()` + echoes `CHOSEN_DIR|<path>`; `DustDebugUI.apply_mode`
  loads the folder's `*_debug_spots.json` + `*_annotations.json`, the user reviews,
  and on close `_write_apply_results` writes `dust_results.txt` from the **FINAL
  spot set** per frame = detected − `false_positives` + `missed_dust` +
  `missed_strokes` (via `generate_xmp_data_for_spots`, reading the folder's
  `transform_params.txt`). Lua reads `dust_results.txt` and heals via the EXISTING
  `apply_retouch_in_place` XMP-inject path (same as InPlace), matched by sanitized
  stem. `load_session` resolves each frame's JPG from the session dir / roll root
  (one level up) when the stored temp path is dead.
  **Sessions are now self-contained:** the UI-first **streaming run mode** had
  stopped writing `*_debug_spots.json` (it detected live and never persisted),
  so re-opening a saved session re-detected from scratch AND `_poll_bg_detect`
  wiped each frame's annotations to a fresh state after detecting it — apply-from-
  folder then showed an empty re-analysis. FIXED (2026-06-26): when a frame's
  detection lands, `_poll_bg_detect` re-loads its `{stem}_annotations.json`
  (`_load_existing_annotations_for`, re-matching FP/overrides against the FRESH
  detection by coords/index) instead of wiping it, and on run-mode completion
  `_persist_debug_spots` writes `{stem}_debug_spots.json` for every frame. So a
  session created by Debug now reloads with NO re-detection and intact
  annotations. `_persist_debug_spots` ONLY runs on the run-mode completion path,
  so a folder that already has debug_spots (a committed fixture being reviewed) is
  never re-detected or overwritten. (A session saved BEFORE this fix has no
  debug_spots yet → it re-detects ONCE on first reopen, now keeping annotations
  and writing debug_spots so the next open is instant.)
  **Missed dust is now a first-class healable spot** (the feature that made apply
  possible): a hand-added `missed_dust` ({cx,cy}) is seeded with a heal
  `brush_radius_px` (median of the frame's detected spots, frame-fraction fallback)
  + an auto-recommended healing `src_cx/src_cy` (`find_healing_source` over
  `prepare_source_buffers`); **scroll** resizes it and you **drag its green source**
  to move the healing source (a press on it, when it is the nearest marker
  (`_find_nearest_marker` kind `missed_source`), is CLAIMED via
  `handle_press_override`/`_drag`/`_release` → `_missed_src_drag`, so it doesn't
  fall through to the base's Ctrl+drag zoom-to-rectangle; the drag moves it BY the
  drag — `_src_grab`, not its centre to the cursor —, a press without movement only
  selects; Ctrl+click still works as an alternative). It renders as a
  circle + dashed source line
  (`selected_missed_source`, `_seed_missed_dust`, `_source_buffers_for`,
  `missed_dust_to_spot`/`missed_stroke_to_spot` in `detect_dust.py`). The UI preview
  and the apply writer share `missed_dust_to_spot`, so legacy {cx,cy}-only
  annotations still heal and edited ones honor the user's radius/source. Guarded by
  `tests/test_missed_spots.py`.
  (The former `AutoRetouch_Debug` / `AutoRetouch_InPlace` / `_InPlace_KeepTemp`
  film-dust actions are gone — this unified action + close dialog covers them.)

Sensor dust (select >= 2 frames from one scanning session):
- **AutoRetouch_SensorDust** (`edit_sensor_dust`) — the unified sensor action
  (replaces the old SensorDust_Debug / SensorDust / _KeepTemp trio). Runs the
  cross-frame consensus, then opens the debug UI **BLOCKING** in apply mode via
  `export_and_detect(images, true, true, true)` → `detect_dust.py --debug-ui
  --sensor-dust` → `run_sensor_dust_mode` now `subprocess.run`s `debug_ui.py --apply`
  foreground (was a detached `Popen`). On close Lua reads `close_choices.txt` and,
  if apply, heals the final set into every frame with the `"sensor dust"` label
  (`apply_retouch_in_place`); the temp folder is deleted only if chosen. (Sensor is
  multi-frame consensus, so it keeps the batch-then-launch path — no per-frame
  streaming.)

Removing:
- **AutoRetouch_Remove** (`remove_auto_retouch_selected`, 2026-12-09) — strips
  OUR retouch from the selected frames' history: every retouch history entry whose
  `multi_name` is "film dust" or "sensor dust" (the labels the two actions write),
  enabled or not. Hand-drawn retouch (any other instance) stays. The XMP work is
  Python (`remove_retouch.py`, manifest `remove_manifest.txt` with `LABEL|…` +
  `index|sidecar` lines; prints `REMOVED|…` / `NONE|…` / `ERR|…`), then Lua
  `apply_sidecar`s the changed frames and prints the counts. Per frame
  (`remove_instances`):
  - the removed entries go; the rest are renumbered 0..n-1 and history_end drops
    by the removed entries below it;
  - masks_history: a row whose `mask_num` is a removed step goes, a row of a
    surviving step is renumbered to its new num (darktable attaches rows by step
    number and DROPS rows naming no step — a stale number = a retouch that heals
    nothing), and the forms only our instances used (their retouch form ids,
    their blend group + its members) go from every snapshot. Forms a surviving
    retouch or blend group still references are kept;
  - `iop_order_list` loses the `retouch,<prio>` pairs no surviving entry uses
    (priority 0 always stays);
  - an emptied list becomes `<rdf:Seq/>`; change_timestamp + hash re-stamped.
  Originals are backed up to `%TEMP%/darktable_autoretouch_remove_<ts>/backup/`
  (`<index>_<sidecar name>`); each XMP is written via a temp file + rename.
  It also CLEANS frames broken by an older AutoNegadoctor_Remove (it renumbered
  history but not masks_history, leaving our rows at stale numbers — fixed the
  same day, see auto_negadoctor/CLAUDE.md): those rows name no step and only
  forms of ours, so they go. Guarded by `tests/test_remove_retouch.py`
  (synthetic histories incl. darkroom edits around ours + a hand retouch;
  darktable-cli renders: after removal the frame renders EXACTLY like one that
  only ever had the hand retouch; a stale mask_num heals nothing; the Lua action
  through darktable's lua54.dll with the real Python). Dry run over the user's
  roll 2512-2601-1: 30 of 37 XMPs change, no row or retouch of ours left.

## Known Bugs / TODOs

For auto_retouch feature:
- [x] Add ability to heal thread(fiber)-like dust — stroke detection (spec 06): elongated
      bright threads detected from the threshold binary, healed with multi-node brush strokes
      (`kind="stroke"` spots). Faint film-scratch ridge pass implemented but disabled by
      default (noise-floor FPs); human adds faint scratches via the debug UI.
- [x] Check all logic for consistency given different input sizes (2026-07-01): EVERY
      size-dependent detection constant is now a fraction of the frame — lengths/radii/
      kernels as `*_FRAC` (resolved `min_dim * FRAC`, kernels odd-ified), areas as
      `*_AREA_FRAC`/`*_FRAC` (resolved `min_dim**2 * FRAC`). No absolute-pixel constant or
      pixel↔fraction reference remains in `detect_dust.py` (`MIN_BRUSH_PX`→`MIN_BRUSH_FRAC`;
      the `200`/`20` context/dedup/sensor literals → named `*_FRAC` module constants; two new
      preset fields `CONTEXT_TEXTURE_RADIUS_FRAC` + `TEXTURE_TIER_AREA_FRAC`). Values in
      `presets/default.json` were converted ONCE offline (anchored at the fixtures' ~3780px
      min_dim) so detection at today's resolution is unchanged. Guarded by
      `tests/test_resolution_invariance.py` (detect at W vs an exact 2x copy → outputs scale
      ~2x; asserts no `*_PX` module constant leaks back in).
- [ ] add params now hardcoded in py to DT UI, pass along with crops?
- [ ] on some heavily dusted images, e.g. DSC_0012, running second debug pass after applying first correction helps detect even more dust not picked up by the first pass.
- [ ] add full negadoctor automation
- [x] generalize debug ui - viewer is common part, other features are like modules to it, add other detectors to UI, not only retouching — done: `common/debug_ui_base.py` is the shared viewer base; `debug_ui.py` here is `DustDebugUI` (also serves sensor sessions via the `mode="sensor"` marker written by `--sensor-dust --debug-ui`); `auto_crop/debug_ui.py` is `CropDebugUI`
- [ ] speed up retouching (GPU?)
- [ ] fine tune sensor dust via debug ui marking like I did with threaded dust
- [ ] add sensor dust to regression
- [ ] ensure debug ui can visualize new regressions vs baseline