# auto_negadoctor_rs — Rust debug UI for auto_negadoctor

A standalone Rust reimplementation of the `auto_negadoctor` debug UI
(`nega-debug`): an egui/eframe desktop viewer/editor for the same session
format the Python debug UI uses (`{stem}_debug_nega.json` +
`{stem}_annotations.json`), writing the same hand-off outputs
(`{stem}_annotations.json`, `applied_results.txt`, `banding_results.txt`,
`close_choices.txt`, `debug_report.txt`).

Phase 1 (2026-12-20): the **viewer, live edits and close/apply hand-off** are
implemented in Rust. Phase 2 (2026-12-21): the **whole roll analysis pipeline**
runs in Rust (`nega-debug --analyze`, no Python): vignette estimate, film type,
NN film base, NN crop, B&W neutralization/stock, direct-NN inversion, NN
orientation, scanner-banding analysis on film-scanner rolls (main stripe, faint
per-column pattern, offset columns, per-frame correction applied before crop /
inversion), `negadoctor_results.txt` + debug sessions, plus continuous-edit
durable annotation seeding/persistence when run with `--annotate-apply`. The
Lua `AutoNegadoctor_Rust` action launches that path directly. The Python debug
UI and Python analysis stay untouched as the fallback/reference.

## Build

```powershell
cargo build --release --manifest-path auto_negadoctor_rs/Cargo.toml
# -> auto_negadoctor_rs/target/release/nega-debug.exe
```

Requires a current Rust toolchain (built with rustc 1.100.1, edition 2024).
The repo's `.cargo/config.toml` builds with `-C target-cpu=native` (the binary
is built and run on the same machine); remove that flag if you need a
portable binary. The binary is found automatically by the Lua plugin (release
first, then debug); set `NEGA_RUST_UI` to point at another binary.

## Launching from darktable (Lua)

Two extra actions alongside the existing Python ones:

- **AutoNegadoctor_Rust** — same continuous-edit flow as `AutoNegadoctor`
  (export + analyze + open the UI blocking; on close the finish dialog chooses
  whether to apply the edits to darktable and whether to delete the temp
  folder). Launches `nega-debug --analyze --annotate-apply <tifs...>` directly
  (Rust analysis, durable annotation seeding/persistence, Rust UI).
- **AutoNegadoctor_Rust_Apply_From_Folder** — same as
  `AutoNegadoctor_Apply_From_Folder` (pick a saved ground-truth folder, review,
  apply its annotations to the selected images), launching
  `nega-debug --choose-dir --apply`.

The existing `AutoNegadoctor` / `AutoNegadoctor_Apply_From_Folder` actions
still launch the Python UI.

## Command line

```
nega-debug <session_dir> [--apply]
nega-debug --choose-dir [--apply]
nega-debug --render <session_dir> <stem> <out.png> [--compare-default] [--negative]
nega-debug --headless-apply <session_dir>
nega-debug --check <session_dir>
nega-debug --nn-check <session_dir>
nega-debug --nn-predict <session_dir> <stem> [--border l,t,r,b] [--dmin r,g,b]
nega-debug --film-base-check <session_dir>
nega-debug --film-base-predict <session_dir> [--model NAME] [--bw 0|1]
nega-debug --crop-check <session_dir> [--model NAME]
nega-debug --crop-predict <session_dir> [--model NAME]
nega-debug --orientation-check <session_dir> [--model NAME]
nega-debug --banding-analyse <out.json> <image>...
nega-debug --review <calibration_session_dir> [roll_id]
nega-debug --analyze [--preset NAME] [--bw-mode auto|on|off] <image>...
nega-debug --analyze [--preset NAME] [--bw-mode auto|on|off] --annotate-apply <image>...
nega-debug --analyze [--preset NAME] [--bw-mode auto|on|off] --ui <image>...
```

- `<session_dir> [--apply]` — open the UI on a session folder. `--apply` makes
  the close dialog write `close_choices.txt` and (if apply is chosen)
  `applied_results.txt` + `banding_results.txt`. Without `--apply`, closing
  writes `close_choices.txt` (`apply=0`) + annotations + report.
- `--choose-dir [--apply]` — native folder picker (Windows PowerShell WinForms
  `FolderBrowserDialog`), prints `CHOSEN_DIR|<path>` (empty on cancel, no UI
  opens), then opens the UI on the chosen folder.
- `--render` — render one frame to PNG (for parity/render checks); prints
  `rendered <stem> WxH -> <out.png>`.
- `--headless-apply` — no GUI: save annotations, write `applied_results.txt`
  (+ banding results), debug report, print the output paths.
- `--check` — print session parse summary (stems, params, rects, shown base).
- `--nn-check` — re-run the direct-NN inversion on every frame of a session
  that carries an `inversion_nn` record and compare with its stored params
  (parity check of the Rust port; prints per-frame maxdiff).
- `--nn-predict` — print one frame's direct-NN predicted params as JSON
  (optionally with an overridden crop border / Dmin).
- `--film-base-check` / `--film-base-predict` — film-base NN parity check
  against a session's `film_base.nn` record, and raw prediction JSON
  (`--model` override, `--bw 0|1` film type).
- `--crop-check` / `--crop-predict` — crop NN parity check against the stored
  `crop_nn` / `border` records for a whole roll (profiles, ensemble
  distributions, wide-rebate guard, roll-median guard), and prediction JSON
  (`--model` override).
- `--orientation-check` — orientation NN parity check against each frame's
  stored `orientation_nn` record (MobileNet-v3 ONNX backbone + logistic head +
  prior; parity on turn/quarters/p/conf/flag).
- `--banding-analyse <out.json> <image>...` — run the scanner-banding analysis
  (main stripe + faint pattern + offsets) on the given exports, reading the
  scanner files from `source_paths.txt` next to them; writes the per-frame
  bands and the roll summary as JSON (parity/debug helper).
- `--review <calibration_session_dir> [roll_id]` — open the Rust UI in
  calibration-review mode for a finished calibration session: creates a temp
  review dir (meta-only `review_meta.json`), builds the first roll in-window
  (`review_build.rs`: two Rust pipeline passes, fitted model/tuning vs base
  preset, GT from the roll's newest saved session `shown` records), and removes
  the temp dir on exit.
- `--analyze` — run the roll analysis in Rust: preset via `--preset` / 
  `$NEGA_PRESET` / `presets/active.txt` / `default`; `--bw-mode auto|on|off`;
  writes `negadoctor_results.txt` + `{stem}_debug_nega.json` in the images'
  folder (or pass a directory as the only image to analyze its TIFF/JPEG files,
  sorted). With `--annotate-apply`: seed durable annotations (sidecars /
  `applied_state.txt`), analyze, open the UI blocking with apply, persist
  durable annotations, print `APPLIED_RESULTS_READY`. With `--ui`: analyze then
  open the UI without apply.

### Test hook

`NEGA_UI_AUTOCLOSE=<mode>` (mirrors Python's `CLOSE_DIALOG_AUTOCONFIRM`):
after the first frame has rendered (or failed), the UI closes itself like the
close dialog would and writes the hand-off files. Values: `discard` / `0` /
`no` → close without apply; `delete` → apply + delete temp (when enabled);
anything else (e.g. `apply` / `1`) → apply. Used by
`tests/smoke_bridge.py`.
`NEGA_UI_AUTOSWITCH_PRESET=<label>` selects a preset once the first frame has
rendered (exercise re-analysis before auto-close);
`NEGA_UI_TEST_UPDATE_BANDING=1` triggers Update scanner banding fix;
`NEGA_UI_TEST_SAVE_GT=<name>` runs Save as new GT session;
`NEGA_UI_TEST_REVIEW_SOURCE=<fitted|gt|live>` switches the review source once.
Used by the smoke tests.

## What works in Phase 1

- Shared session model: reads the same `*_debug_nega.json` +
  `*_annotations.json`; writes Python-compatible outputs. Verified on GT
  fixtures and a synthetic roll: `applied_results.txt` and
  `debug_report.txt` equal Python's (volatile `Generated`/`Export dir` lines
  aside), `banding_results.txt` equal where present.
- Live rendering matches Python's `render_negadoctor_srgb8` exactly (linear
  Rec2020 loading via TIFF ICC, vignette, scanner-banding gain field,
  working→sRGB colorout, B&W stock/neutral handling).
- Viewer: frame strip with thumbnails (rendered automatically for every frame
  in the background at open, like Python's `load_thumbnails_batched`, then
  refreshed on re-analysis / review-source switches and by each visited
  frame's live render), zoom/pan/wheel, histogram, pipette, crop/film-base
  markers, orientation turning, vignette/banding/negative/compare-default
  toggles.
- Menu bar matching Python's skeleton: **View** (view toggles, crop-view radio,
  review-source radio, histogram, clip overlay, fit/zoom, markers, display
  color management), **Select** (film base, print params, crop, clear),
  **Adjust** (brighter/darker, orientation, global base, film type, look
  copy/paste/reset, snapshots, faint-band strength), **Ground truth**
  (Save as ground-truth roll from a fresh session; Save as new / Update
  banding on saved sessions), **Navigate**, and **Help**
  (Marker legend / Mouse & keyboard shortcuts popups). The same shortcuts are
  bound: Space/B, G/O, 0/4/5/6/7/9, 1/8, C, T, H, F, +/- and arrow pan alongside
  the existing V/X/N/K/R/M/L/P/S/Z/D keys.
- Analysis progress: the Rust pipeline reports weighted per-frame ticks (same
  cost ratios as Python's `_Progress`) as `PROGRESS|done|total` (Lua now prints
  the percentage), and the UI overlay draws the centered label + bar + `NN%`
  while a preset/film-type re-analysis or review-roll build runs.
- Preset results are cached per (dropdown label, film base) in memory like
  Python's `_preset_cache`, seeded with the loaded export's own preset, so
  switching A -> B -> A is instant; film-type switches and review roll switches
  clear the cache. `(as exported)` restores the pristine export when the film
  base matches (or serves its cached re-analysis otherwise). A system symbol
  font fallback (Segoe UI Symbol / DejaVu Sans on Windows, DejaVu Sans or
  Noto Symbols on Linux, Apple Symbols on macOS; `NEGA_UI_FONT=<path>` overrides)
  is added to egui's font families so UI symbols render instead of empty boxes.
- Live edits: print sliders (`D_max`, `offset`, `black`, `gamma`, `soft_clip`,
  `exposure`), shadows/highlights wb wheels + RGB drag values, film-base
  rectangle pick (sampled on the loaded negative), global film-base override
  preview/set/clear, crop rectangle, scanner-banding faint-pattern strength,
  orientation turns, notes, copy/paste look, brighter/darker, per-frame reset.
- Close hand-off: finish dialog (Apply / Delete temp), `close_choices.txt`,
  `applied_results.txt` (normalized crop, flip fields, params hex),
  `banding_results.txt`, annotations with `shown` records, `debug_report.txt`.
- Saved ground-truth sessions (`gt_session.json` in the folder) are
  **read-only**: the UI edits a temp working copy under
  `%TEMP%/negadoctor_rs_gt_edit/…` and hands `close_choices.txt` /
  `applied_results.txt` / `banding_results.txt` to the opened folder; the GT
  files stay byte-identical and the working copy is removed on exit.
- Missing `negative_path`s are relocated like Python's
  `_relocate_negatives`: `<stem>.{tif,tiff,jpg,jpeg}` in the session folder
  and up to 3 parent folders (so re-opened GT sessions find the roll TIFFs).

## UI status

- **Analysis in Rust** (`--analyze`), no Python involved.
- **Implemented UI extras:** analysis-crop mask views (`M`: normal / rejected
  red tint / hide rejected; hide honors the crop correction), clipping
  indication (`L`: red/blue overlay + toolbar percentages), snapshots (`S` take
  / `Z` restore / `D` compare frozen render), **preset dropdown + background
  re-analysis** (runs the Rust pipeline under the chosen preset, `--bw-mode`
  follows the film-type selector, preserves a saved GT session's approved
  film base / crop / look / orientation as overrides, persists the switched
  session, `(as exported)` restores the original analysis), **film-type
  selector** (Auto / Colour / B&W; re-analyzes), **Save as new GT session**
  (sibling session from the working copy with a fresh manifest; opened session
  untouched, window re-points at the new session), **Update scanner banding
  fix** (re-runs the preset with today's analysis keeping the approved picture),
  and **monitor ICC display color management** (`P` / toolbar toggle; matrix +
  TRC monitor profiles, with a Windows mscms fallback for LUT-only profiles,
  `NEGA_DISPLAY_ICC=<path>|off`, Windows ICC detection, applied to the
  displayed bitmap/thumbnails only), and **calibration review
  mode** (`--review` / `src/review_build.rs`): builds a review roll from a
  calibration session (`config.json`/`results.json`, model override for the
  trainer kinds, fitted tuning overrides, GT payloads from the newest saved
  session's `shown` records), meta-only sessions build their first roll
  in-window, multi-roll sessions get a roll switcher, `R` / toolbar cycles
  FITTED → GT → live (skipping missing GT frames), and the preset dropdown is
  enabled only on `live` and re-runs the Rust pipeline into each frame's
  `review.live` payload (restoring the saved `live_default` for `default` /
  `(as exported)`).

## Phase 2 (done)

- **Direct-NN reprediction on edited geometry.** A corrected crop or a changed
  film-base rectangle (or global base) re-runs the frame's direct-NN inversion
  in Rust (`src/nn_direct.rs`, port of Python `nn_direct.py`): `nega-debug`
  reads the model named in the frame's `inversion_nn` record
  (`auto_negadoctor/presets/stages/inversion/<name>`) and produces the same
  params as Python's `_nn_repredict` (verified against Python on a synthetic
  roll, maxdiff ≤ 1e-15; including B&W mode). This closes the annotation
  `shown` parity gap on crop-corrected frames.
- **Film-base NN runtime** (`src/film_base.rs`, port of `film_base_nn.py`):
  canonical frame pixels (`frame_pixels`, `roll_cells`, film-type detection),
  the cell-feature MLP ensemble, mode-seeking pooling, bias correction (colour
  and B&W), base mask + display rect. Matches Python bit-for-bit on the
  synthetic colour and B&W rolls (`--film-base-check`, `--film-base-predict`,
  including `bw=True`).
- **Crop NN runtime** (`src/crop_nn.rs`, port of `crop_nn.py`): canonical
  INTER_AREA resample, per-edge 1-D line profiles, dilated residual CNN
  ensemble (GroupNorm / GELU / zero-padded dilated convs), continuous quantile,
  wide-rebate detection + support check, roll-median deep-trim guard,
  degenerate-frame fallback, and colour + mono models. Matches Python's
  stored crop records exactly (borders, margins, spread, sources) on synthetic
  colour, wide-rebate colour, and B&W rolls (`--crop-check` / `--crop-predict`).
- **Orientation NN runtime** (`src/orientation_nn.rs` + `src/onnx.rs`, port of
  `orientation_nn.py`): small positive render, 4 view turns, INTER_AREA input
  resize + ImageNet normalization, embedded minimal ONNX executor for the
  exported MobileNet-v3 backbone (`Conv`/`HardSwish`/`Relu`/`Add`/
  `GlobalAveragePool`/`HardSigmoid`/`Mul`; hand-parsed protobuf, no external
  ONNX crate), adaptive 2×2 pooling, logistic classifier + roll prior. Matches
  Python's stored orientation suggestions (rounded p/conf/turn/flag) on
  synthetic colour + B&W rolls (`--orientation-check`).
- **Roll pipeline in Rust** (`src/pipeline.rs`): preset/stage loading, EXIF
  factors, roll-wide vignette estimation (border mask, radial envelope with
  8/16-bit clip masks excluded, lens spline grid fit + fallback; integer-TIFF
  `source_16bit_tiff` + clamp warning ported), film-type detection, NN film base, NN crop,
  B&W neutralization + adaptive film stock, direct-NN inversion + roll context,
  NN orientation, `negadoctor_results.txt` (incl. lens `params_hex`/gz blob)
  and `{stem}_debug_nega.json` with the constant block. Frame-parallel via
  rayon; matches Python's results/sessions on synthetic colour, vignette and
  B&W rolls.
- **Continuous edit in Rust** (`src/durable.rs`): seeds session annotations
  from durable sidecars (XMP/flip stamp checks) or reconstructs them from
  `applied_state.txt` XMP params/crop, and persists annotations back to the
  durable sidecars stamped with the close-dialog outcome (`xmp_negadoctor` /
  `xmp_flip`).
- **Scanner-banding analysis** (`src/banding_analysis.rs` + `src/banding.rs`,
  port of `banding.py` + the analysis side of `banding_pattern.py`): on
  film-scanner rolls (no shutter time in the EXIF) the pipeline finds the roll's
  main stripe from the exports' profiles, measures it on the scanner files
  (`source_paths.txt`), fits the faint per-sensor-column pattern (joint
  roll/near-frame templates, registration, own split-half part, offset columns),
  sets `export_mirrored` / `rows_mirrored` from `orientation_state.txt`, applies
  the combined gain field to the loaded negative before crop + inversion, and
  writes `banding_roll` + per-frame `banding` (with `pattern`) to the debug
  sessions; the UI's existing `banding_results.txt` hand-off writes the PFM
  masks + rasterfile/exposure/blend params. Matches Python on a synthetic
  scanner roll (bands, pattern rms/mix/corr, offsets, flags) and on
  `test_banding_pattern`-style synthetic rolls (offsets, registration).
- **Lua direct Rust path:** `AutoNegadoctor_Rust` now runs
  `nega-debug --analyze --annotate-apply` directly; Python is not launched.
- **UI extras:** analysis-crop mask views (`M`: normal / red tint on rejected
  outside-border area / hide rejected black; hide uses the crop correction
  when present, else the auto border), clipping indication (`L`: red/blue
  overlay, any-channel == 255 / all-channel == 0 thresholds, toolbar
  percentages, histogram restricted to content in hide-rejected mode), and
  session-scoped snapshots (`S` take, `Z` restore the 5 snapshot annotation
  fields, `D` A/B compare against the frozen render params).

## Known limitations / next

- Display ICC color management supports matrix/TRC monitor profiles; on
  Windows, LUT-only profiles use the system colour engine (`mscms`) fallback
  (non-Windows LUT-only profiles fall back to un-managed sRGB).

## Tests

`auto_negadoctor_rs/tests/smoke_bridge.py` (run from the repo root with the
uv environment):

```powershell
uv run python auto_negadoctor_rs/tests/smoke_bridge.py
```

It builds a tiny synthetic colour roll, runs the real
`nega-debug --analyze --annotate-apply` flow through the Rust UI
(`NEGA_UI_AUTOCLOSE=apply`), compares `applied_results.txt`,
`debug_report.txt` and annotation `shown` params with Python's debug UI
(untouched, plus corrected crop / film-base / global-base edits through the
Rust direct-NN repredict), runs `--nn-check` for the direct-NN port parity,
`--film-base-check`/`--film-base-predict` for the film-base NN port parity
(colour + B&W), `--crop-check`/`--crop-predict` for the crop NN port parity
(colour, wide-rebate guard, mono B&W roll), `--orientation-check` for the
orientation NN port parity, `--analyze` / `--analyze --annotate-apply` for the
Rust roll pipeline (results + sessions + direct apply flow vs Python), a
synthetic film-scanner roll for scanner-banding analysis parity (stripe, faint
pattern, offset columns, `banding_roll`/`banding` records vs Python, and the
`banding_results.txt` PATTERN/PFM hand-off), preset re-analysis parity + Save as
new GT session (working-copy save, old session untouched), and checks the
read-only GT session working-copy/hand-off/relocation behavior.
