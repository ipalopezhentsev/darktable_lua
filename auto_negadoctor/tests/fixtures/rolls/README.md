# fixtures/rolls — per-roll annotation + image fixtures

Each annotated film roll has ONE folder here, named by its roll id
(e.g. `2512-2601-1/`, `2510-11-1/`). The folder holds **everything** for that
roll together:

```
fixtures/rolls/<roll_id>/
    exif_params.txt                 (tracked)  per-frame EXIF for exposure comp
    DSC_0001.tif ... DSC_00NN.tif   (gitignored) linear-Rec2020 float exports
    <session>/                                 one or more annotation sessions
        DSC_0001_annotations.json   (tracked)
        ...
```

A roll whose **film base** you approved but whose crops / look you haven't
marked goes to [`../film_base_rolls/`](../film_base_rolls/README.md) instead:
only the film-base calibration kinds read it, so it can't feed partial crop or
inversion ground truth into the other kinds.

The roll id is the folder name, so there is **no `roll.txt`** anymore — a stem
that collides across rolls (every roll has a `DSC_0013`) never cross-contaminates
because `run_quality_tests.discover_rolls()` hands each roll only its own
fixtures. Annotation sessions may be dated subfolders (multiple per stem, e.g.
`2026-06-11_taste/`, `2026-06-13_wb_print_roll/`) or a flat set of
`*_annotations.json` directly in the roll folder — both are gathered with
`rglob`.

## Images are NOT committed

The linear-Rec2020 float TIFFs are heavy (~1.2 GB/roll at 2000px; float photo
data does not compress) and are **regenerable from the source raws**, so
`*.tif` under `fixtures/rolls/` is `.gitignore`d. Only the annotations and
`exif_params.txt` are tracked.

Detection is **resolution-independent** (every size-dependent constant is a
fraction of the frame; annotation coords are normalized fractions), so any
export width works — 1000px, 2000px, etc.

## Repopulating a roll's images after a fresh checkout

1. In darktable, select the roll (the uninverted scans).
2. Run **AutoNegadoctor in-place (keep temp folder)** (or the Debug action).
3. Copy the resulting `*.tif` files **and** `exif_params.txt` from the temp
   folder (`%TEMP%/darktable_autonegadoctor_<timestamp>/`) into the roll's
   folder here (`fixtures/rolls/<roll_id>/`).

Until a roll has local TIFFs, `run_quality_tests.py` simply skips it (it only
runs rolls that have images). With no rolls populated at all, the suite SKIPs
with a message pointing here, and `calibrate_scene_tuning.py` SKIPs.

## Adding a new annotated roll

Step by step — marking it in darktable, the files and where they go, then
retraining vignette → NN film base → NN crop → direct NN inversion on it:
[`../../../docs/adding_a_gt_roll.md`](../../../docs/adding_a_gt_roll.md).

In short:
1. Mark the roll in the debug UI, fixing only what is wrong.
2. Use **Ground truth → Save as ground-truth roll…** there (or
   `tests/add_gt_roll.py <temp folder>`). It hard-links the TIFFs and puts
   `exif_params.txt` + `source_paths.txt` into `fixtures/rolls/<roll_id>/`, and
   copies the `*_annotations.json` + `*_debug_nega.json` files into a session
   subfolder.
3. Check it any time with `uv run python auto_negadoctor/tests/check_gt_rolls.py <roll_id>`.
4. Retrain with the calibration manager's config **retrain_chain** (Configs →
   its own group; `tests/retrain_chain.py`).

The regression / tuning utilities pick the roll up automatically — they iterate
over every roll folder that has local images.

**Untouched = approved.** A session saved that way carries `gt_session.json`
(`{"reviewed": ["film_base", "crop", "look"]}`), plus every frame's
`*_debug_nega.json` and an `*_annotations.json` (empty for an untouched frame).
For each reviewed kind, a frame without an edit counts as correct as the UI
showed it: its stored auto crop (`border`), its auto look (the stored params),
the session's film base. The last session (by name) wins for what it reviewed.

A session folder WITHOUT `gt_session.json` (the legacy layout) keeps the old
meaning: only explicit edits count, plus the base the look was tuned on
(`run_quality_tests.gt_session_reviewed` and the `_load_*` loaders).

The four rolls here were marked in that legacy layout (`correct-crops/` +
`correct-inversion/`). On 2026-12-01 they were converted to one saved session
each, `gt_0_converted_2026-12-01/` (film base + crops + look reviewed), with
identical ground truth. The old folders were removed; they're in git history and
`C:\tmp\gt_legacy_backup_2026-12-01.zip`.

`tests/convert_legacy_gt.py` does such a conversion. It checks it in a temp copy
first, `--write` writes it, and you delete the old folders afterwards. See
[`../../../docs/adding_a_gt_roll.md`](../../../docs/adding_a_gt_roll.md)
"Converting the older rolls".

## These annotations are the calibration ground truth

The annotations here are the fixed ground truth that the **recorded calibration
sessions** (`tests/calibrations/`, spec 05) tune the algorithm toward. Run them
with `tests/run_calibration.py`; each session records its inputs, its
algorithm-independent closeness metric, and its results in a dated folder. See
[../../calibrations/README.md](../../calibrations/README.md). All three
calibration kinds (crop, vignette, inversion) derive what they need from the
roll's local TIFFs — there are no extra hand-produced fixture files.
