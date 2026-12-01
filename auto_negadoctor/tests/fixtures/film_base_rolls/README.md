# Film-base-only ground-truth rolls

Each folder here is a roll whose **film base** you approved in a debug-UI
session, but which is NOT (yet) crop or inversion ground truth. Only the two
film-base calibration kinds read these folders: `film_base` (the analytical
search's constants) and `film_base_nn` (the NN film base,
[specs/10](../../../specs/10_nn_film_base.md)). The crop, crop_nn, inversion and
NN-inversion kinds never see them, so a half-annotated roll can't feed partial
crop or look ground truth into those.

Layout per roll (the same as `../rolls/<roll>/`):

- `*.tif`: the analysis exports (gitignored).
- `exif_params.txt`: per-frame exposure. The base is compared exposure-normalized.
- `source_paths.txt`: where the raws live.
- `gt_0_converted_2026-12-01/`: every frame's `*_annotations.json` +
  `*_debug_nega.json` + `gt_session.json` (film base reviewed). Converted on
  2026-12-01 from the `darktable-session/` folder first copied from that run's
  darktable temp folder, with identical ground truth. That folder was never
  committed; it's in `C:\tmp\gt_legacy_backup_2026-12-01.zip`.

The approved base follows the same rule as for `../rolls/`
(`run_quality_tests._load_gt_film_base`):

1. Your **override** (Adjust → *Set global film base from this frame*) wins.
2. Otherwise the session's stored winner counts as approved when you tuned the
   look on that roll (wb / print edits).

Added 2026-12-01 from the runs of 2026-11-30:

| roll | approved base | session (temp folder) |
|---|---|---|
| 2410-1 | override on DSC_0001 (a thin frame-divider strip; the analytical search picked a scene area on DSC_0030, 0.20 D off) | darktable_autonegadoctor_1796075910 |
| 2406-07-1 | override on DSC_0001 (the analytical's DSC_0002 was 0.007 D off) | darktable_autonegadoctor_1796077666 |
| 2404-06-1 | stored winner (wb / print edits on 2 frames) | darktable_autonegadoctor_1796078477 |
| 2305-1 | stored winner (wb / print edits on 5 frames) | darktable_autonegadoctor_1796079863 |

The TIFFs are hard links to the files in those temp folders. Deleting a temp
folder doesn't free their space while these links exist.

**To promote a roll to full ground truth** (crop + inversion), finish annotating
it in the debug UI and move it to `../rolls/<roll>/`, as that folder's README
describes.
