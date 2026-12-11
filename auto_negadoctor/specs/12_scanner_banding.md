# 12 — Scanner banding (2026-12-11)

`banding.py` + `auto_negadoctor.scanner_banding` + the Lua apply
(`apply_banding`) + the debug UI's K toggle.

## The defect

The user (roll 2208-1, scanned on a PrimeFilm XEs film scanner): every frame has
vertical lines (landscape orientation) at exactly the same places. "Sometimes
the scanner heals and some frames have it a bit different." DSLR scans never
have it. The user asked for a darktable mask that lifts the band's darkness so
that it blends in with the pixels around it.

What the scanner files show (2208-1, 38 frames, `banding_roll`):

- **One stripe**, at 67.4% of the long side as scanned (fold 0.3264 = 1 − u;
  the 4 portrait frames show it at 32.5–32.9%, i.e. turned the other way).
  It is ~0.55% of the long side wide, a flat top with a ramp each side,
  slightly asymmetric. The correction reaches ~1% of the long side
  (`SUPPORT_FRAC` + `TAPER_FRAC` each side).
- **Brighter in the negative** (a gain > 1), peak **3.7–8.4%** per frame
  (median ~6.9%). In the inverted picture that is a dark line: R −10…−17,
  G −5…−13, B −2…−7 of 255 sRGB levels on the measured frames.
- **Where it sits moves with the frame**: 66.7–68.0% of the long side, because
  the scanner crops each frame itself. There are 17 sizes in 38 frames;
  raw0000 is 7036x4771 (a double-resolution scan), the others 3508–3572 x
  2383–2386.
- **A gain**: the same ratio at every brightness (no trend over the rows'
  levels) and about the same in R and G. B is 2–15% stronger
  (`band_linearity_real.py`, 5 frames). One exposure gain therefore removes
  it; blue's extra share leaves ≤ 1.4 levels in the positive (below).
- No frame of 2208-1 "healed" (all 38 corrected). The code handles it: a frame
  whose band needs < 1% gain (`MIN_GAIN`) gets nothing.

## Where it is looked for

Only on rolls that are **not camera scans** (`camera_scan`: no frame's EXIF has
a shutter time). This is the same switch as the vignette fallback (see
CLAUDE.md "Film-scanner rolls"). A camera roll gets no `banding_roll`, no
`banding_results.txt`, and the Lua side changes nothing.

## Detection (`banding.py` §1–2)

1. **Exports** (stage A, already decoded): `frame_profile` = the high-pass log
   luminance along the long side, median over the short side. Its ≤ 6
   strongest peaks above `PEAK_MIN` (0.8%, ≥ 3% from the ends) are kept.
2. **The roll decides** (`roll_consensus`): a peak at the same FOLDED position
   (min(u, 1 − u): frames may be turned 180° or mirrored), of the same sign,
   within `CONSENSUS_TOL_FRAC` (1.2%), in ≥ 40% of the frames and ≥ 3 frames.
   A scene line never sits at one place across a roll (the synthetic test's
   scene lines find nothing).
3. **Scanner files**, at full resolution (`source_paths.txt` → the TIFF
   darktable imported; ~3 s a roll, cached across re-analyses by
   candidates + each file's size and mtime):
   - Each row of a strip around the band is divided by the straight line
     through its flanks (0.7–2% of the long side out). That gives the band's
     ratio profile.
   - **Only the smooth rows count** (`_clean_rows`, since the same day, see
     "A busy scene beside the band"). Rows are averaged in groups of
     `GROUP_FRAC` (0.5% of the short side), so grain averages out while a
     scene edge stays. A group's texture is the spread of its ratio BESIDE
     the band: outside the band's reach, inside the window. Smooth means at
     most `CLEAN_TEX_REL` (1.5) × the frame's 10th percentile, or below
     `CLEAN_TEX_ABS` (1%). With fewer than `CLEAN_MIN_FRAC` (5%) smooth rows,
     all rows count. The frame's profile is the median over the smooth rows.
   - The first look (the strip's peak over all rows) is then **looked for
     again** on that profile (`relocate`): the strongest point of the band's
     sign within the roll's tolerance, after a box of the band's width.
   - The roll's TEMPLATE is the median of the frames' profiles, aligned to a
     quarter pixel, in the direction most frames show it.
   - Each frame then gets its own position (aligned to the template) and
     strength. The strength is the median over the smooth rows' flatter half,
     so a scene edge can't inflate it.
   - A file whose short/long ratio differs from its export's by > 2%, or
     which is smaller than the export, is skipped (`source_mismatch`). It
     can't be the file the export was made from: e.g. OpenCV reads a NEF's
     small embedded thumbnail, should a camera roll ever be taken for a
     scanner roll.
4. Every frame's result is a band dict in **source pixels**: axis (the band's
   normal), n, w, h, pos, amp, `j0` + `gain` (the needed gain per source
   pixel), ev, sign, fold. Also `export_mirrored`: whether the export runs the
   normal the other way. It comes from the frame's base orientation code
   (`orientation_state.txt`), else from where the export shows the band.

All sizes are fractions of the long side; `test_banding` checks an exact 2x
copy of the roll (positions scale 2x within 0.6 px at 2x, strengths within 3%).

## The analysis sees the corrected negative

`scanner_banding` multiplies each corrected frame's cached decode by the band's
gain resampled onto the export (`export_gain`):
- darktable's lanczos3 export resampling (interpolation.c);
- the scale darktable really used (`export_scale`: imageio.c floors
  scale × size, so a 2000 px target can come out 1999 px, and ne / n is then
  not the scale).

So the NN crop and the direct NN inversion (stages B1–B2) never see the band.
`load_frame(path, vignette, banding)` does the same for every later load
(debug UI renders, the NN re-run on a crop edit, apply-back's
`_corrected_params`, the `shown` record). The session stores `banding` per
frame and `banding_roll` (the roll's summary).

## The darktable correction (`banding.py` §4, `design`)

- **One exposure instance of ours per frame**: multi_name
  `auto_negadoctor banding`, exposure v7 manual, black 0, EV = log2 of the
  extreme gain needed, no compensation.
- **Why exposure**: in iop order v4 it runs after flip and before input colour.
  It scales the file's own values, where the band is a pure gain, before
  negadoctor's log.
- **The mask**: a drawn mask (blend v14, RGB scene, normal, 100%). Per pixel it
  is the fraction of that EV the pixel needs, (1 − gain) / (1 − g_ext),
  quantized to `LEVELS` = 12.
  - It is a SUM group of path rectangles, one per level run, spanning the whole
    frame (+10%) across the band. 2208-1: 49 forms a frame.
  - Each run is half a plain rectangle and half a "shrunk" one: the
    intersection of two inverted half-planes. darktable's path rasterizer
    covers `floor(a) … floor(b) + 1` for a rectangle [a, b], and the shrunk
    pair `floor(a) + 2 … floor(b) − 1`. Both rules were measured through
    darktable-cli for all 8 flips.
  - Placing each edge accordingly makes the mask **pixel-exact at full
    resolution**: the drawn mask equals the quantized target, so the residual
    is ≤ 1/(2·LEVELS) of the band.
  - At a reduced render scale (darkroom fit-to-screen, small exports) the two
    kinds err in opposite directions, and their mix stays within ~0.3–0.5%.
    darktable-cli at 1200 px wide: a 7% stripe → max 0.6%.
- **The flip**: the rasterizer's rule applies in the frame darktable SHOWS, so
  the design takes the flip code the frame will have after the apply
  (`_shown_flip_code`: our orientation turn, else darktable's current one).
  Unknown = 0. A later turn in darktable moves the edges by at most a pixel at
  full resolution; re-run to redesign.
- **Form ids** are random below darktable's own time-based ids. The names are
  `auto_negadoctor banding k[a|b]`, the outer group named `auto_negadoctor
  banding`.
- Binary layouts are taken from darktable 5.6.2 (the user's version: exposure
  v7, blendop v14, masks v6, iop order v4).

## Hand-off and Lua

`banding_results.txt` is written by the debug UI on close with apply, into
`handoff_dir()` (`_write_banding_results`), only for a scanner roll. Otherwise
a stale file is deleted.

```
BAND|stem|ev=…|w=…|h=…|exposure=<56 hex>|blend=<gz>|forms=N
FORM|stem|id|type|nb|name|points-hex        (N lines, the outer group last)
NOBAND|stem
```

`w x h` is the scanner file the mask was drawn for.

`auto_negadoctor.lua`, Apply (main action + Apply From Folder),
`apply_frame_results`, after the orientation, before the crop:
- **BAND**:
  - The image's size must equal w x h, else "scanner banding fix NOT
    applied" (warning, `band_skipped`).
  - A new exposure history entry at our instance's priority: the existing
    one of ours, else max(the user's exposure priorities, 0) + 1. The user's
    own exposure instances are never touched.
  - A masks_history snapshot for the new step: the forms of the latest
    snapshot before it (e.g. auto_retouch's heal forms), minus our old forms,
    plus ours (`banding_snapshot_rows`; darktable's snapshots are cumulative
    per step).
  - The instance is listed in `iop_order_list`. The built-in v4 template is
    written out when the XMP has none (`dt_utils.add_instance_to_iop_order`).
  - A re-run replaces ours: same instance, no stale forms.
- **NOBAND**: when an active instance of ours exists, a disabled entry
  (`band_off`). Otherwise nothing.
- Summary: "; scanner banding: N fixed, N turned off, N NOT fixed".

The **clean analysis export** always disables our instance
(`clean_export_xmp`). The **export fingerprint** is taken on
`xmp_without_banding(clean)`: our entries, their snapshots' rows and our named
rows removed. `dt_utils.insert_masks_rows` / `drop_masks_rows` are exact byte
inverses, so applying the fix never forces a re-export.

**Remove** (`AutoNegadoctor_Remove`): our exposure entries (by multi_name), our
forms in every snapshot, and our iop_order pair. The summary counts "N banding".

Shared Lua helpers moved to `common/dt_utils.lua` (also used by auto_retouch):
`insert_masks_rows`, `drop_masks_rows`, `find_max_multi_priority`,
`IOP_ORDER_TEMPLATES`, `add_instance_to_iop_order`,
`remove_instance_from_iop_order`.

## Debug UI

- **K** (View menu, toolbar "Banding fix ✓/✗", shown only on a roll with bands)
  shows the frames with / without the fix. It is the view only: darktable
  gets the fix on apply either way.
- The status strip says "scanner banding fixed (1 stripe, up to 7.4%; K:
  before)", or why a frame got none (healed / skipped).
- The info panel lists the roll's bands and the frame's.

## Verification (2208-1, temp copies only)

The steps, all on temp copies:
- the debug UI ran in run + apply mode on a hard-linked copy of the export:
  38/38 frames, 28.8 s, all 38 fixed;
- Apply From Folder (lua54.dll, darktable stubbed) wrote the fix into COPIES
  of 5 frames' real XMPs;
- darktable-cli 5.6.2 rendered COPIES of the scanner TIFFs, with and without
  our instance.

**Negative** (negadoctor off), the band measured with its own shape (1 = the
band as found on the scan, 0 = gone; `band_fit_real.py`):

| frame | band peak | without ours | with ours | left at the peak |
|---|---|---|---|---|
| raw0000 | 7.4% | +0.998 | −0.003 | 0.02% |
| raw0013 | 8.4% | +1.013 | −0.002 | 0.02% |
| raw0026 | 4.3% | +0.955 | −0.029 | 0.13% |
| raw0031 | 6.4% | +1.002 | −0.004 | 0.03% |
| raw0032 | 3.7% | +0.892 | −0.117 | 0.43% |

**Positive** (the frame's applied negadoctor on, sRGB; `band_positive_real.py`):
the line's depth at its peak in 8-bit levels.

| frame | level | without ours (R G B) | with ours (R G B) |
|---|---|---|---|
| raw0000 | 89 | −16.4 −11.2 −6.8 | −0.8 −0.2 −0.7 |
| raw0013 | 70 | −16.7 −12.9 +0.4 | −0.4 −1.9 +1.4 |
| raw0026 | 30 | −5.5 −4.3 +0.0 | +1.9 +0.9 +0.3 |
| raw0031 | 207 | −10.3 −5.0 −6.5 | +0.1 −0.0 −0.8 |
| raw0032 | 131 | −7.2 −3.1 −1.8 | −0.7 +1.6 +0.0 |

The weak bands (raw0026, raw0032: ~4%) measure noisier, because the scene
dominates the fit there.

A first check, the strip's ratio to its flank line, showed raw0026 / raw0032
"unchanged". That metric was fooled by scene gradients next to the band: the
on/off render ratio equalled the designed gain exactly (raw0013 at its peak
0.9284 rendered vs 0.9272 designed; 1.0 away from the band).

## A busy scene beside the band (raw0011, raw0014; 2026-12-11)

The user's review of the first version: every frame looked right except
raw0011 (a line left in the sky) and raw0014 (on a wall), while frames with a
similar sky were fine.

- **What was special:** the scene right beside the band. raw0011 has trees
  next to it on the lower part of the frame. raw0014 has a wall edge (a
  pilaster) running along it in the middle.
- **What it did:** each frame's profile was the median over ALL rows of the
  scanner file, so the scene shifted the profile. The position landed off the
  band: raw0011 by 0.16% of the long side (5.5 of 3536 px), raw0014 by 0.07%
  (2.6 of 3544 px). The template alignment searches only ±3 reference pixels, so it
  could not pull it back.
- **What it left:** the correction sat beside the band. Half of the line
  stayed dark, and the other half turned light: a two-tone line, visible in
  smooth sky / wall. In the positive (8-bit, the smoothest 30% of row groups),
  the worst level left was R/G/B 11.9 / 5.7 / 6.7 on raw0011 and
  10.5 / 6.5 / 8.6 on raw0014.
- **The fix:** the smooth rows decide (Detection §3).
  - The band's position per sixth of its length, on the smooth rows of the
    sky blocks, agrees within ±0.6 px. The band is straight, and the new
    positions sit on it.
  - What is left in the positive: raw0011 2.0 / 0.9 / 2.7, raw0014
    5.2 / 2.9 / 2.3. On raw0014 the rest is the pilaster's edge itself: the
    rows across the band in the sky above it are within ±5 levels, where the
    old fix left −7 / +12.
- **Other frames:** most moved by under 0.5 px, with the same residual
  (±1 level). The frames on busy scenes moved more:
  - raw0027 +2.0 px: 11.7 → 6.3;
  - raw0035 +1.7 px: R 8.0 → 3.0, G/B 2.6 / 2.0 → 4.5 / 4.2;
  - raw0028 +0.9 px: 9.4 → 7.0;
  - raw0013: 10.1 → 11.4.

  These residuals are mostly scene (foliage, bricks, fabric). Contact sheets at
  2–4x show no line on them, before or after.
- Scripts (scratch): `band_eval_roll.py` (re-analysis + the negative per
  block), `band_pos_eval.py` (the positive, no fix / old / new),
  `band_pos_profile.py` (the positive's column profiles per block),
  `band_tilt.py` (the band's position per block), `band_sheet.py` (contact
  sheets).

## Tests

- `tests/test_banding.py` (fixture-free synthetic scanner roll; darktable-cli
  part SKIPPED when absent): detection (not the scene's lines; a healed frame;
  a roll without a stripe), a busy scene beside the stripe on 75% of one
  frame's rows (position within 0.5 px of the other frames', its file flat
  within 0.8%; self-test: with every row counted it is off by pixels), a
  source that isn't the export's file,
  `auto_negadoctor.scanner_banding` itself (source_paths.txt, a roll without
  an orientation_state.txt — that crashed until 2026-12-11 — the corrected
  decodes, the cache), resolution invariance, the mask design vs the rasterizer for all 8 flips
  (full resolution exact, half scale within 2%), the encoders, `apply_lin`
  (the preview, incl. `export_scale`), and darktable-cli flattening a stripe
  (full resolution, flip 6, 1200 px wide).
- `tests/test_lua_plugin.py`: the dt_utils masks / iop helpers, the Lua apply /
  re-run / NOBAND / size skip / user exposure instances / retouch forms
  carried / fingerprint / Remove / Apply From Folder, and darktable-cli on the
  Lua-written XMP.
- `tests/smoke_debug_ui.py` step `banding_toggle`: K on a camera roll, K on a
  scanner roll (injected), the hand-off file. `verify_no_banding_results`: the
  close removes a stale file on a camera roll.

## Limits / open

- The calibration loaders (`nn_direct_dataset`, `crop_nn_dataset`, …) call
  `load_frame` without bands: there is no scanner ground-truth roll. Pass the
  session's `banding` when one is added.
- One gain for all channels: blue's extra 2–15% is left (≤ 1.4 levels in the
  positive above). A per-channel fix would need a channel mixer instance after
  input colour, which is exact only while the input profile is linear Rec2020.
- A frame darktable shows at another size than the scanner file (a different
  file behind the same stem) is skipped with a warning, not fixed.
- A turn in darktable after the apply leaves the edges up to a pixel off at
  full resolution, until the next run.
- More than one band of opposite signs on one frame: only the strongest sign
  is corrected (one exposure instance per frame). Not seen on 2208-1.
