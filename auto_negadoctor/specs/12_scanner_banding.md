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

## The darktable correction until 2026-12-15 (RETIRED: a drawn mask)

Replaced on 2026-12-16 by the one gain field in a raster mask (see "One
correction"). The code is deleted; this is the record.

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

Since 2026-12-16 the hand-off is PATTERN / NOPATTERN lines only (see "Faint
bands" → "Hand-off + Lua" and "One correction"). The BAND / FORM / NOBAND
format below was the drawn fix's. What still holds: the clean export, the
fingerprint and Remove, for both kinds of instance.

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

## Faint bands (2026-12-15, `banding_pattern.py`)

**The defect.** Besides the main stripe, the user found FAINT bands that the
main fix leaves alone. They have the same vertical structure, and they sit at
the same place on every frame: raw0007 (the dark seat under the armpit),
raw0004 (below), raw0001 + raw0002 (the sky), raw0015 (below). They are a small
gain error per SENSOR COLUMN, per channel:
- about 0.2–0.5% RMS;
- bands about 1–4% of the long side wide;
- aligned on the main stripe (which marks where the scanner's crop put the
  sensor);
- each frame's strength varies, 0.5–1.2× the roll's;
- the shape drifts slowly along the roll (near frames agree best).

It is a GAIN: a per-column offset model fits worse (misfit 15–18 vs 8). The
pattern is essentially rank 1: per-width strengths and extra shared components
(PCA) gained nothing. It is found dynamically on every roll (a roll without it
gets nothing — tested). Nothing is hard-coded: another pattern that develops
later is found the same way.

**The model** (per channel; s = the sensor column = (j − pos)·dir, with dir = −1
when the frame shows the main stripe in its first half):

    log I_f(row, j) = scene(row, j) + e_f(j)
    e_f = w1·T_near,f + w2·T_roll + r_f      (widths < HP_FRAC = 7.3% of n)

- **s in whole sensor pixels** (`align`, `register`): the scanner crops whole
  pixels, so the main stripe sits at the same fraction of a pixel in every
  frame. Each frame's offset is rounded relative to the roll's common phase.
  A frame whose stripe was measured more than half a pixel off is moved by its
  narrow bands: the integer lag (within 0.3% of n) where its profile
  correlates best with the roll's template at widths up to 0.93% of n, the
  mean of 8 stretches' correlations, taken when the sub-pixel peak lies ≥ 0.6
  px off and reaches r ≥ 0.3.
- **the frame's border** (`BORDER_FRAC`, its outer 1% at both ends of n) is
  left out of everything. There the scanner's crop margin / the film edge
  falls off, and it follows the FRAME, not the sensor: on 2208-1 a frame's own
  profile is ~4% RMS at its first column and settles ~0.6% in. Left in, the
  roll's template carried 1.6–3.2% RMS wherever frames' edges fell (0.33%
  elsewhere), its band limit spread that up to ~3.6% into the frames, and
  corrections hit the 3% cap at the frames' edges. A frame's border gets the
  template the other frames' interiors measured there (the same sensor
  columns), and no own part.
- **scene**: a quadratic along each smooth run of a binned row (runs cut at
  9% of n). Only smooth pixels count: local texture ≤ 1.5× the frame's 20th
  percentile, and brighter than 0.03.
- **T_roll**: the joint fit over every frame — the fixed point "T = the median
  over frames of (log value − the scene fitted to log value − T)", solved with
  Anderson acceleration (12 rounds, memory 5). It is band-limited only
  afterwards.
- **T_near**: the median profile of the 8 frames nearest in scan order (plus
  the frame itself).
- **w**: the frame's own mix of the two: ridge least squares of the frame's
  profile (the scene fitted to the data alone) on each template's own profile
  (the template after the same scene fits), both band-passed (widths 0.11–7.3% of n). The
  correction is w × the band-limited templates.
- **r**: what is left on the frame's own smooth areas, in 3 bands of widths
  (split at 0.4% and 1.6% of n). Each band is kept by the share of it that
  repeats in both halves of the frame's rows: the halves' covariance over its
  power. A sensor column's error is in every row; a scene the quadratics
  can't follow is not. In the narrowest band a single column that both
  halves show beyond 6× one half's noise (from the halves' difference), with
  the same sign, was kept whole (`COL_Z`, 2026-12-15 → 12-16: the hot blue
  column, which the band's one gain shrank; removed with the offset term).
  Faded in over 0.5% past the border.
- The result is clipped to ±3% (`MAX_CORR`; 10% from 2026-12-15 to 12-16 for
  the hot blue column, now an offset: see "One correction"). The main stripe's
  own residual reaches ~2.5%. A frame below 0.02% RMS gets nothing.

**Measuring a correction fairly.** Measure the leftover on the CORRECTED data,
with the scene refitted to it. Measuring the uncorrected data with the
prediction subtracted makes any correction of wide bands look harmful: the
scene fit had already absorbed part of them. Also exclude the outer 1% of the
width, where the film edge dominates (raw0026).

**Evidence on 2208-1** (held-out row stripes of every frame, the shipped code;
median frame, % gain RMS left at widths 0.9–3.6% of the long side; n ≈ 3550
sensor columns on this roll):

| | R | G | B |
|---|---|---|---|
| uncorrected | 0.19 | 0.20 | 0.23 |
| with the faint fix | 0.14 | 0.15 | 0.17 |
| measurement noise | 0.14 | 0.14 | 0.16 |

The share of the pattern's energy left (mean over frames: (fixed² − noise²) /
(uncorrected² − noise²); at widths 0.23–0.9% the pattern hardly stands above the noise
estimate, so that width can't be read this way):

| widths | first version (morning) | second pass | shipped (+ border, R / G / B) |
|---|---|---|---|
| < 0.23% (single sensor columns) | 0.59 / 0.58 / 0.58 | 0.19 / 0.25 / 0.33 | 0.17 / 0.21 / 0.29 |
| 0.9–3.6% | 0.36 / 0.45 / 0.40 | 0.31 / 0.32 / 0.27 | 0.27 / 0.30 / 0.27 |
| 3.6–7.3% | 0.15 / 0.21 / 0.32 | 0.10 / 0.02 / 0.14 | < 0 / 0.08 / 0.07 |

- No width band got worse beyond noise (the 3.6–7.3% pattern is 0.03–0.05%
  RMS: G's 0.02 → 0.08 is 0.006 → 0.012% left).
- Mixing in the near template mattered: it fits frames 1–9 best, and the
  whole-roll template frames 10–32. Using the whole-roll template alone put a
  dark band into raw0001's and raw0002's left sky.
- On the user's areas (exploration, held-out rows, green):

  | area | before | after | noise |
  |---|---|---|---|
  | raw0007 seat | 0.55% | 0.03% | 0.03% |
  | raw0001 sky | 0.20–0.23% | 0.10–0.11% | 0.04–0.07% |
  | raw0002 sky | 0.27% | 0.13% | 0.05% |
  | raw0004 ground | 0.27% | 0.15% | 0.16% |

- raw0000 (scanned at twice the resolution: `unit` 2) gains little
  (0.11 → 0.10%) and loses nothing.
- The analysis adds ~28 s per 38-frame roll (8 workers): reading the scanner
  files 6 s, the registration 6 s, the templates 5 s, the per-frame fits
  12 s. It is cached with the main analysis (`_BANDING_CACHE`, keyed with
  `banding_pattern.VERSION`).

**Second pass, the same day: whole pixels and full strength.** The first
version's synthetic test failed: the correction correlated 0.87–0.90 with the
pattern and left 48–51% of it. Three causes, each found and fixed:
- **Frames one pixel apart.** On 2208-1, every frame's narrow bands lagged the
  others' by a constant along the whole sensor (no scale trend), in two groups
  exactly 1 px apart (−0.35 / +0.65). The main stripe sits ~½ px off the pixel
  grid on every frame, and its measured position wobbles by a tenth of a
  pixel: rounding it put half the roll on one side. Snapped to the roll's
  common phase, every frame lines up within ±0.2 px; raw0026 and raw0027
  (stripe measured ~1 px off) are moved by registration. This is what took
  the single-column structure (widths < 0.23%) from 0.59 to ~0.25 of its energy.
- **A band limit inside the fixed point.** The box high-pass is no
  projection: applied inside the alternating fit it moved the fixed point
  itself, to (1 − λ) / (1 − HP·λ) of the truth (λ = the share the scene
  quadratics take). The template came out at 0.85 of the truth. Band-limited
  only afterwards (plain iteration then converges slowly — 0.95 after 24
  rounds — hence Anderson): 0.95.
- **The mix iterated against "data − w × template".** Each round converges
  only as fast as the scene's share falls, so 4 rounds left w ~20% low. The
  regression on the templates' own residualized profiles gets it in one step.
- Tried and rejected: a Wiener gain per band from the rows' scatter (the
  standard error). At widths 0.9–3.6% it took the scene the quadratics can't follow
  for pattern, and the held-out rows kept 0.52–0.55 of the pattern's energy
  instead of 0.33–0.36. The split-half gain (shipped) is better than both at
  every width.

**Third pass: the frames' edges, and a hot blue column.** Looking at the
shipped corrections on 2208-1 (not only at the held-out interior, where the
evaluation looks), many frames hit the 3% cap at their first or last
columns, and the roll's template measured 0.61% RMS against the frames'
0.2–0.5%.
- **The frame edges were in the templates.** Each frame's own profile is
  ~4% RMS at its first column and settles ~0.6% in: the scanner's crop margin
  / the film edge, which the scene quadratics can't follow. It follows the
  frame: the frames' edges fall at different sensor columns (crop widths
  3508–3572), and where a column is interior to the other frames the
  template there is ordinary. But the template took those edges in: 1.6–3.2%
  RMS on the columns where some frame's outer 1% fell, against 0.33%
  elsewhere, and its band limit spread that ~3.6% of the width into every
  frame. Fixed by `BORDER_FRAC` (above): the template's RMS fell to
  0.29 / 0.30 / 0.40%, and the held-out leftover improved at every width
  (table above). The synthetic roll now has such a margin on every frame.
  Without `BORDER_FRAC` the roll WITHOUT a pattern gets 0.07% RMS of
  "bands" on all 12 frames (`test_no_pattern` allows 0.05%); with it, none.
  The price: a frame's outer 1% gets only the other frames' template, no own
  part (that part of the frame's data is the margin, on 2208-1).
- **A hot blue column.** One blue sensor column, 29% of the long side from
  the main stripe (toward the frames' near edge), stands out on the same
  column of every frame that reaches it, wherever the frame's edge is. Its
  excess over the neighbouring columns is an ADDITIVE OFFSET, not a gain:
  fitted along each frame's rows (40 slices; excess = a + k × the
  neighbours' value), a = +0.0019 … +0.0031 of full scale on raw0004,
  raw0025, raw0030, raw0031 and raw0037, k ≈ 0 (−0.03 … +0.03), and the
  relative excess falls where the blue is brighter (correlation −0.5 …
  −0.8). So it reads ~1–2% in bright blue (thin negative: the positive's
  shadows) and up to ~12% in dark blue (dense negative: skies) — the sky of
  raw0025 / raw0030 ~8–10%, their ground below it 2–4%, raw0031 / raw0037
  (dark along the whole column) ~10–12%. It neither grows along the roll
  nor flickers: I first read it that way from the per-frame strengths; the
  user asked whether it wasn't just the light in the scene, and it is. The
  picture with the fits: scratchpad `blue_column_2208-1.png` (private
  frames; not in the repo).
  A per-column GAIN fits it only where the brightness along the column is
  even. Two changes help there: `MAX_CORR` 3% → 10% (the cap left ~6% of it
  on raw0031 / raw0037) and `COL_Z` (above: the band's one gain had kept
  ~half). raw0031 now gets 8.8% (its data: 9.0%) and raw0037 9.4% (9.6%);
  the rule fires on no other frame or column of the roll. Where the scene
  changes along the column (raw0025, raw0030: sky over ground), the halves
  disagree and it gets about the template's share (1–3%): too little in the
  sky, a little too much on the ground. The right fix is an offset at that
  column: done on 2026-12-16, see "One correction".
- **Gain or offset, every channel, every column** (the user: any channel can
  develop such a column; and is it one model or a fix on top?). Two checks on
  2208-1 (scratch `bp_affine.py`, `bp_affine2.py`, `bp_hotcol.py`):
  - the faint BANDS are gains in all three channels. Each sensor column's
    excess in dark cells vs in bright cells, all frames pooled: slope
    0.6–1.0 at every width (an offset would give 3.1 in R, 4.1 in G, 5.4 in
    B), correlation 0.67–0.97. (A joint fit excess = k + a/I per column is
    ill-conditioned in R and G — their brightness varies too little — so
    compare dark with bright cells instead.)
  - OFFSETS are isolated single columns. Every column vs its neighbours,
    pooled: the blue one (z +15) is the only clear one. A green candidate
    (z +6.4 pooled) flips sign from frame to frame (positive on 59% of
    frames, robust z 2.5): scene, not sensor. The blue one is positive on
    86% of frames, ~+0.0025 of full scale (robust z 12.9).
  - Per-column GAINS at the single-column scale are everywhere (26–33
    columns per channel at z > 6): the faint-band model already carries
    them.
  So an offset belongs in the same per-column model as a second, sparse term
  (per channel; only where the roll shows it), not in a separate mechanism —
  and the stopgaps that push the hot column into the gain (`COL_Z`,
  `MAX_CORR` 10%) would go.
- A green feature 64% of the long side from the stripe (on the other side),
  −0.9 … −2.9% on all 37 frames at distances 1.9–3.5% from their edges, is the
  sensor's too, and was already corrected.

**Where it rides.** `auto_negadoctor.scanner_banding` runs it after the main
analysis, on the frames with a main-stripe fix. A frame whose stripe healed, or
that was skipped, gets no faint fix either.
- Each corrected frame's first band dict carries `pattern`: version, n, `corr`
  (base64 float32 (3, n) log error along the band's normal, in the scanner
  file's columns), rms (%), mix, unit, strength 1.0, `offsets` (offset_rows'
  [{c, j, a, inv}]).
- The roll summary carries `pattern` {corrected, template_rms, skipped,
  offsets}.
- `banding.apply_lin` applies it after the main stripe
  (`banding_pattern.apply_export`: per channel, the gains resampled like the
  main fix). So the crop, the inversion and the debug UI see the corrected
  negative.
- In the preview this is a per-channel gain applied to the Rec2020 export, while
  darktable applies it in the file's RGB (before input colour). The difference
  is second order (gains within ±0.5%).

**darktable: raster masks, not drawn ones.** Each channel needs its own mask,
and the masks vary column by column (drawn rectangles at 12 levels would need
thousands of forms). So the fix is:
- one PFM mask file per frame, next to the scanner file:
  `<stem>.banding-<sha256[:10]>.pfm`, n × 2 pixels (2 × n for a portrait scan;
  n × 25 with an offset column), about 84 KB (n × 2). darktable's rasterfile module caches by its PARAMETERS and never
  re-reads a changed file, so the name carries a hash of the content;
- per channel one rasterfile instance (modes R = 1, G = 2, B = 4);
- per channel one exposure instance masked by it (raster mask, blend mode RGB
  red / green / blue = 0x21–0x23).

Exposure only scales one way, so the gains are made CUT-ONLY per channel:
g = exp(−k·e) / max. The mask is (1 − g) / (1 − g_min) and the EV is
log2 g_min. The instances sit right after the rasterfile module (before flip),
because the mask is in the scanner file's own orientation. All 6 are named
`auto_negadoctor pattern R/G/B`.

**darktable quirk (5.6, measured with darktable-cli).** The raster mask's source
is found by `multi_priority` (`raster_mask_instance`, blend byte 408), and the
wiring is decided while the history loads.
- When our three rasterfile instances are all NEW instances (1, 2, 3 — any
  order, any history order, with or without the user's own instance), the GREEN
  exposure reads the RED mask: the green residual came out as e_G − 1.09·e_R.
- With our red instance = the module's BASE instance (0) and green + blue new,
  every channel is exact. That also holds next to a user's own instance at 1.
- Different mask files per instance don't help (it is not the file cache).
- So the Lua takes rasterfile 0 for red. A frame whose base rasterfile instance
  is the user's own gets no faint fix, with a warning.

**Per-frame strength (debug UI).** A toolbar control "Faint bands [slider] 100%"
appears on a frame that has a pattern.
- 0–200% in 5% steps; the wheel over it steps 5%. The same moves are in Adjust
  → Faint scanner bands (stronger / weaker / back to 100%).
- Stored in the annotations as `banding_strength` (100% = no edit, not stored).
  `_frame_bands` applies it on a copy: the analysis' dicts never change.
- The negative reloads (the `_neg_lin` cache key includes the strength), and
  the thumbnail follows on leaving the frame.
- The status strip says "+ faint bands N%", and the info panel shows the roll's
  template, the frame's RMS and mix, and your strength.
- K turns both fixes off in the view.

**Hand-off + Lua.**
- Per frame `banding_results.txt` holds (since 2026-12-16 the only lines:
  the whole banding fix)
  `PATTERN|stem|w=|h=|pfm=<path>|ev=r,g,b|raster=gz,gz,gz|exposure=hex,hex,hex|blend=hex,hex,hex`
  or `NOPATTERN|stem`. The blend is PLAIN hex, which darktable accepts, so the
  Lua can patch the instance at hex characters 817–824.
- The debug UI writes the mask file at your strength first. 0%, no scanner
  file, or a write error means NOPATTERN — never a fix without its mask file.
- `apply_pattern`, then `retire_drawn_banding` (see "One correction"):
  - priorities: ours are kept across runs; new ones take rasterfile 0 for red,
    then the next free;
  - iop order: our rasterfiles after rasterfile 0, our exposures right after
    them (`dt_utils.add_instance_to_iop_order(…, after_op, after_prio)`);
  - the same settings again write nothing ("same");
  - NOPATTERN = disabled entries;
  - skipped with a warning: another image size, a missing mask file, a base
    instance that is the user's own.
- The clean analysis export disables all 6 (`BANDING_OPS`).
- The fingerprint ignores them (`xmp_without_banding`).
- Remove strips them and their iop pairs. The mask files stay.

**Verified** with darktable-cli on Lua-written XMPs of synthetic scanner files:
a per-channel pattern of ~0.6% comes out flat to 0.002% in every channel, in
landscape (mask n × 2) and in portrait (2 × n).

## One correction: stripe, faint bands and offset columns (2026-12-16)

After the hot blue column turned out to be an offset, the user asked: "why do
you think it's only blue? I think any channel can develop such thing
independently. Also, is it additional fix on top of what we have or it
revolutionizes the whole approach? … So we don't end up with many fixes on top
of each other but get one good algorithm." The choice was "B": (a) offsets in
the per-column model, the stopgaps removed, and (b) the main stripe moved into
the same raster mask, since darktable-cli showed it exact there. Both are done.

**(a) Offset columns, in every channel.** An offset is a second, sparse
per-column term next to the gain. It is found per roll in every channel
(`find_offsets`), taken out of the data before the gain templates are fitted
(`remove_offsets`), and corrected as itself. The stopgaps that pushed the hot
blue column into the gain are gone: `COL_Z` was removed, and `MAX_CORR` is back
from 10% to 3%.
- **Per frame and column** (`offset_fit`): d = value − the median of the
  neighbours at ±2, 3 and 4, fitted as A + k·I over the column's smooth row
  bins (I = the neighbours' value). A is the offset; its standard error comes
  from the fit's residuals. A can only be told from a gain of the column's own
  where the brightness changes along the column (relative std ≥ `OFF_SPREAD`
  3%).
- **Per roll**: each frame counts by 1/se², capped at `OFF_WCAP` = 2× the
  column's median weight. The weighted median is compared with its standard
  error c·√(Σw²·se²)/Σw, where c is the scatter of the standardized residuals
  (at least 1). A column is an offset column when:
  - |z| ≥ `OFF_Z` 5.5;
  - the same sign on ≥ `OFF_SIGN` 85% of the weight;
  - |a| ≥ `OFF_MIN` 1% of the channel's dark level (its 5th percentile).
- Each frame gets the weighted median of its 8 nearest frames in scan order.
  The offset drifts: 2208-1's blue one goes from +0.0018 to +0.0029 along the
  roll.
- **Why weighted.** The first version took a plain median over the frames
  (z = median / (MAD / √count)). On the synthetic test roll, whose scenes change
  little along a column, it found only the green planted column (z −8.1, with
  6 of 12 frames giving a fit) and missed the blue one. On columns without an
  offset it reached |z| 18–58, because the MAD of a few frames can be tiny;
  only the sign and size checks held those back. Weighted by precision, with
  the spread guard at 3%:
  - columns without an offset stay at |z| ≲ 5 (synthetic and 2208-1);
  - the planted columns score 15–17.
- **Why capped.** Uncapped, one very precise frame decides a column. On 2208-1
  blue columns without an offset then reached |z| 7.5–8.1, while their plain
  median was ~0. Capped at 2×, the largest |z| of such columns is R 4.2, G 4.4,
  B 4.9.
- **2208-1** (scratch `bp_off_diag3.py`, read-only):

  | sensor column | channel | a (of full scale) | z | sign share (weight) | of the dark level |
  |---|---|---|---|---|---|
  | +1039 | B | +0.0025 | 17.3 | 0.99 | 6.3% |
  | −1732 | B | −0.0008 | −6.2 | 0.88 | 1.9% |
  | +330 | G | +0.0015 | 6.1 | 0.97 | 1.2% |

  +1039 is the hot blue column. The other two are weak but consistent; the
  plain median gives them −6.4 / +7.8 as well.
- **The row factors** (`offset_rows`). An offset a is the gain 1 − a / V(row):
  it changes down the column with the scene. The scanner file is re-read, and
  each offset column gets `OFF_ROWS` = 25 factors (the median of 1/V over a
  window of rows around each). Each window's value is taken at the window's
  centre and carried to its row along the line through the neighbouring
  windows: the first window is cut by the frame's edge, so its centre sits half
  a window below row 0. Factors are clipped to 0.5–1.5.

**(b) One gain field, one delivery.** The main stripe's drawn-mask exposure
instance is retired.
- **The field** (`banding_pattern.field`): per frame, one gain per file pixel.
  It is the main stripes' gain × exp(−k·e) × (in an offset column) 1 − k·a·inv
  per row block, made cut-only per channel.
- **The mask file**: the field goes into the PFM file. It is n × 2, or n × 25
  with an offset column, and transposed for a portrait scan. The same 3
  rasterfile + 3 exposure instances read it.
- **Strength**: k, the debug UI's strength, scales the faint pattern and the
  offsets. The main stripe is always at full strength.
- **How darktable stretches the mask file**: file row k lands on image row
  k·m/R, linear between, the last row held (measured with darktable-cli). It
  does the same across x for a portrait scan. `apply_export` (the preview)
  models exactly this, and `offset_rows` samples it.
- **No extra masks for offsets.** With 4 or more raster-masked consumers,
  darktable 5.6 wires the middle ones to the same mask (measured). So the
  offsets ride in the 3 masks as row-varying gains.
- **Raster rather than drawn, for the main stripe** (darktable-cli):
  - raster: a 7% stripe → 0.0000 at full resolution, 0.11% at 1200 px wide;
  - drawn: up to 1/(2·12) of the band from its 12 levels, and 0.6% at 1200 px;
  - the raster mask sits in the scanner file's orientation, before flip, so a
    turn in darktable doesn't move it. The drawn design had to know the flip
    the frame would show.
- **Lua.**
  - `parse_banding_results` reads only PATTERN / NOPATTERN lines.
  - A file with BAND / FORM / NOBAND lines (an older debug UI) leaves banding
    untouched, logged: its PATTERN lines carried only the faint bands.
  - `apply_frame_results` applies the PATTERN instances. Then
    `retire_drawn_banding` turns an active drawn instance off (a new disabled
    entry) once the new fix has landed, or on NOPATTERN. A frame the new fix
    skips keeps the old one.
  - The summary adds "(N old stripe fix(es) replaced)".
  - The clean export, the fingerprint and Remove still know the drawn instance
    and its forms.
- **Verified with darktable-cli** on Lua-written XMPs of synthetic scanner
  files: the main stripe (7%), a per-channel pattern (~0.6%) and a blue offset
  column (+0.012 on a ramp 0.12 → 0.62, 2–10% of the value).
  - landscape (mask 2400 × 25) and portrait (25 × 2400): the columns flat to
    ≤ 0.002% in every channel; the offset column ≤ 0.06% on every row (10%
    before);
  - `test_banding`, the stripe alone: 7% → 0.0000 at full resolution (as
    scanned and flip 6), 0.11% at 1200 px wide.
- **A preview bug found on the way: `export_scale`.** The synthetic test's
  preview of the offset columns failed on 2 of 12 frames. `export_scale`
  guessed darktable's export scale as the median of two candidates, and on
  some frame sizes both floored to the export's size (854/1498 · 1498 =
  853.999). The guess was then ~0.4 px off, which a single-column correction
  shows at once; the main stripe's preview (and the analysis' corrected
  decode) carried the same small error. darktable itself was never affected.
  It models the Lua's request: the longest side capped at W (2026-12-25; it
  used to be max_width W), the short side's box floor(short·W/long),
  scale = min(max_width/w, max_height/h, 1), for W = the export's long side … +2,
  and takes the scale that gives the export's size. The synthetic "TRUE pattern"
  leftover went from 8% to 0.7% of the pattern; `test_banding` checks every
  size from 1480 to 1520 px, landscape and portrait.
- **What is left of `banding.py`**: the main stripe's detection and
  measurement (§1–3), `apply_lin` (now = `banding_pattern.apply_export`),
  `rows_mirrored` and the binary helpers. The drawn-mask design (`covered`,
  `slabs`, `design`, `results_lines`, `LEVELS`, …) is deleted; git history has
  it.

## Ground-truth sessions and calibration (2026-12-16)

The user, after the fresh export of 2208-1 worked: "when I open GT for it, I
see the new algo is not applied … I want to open that GT and apply todays
banding fixes for it and save the new GT and then participate in calibration.
Calibration should be done on the frame without banding."

**A saved session keeps its fix.** A session stores each frame's `banding` (the
band dicts the analysis gave when it was saved), and the debug UI decodes with
those. So the 2026-12-13 session of 2208-1 showed the main stripe only.
`banding_roll` now carries `version` = `banding_pattern.VERSION`, which is
the version of the whole fix and is bumped when what it finds changes. A
scanner roll's session with another version (or none: saved before the stamp)
says so when it opens and in the status strip. `check_gt_rolls` flags it, so
the calibration manager's Ground truth tab shows it too.

**Ground truth → Update scanner banding fix** (debug UI, `_update_banding_fix`):
- it re-runs the session's own preset on the approved film base. Today's fix
  comes with it, because process_roll reads `source_paths.txt` next to the
  roll's TIFFs;
- the approved picture is kept as your overrides, exactly as in a preset
  switch (`_gt_capture` / `_gt_materialize`, `intent="banding"`);
- the look of every frame you haven't edited in the window comes from the
  SAVED session's `shown` record, not from the screen. Today's code
  re-derives a corrected crop's look a little differently from what was
  approved. On 2208-1, the export_scale fix moved the old main stripe's
  preview ~0.4 px, so 36 of 38 NN re-runs differed: gamma ≤ 0.003, exposure
  ≤ 0.002, black ≤ 0.001, D_max ≤ 0.0001;
- it refuses on a camera roll, and when a frame's scanner file is missing
  (that frame's fix would be lost);
- only the working copy changes: Save as new keeps it.

**Calibration** decodes the frames as production's crop and inversion see
them, with the fix:
- crop_nn_dataset, nn_direct_dataset and run_quality_tests' renders pass
  `fr["banding"]`: process_roll's, today's version;
- their cache keys add `auto_negadoctor.banding_signature`: the fix's version
  + each scanner file's path, size and mtime. It is "" on a camera roll, so
  those caches stay valid;
- nn_direct_dataset warns when a look was approved under an older fix: its GT
  picture is then rendered on today's corrected pixels;
- renders that run no pipeline use the fix the frame was SHOWN with
  (`run_quality_tests.session_banding` / `gt_shown_banding`: the session's
  bands at your strength): orientation_nn_dataset and heldout_examples;
- the film base is the exception, as in production: the NN film base's
  stage-A pixels are read before the banding analysis runs.

**Verified** on a temp copy of 2208-1 (hard-linked TIFFs; the update took
91 s):
- after the update, the picture equals the saved records on 38/38 frames;
- the look, crop and film-base ground truth the loaders read is identical
  before and after on 38/38 frames;
- all 38 frames carry today's fix, with the faint pattern and the 3 offset
  columns;
- the opened session is byte-identical.

Test: `test_add_gt_roll.test_debug_ui_banding_update`.

## Tests

- `tests/test_banding.py` (fixture-free synthetic scanner roll; darktable-cli
  part SKIPPED when absent): detection (not the scene's lines; a healed frame;
  a roll without a stripe), a busy scene beside the stripe on 75% of one
  frame's rows (position within 0.5 px of the other frames', its file flat
  within 0.8%; self-test: with every row counted it is off by pixels), a
  source that isn't the export's file,
  `auto_negadoctor.scanner_banding` itself (source_paths.txt, a roll without
  an orientation_state.txt — that crashed until 2026-12-11 — the corrected
  decodes, the cache), resolution invariance, the stripe's raster design (the
  field, the PFM file, the EVs, PATTERN / NOPATTERN; strength 0 keeps the
  stripe), `apply_lin` (the preview, incl. `export_scale`), and darktable-cli
  flattening the stripe through the raster mask (full resolution as scanned +
  flip 6, 1200 px wide).
- `tests/test_lua_plugin.py`: the dt_utils masks / iop helpers;
  `test_banding_lua`: the 6 instances (red = rasterfile 0, ours kept on a
  re-run, NOPATTERN disabled, skips: size / missing file / the user's base
  rasterfile), fingerprint, clean export, Remove, Apply From Folder;
  `test_drawn_retired`: the drawn instance turned off where the new fix lands
  or on NOPATTERN, kept where it is skipped, Remove (its forms also out of a
  later retouch's snapshot), an older debug UI's results file left alone;
  `test_banding_darktable`: darktable-cli on the Lua-written XMP — stripe +
  pattern + offset column, landscape + portrait.
- `tests/test_banding_pattern.py` (the faint bands, fixture-free): a synthetic
  scanner roll (a per-sensor-column pattern of a few band widths + per-column
  noise, drifting along the roll, each frame cropped at whole sensor pixels
  with a crop margin falling off at its own edges, some mirrored, a scene of
  lines and gradients) through the real main-stripe analysis +
  `analyse_roll`:
  - recovery: correlation > 0.9 with the truth on every frame and channel,
    leftover < 40% of the pattern (the narrowest widths are noise-limited),
    < 30% at widths 1.6–6%, < 75% over the outer 4% (narrow widths), median
    scale ≥ 0.9; the registered shifts are exactly the frames whose main
    stripe was measured ≥ 0.6 px off;
  - a roll without the pattern: nothing corrected (neither noise nor the
    crop margins), no frame moved by noise;
  - offset columns (two planted: blue +0.004, green −0.003): exactly those
    found, on every frame at the right file column + channel (turned and
    portrait frames included), amounts within 25%; on the scanner file the
    row factors leave < 35% of the error; the preview matches the export of
    the corrected file there (also for rows running the other way);
  - registration: a frame whose stripe is measured 1.3 px off is moved by 1;
  - resolution invariance (the roll at 2x);
  - the encoders (base64 corr, the PFM file + its hash name, the raster and
    exposure blobs);
  - the preview: the TRUE pattern through `banding.apply_lin` gives the clean
    scene's export (< 10% of the pattern left), the fitted one is off the
    band-limited truth by < 35%; strength 0 = the main fix alone;
  - `auto_negadoctor.scanner_banding` carries it in the session.
- `tests/smoke_debug_ui.py` step `banding_toggle`: K on a camera roll, K on a
  scanner roll (injected), the hand-off file (no scanner file → NOPATTERN;
  with it the stripe's mask file + PATTERN; no BAND / FORM lines). `banding_pattern_strength`: the
  slider, the wheel, the annotation, the mask file at that strength.
  `verify_no_banding_results`: the close removes a stale file on a camera
  roll. Its colour pass picks a CAMERA roll (2208-1 is a GT roll since
  2026-12-13 and was picked first, which failed 4 camera-roll steps).

## Limits / open

- The calibration loaders (`nn_direct_dataset`, `crop_nn_dataset`, …) call
  `load_frame` without bands (neither fix), although 2208-1 has been a
  ground-truth roll since 2026-12-13. Pass the session's `banding` to them.
- Faint bands:
  - only on frames with a main-stripe fix (they anchor on it); a roll whose
    main stripe healed has none corrected;
  - the mask files stay next to the scanner files: a new strength or a new
    analysis writes a new name, and nothing deletes the old ones (Remove
    neither);
  - a frame whose base rasterfile instance is the user's own is skipped;
  - the preview applies the gains to the Rec2020 export, darktable to the
    file's RGB; the export's resampling also softens single-column structure
    the darktable fix keeps;
  - widths below ~0.4% of the long side are mostly noise per frame: what is
    found there comes from the roll's and the near frames' templates;
  - offset columns: a column whose brightness hardly changes on most frames
    tells little (offset and gain are then one); its row factors follow the
    scene in 25 blocks (4% of the short side each), so a scene edge across
    the column inside a block is corrected only on average;
  - raw0026 / raw0027's main stripe is measured ~1 px off (registration moves
    their faint pattern, not the main fix); the main fix could take the
    registered position too.
- The main stripe's measured gain is one for all channels: blue's extra 2–15%
  (≤ 1.4 levels in the positive above) is left to the faint pattern's
  per-channel fit, which sees it at the same sensor columns on every frame
  (not measured separately).
- A frame darktable shows at another size than the scanner file (a different
  file behind the same stem) is skipped with a warning, not fixed.
