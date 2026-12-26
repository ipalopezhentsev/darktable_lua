# auto_negadoctor

### Input specs for features are in `specs`

### Data Flow

1. `auto_negadoctor.lua` pre-flight checks the selection's XMPs: ABORTS if any
   frame has an enabled negadoctor entry (the export would already be
   inverted — run `AutoNegadoctor_Remove` first), WARNS if a tone mapper
   (agx/filmicrgb/sigmoid/basecurve) is enabled or an XMP is missing.
   **EXCEPTION — continuous edit (annotate-apply only, 2026-06-22):** the
   `AutoNegadoctor_Annotate_Apply` flow does NOT abort on an already-inverted
   frame. Instead, `export_and_detect` (when `annotate_apply`) calls
   `disable_modules_for_clean_export` to temporarily force `enabled="0"` on every
   active negadoctor/crop/lens history entry of those frames (saving the original
   XMP bytes), reloads via `apply_sidecar`, exports the now-CLEAN negative for
   re-analysis, then `restore_xmps` rewrites the original XMP bytes and reloads —
   always, including the export-failure path. On apply the corrections land as a
   NEW negadoctor (+crop) history entry on top of the prior ones (which stay
   enabled and scrollable), so repeated edits stack as history steps. All three
   ops are disabled together (not just negadoctor) so the film-base search sees
   the rebate, crop detection sees the full frame, and the vignette estimator
   isn't fed already-corrected pixels — i.e. exactly the first-run conditions.
   **Annotations carry over across re-edits (the continuous part):** the debug
   UI saves per-frame annotations into the throwaway temp `session_dir`, so to
   make a re-edit START FROM the last edit (not fresh auto-detection),
   `seed_session_annotations` (Python `main()`, annotate-apply path) writes the
   session's `{stem}_annotations.json` BEFORE the UI launches, with this
   precedence per frame:
   1. **Durable sidecar** next to the source raw —
      `<source_dir>/<stem>.negadoctor_annotations.json` (`DURABLE_ANN_SUFFIX`),
      keyed by the full source path from `source_paths.txt` so same-named stems
      across rolls never collide. Richest source (carries patch rects + notes +
      only the params the user actually changed). After the UI closes,
      `persist_durable_annotations` copies the UI's output back out so the next
      run finds it.
   2. **Reconstruct from the applied XMP** (`_annotation_from_applied`) when no
      sidecar survives — the XMP is the real source of truth and outlives any
      temp/sidecar file (per the user, 2026-06-22: "don't rely on the temp
      folder; take the values from the XMP"). The Lua side writes
      `applied_state.txt` (`stem|negadoctor=<hex>|crop=<hex>`,
      `active_module_params` reads the effective entry) for every re-edited
      frame; Python decodes the negadoctor blob into wb_overrides
      (wb_low/wb_high) + print_overrides (D_max/offset/black/gamma/soft_clip/
      exposure) and the crop blob into a `crop_correction` rect. This pins the
      whole current look (the XMP can't say which values were user-edited).
      Dmin/film-base is NOT reconstructed (an annotation carries a patch rect,
      not a Dmin vector) — it's left to the fresh auto re-derivation, reliably
      ~identical for the roll.
   **The XMP decides whether a saved edit is still valid (2026-11-29).**
   `persist_durable_annotations` stamps each sidecar with `xmp_negadoctor` =
   the negadoctor params hex its XMP will carry after Lua finishes (the
   `applied_results.txt` blob when the close dialog chose apply, else the
   session-start state from `applied_state.txt`, `""` = none). The seed uses
   the sidecar only while the CURRENT XMP state equals that stamp, so
   **Remove → re-run starts fresh** and a darkroom tweak of negadoctor falls
   through to (2) instead of being overridden by an old sidecar; unapplied
   work on a still-clean frame still resumes. A legacy unstamped sidecar is
   trusted only while the frame is still inverted. The seed also DELETES any
   `{stem}_annotations.json` already in the session dir first (a reused export
   folder holds the previous session's), and the Lua reuse branch deletes the
   stale `applied_state.txt` (only rewritten when some frame is inverted).
   Guarded by `tests/test_continuous_edit.py` (fixture-free).
   Rects are normalized [0,1] (export-resolution-independent). Reconstructed/
   loaded annotations are OVERRIDES applied on top of the fresh clean-negative
   auto analysis, so a re-edit = "continue from the current look."
2. Lua exports the selected frames as **32-bit float TIFF** at
   `EXPORT_MAX_SIDE` (the LONGEST side, currently 2000px — landscape and
   portrait get the same pixel count) to
   `%TEMP%/darktable_autonegadoctor_<timestamp>/`. The analysis is
   resolution-invariant: every size-dependent constant in `auto_negadoctor.py`
   is a fraction of the frame dimension (a `*_FRAC`, applied as
   `int(round(w * FRAC))`) — no reference resolution. Float (not 16-bit int)
   because the integer formats clamp the pipeline at 1.0 and the film base's R
   channel exceeds 1.0. **COLOR SPACE (critical — 2026-06-15):** the Lua sets
   the export ICC pref (`plugins/lighttable/export/icctype` = 4 = LIN_REC2020),
   but **that override can SILENTLY FAIL** — darktable then embeds an **sRGB**
   profile (sRGB primaries, D50, gamma TRC). So the export is NOT reliably
   linear Rec2020. negadoctor (`default_colorspace == IOP_CS_RGB`) consumes the
   **working** profile (linear Rec2020 D65) BEFORE `colorout`, so the FIX lives
   in `load_frame`: it reads the TIFF's **embedded ICC** and color-manages every
   pixel into linear Rec2020 D65 = negadoctor's actual input (sRGB → EOTF decode
   + device→XYZ(D50) matrix + `chad` un-adapt to D65 + XYZ→Rec2020). A genuine
   linear-Rec2020 export round-trips to ~identity, so it's correct either way.
   See "Why TIFF" below. (This was THE root cause of the long
   debug-UI-looks-great-but-darktable-washes-out saga: the whole analysis ran on
   sRGB-as-linear data, fabricating a tiny D_max and an over-bright exposure that
   blew out when darktable applied the params to its true-linear working data.)
3. Lua writes `exif_params.txt` (`stem|exposure=…|aperture=…|iso=…` per
   frame, locale-safe floats) for cross-frame exposure compensation.
4. Lua calls `auto_negadoctor.py` via the repo's uv venv interpreter
   (`dt_utils.python_command`). Python does
   the WHOLE analysis in one pass — no darktable round-trip. **The per-frame
   stages run FRAME-PARALLEL** (`_map_frames`): the vignette decode, stage A
   (the NN film base's frame pixels), stage B1a (the NN crop's edge profiles),
   B1b (Dmin + the B&W neutral fit) and B2 (the direct NN inversion) each fan
   out over `_proc_workers(n)` threads (default `min(cpu, 8)`, override
   `NEGA_PROC_WORKERS`); the serial reductions between them (vignette fit, the
   roll's film base, the crop's roll decision, the roll context) are cheap.
   Measured 2026-12-05 (37 frames, 8 workers, warm cache): ~16–17 s a roll —
   decode 0.09, film-base pixels 0.10, crop 0.23–0.25 s/frame (incl. the film
   base's roll prediction), Dmin + inversion ~0.01 (= the `_PROG_W_*` progress
   weights). **The per-frame work is MEMORY-BANDWIDTH bound**, so throughput
   plateaus ~8 threads and more workers just thrash the memory bus (measured
   2026-06 on the since-removed analytical pipeline, 20-core knee: 8w≈20s,
   16w≈24s WORSE, 20w≈19s; CPU sits ~40% because cores stall on RAM). float32 was rejected: only ~1.2x
   and it changed 20/37 frames' params. Real further speedup needs FEWER
   full-frame passes, not more cores. Worker threads are
   NAMED with `nega_model._POOL_PREFIX`, so the per-pixel render parallelism
   (`render_negadoctor`/`linear_to_srgb`, which checks that prefix) runs INLINE
   inside them — coarse frame-level parallelism, no nested thread oversubscription.
   Output is bit-identical to serial (verified: params_hex match; ~3.7x on a
   37-frame roll). **BLAS is capped to 1 thread process-wide (2026-11-29,
   `nega_model._single_thread_blas`, via threadpoolctl):** OpenBLAS's own thread
   pool INSIDE each matmul, nested under our frame threads, crashed
   intermittently on numpy 2.5 / scipy-openblas 0.3.34 / Python 3.14 (access
   violations in several threads at once, or corrupted values → an "impossible"
   np.histogram IndexError) — reproduced on the inversion-calibration prep, 2/3
   runs; single-threaded BLAS: clean and BIT-IDENTICAL. Our matmuls are tiny-K
   (N×3 @ 3×3), so nothing is lost. `NEGA_BLAS_THREADS=<n>` overrides (0 = off). Each frame's decoded `(enc_f, lin)` is cached on its dict by
   `_get_loaded` so stages A/B1/B2 share ONE TIFF decode instead of
   re-reading it per stage; `process_roll` strips `_loaded` before the dicts are
   serialized. The buffers stay resident from stage A to run end (~tens of MB ×
   frames), so `NEGA_FRAME_CACHE=0` disables it for a smaller peak RSS on
   big/high-res rolls. `_vignette_field_cached` is lock-guarded so workers don't
   all rebuild the same field.
   - roll-wide **vignette estimation** (stage 0): lens + backlight/holder
     vignetting darkens corners of the negative (inverted: corners too
     bright, levels skewed). Nothing ON film is lighter than unexposed
     base, so the per-pixel MAX over exposure-normalized frames is the
     vignette envelope; its radial profile (center-bin-normalized, with the
     non-monotone tail cut — corner bright leak breaks the ceiling there — and,
     since 2026-11-30, a JUMP cut `VIG_TAIL_JUMP_MAX`: an outer bin whose target
     steps >1.5x over the previous one is holder/shadow in the outer ring, not
     lens falloff; reference rolls never step >1.11x, roll 2410-2503-1's last bin
     stepped 4.08x and pinned the fit at its range limits, residual 1.14)
     is fitted with darktable's own lens-module "manual vignette" model
     (v_strength/v_radius/v_steepness, exact lens.cc tanh-spline transcribed
     in nega_model). All level/color analysis — INCLUDING crop detection (since
     2026-06-19) — runs on corrected data (`load_frame(path, vignette)`). Crop was
     historically run on UNcorrected data, but that was a bug on heavily-vignetted
     rolls: the film base is sampled on CORRECTED data, so comparing it against
     UNcorrected edge pixels (which strong vignette — e.g. 55% corner falloff —
     darkens far below the bright central base) made the rebate detectors mistake
     a per-frame edge REBATE for image and leave it uncropped (user-reported:
     foggy roll 2512-2601-1 DSC_0007, right rebate left in; ran fine ALONE only
     because then the frame is its own global-base winner). Vignette correction is
     a per-pixel scalar, so it does NOT move geometry — the hand-drawn crop
     fixtures stay valid; only the value-based junk/rebate classification changes.
     On the reference roll:
     strength 0.35 / radius 0.075 / steepness 0.60, fit residual 0.004,
     corner falloff ~30% (the user's hand value is stronger — 0.751/0.097/
     0.5 ON TOP of lensfun — they may over-correct visually). A failed /
     negligible fit falls back to `DEFAULT_VIGNETTE` on a camera scan only;
     a roll without a shutter time in its EXIF (a film scanner) gets no
     correction — see "Film-scanner rolls" (Debug UI section).
   - **roll-wide film base = the NN film base** (`FILM_BASE_NN_MODEL`, see "NN
     film base (spec 10)"): every frame's brightest pixels — on the FULL
     UNCROPPED, vignette-corrected frame, exposure-normalized; the base usually
     sits in the unexposed rebate / divider strip OUTSIDE the content crop — are
     pooled into colour cells and the model picks the base COLOUR. The frame
     carrying most of it is the winner; each frame gets `Dmin = winner_rgb *
     factor_frame/factor_winner` (`factor = shutter_s * iso / aperture²`). A user
     override (debug UI) replaces it. No model named (and no override), or a model
     that fails, FAILS the roll.
   - per frame **content crop = the NN crop** (`CROP_NN_MODEL`, B&W:
     `CROP_NN_MODEL_BW`; see "NN crop stage (spec 08)"). The holder is a
     RECTANGULAR frame around the film frame, so the crop is a rectangle and
     EVERYTHING inside it counts — NO per-pixel masks (user decision after
     auditing pixel-mask approaches that first flattened prints, then ate
     edge-adjacent scene shadows). Decided per ROLL (`crop_nn.decide_roll`) with
     the model's own wide-rebate check + roll guards. Do NOT use a film
     aspect-ratio (3:2) constraint — future rolls won't all be 36x24 (user). No
     model that applies FAILS the roll.
   - **Removed 2026-12-04** (user: "delete"): the analytical film-base search
     (`find_film_base_candidate` / `choose_global_base` / `find_bw_film_base`;
     constants `BASE_*`, `CLIP_FRAC_MAX`, `BW_BASE_PCT`) and the analytical content
     crop (`detect_content_crop` = `_crop_fields` + `_crop_decide`; `CROP_*`,
     `HOLDER_LUMA_THR`). Git history has them and their tuning record (the
     density-relative base search for roll 2410-2503-1; the rebate / shadow /
     leak line classes for roll 2510-11-1; the wide deliberate-rebate tier for
     2511-12-1 DSC_0002, whose band-mean-hue rule lives on in
     `crop_nn.wide_rebate`). The removed constant names are `tuning.RETIRED`:
     dropped on load, so old presets, NN models' frozen base copies and recorded
     sessions still load. `BORDER_MAX_FRAC` (the holder-border cap of
     `detect_dark_border`, now only the vignette's holder mask) moved from the
     crop stage to the vignette stage (`tuning.MOVED`, default 0.08).
     **HARD RULE (user, 2026-06-12): the detected crop must NEVER extend
     outside the user's hand-drawn crop annotations.** The NN crop serves it
     through its containment weight (W = 5: leaving holder in costs 5x cutting
     the same area of picture → the margin is the 0.833 quantile); the crop_nn
     trainer reports containment violations and `check_crop_containment()` in
     run_quality_tests gates the fixture rolls. The film base may legitimately
     sit in the rejected ring (base lives in gaps/rebate).
     **Annotation fixtures are ROLL-SCOPED BY DIRECTORY** (stems collide across
     rolls — every roll has a DSC_0013): each roll lives in its own
     `tests/fixtures/rolls/<roll_id>/` folder holding its images
     (gitignored TIFFs + `exif_params.txt`) and its annotation sessions, so `run_quality_tests.discover_rolls()` hands each
     roll only its own fixtures (no `roll.txt` anymore — the roll id is the
     folder name). Reference roll = `2512-2601-1`; second roll = `2510-11-1`
     (crop-correction fixtures, dormant until that roll's TIFFs are repopulated
     into its folder).
   - per frame **inversion = the direct NN** (`INVERSION_NN_MODEL`, see "Direct
     NN inversion (spec 09)"): after B1b (each frame's Dmin; B&W: its neutral
     fit) the roll context is computed, and in B2 the model sets all 8 params
     from the negative inside the crop + Dmin. No model named — or a B&W roll
     whose model has no `prior_bw` — FAILS the roll, saying why.
     **The analytical inversion was REMOVED 2026-12-05** (user: delete the last
     analytical stage): the picker percentiles (`P_LOW` / `P_HIGH`),
     `OFFSET_DEFAULT` / `DMAX_DEFAULT`, the region-cast wb (`estimate_region_wb`
     + `desaturate_wb`, `find_neutral_patch` for wb_high), `PRINT_GAMMA` and the
     clip-boundary print tune (`tune_print_params`, `PRINT_HI_CEIL`); their
     constants are `tuning.RETIRED`. Git history has the code and its tuning
     record. The lessons that still hold: the ground truth is the rendered
     PICTURE (histogram EMD), not the params (non-unique: exposure ↔ black ↔
     gamma); NO HARD CLIPPING is a separate constraint a param match doesn't
     measure (`CLIP_BUDGET` 0.3% still constrains the direct trainer and the
     debug UI's Brighter/Darker); per-frame gamma / black / exposure is largely
     taste the pixels can't predict.
   - per frame **orientation suggestion = the NN orientation**
     (`ORIENTATION_NN_MODEL`, 2026-12-10, see "NN orientation (spec 11)"): in
     B2, after the params, the model suggests the frame's upright turn from its
     small positive (`orientation_nn` in the session). Only a suggestion: the
     debug UI shows it unless you or darktable turned the frame. No model
     named = no suggestion.
   - emits `negadoctor_results.txt` with a ready 152-char hex params blob
     per frame (`OK|stem|params=<hex>`; `DETAIL|…` lines are for humans)
5. Lua writes per frame: a **lens-module entry** (modversion 10) carrying
   the fitted vignette correction, then a negadoctor entry (modversion 2,
   multi_priority 0) — replace-in-place if a disabled entry exists, insert
   otherwise (history_end protection fix from auto_retouch) — and reloads
   via `image:apply_sidecar()`. The lens params blob: Python's lensfun
   template (LENS_TEMPLATE_HEX, from the user's first rig) with v_* patched
   and the lensfun VIGNETTING modify-flag cleared, so the manual correction
   (fitted to our TOTAL estimate) is the sole vignette handler while lensfun
   keeps distortion/TCA (manual vignette applies regardless of method/flags
   per lens.cc). **The lens IDENTITY comes from each image's EXIF
   (2026-11-30)** — the template hardcoded D750 + Micro Nikkor 60mm (+ focal
   60, f/18, 0.188 m), so a roll shot with a Sigma 50mm got the 60mm's
   distortion/TCA. The VIGNETTE results line now also carries `params_hex=`
   (plain hex, BEFORE `params=` so older Lua still parses it), and Lua's
   `lens_params_for_image` patches camera (= `image.exif_model`), lens
   (= `image.exif_lens` cut at " or " / " (", darktable's `_lens_sanitize`),
   focal, aperture, focus distance (1000 when unknown) and crop factor at
   their byte offsets — exactly how darktable's lens module fills its own
   defaults (`reload_defaults`), so lensfun resolves the names the same way.
   Results from an older run (no `params_hex`) or an image without EXIF fall
   back to the gz template blob. Verified via darktable's `lua54.dll` (ctypes):
   the Lua patching is byte-identical to a Python reference. **Apply rule:** a
   frame that is already INVERTED (active negadoctor) gets a NEW lens history
   entry (its analysis export had lens disabled — the clean continuous-edit
   export — so the fitted vignette is ours; this also replaces a stale entry
   from an earlier run). On a not-yet-inverted frame an ENABLED lens entry is
   kept untouched (user-managed; the export was then pre-corrected and the
   estimator finds ~0 — self-consistent, no double correction); a disabled one
   gets its params replaced. `exif_params.txt` also records `focal`/`camera`/
   `lens` (rig provenance → the session's `exif`). No iop_order_list edits
   (both are base modules).

### Why TIFF + float (NOT 8-bit JPEG); and why color management is mandatory

The orange film base is **out of the sRGB gamut** (manual Dmin
(0.804, 0.335, 0.171) in Rec2020 → sRGB-linear R = 1.125). An **8-bit** sRGB
export clips the R channel over the whole upper range of the frame, destroying
the film-base color and the per-channel density ranges wb needs. The **float
TIFF** keeps those values unclamped (R > 1), which is why TIFF/float is required
regardless of profile. JPEG/PNG inputs still work as an approximate fallback
(committed tests) — `load_frame()` dispatches on extension.

**The TIFF is NOT guaranteed to be in linear Rec2020** — the `icctype` override
can fail, leaving an sRGB-encoded float TIFF (sRGB primaries, D50, gamma TRC,
values still > 1 because it's float). Treating that as linear Rec2020 is wrong
on all three axes and was the root-cause bug. `load_frame` therefore **always
color-manages the TIFF to linear Rec2020 D65 via its embedded ICC** (see Data
Flow §2 and `lin_rec2020_from_export`). The embedded-ICC reader is dependency-free
(`_read_icc_from_tiff` parses TIFF tag 34675). NOTE: the committed roll fixture
TIFFs are these sRGB exports, so the analysis now decodes them — old
baselines/GT were captured on the un-color-managed (sRGB-as-linear) data and
must be regenerated.

### D_max (history)

Until 2026-12-05 the analytical inversion used a preset constant `DMAX_DEFAULT`
(darktable's `init()` default 2.046) instead of deriving D_max per frame (an
auto formula fed a content percentile fabricated ~0.7 and skewed everything
downstream — every picker divides by D_max). The direct NN sets D_max per
frame; it stays hand-adjustable/annotatable in the debug UI (key 0, in
`PRINT_PARAMS`). `nm.compute_dmax` is retained for the forward-model tests only.

### negadoctor params blob (modversion 2, 76 bytes LE, plain hex)

`struct.pack("<i18f", film_stock, Dmin[4], wb_high[4], wb_low[4], D_max,
offset, black, gamma, soft_clip, exposure)` — encoder/decoder in
`nega_model.py`. Verified byte-for-byte against the user's manually tuned
XMPs. All the picker/auto-tuner formulas in `nega_model.py` are verbatim
transcriptions from darktable `src/iop/negadoctor.c`; the forward model uses
`log10(pix/Dmin)` (sign matters — it makes apply_auto_black/exposure
self-consistent: lightest area prints at 0.1 pre-gamma, densest at 0.96).

### Black & white film (2026-07-02; NN chain 2026-12-02; per-frame neutral 2026-12-03)

B&W negatives are supported via a runtime **mode** `bw_mode` ∈ `auto`/`on`/`off`
(NOT a Tuning/preset field — it's a structural mode, so it's threaded alongside
`cfg`: `process_roll(..., bw_mode=)` → `process_roll_prefix` → the stage closures).
**The DSLR always exports 3-channel RGB (the film is B&W, the sensor is colour), so
channel count can NOT tell B&W from colour.** CLI `--bw-mode auto|on|off`
(auto_negadoctor.py + forwarded to debug_ui.py); the debug UI's **Adjust → Film
type** submenu (run mode only) re-runs the analysis under a forced mode.
`roll["bw"]` + each session's `"bw"` record the decision, `"film_type"` how it was
made.

**Detection (`auto`, since 2026-12-02) — `film_base_nn.film_type`, no model and no
analytical search involved:** a colour negative's orange mask tints EVERY bright
pixel, a B&W one is grey (or one faint scan tint). The mass-weighted median
log10(R/G) of the roll's bright colour cells (`roll_cells` over every frame's
`frame_pixels`, the NN film base's own input) is +0.27…+0.35 on all 8 colour GT
rolls and 0.000 on the B&W roll 2306-07-1 (bluish July scan ~+0.01); threshold
`BW_RG_MAX` 0.15. Since 2026-12-26 B&W also requires the unweighted median of
each frame's own mass-weighted median to be below the threshold (the reported
`median_rg`): a blank neutral lightfield/light-box reference frame in the
selection (one huge neutral bright cell) used to outvote a colour roll and
hide the wheels on a colour picture (roll 2103-1). The brightest 1% alone is
NOT safe (2512-2601-1's is neutral light leak). When the detection can't run (too few pixels) the roll counts as
colour. (Before 2026-12-02 B&W was "no orange base on any frame" — the analytical
orange search, removed 2026-12-04; until then it was the fallback here.) Colour
rolls: byte-identical params vs before on 4 GT rolls (NN preset) + 1 (analytical
default).

What differs for B&W (`bw=True`, resolved from `prep["bw"]`):
- **Film base = the NN film base in its B&W mode** (`predict_cells(bw=True)`: one
  correction on every channel — the model's `bias_bw` when B&W rolls trained it
  (`train_bw`, 2026-12-12), else the learned per-channel bias's MEAN — the colour
  rolls' residual must not tint a grey base). On 2306-07-1 the colour-trained model landed
  0.007 D from the user's hand-set base (a thin left divider strip, DSC_0004
  override); the removed grey search (the brightest region) was 0.059 D off.
  No model: the roll fails, like colour. NOTE for B&W the base never changes the final
  picture: under the B&W stock a different Dmin is exactly a different offset,
  which black + exposure absorb — it only anchors the crop / tone inputs.
- **Every frame is NEUTRALIZED from its own pixels (2026-12-03).** The scan
  tint varies FRAME TO FRAME (camera auto-WB jitter): on roll 2306-07-1 the
  frames' own neutral axes differed by up to 0.024 D, so one roll-wide Dmin
  printed some frames sepia (up to +12/255 R−B) and others grey — the user saw
  it. B&W content is neutral, so stage B1 fits each channel's density against the
  channel mean over the frame's crop (`nm.bw_neutral_fit`: D_c = a_c + k_c·D̄,
  sum(a)=0, mean(k)=1, slopes clamped 0.95–1.05, a flat frame < 0.3 D keeps k=1)
  and `nm.bw_neutralize` puts the offsets into THAT frame's Dmin and the slopes
  into its wb (wb_high ~ 1/k, wb_low ~ k so offset_c stays equal on every
  channel; the brightness doesn't move). Recorded as `bw_neutral` {offset_d,
  slope} in the session. Approved looks of 2306-07-1: worst per-frame cast 12.5 →
  0.6/255 (2308-10-1: 2.8 → 1.3), mean luma within 1/255. What remains is
  per-PIXEL colour grain (~3–4/255 median chroma, scan noise) — negadoctor can't
  desaturate; only a later module (monochrome / colour calibration grey) could.
- **Film stock is ADAPTIVE (`nm.bw_film_stock`, user's choice 2026-12-02), per
  roll.** darktable's negadoctor `commit_params` copies **`Dmin[0]` to every
  channel for `film_stock=0`** ("ensure we use a monochrome Dmin for B&W film"),
  so the B&W stock can NOT carry a frame's per-channel offsets (the 2026-07
  "tinted Dmin removes the cast" held only in our renderer, which ignored
  film_stock until 2026-12-02). After B1: when EVERY frame's neutralized Dmin is
  within `BW_TINT_MAX_D` (0.002 D — 0.01 D is a visible ~7/255 cast) of grey →
  `film_stock=0` + grey Dmins (geometric mean); else `film_stock=1` with the
  per-channel Dmins (both rolls of 2026-12-03 are bluish → 1). The wb (slopes)
  applies in both stocks — darktable keeps wb in the B&W stock ("to apply sepia
  or warm tone look"). `nm.effective_dmin` gives the Dmin darktable divides by;
  `render_negadoctor` and `nega_torch.params_to_tensors` use it, so previews / GT
  renders / training match darktable.
- **Stored sessions are migrated on load** (`an.neutralize_bw_frames`, called by
  the debug UI's `load_session` after `_relocate_negatives`): a B&W frame without
  a `bw_neutral` record (saved before 2026-12-03 — e.g. the two B&W GT rolls) gets
  its per-frame Dmin + wb from its pixels IN MEMORY (files untouched until the
  user saves; apply-from-folder writes the neutral version). Tone edits are
  kept. `an.bw_neutral_params(params, lin, border)` is the shared helper (also
  used for the B&W GT pictures in the direct-NN dataset).
- **Debug UI on a B&W frame (2026-12-03, user: "no colour on B&W"):** the shared
  histogram draws ONE grey luma curve and the pipette reads `L` (base hook
  `_histogram_mono()`); the colour wheels + R/G/B wb sliders are hidden (a note
  says why); the item table drops the wb rows; the header reads `B&W · …`. `_corrected_params` IGNORES wb
  overrides on B&W (e.g. rebuilt from an older applied XMP) and a film-base pick /
  global-base preview moves only the Dmin LEVEL (`_bw_level`) — a raw rect
  colour would re-tint the frame. The clip spikes / meter stay red/blue (warnings,
  not image colour).
- **Crop:** the NN crop runs on B&W only with a **MONO** model (`crop_nn`
  `mono=1`: profiles on the frame's channel mean vs the base's — a colour model
  reads a grey base as "rebate everywhere" and its max/min-channel density cues
  shift with colour). Stage field `CROP_NN_MODEL_BW` names it ("" =
  `CROP_NN_MODEL` when that is mono); with no mono model — or a colour one named
  there — a B&W roll fails (`an.crop_model_for` says why).
- **Inversion:** the direct NN has a B&W mode (`DirectModel.predict(bw=True,
  bw_wb=…)`: the frame's neutralizing wb inside `decode` so black + exposure are
  solved for it, the frame's neutralized Dmin + the roll's stock, the PRIOR alone
  — the network's colour inputs don't exist on B&W — adapted per frame by the
  anchored tone). It needs the model's **`prior_bw`**
  (`nn_direct.fit_bw_prior`, closed form): the COLOUR prior printed B&W +0.058
  luma brighter than the look accepted on 2306-07-1. Without one the roll FAILS
  (until 2026-12-05 the analytical B&W inversion — neutral per-frame wb + print
  tune — ran instead).
- **B&W ground truth (2026-12-03, user):** rolls **2306-07-1** (34 frames) and
  **2308-10-1** (38), reviewed crop + film base + look (`gt_session.json`); their
  stored params predate the per-frame neutralization (migrated on load). Third
  roll **2209-3** (2026-12-05, 37 frames, every one edited; D750 + a manual 55mm
  Nikkor at f/8, so the EXIF lens is "Manual Lens No CPU"; film-base override
  on frame 0013). Its bottom edge crops deeper than the other B&W rolls (median
  8.2% vs ~6.6%). The default vignette constants REJECTED it ("profile not
  vignette-like"), hence the re-fit `vignette_05Dec2026` (all 11 rolls accepted;
  the colour rolls' corner falloff moved < 1%).
  - **Direct trainer:** `nn_direct_dataset` builds B&W rolls too (DATASET_VERSION
    3): GT params neutralized per frame over the scoring crop, plus `gt_anchors` /
    `gt_samples` under the GT's OWN Dmin, so `fit_bw_prior` reproduces the user's
    print levels at each frame's own thin / dense ends whatever Dmin production
    lands on. B&W rolls never train the network. `train` scores the B&W prior
    leave-one-B&W-roll-out vs the base preset's own B&W inversion (`bw_section`;
    its model's `prior_bw`, else its colour prior in B&W mode — before
    2026-12-05 the analytical B&W; ≥ 3/4 wins, 0 new clip) and writes `prior_bw` into the final model only when that passes. New
    method **`bw_prior`** (config `inversion_nn_direct_bw_prior`): an EXISTING
    model + a B&W prior, colour part untouched; written only on a pass.
    `nn_direct_dataset.stored_bw(roll)` tells B&W rolls from their stored session.
  - **First `bw_prior` run** (session `2026-12-04_002216_inversion_nn_direct_03`,
    model nn_direct_01Dec2026): **DO NOT ADOPT, 1/2** — fitted on 2306-07-1 →
    2308-10-1 median EMD 0.0444 → 0.0188 (35/38 better); fitted on 2308-10-1 →
    2306-07-1 0.0166 → 0.0342. The user's edits go the SAME way on both rolls vs
    the analytical (black up 0.08→0.16 / 0.14→0.32, exposure down, gamma 4.5 →
    4.65 / 4.9) but much further on 2308-10-1; the analytical baseline is also
    anchored (both markups started from it). A third B&W roll decides.
  - **The third roll (retrain chain 05Dec2026, 2026-12-05):** the B&W prior
    held out on 3 B&W rolls is **2/3** on BOTH upstreams (chain session
    `2026-12-05_024536_inversion_nn_direct_04`; old upstream, diagnostic
    `…_025352_inversion_nn_direct_05`): 2209-3 0.0376 → 0.0291, 2308-10-1 0.0490
    → 0.0150, but 2306-07-1 0.0237 → 0.0343. The 2306-07-1 look stays close to the
    analytical one, and one prior can't serve both kinds of look. **The user adopted it
    anyway** (needs 3/3; the mean over the 3 rolls is −29%): `prior_bw` fitted on all
    3 rolls → `presets/stages/inversion/nn_direct_05Dec2026` (model.json
    `bw_prior_override` records why) → preset **`chain_05Dec2026`** =
    `presets/active.txt` since 2026-12-05. **B&W rolls now invert through the
    NN B&W mode in darktable**; a preset whose direct model has no `prior_bw`
    fails B&W rolls (the analytical B&W inversion was deleted the same day).
  - **The fourth roll (1905-1, retrain chain 05Dec2026b):** B&W prior held out on 4 rolls
    **3/4** — ADOPTED by the verdict (1905-1 0.0506 → 0.0418, 2209-3 0.0250 → 0.0233,
    2306-07-1 0.0156 → 0.0146; 2308-10-1 0.0187 → 0.0192) → `nn_direct_05Dec2026b` in
    `chain_05Dec2026b` (darktable's 2026-12-06). The mono crop retrain with it
    won 3/4 too (`nn_crop_bw_05Dec2026b`). Chain 06Dec2026's refit lost (1/4, all
    ties), so `nn_direct_06Dec2026` (darktable's since 2026-12-07) CARRIES this
    prior (see "Retrain chain 06Dec2026").
  - **Film base on B&W GT:** NN film base (B&W mode) vs the user's approved bases
    — level error 0.012 D (2306-07-1) / 0.001 D (2308-10-1); grey search 0.071 /
    0.030 D.
  - **Mono crop on B&W GT** (evaluate, session `2026-12-04_002457_crop_nn_07`):
    objective 3.649 (analytical B&W) → 3.499; median edge error 1.20% → 0.20%,
    BUT it ate the TOP edge of 6 frames of 2308-10-1 (13–32%: very dense B&W sky
    reads dark like the holder to a model that only saw colour rolls in grey) and
    trims slightly too little on most of 2306-07-1 (violations 32/34, small area).
    → retrained WITH the two B&W rolls (config `crop_nn_cv_nn_base_mono`, session
    `2026-12-04_011649_crop_nn_08`, 6 rolls leave-one-roll-out): B&W held out
    2306-07-1 1.432 → 0.612, 2308-10-1 2.217 → 2.051 (the dense-sky top edges
    still eaten on 7 edges, 16–44%); colour 2506-1 0.634 → 0.505, 2510-11-1 →
    0.397, 2512-2601-1 → 0.366, but 2511-12-1 0.452 → 2.271 = ONE frame (DSC_0002,
    the hue-decided wide rebate, which a mono model can't support) → mono stays
    B&W-only. **Deep-trim guard** (`crop_nn.DEEP_TRIM_GUARD` 0.10; first relative
    to the analytical crop, since 2026-12-04 to the ROLL'S MEDIAN margin — see
    "NN crop stage"; source "guard: …", `deep_guard` in trainer records). On the GT it fires on exactly those 7
    dense-sky edges and on 0 of 1488 colour edges (colour production unchanged,
    verified) → 2308-10-1 ≈ 2.35 → 0.71 (estimated from per-edge errors).
    **Installed 2026-12-04** (replacing 2026-12-02's colour-only mono, same user
    decision): crop stage `nn_crop_01Dec2026_bw_mono04Dec` (= nn_crop_01Dec2026 +
    `CROP_NN_MODEL_BW` → that session's final model, trained on all 6 rolls) →
    preset `default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion` =
    `presets/active.txt`. In production (in-sample) the two B&W rolls crop at 0.218
    / 0.244 vs analytical 1.432 / 2.217, no frame worse than 0.009. (That stage
    preset + preset were deleted 2026-12-05 as superseded; the MODEL folder
    `presets/stages/crop/nn_crop_01Dec2026_bw_mono04Dec/` stays — `nn_crop_05Dec2026`
    names it as `CROP_NN_MODEL_BW`.)
- vignette / global-base / exposure-comp are channel-agnostic and unchanged.

**Installed 2026-12-02 (user's call; superseded 2026-12-04 by the retrain
above):** the mono crop of session
`2026-12-02_071643_crop_nn_06` (leave-one-roll-out on the 4 colour crop rolls
1.9821 vs analytical 2.1692, the colour model 1.4953 — it loses on 2506-1's wide
rebate, where hue decides) as `CROP_NN_MODEL_BW` in crop stage
`nn_crop_01Dec2026_bw_mono` (= `nn_crop_01Dec2026` + that field) → preset
`default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion` = `presets/active.txt`
(all three deleted 2026-12-05 as superseded). On B&W roll 2306-07-1 (no crop GT) it hugged the frame edges where the
analytical B&W crop cut into the picture at its 8% cap (37 of 136 edges). The
inversion stage shows an EXPECTED upstream warning there (the crop stage's values
changed by the B&W field; colour crops are identical) — the retrain after the B&W
markup clears it.

**Still analytical for B&W:** nothing (the analytical film base + crop were
deleted 2026-12-04, the inversion 2026-12-05; `chain_05Dec2026`'s direct model
carried a `prior_bw`, adopted by the user's decision at 2/3 held-out rolls; `chain_05Dec2026b`'s, since 2026-12-06, won 3/4 with 1905-1; `chain_06Dec2026`
carries that one over, since 2026-12-07; `chain_09Dec2026`'s, since 2026-12-09, is
fitted fresh and won 4/4). A
preset whose direct model has no `prior_bw` fails B&W rolls.

No Lua change was needed: `film_stock` rides in the hex blob the apply path
writes verbatim. Guarded by `tests/test_bw.py` (fixture-free synthetic tinted-B&W
/ neutral-B&W / orange rolls: detection, adaptive stock, renderer `Dmin[0]`),
`test_film_base_nn` / `test_crop_nn` / `test_nn_direct` (B&W modes),
`test_nega_torch` (B&W-stock render equivalence); `test_bw` also covers the
per-frame neutralization (a jittered-tint roll prints grey frame by frame, a
roll-wide Dmin would not), the fit itself and the stored-session migration.
`smoke_debug_ui` runs its colour pass on a COLOUR GT roll (it used to take the
first roll — a B&W one since 2026-12-03) and then a B&W pass (mono histogram,
hidden wheels, no colour rows, wb overrides ignored, neutral render). Also fixed
(2026-07): the debug UI crashed on a click on the blank canvas of an all-errored
session.

### Registered Actions

CONSOLIDATED (2026-07-02): the old Debug / InPlace / InPlace_KeepTemp / AI_Debug /
AI_InPlace / Annotate_Apply six-action set collapsed into ONE unified
continuous-edit action; the "debug vs apply vs keep-temp" choice is now the close
dialog. (The kept `AutoNegadoctor_AI` action was removed with the LLM layer,
2026-11-29.) Surviving actions: **AutoNegadoctor**,
**AutoNegadoctor_Apply_From_Folder**, **AutoNegadoctor_Remove**, plus
**AutoNegadoctor_Calibration** (opens the calibration manager).

NOTE (2026-06-22): for the debug-UI actions, `main()` no longer runs `process_roll`
— it launches `debug_ui.py --run` and the **UI runs the analysis itself behind a
progress bar** (see the Debug UI "Self-run + progress" note). The analysis algorithm
is unchanged; only the launch point moved.

- **AutoNegadoctor** (`export_and_edit()`) — the unified continuous-edit
  action. Always: export + analyze + open the debug UI **BLOCKING** (the
  continuous-edit / clean-export path, so it NEVER aborts on already-inverted
  frames — always passes `annotate_apply=true` to `export_and_detect`). On close
  the shared finish dialog (see root CLAUDE.md / `common/debug_ui_base.py`) asks
  (1) apply annotations back, (2) delete temp folder; the UI writes
  `close_choices.txt` and — only when apply is chosen — the base hook
  `write_apply_results` (was `_write_applied_results`) writes `applied_results.txt`
  (`OK|stem|params=<hex>|crop=L,T,R,B[|flip=T|flip_base=B]`, params =
  `_corrected_params` over the auto analysis; crop = the user's crop annotation
  else the auto content border, normalized [0,1]; flip = the orientation, see
  "Orientation"). Lua reads `close_choices.txt`; if apply, it applies per frame
  (`apply_frame_results`, shared with Apply From Folder): vignette
  (`apply_lens_in_place`), orientation (`apply_orientation`: a marked flip entry
  when the frame must turn), the scanner-banding fix of a film-scanner roll
  (`apply_pattern` + `retire_drawn_banding`, from `banding_results.txt`; see
  "Scanner banding"), crop
  (`apply_crop_new_item`, crop module modversion
  3, 4 LE floats + 8 zero bytes — positions in the frame AFTER the flip, which
  Python maps by the turn; skipped with a warning when the frame was re-oriented
  in darktable since the export) and negadoctor (`apply_negadoctor_new_item` —
  ALWAYS a NEW history item), and
  deletes the temp dir if chosen (default keep). **Continuous edit:** re-running on
  already-inverted frames re-analyzes the clean negative and stacks the new
  corrections as fresh negadoctor/crop history entries on top. Both crop and
  negadoctor insert via the shared `insert_history_entry` (history_end-protected).
  Guarded by `tests/smoke_debug_ui.py` (sets `CLOSE_DIALOG` + `CLOSE_DIALOG_AUTOCONFIRM`,
  verifies `applied_results.txt` + `close_choices.txt` on close).
- **AutoNegadoctor_Apply_From_Folder** (`export_apply_from_folder`) — apply
  SAVED annotations from a user-picked ground-truth folder (NO export/analyze).
  Launches `debug_ui.py --choose-dir --apply` foreground: the base
  (`common/debug_ui_base.py`) pops a native `QFileDialog.getExistingDirectory()` and echoes
  `CHOSEN_DIR|<path>` to stdout; the UI loads the folder's existing
  `*_debug_nega.json` + `*_annotations.json` (no `--run`), the user reviews, and on
  close the finish dialog fires (apply checked by default; **delete-temp greyed
  out** since `--choose-dir` sets `CLOSE_DELETE_TEMP_ENABLED=False` — a saved GT
  folder must never be deleted) and, if apply, writes `applied_results.txt`. Lua reads that + the folder's
  existing `negadoctor_results.txt` (vignette, via `parse_nega_results`) and applies
  vignette + crop + negadoctor (NEW history items) to the selected images, matched
  by sanitized stem (folder frames not selected are skipped). Saved annotations win;
  the folder's auto-detection is applied where a frame has none. `_corrected_params`
  degrades gracefully when a frame's TIFF is absent (direct print/wb/crop overrides
  need no pixels; only film-base patch re-derivation does). This is the
  "push my calibration ground truth back into darktable" path. On a SAVED
  ground-truth session (since 2026-12-09) the window edits a working copy: the
  edits reach darktable, the session stays as it was unless you Save as new,
  and the hand-off files land in the chosen folder (`handoff_dir`) — see "Saved
  GT sessions are read-only".
- **AutoNegadoctor_Remove** (`remove_negadoctor_selected`) — strip ALL the
  modules the apply flow writes — **negadoctor + crop + lens/vignette** — from
  the selected frames' history (renumbers entries, fixes history_end) for a
  clean re-run after algorithm changes. Generalized over `remove_modules_in_place
  (image, opset)` with `REMOVE_OPS = {negadoctor, crop, lens, flip}`, where flip
  takes only OUR flip entries (`dt_flip.is_marked`: multi_name
  "auto_negadoctor" — the preset's flip and your own darkroom turns stay) and
  exposure + rasterfile take only OUR scanner-banding instances (multi_name
  "auto_negadoctor pattern R/G/B", and the retired drawn "auto_negadoctor
  banding" with its forms; their iop_order pairs go with them,
  `drop_banding_leftovers`); an opset value may be a predicate over the entry.
  Reports per-op counts ("N orientation", "N banding"). **masks_history moves with the history (fixed
  2026-12-09):** darktable attaches a masks_history row to the step whose num
  equals its `mask_num` and DROPS a row naming no step, so renumbering history
  alone left every later retouch (auto_retouch's dust healing, hand-drawn
  spots) pointing at a stale num: it healed nothing (confirmed with darktable-cli
  on a real frame of roll 2512-2601-1). `dt_utils.renumber_masks_history(xmp,
  new_num_of, removed)` now drops the rows of removed steps and renumbers those
  of surviving ones (rows naming no step are left alone). Frames broken by the
  old version are cleaned by auto_retouch's AutoRetouch_Remove (then re-run
  AutoRetouch). Guarded by `tests/test_lua_plugin.test_remove_moves_masks`.
  NOTE: this also removes a manually-set crop or lens distortion/TCA
  correction (no reliable signal distinguishes ours from the user's), so it's
  destructive of those — re-apply afterwards if needed.
- **AutoNegadoctor_Calibration** (`open_calibration_ui`, 2026-11-29) — launches
  `tests/calibration_ui.py` (the Qt calibration manager) DETACHED + hidden via
  `dt_utils.launch_detached` (bat+vbs on Windows), log in
  `%TEMP%/darktable_autonegadoctor_calibration_ui/`. No selection needed;
  darktable is not blocked.

**Export reuse (continuous edit, 2026-11-29).** Re-running the main action on
the SAME selection right after a kept session no longer re-exports: every fresh
export writes `export_fingerprints.txt` (`stem|<fnv64>` of the frame's pipeline
= `dt_utils.pipeline_signature` over the XMP — the effective history entry per
module instance below history_end, minus negadoctor/crop/lens when they get
disabled for the clean export, plus masks_history; our scanner-banding
exposure entries and their masks rows are left out (`xmp_without_banding`) —
salted with
`EXPORT_SETTINGS_SIG` = width/format/ICC + a version to bump when the export
recipe changes) and indexes `source raw path -> export dir` in
`%TEMP%/darktable_autonegadoctor_index.txt` (`dt_utils.record_export`). `dt_utils.find_reusable_export` reuses that
dir only when ALL selected frames map to the same dir, the dir holds EXACTLY that
set (a roll-wide analysis over another set would differ), every TIFF still exists
and every fingerprint matches the CURRENT XMP. Applying our own edits doesn't
change the fingerprint (negadoctor/crop/lens are excluded), so apply → re-run
reuses; touching any other module (exposure, WB, retouch, …) or deleting the temp
folder forces a fresh export. On reuse, stale `close_choices.txt` /
`applied_results.txt` / `applied_state.txt` are deleted first and
`applied_state.txt` is rebuilt read-only (`collect_applied_state`) — the export
is reusable after a Remove, the previous session's EDITS are not (see the
`xmp_negadoctor` stamp in Data Flow §1); the UI still RE-ANALYZES (picks up algorithm
changes; it's the export that was slow). Verified against the user's two sessions
of the same roll: 35/37 TIFFs bit-identical, the rest ≤0.002 — the re-export was
pure waste. auto_retouch's unified action uses the same shared helpers (see
its CLAUDE.md). The reason a run did NOT reuse is logged (`Fresh export: …`).

**Close is off the GUI thread (2026-11-29).** `write_apply_results` re-derives
every frame's corrected params (a corrected crop re-runs the print tune on the
full negative) — ~20 s sequential on 37 frames, which froze the window with no
feedback. It now runs on the base's close worker behind the progress overlay
("Applying your edits (n/N frames)…") and fans the frames out over
`an._proc_workers` threads named with `nm._POOL_PREFIX` (per-pixel render runs
inline): ~6 s, byte-identical `applied_results.txt` (verified on a real 37-frame
session). Worker threads must not use the single-slot GUI `_neg_lin` cache:
`_private_neg_loader()` installs a per-thread loader (`_neg_tls`) that `_neg_lin`
honors, and the base's `close_work_context()` hook wraps the report the same way.

### AI / LLM layer — removed (2026-11-29)

Two vision-LLM experiments were built on top of the analytical pipeline and
both are now STRIPPED from the code (user: "it works bad"); git history has them.
- **Spec 03 scene tuner** (`scene_tuner.py`, moondream/gemma3 via Ollama,
  `--ai-tune`, the `AutoNegadoctor_AI` action, debug-UI key **A**
  Analytical↔AI variant, the `check_ai_variant` gate, `test_scene_tuner.py`,
  `calibrate_scene_tuning.py`, `calibrate_ai_histogram.py`). Finding: small local
  VLMs give degenerate labels (36/37 `soft`), and the per-frame residual is
  darkroom taste the labels can't predict; most of its apparent "win" was a
  systematic print bias later fixed analytically by spec 04.
- **Spec 06 AI critic** (`critic_corrections.py`, `calibrate_ai_critic.py`,
  `critic_llm_eval.py`). The direction-only architecture worked offline with
  oracle signs (+40–72%), but local VLMs could not perceive the cast/tone
  errors, so it was shelved.
The specs (03, 06) stay as the record of what was tried. The non-LLM
learned-residual probes (`tests/build_residual_dataset.py` / `learn_residual.py`)
and `tune_print_params` went with the analytical inversion, 2026-12-05. Old session JSONs may still carry `scene` /
`scene_tuning` keys; nothing reads them.

### Debug UI

`NegadoctorDebugUI` (subclass of `common/debug_ui_base.py`) shows each frame
ALREADY INVERTED, rendered **live** from the source negative + the session's
analytical params (`_invert_pil`/`_load_display_pil`; the base class calls
the `_load_display_pil`/`_load_thumb_pil` hooks instead of opening a file).
There are **no baked preview/mask/overlay images** — `write_debug_sessions`
emits only `{stem}_debug_nega.json`, and the UI renders the inversion and the
analysis-crop mask on the fly, so what you see is always the honest output of
the current algorithm. **DISPLAY COLOR (critical — 2026-06-21):** `render_negadoctor`
emits in the WORKING profile (linear Rec2020), exactly like darktable's
negadoctor. The display path MUST then run darktable's colorout —
`nega_model.working_to_srgb` = Rec2020→sRGB primaries matrix (`REC2020_TO_SRGB`)
+ display-gamut clip + sRGB OETF — used by `render_negadoctor_srgb8` and the
negative-view. Feeding Rec2020
straight into `linear_to_srgb` (the old bug) desaturates saturated oranges/reds
toward YELLOW — the "leaves look yellow in the debug UI but orange in darktable"
mismatch (user-reported; was R −8/B +8 vs a real darktable sRGB export, now
<0.3/255 per channel). This is SEPARATE from the earlier sRGB-as-linear INPUT
saga (Data Flow §2). The histogram/clip-meter read the displayed pixels so they
follow automatically; the clip budget (`CLIP_BUDGET`, Brighter/Darker) and the
spec-04 histogram metric stay in working space ON PURPOSE (negadoctor clips at 1.0
there; the gate is a relative algo-vs-GT match, same transform both sides).
**MONITOR COLOR MANAGEMENT (also 2026-06-21):** with values now matching the
sRGB export to <0.3/255, a residual "debug UI looks MORE saturated than
darktable" remained — it was the DISPLAY, not the pixels. darktable color-manages
its darkroom view to the monitor ICC profile; a raw blit of sRGB bytes would
OVER-saturate on a wide-gamut panel (the user's monitor is Display P3). The base
UI (`common/debug_ui_base.py`) now transforms the displayed bitmap sRGB→monitor
profile at blit time (`_color_manage` in `_redraw` + thumbnails;
`detect_display_icc` via GetICMProfile on Windows, `build_srgb_to_display_transform`
= PIL ImageCms relative-colorimetric+BPC). Applied to the DISPLAYED bitmap ONLY —
analysis/histogram stay on true sRGB (= the export). Override/disable via
`NEGA_DISPLAY_ICC=<path>|off`; toggle in-app with **P** (View menu). This
composes correctly because the user's ground truth IS the sRGB export
(working→sRGB→monitor = a color-managed viewer showing that export). Benefits the
crop/dust debug UIs too (same wide-gamut over-saturation).
Markers: the GLOBAL film base (gold box on the frame the roll's base came from —
the NN model's winner, or your override's source), the film-base patch box
(orange, shown while it is selected: key 1), corrections (dashed green). **Film-base frame (2026-12-04, user: "make global
film base more prominent"):** the roll OPENS on that frame (base hook
`initial_image_index`; in run mode the view jumps there once the frame streams
in, unless you already moved — `_user_moved`), the thumbnail strip marks it
`★ <stem>  film base` with a gold frame (base hooks `thumb_row_text` /
`thumb_row_mark` → `THUMB_MARK_ROLE`, `refresh_thumb_captions`), and the
toolbar's **★ Film base: <stem> ▸** button (gold while you are elsewhere, dim
on it), key **G** and Navigate → *Film-base frame* (base hook
`extend_navigate_menu`) jump back to it and select its box
(`_go_to_film_base`). Smoke-tested (`film_base_nav`). (There is NO shadows patch — wb_low is region-
based; the shadows color wheel is its manual control.) **Crop correction (key 8)**: drag a rubber-band
rectangle around the TRUE photo content when crop detection got it wrong,
or **grab an individual edge** of the rect (within ~10px, works in ANY mode
without selecting crop first) and drag just it;
scroll grows/shrinks all sides, C clears — the live re-render then
re-runs the direct NN inversion inside the crop (`_nn_repredict`; a frame of an
older, analytically inverted session keeps its params), the hide-rejected view and
histogram use it as authoritative, and the report/quality suite show
user-crop vs auto border rect as the crop-tuning signal. **M cycles the
analysis-crop view**: normal → red tint on the rejected outside-crop area
(mask computed live from the detected `border` via
`auto_negadoctor.build_analysis_mask`) → frame with the rejected area blanked
out — for auditing the content-crop detection. The mask view PERSISTS across image navigation
(roll review workflow), and while it is active any rubber-band drag defines
the crop even without selecting "crop" first (an earlier session lost the
user's crop because the drag was silently ignored in this mode). A small **RGB histogram**
plus a **pipette** (per-pixel RGB hover readout) live in the **shared left-panel
section above the thumbnails** (moved OFF the canvas 2026-06-24; `common/debug_ui_base.py`
owns `_build_histogram_panel` / `_refresh_histogram` / the `<Motion>` pipette and the
`_display_rgb_array` / `_histogram_pixels` hooks). This class supplies the two hooks:
`_display_rgb_array` returns the UNDECORATED true-sRGB image (`_display_base_array`) and
`_histogram_pixels` restricts to photo content in hide-rejected mode (so the inverted
holder can't fake a clipped-whites spike) AND sets `self._clip_stats`. T toggles the
histogram. **Clipping indication** (added 2026-06-15): the displayed 8-bit sRGB render is
checked per pixel for blown highlights (any channel == 255 → linear >= 1.0) and crushed
shadows (any channel == 0); a VU-style **clip meter** lives in the **left panel, in its
own section directly BELOW the histogram + pipette** (moved OFF the canvas 2026-06-26 —
negadoctor extends the base's `_build_histogram_panel` to add `clip_meter_canvas` and
redraws it via the base's `_draw_histogram_extras` hook, which fires on every
`_refresh_histogram`) (an H bar for highlights with a gold tick at the clip budget
`CLIP_BUDGET`=0.3% and an S bar for shadows, each full at `CLIP_METER_FULL_PCT`=2%,
with the exact %; the section title shows the L overlay state), red/blue
**spikes** on the histogram edges (drawn by the base when `_clip_stats` is set) show the
same fractions, and **L** toggles an **on-image overlay** (default OFF) tinting clipped
pixels red (highlights) / blue (shadows). Clip fractions use the SAME pixel set as the
histogram (content-only in hide-rejected mode); the overlay masks are captured from the
true render BEFORE mask-blanking so a blanked holder can't read as shadow clipping. Driven
by `_clip_stats` (set in `_histogram_pixels`), `_draw_clip_meter`, the clip branch of
`_decorate`; smoke-tested (`clipping` step). Keys: 1/3 select patch kind (film base / highlights — no
shadows patch), **drag a patch rect to MOVE it** (`_patch_at` +
handle_press/drag/release; non-Ctrl press inside a patch — film base / shadows /
highlights — seeds a correction at the moved spot, a press with no movement just
selects; smoke-tested `drag_patch`), Ctrl+Click
re-places the selected patch, **scroll resizes it** (first scroll on a
detected patch seeds a correction from the detected rect, so adjusted sizes
land in the annotations), C clears, V toggles inverted/negative view, **N
toggles the vignette correction
on/off** (before/after; reloads the negative via the `_neg_cache_key`), **R
cycles the calibration-review source fitted→GT→live** (only in a `--review`
session; `live` tracks the preset dropdown). **Print-page params are adjustable
too**: 4/5/6/7 select paper black / paper grade (gamma) / paper gloss
(soft_clip) / print exposure, **9 selects scan exposure bias (offset)** and **0
selects D max (dynamic range)** — offset and D_max are darktable's FILM-properties
params, surfaced in the same adjustable/annotatable `PRINT_PARAMS` table because
offset is the sole lever for the shadows cast (see the shadows-wheel offset note)
and D_max divides every downstream picker. Scroll adjusts the value (Shift = big
step) with live preview — over the slider or over the selected row itself, stored as `print_overrides` in the annotations and the
report; all these overrides flow into `_corrected_params`/`applied_results` and
into the calibration ground truth (`gt_params_for_frame` / `_load_ground_truth` /
`check_ground_truth` now carry offset + D_max, `TOL_GT_OFFSET` / `TOL_GT_DMAX`).
All params display in **darktable units** (`PRINT_DISPLAY`): offset/black/gloss as
signed/unsigned percent, D_max + gamma plain, print exposure in EV (offset =
signed %, e.g. +0.62%; D_max = plain density, e.g. 1.72). **Brighter/darker combo (keys ] / [, or the buttons)** automate the
user's repeated manual move — raise paper black to lift midtones (which clips
the highlights), then drop print exposure until the highlights stop clipping.
`_brighten()` nudges black by `BRIGHTEN_BLACK_STEP` (0.05 on the [-0.5, 0.5]
black param, a "5%" move), then re-solves exposure to **hold the highlight level
constant** — `_exposure_for_high_pct` bisects exposure (the P99.9 render
percentile is monotonic in exposure) to restore the P99.9 it measured BEFORE the
black change. Pinning that level — instead of "lower exposure until clip is
gone" — makes the result a deterministic function of black, so brighter-then-
darker returns BOTH params exactly (the highlight level is the op's invariant;
this fixed the original "exposure stays new" non-reversibility), and dark scenes
aren't over-brightened to the clip ceiling. Both land as black + exposure
`print_overrides`, so X compares with default and C clears. Smoke step `brighten`
asserts the highlight hold AND the round-trip reversibility. **Copy/paste params
(Ctrl+C / Ctrl+V, or Adjust menu)** — `_copy_params` captures the current frame's
EFFECTIVE tunable look (the 6 `PRINT_PARAMS` + the two wb wheels) into a
session clipboard `params_clipboard`, taking the ANNOTATED (corrected) value
where the source frame has one, else the auto value; `_paste_params` applies them
onto another frame as `print_overrides`/`wb_overrides` (so they flow through the
same live re-render + `applied_results`). The film base/Dmin (exposure-compensated
per frame — that's the global film-base override) and crop (geometry) are NOT
copied — and the UI SAYS so (menu labels "Copy look … — no crop" / "Paste
look … (keeps its crop)", the info messages, Help → Shortcuts). The base key dispatcher (`_dispatch_key`) routes Ctrl+<letter> through
its own physical-key map and never falls through to the plain-letter binding, so
Ctrl+C never also clears a correction. Smoke step
`copy_paste_params` asserts the annotated-not-auto copy and the cross-frame paste.
**Reset look (2026-12-09, Adjust menu; user: "erase all my look edits (except
crop), as if I pressed C on each of the params"):** *Reset look on this frame*
/ *Reset look on ALL frames…* (`_reset_look`; the all-frames one asks first,
`_confirm_reset_look`) clears every `print_overrides` + `wb_overrides` entry,
so the frame shows the preset's look (with a crop rect: the NN's output for
that crop, as C would). The crop, the film base (patch + global override) and
notes stay. Each reset frame is snapshotted first (its S slot), so **Z** brings
its look back. The frames are saved at once (one parallel pass for the
`shown` records), and their thumbnails re-render. Smoke step `reset_look`.
Any correction/override **live re-renders the inversion**
(debounced): a corrected film base re-derives Dmin and re-runs the direct NN
(`_nn_repredict`), print overrides replace their values; **X toggles
between the corrected render and the algorithm's default** for A/B
comparison (badges mark which is shown). **The highlights patch is gone
(2026-12-08, user: "why do we still need wb hi patch?"):** it was darktable's
wb_high picker, a tool of the analytical inversion. Nothing has detected one
since 2026-12-05 (the analysis writes `"patches": {}`), the direct NN sets
wb_high and the highlights wheel is its manual control, and calibration never
read it. It also made the screen re-derive wb_high in a way the GT loaders don't
copy. `PATCHES` is now just the film base. Such patches (and their notes) in
older annotation files are ignored on load, like the shadow patch before them.
The only one in a latest GT session (2511-12-1 DSC_0020) sat under a highlights
wheel override, which wins, so no approved picture changed.
**Shadows/highlights color wheels**
(spec 02, right panel below the item-table sash): two `ColorWheel` widgets
set `wb_low` / `wb_high`
**directly** with live preview — drag the marker, the inverted preview
re-renders (WB only; black/exposure unchanged unless a crop is also
present). Each wheel's marker starts at the frame's **auto-found wb** (the
applied `wb_low`/`wb_high`, or a saved override), so the user nudges from the
algorithm's choice; the chosen value is stored as a direct abstract
`wb_overrides` entry (`{"shadows"/"highlights": [r,g,b]}`) — the clean ground
truth for later tuning of the production wb finder (loss = distance between
the algorithm's wb and the user's chosen wb). Precedence in the live render:
`wb_override > patch correction > detected patch`. Selecting a wheel (click
it or its `wb_lo`/`wb_hi` item-table row) lets `C` revert it to the auto
value and the note box attach to it. A fixed **gold pin** marks the
algorithm's auto wb (the draggable black/white marker is the chosen value),
so the divergence is visible; the wheels **grow to fill the footer pane**
(drag the right-panel/sash wider for finer precision — `ColorWheel.resize`
re-renders the disk and re-places marker+pin from the remembered wb). The wb↔wheel mapping is pure math in
`nega_model.py` (`wb_to_wheel` / `wheel_to_wb`, a log-space zero-sum chroma
projection). **SHADOWS-WHEEL OFFSET-SIGN FLIP (2026-06-21):** `wb_low` reaches
the image ONLY through `offset_c = wb_high·offset·wb_low`, so the SIGN of
`offset` is the sign of the shadows wheel's image cast (and `|offset|` its
strength). With a POSITIVE `OFFSET_DEFAULT` (the roll's calibrated value can be
either sign — darktable allows it; this roll's is +0.006) the wheel inverted —
dragging toward magenta greened the shadows. Fix: `ColorWheel.invert` rotates the
wheel angle 180° vs the wb vector, set per frame in `_sync_wheels` from
`sign(offset)` (only the `low`/shadows wheel; `wb_high` also drives the
main gain term so highlights never flip). The STORED `wb_low` is always the true
negadoctor vector — only the UI interaction direction flips, so annotations/GT
are unchanged. NOTE: near offset≈0 the shadows wheel is correct-direction but
weak (wb_low authority ∝ |offset|). **`offset` is EDITABLE in the UI (key 9 /
slider) to EITHER sign**, so `_sync_wheels` reads the EFFECTIVE offset
(`_effective_print_value("offset")` — a `print_overrides` value wins over the
auto `params.offset`), and editing offset across zero re-syncs the wheel live
(`_adjust_print_param` + `_apply_print_value` call `_sync_wheels` for `offset`).
Originally the flag was read from `params.offset` only and never re-synced on
edit, so a user-set NEGATIVE offset left the wheel stuck inverted (user-reported,
2026-06-22). **Second hole (user-reported 2026-12-07, roll 2506-1):** RESETTING a
negative bias override (C / the slider's reset button) back to the positive auto
bias did not re-sync, so the wheel stayed un-flipped — dragging to blue turned
the shadows yellow, only on frames whose bias had crossed zero. Now
`_orient_shadows_wheel(offset)` is the one place that sets the flag: `_sync_wheels`
calls it with the effective offset, `_clear_correction` re-syncs on an offset
reset, and `_apply_live_render` re-orients from the offset it actually RENDERS
(a crop / film-base edit re-runs the direct NN, which can move the offset with no
offset edit; skipped while X shows the default). Guarded by `smoke_debug_ui`
step `offset_flips_shadows_wheel` (edit, reset, live-render paths). Corrections auto-save to
`{stem}_annotations.json`; closing writes `debug_report.txt` (patch size
changes + print overrides + wb wheel overrides included) for tuning.

**UI chrome (2026-06-20):** actions live on a **window menu bar** (View /
Select / Adjust / Navigate / Help, with the key shown as each item's
accelerator) plus a **top toolbar** of view/navigation toggles; the lower-left
panel no longer carries the big always-on key list (it's in Help → Shortcuts…).
The transient on-image text badges (NEGATIVE/DEFAULT/RE-RENDERED, global-base,
analysis-crop hints) moved OFF the image into a **status strip**
under the toolbar (`_update_canvas_status`); the gold GLOBAL box stays on the
image. The per-frame detail (exif/factor, Dmax/blk/exp/g,
scene, vignette, timings) moved from the cramped left status label into the
bottom "Selected" panel (shown via `default_info_text` when nothing is selected);
the left label is now a 3-4 line glance. The base (`common/debug_ui_base.py`)
gained optional `build_menus`/`build_toolbar` hooks (no-op for crop/dust) and an
`ITEM_PANEL_WIDTH` knob (negadoctor 360, for bigger color wheels).
**Self-run + progress + preset dropdown (toolbar, 2026-06-22):**
- **The debug UI runs the analysis ITSELF** (run mode). Lua/`main()` launch it
  with `--run` (+ `--apply` / `--preset NAME`) and NO longer
  pre-compute the session — so the FULL window opens IMMEDIATELY (empty, with a
  centered "Analyzing roll…" overlay + a progress bar **drawn ON the canvas** so
  it stays visible at any window size and re-centers on resize — see
  `_draw_analyzing_overlay`/the `_on_canvas_configure` override), then **frames
  stream into the view as each one finalizes**, the same in-window feel as
  switching a preset (no separate modal). **There is NO progress bar in the
  toolbar — progress is ALWAYS the centered canvas overlay** (`_show_canvas_message`
  / `_set_analyzing_pct` / `_clear_canvas_message`), used identically for the
  first start AND in-session preset switches; the toolbar has ONLY the preset
  combo (RIGHT-aligned) — no status text or bar next to it (the combo already
  shows the active preset; a status label there just duplicated the overlay). The
  overlay dims whatever is behind it (a frame, during a preset switch) with a
  stippled backdrop. `load_session` returns `([], {})` in
  run mode (base allows it via `ALLOW_EMPTY_SESSION`); `__init__` schedules
  `_start_initial_analysis`, which runs `process_roll` on a background thread and
  marshals back via a queue (`_initial_analysis_worker`/`_poll_initial_analysis`):
  `("progress", d, t)` → `_set_analyzing_pct` (canvas overlay); `("frame",
  session_dict, thumb)` → `add_image` + `_apply_stream_thumb` (the FIRST frame
  also loads into the canvas); `("done", images, constants)` → swap to the
  canonical reload (picks up the constants dict), capture
  `_orig_images`, restore any seeded global-base override. **Progressive
  appearance is bounded by the roll-wide reductions:** no frame finalizes until
  stage 0/A/B1 + the global film base + roll-median wb are done, so frames stream
  in during the frame-parallel **stage B2** — which is why **B2 also ticks the
  progress bar**, so the bar tracks the frames actually appearing instead of
  stalling. **Progress ticks are COST-WEIGHTED by MEASURED per-stage wall time**
  (`_PROG_W_VIG/_A/_B1/_B2` = 1.5/2.8/6.0/2.2 per frame; the vignette decode
  ticks per-frame too, via `estimate_vignette(on_done=)`, not one lump). NOTE the
  slow stage is **B1** (full-frame preview render + wb region/patch search ≈ half
  the wall time), NOT the print tune (B2 renders the small crop, it's fast) — an
  earlier by-feel guess had B2 heaviest, which made the bar leap 50→100% at the
  end. Re-measure (time each `_map_frames`) if the per-stage cost shifts. **Even
  with correct weights the bar is intrinsically BURSTY** — each frame-parallel
  stage's per-frame ticks land together near the stage's end (GIL-bound lockstep),
  so the raw progress steps at stage boundaries. To make it READ as smooth motion
  the debug UI's overlay **eases the displayed value toward the real target and
  gently trickles** (`_animate_progress`: monotonic ease-up + a bounded creep to
  `target+12`, capped <99) — measured continuous + monotonic, longest pause ~1.8s
  vs the old multi-second freeze + 50→100 jump. **The
  streamed thumbnail is rendered IN `on_frame` from the buffer the analysis
  already decoded** (`fr["_loaded"]` → `_render_thumb_from_lin`, a downscaled
  invert), NOT re-loaded from the TIFF on a separate thread — that separate
  thread was starved by the 8-worker analysis pool, so thumbnails used to appear
  in one burst only after analysis freed the CPU. Streaming is wired through
  `process_roll(on_frame_done=)` → a new `_map_frames(on_result=)` that fires per
  finalized item in order, on the caller's thread; the `roll` dict is built
  BEFORE B2 so streamed frames carry full roll context. The progress callback also prints
  `PROGRESS|d|t` so the Lua foreground (annotate-apply) flow streams it. The UI
  writes `negadoctor_results.txt` (the vignette the Lua apply step still reads) +
  the debug sessions itself. `main()` for debug-UI modes now ONLY launches the UI
  (seeding annotations first for apply mode, which is analysis-independent;
  collecting durable annotations after); InPlace (non-UI) modes still run
  `process_roll` + `write_results` in `main()` unchanged. **Base support
  (`common/debug_ui_base.py`):** opt-in `ALLOW_EMPTY_SESSION` (no empty-session
  error, no auto-load of image 0), `add_image()` + `_make_thumb_row` (extracted
  from `_populate_thumb_list`), `_apply_stream_thumb(i, pil)` (apply an
  already-rendered thumbnail directly) + a persistent `_stream_thumb`/
  `_poll_stream_thumbs` for late background renders, `_load_existing_annotations_for(img)`,
  and `images[0]`/`_on_close` guards — all no-ops for crop/dust. **The centered
  canvas progress overlay** (`_show_canvas_message` / `_set_analyzing_pct` /
  `_animate_progress` / `_clear_canvas_message` / `_draw_analyzing_overlay` + the
  `_analyzing` branch of `_on_canvas_configure`) **also lives in the base now**
  (moved out of this file 2026-06-23) so the **dust UI reuses it** for its on-demand
  detection — it was always meant to be shared.
- **Preset dropdown:** a readonly `QComboBox` lists the bundled tuning presets
  (`presets/*.json`, via `_preset_names`) plus `(as exported)`. Selecting one
  **re-runs the WHOLE analysis** under that preset's `Tuning` on a **background
  thread** (window already up, so async via a queue — `_start_reanalysis`/
  `_reanalysis_worker`/`_poll_reanalysis`/`_finish_reanalysis`, progress shown by
  the same centered canvas overlay as first start; Qt widgets are GUI-thread
  only so the worker touches no widgets), swaps every frame's img_dict in place, and refreshes renders/
  thumbnails. `frame_session_dict` in `auto_negadoctor.py` (extracted from
  `write_debug_sessions`) builds the per-frame session dict in memory so the swap
  reuses the exact write/load shape. User annotations (keyed by stem) carry over
  and re-apply on top of the new params; `(as exported)` restores a pristine
  deepcopy of the original session (`_orig_images`).
- **The active preset is BAKED into the on-disk session (`_persist_active_session`,
  2026-06-28).** Selecting a preset (or "(as exported)") and closing the window
  both re-write every `{stem}_debug_nega.json` from `self.images` via
  `auto_negadoctor.write_session_dicts` with that preset's FULL constant block
  (`frame_constants(cfg)`) + its name (`preset` field), and refresh the in-memory
  `self.constants`/`data["constants"]` (so the report's "constants at time of run"
  agrees) and any existing annotation file's `applied` baseline. WHY: a GT/session
  folder is created by switching off the start preset (`default.json`, which the
  user doesn't use) onto a chosen one, annotating, and COPYING the temp dir into
  `fixtures/rolls/<roll>/correct-inversion/`. Previously a switch updated only the
  in-memory img_dicts, so the saved `params`/`constants` stayed on `default.json` —
  and calibration's `gt_params_for_frame` (`p = dict(fr["params"])`) scored every
  NON-annotated field against the wrong base. Now the folder is **self-contained**:
  the render reads its baked `params`, so a deleted preset still opens & renders
  identically (the `preset` name is provenance only). On RE-OPEN, the baked `preset`
  name sets the dropdown label / seeds the preset cache (so re-selecting it is an
  instant hit, never re-loads a possibly-deleted JSON), and a name no longer bundled
  is appended to the dropdown but backed by the baked params; `(as exported)` is the
  always-available baked-state fallback (offered in `--review` too, mapped to the
  precomputed `live_default`). To REPAIR a folder baked under the wrong preset: open
  it, pick the right preset, confirm the look, close — persist rewrites the files.
  Persist is **non-review only** (in review the dropdown drives `review['live']`,
  not the base). Smoke-tested (`preset_persist`).
- Both paths share `_call_process_roll` (cfg from preset, source negatives from
  `_source_image_paths` — loaded frames' paths, else the session-dir TIFFs/JPEGs)
  and `_make_progress_popup`/`_set_progress`. Smoke-tested (`run_mode_initial` +
  `preset_reanalyze` steps).
**Global film-base OVERRIDE (Adjust → "Set global film base from this
frame"):** the auto winner (the NN film base's) can be overridden — the
CURRENT frame's effective film base becomes the roll-wide base and every frame's
Dmin is transferred from it via `dmin_for_frame` (exposure-factor ratio, the
same math the pipeline uses). Stored as a snapshot `{winner_rgb, winner_factor}`
in the SOURCE frame's annotation (`global_base`; one source at a time).
**The whole roll is then RE-ANALYZED against it** (2026-11-30):
`process_roll(base_override={winner_rgb, winner_factor, source_stem, rect})`
replaces the auto winner from stage B1 on, so the crop and the direct
inversion see the chosen base (the NN film base still runs; its replaced winner
is kept as `roll["auto_base"]`). `frame_session_dict`
records both in `film_base.base_override` / `film_base.auto_base` (only on a
forced run — plain sessions are byte-identical). The UI compares that baked base
with the ACTIVE override: while they differ (`_base_preview_active`), the old
Dmin swap in `_corrected_params` (`_global_base_dmin`) is shown as a quick
PREVIEW (orange status-strip note) and `_reanalyze_for_base` runs — served from
`_preset_cache` when this (preset, base) was analyzed before (key
`_analysis_cache_key`: plain label for the auto base, a tuple for a forced one;
"(as exported)" matches `_orig_images`), else a background `_start_reanalysis`
(a base change arriving mid-run sets `_base_reanalysis_pending`). Once they
match, no swap is applied (the params already carry it), and `film_base_changed`
is decided by VALUE so the source frame's own corrected patch doesn't re-derive
wb over the analysis. Set / Clear trigger it automatically; Adjust → "Re-analyze
roll with current film base" re-runs it by hand. Clearing previews the recorded
`auto_base` and restores the auto analysis (usually a cache/export hit). Preset
and film-type switches pass the active override too (`_start_reanalysis`
defaults to it); "(as exported)" re-runs the export's own preset
(`_preset_to_run`). The FIRST analysis honors a saved override: run mode reads
`global_base` straight from the session's annotation files
(`_saved_base_override_on_disk` — continuous edit seeds them from the durable
sidecars before the UI starts). Not available in a calibration review session
(preview only). Smoke-tested (`global_base_override` = preview,
`global_base_reanalyze` = full re-analysis + persistence + clear/cache revert).
**The override keeps the film-base rect (2026-12-26, roll 2103-1):** both
pipelines now take `winner_rect` from the override's `rect` (Python already did)
and, when a saved override carries no rect but its source frame IS the NN
winner, fall back to the auto winner's rect; the UIs' `detected_rect` also
falls back to `film_base.auto_base.rect` / `film_base.nn.rect` on the NN winner
frame for old saved sessions. Before, the Rust pipeline set `winner_rect = None`
on any override, so the film-base frame (★ global base) showed no box at all
("detected: none", pressing 1 drew nothing).

**Frames the analysis FAILS (2026-12-11, roll 2208-1).** A failed frame
(`fr["error"]`, e.g. "NN crop: degenerate NN crop … (no roll median to use)") has
no session dict, so it is not in the strip. The trap that hid 35 of 38 frames:
a global film-base override saved in an earlier session (continuous edit seeds it
from the durable sidecar) was 0.24–0.55 D denser than the roll's base. 10–85% of
every frame's pixels were clearer than it, which is impossible for real film. The
NN crop reads its edge profiles against the base, so it gave up on 35 frames,
including the override's own source frame. The UI then dropped the override
(`_restore_global_base_override` only looked at frames shown) and re-analyzed
against the auto base, but only over the 3 frames shown. The override stayed in
the hidden frame's annotation file, so every run repeated it. Fixed:
- the status strip (red ⚠) and the info panel say how many frames failed and
  why, grouped by reason (`_failed_frames` / `_failed_frames_text`). When an
  override is active, they point to *Clear global film-base override*;
- an override whose source frame failed is restored from its annotation file
  (run mode), so the UI holds the base the frames were analyzed with.
  Clear / Set also remove `global_base` from frames not shown
  (`_drop_unshown_global_bases`);
- in run mode a re-analysis (Clear / Set base, preset, film type) runs over the
  whole export (`_source_image_paths`), and frames that now succeed join the
  strip in roll order (`_merge_frames` + `_install_images`; a frame shown that
  fails a re-analysis keeps its old dict, as before). A saved session's frame
  set is unchanged.
Verified on a hard-linked copy of that roll: 3 frames + the override restored
→ Clear → all 38, raw0000's file without the override, `applied_results.txt`
38 frames.

**An IMPOSSIBLE saved override is now ignored automatically (2026-12-25, roll
2205-07-1, PrimeFilm XEs):** a stale durable sidecar (raw0000) still carried a
`global_base` override from an older session at rgb 0.571/0.214/0.068, while the
roll's pixels are as bright as 0.907/0.443/0.224 — 9–89% of every frame's pixels
were clearer than the override (median 65%). Both UIs seeded it and opened with
only 4 of 40 frames: 36 failed "NN crop: degenerate NN crop … (no roll median to
use)", the other 4 got nonsense crops (up to 60% margins). Fix in BOTH
pipelines (`auto_negadoctor.base_override_brighter_frac` /
`pipeline::base_override_brighter_frac`): before applying an override, measure
on a downscaled copy of every good frame the fraction of pixels with any channel
above that frame's Dmin × `BASE_OVERRIDE_BRIGHTER_TOL` (1.05); if the roll's
median exceeds `BASE_OVERRIDE_MAX_BRIGHTER_FRAC` (0.20), the override is
physically impossible for a film base — print a warning, ignore it (use the
automatic NN base), and record `base_override_rejected` in the roll / each
frame's `film_base`. A valid override (the auto base: median ~0.01%; a
deliberately darker synthetic test override [0.9,0.5,0.3]: 12.7%) is still
honored. Python drops the rejected `global_base` from the annotations (`_drop_rejected_base_override`)
and says so in the info panel; Rust clears it from the session annotations + the
durable sidecars (`durable::clear_global_base_override`) and shows the note in
the UI. Test: `tests/test_base_override.py` (synthetic roll: valid override
applied, too-dark override rejected → all frames analyzed with auto base).

**Film-scanner rolls (2026-12-11, roll 2208-1, PrimeFilm XEs).** The scanner crops
each frame itself (17 sizes in 38 frames, 1999x1334…1360, + 4 portrait), its TIFFs
carry no shutter time / aperture / ISO / lens, and no frame shows a holder,
rebate or gap. Vignette — fixed:
- `vignette_envelope` used to fold only frames of the FIRST frame's exact size
  (1 frame → "too few frames"). It now pools the frames within `VIG_SHAPE_TOL`
  (2% per dimension, a module constant: nothing to fit, every GT roll has one
  size) of the most common size, resampled onto its grid (`_resample_nearest`);
  other sizes stay out. A one-size roll folds exactly as before (verified
  bit-identical on 2512-2601-1 + 2209-3; all 12 GT rolls have one size).
- The fallback `DEFAULT_VIGNETTE` (the DSLR rig's) now applies only to a
  CAMERA scan (`camera_scan`: some frame's EXIF has a shutter time);
  anything else gets NO correction (`vignette_fallback`: `vig = None`,
  `vignette_info.no_camera`; no `VIGNETTE` line → Lua writes no lens entry).
  The scanner's envelope, pooled, is flat within 1% out to r = 0.86 (fit
  "negligible"); the rig's default added ~30% of corner falloff that isn't
  there. The vignette calibration agrees since 2026-12-16: that negligible
  fit is no rejection there (see "Calibration sessions", vignette).
Still open (they need a decision, not a fix): with no film base on any frame,
the NN film base picks the clearest SCENE feature (2208-1: a post on raw0000,
also the strip the user's override sampled). The NN crop, trained on holder
scans, hugs the edges on 33 of 38 frames but cuts 6–19% into the picture on 5
(raw0005 top 18.7% escaped the roll guard; probably the wide-rebate check reading
bright scene areas of the pseudo-base's colour as rebate). Tests:
`test_vignette.test_near_size_frames_pooled` /
`test_fallback_camera_vs_scanner`.

**Scanner banding (spec 12, 2026-12-11; `banding.py`, full record
`specs/12_scanner_banding.md`).** 2208-1's scanner leaves one stripe at the same
place of its sensor on every frame. It sits at 67.4% of the long side, ~0.55%
of it wide, and is 3.7–8.4% brighter in the negative: a dark line of up to
−17 / 255 levels in the positive. It is a GAIN (the same at every brightness;
R ≈ G, B 2–15% stronger). Since 2026-12-16 it, the faint per-column bands
and the offset columns (below) are ONE gain field, delivered by one raster
mask per frame ("One correction" below; spec 12 "One correction"). Only rolls
that are not camera scans (`camera_scan`) are looked at.
- **Found** on the exports: a peak at the same folded position in ≥ 40% of the
  frames (`roll_consensus`). It is then **measured** on the scanner files
  (`source_paths.txt`, full resolution): the roll's aligned template, each
  frame's own position + strength. A frame needing < 1% gets nothing
  ("healed"); a file of another shape, or smaller than its export, is skipped
  (`source_mismatch`).
- **Only the smooth rows judge the band** (`_clean_rows` + `relocate`, the
  same day): row groups whose background beside the band is smooth, then the
  band is looked for again on them. Before, a median over all rows let the
  scene beside the band pull the position off it: raw0011 (trees) by 0.16%
  and raw0014 (a wall edge) by 0.07% of the long side. That left a two-tone
  line in a sky and on a wall: up to 12 levels in the positive. Now raw0011
  is ≤ 3, and raw0014 is ≤ 5, which is the wall edge itself. See spec 12,
  "A busy scene beside the band".
- `auto_negadoctor.scanner_banding` runs after stage A. It is cached across
  re-analyses (`_BANDING_CACHE`) and corrects the cached decodes
  (`banding.apply_lin`: darktable's lanczos3 export resampling at its real
  scale, `export_scale`). So the NN crop + inversion never see the band, and
  neither does any later `load_frame(path, vignette, banding)`.
  `export_scale` (2026-12-16; longest-side request 2026-12-25) models the
  Lua's request — the longest side capped at W, the short side's box
  floor(short·W/long), scale = min(max_width/w, max_height/h, 1) for W in the
  export's long side … +2 — and takes the scale that gives the export's size.
  Before, it took the median of two candidate scales that BOTH floored to that
  size, which put single-column corrections ~0.4 px off on some frame sizes
  (in the preview and the analysis, the main stripe's too; darktable was
  never affected). `test_banding` checks every size, landscape + portrait.
- The session carries `banding` (per frame, source px + `export_mirrored`) and
  `banding_roll`.
- **darktable fix (2026-12-11 → 2026-12-16, RETIRED):** ONE exposure
  instance per frame, multi_name `auto_negadoctor banding`, with a drawn mask
  (a SUM group of path rectangles, 12 levels; pixel-exact at full resolution
  but ~0.3–0.5% off at reduced scales, and it had to know the flip the frame
  would show). Verified then on 5 real frames: R −16 / G −11 / B −7 levels →
  within ±2. Its design code is deleted (git history); the Lua still knows
  the instance and its forms, to turn it off and to remove it (below).
- **One correction (2026-12-16, the user: "one good algorithm" — option B):**
  - **the field** (`banding_pattern.field`): per frame one gain per file
    pixel = the main stripes' gain × exp(−k·e) (the faint pattern) × in an
    offset column 1 − k·a·inv per row block (below), made cut-only per
    channel. k = the debug UI's strength; the main stripe is always at full
    strength;
  - **delivered** by the faint bands' PFM raster mask + 3 rasterfile + 3
    exposure instances (below), before flip in the scanner file's
    orientation — a turn in darktable doesn't move it. The PFM is n × 2, or
    n × 25 (`OFF_ROWS`) with an offset column; transposed for a portrait
    scan;
  - **why raster** (darktable-cli): a 7% stripe → 0.0000 at full resolution,
    0.11% at 1200 px wide; drawn: up to 1/24 of the band, 0.6% at 1200 px;
  - **how darktable stretches the mask file** (measured): file row k lands on
    image row k·m/R, linear between, the last row held; across x for a
    portrait scan. `apply_export` (the preview) models exactly this;
  - **no extra masks for offsets**: with ≥ 4 raster-masked consumers
    darktable 5.6 wires the middle ones to the same mask (measured), so the
    offsets ride in the 3 masks as row-varying gains.
- **Hand-off:** the debug UI writes `banding_results.txt` on close with apply,
  for scanner rolls only, one line per frame:
  `PATTERN|stem|w=|h=|pfm=<path>|ev=r,g,b|raster=…|exposure=…|blend=…` or
  `NOPATTERN|stem`; otherwise a stale one is deleted.
- **Lua** (`apply_frame_results`, after the orientation, before the crop):
  - `apply_pattern` writes the 6 instances (`parse_banding_results` reads
    only PATTERN / NOPATTERN; a file with BAND / FORM / NOBAND lines, from an
    older debug UI, leaves banding untouched and logs it — its PATTERN lines
    carried only the faint bands);
  - then `retire_drawn_banding` turns an active drawn instance off (a new
    disabled entry) — only once the new fix has landed (applied / same / off)
    or the frame needs none; a frame the new fix skips keeps the old one;
  - the summary: "scanner banding: N fixed, N turned off, N NOT fixed (N old
    stripe fix(es) replaced)";
  - the clean export disables ours (both kinds); the fingerprint ignores
    them (`xmp_without_banding`), so applying never forces a re-export;
    Remove strips them (forms + iop pairs; the PFM files stay).
- **Verified with darktable-cli** (`test_lua_plugin.test_banding_darktable`,
  Lua-written XMPs of synthetic scanner files: the main stripe 7%, a
  per-channel pattern ~0.6% and a blue offset column +0.012 on a ramp
  0.12 → 0.62): landscape (mask 2400 × 25) and portrait (25 × 2400) — every
  column flat to ≤ 0.002% in every channel, the offset column 10% → ≤ 0.06%
  on every row.
- Debug UI: **K** (View menu, toolbar "Banding fix ✓", shown only when a roll
  has bands) = with / without the fix in the view; the status strip and info
  panel say what was found.
- **Faint bands (2026-12-15, `banding_pattern.py`, spec 12 "Faint bands").**
  Besides the main stripe the scanner leaves a faint gain error per SENSOR
  COLUMN, per channel, on every frame (2208-1: ~0.2–0.5% RMS, bands ~1–4% of
  the long side; the user saw them in raw0007's shadows, raw0001/0002's sky,
  raw0004/0015). Found on each roll, nothing hard-coded (a roll without it
  gets nothing, and another pattern that develops is found the same way):
  - the frames sit on WHOLE sensor pixels (`align`: the main stripe's
    sub-pixel phase is the roll's; a frame measured > ½ px off is moved by its
    narrow bands, `register` — 2208-1: raw0026, raw0027 by 1). Rounding each
    frame's own measured position put half the roll 1 px off the other half;
  - each frame's outer 1% is left out (`BORDER_FRAC`): the crop margin / film
    edge there follows the FRAME, and in the templates it put 1.6–3.2% where
    frames' edges fell; a frame's border gets the template measured on the
    others' interiors;
  - **OFFSET columns, in every channel (2026-12-16).** 2208-1's hot blue
    column is an additive OFFSET (~0.0025 of full scale), so ~1–2% in bright
    blue and up to ~12% in dark blue (skies); it looked like it grew /
    flickered — that was the scenes (the user's catch). The user: "why do
    you think it's only blue?" — so offsets are a second, sparse per-column
    term, found per roll in every channel (`find_offsets`), taken out before
    the gain templates are fitted (`remove_offsets`) and corrected as
    themselves. The stopgaps are gone (`COL_Z` removed, `MAX_CORR` back to
    3%). Per frame and column, `offset_fit` fits d = A + k·I (d = the column
    minus its neighbours' median, I = their value) over the smooth row bins
    where the brightness changes along the column (`OFF_SPREAD` 3%), with
    A's standard error. Per roll, each frame counts by 1/se² CAPPED at
    `OFF_WCAP` = 2× the column's median weight (uncapped, one very precise
    frame decided: 2208-1 nulls reached |z| 7.5–8.1); the weighted median's
    z (scaled by the standardized residuals' scatter, ≥ 1) must be ≥ `OFF_Z`
    5.5, with ≥ `OFF_SIGN` 85% of the weight on its sign and |a| ≥ `OFF_MIN`
    1% of the channel's dark level. A plain median (z = median / (MAD/√n))
    missed a planted blue column and reached |z| 18–58 on nulls. Each frame
    gets the weighted median of its 8 nearest frames (the offset drifts:
    +0.0018 → +0.0029 along 2208-1). 2208-1: B +1039 (+0.0025, z 17.3 — the
    hot one), B −1732 (−0.0008, z −6.2), G +330 (+0.0015, z 6.1); nulls
    ≤ |4.9|. As gains: `offset_rows` re-reads the scanner file, 25 row
    factors per offset column (the median of 1/V in a window, taken at the
    window's centre and carried along the line through its neighbours — the
    first window is cut by the frame's edge), clipped 0.5–1.5;
  - per frame and channel: the roll's template (the fixed point of a joint
    scene / pattern fit, Anderson-accelerated, band-limited only afterwards —
    a band limit inside the loop left it ~15% weak) and the nearest frames'
    template, mixed by least squares against the templates' own profiles after
    the same scene fits, + the frame's own leftover, kept per band of widths
    as far as the frame's top and bottom halves agree on it (split-half);
  - only on frames with a main-stripe fix; rides in the first band dict
    (`pattern`), applied by `banding.apply_lin` (the analysis + the view see
    it); cached with the main analysis (`VERSION` in the key).
  - darktable: per frame ONE PFM raster mask next to the scanner file
    (`<stem>.banding-<hash>.pfm`, ~84 KB, more with offset columns; the hash
    because rasterfile never re-reads a changed file — old ones are never
    deleted) + 3 rasterfile + 3 exposure instances (`auto_negadoctor pattern
    R/G/B`, before flip) — since 2026-12-16 they carry the whole field (the
    main stripe + offsets too, see "One correction" above). Red takes
    rasterfile instance 0: with three NEW instances darktable 5.6 wires the
    green exposure to the red mask (measured); a frame whose base rasterfile
    is the user's own is skipped with a warning. Remove strips the 6 entries
    (the files stay).
  - debug UI: per-frame strength 0–200% (toolbar "Faint bands", wheel steps
    5%, Adjust → Faint scanner bands; `banding_strength` in the annotations,
    100% not stored); K turns both fixes off in the view.
- **Ground truth + calibration (2026-12-16**, the user: "when I open GT for it,
  I see the new algo is not applied … I want to open that GT and apply todays
  banding fixes for it and save the new GT and then participate in
  calibration. Calibration should be done on the frame without banding"):
  - a saved session keeps the fix it was saved with (its frames' `banding`).
    `banding_roll.version` (= `banding_pattern.VERSION`, now the version of the
    WHOLE fix, main stripe too) says which. A scanner roll's session with
    another version (or none) says so when it opens and in the status strip;
    `check_gt_rolls` (the manager's Ground truth tab) flags it;
  - **Ground truth → Update scanner banding fix** (`_update_banding_fix`)
    re-runs the session's own preset on the approved film base, which brings
    today's fix (process_roll reads `source_paths.txt` next to the roll's
    TIFFs). It keeps the approved picture as your overrides, like a preset
    switch (`intent="banding"`). It refuses on a camera roll, or when a
    frame's scanner file is missing (that frame's fix would be lost);
  - the look comes from the SAVED session's `shown` record on every frame
    you haven't edited in the window (`_edits_at_open`, `_source_shown`).
    Today's code re-derives a corrected crop's look a little differently from
    what you approved. On 2208-1 the `export_scale` fix moved the old main
    stripe's preview ~0.4 px, so 36 of 38 NN re-runs differed: gamma ≤ 0.003,
    exposure ≤ 0.002, black ≤ 0.001;
  - Save as new keeps the update;
  - **calibration decodes the frames with the fix production applies**
    before the crop and the inversion. crop_nn_dataset, nn_direct_dataset and
    run_quality_tests' renders pass `fr["banding"]` (process_roll's, today's
    version). Their cache keys add `an.banding_signature`: the fix's version
    + the scanner files, "" on a camera roll, whose caches stay valid.
    nn_direct_dataset warns when a look was approved under an older fix;
  - renders without a pipeline run (orientation_nn_dataset,
    heldout_examples) use the fix the frame was SHOWN with
    (`rqt.session_banding` / `gt_shown_banding`: the session's bands at your
    strength);
  - the film base is the exception, as in production: its stage-A pixels are
    read before the banding analysis;
  - verified on a temp copy of 2208-1 (hard-linked TIFFs, 91 s): the picture
    after the update = the saved records on 38/38 frames; the look, crop and
    film-base ground truth the loaders read are identical on 38/38; all 38
    frames carry today's fix (faint pattern + the 3 offset columns); the opened
    session is byte-identical. Test: `test_add_gt_roll.test_debug_ui_banding_update`.

### Rust debug UI (`auto_negadoctor_rs/`, Phase 1, 2026-12-20)

A standalone Rust reimplementation of the debug UI in `auto_negadoctor_rs/`
(egui/eframe 0.38, rayon) — a separate crate + binary `nega-debug`, coexisting
with the Python UI (which stays untouched as fallback/reference). User
requirement: speed up rendering/UI/NN and parallelize, then make the NN
analysis itself Rust so the Python debug UI is not needed. Delivered in phases:
**Phase 1 = viewer + live edits + annotations/report/apply hand-off; Phase 2 =
Rust NN reanalysis** (film base / crop / direct inversion / orientation). Phase
2 first milestone (2026-12-21): the **direct-NN inversion runtime** is ported
(`src/nn_direct.rs`, parity with Python `nn_direct.py`) and the UI repredicts
params on a corrected crop / film base / global base like Python's
`_nn_repredict` (`--nn-check`, `--nn-predict` CLI helpers); then the **film-base
NN runtime** (`src/film_base.rs`, parity with Python `film_base_nn.py`, colour +
B&W) and the **crop NN runtime** (`src/crop_nn.rs`, parity with Python
`crop_nn.py`, colour + mono, wide-rebate and roll-median guards) were ported
(`--film-base-check`/`--film-base-predict`, `--crop-check`/`--crop-predict`
CLI helpers); then the **orientation NN runtime** (`src/orientation_nn.rs` +
`src/onnx.rs`: embedded ONNX MobileNet-v3 executor, 4 views, logistic head +
prior) and the **whole roll pipeline** were ported (`--orientation-check`,
`--analyze [--annotate-apply|--ui]`):
vignette, film type, film base, crop, B&W neutralization/stock, direct
inversion, orientation, durable annotation seeding/persistence; then the
**scanner-banding analysis** (`src/banding_analysis.rs` + correction in
`src/banding.rs`, 2026-12-22: `banding.py` + the analysis side of
`banding_pattern.py` — main stripe detection/measurement, faint per-column
pattern with registration + own split-half part, offset columns, mirrored flags
from `orientation_state.txt`, correction applied before crop/inversion,
`banding_roll`/`banding` session records and the existing PFM hand-off), and
`--analyze` now matches Python on a synthetic scanner roll. UI extras
2026-12-22 (`src/reanalyze.rs`, `src/display_icc.rs`, ui.rs): preset dropdown
+ background re-analysis (Rust pipeline; GT sessions preserve their approved
film base / crop / look / orientation as overrides via `_gt_capture` /
`_gt_materialize` ports; switched session persisted; `(as exported)` restores
the original analysis), film-type selector (Auto/Colour/B&W), **Save as new
GT session** (sibling session from the working copy + fresh manifest with
`from`, never writes the opened session, window re-points), **Update scanner
banding fix** (re-runs the session's preset with today's analysis, approved
look from saved `shown` records on unedited frames preserved), and **monitor
ICC display color management** (`P` / toolbar; matrix+TRC ICC, with a Windows
`mscms` fallback for LUT-only profiles, Windows `GetICMProfileW` +
`NEGA_DISPLAY_ICC=<path>|off`, applied to displayed bitmap/thumbnails only;
matrix path cross-checked against PIL ImageCms within 1 level on
AdobeRGB/eciRGB profiles, mscms fallback mean diff ~0.5 levels), and
**calibration review mode** (`src/review_build.rs`
+ ui.rs + CLI `--review <calibration_session_dir> [roll_id]`: builds a review
roll from config/results (trainer model override / fitted tuning overrides,
GT payloads from the newest saved session's `shown` records), meta-only
`review_meta.json` sessions build the first roll in-window, multi-roll
switcher, R/toolbar cycles FITTED→GT→live skipping missing GT frames; preset
dropdown enabled only on live and re-runs into `review.live`, restoring
`live_default` on default/(as exported)). The Lua
`AutoNegadoctor_Rust` action now launches `nega-debug --analyze --annotate-apply`
directly (no Python); see `auto_negadoctor_rs/README.md`.

- **Build/binary:** `cargo build --release --manifest-path
  auto_negadoctor_rs/Cargo.toml` → `auto_negadoctor_rs/target/release/
  nega-debug[.exe]` (debug build also works). Resolution order
  (`rust_ui_binary()` in `auto_negadoctor.lua`): `$NEGA_RUST_UI`, release
  binary, debug binary.
- **Lua actions:** **AutoNegadoctor_Rust** (= `export_and_edit(true)`: same
  continuous-edit/blocking flow as AutoNegadoctor, including the finish dialog
  and Lua-side apply/delete) and **AutoNegadoctor_Rust_Apply_From_Folder**
  (= `export_apply_from_folder(true)`: same folder-pick flow but launches
  `nega-debug --choose-dir --apply`). `export_and_detect`/`export_and_edit`/
  `export_apply_from_folder` take a `rust_ui` flag; the Rust path checks the
  binary exists before launching and the Lua Rust actions never invoke
  Python (the old `--rust-ui` flag is gone from Lua). Both actions/events
  are registered and destroyed alongside the existing ones.
- **Rust CLI:** `<session_dir> [--apply]`, `--choose-dir [--apply]` (native
  PowerShell WinForms FolderBrowserDialog; prints `CHOSEN_DIR|<path>` + flush,
  cancelled exits without UI), `--render <dir> <stem> <out.png>
  [--compare-default] [--negative]`, `--headless-apply <dir>`, `--check
  <dir>`; Phase 2 helpers `--nn-check <dir>` (direct-NN parity on every frame
  with `inversion_nn`), `--nn-predict <dir> <stem> [--border l,t,r,b]
  [--dmin r,g,b]` (params JSON), `--film-base-check <dir>` /
  `--film-base-predict <dir> [--model NAME] [--bw 0|1]`, `--crop-check <dir>
  [--model NAME]` / `--crop-predict <dir> [--model NAME]`, `--orientation-check
  <dir> [--model NAME]`, `--banding-analyse <out.json> <images...>` (scanner
  banding analysis JSON), `--review <calibration_session_dir> [roll_id]`, and
  `--analyze [--preset NAME] [--bw-mode auto|on|off]
  [--annotate-apply|--ui] <images...>` (full Rust roll pipeline; `--annotate-apply`
  seeds durable annotations, opens the UI blocking with apply, persists durable
  annotations and prints `APPLIED_RESULTS_READY`; `--ui` opens without apply).
  Test hook
  `NEGA_UI_AUTOCLOSE=<mode>` mirrors Python's
  `CLOSE_DIALOG_AUTOCONFIRM`: closes after the first frame renders (or fails);
  `NEGA_UI_AUTOSWITCH_PRESET` / `NEGA_UI_TEST_SAVE_GT` /
  `NEGA_UI_TEST_UPDATE_BANDING` / `NEGA_UI_TEST_REVIEW_SOURCE` exercise the
  matching UI flows in tests.
  `discard`/`0`/`no` = no apply, `delete` = apply+delete, anything else =
  apply (`tests/smoke_bridge.py` uses `apply`).
- **Scanner-file raw cache (2026-12-26):** each scanner frame's full-res raw
  is needed by three banding passes (main stripe, faint-pattern prep, offset
  rows). Rereading them from a network share made roll 2208-1 take 12 min
  (three full passes), but caching every decoded raw unconditionally (the old
  prefetch) OOM-killed roll 2103-1's 40 × 200 MB raws. `banding_analysis.rs`
  now keeps a memory-aware LRU `RawCache`: budget = min(62 % of physical RAM
  minus the process's working set minus 600 MB, available commit minus 2 GB);
  `NEGA_RAW_CACHE_MB` overrides it (0 = off). A roll that fits (2208-1:
  38 × 50 MB ≈ 1.9 GB) is decoded once (cache hits 75, misses 38 → 185 s vs
  491 s); a bigger one caches only what safely fits and rereads the rest, and
  cached frames are processed first in the pattern/offset passes so a partial
  cache still saves its full capacity. Concurrent uncached decodes stay capped
  by `NEGA_RAW_READERS` (default 2) so transient buffers stay bounded.
- **Parity (Phase 1):** rendering matches Python's `render_negadoctor_srgb8`
  exactly (linear Rec2020 TIFF + ICC, vignette, banding field, working→sRGB
  colorout, B&W stock/neutral). On GT fixtures and a synthetic roll,
  `applied_results.txt` / `banding_results.txt` / `debug_report.txt` are equal
  to Python's (report `Run wall time` line included when the session carries
  `run_wall_time_s`); annotation `shown` differs only on crop-corrected frames
  because Phase 1 does not re-run the direct NN (`_nn_repredict`) on a
  corrected crop / film base — the stored params are kept and local
  corrections (Dmin sample, print/wb overrides, global-base preview, crop
  output, orientation, banding strength, notes) still flow into
  `applied_results` and the report. Phase 2 added direct-NN reprediction:
  `nn_direct::Model::predict_frame` reads the frame's `inversion_nn` record
  (`model_ref`, `roll_ctx`, `exposure_ratio`) and reproduces Python's
  `predict_frame` bit-compatibly (maxdiff <= 1e-15 on synthetic colour + B&W
  rolls, including crop / film-base / global-base edits in `edit_parity`). A
  film-base patch samples the negative with numpy's float32 sequential mean
  (`neg_rgb_at`) for exact parity. Unedited frames must carry NO
  `print_overrides`: egui `Slider::max_decimals` / `step_by` round the bound
  value and mark `changed()`, so the print sliders keep the default precision
  and only `resp.changed()` stores an override. Film-base NN (`film_base.rs`):
  frame pixels / roll cells / film-type / MLP / mode pooling / B&W bias match
  Python on synthetic colour + B&W (`--film-base-check`, maxdiff ~4.7e-8).
  Crop NN (`crop_nn.rs`): canonical INTER_AREA, edge profiles, dilated CNN
  ensemble, quantile, wide-rebate guard, roll-median guard, degenerate
  fallback match Python's stored crop records exactly (margins/spread 0.0 diff)
  on synthetic colour, wide-rebate colour and mono B&W rolls (`--crop-check` /
  `--crop-predict`); `tests/smoke_bridge.py` covers all three paths. Orientation
  NN (`orientation_nn.rs` + `onnx.rs`): hand-parsed ONNX graph (Conv/… ops,
  float32 initializers; `npz.rs` now reads Fortran-order `.npy`), Render +
  4-view INTER_AREA input + 2×2 pool + logistic head match Python's stored
  suggestions exactly on rounded p/conf/turn/flag (`--orientation-check`).
  Scanner banding (`banding_analysis.rs` + `banding.rs`): main-stripe
  detection/measurement (exports' profiles → roll consensus → strips/template/
  strength/gain on the scanner files), faint per-column pattern (bin/chunk
  scene fit, Anderson-accelerated joint roll template, near + own templates,
  registration, split-half own part, offset columns + row blocks, correlation
  encode), `export_mirrored`/`rows_mirrored` from orientation_state.txt, the
  gain field applied to the loaded negative before crop/inversion, and
  `banding_roll`/`banding` session fields; parity with Python on synthetic
  scanner rolls (bands/gains exactly, pattern rms/mix/offsets/registration
  within f32 rounding, corr maxdiff ~3e-7; tiny 1-ulp f32 `log`/blur L
  differences give ≤1e-5 param differences on the scanner roll). Pipeline
  (`pipeline.rs`): preset stage resolution, vignette estimate/fit +
  fallback, film type, film base, crop, B&W neutral/stock, direct inversion,
  orientation, `negadoctor_results.txt` + `{stem}_debug_nega.json` (constant
  block included); matches Python's results and sessions on synthetic colour,
  radial-falloff and B&W rolls; candidate frames/edges parallelized with rayon.
  `durable.rs`: continuous-edit seeding (durable sidecars with XMP/flip stamp
  checks, applied-XMP reconstruction) and persistence (close-choice params/flip
  stamps). Lua `AutoNegadoctor_Rust` runs `nega-debug --analyze --annotate-apply`
  directly; the Python code has no Rust bridge or Rust references. Vignette 16-bit clip masks, `source_16bit_tiff` and the
  clamped-16-bit warning are ported too (verified parity vs Python on a
  synthetic 16-bit TIFF roll, maxdiff 2.6e-10). LUT-only monitor ICC profiles
  use the Windows `mscms` fallback (matrix/TRC parser first). UI extras done: preset dropdown/re-analysis/film-type switch,
  monitor ICC display CM (P), Save-as-new GT session, Update scanner banding
  fix, calibration review mode (`--review`, meta-only roll builder in-window,
  multi-roll switcher, R FITTED→GT→live), plus mask view M, clip overlay/meter
  L, snapshot S/Z/D. Thumbnails are rendered for every frame in one background worker on open/re-analysis (no visiting required), and a full **menu bar** mirrors Python's View / Select / Adjust / Ground truth (Save as ground-truth
  roll, Save as new, Update banding) / Navigate / Help (with legend/shortcut popups and the matching shortcuts Space/B/G/O/T/H/F, print-param selection keys and arrow pan).
- **Saved GT sessions are read-only in Rust too:** `Session::load` detects
  `gt_session.json` (not a `.gt_work.json` working copy), copies the session
  files (`*_annotations.json`, `*_debug_nega.json`, `gt_session.json`,
  `orientation_state.txt`) to `%TEMP%/negadoctor_rs_gt_edit/<roll>__<session>__
  <pid>_<stamp>/`, edits that, and hands `close_choices.txt` /
  `applied_results.txt` / `banding_results.txt` to the opened folder
  (`handoff_dir`); `debug_report.txt` stays in the working copy (discarded on
  exit). GT files stay byte-identical; working copy removed on exit.
  `--headless-apply` / `--check` / `--render` use `load_plain` and operate on
  the given folder directly (CLI/parity checks).
  Missing `negative_path`s are relocated like Python's `_relocate_negatives`:
  `<stem>.{tif,tiff,jpg,jpeg}` in the session folder and up to 3 parents.
- **Phase 1 UI subset:** frame strip/thumbnails, zoom/pan, histogram/pipette,
  markers, print sliders, wb wheels + drag values, film-base rect picker
  (sampled), global base set/clear/preview, crop rect picker, banding strength,
  orientation turns, notes, copy/paste look, brighter/darker, reset, view
  toggles (vignette/banding/negative/compare-default/markers), analysis-crop
  mask views (M: normal / red tint / hide rejected; hide honors crop
  correction), clipping indication (L: red/blue overlay + toolbar percentages,
  histogram content-only in hide-rejected mode), snapshots (S take / Z restore
  the 5 snapshot annotation fields / D compare frozen render). Not ported yet:
  preset dropdown/re-analysis/film-type switch, monitor ICC display CM (P),
  Save-as-new GT session, Update scanner banding fix, review mode; Phase 2
  adds native NN inference + reprediction and the Python-free launch.
- **Tests:** `auto_negadoctor_rs/tests/smoke_bridge.py` (run with
  `uv run python auto_negadoctor_rs/tests/smoke_bridge.py`): synthetic TIFF
  roll → real `nega-debug --analyze --annotate-apply` flow → Rust UI
  autoclose/apply → compares `applied_results.txt`/`debug_report.txt` vs
  Python debug UI, checks untouched frames have no overrides, `--nn-check`
  direct-NN parity, corrected crop / film-base / global-base `shown` parity vs
  Python (`edit_parity`), film-base NN parity (`--film-base-check` /
  `--film-base-predict`, colour + B&W), crop NN parity (`--crop-check` /
  `--crop-predict`, synthetic colour, wide-rebate colour and mono B&W rolls),
  `--orientation-check` orientation NN parity, `--analyze` / `--analyze
  --annotate-apply` direct Rust pipeline parity (results + sessions + apply
  hand-off vs Python), scanner-banding parity on a synthetic scanner roll
  (stripe + faint pattern + offset columns: `banding_roll`/`banding` records vs
  Python, params/crop within tolerance, and the `banding_results.txt`
  PATTERN/PFM hand-off), Rust UI preset re-analysis parity (autoswitch to
  `default` vs Python's default analysis) + Save as new GT session (sibling
  session written, opened GT untouched), GT read-only working-copy/hand-off
  behavior and negative relocation. Verified pass 2026-12-22; `test_lua_plugin.py`
  still passes after the Lua edits.

### Testing approach

Same two obligations as auto_retouch: RUN after changes, EXTEND for new
behavior (and self-test non-trivial checkers).

- `tests/test_forward_model.py` — pure math: tuner-formula round-trips
  (film base → black, densest → 0.96 target, white patch exactly
  neutralized), hex encode/decode incl. a real manual XMP blob, and the
  color-wheel ↔ wb mapping (`test_wheel_mapping`: neutral→center,
  wb→wheel→wb round-trip, max(wb_low)=1 / min(wb_high)=1 + range clamp over
  the whole disk), and the **histogram-distance loss** (`test_histogram_distance`,
  spec 04: identity→0, a uniform brightness lift→luma EMD ≈ Δ/256 with the color
  term ~0, a pure chroma cast→color term >0 with luma_signed tiny, EMD monotone
  in shift, clip-mass detection).
- `tests/fixtures/rolls/<roll_id>/` — ONE folder per annotated roll, holding
  EVERYTHING for that roll together (see `fixtures/rolls/README.md`): its
  linear-Rec2020 float TIFF exports (**NOT committed** — `*.tif` is
  `.gitignore`d, ~1.2GB/roll at 2000px, regenerated from the source raws), its
  tracked `exif_params.txt`, and its annotation
  session subfolders. The roll id is the folder name — **no `roll.txt`**.
  Detection is resolution-independent (size constants are fractions of the
  frame), so any export width works. Annotation sessions are dated subfolders
  so multiple sessions per stem coexist (2026-06-11_taste: patch/print
  corrections; 2026-06-12_crop_roll: 15 hand-drawn content crops, third
  annotation round — the HARD-TRUTH set for crop containment;
  2026-06-13_wb_print_roll: the full 37-frame roll tuned with the shadows/
  highlights color wheels + print sliders — wheel-picked `wb_overrides`
  (wb_low/wb_high, normalized) and `print_overrides` (black/exposure/gamma),
  the HARD-TRUTH set for the wb/print ground-truth gate; `run_quality_tests`
  also reports user-chosen vs applied wb as the tuning target) or a flat set of
  `*_annotations.json` (roll `2510-11-1`). Crop/patch rects are stored as
  **NORMALIZED fractions** of the frame (resolution-independent); debug_ui.py
  normalizes on save / denormalizes on load (px internally), and
  run_quality_tests denormalizes via `_rect_to_px`. The containment check
  allows a 1px slack (`CROP_CONTAINMENT_ROUND_TOL`) for cross-resolution denorm
  rounding — real over-includes are many px.
- `tests/run_quality_tests.py` — `discover_rolls()` ITERATES over every
  `fixtures/rolls/<roll_id>/` that has local TIFFs (SKIPs with a
  repopulate-from-darktable message when none); per roll: invariants (param
  ranges, wb normalization max(wb_low)=1 / min(wb_high)=1, Dmin orange
  ordering, exposure-ordering consistency Dmin_i/Dmin_j ≈ factor_i/factor_j,
  patches in bounds/outside border, hex round-trip; checker has a self-test)
  + annotated-frames report + **ground-truth HARD gate** (`check_ground_truth`,
  self-tested: production wb_low/wb_high/black/exposure/gamma must match the
  wheel/print annotations within strict tolerances `TOL_GT_*`; per-stem
  field-level last-writer-wins across sessions; prints a per-param aggregate
  median/max-delta dashboard — FAILS by design: the strict per-frame gate is
  irreducible taste, NOT a tuning bug, so this stays RED) + **histogram-match gate** (`check_histogram_match`, spec 04,
  self-tested: renders the production params and the GT-params (annotation
  `corrected` over production Dmin/D_max/offset/soft_clip) over the content crop
  **as FLOAT at 14-bit bins with a denser sample** (HIST_BINS=16384,
  HIST_SUBSAMPLE_FRAC=0.001) and reports median EMD (luma/color) PLUS the
  top-highlight percentile gap (|ΔP99.9|, |ΔP99.99|, hl-color); informational
  dashboard + a REGRESSION guard vs the committed per-roll
  `histogram_baseline.json` — FAILs if median total EMD grows beyond
  `HIST_REGRESS_EPS` OR median highlight |hi999| beyond `HIST_HL_REGRESS_EPS`.
  Inert until the baseline exists (regenerate when bins/subsample change — the
  baseline records both). This is the param-INVARIANT picture-match signal that
  drove the spec-04 PRINT_GAMMA + PRINT_HI_CEIL retunes; the strict
  per-frame match stays the red-by-design `check_ground_truth`. **COLOR SPACE OF
  THE LOSS (2026-06-21):** `_render_crop_rows` renders through
  `nega_model.working_to_srgb` (linear Rec2020 working profile → display sRGB),
  so the picture-match EMD is measured in the SAME proper-sRGB space the user
  evaluated and darktable EXPORTS — NOT the old bare-OETF-on-Rec2020 space (the
  display-bug colorspace), which skewed the luma/chroma terms toward yellow and
  tuned the 'look' against colors no one ever saw. sRGB (device-independent) is
  deliberate — the monitor ICC profile (the debug-UI display CM) is a per-display
  detail kept OUT of the loss so calibration stays reproducible. The GT itself is
  stored as PARAMS (colorspace-free), so what the user saw is captured regardless;
  this fix only aligns the algorithm-tuning loss with it. PRINT_GAMMA/
  PRINT_HI_CEIL were derived under the OLD metric — re-derive via
  `calibrate_histogram_match.py` before arming a `histogram_baseline.json`) +
  baseline diff vs
  `tests/baseline_session/<roll_id>/` (per-roll; params, film-base location,
  shadows/highlights patch positions AND sizes).
- `tests/generate_baseline.py` — regenerate baseline ONLY after the user
  approves a debug-UI review.
- `tests/smoke_debug_ui.py` — builds a 3-frame session in %TEMP% and drives
  the UI programmatically (selection, relocation, notes, view toggles).
- `tests/test_vignette.py` — pure-math regression for the roll-wide vignette
  estimator (`fit_vignette_profile`), fixture-free (embeds two rolls' captured
  radial envelopes, no TIFFs): roll **2512-2601-1** (centre-brightest reference
  roll, 0.525/0.05/0.375 — must stay unchanged) and roll **2511-12-1** (envelope
  PEAKS off-centre, innermost bins slightly dimmer). The old monotone-tail cut
  started at bin 0, mistook that central dip for the corner-leak tail, cut after
  2 bins and rejected the roll ("profile not vignette-like") → no correction →
  inverted corners too bright. Fix (2026-06-13): anchor the cut at the envelope
  peak (`argmin(target)`) and run the monotone/tail cut OUTWARD from it; the
  leading bins are the flat centre plateau, not a corner leak. Roll 2511-12-1
  now fits 0.25/0.125/0.825 (~29% falloff). Plus a synthetic corner-leak case
  proving the OUTER tail is still cut, and roll **2410-2503-1** (Sigma 50mm rig,
  2026-11-30): the outer-ring holder JUMP is cut (`VIG_TAIL_JUMP_MAX`), the fit
  leaves its range limits and follows the data (~1.47x at r=0.75).
- `tests/test_film_base.py` — the APPROVED film base of a GT roll
  (`rqt._load_gt_film_base`: a crop-only session approves nothing, an inversion
  session's stored winner is approved, an explicit override wins at its
  corrected patch) — the NN film base's training target. (Its tests of the
  analytical per-frame search and the `film_base` kind went with that code,
  2026-12-04.)
- `tests/calibrate_histogram_match.py` — the spec-04 offline instrument that
  re-derived `PRINT_GAMMA` / `PRINT_HI_CEIL`; deleted 2026-12-05 with the
  analytical inversion (git history). The shared render / GT helpers
  (`gt_params_for_frame`, `_render_crop_rows`) stay in `run_quality_tests.py`.
- `tests/test_resolution_invariance.py` — guardrail against reintroducing
  absolute-pixel constants: runs the holder-border detector and the film-base
  display rect (`film_base_nn.largest_mask_rect`) on a synthetic frame at W and
  an exact 2x copy and asserts outputs scale ~2x (fixture-free, always runs; the
  NN crop / film base have their own 2x checks in test_crop_nn /
  test_film_base_nn).
  Checks scaling not absolute values, so threshold tuning is safe.
- `tests/test_bw.py` — black-and-white support (fixture-free, end-to-end): writes
  tiny synthetic bluish-grey (B&W) and orange (colour) TIFF rolls and asserts
  `auto` flips the grey roll to B&W (film_stock 0 / neutral wb / tinted Dmin /
  near-neutral render) but keeps the orange roll colour, that `off` refuses the
  fallback and `on` forces it. See the "Black & white film" section.
- `tests/test_continuous_edit.py` — continuous-edit annotation seeding follows
  the darktable state (fixture-free): apply → re-run continues the edit; apply →
  Remove → re-run on the reused folder starts fresh; a darkroom negadoctor tweak
  beats the old sidecar; unapplied work resumes; legacy unstamped sidecars; the
  orientation stamp (`xmp_flip`: a darktable turn drops only the marking, a
  changed base makes the sidecar stale and the reconstructed crop is mapped
  back into the export frame).
- `tests/test_orientation.py` + `tests/test_lua_plugin.py` — see "Orientation";
  `tests/test_orientation_nn.py` — see "NN orientation (spec 11)".
- `tests/test_banding.py` (synthetic scanner roll + darktable-cli),
  `tests/test_banding_pattern.py` (the faint bands: a synthetic scanner roll
  with a per-sensor-column pattern — recovery at full strength, no pattern →
  nothing, registration of a frame measured off, resolution invariance, the
  encoders incl. the field, two planted offset columns, the preview,
  `scanner_banding`) and the banding parts of `tests/test_lua_plugin.py`
  (`test_banding_lua` — the PATTERN hand-off, summaries, Remove, Apply From
  Folder —, `test_drawn_retired` — the drawn fix turned off only once
  replaced, an older UI's file left alone —, `test_banding_darktable`: stripe
  + pattern + offset column through darktable-cli, landscape + portrait) /
  `smoke_debug_ui.py` (`banding_toggle`, `banding_pattern_strength`; its
  colour pass runs on a CAMERA roll) — see "Scanner banding" and
  `specs/12_scanner_banding.md`.
- `tests/test_nega_torch.py` — the differentiable render + loss of the NN mode
  (spec 07): torch == numpy render/colorout (f64 ~1e-15, f32 <2e-5), batched
  params, sorted-W1 == binned histogram EMD, NaN-free gradients at every kink,
  float64 gradcheck, and an oracle recovering a target picture. SKIPs w/o torch.
- `run_quality_tests.selftest_gt_picture` — the GT picture carries soft_clip and
  is scored over the hand-drawn crop (`score_border`).
- `tests/test_calibration_runner.py` — self-tests for the spec-05 calibration
  runner: the optimizers find a synthetic minimum, the crop over-trim metric is
  correct (delegates to `run_quality_tests.selftest_crop_overtrim`), the
  registry's apply/restore leaves the module globals untouched, `build_spec`
  rejects unknown params, the vignette objective is dominated by a rejected
  roll, and an end-to-end `vignette` session (method `none`, an INLINE envelope +
  a fake evaluator, NO TIFFs) writes the full session schema + records wall
  time + restores globals.

### Calibration sessions (spec 05) — `tests/run_calibration.py`

Reworks tuning from lost stdout into **recorded, reproducible sessions** under
`tests/calibrations/<YYYY-MM-DD_HHMMSS>_<kind>_<NN>/` (`config.json` inputs +
`results.json`/`report.md` outputs + record-only `fitted_params.json`; per-kind
`INDEX_<kind>.md` leaderboards; wall time recorded). The hand annotations in
`fixtures/rolls/` are the unchanged ground truth. See
`tests/calibrations/README.md`. RECORD-ONLY: the runner never edits
`auto_negadoctor.py`; the user adopts good fitted values by hand.

**Adding a ground-truth roll** (2026-12-01, user walkthrough
`docs/adding_a_gt_roll.md`). Only the marking is manual.

(Since 2026-12-10 the file handling lives in the SHARED `common/gt_store.py`,
also used by auto_retouch; `tests/add_gt_roll.py` keeps its module API —
ROLLS_DIR / WORK_ROOT stay patchable module globals passed into every call —
and its messages, `SPEC` = TIFFs, `_debug_nega.json`, review kinds film_base /
crop / look / orientation, merged exif_params + source_paths, per-session
orientation_state.)

- **Save.** The debug UI's **Ground truth → Save as ground-truth roll…** (run mode
  only, `_save_as_gt_roll` → `tests/add_gt_roll.py`, also a CLI):
  - TIFFs are HARD-LINKED into `fixtures/rolls/<roll>/` (one folder for every roll;
    what it is GT for = the dialog's reviewed ticks).
    darktable never rewrites an export: a fresh export goes to a new temp folder.
  - exif/source_paths are merged.
  - EVERY frame's `*_debug_nega.json` + `*_annotations.json` (an empty
    `{"stem"}` one for an untouched frame) are COPIED into a `gt_<date>` session
    folder, since the UI rewrites its own. `gt_session.json` records what was
    reviewed (dialog checkboxes, default film_base + crop + look).
  - **UNTOUCHED = APPROVED** (user's rule, 2026-12-01). In such a session, a
    frame without an edit for a reviewed kind gets its stored auto result as
    ground truth: crop = `border`, look = `{"approved": True}`, i.e. the stored
    params unchanged, and film base = the session's winner.
    - `run_quality_tests._gt_crops_detail` / `_load_ground_truth` /
      `_load_gt_film_base` / `gt_session_reviewed` implement it. The last session
      by name wins per reviewed kind; `_load_gt_base` renders a look from the
      settings of the session the look came from.
    - Legacy sessions (no manifest) keep the old explicit-only meaning, and
      `gt_manifest_digest` is '' for them. The analytical crop evaluator scores
      a legacy roll's crops per file, so a frame cropped in two sessions counts
      twice.
    - **All 8 GT rolls were CONVERTED on 2026-12-01** (user's request "leave just
      the latest format"). Each now holds only `gt_0_converted_2026-12-01/`; the
      GT fingerprint was verified identical before and after.
    - The removed legacy folders (`correct-crops/` + `correct-inversion/`,
      `darktable-session/`) are in git history (the night rolls' ones were
      never committed) and in `C:\tmp\gt_legacy_backup_2026-12-01.zip`.
    - Effects: the dataset cache keys changed once (rebuild, same data), and
      the analytical crop kind no longer double-counts the 6 frames cropped in
      both old folders (2506-1, 2511-12-1).
    - `tests/convert_legacy_gt.py` (dry run by default, `--write`) merges a
      roll's legacy folders into ONE saved session `gt_0_converted_<date>`. The
      name sorts after the legacy folders and before dated `gt_<date>_<time>`
      sessions. It declares a kind reviewed only where every frame already has
      explicit GT; the look's debug files come from the look's session; a
      base override is kept on its frame only.
    - Before writing, it proves on a temp copy that the converted session alone,
      and next to the legacy folders, gives an identical
      `fingerprint` (crops, look, the stored settings the look renders from,
      film base). Verified identical on all 8 rolls (dry run). Guarded by
      `tests/test_convert_legacy_gt.py`.
    - Review afterwards: Apply From Folder on the converted folder finds the
      TIFFs one level up. Its edits went into the folder until 2026-12-09; a
      saved session is read-only since (Save as new keeps edits).
  - It refuses to overwrite, then shows `tests/check_gt_rolls.py`'s per-roll
    summary.
- **Retrain.** `tests/retrain_chain.py` = the PIPELINE calibration kind
  `retrain_chain` (`NegaAdapter.pipelines` / `pipeline_methods`, config
  `configs/retrain_chain.json`, the manager's own group; `run_calibration.py
  --config …` dispatches it; also a flag CLI) runs, as subprocess
  sessions, each on the previous step's preset:
  1. a vignette check (`--method none`; re-fit only if a roll is rejected);
  2. `film_base_nn_cv`;
  3. `crop_nn_cv_nn_base` (+ `crop_nn_cv_nn_base_mono` with B&W crop GT);
  4. `inversion_nn_direct_cv_nn_base`;
  5. `orientation_nn_cv` (since 2026-12-10; INDEPENDENT of the steps before —
     a chain stopping after the inversion still ends in `chain_<tag>`).
- **Adopting.** A winning step is adopted through the shared
  `common/calibration/adopt.py` (= the manager's Adopt) as `<prefix>_<tag>` +
  preset `chain_<tag>_<n>_<step>`; the final one is `chain_<tag>`.
- **Rejection rule.** A losing step keeps the base's stage only while
  `adopt.stage_upstream_ok`, else the chain STOPS.
- **Adopt all** (`adopt_all` / `--adopt-all`, 2026-12-09; the user overrode
  every lost verdict of chains 05Dec2026 and 08Dec2026b by hand): every
  retrained step is adopted, a losing one marked "verdict lost, ADOPTED anyway"
  (`adopted_despite_verdict` in results.json); the verdicts are still computed
  and reported. Off by default. It is the FROM-SCRATCH mode: no old model may
  shape the result, so it also runs the inversion step with `--set
  bw_prior_always=1` (the freshly fitted B&W prior is written even when its
  verdict loses; without it the old model's prior is carried). What the base
  preset still supplies is only the vignette (not learned from GT, and part of
  the approved pictures: the `shown` records were seen through it) and the
  yardstick each verdict is reported against.
- **Activation.** `--activate` switches active.txt only when the final preset has
  no upstream warnings.
- **Its parameters** (`fit`): method run / plan, base_preset (manager dropdown),
  tag, start_at / stop_after, activate, adopt_all, `<step>_config` (Choice
  dropdowns of that kind's configs).
- **Record.** Its own session `<date>_retrain_chain_NN/` (config / results /
  report.md / chain.log) + `INDEX_retrain_chain.md`, so it shows in Results.

**Revisiting GT:** the calibration manager's **Ground truth** tab (`NegaAdapter.gt_rolls` /
`gt_edit_argv`) lists `fixtures/rolls/` with each roll's GT kinds + sessions +
`check_gt_rolls` summary, and opens `debug_ui.py <newest session>` to review
and edit it (no darktable apply; the session itself is read-only — edits are kept
only by **Save as new**, see "Saved GT sessions are read-only"). The session picked in its dropdown is described
above the summary (`gt_session_text`: saved / from / reviewed, the preset —
"(deleted since)" when gone — and the 4 models its frames were analysed with,
film type, film base, edit counts, which newer session overrides it); the tab
re-lists itself when `fixtures/rolls/` changes (`gt_signature`, dir mtimes,
polled every 2 s while shown). It lists roll folders WITHOUT local TIFFs too
(`rqt.discover_rolls(require_images=False)`; frames column `no TIFFs`,
`Open in debug UI` disabled, summary says to repopulate them) — with the
gitignored TIFFs gone the tab would otherwise be empty.
The debug UI's window title names the roll
(`<roll> · <session>` for a GT folder, `add_gt_roll.gt_session_roll`). `debug_report.txt` under fixtures is git-ignored.

**Re-saving GT as a new session** (2026-12-07, e.g. rebasing a converted roll
onto the active preset): such a window has **Ground truth → Save as new
ground-truth session…** (`_save_as_new_gt_session`; shown when the opened folder
is a saved session — `gt_session.json`, or `<rolls>/<roll>/<session>/` — and not
run mode). The command persists a switched preset + the current frame, asks the
session name + reviewed ticks (pre-ticked from the opened session's manifest),
writes the new sibling session from the window's working copy
(`save_gt_session_as(…, source=<the opened session>)`: every frame's settings +
marking + a fresh manifest with `from: <roll>/<old>`), then re-points the window
at the new session (`_gt_repoint`: a fresh working copy of it, the old copy
removed, title). The opened session is never written (until 2026-12-09 the
window edited it in place and this command put it back from a snapshot —
`snapshot_session` / `restore_session`, now only used to recover a crashed
window's copy). Edits are absolute (`corrected`), so a preset switch kept them.
Until 2026-12-08, params a frame never overrode took the new preset's values,
and untouched = approved then accepted them.

**Saved GT sessions are read-only** (2026-12-09, the user: "should we make gt
immutable, that is any edits to it should force the user to save new gt if he
wants to keep the edits" — yes):
- **The problem:** the window used to edit the opened session IN PLACE. Every
  edit was auto-saved into it, a preset switch re-baked its settings, and a
  gone-model move re-saved it at once — so just opening, poking and closing a
  session changed ground truth that calibrations had been run on (and made
  their recorded held-out baselines stale).
- **The working copy:** opening a saved session (`gt_session_roll` not None,
  not run mode — so the Ground truth tab AND Apply From Folder) copies its
  settings + markings + manifest into `%TEMP%/negadoctor_gt_edit/<roll>__<session>__XXXX/`
  (`add_gt_roll.open_working_copy`, `.gt_work.json` = source, pid, opened, the
  per-file baseline `session_state`). `session_dir` is the copy;
  `_gt_source` the saved session (negatives, exif, the title, the frozen kinds
  and the save-as read it). The title says "(read-only: Save as new to keep
  edits)". `gt_session_roll` refuses the copy itself (it holds `.gt_work.json`),
  so nothing saves INTO temp by mistake.
- **Closing:** with changes (`_gt_changed` = `work_changed`: a marking compared
  without its `shown` record and empty containers, numbers by value — 150 and
  150.0 are equal, since 2026-12-10; a preset switch counts)
  it asks **Save as new session… / Discard edits / Cancel** (`_ask_unsaved_gt`);
  with none it closes silently. The copy is then removed (and the
  `negadoctor_gt_edit` folder once empty), the window's `debug_report.txt` with
  it — nothing lands in the session folder.
- **The gone-model move** happens in the copy only and is no edit
  (`set_baseline` after it; edits made before it landed stay unsaved,
  `_gt_force_dirty`). It runs again on every open until a Save as new.
- **Crash recovery:** a copy whose window's process is gone
  (`leftover_copies`, pid check) is offered back on the next open of that
  session if it holds edits (`_ask_recover` → `recover_into`; they then count as
  unsaved), else removed silently. A copy of a still-running window is left
  alone.
- **Several windows at once** share only the root folder: each gets its own
  `mkdtemp` folder, and every destructive step is limited to copies of the SAME
  session (`source` = its resolved path) whose window's process is gone. A
  leftover is taken by an atomic rename (`claim_leftover`, `__claimed<pid>`), so
  two windows opening that session at once can't both recover it; the scan
  skips a copy that vanishes under it, and opening retries when another window
  removed the empty root between `mkdir` and `mkdtemp`. Two windows on the SAME
  session edit separate copies: neither sees the other's edits, and each keeps
  them only by its own Save as new (as differently named sessions — the newest
  name wins).
- **Apply From Folder** on a saved session: edits go to darktable, not into the
  GT. darktable's hand-off files (`applied_results.txt`, `close_choices.txt`)
  are written where Lua reads them — the chosen folder (`handoff_dir()`, a base
  hook; git-ignored under fixtures/) — so the Lua side is unchanged. It stays
  that folder after a Save as new on that close (`_gt_opened`; until
  2026-12-10 the files followed the window to the NEW session, where Lua
  doesn't look).
- Verified on temp copies of real rolls (hard-linked TIFFs): 2506-1 edit +
  Discard → asked once, the session byte-identical; edit + Save as new → the
  new session (`from:` the old one, same reviewed kinds) differs in picture on
  the edited frame only, the old one byte-identical; 2209-3 (B&W) and 2305-1
  (colour), whose model `nn_direct_05Dec2026` is gone: opened, moved onto
  `chain_09Dec2026` in the copy, closed with no question, the session
  byte-identical. No working copy left behind.
- **Tests:** `test_add_gt_roll.test_working_copy` (the helpers),
  `test_debug_ui_banding_update` (Update scanner banding fix, see "Scanner
  banding"),
  `test_debug_ui_new_session`, `test_debug_ui_read_only` (view-only, crash
  recovery, the close prompt, apply-mode hand-off), and the read-only parts of
  `test_debug_ui_gt_frozen` / `_shown_record` / `_gone_model`.

**A saved GT session keeps the picture it approved** (2026-12-08, the user's
rules: GT is immutable, untouched = approved, and the preset dropdown must stay
usable: "picture UNCHANGED, X shows the NEW preset's look, the auto column
changes, the correction column RECEIVES overrides"):
- **The bug:** a preset switch re-baked every frame's `_debug_nega.json`
  (`_persist_active_session`), so the film base, uncorrected crops and every
  unedited look value became the new preset's output. Measured on the 4 rolls
  re-edited 2026-12-07/08 after switching to `chain_06Dec2026`: untouched values
  moved on 25–38 frames per roll (median gamma 0.24–0.55, shadows wb 0.12–0.22 D).
  Those new sessions were then re-edited by the user to their new taste and ARE
  the ground truth; they must never be reverted.
- **The fix — approved values become overrides:** `_gt_frozen` = the opened
  session's reviewed kinds (`_gt_frozen_kinds`: gt_session.json; legacy = all;
  empty in run mode / a temp folder).
- `_apply_reanalysis_result(…, intent)` does two things:
  - before installing the new frames, `_gt_capture` records what the picture
    shows (`_shown_params_of` = `_corrected_params` per frame, in parallel
    behind the progress overlay; `_shown_border`; vignette; a B&W frame's
    Dmin / wb / `bw_neutral`);
  - after it, `_gt_materialize` keeps them as overrides against the new auto
    values (exact compare, `_same_value` rel 1e-6).
- What each approved kind becomes:
  - film base or look (preset switch, no global base of yours yet) →
    `_on_preset_selected` analyses on `_approved_base_override()` (the active or
    baked override, else the NN winner, else the legacy `is_global_winner`
    applied Dmin), and the landing pins it as the user's `global_base`
    (`_load_gt_film_base` then reads the same colour + rect);
  - crop → `crop_correction` where the approved border differs from the new
    auto border (the user's own rect kept as drawn);
  - look → print overrides + wheel overrides, computed after the crop step
    (a corrected crop re-runs the NN; that output is the comparison base). An
    override the new auto equals is dropped.
- What has no override is put back into the frames: the vignette, and a B&W
  frame's neutralization (it is fit over the AUTO crop, so a new crop model
  shifts it, by up to 0.015 in wb on 2209-3).
- `intent="base"` (Set / Clear global film base) keeps only the crops. The look
  follows the new base, as everywhere.
- **Film type:** `_set_bw_mode` refuses when film base or look is approved.
- **Deleted baked preset:** `_preset_to_run` runs darktable's active preset
  instead.
- **Verified** on temp copies (hard-linked TIFFs) of 2506-1 (latest + legacy
  `gt_0_converted`), 2410-1 and B&W 2209-3, switching between `chain_06Dec2026`
  and `chain_05Dec2026b`: every frame's params, crop and vignette are bit-identical
  after the switch and after reopening, and the GT film base is identical.
- **Test:** `test_add_gt_roll.test_debug_ui_gt_frozen`.

**Calibration trains on exactly what the screen showed** (2026-12-08, the user:
"GT I SHOW I APPROVED … WE SHOULD CALIBRATE TO EXACTLY WHAT I SAW AND SAVED AS GT,
THAT INCLUDES FILM BASE, CROP AND LOOK"):
- **The gap:** the look GT was the stored settings + the explicit overrides
  (`gt_params_for_frame`), but the screen is `_corrected_params`. They differ:
  - a corrected crop re-runs the frame's NN (`_nn_repredict`), which moves values
    you never touched (black / exposure / wb). Nearly every frame of the latest
    sessions has a crop rect;
  - a film-base patch re-derives Dmin (B&W: re-levels it);
  - B&W frames ignore wheel overrides, and the direct trainer re-neutralized the
    B&W GT over the scoring crop.
- **Measured on the 12 latest sessions** (8-bit mean abs, in the shown crop):
  - 2209-3: 7 frames ≥ 1 level, worst 0025 = 18.8 (exposure 0.981 shown vs 1.047
    trained);
  - 1905-1: 10 frames ≥ 1 level, worst 5.4;
  - colour rolls: up to 2.9 levels (2410-1 DSC_0008).
- **The record:** every annotation save writes `shown`
  (`NegadoctorDebugUI._shown_record`). It holds:
  - `params`: every value of the picture, full precision, derived with the
    vignette correction ON whatever the N view toggle shows (`_private_neg_loader(vignette=True)`;
    apply-back uses it too now);
  - `crop` (normalized [x, y, w, h], computed exactly as the crop GT loader
    does) + `crop_source` (hand / auto);
  - `vignette`;
  - the roll's `film_base`, in `_load_gt_film_base`'s shape.
- **When it is written:**
  - every `_auto_save`;
  - `_persist_active_session`, for every existing marking (one parallel pass,
    `_shown_precomputed`); after a GT preset switch, `_gt_materialize` leaves
    the saving to it. A frame it could NOT rebuild exactly under the new
    preset keeps its saved record (`_keep_record[stem]` = the frame's edit
    state then, `_edit_state`) until you edit it — no save ever records a
    picture you didn't see and approve;
  - both save-as commands, for EVERY frame (`add_gt_roll._write_session(shown=)`
    ← `_shown_records`).
  - `add_gt_roll._has_edits` / the manifest's `edited` ignore it (`NOT_EDITS`).
- **The loaders read it first** (`run_quality_tests.shown_record`):
  - `_load_ground_truth` adds `"shown": True` (the fields stay the explicit
    edits, `approved` stays);
  - `_load_gt_base` returns the record's params, and `gt_params_for_frame`
    returns them as they are, so the GT picture == the screen;
  - `_gt_crops_detail` takes the record's crop for untouched frames;
  - `_load_gt_film_base` takes the record's film base (the source frame's own
    record, else the majority), with the record's vignette, and
    `gt_film_base_now` uses its colour AS SHOWN while the vignette is the
    same (`same_vignette`); only under another vignette is the rect re-measured
    on today's pixels. Before, the target was always re-measured: 0.001–0.009 D
    off the screen, 0.084 D on 2209-3 (film_base_nn_dataset DATASET_VERSION 3);
  - `nn_direct_dataset` (DATASET_VERSION 6) no longer re-neutralizes a B&W GT
    that has a record. It warns when a frame was approved under another
    vignette than the preset's (the record holds params, not pixels; all 12
    equal today).
- **Backfilled 2026-12-08** into the latest session of all 12 rolls (448 frames)
  by `…/scratchpad/backfill_shown.py`:
  - computed by the debug UI on temp copies (hard-linked TIFFs); only the
    `shown` key was added to the real files, every other value verified equal;
  - checks per roll: every frame recorded, no NN re-run failed, the crop record
    == the crop GT, the film base record == the film base GT;
  - after writing, the crop + film base fingerprints were unchanged and the look
    GT == the record on 448/448 frames. The look / base digests changed, so the
    direct inversion's recorded held-out baselines are stale (‡ live score).
- **The deleted model `nn_direct_05Dec2026` was restored on 2026-12-08 and
  deleted again on 2026-12-09** (the user's yes, once GT stopped depending on
  old models — below). The 12-05 sessions of 1905-1, 2209-3, 2305-1,
  2306-07-1 and 2308-10-1 were made with it, and their crop rects re-run it on
  screen. Without it, the UI had silently shown the stored settings instead
  (`_nn_repredict` swallowed the error). Those sessions now move onto
  darktable's active preset the first time they open.
  - The restore: weights = session `2026-12-05_024536_inversion_nn_direct_04/
    model`; model.json = that one + the `prior_bw` written at adoption,
    recovered from that adoption's diff. It reproduced those sessions' stored
    params EXACTLY (36 frames, 0 diff).
  - A frame whose model can't load keeps its existing record (`_saved_shown`),
    never overwritten with a picture that was never approved.
- **Old models CAN be deleted (2026-12-09**, the user: "Why would I keep that
  old models? GTs are supposed to record EVERYTHING I SAW AND APPROVED"):
  - calibration never needed them: it reads the records;
  - the debug UI: opening a GT session whose frames name an inversion model
    that can't load (`load_session` → `_gone_models` → `_gone_refs`) moves it
    onto darktable's ACTIVE preset 200 ms after the window opens
    (`_rebase_off_gone_models`), exactly like a preset switch: the new
    analysis is the AUTO values, the approved picture is kept as overrides,
    and `_gt_capture` takes it from each frame's saved RECORD wherever the
    model is gone (or a record is being kept). Since saved sessions became
    read-only (same day, below) only the window's working copy moves: the move
    is no edit (closing asks nothing), it runs again on the next open, and
    Save as new keeps it moved. The info text says so; the "restore it"
    warning is only for folders that aren't GT sessions;
  - verified on temp copies of 2209-3, 1905-1 (B&W) and 2305-1 (colour), made
    with `nn_direct_05Dec2026`, moved onto `chain_06Dec2026`: every record,
    look GT value, crop and film base unchanged (0 difference); 118 / 108 /
    234 print + 0 / 0 / 78 wheel overrides, every crop an override;
  - `check_gt_rolls._missing_models` lists only frames WITHOUT a record (their
    picture can't be rebuilt);
  - test: `test_add_gt_roll.test_debug_ui_gone_model`.
- **Test:** `test_add_gt_roll.test_debug_ui_shown_record`.

Tests: `tests/test_retrain_chain.py` (simulated sessions in a temp presets tree +
the manager's script job) and `tests/test_add_gt_roll.py`. Keep the doc, the
`STEPS` table in retrain_chain.py and the configs in step when a stage, a config
name or the adopt flow changes.

**Tuning order = pipeline order: vignette → film_base → crop → inversion.** The
film base is measured on vignette-corrected frames; the crop reads its edge
profiles against the base (Dmin); inversion's pickers/wb/print tune run INSIDE
the content crop on vignette-corrected data. Tune each stage only once the
earlier ones are settled, and re-run the later ones whenever an earlier one is
re-tuned. (Presets are written in this order too: `tuning.GROUPS`.) The 5th
stage, **orientation** (2026-12-10), runs last but is INDEPENDENT: it learns
from the approved pictures, so it never needs a re-run after the others (see
"NN orientation (spec 11)").

**Staged presets (2026-11-30, `common/calibration/schema.py`; user-facing doc
`presets/README.md`).** Each top-level GROUPS entry is a STAGE (`tuning.PIPELINE`
= the order). A preset maps every stage to a stage-preset NAME
(`presets/stages/<stage>/<name>.json`: only that stage's constants + `_meta`) or
to inline values; `tuning.load_with_info` resolves it and returns per-stage
`ref` / value `digest` / `meta` + **upstream warnings** (a stage whose
`_meta.upstream` digests differ from the upstream values it now sits on).
An INDEPENDENT stage (`TuningSchema(independent=)`: orientation) has no
upstream, and a preset may leave it out when its settings all have defaults
(`may_omit`; shown as "not set", `schema.ref_label`).
The 4 shipped presets were split into stage presets (values verified identical);
(Spec 07's NN models kept an inline frozen copy, digested by VALUE so a layout
change didn't flag the parent; deleted 2026-12-05.)
Calibration side: **`fit.base_preset`** (CLI `--base-preset`, manager *base
preset* row) = the preset a session calibrates ON TOP OF. Because
`DEFAULT_TUNING` (the base of every trial cfg AND every function's `cfg=` default)
is fixed at import, `run_calibration._apply_base_preset_from_argv` sets
`$NEGA_PRESET` from it BEFORE `import auto_negadoctor` (each manager job is its own
process); `runner._base_and_upstream` refuses an in-process mismatch
(`adapter.base_preset()` = `an.DEFAULT_PRESET`) and records `base_preset` +
`base_stages` in config.json + the report. A stage kind's session also writes
**`fitted_stage.json`** (just that stage, `_meta` = session, rolls, objective,
base preset, upstream name+digest) — the manager's Results → *Adopt as stage
preset…* copies it into `presets/stages/` and offers a preset = base with the
stage swapped. The manager's **Presets** tab lists stage presets grouped by
pipeline stage (created / from / calibrated on / used by) and the presets as a
stage matrix with ⚠ counts; *New preset…* composes one (warnings checked live
via `schema.resolve`). Configs + Results are grouped by stage too
(`CalibrationAdapter.stage_notes`, kinds() order). The debug UI dropdown tooltip
shows each preset's stages + warnings. Guarded by `tests/test_staged_presets.py`
(temp presets dir; schema, upstream warnings, runner provenance, manager adopt +
compose flows offscreen). **Retired constants (2026-12-04):**
`TuningSchema(..., retired=, moved=)` — the names in `tuning.RETIRED` (the
removed analytical film-base search + content crop) are DROPPED on load (old
presets, stage files, recorded sessions all still load), and a field that MOVED to another stage (`tuning.MOVED`: `BORDER_MAX_FRAC`
crop → vignette) is dropped from an old stage file of its former stage (its value
then comes from the vignette stage, else its `default`). The analytical stage
presets `stages/film_base/default`, `stages/crop/default` and
`stages/crop/better_crop` were VALUE-LESS stubs (`_meta.removed_values`) for a
day, deleted 2026-12-05 (see "Slimmed to the newest models"); the composite
presets built on them were deleted (`default_better_crop_and_inversion`, `default_calib_on_two(_pca)`,
`default_nn_base_and_better_crop`, `default_nn_crop_and_inversion`,
`default_nn_crop_and_nn_direct_inversion`). Stage digests recorded before were
migrated, so upstream warnings are unchanged. `presets/default.json` = the stages of
`chain_05Dec2026` (vignette_05Dec2026 · nn_base_05Dec2026 · nn_crop_05Dec2026 ·
nn_direct_05Dec2026) since 2026-12-05. The analytical inversion's stage presets
(`stages/inversion/default`, `calib_on_two`, `calib_on_two_pca`) became value-less
stubs too (deleted later that day), and `default_nn_base_nn_crop_and_inversion`
was deleted. **Since 2026-12-05 only `default` + `chain_05Dec2026` ship** (see
"Slimmed to the newest models"); since 2026-12-06 `default` + `chain_05Dec2026b` (see "Retrain chain 05Dec2026b");
since 2026-12-07 also `chain_06Dec2026` (active until 2026-12-09) + its step preset
`chain_06Dec2026_4_crop_bw` (see "Retrain chain 06Dec2026"); since 2026-12-09
also `chain_09Dec2026` (active until 2026-12-10) + its step presets `_2_film_base` / `_3_crop` /
`_4_crop_bw` (see "Retrain chain 09Dec2026"); since 2026-12-10 also `chain_10Dec2026`
+ its step presets (see "Retrain chain 10Dec2026") and `chain_10Dec2026_orient`
(active: + the orientation stage, see "NN orientation (spec 11)").

One optimizer KIND — `vignette` — (+ the TRAINER kinds `film_base_nn` — see "NN
film base (spec 10)" —, `crop_nn` — see "NN crop stage (spec 08)" — and
`inversion_nn_direct` — see "Direct NN inversion (spec 09)" below; the
analytical `film_base` / `crop` / `inversion` and spec 07's `inversion_nn` are
retired),
each with its OWN algorithm-INDEPENDENT metric and its own history index (never
mixed):
- **film_base** / **crop** — RETIRED 2026-12-04 with the analytical film-base
  search and content crop (`film_base_nn` / `crop_nn` replace them). Their configs
  and recorded sessions stay in `tests/calibrations/` as HISTORY: the manager
  lists them in a "✕ <kind> — retired" group at the end
  (`NegaAdapter.retired_kinds` → `CalibrationAdapter.retired_kinds`) and refuses
  to load them into the editor or queue them. What lived on: the crop metric
  (`rqt.crop_overtrim`: over-trim area + containment as frame fractions) scores
  the crop_nn trainer; the approved-base loader (`rqt._load_gt_film_base`) is the
  film_base_nn target. Their evidence (e.g. `2026-11-30_115609_film_base_01`'s
  plateau grid, the analytical crop's 2.148 objective that crop_nn beat) is in
  their sessions + git history.
- **inversion** — RETIRED 2026-12-05 with the analytical inversion it tuned
  (`retired_kinds`: its configs + sessions stay as history; the registry holds
  only `vignette`). What lived on is its picture metric, now the direct
  trainer's (`nn_direct_dataset` / `nn_direct_train`): the median histogram EMD
  between the candidate render and the user's GT render over the user's
  hand-drawn crop (`rqt.score_border`), hard clip as a constraint, the GT
  rendered from the GT folder's STORED settings + the annotations
  (`rqt._load_gt_base` / `gt_params_for_frame`, incl. the soft_clip edits) —
  unmovable — and its histogram computed once (`nm.histogram_b_stats` /
  `histogram_distance_to`). Its `--downsample`, the crop cache
  (`attach_crop_cache`) and the print-tune fast path went with it.
- **vignette** — objective = `(#rolls rejected)·BIG + median residual`. The
  radial envelope is derived from the roll's TIFFs by `vignette_envelope()` (the
  accumulation half split out of `estimate_vignette`) — NO committed fixture. A
  profile-fit-only fit (`VIG_FIT_PARAMS`: `VIG_MIN_STRENGTH` + the promoted
  tail-cut constants `VIG_PEAK_CENTER_FRAC` / `VIG_TAIL_CUT_REL`, was hardcoded
  0.15 / 0.97) captures each roll's envelope ONCE, then re-runs only
  `fit_vignette_profile` per trial; fitting an accumulation constant
  (`VIG_BINS`/`VIG_DOWNSAMPLE_FRAC`/…) re-folds the envelope per trial but the
  TIFF DECODE is trial-invariant, so `vignette_envelope` was split into
  `_vig_decode_frame` (heavy, invariant: luma/clip/border) + `_vig_frame_envelope`
  (cheap, reads the VIG_* constants) and `vignette_frame_cache` decodes every
  frame ONCE into RAM; the runner's full path re-folds from that cache per trial
  (~40× cheaper/eval than re-decoding, bit-identical — guarded by
  `test_vignette.test_frame_cache_envelope_identical`). `estimate_vignette` /
  `vignette_envelope` take an optional `frame_cache=`. The "a new roll fails to
  auto-find vignette" guard: add the roll and
  re-run; the optimizer searches the `VIG_*` to keep ALL rolls non-rejected, or
  the report names which still fails. (residual = the vignette-model fit error;
  see below.) **A flat film scanner is no rejection (2026-12-16):** a roll
  without a shutter time (`an.camera_scan` False) whose envelope fits as
  "vignette negligible" counts as fitted (`_vig_record(camera=)`): production
  applies no correction there (`vignette_fallback`), which is the right answer.
  Counting it as rejected made retrain chain 16Dec2026's vignette check reject
  2208-1 and start a re-fit that searched the estimator's constants until it
  forced a vignette onto that flat scanner. The re-fit was stopped before it
  wrote anything; the check session `2026-12-16_022533_vignette_14` stays.
  A camera roll's negligible fit and a scanner roll's FAILED fit stay rejected;
  the negligible fit's residual still counts in the median. Test:
  `test_calibration_runner.test_vignette_flat_scanner_not_rejected`.

Fitting methods (recorded in `config.json` with their
hyperparameters): `none` (evaluate once), `grid` (per-param `grid_step`; records
every point in the trace + a report table, and for ONE param the `optimal_range`
of tied best values. With both edges found it fits the MIDDLE (most margin)
rather than the lower edge; when the range runs into a search bound, its middle
would only be the middle of the bounds, so it keeps the current value if inside
(else the middle). Matters for plateau objectives like film_base — the first
real 4-roll grid (session `2026-11-30_115609_film_base_01`, before this rule)
"fitted" 0.5 only because 0.02…1.0 were ALL right; a unique minimum is a range
of one, so continuous objectives are unchanged),
`coordinate_descent` (`epsilon`/`max_iters` + per-param step controls),
`random_search` (`n_trials`/`seed`), `cmaes` (CMA-ES via the `cma` library —
`sigma`/`popsize`/`max_iters`/`seed`; searches in range-normalized coords so one
sigma fits all params, parallelizes each generation across `workers` threads),
`spsa` (Simultaneous Perturbation Stochastic Approximation — `a`/`c`/`alpha`/
`gamma`/`A`/`max_iters`/`seed`; a stochastic gradient descent that estimates the
gradient from just 2 evals/iter regardless of param count, so it scales to many
params, but the `a`/`c` gains must be tuned to the objective's scale).
Every method hyperparameter has a CLI flag
that overrides the config (`--epsilon`/`--max-iters`/`--step-shrink`/
`--init-step`/`--step-min`/`--n-trials`/`--sigma`/`--popsize`/`--spsa-a`/
`--spsa-c`/`--spsa-alpha`/`--spsa-gamma`/`--spsa-A`/`--seed`/`--workers`, plus
`--method`/`--rolls`/`--pca`, and the generic `--set KEY=VALUE` (repeatable; any
fit knob, VALUE read as JSON when it parses — e.g. `--set bw_prior_always=1`);
per-param ranges stay in the config) — precedence CLI > config >
optimizer default. The EFFECTIVE method + its params (defaults filled in) are
echoed to the console banner, the `report.md` "method params" line, and the
`INDEX_<kind>.md` method column, so a one-off override is still fully recorded. `tests/calibration_registry.py` is the
COMPLETE catalog of every tuning constant per kind (tuple constants exposed per
element as `NAME[i]`, ints flagged); a config fits a SUBSET. **Tuning config object (dependency injection).** The vignette stage's 12
constants (`BORDER_*` + `VIG_*`) and the `FILM_BASE_NN_MODEL` / `CROP_NN_MODEL` /
`CROP_NN_MODEL_BW` / `INVERSION_NN_MODEL` settings (`str` schema fields) — 16
fields since 2026-12-05 (43 after 2026-12-04, 69 before) — are
the immutable `auto_negadoctor.Tuning` namedtuple. **Values are EXTERNAL** —
`tuning.py` holds the schema + per-field docs (JSON can't carry comments) and
`presets/*.json` hold the values (nested by calibration kind → pipeline
sub-stage via `tuning.GROUPS`; load flattens + validates, and still accepts a
flat preset); `DEFAULT_TUNING = tuning.load($NEGA_PRESET or
"default")` and is mirrored back onto the module globals (so the registry's
getattr/setattr utilities still resolve). `presets/default.json` is byte-identical
to the old hardcoded constants. Select a preset with `--preset NAME|PATH` /
`NEGA_PRESET`; **darktable runs** (no flag, no env) use `presets/active.txt` — one
preset name (an `nn: NAME` entry of spec 07 now stops the run), read by `main()` only
(`read_active_preset`) on every run, so switching needs no darktable restart and
`DEFAULT_PRESET` (calibration/tests) is never moved by it. Precedence: flag > env >
active.txt > `default`. The source holds NO hardcoded tuning values (only structural
correctness facts like `CLIP_SRGB_THR` / byte offsets stay inline). Adopting a
calibration result = drop in its `fitted_preset.json` (no editing `auto_negadoctor.py`).
See `presets/README.md`. The analysis functions (`process_roll`,
`content_crop`, `estimate_vignette`/`vignette_envelope`/
`fit_vignette_profile`, `detect_dark_border`) take `cfg=DEFAULT_TUNING` and read constants as `cfg.NAME`.
`calibration_registry.to_tuning(overrides)` builds a per-trial cfg (handles
`NAME[i]` tuple elements + int coercion); the runner passes it down instead of
mutating globals, and writes both `fitted_params.json` (just what moved) and a
complete `fitted_preset.json` (drop-in). `apply`/`snapshot`/`restore` (global
setattr) remain as utilities but are no longer on the hot path.
PARALLELISM: (0) PREP — the trial-invariant precompute (decode / the fixed GT
render) runs frame-parallel per roll via `_map_frames_prep` (was a
serial per-frame loop that idled the cores after process_roll); (1) per-frame
within a trial (`_eval_frames` → `an._map_frames`; vignette refolds via the same
pool) — all methods, ~4–5×; (2) per-trial for `random_search` (`_random` runs
trials in a thread pool, `--workers`/`fit.workers`; points sampled up front +
recorded in order → bit-identical to serial). Worker count = `an._proc_workers`
(`min(cpu,8)` default = memory-bandwidth knee; override `NEGA_PROC_WORKERS`). Enabled
by the cfg refactor (no shared mutation). Scaling is GIL-bound: render-heavy
inversion scales well. `coordinate_descent`
is a dependent chain — per-frame parallel only. Guards:
`test_calibration_runner.test_to_tuning_builds_cfg` /
`test_random_search_parallel_equivalence`, and byte-identical default confirmed
by the full quality gate (crop containment numbers unchanged).
The metric helpers are
SHARED with the gates: `run_quality_tests.histogram_per_frame` (extracted from
`_histogram_match_medians`) and `crop_overtrim` / `crop_overtrim_per_frame`.
`--review <session>` works for vignette and the trainer kinds (crop_nn: the
crop; film_base_nn / inversion_nn_direct: the params). It runs the pipeline under the
session's FITTED constants and (separately) the LIVE source-code constants, builds
a third **GT** payload from the user's annotations (`_review_gt_payloads`:
inversion = `gt_params_for_frame` over the **FIXED stored GT-folder base**
(`rqt._load_gt_base`, the `<stem>_debug_nega.json` params) + annotations + hex;
crop = the hand-drawn border rect; vignette has no per-frame GT so GT is omitted
there), and attaches per-frame
`review={fitted, gt?, live}` (kind-specific: inversion params / crop border / roll
vignette) via `write_debug_sessions`, then opens the debug UI. Key **R** CYCLES
the source FITTED → GT → live → FITTED (swapping the payload into `img_dict` so
every render path uses it; sources a frame lacks — e.g. GT on an un-annotated
frame — are skipped), the toolbar button + View-menu item show the CURRENT source
(`Src: FITTED`/`Src: GT`/`Src: live`), and key **N** toggles the vignette
correction on/off in the preview (before/after). **ONLY the `live` source TRACKS
the preset dropdown** (default = `default.json`): in review mode the dropdown lists
the bundled presets + `(as exported)` (= the precomputed `live_default`) and picking
one re-runs the analysis under it, redirecting the result into each frame's
`review['live']` (`_apply_reanalysis_result` / `_review_live_payload`) instead of
replacing the base img_dict — and the UI re-renders only when `live` is the source
on screen. **The preset combo is DISABLED unless `live` is the source**
(`_update_preset_combo_state`, called from `_set_review_source` / toolbar build /
reanalysis+roll-switch finishers) — it has no effect on the unmovable GT/fitted, so
it's greyed out there. **GT IS UNMOVABLE** (2026-06-28): it renders from the FIXED stored
GT-folder settings + annotations and the dropdown NEVER touches it (the old
`_rebuild_review_gt` preset-tracking of GT was removed — GT is the ground truth,
not a function of the candidate preset); fitted stays frozen too. `_review_payload` / `_review_gt_payloads`
/ `_review_run` build the payloads; the UI side is `_apply_review_source` /
`_toggle_review_source` (3-cycle) / `_toggle_vignette` (smoke-tested).

### NN inversion mode (spec 07) — retired + deleted 2026-12-05

Spec 07 (2026-11-29) trained per-frame, tanh-bounded CORRECTIONS of the 8 params
on top of the analytical inversion, through a torch transcription of negadoctor
+ colorout (`nega_torch.py`, which stays — the direct trainer renders through
it). It went with the analytical inversion it corrected: the `inversion_nn` kind
is in `retired_kinds` (its sessions stay as history), and its files
(`nn_model.py`, `nn_spec.py`, `tests/nn_train.py`, `tests/nn_dataset.py`,
`tests/test_nn_model.py`, `docs/calibration_inversion_nn.md`, the model
`presets/29Nov2026/`) were deleted 2026-12-05 (user: "delete all already
irrelevant"; git history has them). `--model` / an `nn: NAME` line in
`presets/active.txt` stop a run with a message; the debug UI still shows the
`params_analytical` of an older session saved under such a model. Lessons kept
(full record: `specs/07_nn_inversion.md`): held-out median EMD 0.0480 → 0.0433
(4/4 rolls) with a free global bias + penalized per-frame deviation and COMPACT
features; the 101 density-histogram dims and the image embedding made it
OVERFIT; judge NN changes ONLY by leave-one-roll-out — a final model looks ~2x
better in-sample.

### NN crop stage (spec 08) — `crop_nn.py`

A trained network can REPLACE the analytical content crop (full design + results:
`specs/08_nn_crop.md`). Per frame and edge, a 1-D PROFILE of scan-line statistics
(edge → inward, ≤0.6 of the dimension, on a canonical resample with short side =
1000 bins = 0.1% each → resolution-independent) goes through a shared dilated
1-D residual CNN (`EdgeNet`, 5-net ensemble) → a probability per bin of where
the user's crop line sits → the margin is its W/(1+W) QUANTILE (W =
containment_weight 5 → 0.833: the Bayes-optimal point for over-trim + W·under-
trim, so uncertainty moves the line inward). **No analytical crop (2026-12-04):**
the crop is decided per ROLL (`crop_nn.decide_roll`, shared by production and the
trainer's scoring) with the model's own guards — the WIDE-rebate check
(`wide_rebate`: a solid base-coloured band past the holder + its shadow, ending
between 8% and 55% with the band's colour on the base; colour models only; it
fires on the GT exactly on 2511-12-1 DSC_0002 at the user's 0.470, nowhere else)
moves the line to the band's end when the network gives it ≥ `wide_guard_min_p`
support, and exempts an edge the network already cuts at the band; the ROLL
GUARD (`DEEP_TRIM_GUARD` 0.10: an edge cut > 10% deeper than the roll's median
for that edge takes the median — the same holder frames every frame; fires on
the GT only on 2308-10-1's 7 dense-sky edges, held out 2.35 → 0.62); a
degenerate frame takes the roll's median crop (alone: an error).
- **Selection = the crop STAGE**: `CROP_NN_MODEL` (crop group `nn`; `""` = no
  model: the roll fails) names a model folder `presets/stages/crop/<name>/` (`model.json` +
  `weights.npz`), a model/session path, or a session NAME (a fresh session's
  `fitted_stage.json` points at its own model so). `process_roll` stage B1a
  `prepare`s every frame (profiles + distributions, frame-parallel), then
  `decide_roll`s the roll; the frame keeps `crop_nn` (margins, per-edge p10–p90
  spread, sources: `nn` / `wide rebate` / `nn (wide rebate)` / `guard: …`). A
  roll no model applies to (`an.crop_model_for`: none named, or a B&W roll
  without a mono one) FAILS, saying why, and so does one whose named model can't
  load (`main()` stops on that first).
  `content_crop()` is the one-frame version. B&W rolls use
  `CROP_NN_MODEL_BW` (else `CROP_NN_MODEL`) and only a **MONO** model (trainer knob
  `mono=1`: profiles on the grey frame — `edge_profiles(..., mono=True)` — so B&W
  is in its input distribution; mono datasets cache separately as
  `<roll>__<preset>-mono__<key>.npz`; a mono model's adopt targets
  `CROP_NN_MODEL_BW`; B&W crop GT rolls join only mono training). See "Black &
  white film". **A mono session's cross-validation holds out only the B&W
  rolls (2026-12-09**, user: "Shouldn't it apply just to bw rolls?"): its
  verdict is judged on them, and every fold still trains on all other rolls,
  colour ones in grey. The 8 colour folds of a 12-roll chain (~2 h, ~15 min
  each) were scored for nothing. Mono on colour rolls only still holds out
  every roll. Test: `test_crop_nn.test_mono_cv_holds_out_bw_only`.
- **Inference is numpy** (`crop_nn.forward` mirrors the torch net; masked
  GroupNorm makes the padded training batch == the unpadded profile, 1e-8) —
  darktable runs need no torch. `crop_nn.decide` is shared by production and the
  trainer's scoring, so held-out numbers are production's numbers.
- **Calibration kind `crop_nn`** — a TRAINER of the crop stage
  (`NegaAdapter.trainer_stage = {"crop_nn": "crop"}` → the runner records base
  preset + upstream and writes `fitted_stage.json` with `_meta.model_dir/
  model_field`; the manager's Adopt copies `model/` to `presets/stages/crop/
  <name>/` and points the stage at it). Methods `train` (+ cross-validate → ADOPT
  if better than the base preset's own crop — its model; NO crop (margins 0)
  where it names none, `crop_nn_dataset` DATASET_VERSION 3 — on ≥¾ held-out rolls
  AND in total; + cv final fit) and `evaluate` (torch-free). Files: `tests/
  crop_nn_dataset.py` (cache `tests/nn_cache/crop/`, keyed by the vignette /
  film_base / crop stage digests + annotations + TIFFs), `tests/crop_nn_net.py`
  (torch), `tests/crop_nn_train.py`. Manager help: `crop_nn.METHOD_DOCS` /
  `KNOB_DOCS` / `TOLERANCE_DOCS` / `TOGGLE_DOCS` + `docs/calibration_crop_nn.md`.
  Configs `crop_nn_cv`, `crop_nn_cv_nn_base`, `crop_nn_cv_nn_base_mono`,
  `crop_nn_evaluate` (all on the active preset since 2026-12-04: a retrain must
  beat the adopted model). The manager numbers it `3.` — trainers take their
  `trainer_stage`'s number (`film_base_nn` 2., `inversion_nn_direct` 4.).
- **Review**: FITTED = the base preset with its crop stage switched to the
  session's model; the debug UI lists the per-edge uncertainty + sources when
  the crop is selected.
- **Evidence (session `2026-11-30_172035_crop_nn_01`, leave-one-roll-out):**
  crop objective (over + 5·under) 2.148 (better_crop) → 1.497 (−30%, 4/4 rolls),
  violations 38 → 25, edges off by >0.5% 90 → 22, max edge error 7.6% → 3.4%;
  over- AND under-trim both drop. Adopted as `presets/stages/crop/
  nn_crop_30Nov2026` + preset `default_nn_crop_and_inversion`; `nn: 29Nov2026`
  was REBASED onto it (see NN inversion "REBASE"). Since the direct NN inversion
  (spec 09) darktable's default was `default_nn_crop_and_nn_direct_inversion`
  (NN crop + direct NN inversion); since 2026-12-01 it is
  `default_nn_base_nn_crop_and_nn_direct_inversion` (spec 10: + NN film base,
  crop retrained on it as `nn_crop_01Dec2026`); since 2026-12-02
  `default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion` (+ a MONO crop model
  for B&W rolls, `nn_crop_01Dec2026_bw_mono`); since 2026-12-05 `chain_05Dec2026`
  (`nn_crop_05Dec2026`; the older crop models + presets were deleted that day);
  since 2026-12-06 `chain_05Dec2026b` (`nn_crop_05Dec2026b` + mono `nn_crop_bw_05Dec2026b`);
  since 2026-12-07 `chain_06Dec2026` (`nn_crop_05Dec2026b` + mono `nn_crop_bw_06Dec2026`);
  since 2026-12-09 `chain_09Dec2026` (`nn_crop_09Dec2026` + mono `nn_crop_bw_09Dec2026`).
  Judge NN-crop changes ONLY by leave-one-roll-out.
- **Training speed (study 2026-12-01; sessions crop_nn_03…05).** The crop is the
  slow kind: ~25 min on 4 rolls vs ~7 for the direct inversion. That's 200 epochs
  of a real conv net vs 60 of a linear map — ~42k vs ~11k optimizer steps.
  - **The GPU is saturated (95%+), not launch-bound.** The step is MEMORY-bound
    element-wise work over 64 edges x 32 ch x 900 bins; ~80% of GPU time is the
    masked GroupNorm / GELU / mask passes.
  - Training the 5 ensemble members as one vmapped network: **no gain** (5x the
    work in 5x the time) → removed.
  - cudnn.benchmark, bf16 / fp16 autocast, batch 128: no gain.
  - torch.compile: unavailable (no Triton on Windows).
  - **Kept: the fewer-pass MaskedGroupNorm** (single masked sum + sum of
    squares, one fused addcmul): 1.2x. Same quality: crop_nn_03 1.4979 vs the old
    1.4953, both at seed 0; numpy mirror equal to 3e-8.
  - **100 epochs is NOT free**: 1.5924 (seed 0) / 1.5474 (seed 1), vs ~1.496 at
    200, mostly more over-trim → keep 200.
  - Time grows ~quadratically with the roll count (N rolls → N+1 fits, each on
    more data). Bounding the folds (group rolls once there are > 4) would make
    it linear.
- Bump `crop_nn.FEATURE_VERSION` when the profile features change (old models
  then refuse to load → retrain). Guarded by `tests/test_crop_nn.py`.

### Direct NN inversion (spec 09) — `nn_direct.py`

A trained network REPLACES the analytical inversion (full design + results:
`specs/09_nn_inversion_direct.md`): per frame it sets all 8 params from the
negative inside the content crop + Dmin (+ roll context) — the analytical
inversion's params, measurements and constants are never read (vs spec 07's
`inversion_nn`, which CORRECTS them).
- **Inputs** (`frame_inputs`, shared train/inference): density above the base at
  a 0.3%-of-width stride — per-channel percentiles, cast percentiles, 5 tonal
  bands (level + colour), log Dmin, roll context (69 numbers) + tone/wb ANCHORS
  (density P1 / P99.5, thin / dense band means) + a fixed 4096-pixel sample.
- **Decision space** (`decode`, numpy; torch twin `tests/nn_direct_net.decode_t`,
  float64-exact): tone = pre-gamma print levels of the thin / dense end →
  darktable's forward model solved in closed form for black + exposure (`tone_mode`
  anchored = default; quantile = the ends as quantiles of the pixel sample's
  luma transmission; free = black / exposure directly); wb = darktable's wb
  pickers on the thin / dense band (gray-world) × a learned strength + learned
  chroma; D_max / offset / gamma / soft_clip directly. Output = PRIOR (closed-form
  best single setting for the training GT; `fit_prior`) + range·tanh(net).
- **Selection = the inversion STAGE**: `INVERSION_NN_MODEL` (inversion group `nn`)
  names `presets/stages/inversion/<name>/` (model.json + weights.npz), a model /
  session path or a session name. `process_roll` computes the roll context after
  B1 and sets `fr["params"]` in B2 (`inversion_nn` provenance in the session
  files) — since 2026-12-05 the ONLY inversion: no model named, or one that
  can't load, fails the roll; `main()` stops on it first. B&W rolls run the
  model's B&W mode (neutral wb, the adaptive film stock, the prior alone), which
  needs its `prior_bw` (`fit_bw_prior`; without one a B&W roll fails) — see
  "Black & white film".
  Inference is numpy — no torch at run time.
- **Calibration kind `inversion_nn_direct`** — TRAINER of the inversion stage
  (`trainer_stage`); methods train (+ cross-validate → ADOPT if better than the
  base preset's own direct model — on rolls it was trained on, its recorded
  held-out result (`tests/heldout_baseline.py`) — on ≥¾ held-out rolls, 0 new
  clip frames; a base preset without a model is refused;
  + cv final fit) and evaluate (torch-free). Fold table also shows "prior only".
  Files `tests/nn_direct_dataset.py` (cache `tests/nn_cache/direct/`, built up
  to the inversion — `process_roll(inversion=False)` — + the base preset's own
  model as the baseline), `tests/nn_direct_net.py`
  (torch), `tests/nn_direct_train.py`. Configs `inversion_nn_direct_cv`,
  `inversion_nn_direct_cv_nn_base`, `inversion_nn_direct_bw_prior`,
  `inversion_nn_direct_evaluate`. Manager number 4.; help = `nn_direct.METHOD_DOCS`
  / `KNOB_DOCS` / … + `docs/calibration_inversion_nn_direct.md`.
- **Evidence (session `2026-11-30_222600_inversion_nn_direct_01`,
  leave-one-roll-out, base `default_nn_crop_and_inversion`):** median EMD 0.0488
  (analytical) → 0.0376 (−23%; 2510-11-1 −25%, 2511-12-1 −30%, 2512-2601-1 −15%,
  2506-1 +19%), ADOPT 3/4, 0 clip; the corrective NN on the same base: 0.0440.
  The regime: a LINEAR map (a 32-unit hidden layer memorized the training rolls:
  0.047; re-tested at 8 colour rolls on 2026-12-09 — hidden 8 / 16 / 32, also
  with dropout 0.5 + weight decay 0.5: every one lost, 1–3 of 8 held-out rolls,
  see spec 09 "Hidden layer re-test"; optional SPATIAL inputs — trainer knob
  `spatial`, 6 rotation-free numbers on where the light sits, stored by the
  dataset since DATASET_VERSION 7, recorded as `"spatial"` in model.json — tried
  the same day: 5/8 and 4/8 rolls better over two seeds, mean −0.0005, not
  adopted; spec 09 "Spatial inputs"), anchored tone (quantile 0.039), 5 members; seed noise is large — compare
  5-member runs only. The ensemble's disagreement pull goes to the PRIOR here
  (weak: 0.051), which hurt hidden-layer ensembles. 2506-1 (the only roll with
  broad offset / D_max edits) stays the analytical's roll. Production == training
  exactly (37/37 frames).
- **Adopted**: `presets/stages/inversion/nn_direct_30Nov2026` (analytical
  fallback = `calib_on_two`) → preset `default_nn_crop_and_nn_direct_inversion`
  (vignette default · film_base default · crop nn_crop_30Nov2026 · inversion
  nn_direct_30Nov2026) = `presets/active.txt` 2026-11-30 → 2026-12-01 (was
  `nn: 29Nov2026`; replaced by spec 10's
  `default_nn_base_nn_crop_and_nn_direct_inversion`; both nn_direct_30Nov2026 and
  nn_direct_01Dec2026 were deleted 2026-12-05 — the current model is
  `nn_direct_05Dec2026`). The model learned on that upstream: retrain after changing
  vignette / film base / crop.
- Bump `nn_direct.FEATURE_VERSION` when the inputs change (old models then refuse
  to load). Guarded by `tests/test_nn_direct.py` (numpy == torch, resolution
  invariance, prior fit, process_roll, end-to-end session + manager adopt).
- **Looking at held-out misses** (2026-12-09): `tests/heldout_examples.py
  ROLL[:STEM,…]` trains the roll's leave-one-roll-out model (training is
  deterministic: with the session's knobs it IS that session's fold model and
  reproduces its numbers), scores the roll's frames with the trainer's metric,
  and draws contact sheets — approved picture over the held-out model's, per
  frame error + luma gap; `--current` adds the base preset's own (usually
  in-sample) model. Without stems it picks the worst runs of neighbouring
  frames (`pick_clusters`: ≥ `--factor` × the median, runs ≤ 2·context apart
  merged, ranked by the worst frame). Knobs: trainer defaults, `--config`
  (a config name or a session's config.json), `--set KEY=VALUE`; base preset
  flag > config > active.txt, set as $NEGA_PRESET before the import. The sheets
  are private photos → a temp folder by default, never the repo. Colour rolls
  only. Pure parts tested by `tests/test_heldout_examples.py`; user doc
  `docs/calibration_inversion_nn_direct.md` "Looking at the misses".

### NN film base (spec 10) — `film_base_nn.py`

A trained network REPLACES the analytical choice of the roll's film base (full
design + results: `specs/10_nn_film_base.md`). It predicts the base COLOUR; where
the base sits / how big it is is never asked.
- **Inputs** (`frame_pixels` + `roll_cells`, shared train/inference): every frame
  (vignette-corrected, full uncropped) resampled to 800 px wide, 3-px box mean +
  local texture, ÷ exposure factor, log10, its brightest pixels (P99.9 − 0.8 D)
  → the roll's pixels pooled into 0.01-D colour CELLS (from the top-1% level −0.3 D
  up, no upper cut) → 13 roll-relative features per cell (brighter fraction overall
  / among similar colours, chroma vs the roll's bright-orange chroma + absolute +
  neutral-ness, mass, neighbourhood mass, texture, frames it appears on, level).
- **Model**: MLP 13 → 16 → 1 (GELU) × 5 seeds (mean logit) → p = softmax(score +
  log mass) → MODE-SEEKING pool (the top cell whose 0.01-D neighbourhood carries
  most p; p-weighted mean there) → minus a learned per-channel BIAS (training
  rolls' median residual). Numpy inference.
- **Selection = the film_base STAGE**: `FILM_BASE_NN_MODEL` (film_base group `nn`)
  names `presets/stages/film_base/<name>/`. `process_roll_prefix` computes
  `frame_pixels` in stage A, then `_nn_film_base` IS the roll's base (stem = the
  frame carrying most pooled weight, rgb, factor, rect =
  `film_base_nn.largest_mask_rect` of that frame's pixels within 0.02 D of the
  colour — the gold GLOBAL box / the rect a GT session re-measures);
  `prep/roll["base_nn"]` → `film_base.nn` in the session JSON (debug UI: "film
  base: NN model …"). It runs on B&W rolls too (`bw=True`: the learned bias as
  its channel mean; 0.007 D from the user's base on B&W roll 2306-07-1, where the
  removed grey search was 0.059 D off) and the same `frame_pixels` feed the
  film-type detection (`film_type`). No model named, or a model error, FAILS
  the roll unless a base was set by hand (a user override always wins); `main()`
  stops first when the preset names no model or it can't load. **Non-film
  reference frames are left out (2026-12-26, roll 2103-1):** a lightfield /
  light-box shot through the empty scanner is NOT a film frame — it has no orange
  film mask, so on a COLOUR roll it cannot be the film base (its one huge neutral
  bright cell won the roll's base and painted every frame wrong). `film_base_nn.
  frame_rg` = the frame's own median log10(R/G) of its bright pixels (+0.3…+0.6
  on every colour film frame, ~0 on the neutral reference shot);
  `non_film_frame_mask` skips frames below `BW_RG_MAX` on colour rolls only
  (B&W rolls are neutral frame by frame: never skipped; all-skipped falls back
  to all), `process_roll_prefix` rebuilds the cells over the film frames only
  and records their stems in `film_base.nn.ignored_frames` (when any); the Rust
  pipeline + `--film-base-predict` mirror it. `film_base_nn_dataset` (VERSION 5)
  filters the same way.
- **Ground truth**: the roll's approved base (`rqt._load_gt_film_base`, the
  retired `film_base` kind's target). The 4 night rolls of
  2026-11-30 the user opened (2410-1 + 2406-07-1 with an override; 2404-06-1 +
  2305-1 with look edits) are film-base-only ground truth (TIFFs hard-linked to
  the darktable temp folders). Until 2026-12-01 (evening) they had a folder of
  their own (`fixtures/film_base_rolls/`). Since then ALL rolls live in
  `fixtures/rolls/`:
  - `rqt.roll_gt_kinds` = what each roll is GT for (a saved session's reviewed
    kinds; a legacy one's explicit edits; "film_base" also needs an approved
    base);
  - `run_calibration.discover_kind_rolls` (`KIND_GT`) gives each kind only the
    rolls that are GT for it: film base → 8 rolls, crop / look → 4, vignette →
    every roll (it needs no GT — was 4 before the merge);
  - the night rolls reviewed only the film base, so their incidental look edits
    never reach the inversion kinds;
  - verified at the merge: same rolls per kind (film base: name order now), GT +
    dataset cache keys identical;
  - standalone scripts call `rqt.discover_rolls(gt=…)` for what they need.
- **Calibration kind `film_base_nn`** — TRAINER of the film_base stage; methods
  train (+ cross-validate → ADOPT when no roll the baseline — the base preset's
  own film base: its model; none = every roll wrong — gets right goes wrong
  and fewer are wrong, or as few with no larger error; + cv final fit) and
  evaluate (torch-free). Training is full-batch Adam (per-cell balanced BCE vs
  "within 0.015 D of the approved colour" + the pooled colour's error),
  deterministic on CPU. Files `tests/film_base_nn_dataset.py` (cache
  `tests/nn_cache/film_base/`), `tests/film_base_nn_train.py`. Configs
  `film_base_nn_cv`, `film_base_nn_evaluate`. Manager number 2; help =
  `film_base_nn.METHOD_DOCS` / … + `docs/calibration_film_base_nn.md`.
- **B&W rolls in the trainer (2026-12-12, user):** until then the trainer
  DROPPED B&W rolls — not trained on and not scored, so no verdict ever looked
  at the B&W mode and the hand-set B&W bases taught nothing. Now every B&W roll
  with an approved base is SCORED in the model's B&W mode and counts in the
  verdict (the report splits colour / B&W: aggregate `colour_*` / `bw_*`;
  dataset version 4 builds their cells, exactly production's). Knob `train_bw`
  (default 0): 0 = only the colour rolls train it (every model is held out on
  the B&W rolls: their fold model = the model of all colour rolls, which is
  also the final model); 1 = the B&W rolls train it too and B&W mode gets its
  own one-value correction, model meta `bias_bw` = the B&W training rolls'
  median channel-mean residual (the colour `bias` stays the colour rolls';
  without `bias_bw` B&W mode uses the colour bias's mean — older models). A
  refold scores only the rolls its session recorded folds for (sessions before
  this had no B&W folds). Config `film_base_nn_cv_bw` = `film_base_nn_cv` +
  `train_bw` 1.
  - **Result (13 rolls held out, base `chain_12Dec2026`):** `train_bw`=0
    (session `2026-12-12_081438_film_base_nn_11`) reproduces the colour numbers
    of `film_base_nn_10` exactly; the B&W rolls in B&W mode: 1905-1 0.0022,
    2112-2201-1 0.0000, 2209-3 0.0158, 2306-07-1 0.0149, 2308-10-1 0.0087 D —
    all right (0.02 D). `train_bw`=1 (`2026-12-12_082206_film_base_nn_12`)
    LOST: wrong 1 → 3, B&W 2209-3 0.0158 → **0.2604** D (it picked a patch
    0.25 D BRIGHTER than the base — light past the film) and 2306-07-1 → 0.0245;
    colour median 0.0042 → 0.0078 (2305-1 0.0012 → 0.0173). Why: the colour
    network rejects neutral bright patches (backlight leaks; a colour base is
    orange), and on B&W the base is neutral too, so B&W training takes that
    signal away from both film types. Kept `train_bw` 0; nothing adopted.
  - **`train_bw` 2 = a SEPARATE B&W network** (user's follow-up, same day): the
    colour network as with 0, plus a second network trained on the B&W rolls
    only and run only on B&W rolls, both in ONE model (meta `bw_net`, weights
    under `film_base_nn.BW_PREFIX`; `FilmBaseModel.bw_model`; trainer
    `_Networks` / `combine`; config `film_base_nn_cv_bw_sep`; a B&W roll's fold
    = the B&W network without it + the colour network on all colour rolls).
    Session `2026-12-12_084613_film_base_nn_13`: colour rolls IDENTICAL to
    `train_bw` 0, B&W LOST: 1905-1 0.0022 → 0.0880 (a denser patch), 2209-3
    0.0158 → **0.5618** (0.56 D brighter: light past the film), 2306-07-1
    0.0149 → 0.0136, 2308-10-1 0.0087 → 0.0084, 2112-2201-1 0 → 0.0029; wrong
    0 → 2. Four B&W rolls per fold are too few to learn leaks vs base; the
    colour-trained network, learned on 8 rolls, transfers better.
- **Evidence (session `2026-12-01_020118_film_base_nn_01`, 8 rolls held out):**
  wrong rolls 1 → 0 (2410-1 0.198 → 0.009 D), median 0.0045 → 0.0041 D, max 0.198
  → 0.009; on 6 rolls the target IS the analytical's pick (it can only tie there).
  Linear lost (can't express "bright AND orange"); the softmax MEAN lost to mode
  pooling (mass leaked onto denser scene / leaks); hidden 32 memorized.
- **Adopted**: `presets/stages/film_base/nn_base_01Dec2026`; the NN crop + direct
  NN inversion were RETRAINED on it (`nn_crop_01Dec2026`: held-out crop objective
  1.4953, the 30Nov model 1.4974; `nn_direct_01Dec2026`: median EMD 0.0384, the
  30Nov model 0.0376 — both level, the base moved ≤0.011 D on their 4 rolls) →
  preset **`default_nn_base_nn_crop_and_nn_direct_inversion`** =
  `presets/active.txt` 2026-12-01 → 2026-12-02 (user's call, was
  `default_nn_crop_and_nn_direct_inversion`); since 2026-12-02 its B&W variant
  `default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion` (crop stage
  `nn_crop_01Dec2026_bw_mono`: the same colour model + `CROP_NN_MODEL_BW`; colour
  rolls byte-identical) — see "Black & white film". Intermediate training bases: `default_nn_base_and_better_crop`,
  `default_nn_base_nn_crop_and_inversion`. All of these were deleted by 2026-12-05;
  `nn_base_05Dec2026` was the model in `chain_05Dec2026b` (2026-12-06) and
  `chain_06Dec2026` (2026-12-07); the current one is `nn_base_09Dec2026`
  (`chain_09Dec2026`, since 2026-12-09). Retrain crop_nn / inversion_nn_direct
  after any new film base model (configs `crop_nn_cv_nn_base`,
  `inversion_nn_direct_cv_nn_base`; their dataset caches hash the film base
  model's files).
- Bump `film_base_nn.FEATURE_VERSION` when the pixels / cell features change.
  Guarded by `tests/test_film_base_nn.py` (numpy == torch, 2x resolution
  invariance, cell separability, model I/O, process_roll parity + provenance +
  override + fallbacks + B&W, the schema field + digest rule, kind-aware
  discovery, end-to-end session + manager adopt).

### Analytical code — removed (2026-12-04 / 2026-12-05)

The user's goal: delete the analytical film base / crop / inversion. Done:
1. The analytical code ran ONLY where no NN model applied — never as a fallback,
   a guard or a training baseline: the NN crop got its own wide-rebate check +
   roll guard + roll-median fallback ("NN crop stage"); every trainer's baseline
   is the base preset's own stage — on rolls its model was TRAINED on, that
   model's held-out result recorded in its training session, not a live
   in-sample score (`tests/heldout_baseline.py`, 2026-12-05: found by the
   weights file; † in the reports; a film-base roll whose approved base changed
   since keeps its live score; a crop record from before the roll guard is
   re-scored under it from its recorded margins, `crop_nn_train._redecide`);
   the debug UI re-runs the direct NN on a
   corrected crop / film base (`_nn_repredict`, from `inversion_nn.model_ref` +
   the saved `roll_ctx` / `exposure_ratio`; older sessions recompute
   analytically); the retrain chain gained the `crop_bw` (mono) step. Colour
   production byte-identical (2410-1, 2511-12-1 incl. DSC_0002's wide rebate,
   2512-2601-1).
2. **The analytical FILM BASE and CROP were DELETED** (user: "Yes delete"):
   code, constants (`tuning.RETIRED`, dropped on load), the `film_base` / `crop`
   calibration kinds (`retired_kinds`: history only) and their registry entries,
   the presets built on them (see "Staged presets"). `presets/default.json` now
   names the NN film base + crop models. A roll without a film-base model (and no
   hand-set base) or without a crop model that applies FAILS with the reason;
   `main()` stops up front when the preset names no film-base / crop / inversion
   model. Colour
   output re-verified byte-identical (3 rolls, 113 frames).

3. **The analytical INVERSION was DELETED (2026-12-05)**: `make_params`, the
   pickers, the region wb, `find_neutral_patch`, `tune_print_params` and their
   constants (`tuning.RETIRED`, dropped on load — 16 Tuning fields left: the
   vignette constants + the 4 model settings); the `inversion` calibration
   kind + registry entries and spec 07's corrective NN (`inversion_nn`,
   `process_roll(model=)`, the `nn:` dropdown / active.txt entries, `--model` /
   `NEGA_MODEL`) → `retired_kinds`; the offline instruments
   `calibrate_histogram_match.py`, `build_residual_dataset.py`,
   `learn_residual.py`; the presets on it (`default_nn_base_nn_crop_and_inversion`;
   stage presets `inversion/default`, `calib_on_two`, `calib_on_two_pca` →
   value-less stubs, deleted later that day). `process_roll(inversion=False)` returns crop + Dmin
   (+ B&W neutral wb / stock) without params — the direct trainer's dataset
   path. `presets/default.json` = `chain_05Dec2026`'s stages (since 2026-12-06 `chain_05Dec2026b`'s,
   since 2026-12-07 `chain_06Dec2026`'s, since 2026-12-09 `chain_09Dec2026`'s, since 2026-12-10
   `chain_10Dec2026_orient`'s). A roll without a
   direct model (B&W: one with a `prior_bw`) FAILS. Production re-verified
   byte-identical vs the dataset caches the old code built that morning
   (colour 2511-12-1 + B&W 2209-3, 37/37 frames each: crop, Dmin, model inputs,
   params). The spec-07 files were deleted the same day (see "NN inversion mode
   (spec 07)").

**What is left analytical:** only the **vignette** (no NN replacement planned) —
`detect_dark_border` (holder mask, `BORDER_*`) + the radial envelope fit. The
debug UI's manual tools (wb wheels, print sliders, Brighter/Darker) work on
top of any params.

**Retrain chain 05Dec2026 (third B&W roll 2209-3), all on the user's decisions:**
the vignette was re-fitted (`vignette_05Dec2026`; 2209-3 was rejected). The
remaining verdicts each lost and were overridden: film base `nn_base_05Dec2026`
(2510-11-1 at 0.0206 D vs the 0.02 tolerance); colour crop `nn_crop_05Dec2026`
(the whole loss = one edge of 2510-11-1 DSC_0040, the strip's last frame, where
the film ends in a bright backlight gap); inversion `nn_direct_05Dec2026` + B&W
prior (above).
The B&W mono crop retrain lost 2/3, so the stage keeps `nn_crop_01Dec2026_bw_mono04Dec`
(trained on the OLD vignette + film base). The chain's upstream check was per
stage only, which is how it kept that model. **Since 2026-12-05 it checks the
MODEL too**: every model records `upstream_digests` (crop + film base models
already did; the direct trainer now too — backfilled into nn_direct_05Dec2026's
model.json) and `retrain_chain.model_upstream_ok` checks the model a losing step
keeps (`STEP_MODEL_FIELD`). On chain_05Dec2026 the mono crop model fails it, so
the next chain whose mono retrain loses STOPS at crop_bw instead of keeping a
model that never saw its upstream. Lessons, now in the trainers:
- the colour inversion's DO NOT ADOPT compared against STALE recorded baselines.
  2510-11-1's ground truth was re-saved on 2026-12-01 23:24, after
  nn_direct_01Dec2026 was trained: all 38 stored settings were re-made under a
  newer preset, so the unedited gamma went 4.50 → ~5.09.
- the same training on the OLD upstream with today's code + GT (diagnostic
  `2026-12-05_025352_inversion_nn_direct_05`) scored the same as the new one,
  roll by roll.
- so a recorded held-out baseline is only valid while the roll's GT and the
  decision code are unchanged. The crop records are re-scored under the roll
  guard (`_redecide`). **A GT change is detected since 2026-12-05**: every fold
  record carries `gt_digest` (`heldout_baseline.gt_digest` = the parts of
  `convert_legacy_gt.fingerprint` that trainer reads: crop → crops; direct
  inversion → look + stored settings + crops; film base → the approved base),
  and a record whose digest differs from the roll's ground truth today is not
  used (live score; ‡ in the report). The 4 models adopted 2026-12-05 got
  `heldout_gt_digests` backfilled into model.json (their GT was unchanged since
  training — checked by file times); older records without a digest are
  trusted. **The direct inversion's digest hashes the PICTURE since
  2026-12-09** (`"2:"` + `_picture_part`: per look frame the params
  `gt_params_for_frame` gives = what the trainer renders, + whether it is a
  `shown` record; + the crops). The older formula hashed the explicit edit
  fields + the stored settings, so a Save as new after a preset switch or a
  gone-model move — approved values turned into overrides, the same picture —
  made every recorded baseline of that roll stale. A record made with the older
  formula is compared with it (`Digest.legacy`, `stale_reason`); all 12 rolls'
  records of `2026-12-09_111930_inversion_nn_direct_11` still match. The crop
  and film-base digests are unchanged.
- **Since 2026-12-10 a changed GT no longer falls back to the live score** when
  the base model's FOLD MODELS exist: they are scored on today's GT (§) — see
  "Kept fold models + refold".

### Slimmed to the newest models (2026-12-05)

User: "I just need the newest model executing. And seamless future tuning of
the current GTs to train the current model further." Everything not needed for
that was deleted (git history has it):
- **Ships** (superseded 2026-12-06 by `chain_05Dec2026b`, 2026-12-07 by `chain_06Dec2026`; see "Retrain chain 05Dec2026b" / "06Dec2026"): presets `default` + `chain_05Dec2026` (= `presets/active.txt`);
  stages `vignette_05Dec2026`, `nn_base_05Dec2026`, `nn_crop_05Dec2026`,
  `nn_direct_05Dec2026` (each + its model folder) and the model folder
  `stages/crop/nn_crop_01Dec2026_bw_mono04Dec/` (no stage preset of its own:
  `nn_crop_05Dec2026` names it as `CROP_NN_MODEL_BW`).
- **Deleted:** the value-less analytical stubs (`stages/{film_base,crop,inversion}/
  default`, `crop/better_crop`, `inversion/calib_on_two(_pca)`),
  `stages/vignette/default`, the 30Nov / 01Dec models and their stage presets,
  every older composite preset, the 05Dec chain's step presets
  (`chain_05Dec2026_1_vignette` / `_2_film_base` / `_3_crop`), the 26 configs of
  the retired kinds, and every `tests/nn_cache` file (all were keyed by deleted
  presets; the next training rebuilds them).
- **Still names them, harmlessly:** model.json / stage `_meta` provenance
  (`base_preset`, `upstream` names — upstream checks compare digests), recorded
  sessions (history; `--review` of one whose base preset is gone fails), the GT
  folders' baked `preset` + `inversion_nn.model_ref`. A GT folder renders from its
  stored settings, and none of its frames saved a `roll_ctx`, so crop edits never
  re-run a model there (`_nn_inversion_of` → None). Only a film-base RE-ANALYSIS
  under the baked (deleted) preset fails, with a message; pick a current preset
  (that already applied to 7 of 11 GT rolls after 2026-12-04).
- **Held-out baselines still resolve:** `heldout_baseline.training_sessions` finds
  each current model's session by weights (the mono model's by scanning:
  `2026-12-04_011649_crop_nn_08`).
- **Retraining after GT edits** = the project skill `.claude/skills/full-recalibration/` (since 2026-12-16) = `retrain_chain` with base = darktable's active preset (`chain_12Dec2026` since 2026-12-12; `chain_10Dec2026_orient` since 2026-12-10, before it `chain_10Dec2026`, 2026-12-09 `chain_09Dec2026`, 2026-12-07 `chain_06Dec2026`, 2026-12-06 `chain_05Dec2026b`, before `chain_05Dec2026`)
  (plan verified: tag `05Dec2026b` today, next free date tag later). Trainers
  train from scratch on all GT rolls and must beat the current model's recorded
  held-out scores (‡ / live where the roll's GT changed). **Known stop:** the
  mono crop model sits on the pre-05Dec vignette + film base
  (`model_upstream_ok` False), so a chain whose crop_bw retrain loses STOPS
  there — before the inversion. The 05Dec chain's mono retrain on the current
  upstream exists: session `2026-12-05_023900_crop_nn_11` (B&W held out 2/3,
  total −3%: 2209-3 1.734 → 1.778, 2306-07-1 0.612 → 0.548, 2308-10-1 0.545 →
  0.486). Adopting it (user's call) removes the stop; the inversion's B&W prior
  should then be re-fitted on it (chain `start_at` inversion). **Resolved 2026-12-06:** chain 05Dec2026b's mono retrain won 3/4 (`nn_crop_bw_05Dec2026b`).

### Retrain chain 05Dec2026b (new GT rolls 1905-1 + 2305-1, 2026-12-05/06)

New ground truth: **1905-1** (B&W; crop + film base + look) and **2305-1**
(colour; was film-base-only, now crop + film base + look). 2305-1 is **Kodak
Vision 250D**, scanned with the Sigma 50 mm; every other colour look roll is
**Kodak Gold 200** on the Nikkor 60 mm. Chain on `chain_05Dec2026`
(`2026-12-05_232721_retrain_chain_05`, resumed as `…_235327_retrain_chain_06`):
- **vignette** kept (all 12 rolls fit); **film base** kept `nn_base_05Dec2026`
  (retrain a tie: same wrong roll 2510-11-1, median 0.0037 → 0.0036 D).
- **colour crop** lost 2/5 (total held-out −8%; 2510-11-1 0.526 → 0.371, three
  losses of +0.004..+0.007, 2305-1 a tie) — **adopted by the user's decision** as
  `nn_crop_05Dec2026b` (session `2026-12-05_212353_crop_nn_12`).
- **B&W mono crop** won 3/4 (1905-1 2.41 → 1.94, 2209-3 1.72 → 1.57, 2306-07-1
  0.61 → 0.58; 2308-10-1 0.23 → 0.56; total −7%) → model
  `nn_crop_bw_05Dec2026b` (session `…_231814_crop_nn_13`; its stage file was
  deleted, `nn_crop_05Dec2026b` names the folder as `CROP_NN_MODEL_BW`). This
  replaced the old-upstream mono model, so the chain no longer stops at crop_bw.
- **inversion** (`2026-12-05_235325_inversion_nn_direct_08`, on the new crops):
  colour lost **0/5** (2506-1 0.036 → 0.056, 2510-11-1 0.044 → 0.048,
  2511-12-1 0.038 → 0.039, 2512-2601-1 0.050 → 0.063, 2305-1 0.057 → 0.057);
  the B&W prior (4 rolls) won 3/4 (1905-1 0.051 → 0.042). **Adopted by the
  user's decision** as `nn_direct_05Dec2026b` → preset **`chain_05Dec2026b`** =
  `presets/active.txt` + `default` since 2026-12-06. The user expects the
  network to learn each stock's properties from the edits and keeps 2305-1's
  look in training.

**Why the colour retrain loses (diagnosed, for the next run):**
- Training is deterministic: the same run without the new rolls reproduced the
  05Dec held-out scores exactly (`…_233232_inversion_nn_direct_07`). So
  2305-1 itself makes the Gold rolls worse.
- Its look is far from the Gold rolls': shadows wb pulled to GREEN on ~30/39
  frames (wb_low G = 1, R/B ≈ 0.5–0.65; the model predicts ≈ [0.65, 0.66, 1]
  everywhere), gamma ~6.0 (Gold 4.5–5.0), black ~0.30 (Gold 0.14–0.19).
- The film base colour can't name the stock: log(G/B) is 0.30 on Vision, 0.47–0.64
  on Gold. 2512-2601-1, a Gold roll (log R/G 0.75), sits about as far from the
  other Gold rolls as Vision does.
- Scratch experiments (no sessions) on the new crop, 4 Gold rolls held out:
  Gold-only training 0.034 / 0.044 / 0.038 / 0.051 (beats the old model 3/4).
  All 5 rolls give 0.056 / 0.048 / 0.039 / 0.063. All 5 + an explicit stock
  one-hot (2305-1 = Vision) give 0.048 / 0.049 / 0.039 / 0.057, so a stock label
  removes only about half the harm. Vision differs in how the settings change with
  the picture too, not only in its average.
- On 2305-1 held out, the Gold prior alone (0.044) beats every network
  (0.054–0.057): the linear map extrapolates badly to an unseen stock.
- A second Vision 250D roll is what can make this learnable and testable. Then
  an explicit per-roll film stock (GT field + a darktable tag at run time) is
  the natural next design.

Also deleted 2026-12-06 on the user's decision (superseded by
`chain_05Dec2026b`): preset `chain_05Dec2026`, the chain's intermediate presets
`chain_05Dec2026b_4_crop_bw` / `_4_crops`, the stage file
`nn_crop_bw_05Dec2026b.json` (its model folder stays), and `nn_crop_05Dec2026`,
`nn_direct_05Dec2026` (stage + model) and the model folder
`nn_crop_01Dec2026_bw_mono04Dec/`. The configs' base preset is now `chain_05Dec2026b`.
Every model of it passes `model_upstream_ok`, and each one finds its training session
(`heldout_baseline.training_sessions`).

### Retrain chain 06Dec2026 (new GT rolls 2404-06-1 + 2406-07-1, 2026-12-06/07)

**2404-06-1** and **2406-07-1** were film-base-only night rolls. The user re-marked
both in full (crop + film base + look; sessions `gt_2026-12-06_1749` / `_2307`).
Both are Sigma 50 mm scans like 2305-1. Their film base colour (log10 G/B 0.24 /
0.22) sits with the Gold 200 rolls (0.21–0.28), not with Vision 2305-1 (0.13); the
stock was not confirmed. Chain `2026-12-07_034324_retrain_chain_07` on
`chain_05Dec2026b` took 269 min, the mono crop step 2 h 50 of it:
- **vignette** kept (no roll rejected).
- **film base** not adopted (`2026-12-06_232139_film_base_nn_05`): the same
  borderline pattern, 2510-11-1 stays the one wrong roll (0.0206 → 0.0213 D);
  median 0.0054 → 0.0039 D. Kept `nn_base_05Dec2026`.
- **colour crop** not adopted (`2026-12-07_003715_crop_nn_14`): 3/7 better (6
  needed), total held-out 2.578 → 2.433 (−6%). The new rolls −23% / −21%,
  2512-2601-1 a small win, three Gold rolls ties within 1%, and 2305-1 lost
  (0.332 → 0.356): the retrain crops closer (median edge error 0.25% → 0.10%)
  but slips past the edge by 0.1–0.45% on 11 frames (1 before), and under-trim
  weighs 5×. Kept `nn_crop_05Dec2026b`.
- **B&W mono crop** adopted (`2026-12-07_032845_crop_nn_15`, 3/4): 2209-3 1.566 →
  1.162, 2308-10-1 0.562 → 0.511, 2306-07-1 0.578 → 0.570 (marginal; violations
  16 → 22), 1905-1 1.937 → 2.129 (loss) → `nn_crop_bw_06Dec2026`.
- **inversion** adopted (`2026-12-07_034324_inversion_nn_direct_09`, colour 6/7):
  2305-1 0.057 → 0.030, 2506-1 0.056 → 0.029, 2512-2601-1 0.063 → 0.056,
  2511-12-1 0.039 → 0.036, 2510-11-1 0.048 → 0.047, 2404-06-1 0.038 → 0.036,
  2406-07-1 0.0275 tie. The two new rolls undid the Gold rolls' loss of chain
  05Dec2026b and beat even its pre-Vision scores (2506-1 0.036 there). Its B&W
  prior LOST (1/4; all four within ±0.002, i.e. the same look on the new mono
  crops) → `nn_direct_06Dec2026` → preset **`chain_06Dec2026`** = `presets/active.txt`
  + `default` since 2026-12-07 (the user: activate yes; adopt the losing colour
  crop: no). The configs' base preset is now `chain_06Dec2026` too
  (`inversion_nn_direct_bw_prior`'s `model`: `nn_direct_06Dec2026`).
  `chain_05Dec2026b` and its models stay (not deleted).

**Bug found + fixed (2026-12-07): a losing B&W prior left the model WITHOUT one.**
The trainer wrote `prior_bw` only when the B&W verdict passed ("NOT written: B&W
rolls keep their current inversion"). That held while the analytical inversion
existed, but since 2026-12-05 a model without `prior_bw` makes production
REFUSE every B&W roll (`inversion_model_for`). The chain adopted such a model,
so `chain_06Dec2026` broke B&W rolls as produced. Fix: `nn_direct_train.
_carry_base_prior_bw` copies the base model's `prior_bw` (+ `bw_prior_rolls`,
`bw_prior_upstream_digests`) into the new model and records
`bw_prior_carried_from` + `bw_prior_session` (the session with that prior's
held-out record). `heldout_baseline.recorded(…, bw=True)` reads that session:
the sessions holding the new weights recorded the prior that was NOT written.
nn_direct_06Dec2026's model.json (presets copy + session 09's `model/`) was
patched with the helper (weights byte-identical, so `training_sessions` still
finds session 09); it carries nn_direct_05Dec2026b's prior, record in
`2026-12-05_235325_inversion_nn_direct_08`. Verified: `chain_06Dec2026` inverts
B&W 2306-07-1 34/34 with print params identical to `chain_05Dec2026b`'s, colour
2404-06-1 37/37. Test: `test_heldout_baseline.test_carried_bw_prior`.

### Retrain chain 08Dec2026b (all 12 GT rolls, 2026-12-08/09)

The retrain after the `shown`-record backfill (see "Calibration trains on exactly
what the screen showed"). Base `chain_06Dec2026`; final preset
`chain_08Dec2026b`, never activated. Superseded by the from-scratch
`chain_09Dec2026`, so it and its models (`nn_base_08Dec2026b`,
`nn_crop_08Dec2026b`, `nn_crop_bw_08Dec2026b`, `nn_direct_08Dec2026b` + the step
presets) were deleted on 2026-12-09 (user: yes). Its sessions stay as history.
- **First run (chain `…_201540_retrain_chain_08`, tag `08Dec2026`) — bad data +
  a crash:**
  - **Mirrored 2410-1.** The user annotated a re-export of 2410-1 made after
    the raws were mirrored in darktable. The roll folder still held the
    2026-11-30 TIFFs, because saving compared only file SIZES and a mirrored
    file has the same size. Every 2410-1 crop and its film-base rect therefore
    sat on the wrong side. That alone made the film-base retrain lose 2 → 6
    wrong rolls (2410-1 0.87 D off), and it fed bad labels to the colour crop.
    - The fix: the folder now holds the 39 TIFFs that were annotated (hard
      links). The old ones were moved to `C:\tmp\gt_2410-1_old_tiffs_2026-11-30\`.
    - `add_gt_roll` now compares PIXELS: a mirrored re-export is refused, a
      pixel-identical one passes (`docs/adding_a_gt_roll.md`).
    - No other roll was affected; every session's TIFFs were compared.
  - **OOM.** The mono crop trainer ran out of memory on fold 5 of 12. Windows
    grew `pagefile.sys` to 64.6 GB, which filled C:.
    - The fix: `crop_nn_train` / `crop_nn_net` peak ~5 GB → ~1.8 GB a fold,
      bit-identical (test + a real-data check).
    - The pagefile shrinks only at a reboot.
  - Its `nn_crop_08Dec2026` / `chain_08Dec2026_3_crop` were trained on the
    mirrored roll; deleted 2026-12-08 (user's OK).
- **Rerun (tag `08Dec2026b`; chains `…_022929_retrain_chain_09` + `…_075615_retrain_chain_10`):**
  - **vignette:** kept (`vignette_10`).
  - **film base:** `film_base_nn_07` lost on the max rule: 7/8 rolls closer,
    median 0.0080 → 0.0022 D, but 2510-11-1 0.0206 → 0.0281 D. Adopted by the
    user's decision as `nn_base_08Dec2026b`.
  - **colour crop:** `crop_nn_17` ADOPT 8/8, 3.858 → 2.225 (−42%).
  - **mono crop:** `crop_nn_18` ADOPT 3/4, 4.372 → 4.038 (−8%). It still held
    out all 12 rolls: 3 h 28 min.
  - **inversion:** the first attempt was killed by a Windows restart at 02:29
    (exit 0x40010004). The re-run, `inversion_nn_direct_10`, lost 3/8
    (mean +0.0040) and was adopted by the user's decision ("yes adopt") as
    `nn_direct_08Dec2026b`. Its B&W prior won 3/4 and was written fresh.
  - **Why the inversion loses — the baselines are in-sample (‡):** the
    backfill changed every roll's GT digest, so nn_direct_06Dec2026's recorded
    held-out results were refused. Its live scores are on the 7 colour rolls
    it TRAINED on.
    - 2410-1, the only roll it never saw, is the only fair comparison, and the
      retrain wins there: 0.0688 → 0.0676.
    - Against chain 06Dec2026's own held-out records (older GT) the new model
      is better on 5/7: 2512-2601-1 0.056 → 0.039, 2510-11-1 0.047 → 0.029,
      2511-12-1 0.036 → 0.028, 2506-1 0.029 → 0.028, 2404-06-1 0.036 tie.
      2305-1 (0.030 → 0.033) and 2406-07-1 (0.028 → 0.033) are worse.
    - Until a model trained on today's GT exists, every inversion verdict
      will look like this.
- **From then on** the chain has `adopt_all` + `bw_prior_always` (see
  "Adopting"). A mono crop session holds out only the B&W rolls (see "NN crop
  stage"). The film-base target is the colour AS SHOWN (see "Calibration
  trains on exactly what the screen showed").

### Retrain chain 09Dec2026 — FULL from scratch (2026-12-09)

User: "do full recalibration again (TOTALLY), so that we can prove it still works
after all evenings edits to code … compare quality and speed". Chain
`2026-12-09_111931_retrain_chain_11`, `--adopt-all`, base `chain_06Dec2026`
(which supplies only the vignette + the verdicts' yardstick). Every step was
adopted → **`chain_09Dec2026`** (vignette_05Dec2026 · nn_base_09Dec2026 ·
nn_crop_bw_09Dec2026 = colour `nn_crop_09Dec2026` + mono `nn_crop_bw_09Dec2026` ·
nn_direct_09Dec2026). It has no upstream warnings and its `prior_bw` is freshly fitted (4/4). The
end-to-end run went clean, with no manual step. **Activated 2026-12-09** (user:
yes): `presets/active.txt` + `default.json` + the configs' base preset
(`inversion_nn_direct_bw_prior`'s `model`: `nn_direct_09Dec2026`). Verified:
colour 2410-1 39/39 and B&W 2209-3 37/37 frames invert under it, no upstream
warnings. `chain_06Dec2026` and `chain_05Dec2026b` stay.

**Speed** (step wall time, 08Dec2026b → 09Dec2026):

| step | 08Dec2026b | 09Dec2026 |
|---|---|---|
| vignette | 73 s | 46 s |
| film base | 269 s | 241 s |
| colour crop | 5998 s | 5694 s |
| mono crop | 12492 s (12 folds) | 4989 s (4 B&W folds), −60% |
| inversion | 773 s (dataset cached) | 1172 s (dataset built, prep 233 s) |
| total | 327 min (+ the killed run) | **203 min, −38%** |

**Quality** (held out):
- **film base** (`film_base_nn_08`, lost: median 0.0034 → 0.0042 D, max
  0.0235 → 0.0244): not comparable with 08Dec2026b, because the target is now
  the colour AS SHOWN.
  - The base model MADE the approved pictures on the four approved-auto
    rolls, so it scores 0.0000 there; the retrain is within 0.0012 D.
  - On the rest it ties (±0.001 D). 2510-11-1 stays the one roll over 0.02 D.
- **colour crop** (`crop_nn_19`): 8/8, 2.242 (08Dec2026b 2.225; the same
  within seed noise).
- **mono crop** (`crop_nn_20`): lost 2/4, but the B&W total is 3.704 —
  better than 08Dec2026b's winning 4.038.
  - 2209-3 1.569 → 1.181, 2306-07-1 0.484 → 0.473; 1905-1 1.499 → 1.521,
    2308-10-1 0.486 → 0.529.
  - Its two "losses" are +0.019 / +0.018 against the baseline. The verdict
    flips on noise.
- **inversion** (`inversion_nn_direct_11`, lost 3/8 against the same ‡
  baselines): per roll within ±0.001 of 08Dec2026b's; overall 0.0340 → 0.0335.
  - 2410-1, the fair roll: 0.0722 → 0.0668 (the baseline also moved, because
    the crops moved).
  - The B&W prior is the same fit (D_max 1.913, gamma 4.88). It wins 4/4:
    2209-3 0.0299 → 0.0232 on the better mono crop.
- **Conclusion:** the pipeline reproduces 08Dec2026b from scratch, equal or
  better at every step, in 62% of the time.
- **Caches:** the 08Dec2026b direct caches were deleted (3.2 GB); the 09Dec2026
  ones stay (3.3 GB, reusable by an `evaluate` on `chain_09Dec2026_4_crop_bw`).
  The next retrain runs on base `chain_09Dec2026`: its baselines are the
  09Dec2026 models' held-out records, made on TODAY's GT, so its verdicts
  are fair again (no ‡) until the GT changes.
- **Tests after the activation:**
  - The synthetic test roll (`test_bw._make_roll`, used by test_bw /
    test_film_base_nn / test_nn_direct / test_add_gt_roll) went through the
    DEFAULT preset. `nn_crop_09Dec2026` found no edge on its frame (holder +
    scene only, no rebate) and failed every colour frame as a degenerate
    crop. The UI test then hung on the empty-session modal error box.
  - A base-coloured rebate on the synthetic frame was tried and dropped. Dense
    enough for the crop (0.95–1.0 × the base), it became the film base, and
    the default vignette pushed its R past Dmin's 1.5 cap at the frame edge,
    so the GT film-base checks no longer matched. Fainter (0.85–0.9), it stayed
    off the base, but nn_crop_09Dec2026 failed the frame again.
  - Instead, `test_bw.crop_fallback()` wraps those tests' `process_roll`
    calls: a frame the real crop gives up on takes a fixed 10% margin, and
    every other frame keeps the real crop. These tests check film type, film
    base, inversion and GT plumbing; the crop has `test_crop_nn`.
  - `test_debug_ui_command` now fails, instead of hanging, when the roll
    doesn't analyse.
  - Real rolls were never affected: the new crop model won 8/8 held out, and
    production on 2410-1 + 2209-3 is clean.

### Retrain chain 10Dec2026 — FULL from scratch on the re-saved GT (2026-12-10)

The user re-saved all 12 GT rolls on `chain_09Dec2026` (sessions `gt_2026-12-09_2254`
… `gt_2026-12-10_0026`, every one reviewing crop + film base + look +
orientation; 448 frames, 37 turned) and touched many frames: "I need full
retrain". `check_gt_rolls`: 0 notes. Chain `2026-12-10_034944_retrain_chain_12`,
`--adopt-all`, base `chain_09Dec2026`, 199 min (vignette 42 s, film base 339 s,
colour crop 5687 s, mono crop 4905 s, inversion 987 s). Final preset
**`chain_10Dec2026`** (vignette_05Dec2026 · nn_base_10Dec2026 ·
nn_crop_bw_10Dec2026 = colour `nn_crop_10Dec2026` + mono `nn_crop_bw_10Dec2026` ·
nn_direct_10Dec2026, own fresh `prior_bw`). Verified: colour 2410-1 39/39, B&W
2209-3 37/37, no upstream warnings. **Activated 2026-12-10** (user: yes):
`presets/active.txt` + `default.json` + the configs' base preset
(`inversion_nn_direct_bw_prior`'s `model`: `nn_direct_10Dec2026`).
`chain_09Dec2026` and older stay. (Later that day `chain_10Dec2026_orient` = this +
the orientation model took its place, see "NN orientation (spec 11)".)
- **vignette** kept (`vignette_12`, 0 rolls rejected).
- **film base** (`film_base_nn_09`, lost: median 0.0037 → 0.0042 D, max 0.0244
  tie, wrong rolls 1 → 1, 2510-11-1 again): a tie — per roll identical except
  2305-1 0.0002 → 0.0012 / 2506-1 0.0001 → 0.0004, where the base model made the
  approved base.
- **colour crop** (`crop_nn_21`, lost 4/8, total 2.233 → 2.212, −1%): a tie.
  Fair (†) on 7 rolls, whose crop GT digest didn't change; deltas −0.018…+0.006.
- **mono crop** (`crop_nn_22`, won 3/4, 3.704 → 3.534, −5%; 2209-3 1.181 → 1.039).
- **inversion** (`inversion_nn_direct_20`, lost 0/8, mean +0.0079): every roll's
  look GT changed, so all 8 baselines are in-sample (‡) — and the GT was re-saved
  ON `chain_09Dec2026`, i.e. the edits started from the baseline model's own
  pictures, so it is the most in-sample a baseline can be (only 1/302 frames is
  reproduced exactly, so it isn't untouched frames). Held-out on today's GT vs
  nn_direct_09Dec2026's held-out on its own (older) GT: median 0.0335 → 0.0318,
  5/8 rolls lower (2404-06-1 0.0355 → 0.0243, 2510-11-1 0.0286 → 0.0258,
  2305-1 0.0321 → 0.0291; 2410-1 0.0668 → 0.0690, 2506-1 0.0287 → 0.0299). B&W
  prior won 3/4 (1905-1 0.0479 → 0.0416).
  **Fair re-score (§, both held out on today's GT, see "Kept fold models +
  refold"): 3/8, mean Δ +0.0003 = a TIE** (was 0/8, +0.0079 against ‡). § → NN:
  2305-1 0.0320 → 0.0291, 2404-06-1 0.0238 → 0.0243, 2406-07-1 0.0303 → 0.0307,
  2410-1 0.0668 → 0.0690, 2506-1 0.0282 → 0.0299, 2510-11-1 0.0265 → 0.0258,
  2511-12-1 0.0277 → 0.0289, 2512-2601-1 0.0387 → 0.0383; B&W 3/4 (1905-1
  0.0449 → 0.0416, 2209-3 0.0216 → 0.0227, 2306-07-1 0.0135 → 0.0131,
  2308-10-1 0.0229 → 0.0222).

### Retrain chain 12Dec2026 (new B&W GT roll 2112-2201-1, 2026-12-12)

**2112-2201-1** is the first FILM-SCANNER ground-truth roll: B&W, PrimeFilm XEs
(no shutter time in the EXIF), 37 frames in 28 sizes — 27 landscape ~1999x1340,
10 portrait ~1999x2970 — no scanner band (`banding_roll.bands` = [], so the
loaders' band-free frames are what the screen showed), session
`gt_2026-12-12_0102` (crop + film base + look + orientation; film base approved
on raw0013's bottom 0.24% strip). The user: retrain everything with it, but "don't
apply blindly if the new model is worse - report and ask", so the chain ran in
VERDICT mode (no `adopt_all`). Final chain `2026-12-12_051619_retrain_chain_13`
(resumed at crop, 223 min):
- **vignette** kept (`vignette_13`): the scanner roll fits (0.10 / 0 / 0.175,
  corner falloff 3.4%; its 27 landscape frames pooled, the portraits are another
  size).
- **film base** (`film_base_nn_10`): the trainer learns from + scores the 8 COLOUR
  rolls only, so the retrain's weights are BYTE-IDENTICAL to
  `nn_base_10Dec2026`. The verdict still said ADOPT (a tie passes). Adopting
  it renames the stage, and a stage digest holds the model's NAME. So the old
  crop no longer matched its upstream, and a lost crop verdict (sure: the colour
  crop's data didn't change) would have STOPPED the chain before the steps the
  new roll changes. That first chain was stopped at the crop, the duplicate
  (`nn_base_12Dec2026` + `chain_12Dec2026_2_film_base`) removed, and the chain
  resumed at crop on `chain_10Dec2026_orient`. The two sessions stay as history.
- **colour crop** (`crop_nn_23`) not adopted: 4/8, 2.2350 vs 2.2116 (+1%) — a
  re-run on unchanged data (colour rolls only, same film base; GPU noise ±0.002
  per roll vs crop_nn_21).
- **mono crop** (`crop_nn_24`) NOT adopted: 3/5 (needs 4), total 4.3471 → 3.8681
  (−11%). Held-out vs held-out (crop_nn_22's folds): 1905-1 1.498 → 1.219 (median
  worst-edge error 1.85% → 0.75%, but slips past the edge on 25 frames vs 1, 17 of
  them > 0.3% of the area, worst 1.84%); 2209-3 1.039 → 0.772 (better on every
  measure); 2112-2201-1 0.814 → 0.789 (its baseline is fair: the base never saw
  it); 2306-07-1 0.465 → 0.514; 2308-10-1 0.533 → 0.574. Left to the user.
- **inversion** (`inversion_nn_direct_23`) not adopted: colour 5/8, every roll
  within ±0.0000 of its § baseline (unchanged data). The B&W prior with the
  scanner roll LOST on all 4 camera B&W rolls (§: 1905-1 0.0416 → 0.0452, 2209-3
  0.0227 → 0.0237, 2306-07-1 0.0131 → 0.0140, 2308-10-1 0.0222 → 0.0241; the
  scanner roll itself 0.0037 both — held out, its prior IS the current one). The
  scanner roll's look pulls the 5-roll mean away from the camera rolls; the
  current prior was carried.
- **orientation** (`orientation_nn_02`) ADOPTED: wrong 5 → 3 of 485 (§ on every
  old roll), fixed 3, newly wrong 1 (2406-07-1 DSC_0010, flagged, 0.63); misses
  1905-1 Dslr0108, 2406-07-1 DSC_0010, 2511-12-1 DSC_0028; the new roll 0/37
  wrong → `nn_orient_12Dec2026` → preset **`chain_12Dec2026`** (=
  `chain_10Dec2026_orient` with that orientation stage).
- **Activated 2026-12-12** (only a winning step changed; the user's rule:
  apply what's better): `presets/active.txt`, `default.json`, the 12 configs'
  base preset. Production check on temp copies (2112-2201-1 + 2406-07-1): 37/37
  each, `negadoctor_results.txt` byte-identical to `chain_10Dec2026_orient`'s,
  suggestions 37/37 = the approved turn under both (in-sample). Revert =
  `chain_10Dec2026_orient` in active.txt.
- **What a B&W-only GT roll reaches:** the mono crop, the B&W prior and the
  orientation. The film base, colour crop and colour inversion never see B&W
  rolls, so their retrains only reproduce themselves; `--start-at crop_bw` saves
  ~1 h 45 then. The scanner roll's approved film base trains nothing.

### Retrain chain 16Dec2026 — FULL from scratch on the re-saved GT (2026-12-16)

The user re-saved all 13 old GT rolls (2026-12-13 … 16) with the new grading
approach (raise the bias so the shadows wheel can set the black point, then
scale with exposure) and added the first colour film-scanner GT roll
**2208-1** (38 frames, PrimeFilm XEs, scanner banding): "Need full
recalibration". The procedure is now the project skill
`.claude/skills/full-recalibration/` (SKILL.md + `preflight.py`).
- **Pre-flight:**
  - `check_gt_rolls`: one note. 2112-2201-1's look was approved under the 12-15
    banding fix, older than today's; training renders it on today's pixels.
  - Reach: 12 of 523 approved biases lie outside the direct model's ±0.1
    around the median, mostly 2208-1 / 2209-3 / 2305-1. 21 soft clips are below
    the 0.05 floor, including 2208-1 frames set to 0.
  - Disk: the 14 GB of `nn_cache/direct` were dead (every key hashes the
    annotation files; verified on 2410-1) and were deleted, giving 26 GB free.
- **First run stopped:** its vignette check rejected 2208-1 ("vignette
  negligible") and began a re-fit forcing a vignette onto the flat scanner.
  Fixed (`_vig_record(camera=)`, see "Calibration sessions", vignette). The
  check session `…_022533_vignette_14` stays.
- **Chain `2026-12-16_070128_retrain_chain_14`**, `--adopt-all`, base
  `chain_12Dec2026`, 4 h 30 (vignette 63 s, film base 520 s, colour crop 7161 s,
  mono crop 6994 s, inversion 1366 s, orientation 164 s). Final preset
  **`chain_16Dec2026`** (vignette_05Dec2026 · nn_base_16Dec2026 ·
  nn_crop_bw_16Dec2026 = colour `nn_crop_16Dec2026` + mono `nn_crop_bw_16Dec2026`
  · nn_direct_16Dec2026, fresh `prior_bw` on 5 B&W rolls · nn_orient_16Dec2026).
  No upstream warnings. Production on hard-linked copies: 2410-1 39/39, 2209-3
  (B&W) 37/37, 2208-1 38/38 (banding found + corrected on all). **Not
  activated**: four steps lost on fair baselines; the user decides.
- **vignette:** kept (`vignette_15`, 0 rejected, residual 0.0110).
- **film base** (`film_base_nn_14`): lost.
  - Wrong rolls 1 → 2, median 0.0047 → 0.0076 D, max 0.0244 → 0.0751 D.
  - The cause is 2208-1 alone: the kept fold trained WITHOUT it is
    bit-identical to `nn_base_10Dec2026` (weights max diff 0.0), since no other
    colour roll's approved base changed.
  - With 2208-1, 2209-3 (B&W, a fragile 5% cluster) goes 0.016 → 0.075 D; some
    folds reach 0.23–0.26 D. 2404-06-1 goes 0.0001 → 0.0137 D.
  - On 2208-1 itself the old model, which never saw it, already picks the
    approved base (0.0000), against 0.0066 held out.
  - A film scanner shows no film base, so the approved "base" is a scene
    feature, and training on it teaches the model to accept scene features.
- **colour crop** (`crop_nn_25`): lost 4/9, 3.445 → 3.559 (+3%).
  - 2208-1 accounts for +0.092 (raw0011's right edge 1.8% → 10.4%, raw0022,
    raw0001); raw0005's top is cut 18.5% under both.
  - The other 8 rolls are a tie (Σ +0.022, per roll −0.012…+0.027);
    violations 25 → 22.
- **mono crop** (`crop_nn_26`): lost 1/5, but the total is 4.347 → 4.113 (−5%).
  - 1905-1: 1.498 → 1.141 (median edge 0.85% → 0.30%, but violations 1 → 24,
    as on 12-12).
  - 2209-3: 1.039 → 1.129, on the 0.075 D-off base.
  - The rest +0.005…+0.020.
- **inversion** (`inversion_nn_direct_24`): lost 4/9, mean +0.0024 (all §
  except 2208-1, which is fair). **Two looks:** since the 10Dec training, the
  approved looks moved on 6 rolls (bias +0.03…+0.05, exposure +0.03…+0.12,
  gamma −0.14…−1.14 median) but not on the other 6. The new model wins where
  the look moved and loses where it didn't:
  - moved: 2305-1 0.0540 → 0.0489, 2404-06-1 0.0441 → 0.0355, but 2512-2601-1
    (the mildest) 0.0492 → 0.0576;
  - unmoved: 2410-1 0.0635 → 0.0774, 2510-11-1 0.0299 → 0.0437, 2506-1
    +0.0047, 2511-12-1 +0.0035, but 2406-07-1 0.0370 → 0.0342;
  - new: 2208-1 0.0823 → 0.0760;
  - B&W prior 3/5: wins on the moved rolls (2209-3 −0.0058, 2306-07-1 −0.0113,
    2308-10-1 −0.0169), loses on 1905-1 (+0.0080, unmoved) and the scanner
    2112-2201-1 (0.0108 → 0.0387).
  - Measured by `…/scratchpad/gt_change.py` (newest session vs the newest
    before 12-11), now in `preflight.py`.
- **orientation** (`orientation_nn_03`): ADOPT, wrong 3 → 2 of 523.
- **Alternative chain `16Dec2026b`** (run the same day): `--start-at crop`
  on `chain_12Dec2026`, i.e. the film base trained without 2208-1
  (= `nn_base_10Dec2026` bit for bit), with crop onward retrained on all 14
  rolls. Results: see below once it has finished.

### Kept fold models + refold (2026-12-10) — `tests/heldout_baseline.py`

The user, on chain 10Dec2026's 0/8 inversion verdict: "if gt changed, who cares
what old model showed on old gt. We can run old model on new gt and new model on
new gt" — yes, provided BOTH are held out: the old model's live score is
in-sample (it trained on these frames, and a GT re-saved on its preset starts
from its own pictures), and the new final model would be in-sample too. So:
- **Every cross-validated trainer session KEEPS its fold models**
  (`folds/<roll>/` = the model trained without that roll; the fold record's
  `fold_model`; a B&W prior fold keeps its `prior_bw` in its record). Sizes:
  inversion ~25 KB, crop ~0.7 MB, film base small, per fold.
- **Verdict baselines, in order** (each trainer's `_heldout_baselines`): **§** =
  the base model's fold model for the roll scored on the roll's CURRENT ground
  truth + upstream with the trainer's own scoring (`_fold_baseline`; crop: the
  fold model's own quantile / wide-rebate check; film base: also where the
  approved base moved); **†** = its recorded held-out result (GT unchanged); **‡**
  = the live in-sample score (the record is stale and no fold model exists).
  `heldout_baseline.fold_source` finds the fold models: in the base model's
  training session (by weights, as `recorded`), else in a verified refold of it.
- **Method `refold`** (all three trainer kinds; configs `<kind>_refold.json`,
  knob `session`): rebuilds an older session's fold models — its own options +
  base preset (`run_calibration` applies it; another one is refused), the
  ground truth AS OF its start (`rqt.roll_as_of`: GT sessions saved before
  `created`, by `gt_session.json`'s `saved`), cross-validation only, no final
  model. `heldout_baseline.reproduction` checks every rebuilt fold against the
  session's records (the GT digest; a record without one: the value within
  1e-6) → `gt_match`; only a matching refold stands in for the session
  (`reproductions`). Training is deterministic (the synthetic round trip in
  `test_nn_direct` rebuilds bit-identical folds).
- Tests: `test_heldout_baseline` (roll_as_of, fold_source, reproduction,
  refold_setup, § in all three trainers), the trainer tests (folds kept;
  `test_nn_direct._refold_roundtrip`).
- **Real runs (2026-12-10):** `2026-12-10_101318_inversion_nn_direct_21` =
  refold of `2026-12-09_111930_inversion_nn_direct_11` (nn_direct_09Dec2026's
  session; GT as of 2026-12-09T10:59:58): all 12 rolls GT "same", max |Δ| 0.0 —
  exact on the GPU too. `2026-12-10_102737_inversion_nn_direct_22` = refold of
  `2026-12-10_034943_inversion_nn_direct_20` (nn_direct_10Dec2026's session),
  also exact, so the ACTIVE inversion model has fold models for the next
  verdict; its report re-scores chain 10Dec2026's inversion with § baselines
  (3/8, a tie — see "Retrain chain 10Dec2026"). Not refolded yet: the 10Dec
  film base (`film_base_nn_09`, ~6 min) and crops (`crop_nn_21` ~95 min,
  `crop_nn_22` ~82 min) — their next verdicts fall back to † / ‡ until then.

### Orientation (2026-12-09) — `common/orientation.py` + `common/dt_flip.lua`

The user: "Would it help in future if during GT editing I would also mark
correct orientation? Then in future we can teach a model for it" — yes; both the
marking and applying it to darktable were built. Each upright frame is FOUR
samples (turned 0 / 90 / 180 / 270° it has four known answers). The model came
on 2026-12-10: see "NN orientation (spec 11)". Its suggestion is the frame's
automatic turn when darktable shows none.
- **darktable's flip module:** one int32 code, bits FLIP_Y 1 / FLIP_X 2 /
  SWAP_XY 4; -1 = autodetect (the raw's EXIF). 5 = 90° clockwise, 6 = counter-
  clockwise, 3 = 180°. The user's scans carry the preset's FLIP_Y (code 1).
  `common/orientation.py` holds the code algebra (`compose` / `inverse` / `relative` /
  `turned`), the pixel + rect maps and the EXIF reader; `test_orientation`
  proves them through darktable-cli.
- **The export stays at the BASE orientation** (= what darktable had before we
  ever turned the frame), so the roll is analysed in one geometry (the
  vignette's per-pixel envelope, the crop's roll guard). Our flip entries carry
  multi_name "auto_negadoctor" (`common/dt_flip.lua`: `is_marked`, `state` → base /
  now / marked, `neutralize`, `entry_xml`); the clean export neutralizes them
  (`clean_export_xmp`, also used for the export fingerprint, so applying a
  turn doesn't force a re-export) and the XMP is restored after. With every
  export (fresh or reused) Lua writes `orientation_state.txt`
  (`stem|base=<code>|now=<code>`).
- **A turn is relative to the export.** darktable's own = `relative(base, now)`
  (the "auto" turn); yours is `ann["orientation"]` (None = the automatic turn —
  darktable's, else the model's suggestion; a turn equal to it is normalized
  to None), saved as `"orientation": {"auto",
  "corrected"}`; the `shown` record carries the effective turn.
- **Debug UI:** Adjust → Orientation (Turn 90° clockwise Ctrl+], counter-
  clockwise Ctrl+[, 180°, Back to the automatic orientation); the status strip
  says "TURNED: … (yours; darktable's / suggested: …)" (+ "not applied to
  darktable: no orientation info" when the base is unknown); thumbnails turn;
  header "turned✓". The automatic turn (`_auto_turn`) = darktable's when it
  turns, else the orientation model's suggestion, else none. The turn is
  DRAW-TIME only: arrays, rects and annotations stay in the export frame. The
  base UI's view hooks (`view_size` / `view_image` / `present_thumb` /
  `refresh_thumb_views`, identity by default — retouch is unaffected) turn the
  bitmap, zoom/fit and thumbnails; negadoctor maps rects (`_rect_to_canvas`,
  `_view_rect` / `_unview_rect`, `_c2i`), the rubber band and crop-edge drags
  work in view coordinates, the pipette / histogram read the turned array.
- **Apply:** `_apply_flip` → `|flip=T|flip_base=B`: T = the recorded `now` when
  your turn is darktable's, else `compose(base, turn)`; the crop is mapped by
  the turn darktable will show. No state, or an autodetect base whose EXIF
  can't be read → no flip fields, the crop mapped by darktable's own turn. Lua
  `apply_orientation`: none / kept (now = T) / turned (one marked entry,
  inserted before the crop) / changed (the base differs from the recorded one:
  the frame was re-oriented in darktable since the export → neither flip nor
  crop, a warning, the summary counts "NOT turned/cropped").
- **Remove** strips our marked flip entries only.
- **Continuous edit:** the durable sidecar is stamped `xmp_flip` {base, now
  after apply}; a base mismatch → the sidecar is stale (reconstructed from the
  XMP, its crop mapped back by darktable's turn); a `now` mismatch (you turned
  it in darktable) → only the sidecar's orientation marking is dropped.
- **Ground truth:** "orientation" is a 4th reviewable kind
  (`GT_REVIEW_KINDS`; the save dialogs' "orientation (every frame upright)",
  UNticked by default — tick it only once you checked every frame). Session
  folders keep `orientation_state.txt` (save, working copy, Save as new).
  `rqt._load_gt_orientation` → {stem: turn, marked, session} from the last
  session that reviewed it: the `shown` record > the marking > darktable's turn
  at that session > the orientation model's suggestion stored with the frame
  (since 2026-12-10) > 0. `check_gt_rolls` lists it; the calibration kind
  `orientation_nn` reads it (see "NN orientation (spec 11)").
- **Limits:** an autodetect base with unreadable EXIF can't express a turn (the
  UI says so); a darkroom turn without our entries changes the base, which makes
  the sidecar stale (handled); a GT roll's TIFFs re-exported in another
  orientation would not match its marking (not guarded).
- **Shared with auto_retouch** (2026-12-09): both files live in `common/`;
  retouch reads the orientation darktable shows with `dt_flip.state(xmp).now`
  and maps its dust masks with `orientation.map_point` / `unmap_point` (its own
  copy had the two plain 90° turns, codes 5 and 6, swapped and wrote
  "autodetect" as 0 — see auto_retouch/CLAUDE.md "Data Flow").
- **Tests:** `test_orientation.py` (codes + maps + EXIF + state; dt_flip.lua
  through darktable's lua54.dll; darktable-cli renders), `test_lua_plugin.py`
  (the whole plugin in lua54.dll with darktable stubbed: export at base, state
  file, apply none / kept / turned / changed, Remove, Apply From Folder,
  reuse), `test_continuous_edit` (orientation cases), smoke step
  `orientation`, `test_add_gt_roll` (`test_orientation_files`,
  `test_debug_ui_orientation`).

### NN orientation (spec 11, 2026-12-10) — `orientation_nn.py`

The user: "Let's try building NN model via pytorch for predicting the correct
orientation?" Then, after the experiment: an ImageNet backbone is fine under
"from scratch"; its file lives in the repo; "model suggests on opening the ui,
then I have ability to override. applied are what I see on screen"; flag unsure
frames; the rolls were pre-rotated / mirrored at scanning, so only subject
matter decides (a prior against 180° is fine). Full record:
`specs/11_nn_orientation.md`; manager guide `docs/calibration_orientation_nn.md`.
- **Model:** frozen MobileNet-v3-large (ImageNet), run by **cv2.dnn** from
  `presets/backbones/mobilenet_v3_large_imagenet1k_v2.onnx` (11.9 MB, made once
  by `tests/export_orientation_backbone.py`, which never overwrites; every model
  records the file's SHA-256 and refuses another), 2×2-pooled features (3840) →
  StandardScaler + logistic regression (sklearn to train, numpy to run). The
  export's four turns vote, then a prior over the turns (training counts, weight
  by an inner leave-one-roll-out). conf < `flag_below` 0.9 → flagged. No torch at
  run time; torch only for the experiment scripts + the backbone export.
- **Picture:** the frame's positive inside its crop, rendered small
  (`render_small`, long side 384, in linear light → resolution-independent);
  training uses the APPROVED picture (`shown` record: params, crop, vignette —
  `tests/orientation_nn_dataset.py`, cache `tests/nn_cache/orientation/`).
- **Stage `orientation`** (5th, last; `ORIENTATION_NN_MODEL`, "" = none) is
  **INDEPENDENT** (`tuning.INDEPENDENT` → `TuningSchema(independent=)`): no
  upstream, so retraining film base / crop / inversion never flags it. A preset
  may leave it out (`schema.may_omit`: an independent stage whose settings all
  have defaults): every preset before it loads with no model, `resolve` marks the
  stage `omitted`, `schema.ref_label` shows "not set" (manager, debug-UI
  tooltips, reports), `adopt.composite_stages` keeps it out, the manager's New
  preset offers "(not set)".
- **process_roll:** with a model, stage B2 adds `orientation_nn` = {quarters,
  turn, p, conf, flag, model_ref} per frame (into the session JSON); a failed
  suggestion is {error} (the frame still succeeds); a named model that can't
  load fails the roll, and `main()` stops on it first.
- **Debug UI:** your marking > darktable's turn > the suggestion > none
  (`_auto_turn`); apply writes the screen. Unsure: orange thumbnail frame +
  "⟳? turn", status "CHECK ORIENTATION: model suggests X, unsure (NN%)", **O** =
  next one (Navigate menu). A GT session's approved turns survive a preset
  switch (`_gt_materialize` keeps them as your marking where the new suggestion
  differs).
- **Calibration kind `orientation_nn`** (trainer of the stage, manager number 5;
  `tests/orientation_nn_train.py`; configs `orientation_nn_cv`,
  `orientation_nn_evaluate`): train (+ cross-validate, fold models kept; + cv
  final fit), evaluate, refold (CLI). Verdict: ADOPT when strictly FEWER frames
  are wrong than the base preset's own model (none: every frame as exported;
  § / † / ‡ held-out baselines as the other trainers — the orientation GT digest
  hashes each frame's approved turn + picture). ~75 s on CPU for 12 rolls.
- **Retrain chain:** 6th step `orientation` (`orientation_config`, prefix
  `nn_orient`). The final name `chain_<tag>` moved to it (the inversion's step
  preset is `chain_<tag>_5_inversion`); a chain whose last step is the inversion
  still writes `chain_<tag>` (`reaches_end`: only independent stages follow),
  keeping the base's orientation model. A losing orientation step keeps the
  base's model.
- **Result** (session `2026-12-10_135750_orientation_nn_01`, base
  chain_10Dec2026, leave-one-roll-out on 12 rolls / 448 frames / 37 turned):
  **5 wrong** (never turning: 37), 1 newly wrong (2511-12-1 DSC_0028), 4 of 5
  misses flagged, 24 frames flagged. Misses: 1905-1 Dslr0099 / 0108 / 0109,
  2306-07-1 DSC_0018 (portraits), 2511-12-1 DSC_0028. Adopted as
  `presets/stages/orientation/nn_orient_10Dec2026` → preset
  **`chain_10Dec2026_orient`** (= chain_10Dec2026 + that stage). **Activated
  2026-12-10**: `presets/active.txt`, `default.json` and the 12 configs' base
  preset (revert: `chain_10Dec2026` in `active.txt`). Production check (rolls
  2406-07-1 + 1905-1, in-sample): every suggestion = the approved turn, params
  byte-identical with and without the model, +0.01–0.04 s a frame
  (`_PROG_W_ORIENT` 0.25 joins B2's progress weight when a model is named).
  **Retrained 2026-12-12** with the 13th roll (2112-2201-1):
  `nn_orient_12Dec2026` (session `2026-12-12_051619_orientation_nn_02`, 5 → 3
  wrong of 485 held out) in preset `chain_12Dec2026`, active since — see
  "Retrain chain 12Dec2026".
- **Experiment** (`tests/orientation_nn_experiment.py`,
  `orientation_nn_finetune.py`, both torch): never turn 37; small CNN from
  scratch 27; EfficientNet-B0 / RegNet / ResNet18 frozen 7–15; ConvNeXt-tiny or
  MobileNet-v3-large frozen 5; ConvNeXt fine-tuned 6. Pretrained features are
  necessary; the misses are the same portraits everywhere (the limit is the 37
  portrait examples). MobileNet over ConvNeXt: 11.9 vs 111 MB, 16 vs ~200 ms per
  view.
- **Limits:** a roll scanned upside down gets no 180° suggestion until such
  rolls are in the GT (the prior); portraits are the weak spot.
- **Tests:** `tests/test_orientation_nn.py`, `test_retrain_chain`
  (`test_orientation_step`), `test_staged_presets` / `test_calibration_runner`
  (a preset may leave the independent stage out),
  `test_add_gt_roll.test_debug_ui_orientation_suggestion` (the suggestion as
  the auto turn, darktable's turn winning, the unsure flag + O, turning to it
  = no marking, rejecting it = a marking, Save as new approving it).

## Known Bugs / TODOs

- [x] Orientation model — DONE 2026-12-10: see "NN orientation (spec 11)"
      (frozen MobileNet-v3-large via cv2.dnn + a logistic head; held out 5 wrong
      of 448 vs 37 never turning; `nn_orient_10Dec2026`). The experiment's record
      is in `specs/11_nn_orientation.md`.

- [x] TIFF fixtures repo weight — RESOLVED by decommitting:
      `fixtures/rolls/**/*.tif` is `.gitignore`d (was ~284MB at 1000px, ~1.2GB
      at 2000px) and regenerated locally from a darktable export
      (`fixtures/rolls/README.md`). (Per-roll layout since 2026-06-14, replacing
      the single `images_tif/` slot.)
- [x] Resolution independence (2026-06-13): export width is a free knob (Lua
      `EXPORT_MAX_SIDE`, the longest side, set to 2000); every size-dependent detection constant
      is a fraction of the frame dimension (`*_FRAC`, applied as
      `int(round(w * FRAC))`) — no reference resolution (REF_WIDTH/_px were
      dismantled per user); annotation crop/patch rects are stored normalized.
      Guarded by `tests/test_resolution_invariance.py` (2x-scaling + asserts no
      REF_WIDTH/_px leftover). The 2000px re-export tripped one real
      over-include (DSC_0037 right rebate at ~0.14 max-density), fixed by
      CROP_REBATE_MARGIN_D 0.12->0.13 (no over-trim regression on the 16 crop
      fixtures).
- [x] Patch detection rescue (first live-run feedback): wb_high bootstrap +
      gray-world chroma + luma-floored uniformity + per-channel density
      guard; print auto-tune for normal brightness / max speculars.
- [ ] Baseline still not generated — needs a user-approved debug-UI review
      first (`generate_baseline.py`, writes per-roll `baseline_session/<roll_id>/`).
- [x] Converge to the wb/print ground truth — SUPERSEDED 2026-12-05: the
      analytical inversion was removed; the direct NN (spec 09) learns the
      picture. The record:
      **Spec 04 (`specs/04_tune_algo_params_via_histograms.md`, 2026-06-14)
      reframed the loss: the ground truth is the rendered PICTURE (its
      HISTOGRAM), not the (non-unique, exposure↔wb↔black↔gamma-interdependent)
      params.** New offline instrument `tests/calibrate_histogram_match.py` +
      `nega_model.histogram_distance` (per-channel EMD, decomposed into a luma /
      brightness term, a color / chroma-cast term, and **top-highlight percentile
      deltas hi999/hi9999 + a highlight-color term**) measure, per GT frame, the
      EMD between the algorithm's render and the GT-params render over the content
      crop. **The metric compares the FLOAT render at 14-bit bins (16384) with a
      denser sample** — pass 1 used 8-bit/64-bin which was BLIND to the highlight
      shoulder (user: "you lack resolution"). FINDING 1: the algorithm rendered
      too DARK (NOT too bright as the earlier param-based AI calibration concluded
      — the proxy trap); the lever is GAMMA → `PRINT_GAMMA` 6.1→5.0 (joint EMD
      minimum; cut median total EMD roll 2510-11-1 0.1005→0.0771, 2512-2601-1
      0.0659→0.0589). FINDING 2 (after the resolution upgrade): the **highlight
      ceiling** is the dominant top-end lever — pass 1's 8-bit metric had it look
      flat/optimal-at-0.99, but the tuner over-pushed P99.9 to 0.99 vs the GT's
      lower top. `PRINT_HI_CEIL` 0.99→**0.97** cut median |ΔP99.9| ~33%
      (0.0162→0.0108) and total EMD ~16% (0.0599→0.0505) over all 4 rolls, centred
      brightness (signed −0.029→−0.002). Both clip-safe (<0.3%). (The old note
      "`soft_clip` is NOT a lever — cancels between the two renders" was a BUG
      artifact: the GT render ignored the user's soft_clip edits until
      2026-11-29 — see "GT picture fixes" in the spec-07 section.) The
      residual is irreducible per-frame taste. Guarded by `check_histogram_match`
      (regression guard on total EMD + highlight |hi999| vs committed
      `histogram_baseline.json`). Rebuilt
      wb (region-cast + gentle neutralization) + print tune (clip-boundary
      brightness push). NOTE: the param gate (`check_ground_truth`)
      is a PROXY that can diverge from render quality — the clip-boundary tuner
      raised the param-gate count (~166→178) while HALVING the rendered-midtone
      error vs GT (0.088→0.050) and fixing the user's "snow/sky too dark"
      complaint. Optimize the RENDER (brightness + no clip), not the gate number.
      The residual is dominated by IRREDUCIBLE per-frame aesthetic taste, established
      empirically: rendering the GT params shows the user's outputs are NOT
      tonally invariant (median brightness 0.03–0.87 by design — mood is
      preserved), GT exposure⊥black are a -0.95 manifold the user picks a point
      on, and per-frame gamma (fog→4.55 soft, forest→7.8 punch) has ~0 corr with
      any contrast metric. Closing the residual would need SCENE UNDERSTANDING,
      not more pixel math — the local-VLM attempts (specs 03/06) failed and were
      removed 2026-11-29.
      Remaining derivable headroom is small (wb_low B channel, warm-frame
      wb_high R — both partly taste). The gate stays RED by design; do NOT relax
      `TOL_GT_*`.
      **CLIPPING IS A SEPARATE, HARDER CONSTRAINT THE PARAM GATE DOES NOT
      MEASURE.** A tuner can match the gate's black/exposure values yet blow out
      3-60% of pixels (a shadow-anchor attempt did, on normal scenes — the user
      reported it unusable on re-export). The production tuner pins highlights
      below clip as the binding rule and is verified 0/37 frames hard-clipping;
      ALWAYS re-check rendered hard-clip fraction (out>=0.999) when touching the
      print tune, not just the gate deltas.
- [x] Clip-fraction HARD gate added to run_quality_tests (`check_no_clipping`):
      renders each frame's production params and FAILs if hard-clip fraction
      (any channel >= CLIP_OUT_THR=0.999) exceeds CLIP_MAX_FRAC=1% — so the
      suite can't go green on a clipping tuner. Production tune passes 0/37.
- [x] (moot since 2026-12-05: the analytical wb is gone) Per-frame wb vs
      roll-wide wb: the user's manual practice is one synced
      wb per roll + per-frame black/soft_clip. Roll-median fallback exists;
      consider a full roll-consensus mode after more debug-UI feedback.
- [x] gamma: PRINT_GAMMA = **5.0 (spec 04, histogram-matched over all annotated
      rolls)**, was 6.1 (the GT *param* median). The picture, not the param, is
      ground truth — see the convergence TODO and the spec-04 line above.
      Per-frame GT gamma 4.55–7.8 is aesthetic intent, not derivable. soft_clip
      stays at 0.75. (The old WB_PRIOR_WEIGHT taste-prior blend was removed in the
      2026-06-13 wb rebuild; wb is now region-cast based.)
- [x] LLM scene tuning (spec 03) + AI critic (spec 06) — tried, did not work
      well with local VLMs, REMOVED 2026-11-29 (see "AI / LLM layer — removed").
- [ ] Live darktable re-verify after the bpp=32 switch: Debug mode, then
      InPlace KeepTemp, check darkroom result, Remove, re-run; confirm
      history doesn't grow on re-apply.
- [x] (moot since 2026-12-05: the analytical wb is gone) DSC_0002-class
      indoor frames: wb_low's region estimate can fall back to
      the roll-median (B-suppressing), which disagrees noticeably with the
      user's manual pick — the second-session shadow rect ((1.0, 0.748→) wb_low)
      worked. (The shadows PATCH was removed 2026-06-20 — wb_low is region-based
      / shadows-wheel-driven; this is now about the region estimate + roll-median
      fallback, not patch scoring.) Tuning direction from fixtures/annotations:
      user prefers stronger R in wb_high (DSC_0001: 1.72 vs applied 1.34) and
      milder B suppression in wb_low. Revisit region-wb scoring/fallback with the
      next annotation batch.
- [x] Float export confirmed live (8MB .tif, Dmin R 1.0367 unclipped) after
      a darktable restart; guards remain for regressions (Lua reads back
      format.bpp and warns; Python warns on 16-bit TIFF input and records
      source_16bit_tiff in the session).
- [x] Debug UI: while editing, show current roll's name in window header
      (2026-12-05: `_window_base_title` / `_roll_title` — review: the current
      roll; a GT session: `<roll> · <session>`; else `add_gt_roll.guess_roll_id`
      over source_paths.txt; smoke `roll_in_title`)
- [x] Debug UI: mouse wheel should work on param name as well (when the param is selected), not only when we move mouse down to slider control
      (2026-12-05: `ItemTable.on_row_wheel` → `_on_item_row_wheel`, same fine /
      Shift-coarse step as the slider — over the row AND the whole expanded
      section: name, value, reset button; smoke `row_wheel_steps_param`)
- [x] Calib UI: after saving new GT session from darktable, it doesn't appear in the dropdown in calib UI without restarting the calib program, need refresh button or monitor
      (2026-12-05: `NegaAdapter.gt_signature` polled while the tab is shown;
      the Refresh button stays; test_add_gt_roll)
- [x] Calib UI: selecting different sessions for GT doesnt change info below, but should write info on that session, e.g. which preset it used
      (2026-12-05: `run_calibration.gt_session_text` via `gt_session_info`)
- [x] Debug UI: ability to copy/paste params without crop
      (2026-12-05: it never copied the crop; the user wanted that SAID — menu
      "Copy look … (print + wb — no crop)" / "Paste look … (keeps its crop)",
      the copy/paste messages + Help name crop + film base as NOT copied;
      smoke `copy_paste_params` asserts the target's crop is untouched)
