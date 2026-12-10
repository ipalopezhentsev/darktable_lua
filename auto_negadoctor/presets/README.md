# Tuning presets

Everything the debug UI's preset dropdown offers lives here:

| on disk | in the dropdown | what it is |
|---|---|---|
| `<name>.json` | `<name>` | a **tuning preset** — picks one stage preset per pipeline stage (below) |
| `stages/<stage>/<name>.json` | — | a **stage preset** — ONE stage's constants + where they came from ([Staged presets](#staged-presets)) |
| `stages/film_base/<name>/` (folder) | — | an **NN film base model** a film_base stage preset selects ([NN film base stage](#nn-film-base-stage-stagesfilm_basename-folders)) |
| `stages/crop/<name>/` (folder) | — | an **NN crop model** a crop stage preset selects ([NN crop stage](#nn-crop-stage-stagescropname-folders)) |
| `stages/inversion/<name>/` (folder) | — | a **direct NN inversion model** an inversion stage preset selects ([Direct NN inversion stage](#direct-nn-inversion-stage-stagesinversionname-folders)) |
| `stages/orientation/<name>/` (folder) | — | an **NN orientation model** an orientation stage preset selects ([NN orientation stage](#nn-orientation-stage-stagesorientationname-folders)) |
| `backbones/<name>.onnx` | — | a frozen pretrained image network the orientation models share (named + SHA-256 in each model) |
| `active.txt` | — | which one **darktable** runs use ([Selecting a preset](#selecting-a-preset)) |

A **preset** is the values of the 12 tuning constants (all in the vignette
stage) plus five settings. The
settings say which NN model each of these stages uses: `FILM_BASE_NN_MODEL`
(film_base), `CROP_NN_MODEL` / `CROP_NN_MODEL_BW` (crop; the second is a mono
model for black & white rolls), `INVERSION_NN_MODEL` (inversion) and
`ORIENTATION_NN_MODEL` (orientation). The preset is split into five pipeline
**stages**. The first four each run on the output of the ones before them, and
they are calibrated in that order:

```
vignette  ->  film_base  ->  crop  ->  inversion      (+ orientation)
```

The fifth, **orientation** (2026-12-10), runs last but is **independent**: its
model only suggests each frame's upright turn and learns from the pictures you
approved, whatever made them. It has no upstream (never a warning), and a preset
may leave it out: it then shows as **"not set"** and suggests nothing (every
preset written before it loads that way).

The film_base, crop and inversion stages are NN-only. The analytical film-base
search and content crop were deleted on 2026-12-04, the analytical inversion on
2026-12-05. A preset whose film base, crop or inversion stage names no model
therefore can't analyse a roll, and the run stops with an error that says so.
A B&W roll also needs the inversion model's B&W prior. A film base you set by
hand in the debug UI (*Set global film base from this frame*) still works
without a model. The vignette stage is analytical: it has no NN counterpart.

Each stage of a preset is either the NAME of a stage preset or its values inline:

```jsonc
// presets/chain_10Dec2026.json
{ "vignette": "vignette_05Dec2026", "film_base": "nn_base_10Dec2026",
  "crop": "nn_crop_bw_10Dec2026", "inversion": "nn_direct_10Dec2026" }

// a stage inline instead (the classic layout; flat CONSTANT: value maps load too)
{ ..., "inversion": { "nn": { "INVERSION_NN_MODEL": "nn_direct_06Dec2026" } } }
```

(Presets written before 2026-11-30 were fully inline, with `film_base` under
`inversion`. They still load; recorded calibration sessions hold such copies.)

A preset holds the *values* of the tuning configuration. The *documentation*
(every field's rationale) lives in [`../tuning.py`](../tuning.py)'s `FIELDS`
schema, because JSON can't carry comments. The grouping (`GROUPS` in
`tuning.py`) is only for readability. On load the tree is flattened back to
the field set and validated: it must cover **exactly** the 17 fields, with
none missing, none unknown and each once. It is then parsed into the immutable
`Tuning` object that the analysis code reads through its `cfg` argument. A bare
**flat** `CONSTANT: value` map is also still accepted, so older presets keep
loading.

**Constants added later carry a default** (`_F(..., default=…)` in `tuning.py`).
A file written before such a constant existed still loads, with that default.
That covers any preset here and a recorded calibration session. Validation
doesn't fail, and the file is left untouched. So far:

| field | default | meaning of the default | added |
|---|---|---|---|
| `VIG_TAIL_JUMP_MAX` | 1.5 | | 2026-11-30 |
| `CROP_NN_MODEL` | `""` | no crop model | 2026-11-30 |
| `INVERSION_NN_MODEL` | `""` | no inversion model (before 2026-12-05: the analytical inversion) | 2026-11-30 |
| `FILM_BASE_NN_MODEL` | `""` | no film base model | 2026-12-01 |
| `CROP_NN_MODEL_BW` | `""` | no mono crop model | 2026-12-02 |
| `ORIENTATION_NN_MODEL` | `""` | no orientation suggestion | 2026-12-10 |

An unset model setting (`""`) is left out of its stage's value digest. Adding
one therefore never makes stages calibrated earlier warn about a "different"
upstream. A newly written or fitted preset spells all of them out.

**Constants removed later are dropped on load** (`tuning.RETIRED`). This is how
the 2026-12-04 and 2026-12-05 deletions kept old files loading. It covers the
analytical film base's `BASE_*` constants, `CLIP_FRAC_MAX` and
`HOLDER_LUMA_THR`, the analytical crop's `CROP_*` constants, and the analytical
inversion's (pickers, white balance, `PRINT_GAMMA` and the print tune, …).
Their values are simply ignored, so recorded sessions load unchanged. `BORDER_MAX_FRAC` moved from the crop stage to the vignette stage,
where its film-holder mask is used (`tuning.MOVED`); an old crop stage file that
still holds it loads too. The stage presets those constants lived in
(`stages/film_base/default`, `stages/crop/default`, `stages/crop/better_crop`,
`stages/inversion/default`, `stages/inversion/calib_on_two`,
`stages/inversion/calib_on_two_pca`) were kept as empty stubs for a day and
deleted on 2026-12-05 (git history has them). Old sessions name them only as
history.

Structural/format constants (XMP byte offsets, the lens/negadoctor blob
templates, `CLIP_SRGB_THR`, `RESULTS_FILENAME`) are **not** here. A different
value there means a corrupt sidecar, not a different look, so there is nothing
to tune. They stay as plain constants in `auto_negadoctor.py`.

## Selecting a preset

**For darktable runs, edit [`active.txt`](active.txt).** It holds one line,
written as the dropdown shows it. These presets ship:

- `chain_10Dec2026_orient`: the current entry (since 2026-12-10) = `chain_10Dec2026`
  + orientation `nn_orient_10Dec2026` (the NN orientation suggestion, see [NN
  orientation stage](#nn-orientation-stage-stagesorientationname-folders)). To go
  back to no suggestion, write `chain_10Dec2026` in `active.txt`.
- `chain_10Dec2026`: the entry before it (2026-12-10). The same FROM-SCRATCH
  retrain (`--adopt-all`) on your re-saved ground truth (all 12 rolls re-saved on
  `chain_09Dec2026` with many frames touched, 2026-12-09/10): vignette
  `vignette_05Dec2026` · film_base `nn_base_10Dec2026` · crop
  `nn_crop_bw_10Dec2026` (= the colour crop model `nn_crop_10Dec2026` + the mono
  crop model `nn_crop_bw_10Dec2026`) · inversion `nn_direct_10Dec2026` (its own,
  freshly fitted B&W prior). `chain_10Dec2026_2_film_base` / `_3_crop` /
  `_4_crop_bw` are its step presets. See auto_negadoctor/CLAUDE.md "Retrain chain
  10Dec2026".
- `chain_09Dec2026`: the previous entry (2026-12-09 → 2026-12-10). A FROM-SCRATCH
  retrain on all 12 ground-truth rolls (`--adopt-all`: every model trained anew
  from your ground truth, the B&W prior fitted fresh): vignette
  `vignette_05Dec2026` · film_base `nn_base_09Dec2026` · crop
  `nn_crop_bw_09Dec2026` (= the colour crop model `nn_crop_09Dec2026` + the mono
  crop model `nn_crop_bw_09Dec2026` for B&W rolls) · inversion
  `nn_direct_09Dec2026`. `chain_09Dec2026_2_film_base` / `_3_crop` /
  `_4_crop_bw` are the chain's step presets (each next step's base). Its
  predecessor `chain_08Dec2026b` (the same retrain with every lost step adopted
  by your decision) was deleted on 2026-12-09, together with its models.
- `chain_06Dec2026`: the previous entry (2026-12-07 → 2026-12-09). It comes from the
  retrain chain for the new ground-truth rolls 2404-06-1 + 2406-07-1 (colour,
  Sigma 50 mm scans): vignette `vignette_05Dec2026` · film_base
  `nn_base_05Dec2026` · crop `nn_crop_bw_06Dec2026` (= the colour crop model
  `nn_crop_05Dec2026b` + the new mono crop model `nn_crop_bw_06Dec2026` for B&W
  rolls) · inversion `nn_direct_06Dec2026`. The film base and the colour crop
  retrains lost their verdicts, so those models stay. The inversion won 6/7
  colour rolls; its B&W prior is `nn_direct_05Dec2026b`'s, carried over because
  the refit lost (B&W rolls keep their look). `chain_06Dec2026_4_crop_bw` is the
  chain's intermediate step preset (the inversion session's base).
- `chain_05Dec2026b`: the entry before that (2026-12-06). It comes from the
  retrain chain for the new ground-truth rolls 1905-1 (B&W) and 2305-1 (colour,
  Kodak Vision 250D): vignette `vignette_05Dec2026` · film_base
  `nn_base_05Dec2026` · crop `nn_crop_05Dec2026b` (+ the mono crop model
  `nn_crop_bw_05Dec2026b` for B&W rolls) · inversion `nn_direct_05Dec2026b`. Its
  inversion model carries a B&W prior fitted on 4 B&W rolls. The colour crop and
  the inversion were adopted by your decision despite a lost verdict; each stage's
  `_meta.note` says why.
- `default`: the same stages as `chain_10Dec2026_orient` (since 2026-12-10; before,
  `chain_10Dec2026`'s, `chain_09Dec2026`'s, `chain_06Dec2026`'s, `chain_05Dec2026b`'s). Calibration and the tests start from it.

A retrain chain adds its own `chain_<tag>` preset (+ one per step).

The file is read fresh on every run, so the next darktable action uses it with
no darktable restart. Only darktable / command-line runs read it. The
calibration runner and the tests start from `default` (or `$NEGA_PRESET`, or a
session's own base preset), so a darktable-side choice never moves a
calibration baseline.

From the command line, by name (→ `presets/<name>.json`) or by explicit path:

```sh
python auto_negadoctor.py img.tif --preset punchy
python auto_negadoctor.py img.tif --preset /path/to/experiment.json
NEGA_PRESET=punchy python auto_negadoctor.py img.tif      # env var, same effect
```

Precedence: `--preset` > `$NEGA_PRESET` > `active.txt` > the bundled
`default`. (`--model` and `nn: <name>` entries — spec 07's models — were removed
on 2026-12-05; they now stop the run with a message.)

Presets deleted on 2026-12-04, together with the analytical film base and crop
they ran on:
- `default_calib_on_two`, `default_calib_on_two_pca`;
- `default_better_crop_and_inversion`;
- `default_nn_base_and_better_crop`;
- `default_nn_crop_and_inversion`, `default_nn_crop_and_nn_direct_inversion`.

Deleted on 2026-12-05 with the analytical inversion:
`default_nn_base_nn_crop_and_inversion`. `default` now uses the stages of
`chain_05Dec2026` (since 2026-12-06: `chain_05Dec2026b`; since 2026-12-07:
`chain_06Dec2026`; since 2026-12-09: `chain_09Dec2026`; since 2026-12-10:
`chain_10Dec2026`).

Deleted later on 2026-12-05 as superseded (you asked to keep only what the
newest models need; git history has them):
- presets `default_nn_base_nn_crop_and_nn_direct_inversion`,
  `default_nn_base_nn_crop_bw_mono_and_nn_direct_inversion`,
  `default_nn_base_nn_crop_bw_mono04Dec_and_nn_direct_inversion` and the 05Dec
  chain's step presets `chain_05Dec2026_1_vignette` / `_2_film_base` / `_3_crop`;
- stage presets + models `nn_base_01Dec2026`, `nn_crop_30Nov2026`,
  `nn_crop_01Dec2026`, `nn_crop_01Dec2026_bw_mono`, `nn_direct_30Nov2026`,
  `nn_direct_01Dec2026`, the stage preset `nn_crop_01Dec2026_bw_mono04Dec` (its
  model folder stays: `nn_crop_05Dec2026` names it for B&W rolls) and
  `stages/vignette/default`.

Deleted on 2026-12-06 as superseded by `chain_05Dec2026b`: preset
`chain_05Dec2026`, the chain's intermediate presets `chain_05Dec2026b_4_crop_bw` /
`_4_crops`, the stage file `nn_crop_bw_05Dec2026b.json` (its model folder
stays: `nn_crop_05Dec2026b` names it for B&W rolls), `nn_crop_05Dec2026` and
`nn_direct_05Dec2026` (stage + model) and the model folder
`nn_crop_01Dec2026_bw_mono04Dec/`.

Recorded sessions and ground-truth folders still name them as provenance. A
ground-truth folder renders from its own stored settings, so it opens and
renders as before. Re-running a deleted preset fails with a message: for example,
the debug UI's film-base re-analysis on a folder baked under one. Pick a current
preset there.

## Staged presets

`stages/<stage>/<name>.json` holds ONLY that stage's constants plus a `_meta`
block saying where they came from. A stage preset made from a calibration
session records the **upstream** stages it was calibrated on (name + a
fingerprint of their values):

```jsonc
// presets/stages/crop/nn_crop_05Dec2026b.json
{ "_meta": { "stage": "crop", "kind": "crop_nn",
             "session": "2026-12-05_212353_crop_nn_12",
             "upstream": { "vignette":  {"name": "vignette_05Dec2026", "digest": "3eb0b4…"},
                           "film_base": {"name": "nn_base_05Dec2026", "digest": "925baf…"} },
             … },
  "nn": { "CROP_NN_MODEL": "nn_crop_05Dec2026b", … } }
```

A preset can put a stage on DIFFERENT upstream values than it was calibrated
on. It then gets a **warning** in the calibration manager's Presets tab and in
the debug UI dropdown's tooltip. Example: *"crop 'nn_crop_05Dec2026b' was
calibrated on film_base 'nn_base_05Dec2026', but here film_base 'v2'"*.
Fingerprints compare values, so a renamed copy of the same values doesn't warn.
To clear the warning, re-calibrate the downstream stage on the new upstream.

(The four original presets were split this way on 2026-11-30; all of them
have been deleted since.)

## Calibrating stage by stage

1. **Pick the base preset** for a session (calibration manager: the *base preset*
   dropdown in the config editor; CLI `--base-preset NAME`; config
   `fit.base_preset`). Everything the session doesn't fit comes from it, in
   particular the stages BEFORE the one you calibrate. Default: `default`.
2. Run it. Besides `fitted_preset.json` (the full base + fit), the session writes
   **`fitted_stage.json`**: just the calibrated stage, with its provenance. A
   trainer (an NN stage kind) also writes its `model/` folder.
3. **Adopt** it: calibration manager → Results → *Adopt as stage preset…*. This
   saves it as `stages/<stage>/<name>.json`, copies an NN model folder next to
   it, and offers to create a preset: the base preset with that stage swapped
   in. You can also compose presets yourself in the **Presets** tab (*New
   preset…*: one stage preset per stage). Mismatches are flagged before you
   save.
4. Move on to the next stage with the new preset as its base.

To redo the whole NN chain after a ground-truth change, run the `retrain_chain`
pipeline: vignette check → film base → crop → B&W crop → direct inversion, each
on the result of the step before, then the (independent) orientation
(auto_negadoctor/CLAUDE.md "Adding a ground-truth roll"). A step that loses keeps the base preset's stage only while
that stage AND the model it names still sit on the upstream they were trained
on (each model records it as `upstream_digests`); otherwise the chain stops.

By hand: `cp tests/calibrations/<session>/fitted_stage.json
presets/stages/<stage>/<name>.json`, then reference `<name>` in a preset.
`fitted_params.json` stays the minimal record of *just what moved*.
`fitted_preset.json` is a complete runnable preset (`--preset <path>` to try it).

The analytical `film_base`, `crop` and `inversion` calibration kinds, and spec
07's `inversion_nn`, were deleted with their code. Their old configs and sessions stay listed in the manager as
"✕ … — retired" for the record, but can't be loaded or run.

## NN crop stage (`stages/crop/<name>/` folders)

The crop stage is a trained network ([specs/08](../specs/08_nn_crop.md)). A crop
stage preset's `CROP_NN_MODEL` names a model folder `stages/crop/<name>/`
(`model.json` + `weights.npz`). `CROP_NN_MODEL_BW` optionally names a second,
MONO model that black & white rolls use. Without one, a B&W roll can't be
cropped and fails.

```jsonc
// presets/stages/crop/nn_crop_05Dec2026b.json
{ "_meta": { "stage": "crop", "kind": "crop_nn", "session": "…_crop_nn_12", … },
  "nn": { "CROP_NN_MODEL":    "nn_crop_05Dec2026b",      // colour rolls
          "CROP_NN_MODEL_BW": "nn_crop_bw_05Dec2026b" } } // B&W rolls
```

A model folder needs no stage preset of its own: `nn_crop_bw_05Dec2026b/` has
none since 2026-12-06 (the retrain chain wrote one for its step; it was deleted
once both crop models went into `nn_crop_05Dec2026b`).

The model decides per roll, with its own guards (`crop_nn.decide_roll`):
- a small wide-rebate check;
- a roll-median guard against a too-deep trim;
- a roll-median fallback for a frame it can't place.

The roll fails when no model applies.

**Adopting**: calibration manager → Results → select a `crop_nn` session →
*Adopt as stage preset…*. This does three things:
- copies the session's `model/` folder to `stages/crop/<name>/`;
- writes `stages/crop/<name>.json` pointing at it;
- offers a preset: the base preset with that crop stage.

To do the same by hand, copy the folder, copy the session's `fitted_stage.json`
to `stages/crop/<name>.json` and set its model field to `<name>`.

Inference is numpy, so darktable runs need no torch. A model whose folder is
gone STOPS a darktable run with an error. A model records its feature version;
after a feature change it refuses to load, and you retrain it (calibration kind
`crop_nn`, config `crop_nn_cv_nn_base`, or `crop_nn_cv_nn_base_mono` for the
mono model).

## NN film base stage (`stages/film_base/<name>/` folders)

The roll's film base is chosen by a trained network
([specs/10](../specs/10_nn_film_base.md)). A film_base stage preset's
`FILM_BASE_NN_MODEL` names a model folder `stages/film_base/<name>/`
(`model.json` + `weights.npz`). The model picks the base COLOUR from all frames'
colours, with no rectangle search; a B&W roll goes through its B&W mode. Your
override (*Set global film base from this frame*) still wins. Adopting works
like the NN crop (Results → *Adopt as stage preset…* on a `film_base_nn`
session). Inference is numpy. A model that can't load STOPS a darktable run.

The debug UI opens a roll on the frame the film base was taken from. That frame
is marked ★ in the thumbnail strip, and the toolbar's **★ Film base** button (or
**G**, or Navigate → *Film-base frame*) jumps back to it from any other
frame.

The first model, `nn_base_01Dec2026` (2026-12-01; deleted 2026-12-05 as
superseded), was evaluated with 8 rolls held out: wrong rolls 1 → 0 (roll
2410-1: 0.198 → 0.009 D), median error 0.0045 → 0.0041 D. The current one,
`nn_base_05Dec2026`, was retrained by the 05Dec chain on the re-fitted vignette.
The crop and inversion models learned on the film base they were trained with,
so a preset combining them with another film base gets the upstream warning.

## Direct NN inversion stage (`stages/inversion/<name>/` folders)

The inversion stage is a trained network
([specs/09](../specs/09_nn_inversion_direct.md)) — since 2026-12-05 the only
inversion. Its `INVERSION_NN_MODEL` names a model folder
`stages/inversion/<name>/` (`model.json` + `weights.npz`). The model sets all 8
params per frame from the negative + film base + crop alone.

A B&W roll runs the model's B&W mode, which needs its B&W prior (`prior_bw` in
`model.json`); a model without one fails B&W rolls. A model that can't load
STOPS a darktable run. Adopting works exactly like the NN crop (Results →
*Adopt as stage preset…* on an `inversion_nn_direct` session). Inference is
numpy (no torch).

`nn_direct_10Dec2026` (in `chain_10Dec2026`, `chain_10Dec2026_orient` and `default`, with its own B&W
prior) is the current model (since 2026-12-10; `nn_direct_09Dec2026` stays for
`chain_09Dec2026`, `nn_direct_06Dec2026`, with the
B&W prior carried over from `nn_direct_05Dec2026b`, stays for `chain_06Dec2026`,
`nn_direct_05Dec2026b` for `chain_05Dec2026b`; `nn_direct_08Dec2026b` was
deleted on 2026-12-09; its predecessors `nn_direct_30Nov2026` /
`nn_direct_01Dec2026` were deleted on 2026-12-05, `nn_direct_05Dec2026` on
2026-12-06). A model learned on what its upstream stages
produce, so a preset combining it with another vignette / film base / crop gets
the upstream warning. In that case retrain it on that base
(`inversion_nn_direct_cv_nn_base`; the B&W prior alone:
`inversion_nn_direct_bw_prior`).

## NN orientation stage (`stages/orientation/<name>/` folders)

The orientation stage is a trained model ([specs/11](../specs/11_nn_orientation.md),
2026-12-10). Its `ORIENTATION_NN_MODEL` names a model folder
`stages/orientation/<name>/` (`model.json` + `weights.npz`). Per frame it
SUGGESTS the upright turn from the frame's small positive: a frozen ImageNet
MobileNet-v3 (`backbones/mobilenet_v3_large_imagenet1k_v2.onnx`, run by OpenCV —
no torch) gives image features, a logistic head scores the four turns, and a
prior learned from your rolls (most frames need no turn) weighs them.

Only a suggestion: in the debug UI your own turn wins, then a turn darktable
already shows, then the suggestion. Left untouched it is applied (and approved
in a ground-truth save), like every other automatic value. An unsure one is
flagged (orange thumbnail frame, ⟳?; **O** jumps to the next). The stage is
independent of the others, so it never gets an upstream warning and never needs
a retrain after them. A model that can't load STOPS a darktable run; a
preset without the stage suggests nothing.

`nn_orient_10Dec2026` (in `chain_10Dec2026_orient` and `default`) is the first
model: held out on the 12 ground-truth rolls, 5 of 448 frames wrong, against
37 when nothing is turned. Adopting works like the other models (Results →
*Adopt as stage preset…* on an `orientation_nn` session); the backbone file
stays in `backbones/`, and a model refuses to load when its SHA-256 differs.

## Retired: spec-07 NN models

Spec 07's corrective NN models (per-frame corrections on top of the analytical
inversion, `nn: <name>` in the dropdown, folders `presets/<name>/`) went with
the analytical inversion on 2026-12-05. The last one, `29Nov2026/`, was deleted
the same day. An `nn: <name>` line in `active.txt` (or `--model`) stops a run
with a message.

## Editing a preset by hand

It's plain JSON — change a value and run. The schema validation will reject a
typo'd or missing key on load and tell you which. For what each constant does
and its sane range, read `FIELDS` in `tuning.py` (the field docs) and the
per-kind ranges in `tests/calibration_registry.py`.

Mind that a stage preset can be shared: editing
`stages/vignette/vignette_05Dec2026.json` changes every preset that references
it. The Presets tab's *used by* column lists them. To change one preset only,
copy the stage preset under a new name first. The stages calibrated on the
edited one then get the upstream warning: retrain them.
