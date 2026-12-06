# 07 — NN inversion mode (trained per-frame corrections)

Status: implemented 2026-11-29 (additive: the analytical mode stayed the
default). **RETIRED 2026-12-05** with the analytical inversion it corrected —
spec 09's direct NN inversion replaced both. The `inversion_nn` calibration kind
is retired (history only), `process_roll` no longer takes a model, and `nn:`
preset entries / `--model` stop a run with a message. Its code files and the
model `presets/29Nov2026/` were deleted the same day (git history has them);
`nega_torch.py` stays (the direct trainer renders through it). This document is
the record.

## What the user asked for

- Keep the ground truth exactly as it is (the hand-marked rolls), but add a second
  way to reach negadoctor params: a **neural network trained in PyTorch on the
  GPU** (minibatches, a multi-layer network) whose output may **change from frame
  to frame depending on the image**.
- The objective: the **histogram of the converted image must match the histogram
  of the user's marked edit**. The trainable render must follow negadoctor's math
  **and darktable's colour processing**, so the two histograms are comparable
  ("not apples vs oranges").
- Must not break the existing mode. Must live **inside the calibration framework**
  as another way to reach a model.
- Prefer modern training methods that generalize to unseen rolls over methods that
  overfit.

## Design

```
negative ─► analytical pipeline (base preset): vignette, crop, film base/Dmin,
            wb/picker measurements, print tune  ─► analytical params p0
                       │                                   │
                       ▼                                   ▼
            features (density, analytic, render, roll, [scene embedding])
                       │
                       ▼
                 MLP ensemble ─► tanh ─► bounded corrections s ∈ [-1,1]
                                                   │
                                p = apply_corrections(p0, s)   (s = 0 ⇒ p = p0)
                                                   │
           TRAINING ONLY:  render(p) ─► sRGB ─► histogram W1 ◄─ render(p_GT) ─► sRGB
```

### Differentiable render — `nega_torch.py`

A torch transcription of `nega_model.render_negadoctor` (itself verbatim from
darktable's `negadoctor.c`) followed by darktable's **colorout** (linear Rec2020
working profile → Rec2020→sRGB primaries → display-gamut clip → sRGB OETF) — the
same space the user evaluated, the debug UI displays and darktable exports.
- float64 matches numpy to 9e-16, float32 to 7e-7 (darktable itself is float32).
- Exact forward; the backward pass is NaN-free at every kink ("double where" for
  0^γ, the soft-clip exp, the OETF toe). Clamped colorout values pass a small
  `leak` of their gradient so blown highlights / out-of-gamut colours still steer
  training.
- Guarded by `tests/test_nega_torch.py` (equivalence, gradcheck, NaN-free kinks,
  and an "oracle" that recovers a target picture through the render).

### Loss — the picture metric, made trainable

1D Wasserstein-1 between equal-size samples = mean |sorted(a) − sorted(b)|. Both
renders come from the **same sampled negative pixels**, so this is exactly the
per-channel EMD the `inversion` calibration measures (cumulative-histogram L1 at
14-bit bins), without binning (verified to within 2 bin widths). Also: luma W1,
colour-cast term, |ΔP99.9| highlight term, an optional paired per-pixel term
(weight 0 by default — the histogram is the reported metric), and a smooth clip
hinge (sigmoid fraction ≥ 0.999 over the preset's clip budget).

### What the network predicts — corrections, not params from scratch

The analytical pipeline still does everything physical. The network outputs, per
frame, **bounded corrections** of the 8 params the user annotates (`nn_spec.py`
`PARAM_CATALOG`): wb_low / wb_high (zero-sum log-chroma, 2 DOF each, renormalized
like the wheels), D_max / exposure / gamma (log-ratio), offset / black / soft_clip
(additive). Correction = range end × tanh(output), so it can never leave its range;
the head is **zero-initialised**, so an untrained model == the analytical result
(byte-identical params_hex — tested). Dmin stays analytical: in negadoctor's
formula a per-channel Dmin change equals an offset·wb_low change, which the model
controls. Crop and vignette stay upstream (they decide which pixels / spatial
correction — not expressible as negadoctor params — and have their own GT).

Because the model sits on top of a preset whose measurement constants were
themselves calibrated, everything those constants do to the picture ends up in the
9 final params — so the model can reach whatever the constant calibration could,
per frame instead of one setting for all.

### Inputs (`nn_model.frame_features`, shared by training AND inference)

All resolution-independent, computed over the auto content crop:
- **density** — per-channel density-above-base histograms (24 bins) +
  percentiles + channel-difference (cast) percentiles + tail fractions
- **analytic** — the analytical params + measurement intermediates (picked
  percentiles, neutral patch found, wb fallbacks, B&W)
- **render** — statistics of the analytical PICTURE (luma percentiles, channel
  means, clip, shadow/highlight chroma)
- **roll** — roll-median density summary, this frame's deviation from it, scan
  exposure ratio vs the base frame
- **embedding (optional)** — a frozen torchvision ImageNet encoder (default
  ConvNeXt-T) on the analytical **positive** thumbnail, PCA-compressed (16) on
  the training rolls only. Never rendered from GT params (no answer leakage).
  It is a plain feature vector — no text, no labels, no judgement; the network
  learns what (if anything) it means for the user's edits, and leave-one-roll-out
  decides whether it stays.

Embedding sanity check (`nn_dataset.py --embedding-check`, 150 frames): mean
pairwise cosine positive 0.18 vs raw-negative 0.30; effective dimensions 37 vs 28;
nearest neighbour from the same roll 58% vs 66% — the raw negative partly
collapses toward "same film / same scan", the positive groups by scene (contact
sheet: street↔street, wheat↔wheat, autumn↔autumn, night↔night).

### Generalization (small data: ~150 frames / 4 rolls)

- **Leave-one-roll-out** validation; feature scaling, embedding PCA and the
  networks are refit per fold on the training rolls only. Verdict: ADOPT only if
  the NN beats the analytical result on ≥ ⌈¾·rolls⌉ held-out rolls with 0 new
  frames over the clip budget. The held-out curve printed during training is a
  diagnostic only — never used to pick anything.
- Zero-init + tanh-bounded corrections + a shrink penalty toward the analytical
  value: the network has to earn every departure.
- Label-consistent augmentation: the GT is PARAMS, so it can be rendered on any
  view — fresh random pixel samples every step, random sub-crop feature views,
  flipped / sub-cropped / exposure-jittered thumbnails.
- AdamW decoupled weight decay, dropout + input dropout, LayerNorm, warmup + cosine
  LR, gradient clipping, **EMA weight averaging**, and a **deep ensemble** whose
  disagreement shrinks the correction back toward the analytical value
  (`s·m²/(m²+κ·var)`).
- The real lever is more data: every annotated roll adds a fold; retraining is one
  queued job.

## Ground-truth fixes made along the way (affect the `inversion` kind too)

1. **soft_clip was missing from the GT picture.** The user edits it on 90/150
   frames (median 0.59 vs the 0.75 default) but `_load_ground_truth` /
   `gt_params_for_frame` ignored it, so every GT render used 0.75. (The old note
   "soft_clip is not a lever, it cancels between the two renders" was this bug.)
   Now part of `GT_PRINT_PARAMS`.
2. **The picture is scored over the user's hand-drawn crop** (`score_border`),
   not the auto crop: the auto crop kept a strip outside the user crop on 53/150
   frames (up to ~1% of an edge; the opaque holder inverts to near-white, exactly
   where the P99.9 and clip terms look). The algorithm still tunes inside its own
   auto border, exactly as in production; clip is measured over the same region.
Both change the `inversion` metric's numbers (old inversion sessions are not
directly comparable to new ones; no `histogram_baseline.json` was committed, so no
gate needed re-arming).

## Integration

- **Calibration kind `inversion_nn`** — a *trainer* kind in the shared runner
  (`CalibrationAdapter.trainers` / `trainer_methods` / `tolerance_fields` /
  `fittable`): methods `train` (with the cross-validate / cv-final-fit toggles),
  `evaluate` (a saved model — or the analytical base when no model is given),
  `oracle` (per-frame direct optimization: the floor reachable inside the ranges).
  The params table lists the 8 correctable params with their correction ranges;
  the method panel lists every training knob; tolerances = loss weights + clip
  budgets. Sessions are ordinary sessions (config/results/report/INDEX), scored by
  the **same numpy metric and pixels** as `inversion`, and the trained model is
  written to `<session>/model/`. A failed / interrupted run writes nothing.
  Bundled configs: `inversion_nn_cv`, `inversion_nn_cv_embedding`,
  `inversion_nn_oracle`, `inversion_nn_baseline`.
- **Review** (`--review <session>` / the manager's "Review in debug UI"): FITTED =
  the session model on its base preset, GT, live — exactly like `inversion`.
- **Production**: copy `<session>/model/` to `auto_negadoctor/presets/<name>/` —
  beside the `*.json` presets, since the dropdown offers a model as one more
  preset. It appears in the debug UI preset dropdown as `nn: <name>` (re-runs the
  analysis on the model's base preset + its corrections; apply-on-close etc.
  unchanged). darktable runs use it when `presets/active.txt` says `nn: <name>`
  (read on every run — no darktable restart). A model runs on its own FROZEN copy
  of the base preset (`<model>/base_preset.json`, written at training), so later
  edits/deletion of the parent preset can't change it (retrain to pick up new
  values). The entry sits under its parent preset as `nn: <name>  (base:
  <preset>)`, "as of training" once the parent moved on. CLI: `auto_negadoctor.py --model
  NAME` / `NEGA_MODEL`. `process_roll(model=…)`
  corrects in stage B2 right after the print tune (frames still stream), keeps
  `params_analytical` + `nn` provenance in the session files, and skips B&W rolls.
- **Dependencies**: optional uv group `nn` (torch 2.14.1+cu130, torchvision
  0.29.1). Everything else imports torch lazily; `nn_spec.py` is torch-free so the
  manager and the dropdown work without it.

## Results (2026-11-29, 4 rolls / 150 GT frames, base preset `default_better_crop_and_inversion`)

All numbers: median histogram EMD (the `inversion` metric) vs the user's GT picture
over the hand-drawn crop; lower = closer. "Held-out" = leave-one-roll-out (each roll
scored by a model trained WITHOUT it) — the honest estimate for a NEW roll.

**Oracle (no network; each frame's corrections fit to its OWN GT):** 0.0480 →
0.0056, 148/150 frames better, 0 clipping. The 8 corrections can reproduce the user's
pictures closely — the open question is only how much of it is PREDICTABLE.

**First CV (defaults then: all 160 features, hidden 128-64, 300 epochs):** wins
3/4 rolls but ~3% — and a one-fold curve showed classic OVERFITTING (train W1 0.035
→ 0.016 while held-out rose 0.046 → 0.052; the single net ended WORSE than analytical).

**Key diagnostic — a single GLOBAL correction (no inputs):** −0.0033 mean, 3/4 —
e.g. 2506-1 0.0347 → 0.0295, where the per-frame net had made it worse. So there is
a real, generalizable global component (the user's consistently softer soft_clip
etc.), drowned by per-frame overfitting. → Architecture change: the head BIAS is a
free global correction (no weight decay); the per-frame DEVIATION is weight-decayed
and penalized (`shrink`).

**Sweeps (1 member, mean held-out Δ over 4 rolls; selection by the 4-fold mean):**

| config | mean Δ | rolls won |
|---|---|---|
| global correction only | −0.0033 | 3/4 |
| per-frame, all 160 features, shrink 0.1 / 1 / 10 | +0.0001 / −0.0003 / −0.0019 | 2/4 |
| **per-frame, compact features (analytic+render+roll, 59 dims), hidden 32, shrink 1** | **−0.0045** | **4/4** |
| same, other seed | −0.0032 | 3/4 |
| compact, shrink 0.3 / 3 | −0.0051 / −0.0029 | 4/4 / 4/4 |
| compact, 150 epochs | −0.0040 | 4/4 |
| compact + image embedding (ConvNeXt-T, PCA 16) | **+0.0006** | **1/4** |

The 101 density-histogram dims were what the net memorized; the image embedding
HURT at this data size (16 more dims than 112 training frames support). Differences
within ±~0.0013 are seed noise, so a middle setting was adopted as the default
(shrink 0.5, 80 epochs, ensemble 5).

**Recorded session `tests/calibrations/2026-11-29_192151_inversion_nn_01`
(the default regime, 5-member ensemble, 5.3 min):**

| held-out roll | analytical | NN | |
|---|---|---|---|
| 2506-1 | 0.0347 | 0.0299 | −14% |
| 2510-11-1 | 0.0532 | 0.0457 | −14% |
| 2511-12-1 | 0.0457 | 0.0413 | −10% |
| 2512-2601-1 | 0.0592 | 0.0552 | −7% |
| all 150 | 0.0480 | 0.0433 | −10%, 79/150 frames better, 0 clipping |

Verdict **ADOPT** (4/4 rolls, 0 new clip frames). Caveats: (1) the regime was chosen
by looking at these same 4 folds, so the held-out figure is mildly optimistic;
(2) the improvement is in the MEDIAN — only ~half the frames individually improve,
i.e. it is a better central tendency, not a per-frame mind-reader; (3) the final
model fits its training rolls far better (2512-2601-1 in-sample 0.0274) than any
unseen roll — expect the held-out numbers on a new roll. Mean corrections applied
are modest (gamma ~3.4% log, exposure ~3.1%, soft_clip 0.05, wb_low 0.08 log).
Production == training verified: the debug UI's `nn:` path predicts the trainer's
params to 1.2e-7 on all 37 frames of a roll.

**What to do as rolls accrue:** re-queue `inversion_nn_cv` (and the `_embedding`
and `_global` references) — every roll is a new fold and more data for the
per-frame part; the embedding is the first thing worth re-testing.

## Also found + fixed: intermittent native crash (pre-existing)

OpenBLAS's internal thread pool, nested under the analysis' frame threads, crashed
the inversion-calibration prep in 2 of 3 runs (access violations / corrupted values)
on numpy 2.5.2 / scipy-openblas 0.3.34 / Python 3.14. `nega_model` now caps BLAS to
one thread process-wide (threadpoolctl): 5/5 + 4/4 clean runs, bit-identical
results. Not NN-specific — it protected every analysis path.
