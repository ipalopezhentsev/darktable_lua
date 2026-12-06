# 09 — Direct NN inversion (params straight from the negative)

Status: implemented 2026-11-30, selected per preset by the inversion stage
(`INVERSION_NN_MODEL`). Additive at first ("" = the analytical inversion); since
2026-12-05 the ONLY inversion — the analytical one was deleted, and a preset
without a model fails the roll.

**Update 2026-12-05: superseded models + presets deleted.** `nn_direct_30Nov2026` and `nn_direct_01Dec2026` were deleted with every older preset (git history has them); the model in use is `nn_direct_05Dec2026` (preset `chain_05Dec2026`). The names below are the record. See auto_negadoctor/CLAUDE.md "Slimmed to the newest models". **Update 2026-12-06:** retrain chain 05Dec2026b replaced the model with `nn_direct_05Dec2026b` (preset `chain_05Dec2026b`): trained with the first Kodak Vision 250D roll 2305-1 among Kodak Gold 200 rolls, it lost 0/5 held out and was adopted by the user's decision; its B&W prior (4 rolls) won 3/4. `nn_direct_05Dec2026` was deleted. Why one Vision roll hurts the Gold rolls (and what a stock label does): auto_negadoctor/CLAUDE.md "Retrain chain 05Dec2026b".

## What the user asked for

> Now nn inversion learns adjustments to results found by analytical model. Can we
> add another kind of nn inversion that works directly on pipeline's result after
> vignetting, film base and crop? So it learns how to find dt per frame params
> based on negative and previous stages? So that it would be independent from
> analytic inversion model. [...] I hope to see the same [improvement as the
> direct NN crop] to inversion. You should use combined preset made of today's
> vignetting calibration, new film base finding, nn crop, and this new kind of nn
> inversion.

## Design

```
negative ─► vignette ─► film base (Dmin) ─► crop          (upstream stages, any preset)
                              │                │
                              ▼                ▼
          inputs: density above the base inside the crop (+ roll context)
                              │
                              ▼
             MLP ensemble ─► g ∈ [-1, 1]^14  (prior + bounded per-frame move)
                              │
                              ▼
     decision space ─► darktable's maths ─► the 8 params (wb_low, wb_high, D_max,
                                               offset, black, exposure, gamma, soft_clip)
          TRAINING ONLY: render ─► sRGB ─► histogram W1 ◄─ render(GT params)
```

Nothing of the analytical inversion is read: not its params, its measurements
(pickers, neutral patch, region wb, print tune) nor its constants. The analytical
inversion still runs in production — as the fallback (B&W rolls, a model error)
and so the session files can show it next to the model's result.

### Inputs (`nn_direct.frame_inputs`, shared by training and inference)

d = log10(Dmin / pixel) on a stride of 0.3% of the frame width inside the content
crop (resolution-independent; an exact 2x frame gives identical inputs — tested):
- per-channel density percentiles (1…99), channel-difference (cast) percentiles,
- five tonal bands by per-pixel mean density: each band's level + its colour,
- log Dmin; the roll context: the median density summary of the roll, this
  frame's deviation from it, its scan exposure relative to the base frame.

69 numbers, plus tone/wb ANCHORS (density percentiles, band means) and a fixed
evenly spaced 4096-pixel SAMPLE of the crop, which the decision space uses.

### The decision space

The network never outputs darktable's numbers directly — it outputs choices that
mean the same LOOK on any frame, and darktable's own maths turns them into params:
- **tone** — the pre-gamma print levels the frame's thin end and dense end should
  land on. `anchored` (default): the ends are the frame's per-channel density
  percentiles P1 / P99.5, combined with luma weights after the predicted wb /
  D_max / offset. darktable's forward model `print = exposure·(1 + black − T)` is
  then solved in closed form for black + exposure (exposure clamped first, so the
  dense end — what clips — is honoured). This is darktable's auto-picker idea with
  LEARNED targets. (`quantile` measures the ends exactly — the 99th / 0.5th
  percentile of the per-pixel luma-weighted transmission of the pixel sample —
  and `free` predicts black / exposure directly; both kept, both lost held-out.)
- **white balance** — darktable's own wb_low / wb_high picker formulas applied to
  the frame's thinnest (5–30%) / densest (90–99.5%) band give a gray-world
  estimate of the cast; the network sets how STRONGLY to apply it (0…1) and adds
  its own log-chroma.
- **D_max, offset, gamma, soft_clip** directly (log / additive).

Each output = PRIOR + range·tanh(network). The PRIOR is fitted in closed form on
the training frames' GT params: medians for the scalar choices; for the wb, a
least-squares fit of GT log-chroma = c + a·(gray-world chroma) (a clipped to
[0, 1]). It is the best SINGLE setting of the decision space for the user's
edits — what a zero network output reproduces (tested: a GT generated from a
setting is recovered exactly). The network's head bias is a free global move; the
per-frame deviation is weight-decayed and penalized (`shrink`), as in spec 07.

### Training / scoring

Exactly spec 07's machinery: the differentiable negadoctor + colorout render
(`nega_torch.py`), the sorted-W1 picture loss against the GT render of the same
sampled pixels (+ luma / colour / highlight / soft clip terms), fresh pixels
every step, random sub-crop views (inputs, anchors and pixel sample recomputed on
each view), AdamW, warm-up + cosine LR, EMA, a deep ensemble whose disagreement
pulls a frame back toward the prior. Scoring = the `inversion` kind's numpy metric
on the same pixels (14-bit histogram EMD over the user's hand-drawn crop; clip at
the print-tune stride). Predictions are made by the numpy runtime — production's
code path.

### Integration

- **Inversion stage field `INVERSION_NN_MODEL`** (tuning.py, inversion group `nn`;
  `str`, default "") names a model folder `presets/stages/inversion/<name>/`
  (`model.json` + `weights.npz`), a model / session path, or a session name.
- **`process_roll`**: after B1 it computes the roll context (density summaries of
  all frames); in B2, after the analytical print tune, the model's params replace
  `fr["params"]` (`params_analytical` keeps the analytical ones, `inversion_nn`
  the provenance — both written to the session files). B&W rolls and a model that
  can't load keep the analytical inversion (and say why); `main()` stops a
  darktable run whose preset names a model that can't load.
- **Inference is numpy** (`nn_direct.py`) — darktable runs need no torch.
- **Calibration kind `inversion_nn_direct`** — a TRAINER of the inversion stage
  (`trainer_stage`): methods `train` (+ cross-validate → ADOPT if better than the
  base preset's analytical inversion on ≥¾ held-out rolls with 0 new clipping
  frames; + cv final fit) and `evaluate` (torch-free). The runner writes
  `fitted_stage.json` (the base preset's inversion stage with INVERSION_NN_MODEL →
  the session); the manager's Adopt copies the model to
  `presets/stages/inversion/<name>/`. Manager number 4b. Files: `nn_direct.py`,
  `tests/nn_direct_dataset.py` (cache `tests/nn_cache/direct/`),
  `tests/nn_direct_net.py` (torch), `tests/nn_direct_train.py`. Guide:
  `docs/calibration_inversion_nn_direct.md`.
- **Review**: FITTED = the base preset with its inversion stage switched to the
  session's model.
- Guarded by `tests/test_nn_direct.py`.

## Results (2026-11-30, 4 rolls / 150 GT frames, base preset `default_nn_crop_and_inversion`)

All numbers: median histogram EMD (the `inversion` metric) vs the user's GT picture
over the hand-drawn crop; lower = closer. Held-out = leave-one-roll-out (each roll
scored by a model trained WITHOUT it). The comparison point is the CORRECTIVE NN
(spec 07, `inversion_nn`, same regime as the adopted `29Nov2026`) cross-validated
on the SAME base (NN crop), so all three columns see the same pixels and crops.

**Recorded session `tests/calibrations/2026-11-30_222600_inversion_nn_direct_01`**
(linear, anchored tone, gray-world wb, shrink 1, 60 epochs, 5 members; 3.9 min):

| held-out roll | analytical | prior only | corrective NN | **direct NN** |
|---|---|---|---|---|
| 2506-1 | 0.0304 | 0.0367 | 0.0293 | 0.0363 (+19%) |
| 2510-11-1 | 0.0511 | 0.0744 | 0.0446 | **0.0384** (−25%) |
| 2511-12-1 | 0.0490 | 0.0449 | 0.0406 | **0.0345** (−30%) |
| 2512-2601-1 | 0.0609 | 0.0776 | 0.0593 | **0.0516** (−15%) |
| all 150 | 0.0488 | 0.0511 | 0.0440 (−10%) | **0.0376 (−23%)** |

Verdict **ADOPT** (3/4 rolls, 0 clipping frames, mean held-out Δ −0.0077 vs the
corrective NN's −0.0044). Production == training: `process_roll` under the adopted
preset reproduces the trainer's predictions exactly (max param diff 0.0, 37/37
frames of 2512-2601-1). In-sample the final model scores 0.0293 — expect the
held-out numbers on a new roll.

**How the regime was chosen (single members unless noted; seed noise is LARGE —
one seed moved a roll 0.044 → 0.053, so only 5-member runs were compared for the
final choice; selection on the same 4 folds makes the held-out figure mildly
optimistic):**

| config | all 150 | mean Δ | rolls won |
|---|---|---|---|
| prior only (anchored / quantile) | 0.0511 / 0.0521 | — | — |
| hidden 32, anchored, 120 ep (1 / seed 1) | 0.0432 / 0.0464 | −0.0024 / +0.0003 | 3/4 |
| hidden 32, free tone | 0.0500 | +0.0032 | 3/4 |
| hidden 32, quantile, **5 members** | 0.0470 | +0.0000 | 3/4 |
| linear, quantile, 5 members (seed 0 / 1) | 0.0390 / 0.0414 | −0.0056 / −0.0054 | 3/4 |
| linear, quantile, 120 ep / shrink 0.5 / shrink 2 / kappa 0 | 0.0391 / 0.0400 / 0.0392 / 0.0395 | −0.0066 / −0.0062 / −0.0056 / −0.0059 | 3/4 |
| **linear, anchored, 5 members (seed 0 / 1)** | **0.0376 / 0.0388** | **−0.0077 / −0.0075** | 3/4 |
| linear, anchored, 120 ep (seed 0 / 1) | 0.0381 / 0.0389 | −0.0078 / −0.0072 | 3/4 |

Findings:
1. **A hidden layer overfits; a LINEAR map on top of the decision space
   generalizes.** With ~112 training frames per fold the 32-unit layer memorized
   the training rolls (fold 2506-1's held-out W1 rose 0.043 → 0.051 over training
   while the training loss fell). The decision space already carries the
   non-linear physics (darktable's inverse forward model, the gray-world
   estimates), so the network only has to learn a linear taste map.
2. **The ensemble's disagreement pull hurts when the prior is weak.** Spec 07
   pulls disagreeing members back to the analytical result (a good fallback); here
   it pulls to the prior (0.051 — worse than analytical), so 5 hidden-layer
   members did WORSE than 1. With the linear model the members agree and κ is
   irrelevant (κ 0 ≈ κ 1).
3. **`anchored` beats `quantile` tone** (−0.0077 vs −0.0056), although `quantile`
   measures the ends exactly: per-channel density percentiles are a steadier
   input than quantiles of a 4096-pixel sample under predicted colour settings.
4. **The gray-world wb anchors are barely used**: the fitted strengths are 0.04
   (shadows) / 0.11 (highlights) — the network's own chroma does the work.
5. **Its params land FURTHER from the user's numbers** (held-out median |Δgamma|
   0.45 vs 0.24 analytical, |Δexposure| 0.13 vs 0.10) while its PICTURE is
   closer — the params are non-unique (black / exposure / gamma / D_max trade off);
   the picture is the ground truth (spec 04).
6. **2506-1 stays the analytical inversion's roll.** It is the only roll on which
   the user broadly edited offset (21 frames) and D_max (22) — a style the other
   three rolls don't show, so a model trained without it can't anticipate it;
   even the prior from the other rolls is worse there (0.0367 vs 0.0304). The
   corrective NN keeps that roll because it starts from the analytical result.

## Production (2026-11-30)

Adopted through the manager's *Adopt as stage preset…* as
`presets/stages/inversion/nn_direct_30Nov2026` (its analytical constants =
`calib_on_two`, the fallback), composed into
`presets/default_nn_crop_and_nn_direct_inversion.json` = vignette `default` ·
film_base `default` (today's density-relative base search) · crop
`nn_crop_30Nov2026` · inversion `nn_direct_30Nov2026` — no upstream warnings —
and made darktable's default (`presets/active.txt`; was `nn: 29Nov2026`, the
corrective model rebased onto the NN crop, held-out 0.0440).

**As rolls accrue:** re-run `inversion_nn_direct_cv` — every roll is a new fold
and more data. A new roll with an unusual style (like 2506-1's offset / D_max
edits) is exactly what the model can't foresee; once it is annotated it becomes
training data. Re-test a hidden layer (`hidden 16`) when there are ~8 rolls.
