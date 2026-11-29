# inversion_nn — the neural-network inversion

This kind **trains a model** instead of fitting constants. The model takes the
**analytical result** for each frame — the negadoctor params the normal pipeline
computes with a tuning preset (the *base preset*) — and adds **per-frame
corrections** so the rendered picture gets closer to your edits. "Closer" is the
same picture metric as the `inversion` kind: the histogram distance between the
corrected render and your edit's render, over your hand-drawn crop. Lower is better.

Every session scores the analytical base on the same frames too, so each report
reads "analytical X → this Y".

## The three methods

| method | what it does | use it to |
|---|---|---|
| **train** | trains a new model | get a model, and (with cross-validation) the honest verdict |
| **evaluate** | scores an existing model, no training | test your adopted model on a NEW roll; or, with `model` empty, score the analytical base alone |
| **oracle** | tunes each frame's corrections against that frame's own edit — peeks at the answer, so it is not a model | see the best result the corrections can reach at all |

### train — and its two toggles
- **cross-validate** (leave-one-roll-out): trains one model per roll *without*
  that roll and scores it on it. Gives the honest numbers on unseen rolls and the
  verdict: **ADOPT** = better than analytical on at least ¾ of the rolls, with no
  new frames over the clipping limit.
- **cv final fit**: after the folds, also trains one model on **all** rolls and
  writes it to the session's `model/` folder. That's the model you adopt.
- Without cross-validation the scores are **in-sample** — the model has seen
  those frames, and they look roughly twice as good as reality.

### evaluate
- `model` = a name in `presets/` (e.g. `29Nov2026`), a model folder, or a
  calibration session folder.
- **Most valuable use:** when you annotate a new roll, evaluate your adopted model
  on that roll alone. The model never saw it, so this is a true test of the model
  darktable actually runs.
- On rolls the model was trained on, the numbers are flattering (in-sample).
- Runs on the model's own frozen copy of its base preset, unless you set
  `base_preset`.

### oracle
- Not usable as a model; a measuring stick.
- **The floor:** how close the correction knobs (within their ranges) can get to
  your edits at all.
- **The room left:** the gap between a trained model and the oracle is the part
  of your choices the model can't yet predict from the image. More rolls or better
  features can only win inside that gap.
- **A diagnostic:** a roll that's bad even on the oracle uses a look the
  corrections can't express — widen the ranges in the params table, or accept it.
  Training won't fix it.

## How the numbers line up (4 rolls, 2026-11-29)

Median distance to your edits; lower is better.

| | median | meaning |
|---|---|---|
| analytical (`default_better_crop_and_inversion`) | 0.0480 | the starting point |
| one global correction (`inversion_nn_global`) | ≈ 0.003 better | the same shift on every frame — what re-calibrating constants could do; a per-frame model must beat it |
| NN on rolls it never saw (`inversion_nn_cv`) | 0.0433 | **what to expect on a new roll** |
| NN on its own training rolls | ~half the error | in-sample — don't judge by this |
| oracle | 0.0056 | the best the corrections can reach |

Seed-to-seed noise is about ±0.0013 on the mean held-out change, so smaller
differences between two configs aren't meaningful.

## Bundled configs

| config | what |
|---|---|
| `inversion_nn_cv` | **the default recipe**: cross-validated verdict + the adoptable final model |
| `inversion_nn_cv_embedding` | the same + a frozen image encoder. It hurt at 4 rolls — re-test as rolls accrue, keep it only if its verdict beats `inversion_nn_cv` |
| `inversion_nn_global` | reference: one global correction, no per-frame inputs |
| `inversion_nn_oracle` | the floor (see above) |
| `inversion_nn_baseline` | evaluate with no model = the analytical base scored by this kind's metric |

## When you add a new annotated roll

1. **evaluate** your adopted model on the new roll alone → how it really does.
2. Re-run **`inversion_nn_cv`** on all rolls → a fresh verdict and a new model.
   Adopt it if it says ADOPT and beats the current one.
3. Now and then run the **oracle**. If the trained model closes in on it as rolls
   accumulate, the model is learning your taste.

## Adopting a model

Copy the session's `model/` folder to `auto_negadoctor/presets/<name>/`. It then
shows in the debug UI's preset dropdown as `nn: <name>`, under its base preset.
To make darktable use it, write `nn: <name>` in `presets/active.txt`.

The model folder holds a **frozen copy of its base preset** (`base_preset.json`),
taken at training. The model always runs on that copy, so editing or deleting the
parent preset later can't change or break it. If you recalibrate the parent,
retrain the model to build on the new values.

## The knobs that matter most

Hover any field for its description. The ones worth knowing:

- **shrink** — how much each frame may deviate from the shared global
  correction. Higher = safer, closer to one correction for all frames.
- **features** — what the model looks at. The compact default
  (`analytic,render,roll`) won; adding `density` made it memorize the training
  rolls.
- **embedding** — off by default (see above).
- **ensemble** / **agree_kappa** — several networks averaged; where they disagree
  the correction shrinks toward zero.
- **params table** — which params the model may correct and by how much at most
  (its range). The oracle shows whether the ranges are wide enough.

## Requirements

PyTorch: `uv sync --group nn` in the repo root (a plain `uv sync` removes it
again). A CUDA GPU is used when available (`device` = auto).
