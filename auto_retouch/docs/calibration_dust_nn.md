# NN dust dots — calibration kind `dust_nn`

A trained model decides which **stage-1 candidates** are dust dots. It is
**stacked on the rule cascade**: the cascade (shape / contrast / brightness /
texture / colour / votes / isolation gates and the RF post-filter) still runs,
and the model sees its verdict on every candidate — kept, or the gate that
dropped it — next to its own measurements of the candidate. So it starts from
what the cascade does and learns where your ground truth disagrees: dots the
cascade keeps that you marked false positives, dust it drops that you added.
Everything else stays as it is: threads and scratches, a dot that turns out to
be part of a thread, the brush size and the healing source. Spec:
`auto_retouch/specs/07_nn_dust_spec.md`.

(A model on its own measurements alone, without the cascade's verdict, was
tried first: held out on the June roll it scored 33x worse than the cascade at
its best threshold — that roll's ground truth IS the cascade's output, which no
other set of features reproduces exactly.)

## What it learns from

Every frame of every ground-truth roll (`tests/fixtures/rolls/`, saved from the
debug UI with **Ground truth → Save as ground-truth roll…** or **Save as new
ground-truth session…**). The roll's newest session counts, and each frame's
`shown` record — the brushes the screen showed — is the truth:

- a candidate under an approved **dot** brush is dust;
- one under an approved **thread** brush is left out (the thread stage heals it);
- every other candidate must stay (grain, highlights, detail).

Untouched = approved: a frame you didn't edit teaches the model to do what the
detector did there. The more frames you correct (false positives marked,
missed dust added), the more it has to learn beyond the cascade. Dust with no
stage-1 candidate at all (fainter than the detection threshold) can't be
learned by any setting here — keep adding it by hand.

## Methods

- **train** — fits the model. Tick **cross-validate** for the honest test:
  each roll (with only ONE roll: each of `frame_folds` interleaved frame
  groups) is detected by a model trained without it — production's own
  detector, so threads, brushes and sources are exactly darktable's — and the
  healed picture is scored against the approved one, next to the base
  preset's detection. **Verdict ADOPT** = a lower total score and no worse on at
  least ¾ of the held-out groups. Tick **cv final fit** to also train the
  model you can use (on all frames).
- **evaluate** — scores a saved model (`model` = a name under
  `presets/dust_nn/`, a model folder or a session) against the base preset.

The score is the calibration's healed-picture score (`retouch_gt.score_frame`):
dust LEFT where the approved brushes healed (W_MISS) plus detail LOST where the
candidate healed differently or alone (W_FP), in gray levels; lower is better.
The model's acceptance threshold is fitted with the same weights at the
candidate level, on predictions for training frames it didn't see
(`thr_folds`). Each candidate is priced by what healing it would change in
the score's terms (the structure peak over it less the structure around its
brush, less the score's 2-level tolerance): a brush on grain or flat sky is
nearly free, a left speck costs about what the score charges for it. Counted
alike, the 11 000 non-dust candidates a frame made every false dot look costly
and the cut landed so high that the model healed a third of the dust.

## Knobs

`arch` gbm (boosted trees, the default) or mlp; gbm: `trees`,
`learning_rate`, `leaves`, `min_leaf`, `l2`; mlp: `hidden`, `members`,
`weight_decay`, `iters`; `neg_frac` (share of the ~10 000 non-dust candidates
a frame used per fit), `frame_folds`, `thr_folds`, `seed`. Hover a knob in the
manager for its text.

## Using a model

A session writes `model/` + `fitted_preset.json` (= the base preset with
`DOT_NN_MODEL` naming the session). Keep the preset's gate values: the model
learned from the cascade's verdicts under them. Install it as a preset:

    uv run python auto_retouch/tests/dust_nn_train.py --adopt <session> --name <name>

(`<session>` = the session folder or its name.) That copies the model to
`auto_retouch/presets/dust_nn/<name>/` and writes
`auto_retouch/presets/<name>.json` (the session's values, `DOT_NN_MODEL` =
`<name>`); it refuses to overwrite either. Then pick `<name>` in the debug
UI's **Detect with:** dropdown (try it on a roll first), or set
`RETOUCH_PRESET=<name>` for darktable runs.

In the debug UI a model's dot shows its probability (`dust model p=…`); a dot
the cascade kept but the model dropped lists as rejected with reason `nn` and
the param `DOT_NN_MIN_P`; the cascade's other rejects keep their gate
reasons. `DOT_NN_MIN_P` > 0 overrides the model's threshold; the boost tool
relaxes the gates and divides the threshold by ×.

## Files

`auto_retouch/dust_nn.py` (candidates, features, numpy inference),
`tests/dust_nn_dataset.py` (features — the cascade's verdicts included —
cached in `tests/nn_cache/dust/`, safe to delete; any change to the base
preset, detect_dust.py, dust_nn.py or the RF model rebuilds them), `tests/dust_nn_train.py` (the trainer, also a CLI:
`uv run python auto_retouch/tests/dust_nn_train.py --method train --cv`),
`tests/test_dust_nn.py`. Configs `dust_nn_cv`, `dust_nn_evaluate`.
