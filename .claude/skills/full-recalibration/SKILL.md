---
name: full-recalibration
description: Full recalibration (retrain) of auto_negadoctor's NN pipeline on the ground-truth rolls — vignette check, NN film base, colour + mono crop, direct inversion + B&W prior, orientation — via tests/retrain_chain.py, then verdict analysis, production check, activation and docs. Use when the user re-saved / edited GT rolls or added a new one and asks to "recalibrate", "retrain", "full retrain", "retrain from scratch", "retrain on the new roll".
---

# Full recalibration of auto_negadoctor

The chain is the calibration kind `retrain_chain` (`auto_negadoctor/tests/retrain_chain.py`).
Background: `auto_negadoctor/docs/adding_a_gt_roll.md`, and auto_negadoctor/CLAUDE.md
"Calibration sessions" (Retrain / Adopting / Adopt all), "Kept fold models + refold",
and the "Retrain chain <tag>" sections (one per past run: copy their shape).

House rules that apply throughout:
- Never `git commit` (the user commits). Never `python -` in any form: use `-c` or a script.
- Never delete anything under `tests/calibrations/` or `tests/fixtures/`. `tests/nn_cache/`
  is gitignored and rebuildable, but delete only files proven dead (step 1).
- Never re-save, convert or "fix" a GT session for the user: GT is what THEY approved.
- Prefix Python commands that print the chain's text with `PYTHONIOENCODING=utf-8`.
  Its help and plan contain `→`, which crashes under cp1252.

## 0. Pick the mode (ask if the request doesn't settle it)

| situation | mode | command flags |
|---|---|---|
| user re-saved all / many GT rolls, "full", "from scratch", "totally" | FROM SCRATCH | `--adopt-all` |
| new roll(s) added; "don't apply if worse" | VERDICT | (none) |
| only a new **B&W** roll | VERDICT, skip colour stages | `--start-at crop_bw` |

- `--adopt-all` adopts every retrained step, whatever its verdict. Verdicts are still
  computed and reported. It also forces a freshly fitted B&W prior (`bw_prior_always`).
- The base preset (default = `presets/active.txt`'s entry) supplies only the vignette
  and the yardstick for the verdicts. **Never call it a "starting point"**: every
  trainer starts from random init.
- B&W-only roll: the film base, colour crop and colour inversion never see B&W rolls.
  A byte-identical film-base retrain would get a new stage NAME, and that stops the
  chain at the crop.
- Never pass `--activate` with `--adopt-all`: activation is step 5.

## 1. Pre-flight

```
PYTHONIOENCODING=utf-8 uv run python .claude/skills/full-recalibration/preflight.py
```

It reports, read-only:
- **GT rolls:** each roll's newest session (saved / reviewed). A roll with one
  session is NEW: say so in the final report (which stages it reaches).
- **`check_gt_rolls` notes (`!`):** each one goes to the user.
  - Scanner-banding note ("approved with an older scanner-banding fix"): training
    renders the approved params on today's corrected pixels, so the effect is small.
    The proper fix is the user's: debug UI → Ground truth → Update scanner banding
    fix → Save as new.
  - Proceed when the note doesn't block training, and report it.
- **Reach:** approved `offset` / `soft_clip` / `D_max` / `gamma` outside the direct
  inversion's per-frame range (median ± `nn_direct.RANGES`; soft_clip is also clamped
  to ≥ 0.05). Those frames can't be reproduced exactly. Report them, but don't widen
  the ranges inside a recalibration: that changes the model, and it's the user's call.
- **Look moves since the active inversion model was trained:** per roll, the median
  change of the approved bias / exposure / gamma.
  - If some rolls are "LOOK MOVED" and others aren't, the pool holds two looks. The
    retrain will win on the moved rolls and lose on the others (16Dec2026).
  - Ask the user BEFORE training whether the unmoved rolls should get the same
    treatment. Otherwise report it with the verdict.
- **New film-scanner roll as film-base GT:** a scanner shows no film base (no
  holder, rebate or gap), so its approved "base" is a scene feature. Training the
  film base on it hurt other rolls in 16Dec2026 (2209-3 0.016 → 0.075 D). Flag it.
- **Environment:** torch + CUDA (`uv sync --group nn` if missing), free disk, nn_cache
  sizes, and DEAD cache files. Every dataset cache key hashes the roll's annotation
  files, so a cache file older than its roll's newest session can never be hit again.
  - Keep ≥ 15 GB free. A 14-roll chain writes ~6 GB of caches. A fair-verdict
    rebuild can add one more inversion set (~4 GB). The mono crop once grew the
    pagefile until C: was full.
  - Short on disk: rerun with `--delete-dead-caches` (deletes exactly the listed files).

Also check that nothing else is training:
`Get-CimInstance Win32_Process -Filter "Name='python.exe'"` (PowerShell).
An open calibration manager (`calibration_ui.py`) is fine, but its queue must be idle.

## 2. Run

```
cd <repo root>
PYTHONIOENCODING=utf-8 uv run python auto_negadoctor/tests/retrain_chain.py <flags> --dry-run
PYTHONIOENCODING=utf-8 uv run python auto_negadoctor/tests/retrain_chain.py <flags> --comment "<why>" < /dev/null 2>&1
```

- The dry run prints the base, the tag (default today's date, e.g. `16Dec2026`, +b/c…
  when taken) and every name it will write. Check them.
- Start the real run with the Bash tool's `run_in_background`. Don't poll: you're
  notified when it exits. Each step is its own recorded session
  (`tests/calibrations/<date>_<kind>_NN/`). The chain's own session
  `<date>_retrain_chain_NN/` (chain.log, report.md, results.json) is written at the end.
- **Watch step 1 (the vignette check, ~2 min).** If the output says "a roll's vignette
  is rejected — re-fitting the estimator", read the reason in that check session's
  `report.md` straight away.
  - A re-fit changes the vignette under every approved picture, whose `shown`
    records were seen through the old one.
  - Let it run only when the roll really can't be measured. Otherwise stop the chain
    (TaskStop) before the re-fit writes anything, and fix the cause.
  - Example: 16Dec2026 rejected the flat film scanner 2208-1 as "vignette
    negligible", which is production's correct no-correction case. Fixed in
    `run_calibration._vig_record`.
- If the usage limit might interrupt (the user may ask for a resume time), schedule a
  one-shot CronCreate check-in. The chain is a subprocess and keeps running without you.
- Wall time on 14 rolls (16Dec2026): vignette 1 min, film base 9 min, colour crop
  119 min, mono crop 117 min (5 B&W folds), inversion 23 min (dataset build
  included), orientation 3 min. Total ≈ 4.5 h. `--start-at crop` saves only ~10 min.
- **Stopped** (exit 2): the chain prints `start_at …, base preset …, tag …`. Fix the
  cause, then rerun with `--start-at <step> --base <that preset> --tag <same tag>`.
- **Killed** (crash, reboot): resume the same way, from the newest
  `presets/chain_<tag>_<n>_<step>.json` it wrote.
- A step that can't run for a real reason (e.g. OOM): diagnose it, don't loop retries.

## 3. Read the verdicts — diagnose before reporting

Read the chain's `report.md` / `results.json`, then each step session's `report.md`.
Baseline marks:
- **§**: the base model's kept fold model, scored on TODAY's GT. Fair; expect this
  after a full GT re-save.
- **†**: the base model's recorded held-out result. Fair only while the roll's GT is
  unchanged.
- **‡**: live, in-sample. Unfair: the new model will look like it lost.

For each lost or odd step, look for the cause before calling it a loss:
- one bad frame (an end-of-strip gap, a frame the GT approach can't express);
- a borderline roll (e.g. the film base max rule at 0.02 D);
- a stale baseline;
- seed noise: crop ±0.002 per roll, so a tie on unchanged data is no signal;
- ‡ baselines: offer method `refold` on the base model's session.

Tools that settled the 16Dec2026 losses:
- **Kept fold models.** A CV session's `folds/<roll>/` was trained WITHOUT that roll.
  - Score other rolls with it to see what that roll's presence did. A scratch script
    can call the trainer's own `score_roll` on the cached datasets.
  - Compare it with the old model's weights: bit-identical means nothing but that
    roll changed.
  - Example: the film base's fold without 2208-1 was bit-identical to
    `nn_base_10Dec2026`.
- **Split the total by roll:** one new roll often carries the whole loss. The colour
  crop's +0.114 was +0.092 from 2208-1, and the other 8 rolls tied.
- **Look-move table (pre-flight):** inversion wins and losses lined up with the moved
  and unmoved rolls.

When a single roll causes a loss, offer an alternative chain without that roll in
that stage (e.g. `--start-at crop --base <active> --tag <tag>b` when the film base
without it equals the active one). Run it after the main chain, not in parallel:
there's one GPU and RAM is tight.

Then check:
- the final inversion model's `model.json` has a `prior_bw` (production refuses B&W
  rolls without one);
- the final preset loads with no upstream warnings: the chain prints `WARNING:` lines
  if it doesn't.

Report per step:
- the verdict and the totals, old → new;
- per-roll numbers for every changed or new roll;
- wall time;
- your diagnosis of every loss.

## 4. Production check of the final preset

On TEMP COPIES only. Production writes next to the TIFFs, and the fixtures must not
change. Take one colour roll, one B&W roll, plus a scanner roll if one exists:

1. Copy the roll's `*.tif`, `exif_params.txt` and `source_paths.txt` into a fresh
   scratchpad folder.
2. Run `uv run python auto_negadoctor/auto_negadoctor.py --preset chain_<tag> <copied tifs…>`.
3. Expect N/N frames in `negadoctor_results.txt` and no errors.
4. A B&W roll must invert through the B&W prior.

## 5. Activation — only what's better, else ask

Activate yourself only when every step won or tied on fair (§/†) baselines. That's the
user's rule: "apply what's better; report and ask when worse". Otherwise present the
numbers and ask. Activating means changing three places:

1. `auto_negadoctor/presets/active.txt`: the entry line, plus a line in its comment list
   saying what the preset is.
2. `auto_negadoctor/presets/default.json`: the final preset's stage mapping (copy it
   from `presets/chain_<tag>.json`).
3. `auto_negadoctor/tests/calibrations/configs/*.json`:
   - every `"base_preset": "<old active>"` becomes the new name;
   - if the inversion was adopted, `inversion_nn_direct_bw_prior.json`'s `"model"`
     becomes the new `nn_direct_<tag>`.

Revert = the old name in `active.txt`. After activating, run the tests that go through
the default preset (`uv run python auto_negadoctor/tests/<name>.py`):
- `test_bw`, `test_film_base_nn`, `test_nn_direct`, `test_add_gt_roll`,
  `test_retrain_chain`, `test_crop_nn`, `test_orientation_nn`.

Don't delete old presets or models unless the user asks.

## 6. Docs + memory

- `auto_negadoctor/CLAUDE.md`:
  - a new `### Retrain chain <tag>` section after the last one. Shape: why it was run,
    the chain session, base, mode, per-step verdicts with numbers, timings, the final
    preset, activation or not, the revert;
  - the "Retraining after GT edits" line in "Slimmed to the newest models": the new
    base preset.
- Root `CLAUDE.md`: the active-preset history sentence in the first bullet
  ("since <date> `chain_<tag>` is …").
- Memory (`~/.claude/projects/…/memory/`): update the notes that name the active
  preset or the models (analytical-removal-plan, nn-film-base, nn-inversion-direct,
  nn-orientation) and their MEMORY.md lines. Add anything new learned about the procedure
  to THIS skill.
- Final message to the user: the verdict table, the diagnosis, what's activated (or the
  question), and the pre-flight notes they must act on.
