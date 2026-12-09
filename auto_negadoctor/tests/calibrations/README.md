# calibrations — recorded, reproducible tuning sessions (spec 05)

Every calibration is a **persisted folder** here, not a fleeting chat output. It
records what was tuned, against which rolls, with which fitting procedure, and
**how close** the result got to the user's hand annotations — so sessions are
comparable over time and we always know the convergence metric.

Run with [`../run_calibration.py`](../run_calibration.py). The ground-truth
annotations it fits to live unchanged in
[`../fixtures/rolls/<roll_id>/`](../fixtures/rolls/README.md).

## The four KINDS and their metrics (algorithm-independent)

Vignette, film base, crop and the inversion look are independent problems with
incomparable metrics, so each is a **separate kind** with its own session folder
and its own history index (`INDEX_<kind>.md`). They are never mixed in one table.
They are listed in pipeline order, which is also the tuning order: each stage
runs on the previous one's output.

| kind | metric (lower = closer) | hard constraint |
|------|-------------------------|-----------------|
| `vignette` | per roll: did `fit_vignette_profile` produce a **valid** fit? + its **residual**. objective = `(#rolls rejected)·1e6 + median residual`. | every selected roll must yield a non-rejected fit. |
| `film_base` | **retired 2026-12-04**: the analytical film-base search was deleted (`film_base_nn` replaces it). Its old configs and sessions stay as history; the manager lists them under "✕ film_base — retired" and won't load or run them. | — |
| `film_base_nn` | the `film_base` metric (worst-channel density error vs your approved base; right within `base_tol_d`) of a **trained NN film base** (spec 10) — the base COLOUR picked from every frame's colours, no rectangle search — next to the base preset's own film base (its adopted model; a base preset without one counts every roll wrong) on the same rolls. With `cross_validate` every roll is scored by a model trained WITHOUT it → an ADOPT / DON'T verdict. Uses every roll whose film base was reviewed, incl. the film-base-only ones. | — ; ADOPT needs no newly wrong roll and fewer wrong rolls (or as few with no larger error). |
| `crop` | **retired 2026-12-04**: the analytical content crop was deleted (`crop_nn` replaces it). Its old configs and sessions stay as history, listed under "✕ crop — retired". The crop metric lives on in `crop_nn`. | — |
| `crop_nn` | the crop metric — **over-trim + W·under-trim**, both the *fraction of frame area* of content cut away inside / of holder or rebate left in outside your hand-drawn rect, never pixels (W = `tolerances.containment_weight`, default 5) — of a **trained NN crop** (spec 08), next to the base preset's own crop (its adopted model; none = no crop) on the same frames. With `cross_validate` every frame is scored by a model trained WITHOUT its roll → an ADOPT / DON'T verdict. | — (soft containment via W); ADOPT needs a win on ≥¾ held-out rolls and in total. |
| `inversion` | **retired 2026-12-05**: the analytical inversion was deleted (`inversion_nn_direct` replaces it). Its metric lives on there; its old configs and sessions stay as history, listed under "✕ inversion — retired". | — |
| `inversion_nn` | **retired 2026-12-05** with the analytical inversion it corrected (spec 07). History only, listed under "✕ inversion_nn — retired". | — |
| `inversion_nn_direct` | median **histogram EMD** between the render of a **direct NN** (spec 09: params predicted from the negative + film base + crop alone) and your GT-param render over your hand-drawn crop — `nega_model.histogram_distance`, a pure *picture-vs-picture* comparison (luma/color/highlight), independent of how the params were derived. With `cross_validate` every frame is scored by a model trained WITHOUT its roll, next to the base preset's own direct model and the "prior only" single best setting on the same frames → an ADOPT / DON'T verdict. | rendered hard-clip fraction ≤ `tolerances.clip_max_frac`; ADOPT needs a win on ≥¾ held-out rolls and 0 new clipping frames. |

**Untouched = approved.** In a session saved with Ground truth → "Save as
ground-truth roll…" (`gt_session.json`), a frame you didn't edit counts as
correct as shown, for each kind the session says you reviewed:
- crop → the stored auto crop;
- look → the stored settings;
- film base → the session's base.

Every ground-truth roll is in this format since 2026-12-01 (the older ones were
converted with identical ground truth). A folder without the file keeps the
explicit-only meaning. See [`../fixtures/rolls/README.md`](../fixtures/rolls/README.md).

**Which rolls a kind uses.** All rolls live in `../fixtures/rolls/`. A kind uses
the rolls that are ground truth for what it needs (`run_calibration.discover_kind_rolls`;
the manager's roll list follows the kind):
- `film_base_nn`: rolls whose film base was reviewed — including the
  film-base-only rolls, whose crops and look aren't marked;
- `crop_nn`: rolls whose crops were reviewed;
- the inversion kinds: rolls whose look was reviewed;
- `vignette`: every roll.

`film_base_nn` is a TRAINER kind of the **film_base stage**: `<session>/model/`
(numpy weights) + a `fitted_stage.json` = the base preset's film_base stage with
`FILM_BASE_NN_MODEL` pointing at the session; Adopt copies the model to
`../../presets/stages/film_base/<name>/`. Methods `train` (+ cross-validate / cv
final fit) and `evaluate` (no torch). Configs `film_base_nn_cv`,
`film_base_nn_evaluate`. Guide: `auto_negadoctor/docs/calibration_film_base_nn.md`.
First session (2026-12-01, 8 rolls): wrong rolls 1 → 0 (2410-1: 0.198 → 0.009 D),
median error 0.0045 → 0.0041 D, ADOPT. Retrain `crop_nn` and `inversion_nn_direct`
after adopting it: they read the film base.

`crop_nn` is a TRAINER kind of the **crop stage**: it writes `<session>/model/`
(numpy weights — darktable needs no torch) and a `fitted_stage.json` = the base
preset's crop stage with `CROP_NN_MODEL` pointing at the session; the manager's
Results → *Adopt as stage preset…* copies the model to
`../../presets/stages/crop/<name>/` and points the stage at it. Methods `train`
(+ cross-validate / cv final fit) and `evaluate`. Configs `crop_nn_cv`,
`crop_nn_evaluate`. Guide: `auto_negadoctor/docs/calibration_crop_nn.md`.

`inversion_nn_direct` is the same kind of TRAINER for the **inversion stage**:
`<session>/model/` (numpy weights) + a `fitted_stage.json` = the base preset's
inversion stage with `INVERSION_NN_MODEL` pointing at the session; Adopt copies
the model to `../../presets/stages/inversion/<name>/`. Methods `train`
(+ cross-validate / cv final fit) and `evaluate` (no torch). Configs
`inversion_nn_direct_cv`, `inversion_nn_direct_cv_nn_base`,
`inversion_nn_direct_bw_prior`, `inversion_nn_direct_evaluate`. Guide:
`auto_negadoctor/docs/calibration_inversion_nn_direct.md`. First session
(2026-11-30): held-out 0.0488 → 0.0376, ADOPT.

`inversion_nn` (retired 2026-12-05 with the analytical inversion; the record
below is history) was a TRAINER kind: instead of fitted constants it wrote a trained
model to `<session>/model/` (adopt = copy it to `auto_negadoctor/presets/<name>/`).
Methods: `train` (+ the cross-validate / cv-final-fit toggles), `evaluate`,
`oracle` (per-frame direct optimization — the floor the correction ranges allow).
Its code and guide page were deleted 2026-12-05 (git history); the record is
`../../specs/07_nn_inversion.md`. Note (2026-11-29): the `inversion` GT picture now
includes the user's soft_clip edits and is scored over the hand-drawn crop, so
`inversion` sessions before that date are not directly comparable to later ones.

**Held-out baselines (2026-12-05).** The NN trainers' verdicts compare a
retrain, held out roll by roll, with the base preset's own stage — usually an
adopted model. On a roll that model was trained on, its live score is in-sample
(the B&W mono crop: 0.46 in-sample vs ~1.3 held out), which a held-out retrain
almost never beats. So there the baseline is the model's own held-out result for
the roll, recorded in the session it was trained in
(`../heldout_baseline.py`; the session is found by the model's weights file).
Reports mark those baselines † and list the live in-sample number beside them.
Rolls the model never saw are scored live. A crop record is used only for the
same frame count and containment weight; a film-base record only while the
roll's approved base is the same frame (else the live score is already
held out). A crop record from before the roll guard (2026-12-04) is re-scored
under it: the margins it cut come back from your crop + its signed edge
errors, and today's guard + wide-rebate exemption are re-applied
(`crop_nn_train._redecide`). The mono model's 2308-10-1: recorded 2.051 →
0.545 (its 7 dense-sky edges guarded); the colour records don't change.
**A recorded result is only valid while the roll's ground truth is
unchanged.** Retrain chain 05Dec2026 hit this: 2510-11-1's look was re-saved
after `nn_direct_01Dec2026` was trained. Its colour inversion verdict lost 1/4
against those stale numbers. The same training on the old upstream with today's
ground truth (`2026-12-05_025352_inversion_nn_direct_05`) scored the same as the
retrain. **Since 2026-12-05 this is checked**: every fold record carries
`gt_digest`, a digest of what that trainer reads from the roll's ground truth
(crop: your crops; direct inversion: your look edits, the stored settings they
render from, and your crops; film base: the approved base). A record whose
digest differs from the roll's ground truth today is not used: the live score
stays the baseline, and the report lists the roll under ‡. The models adopted
2026-12-05 had the digests backfilled into their `model.json`
(`heldout_gt_digests`). Older records carry none and are trusted, so for an
older base model that check can't help. When a verdict looks off and a roll's
GT changed since, re-run the base model's own training config on its own base
preset: that is today's honest baseline.

These compare the *rendered output / detected geometry / fitted envelope* against
the *annotation/data* — never the inversion math — so they stay valid as the
algorithm evolves (the whole point of spec 05).

#### Crop containment weight (`tolerances.containment_weight`)

The crop score is symmetric and area-based:

```
objective = total_overtrim_area + W · total_undertrim_area
```

`undertrim_area` is the mirror of `overtrim_area`: the fraction of frame area of
film **border the crop left in** (outside the user rect). Both are frame-area
fractions, so `W` is the literal exchange rate: *leaving 1 px² of border is W×
as bad as losing 1 px² of content.* `crop_nn` uses the same W twice: to score,
and to place each crop line (where the probability of being outside your crop
drops to 1/(1+W)). Default W = 5. The report/index headline shows
`undertrim … (W=…, viol N)`.

(The HARD containment rule — no W, `+1e6` per frame that leaves any border —
and the advice to sweep W down belonged to the retired analytical `crop` kind,
whose global constants had to fit every frame at once.)

### Tuning order: the pipeline order

Each stage runs on the output of the ones before it, so tune in pipeline order
and retrain everything AFTER a stage you changed:

1. **vignette** — the film base, the crop and the look are all measured on
   vignette-CORRECTED data (`load_frame(path, vignette)`).
2. **film_base_nn** — every frame is divided by the film base; the crop reads
   its rebate cues against it.
3. **crop_nn** (+ its mono model for B&W rolls) — the content crop defines the
   analysis area; every inversion picker (percentiles, wb, the print tune) and
   the direct NN's features run INSIDE it.
4. **inversion_nn_direct** — only meaningful once everything feeding it is right.

`retrain_chain` (below) runs steps 2–4 in order from one config.

### "Another roll fails to auto-find vignette" workflow

The vignette kind derives each roll's radial envelope from its **local TIFFs** at
runtime (`auto_negadoctor.vignette_envelope`, the accumulation half of
`estimate_vignette`) — no committed fixture, nothing to hand-produce. When a new
roll's estimator fails, just add the roll (its TIFFs) and re-run: the optimizer
searches `VIG_*` for constants that keep **all** rolls non-rejected, and the
report names exactly which roll still fails and by how much.

## Fitting algorithms (set in the config; all recorded)

| `fit.method` | hyperparameters | notes |
|---|---|---|
| `none` | — | evaluate the current constants once (no search). |
| `grid` | per-param `range` + `grid_step` | exhaustive Cartesian grid. |
| `coordinate_descent` | `epsilon`, `max_iters`, per-param `init_step`/`step_min`/`step_shrink` | cycle params, shrinking-step ± line search each; stop when a cycle improves < `epsilon` or `max_iters` cycles. |
| `random_search` | `n_trials`, `seed` | uniform samples in range; keep best. |
| `cmaes` | `sigma`, `popsize`, `max_iters`, `seed` | CMA-ES via the `cma` library — adapts a full covariance matrix, so it handles correlated/ill-conditioned objectives that trip up coordinate descent. Searches in range-normalized coords (one `sigma` fits all params); ~`popsize`×`max_iters` evals. |
| `spsa` | `a`, `c`, `alpha`, `gamma`, `A`, `max_iters`, `seed` | SPSA — stochastic gradient descent that estimates the gradient from just **2 evals per iteration regardless of param count** (a finite difference needs 2N), so it scales to many params. Noisy descent; the `a`/`c` gains must be tuned to the objective's scale. ~`2`×`max_iters` evals. |

### CMA-ES hyperparameters (`sigma` / `popsize` / `max_iters`)

CMA-ES runs in **generations**: each generation it samples `popsize` candidate
parameter sets from its current distribution, evaluates them, then uses the best
ones to update that distribution (mean, step size, covariance) for the next
generation. The search runs in coordinates where **each param is normalized to its
`[lo, hi]` range** (mapped to `[0, 1]`), which is what lets a single step size work
across params of wildly different scales.

- **`sigma`** — the **initial step size**: the standard deviation (in normalized
  `[0,1]` units) of the first generation's sampling spread around the start value.
  `sigma = 0.3` means the first candidates land ~±0.3 of each param's full range
  away from the start. It's only a *seed* — CMA-ES **adapts it automatically** each
  generation, shrinking it as it converges (watch the per-generation sigma in the
  report). Too small → stays near the start / converges prematurely; too large →
  early generations flail against the box bounds. `0.3` (~30% of the range) is
  Hansen's standard default. It's the rough analogue of coordinate descent's
  `init_step`, except CMA-ES adapts per-param scales *and* their correlations, not
  one shrinking scalar per axis.
- **`popsize`** (λ) — candidates evaluated **per generation**. More → each update is
  better-informed (more robust to noise & local minima) at the cost of more evals
  per step. The auto default is `4 + ⌊3·ln N⌋` (= 12 for crop's 18 params) — a sane
  floor; raise it for noisy/rugged objectives or if you have idle cores. **A whole
  generation's candidates are independent → they run in parallel across `--workers`**,
  so up to your worker count, extra `popsize` is nearly free in wall-clock.
- **`max_iters`** — number of **generations** (the stop cap). Generations are
  **sequential** (each needs the previous one's update), so this is pure serial time.
  Set it large enough that `sigma` decays to convergence before the cap: if sigma is
  still large at the last generation you stopped too early; if it flatlined near zero
  well before the end you could use fewer.

Total objective evaluations ≈ **`popsize × max_iters`** (e.g. 12 × 40 = 480). Key
asymmetry: `popsize` parallelizes, `max_iters` does not — so given spare cores,
spend budget on `popsize` rather than on more generations.

### SPSA hyperparameters (`a` / `c` / `alpha` / `gamma` / `A` / `max_iters`)

SPSA is **stochastic gradient descent** with a remarkably cheap gradient estimate:
each iteration it perturbs **all** params at once by a random ±`c_k` step (a
Rademacher ±1 vector), evaluates the **two** points `θ ± c_k·Δ`, and forms a
one-sample gradient `(y₊ − y₋)/(2·c_k·Δ)` — so it costs **2 evals per iteration no
matter how many params** (a finite-difference gradient would cost 2N). That makes it
scale to many params, but the descent is noisy and the gains must be tuned. Like
CMA-ES it runs in **range-normalized `[0,1]` coords** and clamps every evaluated
point into the box. It returns the **best point it ever evaluated** (the running
iterate `θ` is never evaluated and need not be the best).

The gains follow Spall's decaying schedules — `a_k = a/(k+1+A)^alpha`,
`c_k = c/(k+1)^gamma`:

- **`a`** — **step-size** gain numerator (in normalized coords). This is the lever
  you'll fight with: the step is `a_k · ĝ`, and `ĝ` has units of (objective change)
  per (param), so the right `a` depends on your **objective's magnitude**. Too small →
  crawls; too large → bounces off the box walls. Start by eyeballing the objective
  scale (the `--method none` baseline) and pick `a` so the early step moves a param a
  few % of its range; tune from there. (Default `0.05` assumes an O(1) objective.)
- **`c`** — **perturbation** gain numerator (normalized coords): how far the ± probe
  steps to measure the gradient. Want it large enough that `y₊ − y₋` rises above
  evaluation noise, small enough to stay local. Default `0.1` (~10% of range).
- **`alpha`** / **`gamma`** — the decay exponents for `a_k` / `c_k`. The theory
  defaults `alpha = 0.602`, `gamma = 0.101` are almost always what you want; leave
  them unless you know why.
- **`A`** — step-size **stability** constant: damps the first few (largest) steps so a
  bad early gradient can't fling the iterate. Default ≈ 10% of `max_iters`.
- **`max_iters`** — number of iterations (each = 2 evals + 1 update). Iterations are
  **sequential** (each needs the previous step), so this is serial time. SPSA usually
  needs *more* iterations than CMA-ES needs generations.

Total objective evaluations ≈ **`2 × max_iters`**. The two evals per iteration are
independent, so they run on `--workers` (capped at 2 — there are only two); the
serial cost is the iteration count. **Prefer CMA-ES for the small param counts here**
(crop's 18, etc.) — it auto-adapts and needs no scale tuning; reach for SPSA when the
fittable set is large or each eval is so costly that 2/iter is the only affordable
budget.

### `seed` (reproducibility) — and the CMA-ES `seed: 0` trap

`seed` fixes the RNG so a `random_search` / `cmaes` / `spsa` run is reproducible:
two runs with the same `seed` (and same objective) should give the **identical**
result. Two caveats:

- **⚠️ CMA-ES: never use `seed: 0` — it is NOT reproducible.** The `cma` library
  tests the seed with `if not opts['seed']:` and treats a falsy value (`0`, like
  unset/`'time'`) as "pick a fresh **time-derived** seed each run"
  (`evolution_strategy.py` ~L1100). So `seed: 0` silently re-randomizes every run —
  two CMA-ES sessions with `seed: 0` will **diverge** (a generation-N sample depends
  on the generation-(N−1) update, so any difference compounds). Use any **non-zero**
  seed (`1`, `42`, …) for a reproducible CMA-ES run. (`random_search` and `spsa` seed
  via Python's `random.Random` / numpy `default_rng`, which handle `0` correctly — the
  trap is CMA-ES-only.)
- CMA-ES also amplifies any non-bit-identical **objective** value: one flipped rank
  in a generation changes the covariance update and the whole trajectory. The crop
  metric bottoms out in integer crop edges and the analysis uses no `np.random`, so a
  non-zero seed is enough here; just be aware the seed is not the *only* thing that
  must be stable for byte-identical reruns.

[`../calibration_registry.py`](../calibration_registry.py) is the **complete
catalog** of every algorithm tuning constant, grouped by the kind (= metric) that
judges it: **crop** = the `detect_content_crop` knobs; **inversion** = everything
that shapes the picture — film base, density-range pickers, neutral-patch search,
**white balance** (the colors), print tune; **vignette** = the estimator. Tuple
constants (wb priors, the percentile bands) are exposed per element as `NAME[i]`;
integer constants are fit as integers.

**Overriding a hyperparameter for a one-off run** — you don't have to edit the
config JSON. Every method-level knob has a CLI flag that overrides the config:
`--method`, `--epsilon`, `--max-iters`, `--step-shrink`, `--init-step`,
`--step-min` (coordinate_descent), `--n-trials` (random_search), `--sigma`,
`--popsize` (cmaes), `--spsa-a`/`--spsa-c`/`--spsa-alpha`/`--spsa-gamma`/`--spsa-A`
(spsa), `--seed`/`--workers` (random_search + cmaes + spsa), plus
`--rolls`, `--pca`, and `--cross-validate`/`--cv-final-fit` (see
*Cross-validation* below). The effective values (CLI > config > optimizer default)
are echoed in the report's "method params" line and the index row. Only the
**per-param** ranges/grid_steps stay in the config, since they're per-constant.

`fit.params` selects what to fit. The shipped default configs use the literal
**`"params": "all"`** — fit EVERY constant in that kind's catalog. To narrow,
replace it with a `{name: {…}}` map (`{}` = catalog default range for that param;
override `range`/`grid_step`/steps to tighten it). The search starts from the
**live source value** of each constant.

Note that fitting "all" with a full-path kind (any inversion wb/picker param, any
vignette accumulation param) re-runs the whole pipeline per trial, so a broad
coordinate-descent run is long — run `--method none` first for an instant
baseline over all params, then narrow to the levers that move the metric.
`grid` over more than ~2-3 params explodes combinatorially (the runner warns).

**Parallelism.** Each trial builds its OWN immutable tuning config
(`auto_negadoctor.Tuning`, via `calibration_registry.to_tuning`) and passes it
into the analysis functions — nothing mutates shared module globals — so two
things can run multi-core, bit-identically to a serial loop:
- **prep** (one-time, before any trial): the heavy trial-invariant precompute —
  decode + `_crop_fields` / the fixed GT render — runs frame-PARALLEL per roll
  (`_map_frames_prep`), instead of the old serial per-frame loop that idled the
  cores after `process_roll`'s parallel stages.
- **per-frame** within a trial: every evaluator spreads its frames (crop detect /
  inversion render+EMD / vignette refold) across the analysis thread pool
  (≈4–5× on a 38-frame roll's crop loop). Helps ALL methods.
- **per-trial** for `random_search`, `cmaes` and `spsa`: independent trials
  (random_search: all points; cmaes: each generation's `popsize` candidates; spsa:
  the 2 ± probes per iteration) run in parallel threads (`--workers`, default = auto,
  capped at the analysis worker count — and at 2 for spsa, which only has two; `1` =
  serial). Objectives are recorded — and, for cmaes, told back to the optimizer — in
  fixed index order, so a parallel run is bit-identical to the serial one (same best,
  same curve). Each trial then runs its frames serially to avoid nested pools.

How much per-trial parallelism helps depends on the kind: render-heavy inversion
(numpy releases the GIL) scales well; crop's `_crop_decide` is partly pure-Python
(GIL-bound) and its frames are already parallel, so trial-parallelism adds little
there. `coordinate_descent` is a dependent chain (each step needs the previous),
so it gets the per-frame parallelism but not trial-level.

**Worker count.** The analysis thread pool (`auto_negadoctor._proc_workers`)
defaults to `min(cpu, 8)` — the measured memory-bandwidth knee for the float
buffers. On a machine with the bandwidth headroom, raise it with the
`NEGA_PROC_WORKERS=<n>` env var (covers prep decode, per-frame, vignette, and the
trial pool). Watch wall time: the per-frame work is partly bandwidth-bound, so
past the knee more workers can stall on RAM rather than speed up.

**Cost — fast vs full path** (the runner dispatches automatically):
- crop: always fast. The decode AND the heavy trial-invariant pixel math
  (`detect_content_crop`'s full-res log10 density extremes + line means,
  `_crop_fields`) are precomputed ONCE per frame in prep; each trial re-runs only
  the cheap `_crop_decide` (the line-flag thresholds + 1-D edge scans that read
  the fitted crop constants) — ~16× cheaper per eval than a full re-detect,
  bit-identical.
- inversion: fitting only print-tune constants (`PRINT_GAMMA`/`PRINT_HI_CEIL`/
  `PRINT_HI_PCT`/`PRINT_CLIP_BUDGET`/`PRINT_TUNE_ITERS`) re-tunes on cached frames
  (fast). Fitting any wb / picker / film-base / patch constant re-runs the WHOLE
  pipeline per trial — correct but much slower; prefer `grid` with few steps or a
  small `max_iters`, and run `--method none` first for a baseline.
- vignette: fitting only the profile-fit constants (`VIG_MIN_STRENGTH`/
  `VIG_PEAK_CENTER_FRAC`/`VIG_TAIL_CUT_REL`) captures each roll's radial envelope
  from the TIFFs ONCE, then re-runs only `fit_vignette_profile` per trial (fast).
  Fitting an accumulation constant (`VIG_BINS`, `VIG_DOWNSAMPLE_FRAC`, …) re-folds
  the envelope per trial — but the TIFF **decode** is trial-invariant, so each
  frame's luma/clip/border is decoded ONCE into an in-RAM cache
  (`vignette_frame_cache`) and every trial re-folds from memory with no disk
  reads (~40× cheaper per eval than re-decoding, bit-identical). Still heavier
  than the profile-only path (it re-bins all pixels), and the cache is
  memory-hungry (a float64 luma per frame), so cap frames if RAM is tight.

## Cross-validation (leave-one-roll-out) — `--cross-validate`

With only a handful of annotated rolls it is dangerously easy to fit constants
that score well **on the very rolls they were fitted on** but regress on the next
roll — overfitting. `--cross-validate` (LORO) measures whether a re-tune actually
generalizes, using only the rolls you have. It is a **mode** that wraps the
configured `--method` (the inner search), not a method itself — so it lives in the
shared runner and every feature/kind inherits it.

For each of the K rolls it:
1. fits the inner `--method` on the **other K−1 rolls** (the held-out roll never
   influences the fit), then
2. scores those fitted constants on the **held-out roll**, and the **current
   preset** (the live source values) on the same roll.

The mean held-out delta (candidate − baseline) over the K folds is the honest
"will this generalize?" number, reported as a **VERDICT**:

- **ADOPT** — the re-tune beats the current preset on rolls it never saw.
- **DO NOT ADOPT** — it loses on held-out rolls → it is overfitting the
  calibration rolls; keep the current preset.

It also reports **per-constant stability**: how far each fitted constant moves
depending on which roll is held out. A *small* spread = a universal constant (safe
to bake into the preset); a *large* spread = roll-specific taste that belongs in a
per-frame / scene layer, not the global preset.

**The final all-rolls fit is OPT-IN (`--cv-final-fit`), off by default.** The K
folds alone give the verdict + stability; you don't pay for the extra fit until
you want the adoptable constants. The folds are a *measurement* — each was
deliberately fitted on only K−1 rolls — so they are **not** what you ship. With
`--cv-final-fit`, after the folds the runner fits **once on all K rolls** (more
data → better values) and writes `fitted_preset.json` + `fitted_params.json`; the
stability table gains a `final (all rolls)` column. Adopt that preset **only if
the verdict is ADOPT**.

Needs **≥2 rolls** and a **search** `--method` (`none` has nothing to validate).
Cost: a LORO run is **K inner fits** (+1 more with `--cv-final-fit`), each re-preps
its rolls, so it is roughly K× a normal fit — narrow `fit.params` and/or use
`--downsample` (inversion) to keep it tractable. Sessions are written to a
`*_<kind>_cv_<NN>/` folder (see below) and appended to `INDEX_<kind>.md` with a
`loro(<inner method>)` method cell and a `held-out base->cand [VERDICT]` headline.

## `retrain_chain` — a PIPELINE kind

[`../retrain_chain.py`](../retrain_chain.py) is the kind `retrain_chain` (config
`configs/retrain_chain.json`; the manager shows it in a group of its own above
the stages, its parameters as dropdowns). It runs the NN pipeline's sessions in
order, each on the preset the step before produced:

1. a vignette check (`vignette_default`, method none — re-fit only when a roll
   is rejected);
2. `film_base_nn_cv`;
3. `crop_nn_cv_nn_base`;
4. `inversion_nn_direct_cv_nn_base`.

Each winning step is adopted (stage preset `<prefix>_<tag>` + preset
`chain_<tag>_<n>_<step>`, the last one `chain_<tag>`). The step sessions are
ordinary session folders here. The chain records one of its own,
`<date>_retrain_chain_NN/`: config.json (incl. what it resolved: base, tag, step
configs), results.json, report.md (one row per step: config, base, sessions,
verdict, action), chain.log; plus a row in `INDEX_retrain_chain.md`. Parameters
(`fit`): method run / plan, base_preset ("" = darktable's active preset), tag,
start_at / stop_after, activate (0/1), adopt_all (0/1: adopt every retrained step
even when its verdict loses, marked so in the report), `<step>_config`. (`chains/` holds the
summary of one earlier run, from before the chain recorded sessions.) Walkthrough:
[`../../docs/adding_a_gt_roll.md`](../../docs/adding_a_gt_roll.md).

## Session folder layout

```
calibrations/
    INDEX_crop.md  INDEX_inversion.md  INDEX_vignette.md   # per-kind leaderboards
    configs/{crop,inversion,vignette}_default.json         # copy + edit per session
    <YYYY-MM-DD_HHMMSS>_<kind>_<NN>/
        config.json        # INPUTS: kind, rolls, metric, git_commit, fit{...},
                           #   base_preset + base_stages (what it ran ON TOP OF —
                           #   fit.base_preset / --base-preset, default `default`)
        results.json       # OUTPUTS: wall_seconds (+ per-roll prep), trial_count,
                           #   objective init->final, trace (convergence: per-
                           #   method, the best-so-far curve, + cycles/
                           #   converged_early for coordinate_descent), fitted{},
                           #   aggregate, per_roll (with worst_frames), per_frame
        report.md          # human-readable: config echo, aggregate + per-roll
                           #   tables, worst-frames list
        fitted_params.json # RECORD-ONLY best constants — adopt by hand into
                           #   auto_negadoctor.py (git stays the source of truth)
        fitted_preset.json # complete DROP-IN preset = base preset + fitted{}
        fitted_stage.json  # (stage kinds + film_base_nn / crop_nn / inversion_nn_direct) ONLY the calibrated stage + _meta
                           #   provenance incl. the upstream stages it saw; adopt
                           #   = manager Results -> "Adopt as stage preset…", or
                           #   cp into ../../presets/stages/<kind>/<name>.json
                           #   (see ../../presets/README.md "Staged presets")
    <YYYY-MM-DD_HHMMSS>_<kind>_cv_<NN>/                    # a --cross-validate run
        config.json        # as above, with fit.cross_validate / fit.cv_final_fit
        results.json       # folds[], stability[], verdict, mean held-out base/cand,
                           #   and final{} (null unless --cv-final-fit)
        report.md          # VERDICT + per-fold + per-constant-stability tables
        fitted_params.json # } ONLY with --cv-final-fit (the all-rolls fit);
        fitted_preset.json # }   absent for a folds-only verdict run
```

`--review` does NOT write into the session folder — it builds a transient
debug-UI session in a temp dir and deletes it when you close the window, so the
session stays a clean record of inputs/outputs.

`config.json` records the algorithm version (`git_commit`) and the full fit
inputs; `results.json` records the metric (aggregate + per-roll + per-frame) and
the **wall time** (so calibration cost can be optimized later, spec-05 point 6).

## Which params mattered (main contributors / principal components)

Every session records, in `results.json` + `report.md`, **which params drove
convergence**:

- **Main contributors** (free, coordinate descent only): each accepted move is
  credited to the param it changed, so the report ranks params by the objective
  drop they produced (with % of total). Answers "which single knobs moved the
  metric."
- **Principal components** (opt-in, `--pca` or `fit.pca: true`): the
  eigen-decomposition of the metric's local curvature (finite-difference
  Hessian) at the optimum, in grid-step-normalized units. Each component is a
  DIRECTION in param space — the loadings expose **coupled** params (e.g.
  exposure↔wb↔black moving together), and the eigenvalue ranks how sharply the
  metric changes along it. This is the "principal axes of the loss" view, not
  just per-param. Cost is `1 + 2N + N(N−1)/2` extra evaluations (O(N²)), so use
  it on a **small param subset**, not `all` on the full path.

## Comparing history

Open `INDEX_<kind>.md`: one row per session with its objective, headline metric,
wall time and commit. The `method` column carries the **full method spec**, not
just the name — e.g. `coordinate_descent(epsilon=0.0010, max_iters=10, …)` — so
two rows are reproducible/comparable without opening each session. `report.md`
echoes the same effective hyperparameters under "method params" (including the
optimizer defaults applied when the config omits a knob). To see *where* a
session is weak, sort the per-frame table in its `report.md` (worst frames are
pre-listed). Two sessions of the same kind are directly comparable; different
kinds never share a table. Each row also carries a free-text **comment** column
(see below), so the *reason* a session was run sits beside its numbers.

## Session comment

Pass `--comment "why I ran this"` to annotate a session — it is stored in
`config.json` and shown in `report.md` (a `- comment:` line) and the
`INDEX_<kind>.md` table (a `comment` column). Handled by the shared
`common/calibration/runner.py`, so it works identically in auto_retouch. NOTE: the
comment column was added to the index header on 2026-06-23; INDEX files that
predate it keep their old (column-short) header — regenerate or ignore the cosmetic
mismatch.

## Usage

```sh
# check the vignette on every roll (no search) and record a session
uv run python auto_negadoctor/tests/run_calibration.py \
    --config auto_negadoctor/tests/calibrations/configs/vignette_default.json \
    --method none

# vignette fit (captures each roll's envelope from its TIFFs, then re-fits)
... --config .../vignette_default.json

# score the active preset's NN stages against the ground truth (no training)
... --config .../film_base_nn_evaluate.json
... --config .../crop_nn_evaluate.json
... --config .../inversion_nn_direct_evaluate.json

# retrain the whole NN chain on every ground-truth roll (plan first)
uv run python auto_negadoctor/tests/retrain_chain.py --dry-run
... --config .../retrain_chain.json

# review a vignette / trainer session in the debug UI:
#   key R cycles FITTED (this session) -> GT -> live (the dropdown's preset);
#   key N toggles the vignette correction on/off in the preview
... --review .../<session> [--review-roll <roll_id>]
```

(The analytical `film_base` / `crop` / `inversion` kinds' configs — including
the `inversion_default` / `*_downsample2` examples that stood here — were deleted
on 2026-12-05; their sessions stay as history.)

The runner **never edits the source** — adopt good fitted values by hand.
