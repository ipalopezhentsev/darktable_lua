"""Feature-agnostic calibration RUNNER: optimizers + recorded sessions.

This is the shared engine behind each feature's `tests/run_calibration.py`. It owns
everything that does NOT depend on what is being calibrated:

  - optimizers (`_grid` / `_coord` / `_random` / `_cmaes` / `_spsa`) + the live
    progress `_Tracker` + `principal_components` (curvature of the metric at the optimum)
  - `build_spec` (merge registry defaults with a config's per-param overrides)
  - the recorded-session lifecycle: `run_session` evaluates / fits / writes
    `config.json` + `results.json` + `report.md` + `fitted_params.json` +
    `fitted_preset.json` and appends a per-kind `INDEX_<kind>.md` row
  - the CLI (`run_main` / `load_config`)

The feature supplies a `CalibrationAdapter` with the only feature-specific pieces:
its `registry` + `schema`, its per-kind `evaluators` (the metric), roll discovery,
the parallel `map_frames`, and the small per-kind cosmetics (`worst_key`/`headline`).
This mirrors `common/debug_ui_base.py`: a shared base + thin feature hooks.

RECORD-ONLY: the runner never edits the feature's source. A session records its best
constants in `fitted_params.json` / `fitted_preset.json`; the user adopts by hand.
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import statistics
import tempfile
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np

BIG_PENALTY = 1e6   # per rejected / constraint-violating / clipping frame
GRID_POINTS_MAX = 2000   # grid traces record every point up to this many


def _sorted(d):
    """Param dict with keys in alphabetical order (for stable fitted_params.json)."""
    return {k: d[k] for k in sorted(d)}


# ---------------------------------------------------------------------------
# Feature adapter
# ---------------------------------------------------------------------------

class Choice:
    """A method parameter picked from a list — the calibration manager shows a
    dropdown (a plain type shows a text box). `options`: a list, or a zero-arg
    callable returning one (re-read whenever the panel is rebuilt); each item a
    value or a (value, label) pair. `blank`: when set, an extra first entry ""
    labelled with it (= unset: the parameter is left out of the config).
    `link="config"`: the values are config names (files in the manager's configs
    folder) — the manager adds an "Open ▸" button that loads the chosen one."""

    def __init__(self, options, blank=None, link=None):
        self._options = options
        self.blank = blank
        self.link = link

    def options(self):
        opts = self._options() if callable(self._options) else self._options
        out = [("", self.blank)] if self.blank is not None else []
        for o in opts:
            out.append(tuple(o) if isinstance(o, (tuple, list)) else (o, str(o)))
        return out

    def __repr__(self):
        return "choice"


class CalibrationAdapter:
    """The feature-specific surface the runner drives. Subclass it (like a debug-UI
    subclass of DebugUIBase) and set the attributes / override the hooks.

    Attributes (set in the subclass __init__):
      registry       common.calibration.registry.Registry
      schema         object with `.dump(cfg, path)` + `.Tuning` (the feature tuning module)
      calib_dir      pathlib.Path the sessions are written under
      evaluators     {kind: factory(rolls, tolerances, fit_params)->(evaluate, prep_secs)}
                     where evaluate(overrides)->{objective, per_frame, per_roll, aggregate}
      metric_name    {kind: human description of the metric}
      description    CLI description string (optional)

    TRAINER kinds (optional) — a kind that produces a trained MODEL instead of
    fitted constants (e.g. negadoctor's `inversion_nn`). It is not an
    optimizer-over-a-registry, so it bypasses `optimize`/`build_spec` and owns its
    whole fit; the runner still records a normal session (config/results/report/
    INDEX) so it lives in the same history and manager:
      trainers         {kind: fn(rolls, config, session_dir, log) -> results}
                       `results` = the usual {objective_initial, objective_final,
                       aggregate, per_roll, per_frame, trace, trial_count,
                       prep_seconds, prep_seconds_by_roll} plus optional
                       `report_md` (inserted into report.md) and `method_desc`.
                       The fn may write artifacts (e.g. model/) into session_dir.
      trainer_methods  {kind: {method: [(name, type, default), ...]}} — the methods
                       a trainer kind offers + their hyperparameters (the manager's
                       method combo + "method parameters" panel).
      tolerance_fields {kind: [(name, type), ...]} — free-form options shown in the
                       manager's tolerances panel (stored under fit.tolerances).
      trainer_stage    {kind: stage} — a trainer that produces a preset STAGE (e.g.
                       negadoctor's `crop_nn` trains a model the `crop` stage
                       selects): its session records the base preset + the
                       upstream stages like a stage kind does, and when the
                       trainer returns `stage_model_field` (the stage constant
                       naming its model) the runner writes fitted_stage.json =
                       the base preset's stage with that constant pointing at
                       the session (its _meta.model_dir / model_field tell the
                       manager's Adopt what to copy and rename).
    and override `fittable(kind)` to list what its params table offers.

    HELP (optional, any kind) — what the manager shows to explain a kind:
      docs  {kind: {"methods": {method: text},    shown under the method box
                    "knobs": {name: text},        method-parameter tooltips
                    "tolerances": {name: text},   tolerance tooltips
                    "toggles": {"cross_validate"|"cv_final_fit": text},
                    "guide": markdown}}           the kind's "Guide…" page
            Every key is optional; the manager has built-in text for the generic
            optimizer methods and toggles.

    PIPELINE kinds (optional) — a config whose kind runs a multi-session
    PIPELINE instead of one session (e.g. negadoctor's `retrain_chain`: one
    session per stage, each adopted before the next):
      pipelines        {kind: run(config) -> exit code}. Runs like any config
                       (`run_calibration.py --config …`, the manager's queue) and
                       records ONE session folder of its own (<date>_<kind>_NN:
                       config.json / results.json / report.md) beside the
                       sessions it ran, so it lists in the manager's Results.
                       fit.base_preset = the preset it starts from. Use
                       common/calibration/adopt.py to adopt like the manager.
      pipeline_methods {kind: {method: [(name, type, default), ...]}} — its
                       methods + parameters (a `Choice` type shows as a dropdown).
    Its help comes from docs[kind], its group header from stage_notes[kind]; the
    manager puts a pipeline kind in a group of its own, above the stages.

    `default_base_label(kind, method)` names what an empty fit.base_preset means
    for a kind (the manager's base-preset dropdown shows it).

    `retired_kinds` {kind: why} — kinds that no longer exist (their code was
    deleted). Their old configs / sessions list under a labelled group at the end
    of the manager's Configs and Results as history; they can't be edited or run.
    """
    registry = None
    schema = None
    calib_dir = None
    evaluators = {}
    # {kind: one-line description} — the manager groups configs / sessions /
    # stage presets under one header per kind, in kinds() order (= the feature's
    # processing pipeline order when it has one), labelled with this text.
    stage_notes = {}
    metric_name = {}
    description = "Recorded calibration sessions"
    trainers = {}
    trainer_methods = {}
    tolerance_fields = {}
    trainer_stage = {}
    docs = {}
    pipelines = {}
    pipeline_methods = {}
    retired_kinds = {}

    def kinds(self):
        """Every calibration kind: evaluator kinds, then trainer kinds, then
        pipeline kinds."""
        ks = list(self.evaluators) + [k for k in self.trainers
                                      if k not in self.evaluators]
        return ks + [k for k in self.pipelines if k not in ks]

    # -- ground truth (optional): the manager's "Ground truth" tab ------------
    def gt_rolls(self):
        """The ground-truth rolls the manager lists, or None when the feature has
        no ground-truth editor (then there is no tab):
        [{"id", "dir", "gt": "what it is ground truth for", "frames": n,
          "sessions": [{"name", "dir", "reviewed": text, "frames": n}] (sorted:
          the last one wins), "summary": text shown next to the list}]."""
        return None

    def gt_edit_argv(self, session_dir):
        """argv (after the python executable) that opens a ground-truth session
        folder in the feature's editor for in-place editing."""
        return None

    def gt_session_info(self, session_dir):
        """Text describing ONE ground-truth session folder (when it was saved,
        what it reviewed, the preset / models its frames were made with, what
        was edited), shown above the roll summary when that session is picked
        in the Ground truth tab. None = nothing to add."""
        return None

    def gt_signature(self):
        """A cheap, hashable fingerprint of the ground-truth folders (e.g. the
        directory mtimes) — the manager polls it while the Ground truth tab is
        shown and re-lists the rolls when it changes (a roll or session saved
        from darktable meanwhile). None = no monitoring (Refresh only)."""
        return None

    def default_base_label(self, kind, method=None):
        """What an empty fit.base_preset means for this kind (shown in the
        manager's base-preset dropdown): the preset the process loads."""
        return self.base_preset()

    def fittable(self, kind):
        """{name: spec} the kind's params table offers (registry by default)."""
        return self.registry.fittable(kind)

    # -- per-kind cosmetics ------------------------------------------------
    def worst_key(self, kind):
        """(sort_key, descending) for the report's 'worst frames' table."""
        raise NotImplementedError

    def headline(self, kind, agg):
        """One-line summary of an aggregate for the console + INDEX row."""
        raise NotImplementedError

    # -- data --------------------------------------------------------------
    def discover_rolls(self, roll_ids=None):
        """List the rolls/sessions a kind derives its ground truth from, optionally
        filtered to `roll_ids`. Each is a dict with at least an 'id' key (the
        evaluators define the rest)."""
        raise NotImplementedError

    def discover_rolls_for(self, kind, roll_ids=None):
        """The rolls ONE kind calibrates on (default: discover_rolls). Override
        when a kind has ground truth on rolls the others must not see (e.g. a
        roll whose film base you approved but whose crop / look isn't marked)."""
        return self.discover_rolls(roll_ids)

    # -- parallelism (override for multi-core; serial by default) ----------
    def proc_workers(self, n):
        return 1

    def map_frames(self, fn, items, workers, on_done=None):
        out = []
        for it in items:
            out.append(fn(it))
            if on_done:
                on_done()
        return out

    # -- review (optional) -------------------------------------------------
    def review(self, session_dir, roll_id=None):
        print("This feature does not support --review.")
        return None

    # -- staged presets (optional) -----------------------------------------
    def base_preset(self):
        """The tuning preset this process calibrates ON TOP OF (its values for
        every non-fitted constant — notably the UPSTREAM stages), or None if the
        feature doesn't say. A config's `fit.base_preset` must be applied by the
        feature BEFORE its analysis module is imported (each queued job is its own
        process), so run_session only checks that it took effect."""
        return None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _median(vals):
    return statistics.median(vals) if vals else float("nan")


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _dur(s):
    s = int(max(0, s))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def _proc_cb(label):
    """A progress callback that prints the analysis percent at 25% milestones."""
    state = {"mark": -1}

    def cb(done, total):
        if not total:
            return
        pct = 100.0 * done / total
        if pct >= state["mark"] + 25 or done >= total:
            state["mark"] = pct - (pct % 25)
            print(f"    [{label}] analysis {pct:3.0f}%", flush=True)
    return cb


# ---------------------------------------------------------------------------
# Optimizers. Each minimizes objective(overrides).
# ---------------------------------------------------------------------------

class _Tracker:
    """Wraps the objective to (1) log the best-so-far CURVE (one point each time the
    objective drops) and (2) print live progress: job % + ETA when the trial total
    is known (grid/random), else the eval count + the coordinate-descent context.
    Throttled to ~1s plus every improvement."""
    def __init__(self, fn, verbose=True):
        self.fn = fn
        self.n = 0
        self.best = None
        self.improvements = []     # [{trial, objective}] at each new best
        self.total = None
        self.ctx = ""
        self.verbose = verbose
        self.t0 = time.perf_counter()
        self.last = 0.0

    def __call__(self, x):
        return self.record(self.fn(x))

    def record(self, v):
        """Bookkeeping for a PRE-COMPUTED objective value (so parallel trials can
        evaluate concurrently, then feed results here in deterministic point order)."""
        self.n += 1
        improved = self.best is None or v < self.best - 1e-12
        if improved:
            self.best = v
            self.improvements.append({"trial": self.n, "objective": v})
        if self.verbose:
            now = time.perf_counter()
            if improved or now - self.last >= 1.0 or self.n == self.total:
                self.last = now
                el = now - self.t0
                if self.total:
                    eta = el / self.n * (self.total - self.n) if self.n else 0.0
                    head = (f"{100.0 * self.n / self.total:5.1f}% | eval "
                            f"{self.n}/{self.total} | ETA {_dur(eta)}")
                else:
                    head = f"eval {self.n} | {_dur(el)} elapsed"
                ctx = f" | {self.ctx}" if self.ctx else ""
                print(f"    [{head}]{ctx} obj={v:.6f} best={self.best:.6f}"
                      f"{'  *' if improved else ''}", flush=True)
        return v


def optimize(objective, spec, fit, proc_workers=None):
    """Return (best_overrides, best_objective, trial_count, trace). `trace` is a
    uniform convergence record. `proc_workers(n)->int` sets the auto worker count for
    parallel random_search (None = serial unless fit['workers'] is given)."""
    method = fit.get("method", "none")
    tr = _Tracker(objective, verbose=fit.get("verbose", True))
    print(f"Fitting: {_method_desc(fit)}, {len(spec)} param(s) "
          f"[{', '.join(sorted(list(spec)))}]", flush=True)
    if method == "none":
        x = {n: s["init"] for n, s in spec.items()}
        tr.total = 1
        tr(x)
        extra = {}
    elif method == "grid":
        x, extra = _grid(tr, spec)
    elif method == "coordinate_descent":
        x, extra = _coord(tr, spec, fit)
    elif method == "random_search":
        x, extra = _random(tr, spec, fit, proc_workers)
    elif method == "cmaes":
        x, extra = _cmaes(tr, spec, fit, proc_workers)
    elif method == "spsa":
        x, extra = _spsa(tr, spec, fit, proc_workers)
    else:
        raise ValueError(f"unknown fit method {method!r}")
    trace = {"method": method, "trials": tr.n, "best_objective": tr.best,
             "improvements": tr.improvements, **extra}
    return x, tr.best, tr.n, trace


def _grid(objective, spec):
    axes = {}
    for n, s in spec.items():
        lo, hi, step = s["range"][0], s["range"][1], s["grid_step"]
        vals, v = [], lo
        while v <= hi + 1e-12:
            vals.append(round(v, 10))
            v += step
        axes[n] = vals or [lo]
    names = list(axes)
    total = 1
    for n in names:
        total *= len(axes[n])
    if total > 5000:
        print(f"WARNING: grid over {len(names)} param(s) = {total} trials — "
              "exhaustive grid explodes combinatorially. Use coordinate_descent "
              "or random_search for more than ~2-3 params.")
    if hasattr(objective, "total"):
        objective.total = total
    best, bx = None, None
    points = []
    for combo in product(*(axes[n] for n in names)):
        x = dict(zip(names, combo))
        o = objective(x)
        points.append((x, o))
        if best is None or o < best:
            best, bx = o, x
    extra = {"grid_total": total}
    if total <= GRID_POINTS_MAX:   # every point, for the report's grid table
        extra["points"] = [{"params": x, "objective": o} for x, o in points]
    if len(names) == 1 and points:
        # ONE param: the best value is often a PLATEAU (e.g. a count-of-wrong-
        # rolls objective). Record the contiguous best run that holds the first
        # best as the param's optimal range, and pick within it:
        #  * both edges FOUND (the values just outside the run score worse): its
        #    MIDDLE — the most margin on both sides;
        #  * the run reaches an end of the search range: the margin on that side
        #    is unknown (the middle would just be the middle of the search
        #    bounds), so keep the current value if it is in the run — the data
        #    doesn't ask for a change — else the middle.
        # A strictly unique minimum is a run of one: continuous objectives are
        # unchanged.
        n = names[0]
        tie = 1e-12 * max(1.0, abs(best))
        i0 = next(i for i, (_, o) in enumerate(points) if o <= best + tie)
        i1 = i0
        while i1 + 1 < len(points) and points[i1 + 1][1] <= best + tie:
            i1 += 1
        lo, hi = points[i0][0][n], points[i1][0][n]
        open_lo, open_hi = i0 == 0, i1 == len(points) - 1
        init = spec[n].get("init")
        bx = points[(i0 + i1) // 2][0]
        if (open_lo or open_hi) and init is not None and lo <= init <= hi:
            bx = min((p[0] for p in points[i0:i1 + 1]),
                     key=lambda x: abs(x[n] - init))
        extra["optimal_range"] = {n: [lo, hi]}
        extra["optimal_range_open"] = {n: [open_lo, open_hi]}
    return bx, extra


def _step_levels(step, step_min, shrink):
    """How many distinct step sizes the shrinking line search walks for one param in
    one cycle (the param's fixed per-cycle 'grid')."""
    if step < step_min:
        return 0
    if not (0.0 < shrink < 1.0):
        return 1
    return int(math.floor(math.log(step_min / step) / math.log(shrink))) + 1


def _coord(objective, spec, fit):
    """Coordinate descent: per param a shrinking-step ± line search; repeat full
    cycles until a cycle improves by less than epsilon, or max_iters cycles."""
    eps = float(fit.get("epsilon", 1e-4))
    max_iters = int(fit.get("max_iters", 20))
    x = {n: s["init"] for n, s in spec.items()}
    best = objective(x)
    cycles, converged_early = [], False
    contrib = {n: {"improvement": 0.0, "moves": 0} for n in spec}
    verbose = getattr(objective, "verbose", False)
    nparams = len(spec)
    for cyc in range(max_iters):
        if verbose:
            print(f"  cycle {cyc + 1}/{max_iters} (best {best:.6f})", flush=True)
        before = best
        for pi, (n, s) in enumerate(spec.items(), 1):
            lo, hi = s["range"]
            span = hi - lo
            step = float(s.get("init_step", fit.get("init_step", span / 8.0)))
            step_min = float(s.get("step_min", fit.get("step_min", span / 256.0)))
            shrink = float(s.get("step_shrink", fit.get("step_shrink", 0.5)))
            nlev = _step_levels(step, step_min, shrink)
            level = 1
            while step >= step_min:
                moved = False
                for d in (step, -step):
                    cand = dict(x)
                    cand[n] = _clamp(x[n] + d, lo, hi)
                    if abs(cand[n] - x[n]) < 1e-12:
                        continue
                    if hasattr(objective, "ctx"):
                        objective.ctx = (f"cycle {cyc + 1}/{max_iters} "
                                         f"param {pi}/{nparams} step {level}/{nlev} "
                                         f"probe {'+' if d > 0 else '-'} "
                                         f"{n}={cand[n]:.6g}")
                    o = objective(cand)
                    if o < best - 1e-12:
                        contrib[n]["improvement"] += best - o
                        contrib[n]["moves"] += 1
                        best, x, moved = o, cand, True
                        break
                if not moved:
                    step *= shrink
                    level += 1
        cycles.append({"cycle": cyc + 1, "objective": best,
                       "improvement": before - best})
        if before - best < eps:
            converged_early = True
            break
    return x, {"cycles": cycles, "cycles_run": len(cycles),
               "converged_early": converged_early, "epsilon": eps,
               "contributions": _rank_contributions(contrib)}


# Set on a worker thread when TRIALS are already running in parallel (parallel
# random_search), so the per-frame loop runs serially and we don't oversubscribe.
_trial_local = threading.local()


def _random(objective, spec, fit, proc_workers=None):
    """Uniform random search. Trials are INDEPENDENT, so when workers>1 they run in
    parallel THREADS (each trial builds its own immutable cfg — no shared mutation).
    Points are sampled up front (seeded) and recorded in point order, so the parallel
    run is bit-identical to the serial one."""
    n_trials = int(fit.get("n_trials", 50))
    seed = int(fit.get("seed", 0))
    rng = random.Random(seed)
    points = [{n: rng.uniform(s["range"][0], s["range"][1])
               for n, s in spec.items()} for _ in range(n_trials)]
    workers = int(fit.get("workers", 0))
    if not workers and proc_workers is not None:
        workers = proc_workers(n_trials)
    workers = workers or 1
    if hasattr(objective, "total"):
        objective.total = n_trials
    verbose = getattr(objective, "verbose", True)

    if workers <= 1:
        best, bx = None, None
        for x in points:
            o = objective(x)
            if best is None or o < best:
                best, bx = o, x
        return bx, {"n_trials": n_trials, "seed": seed, "workers": 1}

    objs = [None] * n_trials

    def _worker(i):
        _trial_local.serial = True
        try:
            return i, objective.fn(points[i])
        finally:
            _trial_local.serial = False

    done, best_live, t0, last = 0, None, time.perf_counter(), 0.0
    ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="calib-trial")
    try:
        futs = [ex.submit(_worker, i) for i in range(n_trials)]
        for fut in as_completed(futs):
            i, v = fut.result()
            objs[i] = v
            done += 1
            if best_live is None or v < best_live:
                best_live = v
            if verbose:
                now = time.perf_counter()
                if now - last >= 1.0 or done == n_trials:
                    last = now
                    el = now - t0
                    eta = el / done * (n_trials - done) if done else 0.0
                    print(f"    [{100.0 * done / n_trials:5.1f}% | trial "
                          f"{done}/{n_trials} | {workers} workers | "
                          f"ETA {_dur(eta)}] best={best_live:.6f}", flush=True)
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)

    saved, objective.verbose = objective.verbose, False
    best, bx = None, None
    for x, o in zip(points, objs):
        objective.record(o)
        if best is None or o < best:
            best, bx = o, x
    objective.verbose = saved
    return bx, {"n_trials": n_trials, "seed": seed, "workers": workers}


def _cmaes(objective, spec, fit, proc_workers=None):
    """CMA-ES (Covariance Matrix Adaptation Evolution Strategy) via the `cma` library
    (Hansen's reference implementation). A derivative-free evolutionary optimizer that
    adapts a full covariance matrix, so unlike coordinate descent it handles
    correlated / ill-conditioned objectives.

    The search runs in coordinates NORMALIZED to each param's [lo, hi] range (so a
    single sigma is meaningful across params with wildly different scales); every
    candidate is CLAMPED into the [0, 1] box in `_denorm` before evaluation ("clip
    into box" boundary handling — done here rather than via cma's own `bounds` option,
    which is broken for 1-D problems and calibration often fits a single param). Each
    generation's `popsize` candidates are INDEPENDENT, so — like random_search — they
    evaluate in parallel THREADS, and objectives are recorded (and fed back to the
    optimizer) in fixed index order, making the run deterministic (seeded) regardless
    of which worker finishes first."""
    import cma

    names = list(spec)
    N = len(names)
    lo = np.array([spec[n]["range"][0] for n in names], dtype=float)
    hi = np.array([spec[n]["range"][1] for n in names], dtype=float)
    span = hi - lo
    span[span == 0] = 1.0   # avoid div-by-zero for a pinned param

    # start at the live source value, in normalized [0,1] coords
    x0 = list((np.array([spec[n]["init"] for n in names], dtype=float) - lo) / span)

    sigma0 = float(fit.get("sigma", 0.3))
    lam = int(fit.get("popsize", 0)) or None    # None => cma's default 4+floor(3*lnN)
    max_gens = int(fit.get("max_iters", 30))
    seed = int(fit.get("seed", 0))

    workers = int(fit.get("workers", 0))
    if not workers and proc_workers is not None:
        workers = proc_workers(lam or (4 + int(math.floor(3 * math.log(N)))))
    workers = workers or 1

    opts = {"seed": seed, "maxiter": max_gens,
            "verbose": -9}    # silence cma's own console output (bounds: see _denorm)
    if lam:
        opts["popsize"] = lam

    es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
    if hasattr(objective, "total"):
        objective.total = es.popsize * max_gens
    verbose = getattr(objective, "verbose", True)

    def _denorm(xn):
        """A normalized [0,1] point -> the feature's param-override dict."""
        return {names[j]: float(lo[j] + min(1.0, max(0.0, xn[j])) * span[j])
                for j in range(N)}

    def evaluate_pop(points):
        """Objective over the generation; parallel threads when workers>1, recorded in
        fixed index order so the run is bit-identical (seeded) to the serial one."""
        overrides = [_denorm(p) for p in points]
        if workers <= 1:
            return [objective(o) for o in overrides]
        objs = [None] * len(overrides)

        def _worker(i):
            _trial_local.serial = True
            try:
                return i, objective.fn(overrides[i])
            finally:
                _trial_local.serial = False

        ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="calib-cma")
        try:
            futs = [ex.submit(_worker, i) for i in range(len(overrides))]
            for fut in as_completed(futs):
                i, v = fut.result()
                objs[i] = v
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown(wait=True)
        for v in objs:
            objective.record(v)
        return objs

    gens_run, history = 0, []
    while not es.stop():
        points = es.ask()
        objs = evaluate_pop(points)
        es.tell(points, objs)
        gens_run += 1
        if verbose:
            print(f"  generation {gens_run}/{max_gens} "
                  f"(sigma {es.sigma:.4g}, popsize {es.popsize}, "
                  f"best {es.best.f:.6f})", flush=True)
        history.append({"gen": gens_run, "best_objective": float(es.best.f),
                        "sigma": float(es.sigma)})

    best_box = _denorm(es.best.x)
    return best_box, {"generations": gens_run, "popsize": es.popsize,
                      "sigma0": sigma0, "seed": seed, "workers": workers,
                      "history": history}


def _spsa(objective, spec, fit, proc_workers=None):
    """SPSA (Simultaneous Perturbation Stochastic Approximation) — a stochastic
    gradient-descent optimizer that estimates the gradient from just TWO objective
    evaluations per iteration REGARDLESS of dimensionality (a finite-difference
    gradient needs 2N). Each iteration perturbs ALL params at once by a random ±c step
    and forms a one-sample gradient from the pair, then takes a shrinking step down it.
    Cheap per step, so it scales to many params — at the cost of a noisy descent whose
    gains (`a`, `c`) must be tuned to the objective's scale.

    Runs in coordinates NORMALIZED to each param's [lo, hi] range (so one `a`/`c` pair
    is meaningful across params) and CLAMPS every evaluated point into the [0, 1] box.
    Gain sequences (Spall): a_k = a/(k+1+A)^alpha, c_k = c/(k+1)^gamma. The two
    perturbation evals per iteration are INDEPENDENT, so they run in parallel THREADS
    (workers>=2) and are recorded in fixed (plus, minus) order → the seeded run is
    deterministic. Returns the BEST point EVALUATED (the SPSA iterate itself is never
    evaluated and need not be the best)."""
    names = list(spec)
    N = len(names)
    lo = np.array([spec[n]["range"][0] for n in names], dtype=float)
    hi = np.array([spec[n]["range"][1] for n in names], dtype=float)
    span = hi - lo
    span[span == 0] = 1.0   # avoid div-by-zero for a pinned param

    # start at the live source value, in normalized [0,1] coords
    theta = (np.array([spec[n]["init"] for n in names], dtype=float) - lo) / span

    max_iters = int(fit.get("max_iters", 100))
    seed = int(fit.get("seed", 0))
    rng = np.random.default_rng(seed)
    a = float(fit.get("a", 0.05))
    c = float(fit.get("c", 0.1))
    alpha = float(fit.get("alpha", 0.602))
    gamma = float(fit.get("gamma", 0.101))
    A = float(fit.get("A", max(1.0, max_iters * 0.1)))

    workers = int(fit.get("workers", 0))
    if not workers and proc_workers is not None:
        workers = proc_workers(2)
    workers = workers or 1

    if hasattr(objective, "total"):
        objective.total = 2 * max_iters
    verbose = getattr(objective, "verbose", True)

    def _override(xn):
        xc = np.clip(xn, 0.0, 1.0)
        return {names[j]: float(lo[j] + xc[j] * span[j]) for j in range(N)}

    def eval_pair(points):
        """The (plus, minus) pair; parallel threads when workers>=2, recorded in
        fixed order so the seeded run is bit-identical to the serial one."""
        overrides = [_override(p) for p in points]
        if workers <= 1:
            return [objective(o) for o in overrides]
        objs = [None, None]

        def _worker(i):
            _trial_local.serial = True
            try:
                return i, objective.fn(overrides[i])
            finally:
                _trial_local.serial = False

        ex = ThreadPoolExecutor(max_workers=min(workers, 2),
                                thread_name_prefix="calib-spsa")
        try:
            futs = [ex.submit(_worker, i) for i in range(2)]
            for fut in as_completed(futs):
                i, v = fut.result()
                objs[i] = v
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown(wait=True)
        for v in objs:
            objective.record(v)
        return objs

    best_box, best_obj, history, last_print = None, None, [], 0.0
    for k in range(max_iters):
        ak = a / (k + 1 + A) ** alpha
        ck = c / (k + 1) ** gamma
        delta = (rng.integers(0, 2, size=N) * 2 - 1).astype(float)   # ±1 Rademacher
        plus, minus = theta + ck * delta, theta - ck * delta
        yp, ym = eval_pair([plus, minus])
        improved = False
        for xn, o in ((plus, yp), (minus, ym)):
            if best_obj is None or o < best_obj:
                best_obj, best_box, improved = float(o), _override(xn), True
        # one-sample gradient estimate (1/delta == delta for ±1) + descent step
        ghat = (yp - ym) / (2.0 * ck * delta)
        theta = np.clip(theta - ak * ghat, 0.0, 1.0)
        history.append({"iter": k + 1, "best_objective": best_obj,
                        "a_k": float(ak), "c_k": float(ck)})
        now = time.perf_counter()
        if verbose and (improved or now - last_print >= 1.0 or k == max_iters - 1):
            last_print = now
            print(f"  iter {k + 1}/{max_iters} (a_k {ak:.4g}, c_k {ck:.4g}, "
                  f"best {best_obj:.6f})", flush=True)

    return best_box, {"iterations": max_iters, "a": a, "c": c, "alpha": alpha,
                      "gamma": gamma, "A": A, "seed": seed, "workers": workers,
                      "history": history}


def _rank_contributions(contrib):
    """Per-param objective drop credited by coordinate descent's accepted moves."""
    total = sum(c["improvement"] for c in contrib.values()) or 1.0
    ranked = sorted(contrib.items(), key=lambda t: -t[1]["improvement"])
    return [{"param": n, "improvement": c["improvement"], "moves": c["moves"],
             "pct": 100.0 * c["improvement"] / total} for n, c in ranked]


def principal_components(evaluate, spec, point):
    """PRINCIPAL COMPONENTS of the objective's local curvature at `point`: the
    eigen-decomposition of the finite-difference Hessian, in NORMALIZED units (each
    param scaled by its grid_step). Cost = 1 + 2N + N(N-1)/2 objective evals.

    `evaluate(overrides)->{objective}`. Returns {components, sensitivity, n_evals, f0}."""
    names = list(spec)
    N = len(names)
    h = {n: float(spec[n].get("grid_step")
                  or (spec[n]["range"][1] - spec[n]["range"][0]) / 16.0)
         for n in names}
    lo = {n: spec[n]["range"][0] for n in names}
    hi = {n: spec[n]["range"][1] for n in names}

    total_evals = 1 + 2 * N + N * (N - 1) // 2
    prog = {"n": 0, "t0": time.perf_counter(), "last": 0.0, "phase": "baseline"}

    def ev(deltas):
        c = dict(point)
        for n, d in deltas.items():
            c[n] = _clamp(point[n] + d, lo[n], hi[n])
        o = evaluate(c)["objective"]
        prog["n"] += 1
        now = time.perf_counter()
        if now - prog["last"] >= 1.0 or prog["n"] == total_evals:
            prog["last"] = now
            el = now - prog["t0"]
            eta = el / prog["n"] * (total_evals - prog["n"]) if prog["n"] else 0.0
            print(f"    [PCA {prog['n']}/{total_evals} | {prog['phase']} | "
                  f"{_dur(el)} elapsed | ETA {_dur(eta)}] obj={o:.6f}", flush=True)
        return o

    f0 = ev({})
    prog["phase"] = "diagonal (+/-h per param)"
    fp = {n: ev({n: h[n]}) for n in names}
    fm = {n: ev({n: -h[n]}) for n in names}
    H = np.zeros((N, N))
    for i, n in enumerate(names):
        H[i, i] = (fp[n] - 2 * f0 + fm[n]) / (h[n] * h[n])
    prog["phase"] = "mixed partials (coupling)"
    for i in range(N):
        for j in range(i + 1, N):
            ni, nj = names[i], names[j]
            fpp = ev({ni: h[ni], nj: h[nj]})
            H[i, j] = H[j, i] = ((fpp - fp[ni] - fp[nj] + f0)
                                 / (h[ni] * h[nj]))
    hv = np.array([h[n] for n in names])
    Hn = H * np.outer(hv, hv)
    vals, vecs = np.linalg.eigh(Hn)
    order = np.argsort(-np.abs(vals))
    tot = float(np.sum(np.abs(vals))) or 1.0
    comps = []
    for k in order:
        loads = sorted(((names[i], float(vecs[i, k])) for i in range(N)),
                       key=lambda t: -abs(t[1]))
        comps.append({
            "eigenvalue": float(vals[k]),
            "variance_pct": 100.0 * abs(float(vals[k])) / tot,
            "top_loadings": [{"param": p, "weight": round(w, 3)}
                             for p, w in loads[:6] if abs(w) > 0.05],
        })
    sensitivity = sorted(
        ({"param": n, "h": h[n],
          "gradient": (fp[n] - fm[n]) / 2.0,
          "curvature": fp[n] - 2 * f0 + fm[n],
          "max_step_delta": max(abs(fp[n] - f0), abs(fm[n] - f0))}
         for n in names),
        key=lambda s: -s["max_step_delta"])
    return {"f0": f0, "n_evals": total_evals,
            "components": comps, "sensitivity": sensitivity}


def build_spec(registry, kind, fit_params):
    """Merge the registry defaults for `kind` with a config's per-param overrides;
    init = the LIVE source value (so search starts from production).

    `fit_params` may be "all"/"*" (fit EVERY constant in the kind's catalog) or a
    {name: override} map selecting a subset."""
    base = registry.fittable(kind)
    if fit_params in ("all", "*"):
        fit_params = {n: {} for n in base}
    spec = {}
    for name, override in (fit_params or {}).items():
        if name not in base:
            raise ValueError(
                f"{name!r} is not a fittable {kind} param "
                f"(known: {', '.join(sorted(base))})")
        s = dict(base[name])
        s.update(override or {})
        s["init"] = float(registry.current(name))
        spec[name] = s
    return spec


# ---------------------------------------------------------------------------
# Parallel per-frame helpers (shared by feature evaluators)
# ---------------------------------------------------------------------------

def eval_frames(adapter, items, fn):
    """Apply per-frame `fn` over `items`, dropping None, order-preserving. Each trial
    passes its OWN immutable cfg into `fn` (no shared mutation), so this is
    bit-identical to a serial loop, just multi-core — except when already inside a
    parallel TRIAL worker (_trial_local.serial), where the frames run serially."""
    if getattr(_trial_local, "serial", False):
        return [r for r in (fn(it) for it in items) if r is not None]
    workers = adapter.proc_workers(len(items))
    return [r for r in adapter.map_frames(fn, items, workers) if r is not None]


def map_frames_prep(adapter, roll_id, label, fn, items):
    """Run a per-frame PREP `fn` (decode + heavy trial-invariant precompute) over
    `items` in the analysis thread pool, dropping None, with progress logging."""
    if not items:
        return []
    n = len(items)
    state = {"done": 0}

    def _tick():
        state["done"] += 1
        d = state["done"]
        if d % 5 == 0 or d == n:
            print(f"    [{roll_id}] {label}: prepped {d}/{n} frame(s)", flush=True)

    results = adapter.map_frames(fn, items, adapter.proc_workers(n), on_done=_tick)
    return [r for r in results if r is not None]


def per_roll_summary(per_frame, key, worst_n=5, worst_desc=True):
    by_roll = {}
    for r in per_frame:
        by_roll.setdefault(r["roll"], []).append(r)
    out = {}
    for rid, recs in by_roll.items():
        vals = [r[key] for r in recs if r.get(key) is not None]
        worst = sorted(recs, key=lambda r: (r.get(key) if r.get(key) is not None
                                             else -1),
                       reverse=worst_desc)[:worst_n]
        out[rid] = {
            "n": len(recs),
            "median_" + key: _median(vals),
            "worst_frames": [{"stem": w["stem"], key: w.get(key)} for w in worst],
        }
    return out


# ---------------------------------------------------------------------------
# Session writing
# ---------------------------------------------------------------------------

def _git_commit(cwd):
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           cwd=str(cwd), capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except Exception:
        return None


_SESSION_RE = r"^\d{4}-\d{2}-\d{2}_\d{6}_(?P<tag>.+)_(?P<n>\d+)$"


def session_tag(name):
    """'2026-06-28_024823_inversion_cv_01' -> 'inversion_cv' (None if not a
    session folder name). Kind names may share a prefix (inversion /
    inversion_cv / inversion_nn), so callers must compare the WHOLE tag, never a
    glob like '*_inversion*'."""
    m = re.match(_SESSION_RE, name)
    return m.group("tag") if m else None


def _session_dir(calib_dir, kind, suffix=""):
    calib_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    tag = f"{kind}_{suffix}" if suffix else kind
    nums = [int(re.match(_SESSION_RE, p.name).group("n"))
            for p in calib_dir.iterdir()
            if p.is_dir() and session_tag(p.name) == tag]
    nn = max(nums, default=0) + 1
    d = calib_dir / f"{stamp}_{tag}_{nn:02d}"
    d.mkdir(parents=True)
    return d


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _fmtv(v):
    """Compact value formatting — %g for floats so a small epsilon isn't 0.0000."""
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _method_params(fit):
    """The EFFECTIVE hyperparameters of the chosen fit method (defaults filled in)."""
    m = fit.get("method", "none")
    if m == "coordinate_descent":
        return {
            "epsilon": float(fit.get("epsilon", 1e-4)),
            "max_iters": int(fit.get("max_iters", 20)),
            "init_step": fit.get("init_step", "per-param/auto"),
            "step_min": fit.get("step_min", "per-param/auto"),
            "step_shrink": float(fit.get("step_shrink", 0.5)),
        }
    if m == "random_search":
        return {"n_trials": int(fit.get("n_trials", 50)),
                "seed": int(fit.get("seed", 0)),
                "workers": int(fit.get("workers", 0)) or "auto"}
    if m == "cmaes":
        return {"sigma": float(fit.get("sigma", 0.3)),
                "popsize": int(fit.get("popsize", 0)) or "auto",
                "max_iters": int(fit.get("max_iters", 30)),
                "seed": int(fit.get("seed", 0)),
                "workers": int(fit.get("workers", 0)) or "auto"}
    if m == "spsa":
        mi = int(fit.get("max_iters", 100))
        return {"a": float(fit.get("a", 0.05)),
                "c": float(fit.get("c", 0.1)),
                "alpha": float(fit.get("alpha", 0.602)),
                "gamma": float(fit.get("gamma", 0.101)),
                "A": float(fit.get("A", max(1.0, mi * 0.1))),
                "max_iters": mi,
                "seed": int(fit.get("seed", 0)),
                "workers": int(fit.get("workers", 0)) or "auto"}
    if m == "grid":
        return {"grid_step": "per-param (see fitted params / config)"}
    return {}


def _method_desc(fit):
    """One-line 'method(k=v, …)' for the index row and report header."""
    params = _method_params(fit)
    if not params:
        return fit.get("method", "none")
    inner = ", ".join(f"{k}={_fmtv(v)}" for k, v in params.items())
    return f"{fit.get('method', 'none')}({inner})"


def _base_lines(config):
    """Report lines naming the preset the session calibrated on top of."""
    if not config.get("base_preset"):
        return []
    stages = config.get("base_stages") or {}
    desc = (" (" + " · ".join(f"{s}: {r}" for s, r in stages.items()) + ")"
            if stages else "")
    out = [f"- base preset: {config['base_preset']}{desc}"]
    stage = config.get("stage") or config["kind"]
    if stage in stages:
        out.append(f"- the fitted stage is written alone to `fitted_stage.json` — adopt "
                   f"it as `presets/stages/{stage}/<name>.json` (calibration "
                   "manager: Results → Adopt as stage preset…)")
    return out


def _write_report(adapter, path, config, results):
    kind = config["kind"]
    lines = []
    lines.append(f"# Calibration session — {kind}\n")
    if config.get("comment"):
        lines.append(f"- comment: {config['comment']}")
    lines.append(f"- created: {config['created']}")
    lines.append(f"- git commit: {config.get('git_commit')}")
    lines.append(f"- rolls: {', '.join(config['rolls'])}")
    lines.append(f"- metric: {config['metric']}")
    lines.extend(_base_lines(config))
    lines.append(f"- fit method: {config['fit']['method']}")
    if config["fit"].get("downsample"):
        lines.append(f"- downsample (calibration-only): "
                     f"{int(config['fit']['downsample'])}x")
    mp = _method_params(config["fit"])
    if mp:
        lines.append("- method params: "
                     + ", ".join(f"{k}={_fmtv(v)}" for k, v in mp.items()))
    fitp = config["fit"].get("params") or {}
    if fitp:
        lines.append(f"- fitted params: {', '.join(fitp)}")
    lines.append(f"- trial count: {results['trial_count']}")
    lines.append(f"- wall time: {results['wall_seconds']}s "
                 f"(prep {results['prep_seconds']}s)")
    lines.append(f"- objective: {_fmt(results['objective_initial'])} (init) "
                 f"-> {_fmt(results['objective_final'])} (final)\n")

    tr = results.get("trace") or {}
    if tr:
        lines.append("## Convergence\n")
        lines.append(f"- method: {tr.get('method')}  trials: {tr.get('trials')}")
        if tr.get("method") == "coordinate_descent":
            lines.append(f"- cycles run: {tr.get('cycles_run')} "
                         f"(of max {config['fit'].get('max_iters')}); "
                         f"converged early: {tr.get('converged_early')} "
                         f"(epsilon {tr.get('epsilon')})")
            if tr.get("cycles"):
                lines.append("- per-cycle objective (improvement):")
                for c in tr["cycles"]:
                    lines.append(f"  - cycle {c['cycle']}: {_fmt(c['objective'])} "
                                 f"(−{_fmt(c['improvement'])})")
        elif tr.get("method") == "grid":
            lines.append(f"- grid total combinations: {tr.get('grid_total')}")
            opens = tr.get("optimal_range_open") or {}
            for n, (lo, hi) in (tr.get("optimal_range") or {}).items():
                olo, ohi = opens.get(n, [False, False])
                if olo or ohi:
                    side = ("both ends" if olo and ohi
                            else "the low end" if olo else "the high end")
                    how = (f"it reaches {side} of the search range, so the data "
                           "doesn't bound it there: the fit keeps the current "
                           "value when it is inside, else takes the middle")
                else:
                    how = "both edges found: the fit takes its middle"
                lines.append(f"- **optimal range of {n}: {_fmtv(lo)} … {_fmtv(hi)}** "
                             f"(every value in it scores the best objective; {how})")
            pts = tr.get("points") or []
            if pts and len(pts) <= 200:
                names = list(pts[0]["params"])
                lines.append("- every grid point:\n")
                lines.append("| " + " | ".join(names) + " | objective |")
                lines.append("|" + "---|" * (len(names) + 1))
                for p in pts:
                    lines.append("| " + " | ".join(_fmtv(p["params"][n]) for n in names)
                                 + f" | {_fmt(p['objective'])} |")
                lines.append("")
        elif tr.get("method") == "random_search":
            lines.append(f"- samples: {tr.get('n_trials')} (seed {tr.get('seed')})")
        elif tr.get("method") == "cmaes":
            lines.append(f"- generations run: {tr.get('generations')} "
                         f"(popsize {tr.get('popsize')}, sigma0 {tr.get('sigma0')}, "
                         f"seed {tr.get('seed')})")
            if tr.get("history"):
                lines.append("- per-generation best objective (sigma):")
                for g in tr["history"]:
                    lines.append(f"  - gen {g['gen']}: {_fmt(g['best_objective'])} "
                                 f"(sigma {_fmt(g['sigma'])})")
        elif tr.get("method") == "spsa":
            lines.append(f"- iterations: {tr.get('iterations')} "
                         f"(a {tr.get('a')}, c {tr.get('c')}, alpha {tr.get('alpha')}, "
                         f"gamma {tr.get('gamma')}, A {tr.get('A')}, "
                         f"seed {tr.get('seed')})")
            if tr.get("history"):
                lines.append("- per-iteration best objective (a_k, c_k):")
                for h in tr["history"]:
                    lines.append(f"  - iter {h['iter']}: {_fmt(h['best_objective'])} "
                                 f"(a_k {_fmt(h['a_k'])}, c_k {_fmt(h['c_k'])})")
        imp = tr.get("improvements") or []
        lines.append(f"- best-so-far improved {len(imp)} time(s); curve "
                     "(trial: objective):")
        for p in imp:
            lines.append(f"  - {p['trial']}: {_fmt(p['objective'])}")
        lines.append("")

    contribs = (tr.get("contributions") if tr else None)
    if contribs:
        lines.append("## Main contributors (objective drop credited per param)\n")
        lines.append("Free attribution from coordinate descent's accepted moves "
                     "— which single params drove convergence.\n")
        rows = [c for c in contribs if c["moves"] > 0]
        if rows:
            lines.append("| param | objective drop | % of total | moves |")
            lines.append("|---|---|---|---|")
            for c in rows:
                lines.append(f"| {c['param']} | {_fmt(c['improvement'])} "
                             f"| {c['pct']:.1f}% | {c['moves']} |")
        else:
            lines.append("_(no accepted moves — the start was already optimal "
                         "for these params on these rolls.)_")
        lines.append("")

    pca = results.get("principal_components")
    if pca:
        lines.append("## Principal components (curvature of the metric at the "
                     "optimum)\n")
        lines.append(f"Eigen-decomposition of the finite-difference Hessian in "
                     f"grid-step-normalized units ({pca['n_evals']} extra evals). "
                     "Each component is a DIRECTION in param space (loadings show "
                     "the coupled params); larger |eigenvalue| = the metric "
                     "changes more sharply along it.\n")
        for i, comp in enumerate(pca["components"][:8], 1):
            load = "  ".join(f"{ld['weight']:+.2f}·{ld['param']}"
                             for ld in comp["top_loadings"])
            lines.append(f"- **PC{i}** eigenvalue {_fmt(comp['eigenvalue'])} "
                         f"({comp['variance_pct']:.0f}% of total curvature): {load}")
        lines.append("")

        sens = pca.get("sensitivity")
        if sens:
            lines.append("### Per-param sensitivity (freeze signal)\n")
            lines.append("Central-difference gradient + diagonal curvature in "
                         "grid-step units, and the largest objective change from a "
                         "single ±grid_step move. Sorted loudest-first — params near "
                         "the bottom (max Δobj ≈ 0) are flat and can be FROZEN.\n")
            lines.append("| param | grid_step | gradient | curvature | max Δobj |")
            lines.append("|---|---|---|---|---|")
            for s in sens:
                lines.append(f"| {s['param']} | {s['h']:g} | "
                             f"{s['gradient']:+.6f} | {s['curvature']:+.6f} | "
                             f"{s['max_step_delta']:.6f} |")
            lines.append("")

    if results.get("fitted"):
        lines.append("## Fitted constants (record-only — adopt by hand)\n")
        lines.append("| constant | init | fitted |")
        lines.append("|---|---|---|")
        for n, v in results["fitted"].items():
            lines.append(f"| {n} | {_fmt(results['init'][n])} | {_fmt(v)} |")
        lines.append("")

    lines.extend(_report_tail(adapter, kind, results))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _report_tail(adapter, kind, results):
    """The Aggregate / Per-roll / Worst-frames sections shared by every report."""
    agg = results["aggregate"]
    lines = ["## Aggregate (all rolls)\n"]
    for k, v in agg.items():
        lines.append(f"- {k}: {_fmt(v)}")
    lines.append("")

    lines.append("## Per-roll\n")
    for rid, summary in results["per_roll"].items():
        wall = results["prep_seconds_by_roll"].get(rid)
        lines.append(f"### {rid}  (prep {wall}s)")
        lines.append("```")
        lines.append(json.dumps(summary, indent=2))
        lines.append("```")
    lines.append("")

    lines.append("## Worst frames (find where to look)\n")
    sort_key, desc = adapter.worst_key(kind)
    worst = sorted(results["per_frame"],
                   key=lambda r: (r.get(sort_key) if r.get(sort_key) is not None
                                  else -1),
                   reverse=desc)[:15]
    if worst:
        cols = list(worst[0].keys())
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join("---" for _ in cols) + "|")
        for r in worst:
            lines.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    return lines


def _write_trainer_report(adapter, path, config, results):
    """report.md for a TRAINER kind: the common header, the trainer's own body
    (`results['report_md']`), then the shared aggregate / per-roll / worst tail."""
    kind = config["kind"]
    fit = config["fit"]
    lines = [f"# Calibration session — {kind}\n"]
    if config.get("comment"):
        lines.append(f"- comment: {config['comment']}")
    lines.append(f"- created: {config['created']}")
    lines.append(f"- git commit: {config.get('git_commit')}")
    lines.append(f"- rolls: {', '.join(config['rolls'])}")
    lines.append(f"- metric: {config['metric']}")
    lines.append(f"- method: {results.get('method_desc') or fit.get('method')}")
    if config.get("stage") and (path.parent / "fitted_stage.json").is_file():
        lines.extend(_base_lines(config))
    elif config.get("base_preset"):
        lines.extend(_base_lines(config)[:1])
    lines.append(f"- wall time: {results['wall_seconds']}s "
                 f"(prep {results['prep_seconds']}s)")
    lines.append(f"- objective: {_fmt(results['objective_initial'])} (baseline: "
                 f"the base preset's own result) -> "
                 f"{_fmt(results['objective_final'])} (this session)\n")
    if results.get("report_md"):
        lines.append(results["report_md"])
        lines.append("")
    lines.extend(_report_tail(adapter, kind, results))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _append_index_row(calib_dir, kind, *, session_name, comment, rolls, method,
                      objective, headline, wall, commit):
    idx = calib_dir / f"INDEX_{kind}.md"
    if not idx.is_file():
        idx.write_text(
            f"# Calibration history — {kind}\n\n"
            "Comparable rows (one metric per kind; see calibrations/README.md).\n\n"
            "| session | comment | rolls | method | objective | headline | wall_s | commit |\n"
            "|---|---|---|---|---|---|---|---|\n", encoding="utf-8")
    comment = (comment or "").replace("|", "\\|").replace("\n", " ")
    row = (f"| [{session_name}]({session_name}/report.md) | {comment} "
           f"| {','.join(rolls)} | {method} | {_fmt(objective)} "
           f"| {headline} | {wall} | {commit} |\n")
    with open(idx, "a", encoding="utf-8") as f:
        f.write(row)


def _append_index(adapter, kind, config, results, session_name):
    _append_index_row(
        adapter.calib_dir, kind, session_name=session_name,
        comment=config.get("comment"), rolls=config["rolls"],
        method=_method_desc(config["fit"]),
        objective=results["objective_final"],
        headline=adapter.headline(kind, results["aggregate"]),
        wall=results["wall_seconds"], commit=config.get("git_commit"))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_trainer_session(adapter, config):
    """Record a session for a TRAINER kind (see CalibrationAdapter). The trainer
    owns the whole fit (incl. any leave-one-roll-out it does when
    fit.cross_validate is set); this wraps it in the standard session lifecycle.

    The trainer writes into a private STAGING folder; only after it SUCCEEDS is
    the dated session folder created and the staged artifacts moved in — an
    interrupted or failed run leaves nothing under calib_dir (same contract as
    run_session: no session for an aborted run)."""
    kind = config["kind"]
    fit = config["fit"]
    # a trainer that produces a preset stage records its base preset + upstream
    # like a stage kind (and refuses a base the process didn't load)
    stage = _stage_of(adapter, kind)
    provenance = _base_and_upstream(adapter, config) if stage else None
    if stage:
        config["stage"] = stage
    rolls = adapter.discover_rolls_for(kind, config.get("rolls") or None)
    if not rolls:
        print(f"SKIP: no {kind} rolls with local source images. "
              "See the feature's fixtures README to repopulate a roll.")
        return None
    config["rolls"] = [r["id"] for r in rolls]
    config["metric"] = adapter.metric_name[kind]
    config["created"] = datetime.now().isoformat(timespec="seconds")
    config["git_commit"] = _git_commit(adapter.calib_dir)
    config["command_line"] = " ".join(sys.argv)
    print("=" * 70)
    print(f"CALIBRATION  kind={kind}  method={fit.get('method')}"
          f"{' + cross-validation' if fit.get('cross_validate') else ''}  "
          f"rolls={len(rolls)} ({', '.join(config['rolls'])})")
    print(f"  metric: {config['metric']}")
    print("=" * 70, flush=True)

    staging = Path(tempfile.mkdtemp(prefix=f"calib_{kind}_"))
    t_wall = time.perf_counter()
    try:
        results = adapter.trainers[kind](rolls, config, staging,
                                         lambda m: print(m, flush=True))
        results["wall_seconds"] = round(time.perf_counter() - t_wall, 2)
        session = _session_dir(adapter.calib_dir, kind)
        for item in staging.iterdir():
            shutil.move(str(item), str(session / item.name))
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    field = results.pop("stage_model_field", None)
    if stage and field and (session / "model").is_dir():
        # the stage as the base preset has it, its model constant pointing at
        # this session (resolvable by session name until adopted)
        cfg = adapter.registry.to_tuning({})._replace(**{field: session.name})
        _write_fitted_stage(adapter, session, config, [field], provenance,
                            results["objective_final"], cfg=cfg,
                            extra_meta={"model_dir": "model", "model_field": field})
    # a trainer of a feature WITHOUT staged presets: its fitted_preset.json (the
    # base preset it wrote) names the session's model by the session's name,
    # known only now (auto_retouch's dust_nn: DOT_NN_MODEL)
    pfield = results.pop("preset_model_field", None)
    fitted_preset = session / "fitted_preset.json"
    if pfield and (session / "model").is_dir() and fitted_preset.is_file():
        cfg = adapter.schema.load(str(fitted_preset))._replace(**{pfield: session.name})
        adapter.schema.dump(cfg, str(fitted_preset))
    (session / "config.json").write_text(json.dumps(config, indent=2))
    (session / "results.json").write_text(json.dumps(
        {k: v for k, v in results.items() if k != "report_md"}, indent=2))
    _write_trainer_report(adapter, session / "report.md", config, results)
    _append_index_row(
        adapter.calib_dir, kind, session_name=session.name,
        comment=config.get("comment"), rolls=config["rolls"],
        method=results.get("method_desc") or fit.get("method"),
        objective=results["objective_final"],
        headline=adapter.headline(kind, results["aggregate"]),
        wall=results["wall_seconds"], commit=config.get("git_commit"))
    print(f"\nSession written: {session}")
    print(f"  objective {_fmt(results['objective_initial'])} (baseline) -> "
          f"{_fmt(results['objective_final'])} ({results['wall_seconds']}s)")
    print(f"  {adapter.headline(kind, results['aggregate'])}")
    return session


def _is_stage(adapter, kind):
    """True when `kind` is a preset STAGE of the feature's schema (a top-level
    GROUPS entry and the schema supports staged presets)."""
    schema = adapter.schema
    return hasattr(schema, "dump_stage") and kind in getattr(schema, "GROUPS", {})


def _stage_of(adapter, kind):
    """The preset stage a kind calibrates: the kind itself for a stage kind, a
    trainer's declared `trainer_stage`, else None."""
    if _is_stage(adapter, kind):
        return kind
    st = (getattr(adapter, "trainer_stage", {}) or {}).get(kind)
    return st if st and _is_stage(adapter, st) else None


def _base_and_upstream(adapter, config):
    """Check + record the preset this session calibrates ON TOP OF, and — for a
    stage kind — the upstream stages' values it sees (name + digest). Returns the
    stage provenance dict (or None) and sets config['base_preset'] /
    config['base_stages']."""
    want = (config.get("fit") or {}).get("base_preset") or None
    have = adapter.base_preset()
    if want and have and os.path.normcase(str(want)) != os.path.normcase(str(have)):
        raise SystemExit(
            f"this session asks for base preset {want!r} but the process loaded "
            f"{have!r}. fit.base_preset is applied when the feature's calibration "
            "script starts — run the session through it (CLI / manager), not "
            "in-process.")
    if not have:
        return None
    config["base_preset"] = have
    schema, kind = adapter.schema, config["kind"]
    if not hasattr(schema, "load_with_info"):
        return None
    try:
        _cfg, info = schema.load_with_info(have)
    except Exception as ex:   # noqa: BLE001 — provenance is best-effort
        print(f"note: could not describe base preset {have!r}: {ex}")
        return None
    from common.calibration.schema import ref_label
    config["base_stages"] = {s: ref_label(st) for s, st in info["stages"].items()}
    stage = _stage_of(adapter, kind)
    if stage is None:
        return None
    base = adapter.registry.to_tuning({})
    return {"base_preset": have,
            "upstream": {t: {"name": info["stages"][t]["ref"] or f"inline in {have}",
                             "digest": schema.stage_digest(base, t)}
                         for t in schema.upstream_of(stage)}}


def _write_fitted_stage(adapter, session, config, fitted, provenance, objective,
                        cfg=None, extra_meta=None):
    """fitted_stage.json: ONLY the calibrated stage's constants, ready to drop into
    presets/stages/<stage>/<name>.json, with its provenance (the session, the base
    preset, and the upstream stages it was calibrated on — a preset that later
    combines it with other upstream values gets a warning). `cfg` overrides the
    Tuning written (default: the base + `fitted`)."""
    stage = _stage_of(adapter, config["kind"])
    if stage is None:
        return
    meta = {"stage": stage, "session": session.name, "created": config["created"],
            "rolls": config["rolls"], "objective": objective,
            "fitted": sorted(fitted)}
    if config["kind"] != stage:
        meta["kind"] = config["kind"]
    if config.get("comment"):
        meta["comment"] = config["comment"]
    meta.update(provenance or {})
    meta.update(extra_meta or {})
    if cfg is None:
        cfg = adapter.registry.to_tuning(fitted)
    adapter.schema.dump_stage(cfg, stage, str(session / "fitted_stage.json"), meta)


def run_session(adapter, config):
    kind = config["kind"]
    if kind in adapter.trainers:
        return run_trainer_session(adapter, config)
    if kind not in adapter.evaluators:
        raise ValueError(f"unknown kind {kind!r}")
    reg = adapter.registry
    fit = config["fit"]
    provenance = _base_and_upstream(adapter, config)
    spec = build_spec(reg, kind, fit.get("params"))
    if fit.get("method", "none") != "none" and not spec:
        raise ValueError("fit.method is a search but fit.params is empty")

    rolls = adapter.discover_rolls_for(kind, config.get("rolls") or None)
    if not rolls:
        print(f"SKIP: no {kind} rolls with local source images. "
              "See the feature's fixtures README to repopulate a roll.")
        return None
    config["rolls"] = [r["id"] for r in rolls]
    config["metric"] = adapter.metric_name[kind]
    config["created"] = datetime.now().isoformat(timespec="seconds")
    config["git_commit"] = _git_commit(adapter.calib_dir)
    config["command_line"] = " ".join(sys.argv)

    print("=" * 70)
    print(f"CALIBRATION  kind={kind}  method={_method_desc(fit)}  "
          f"rolls={len(rolls)} ({', '.join(config['rolls'])})  "
          f"params={len(spec)}")
    print(f"  metric: {config['metric']}")
    if fit.get("downsample"):
        print(f"  downsample: {int(fit['downsample'])}x (calibration-only — params "
              "re-derived on a downsampled buffer; re-validate the result full-res)")
    print("=" * 70, flush=True)

    snap = reg.snapshot(list(spec))   # restore the live module no matter what
    t_wall = time.perf_counter()
    try:
        # `downsample` is an OPTIONAL per-trial speed knob folded into the
        # evaluator's free-form options dict (the same channel as tolerances).
        # Evaluators that don't understand it (crop/vignette/retouch) ignore it,
        # so it is a no-op unless set; only negadoctor's inversion evaluator acts
        # on it (re-derive params on a downsampled buffer; EMD stays full-res).
        tol = dict(fit.get("tolerances") or {})
        if fit.get("downsample"):
            tol["downsample"] = int(fit["downsample"])
        evaluate, prep_secs = adapter.evaluators[kind](rolls, tol, list(spec))
        init_overrides = {n: s["init"] for n, s in spec.items()} if spec else {}
        init_result = evaluate(init_overrides) if spec else evaluate({})
        objective_initial = init_result["objective"]

        if fit.get("method", "none") == "none" or not spec:
            best, trials = init_overrides, 1
            trace = {"method": "none", "trials": 1,
                     "best_objective": objective_initial,
                     "improvements": [{"trial": 1, "objective": objective_initial}]}
            final = init_result
        else:
            best, best_obj, trials, trace = optimize(
                lambda o: evaluate(o)["objective"], spec, fit, adapter.proc_workers)
            final = evaluate(best)

        pca = None
        if fit.get("pca") and spec:
            n = len(spec)
            print(f"Computing principal components at the optimum "
                  f"(~{1 + 2 * n + n * (n - 1) // 2} extra evals)...")
            pca = principal_components(evaluate, spec, best)
    finally:
        reg.restore(snap)

    wall = round(time.perf_counter() - t_wall, 2)
    results = {
        "wall_seconds": wall,
        "prep_seconds": round(sum(prep_secs.values()), 2),
        "prep_seconds_by_roll": prep_secs,
        "trial_count": trials,
        "objective_initial": objective_initial,
        "objective_final": final["objective"],
        "trace": trace,
        "principal_components": pca,
        "init": {n: s["init"] for n, s in spec.items()},
        "fitted": best if spec else {},
        "aggregate": final["aggregate"],
        "per_roll": final["per_roll"],
        "per_frame": final["per_frame"],
    }

    session = _session_dir(adapter.calib_dir, kind)
    (session / "config.json").write_text(json.dumps(config, indent=2))
    (session / "results.json").write_text(json.dumps(results, indent=2))
    (session / "fitted_params.json").write_text(json.dumps(
        {"kind": kind, "git_commit": config["git_commit"],
         "fitted": _sorted(results["fitted"]), "init": _sorted(results["init"])}, indent=2))
    # Complete DROP-IN preset = DEFAULT_TUNING + the fitted overrides. Adopting the
    # result is then `cp fitted_preset.json presets/<name>.json` — no source edits.
    adapter.schema.dump(reg.to_tuning(results["fitted"]),
                        str(session / "fitted_preset.json"))
    # ...and the calibrated STAGE alone (staged presets): presets/stages/<kind>/.
    _write_fitted_stage(adapter, session, config, results["fitted"], provenance,
                        {"initial": objective_initial, "final": final["objective"]})
    _write_report(adapter, session / "report.md", config, results)
    _append_index(adapter, kind, config, results, session.name)

    print(f"\nSession written: {session}")
    print(f"  objective {_fmt(objective_initial)} -> {_fmt(final['objective'])} "
          f"({trials} trial(s), {wall}s)")
    print(f"  {adapter.headline(kind, final['aggregate'])}")
    if spec:
        for n, v in best.items():
            print(f"  {n}: {_fmt(results['init'][n])} -> {_fmt(v)}")
    return session


# ---------------------------------------------------------------------------
# Cross-validation (leave-one-roll-out) — feature-agnostic
# ---------------------------------------------------------------------------

def _holdout_score(adapter, kind, held_roll, spec, tol, overrides):
    """Build the kind's evaluator over a SINGLE held-out roll and score `overrides`
    on it. The held-out roll never influenced these overrides (it was excluded from
    the fold's fit), so this is an honest 'unseen roll' estimate. Per-roll results are
    self-contained here — the inversion/crop/vignette prefixes are computed per roll —
    so scoring a roll alone matches scoring it inside a multi-roll session."""
    evaluate, _ = adapter.evaluators[kind]([held_roll], tol, list(spec))
    return evaluate(overrides)


def run_cross_validation(adapter, config):
    """Leave-one-roll-out (LORO) cross-validation of a fit RECIPE (feature-agnostic).

    For each roll, fit the configured --method on all the OTHER rolls and score the
    fitted constants on the held-out roll; compare that to the CURRENT preset (init)
    on the same roll. The mean held-out delta is the honest 'will this generalise?'
    gate — overfit re-tunes look great on the rolls they were fit on but lose here.
    Then fit ONCE on ALL rolls: those are the constants to ADOPT (more data -> better
    values); the held-out comparison only says WHETHER to adopt them. Also reports each
    constant's spread ACROSS folds: small = a universal constant (bake into the preset),
    large = roll-specific taste (belongs in a per-frame/scene layer, not the preset).

    Not a fit METHOD (those choose the inner search) but a MODE that wraps one — so it
    lives in the base runner and every feature/kind inherits it. RECORD-ONLY like
    run_session: writes a session dir; the user adopts by hand only if the verdict says
    so."""
    kind = config["kind"]
    if kind in adapter.trainers:
        # a trainer runs its own leave-one-roll-out (it must refit its whole
        # model per fold), driven by the same fit.cross_validate flag
        config["fit"]["cross_validate"] = True
        return run_trainer_session(adapter, config)
    if kind not in adapter.evaluators:
        raise ValueError(f"unknown kind {kind!r}")
    reg = adapter.registry
    fit = config["fit"]
    provenance = _base_and_upstream(adapter, config)
    if fit.get("method", "none") == "none":
        raise ValueError("cross-validation needs a search --method — 'none' has "
                         "nothing to validate (candidate would equal the current "
                         "preset on every fold)")
    spec = build_spec(reg, kind, fit.get("params"))
    if not spec:
        raise ValueError("fit.params is empty — nothing to cross-validate")

    rolls = adapter.discover_rolls_for(kind, config.get("rolls") or None)
    if len(rolls) < 2:
        print(f"SKIP: leave-one-roll-out needs >=2 {kind} rolls with local images "
              f"(found {len(rolls)}). See the feature's fixtures README.")
        return None
    config["rolls"] = [r["id"] for r in rolls]
    config["metric"] = adapter.metric_name[kind]
    config["created"] = datetime.now().isoformat(timespec="seconds")
    config["git_commit"] = _git_commit(adapter.calib_dir)
    config["command_line"] = " ".join(sys.argv)
    fit["cross_validate"] = "leave_one_roll_out"

    tol = dict(fit.get("tolerances") or {})
    if fit.get("downsample"):
        tol["downsample"] = int(fit["downsample"])
    init = {n: s["init"] for n, s in spec.items()}
    K = len(rolls)
    # The final all-rolls fit (the adoptable constants) is OPT-IN: by default a CV run
    # only measures generalisation (the verdict + per-constant stability). Enable it to
    # also produce fitted_preset.json — but adopt that only if the verdict is ADOPT.
    do_final = bool(fit.get("cv_final_fit"))

    print("=" * 70)
    print(f"CROSS-VALIDATION (leave-one-roll-out)  kind={kind}  "
          f"inner={_method_desc(fit)}")
    print(f"  rolls={K} ({', '.join(config['rolls'])})  params={len(spec)}")
    print(f"  metric: {config['metric']}  (lower = better)")
    plan_final = (f" + 1 final fit on all {K} (adoptable constants)" if do_final
                  else " (final all-rolls fit OFF — verdict + stability only)")
    print(f"  plan: {K} fold fit(s) on {K - 1} roll(s) each{plan_final}")
    print("=" * 70, flush=True)

    snap = reg.snapshot(list(spec))     # restore the live module no matter what
    t_wall = time.perf_counter()
    folds = []
    try:
        for i, held in enumerate(rolls, 1):
            train = [r for r in rolls if r["id"] != held["id"]]
            print(f"\n--- fold {i}/{K}: hold out {held['id']}, fit on "
                  f"{', '.join(r['id'] for r in train)} ---", flush=True)
            train_eval, _ = adapter.evaluators[kind](train, tol, list(spec))
            best, best_obj, trials, _ = optimize(
                lambda o: train_eval(o)["objective"], spec, fit, adapter.proc_workers)
            print(f"    scoring fold on held-out {held['id']}...", flush=True)
            cand = _holdout_score(adapter, kind, held, spec, tol, best)
            base = _holdout_score(adapter, kind, held, spec, tol, init)
            folds.append({
                "held_out": held["id"], "train": [r["id"] for r in train],
                "train_objective": best_obj, "trials": trials, "fitted": best,
                "holdout_candidate": cand["objective"],
                "holdout_baseline": base["objective"],
                "holdout_delta": cand["objective"] - base["objective"],
                "candidate_aggregate": cand["aggregate"],
                "baseline_aggregate": base["aggregate"],
            })
            print(f"    held-out {held['id']}: baseline {_fmt(base['objective'])} "
                  f"-> candidate {_fmt(cand['objective'])} "
                  f"(delta {_fmt(cand['objective'] - base['objective'])})", flush=True)

        final = None
        prep_secs = {}
        if do_final:
            print(f"\n--- final fit on ALL {K} rolls (the constants to adopt) ---",
                  flush=True)
            final_eval, prep_secs = adapter.evaluators[kind](rolls, tol, list(spec))
            final_init_obj = final_eval(init)["objective"]
            final_best, _fo, final_trials, final_trace = optimize(
                lambda o: final_eval(o)["objective"], spec, fit, adapter.proc_workers)
            final_result = final_eval(final_best)
            final = {"objective_initial": final_init_obj, "objective_final": _fo,
                     "trials": final_trials, "trace": final_trace,
                     "init": init, "fitted": final_best,
                     "aggregate": final_result["aggregate"],
                     "per_roll": final_result["per_roll"]}
    finally:
        reg.restore(snap)

    wall = round(time.perf_counter() - t_wall, 2)
    mean_cand = statistics.fmean(f["holdout_candidate"] for f in folds)
    mean_base = statistics.fmean(f["holdout_baseline"] for f in folds)
    improved = mean_cand < mean_base
    verdict = "ADOPT" if improved else "DO NOT ADOPT"

    stability = []
    for n in spec:
        vals = [f["fitted"][n] for f in folds]
        lo, hi = spec[n]["range"]
        rng = (hi - lo) or 1.0
        spread = max(vals) - min(vals)
        stability.append({
            "param": n, "init": init[n], "fold_min": min(vals),
            "fold_max": max(vals), "fold_mean": statistics.fmean(vals),
            "spread": spread, "spread_frac_of_range": spread / rng,
            "final_all_rolls": (final["fitted"][n] if final else None),
            "stable": spread / rng < 0.1})

    results = {
        "wall_seconds": wall, "cross_validation": "leave_one_roll_out",
        "n_folds": K, "mean_holdout_baseline": mean_base,
        "mean_holdout_candidate": mean_cand,
        "mean_holdout_delta": mean_cand - mean_base, "improved": improved,
        "verdict": verdict, "folds": folds, "stability": stability,
        "prep_seconds_by_roll": prep_secs, "final": final,
    }

    session = _session_dir(adapter.calib_dir, kind, suffix="cv")
    (session / "config.json").write_text(json.dumps(config, indent=2))
    (session / "results.json").write_text(json.dumps(results, indent=2))
    if final:
        (session / "fitted_params.json").write_text(json.dumps(
            {"kind": kind, "cross_validation": "leave_one_roll_out",
             "verdict": verdict, "mean_holdout_baseline": mean_base,
             "mean_holdout_candidate": mean_cand, "git_commit": config["git_commit"],
             "fitted": _sorted(final["fitted"]), "init": _sorted(init)}, indent=2))
        # Drop-in preset from the FINAL all-rolls fit — adopt ONLY if verdict == ADOPT.
        adapter.schema.dump(reg.to_tuning(final["fitted"]),
                            str(session / "fitted_preset.json"))
        _write_fitted_stage(adapter, session, config, final["fitted"], provenance,
                            {"initial": final["objective_initial"],
                             "final": final["objective_final"],
                             "cv_verdict": results.get("verdict")})
    _write_cv_report(adapter, session / "report.md", config, results)
    _append_index_row(
        adapter.calib_dir, kind, session_name=session.name,
        comment=config.get("comment"), rolls=config["rolls"],
        method=f"loro({_method_desc(fit)})",
        objective=(final["objective_final"] if final else mean_cand),
        headline=f"held-out {_fmt(mean_base)}->{_fmt(mean_cand)} [{verdict}]",
        wall=wall, commit=config.get("git_commit"))

    print(f"\nCross-validation session written: {session}")
    print(f"  held-out mean: baseline {_fmt(mean_base)} -> candidate "
          f"{_fmt(mean_cand)} (delta {_fmt(mean_cand - mean_base)})")
    print(f"  VERDICT: {verdict} "
          f"({'re-tune generalises' if improved else 'overfits — keep current preset'})")
    if final:
        print(f"  final all-rolls fit -> fitted_preset.json "
              f"({final['trials']} trial(s), {wall}s total)")
    else:
        print(f"  final all-rolls fit OFF (--cv-final-fit to also produce an "
              f"adoptable preset); {wall}s total")
    return session


def _write_cv_report(adapter, path, config, results):
    kind = config["kind"]
    final = results["final"]
    L = [f"# Cross-validation (leave-one-roll-out) — {kind}\n"]
    if config.get("comment"):
        L.append(f"- comment: {config['comment']}")
    L.append(f"- created: {config['created']}")
    L.append(f"- git commit: {config.get('git_commit')}")
    L.append(f"- rolls ({results['n_folds']} folds): {', '.join(config['rolls'])}")
    L.append(f"- metric: {config['metric']} (lower = better)")
    L.extend(_base_lines(config) if final else _base_lines(config)[:1])
    L.append(f"- inner fit: {_method_desc(config['fit'])}")
    fitp = config["fit"].get("params") or {}
    if fitp:
        L.append(f"- fitted params: {', '.join(fitp)}")
    if config["fit"].get("downsample"):
        L.append(f"- downsample (calibration-only): "
                 f"{int(config['fit']['downsample'])}x")
    L.append(f"- wall time: {results['wall_seconds']}s\n")

    L.append("## Verdict — does the re-tune generalise?\n")
    L.append(f"Mean held-out objective over {results['n_folds']} folds — each roll "
             "scored by constants fitted on the OTHER rolls only (it never saw "
             "itself):\n")
    L.append(f"- current preset (baseline): **{_fmt(results['mean_holdout_baseline'])}**")
    L.append(f"- re-tuned (candidate):      **{_fmt(results['mean_holdout_candidate'])}**")
    L.append(f"- delta: **{_fmt(results['mean_holdout_delta'])}** "
             f"({'improvement' if results['improved'] else 'REGRESSION'})\n")
    L.append(f"### {results['verdict']}\n")
    if results["improved"]:
        L.append("The re-tune beats the current preset on rolls it never saw — adopt "
                 "the FINAL all-rolls constants below (`fitted_preset.json`).\n")
    else:
        L.append("The re-tune does NOT beat the current preset on held-out rolls — it "
                 "is overfitting the calibration rolls. **Keep the current preset.**\n")

    L.append("## Per fold\n")
    L.append("| held-out roll | baseline | candidate | delta | train objective "
             "| trials |")
    L.append("|---|---|---|---|---|---|")
    for f in results["folds"]:
        L.append(f"| {f['held_out']} | {_fmt(f['holdout_baseline'])} "
                 f"| {_fmt(f['holdout_candidate'])} | {_fmt(f['holdout_delta'])} "
                 f"| {_fmt(f['train_objective'])} | {f['trials']} |")
    L.append("")

    L.append("## Per-constant stability across folds\n")
    L.append("How much each fitted constant moves depending on which roll is held out. "
             "SMALL spread = a universal constant (safe to bake into the preset); LARGE "
             "spread = roll-specific taste (belongs in a per-frame / scene layer, not "
             "the global preset).\n")
    fcol = "| final (all rolls) " if final else ""
    fsep = "|---" if final else ""
    L.append(f"| constant | init | fold min | fold max | spread (% of range) "
             f"{fcol}| verdict |")
    L.append(f"|---|---|---|---|---{fsep}|---|")
    for s in results["stability"]:
        fval = f"| {_fmt(s['final_all_rolls'])} " if final else ""
        L.append(f"| {s['param']} | {_fmt(s['init'])} | {_fmt(s['fold_min'])} "
                 f"| {_fmt(s['fold_max'])} | {s['spread_frac_of_range'] * 100:.0f}% "
                 f"{fval}| {'stable' if s['stable'] else 'VARIABLE'} |")
    L.append("")

    if final:
        L.append("## Final fit (all rolls — the constants to adopt)\n")
        L.append(f"- objective (all rolls): {_fmt(final['objective_initial'])} (init) "
                 f"-> {_fmt(final['objective_final'])} (fitted), "
                 f"{final['trials']} trial(s)\n")
        L.append("| constant | init | fitted |")
        L.append("|---|---|---|")
        for n, v in final["fitted"].items():
            L.append(f"| {n} | {_fmt(final['init'][n])} | {_fmt(v)} |")
        L.append("")
        L.append("Adopt by hand ONLY if the verdict above is ADOPT: "
                 "`cp fitted_preset.json <feature>/presets/<name>.json`.\n")
    else:
        L.append("## Final fit (all rolls)\n")
        L.append("Skipped — the final all-rolls fit is OFF by default. This run "
                 "measured generalisation only (verdict + stability above). Re-run "
                 "with `--cv-final-fit` to also produce the adoptable "
                 "`fitted_preset.json`.\n")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Config + CLI
# ---------------------------------------------------------------------------

def load_config(adapter, args):
    if args.config:
        config = json.loads(Path(args.config).read_text())
    else:
        if not args.kind:
            raise SystemExit("provide --config or --kind")
        config = {"kind": args.kind, "rolls": [],
                  "fit": {"method": "none", "params": {}}}
    config.setdefault("fit", {})
    config["fit"].setdefault("params", {})
    config.setdefault("comment", "")
    if getattr(args, "comment", None) is not None:
        config["comment"] = args.comment
    if args.kind:
        config["kind"] = args.kind
    if args.method:
        config["fit"]["method"] = args.method
    if args.rolls:
        config["rolls"] = args.rolls
    for flag, key in (("epsilon", "epsilon"), ("max_iters", "max_iters"),
                      ("step_shrink", "step_shrink"), ("init_step", "init_step"),
                      ("step_min", "step_min"), ("n_trials", "n_trials"),
                      ("sigma", "sigma"), ("popsize", "popsize"),
                      ("spsa_a", "a"), ("spsa_c", "c"), ("spsa_alpha", "alpha"),
                      ("spsa_gamma", "gamma"), ("spsa_A", "A"),
                      ("seed", "seed"), ("workers", "workers")):
        val = getattr(args, flag, None)
        if val is not None:
            config["fit"][key] = val
    if args.pca:
        config["fit"]["pca"] = True
    if getattr(args, "cv_final_fit", False):
        config["fit"]["cv_final_fit"] = True
    if getattr(args, "downsample", None) is not None:
        config["fit"]["downsample"] = args.downsample
    if getattr(args, "base_preset", None):
        config["fit"]["base_preset"] = args.base_preset
    for item in getattr(args, "set_fit", None) or []:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--set wants KEY=VALUE, got {item!r}")
        try:
            val = json.loads(raw)
        except ValueError:
            val = raw
        config["fit"][key.strip()] = val
    return config


def run_main(adapter):
    ap = argparse.ArgumentParser(description=adapter.description)
    ap.add_argument("--config", help="path to a session config JSON")
    ap.add_argument("--kind", choices=adapter.kinds(),
                    help="override / set the calibration kind")
    trainer_methods = sorted({m for ms in (list(adapter.trainer_methods.values())
                                           + list(adapter.pipeline_methods.values()))
                              for m in ms})
    ap.add_argument("--method", choices=["none", "grid", "coordinate_descent",
                                         "random_search", "cmaes", "spsa"]
                    + [m for m in trainer_methods if m not in (
                        "none", "grid", "coordinate_descent", "random_search",
                        "cmaes", "spsa")],
                    help="override the fitting method (a trainer kind offers its "
                         "own methods, e.g. inversion_nn: train / evaluate / oracle)")
    ap.add_argument("--rolls", nargs="+", help="restrict to these roll ids")
    ap.add_argument("--comment", help="a free-text note about this session "
                    "(stored in config.json, shown in report.md + INDEX_<kind>.md)")
    ap.add_argument("--epsilon", type=float,
                    help="coordinate_descent: stop when a cycle improves < this")
    ap.add_argument("--max-iters", type=int, dest="max_iters",
                    help="coordinate_descent: max cycles / cmaes: max generations / "
                         "spsa: max iterations (2 evals each)")
    ap.add_argument("--step-shrink", type=float, dest="step_shrink",
                    help="coordinate_descent: per-cycle step shrink factor")
    ap.add_argument("--init-step", type=float, dest="init_step",
                    help="coordinate_descent: initial line-search step (all params)")
    ap.add_argument("--step-min", type=float, dest="step_min",
                    help="coordinate_descent: stop shrinking below this step")
    ap.add_argument("--n-trials", type=int, dest="n_trials",
                    help="random_search: number of samples")
    ap.add_argument("--sigma", type=float,
                    help="cmaes: initial step size in normalized [0,1] param units "
                         "(default 0.3)")
    ap.add_argument("--popsize", type=int,
                    help="cmaes: population size lambda per generation "
                         "(0/omit = auto = 4+floor(3*ln(N)))")
    ap.add_argument("--spsa-a", type=float, dest="spsa_a",
                    help="spsa: step-size gain numerator a_k=a/(k+1+A)^alpha "
                         "(normalized coords; tune to the objective's scale)")
    ap.add_argument("--spsa-c", type=float, dest="spsa_c",
                    help="spsa: perturbation gain numerator c_k=c/(k+1)^gamma "
                         "(normalized coords; default 0.1)")
    ap.add_argument("--spsa-alpha", type=float, dest="spsa_alpha",
                    help="spsa: step-size decay exponent (default 0.602)")
    ap.add_argument("--spsa-gamma", type=float, dest="spsa_gamma",
                    help="spsa: perturbation decay exponent (default 0.101)")
    ap.add_argument("--spsa-A", type=float, dest="spsa_A",
                    help="spsa: step-size stability constant (default ~10%% of "
                         "max_iters)")
    ap.add_argument("--seed", type=int, help="random_search / cmaes / spsa: RNG seed")
    ap.add_argument("--workers", type=int,
                    help="random_search / cmaes / spsa: parallel trial threads "
                         "(0/omit = auto; 1 = serial)")
    ap.add_argument("--pca", action="store_true",
                    help="after the fit, compute the principal components of the "
                         "metric's curvature at the optimum (O(N^2) extra evals)")
    ap.add_argument("--downsample", type=int, metavar="N",
                    help="INVERSION ONLY: re-derive params per trial on a buffer "
                         "downsampled Nx (area resample in linear working space) for "
                         "~Nx faster trials; vignette/film base stay full res and the "
                         "EMD is still measured full-res. Small param drift (validate "
                         "the fitted preset full-res). Omit/1 = off (current behavior)")
    ap.add_argument("--cross-validate", action="store_true", dest="cross_validate",
                    help="leave-one-roll-out cross-validation: run the configured "
                         "--method as the inner fit on each (all rolls minus one) "
                         "subset, score the fitted constants on the held-out roll vs "
                         "the current preset (the adopt/skip gate), and report each "
                         "constant's cross-fold stability. By default it does NOT fit "
                         "on all rolls; add --cv-final-fit for that. Needs >=2 rolls "
                         "and a search --method.")
    ap.add_argument("--cv-final-fit", action="store_true", dest="cv_final_fit",
                    help="cross-validation: ALSO fit once on ALL rolls after the folds "
                         "and write the adoptable fitted_preset.json (OFF by default — "
                         "the folds alone give the verdict + stability). Adopt only if "
                         "the verdict is ADOPT.")
    ap.add_argument("--set", dest="set_fit", action="append", metavar="KEY=VALUE",
                    help="set one fit knob of the config (repeatable; VALUE is read "
                         "as JSON when it parses, else as a string), e.g. "
                         "--set bw_prior_always=1")
    ap.add_argument("--base-preset", dest="base_preset", metavar="NAME",
                    help="calibrate ON TOP OF this tuning preset (its values for "
                         "every constant not being fitted — notably the upstream "
                         "stages); default: the feature's default preset. Same as "
                         "fit.base_preset in the config")
    ap.add_argument("--review", metavar="SESSION_DIR",
                    help="open the debug UI comparing fitted vs live for a session")
    ap.add_argument("--review-roll", help="roll id to review (default: first)")
    args = ap.parse_args()

    if args.review:
        adapter.review(args.review, args.review_roll)
        return 0

    config = load_config(adapter, args)
    if config["kind"] in adapter.pipelines:
        # a multi-session pipeline (its own process tree, its own session)
        try:
            return int(adapter.pipelines[config["kind"]](config) or 0)
        except KeyboardInterrupt:
            print("\nInterrupted — pipeline aborted.", file=sys.stderr, flush=True)
            os._exit(130)
    # CV mode is triggered by the CLI flag OR by `fit.cross_validate` in the config
    # (so a `--config inversion_cv.json` is self-contained).
    cv = getattr(args, "cross_validate", False) or config["fit"].get("cross_validate")
    try:
        if cv:
            run_cross_validation(adapter, config)
        else:
            run_session(adapter, config)
    except KeyboardInterrupt:
        sys.stdout.flush()
        sys.stderr.flush()
        print("\nInterrupted — calibration aborted (no session written).",
              file=sys.stderr, flush=True)
        os._exit(130)
    return 0
