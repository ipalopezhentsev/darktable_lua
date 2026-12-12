"""Held-out baselines for the NN trainers' leave-one-roll-out verdicts.

Every verdict compares a retrain with the base preset's OWN stage, which is
usually an adopted model (since 2026-12-04). On a roll that model was TRAINED on,
scoring it live is IN-SAMPLE, and a held-out retrain almost never beats an
in-sample score: the B&W mono crop scored 0.46 on its own training rolls but
~1.3 held out. After any upstream change (e.g. a re-fitted vignette) the old
model can't be kept either, so retrain_chain stopped at every step.

So (user decision 2026-12-05) on a roll the base model was trained on, the
baseline is that model's own HELD-OUT result for the roll, as recorded in the
calibration session it was trained in (that session's leave-one-roll-out fold).
Rolls it never saw are scored live, as before. A recorded number was measured on
that session's upstream stages and ground truth; each report names the session
and keeps the live in-sample number beside it.

The training session is found by content: a session whose `model/` holds a
byte-identical weights file (adopting copies the folder; model.json may be
rewritten later — e.g. upstream digests — but the weights never are). Several
sessions can share weights (a `bw_prior` session re-saves the same network):
the first one holding the needed held-out results wins. A B&W prior carried
over from an older model is the exception: its record is in the session named
by `bw_prior_session` (see `recorded`).

A recorded result is only valid while the roll's GROUND TRUTH is unchanged: the
user re-saved 2510-11-1 after nn_direct_01Dec2026 was trained, and the verdict
then compared against a number measured on the old ground truth. So every fold
record carries `gt_digest` (sessions since 2026-12-05: a digest of what that
trainer learns + scores from the roll's ground truth, `gt_digest()`), and a
record whose digest differs from the roll's ground truth NOW is not used — the
live score stays the baseline (`stale_reason`, reported with ‡). Older records
carry no digest: the models adopted 2026-12-05 got one backfilled into their
model.json (`heldout_gt_digests`: their ground truth was unchanged since their
training sessions); any other record without one is trusted, as before.

The direct inversion's digest hashes the PICTURE it trains on (2026-12-09,
"2:…"): each frame's GT params as the trainer renders them, whether it has a
`shown` record, and the crop it is scored over — not the explicit edits + the
stored settings they combine with, which change when a session moves onto
another preset with the picture unchanged (the approved values become overrides).
A record made with the older formula (no "2:") is compared with the same
ground truth's digest by that formula (`.legacy` of the digest). The
orientation trainer's digest (2026-12-10) hashes each frame's approved turn +
the approved picture it turns.

Since 2026-12-10 a stale (or any) recorded number gives way to the base model's
KEPT FOLD MODEL scored on today's ground truth (§) — see "KEPT FOLD MODELS"
below; the recorded number (†) and the live score (‡) remain the fallbacks.
"""

import hashlib
import json
from pathlib import Path

CALIB_DIR = Path(__file__).resolve().parent / "calibrations"


WEIGHT_FILES = ("weights.npz", "weights.pt")


def training_sessions(model_dir):
    """Calibration session folders whose model/ holds the same weights as the
    model folder `model_dir` (the stage preset's recorded session first, then
    newest first)."""
    if model_dir is None:
        return []
    md = Path(model_dir)
    wf = next((md / f for f in WEIGHT_FILES if (md / f).is_file()), None)
    if wf is None:
        return []
    data = wf.read_bytes()
    cands = []
    # fast path: the stage preset beside the folder names its session
    stage_json = md.with_suffix(".json")
    if stage_json.is_file():
        try:
            meta = json.loads(stage_json.read_text(encoding="utf-8")).get("_meta") or {}
        except (OSError, ValueError):
            meta = {}
        if meta.get("session"):
            cands.append(CALIB_DIR / meta["session"])
    if CALIB_DIR.is_dir():          # read-only scan, newest first
        cands += sorted((d for d in CALIB_DIR.iterdir() if d.is_dir()),
                        key=lambda d: d.name, reverse=True)
    out, seen = [], set()
    for d in cands:
        f = d / "model" / wf.name
        if d.name in seen or not f.is_file():
            continue
        seen.add(d.name)
        if f.stat().st_size == len(data) and f.read_bytes() == data:
            out.append(d)
    return out


# the parts of convert_legacy_gt.fingerprint each trainer learns + scores on:
# the crop = the crops; the direct inversion = the look edits + the stored
# settings they render from + the crop it is scored over; the film base = the
# approved base
GT_PARTS = {"crop_nn": ("crops",), "nn_direct": ("look", "base", "crops"),
            "film_base_nn": ("film_base",)}


class Digest(str):
    """A ground-truth digest; `legacy` = the same ground truth's digest by the
    formula an older record was made with (None: the formula never changed)."""
    legacy = None


def _sha(part):
    return hashlib.sha256(json.dumps(part, sort_keys=True, default=str)
                          .encode()).hexdigest()[:16]


def _picture_part(fixtures):
    """What the direct inversion trains + scores on (nn_direct_dataset): each
    look frame's GT params (a frame without stored settings: its explicit
    edits — the live model stands in for the rest there), whether it has a
    `shown` record (a B&W GT without one is re-neutralized), and the crops."""
    import run_quality_tests as rqt
    gt, base = rqt._load_ground_truth(fixtures), rqt._load_gt_base(fixtures)
    pic = {}
    for s, g in gt.items():
        if base.get(s) is not None:
            p = rqt.gt_params_for_frame(None, g, base[s])
        else:
            p = {"edits": {k: v for k, v in g.items() if k != "session"}}
        pic[s] = {"params": p, "shown": bool(g.get("shown"))}
    return {"crops": rqt._load_gt_crops(fixtures), "picture": pic}


def _orientation_part(fixtures):
    """What the orientation trainer reads (orientation_nn_dataset): per frame
    the approved turn + the approved picture it turns (the `shown` record's
    params, crop and vignette)."""
    import run_quality_tests as rqt
    files = {(Path(f).parent.name, Path(f).name): Path(f) for f in fixtures}
    out = {}
    for stem, g in rqt._load_gt_orientation(fixtures).items():
        f = files.get((g["session"], f"{stem}_annotations.json"))
        try:
            rec = rqt.shown_record(json.loads(f.read_text())) if f else None
        except (OSError, ValueError):
            rec = None
        rec = rec or {}
        out[stem] = {"turn": g["turn"],
                     "picture": {k: rec.get(k) for k in ("params", "crop", "vignette")}}
    return out


def gt_digest(fixtures, key):
    """Digest of what trainer `key` reads from one roll's ground truth (its
    annotation files `fixtures`)."""
    if key == "orientation_nn":
        return _sha(_orientation_part(fixtures))
    import convert_legacy_gt as clg
    fp = clg.fingerprint(fixtures)
    v1 = _sha({k: fp.get(k) for k in GT_PARTS[key]})
    if key != "nn_direct":
        return v1
    d = Digest("2:" + _sha(_picture_part(fixtures)))
    d.legacy = v1
    return d


def gt_digests(rolls, key):
    """{roll id: gt_digest} for the rolls (discover_rolls dicts) that carry
    ground-truth files; a roll without (a test's stand-in) is left out."""
    return {r["id"]: gt_digest(r["fixtures"], key) for r in rolls
            if r.get("fixtures")}


def stale_reason(record, roll, now, model=None):
    """Why a recorded held-out result can't stand for `roll` any more, or None.
    `now` = the roll's gt_digest today (None: can't tell -> trusted). The record's
    own `gt_digest` decides, else the model's backfilled `heldout_gt_digests`;
    neither (an older session) -> trusted."""
    if not now:
        return None
    meta = getattr(model, "meta", None) or {}
    then = (record or {}).get("gt_digest") or \
        (meta.get("heldout_gt_digests") or {}).get(roll)
    if not then:
        return None
    if not str(then).startswith("2:") and getattr(now, "legacy", None):
        now = now.legacy            # a record made with the older formula
    if then == now:
        return None
    return (f"its ground truth changed since that session (digest {then} -> "
            f"{now})")


def stale_lines(folds):
    """Report lines for the folds whose recorded baseline was refused as stale
    (fold["base_stale"] = "<session>: <why>")."""
    st = [(f["roll"], f["base_stale"]) for f in folds or [] if f.get("base_stale")]
    if not st:
        return []
    out = ["‡ recorded held-out result NOT used: the roll's ground truth changed "
           "since the base model's training session, so its baseline is the live "
           "score:", ""]
    out += [f"- {roll}: {why}" for roll, why in st]
    return out + [""]


def _results(session):
    try:
        return json.loads((session / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _fold_list(res, key, bw=False):
    """The leave-one-roll-out fold records in a session's results (key as in
    `recorded`)."""
    if key == "nn_direct" and bw:
        nd = res.get("nn_direct") or {}
        return nd.get("bw_folds") or (nd.get("bw") or {}).get("folds") or []
    if key == "film_base_nn":
        fb = res.get("film_base_nn") or {}
        folds = fb.get("folds")
        if folds is None and res.get("verdict"):
            # sessions before 2026-12-05 kept the out-of-fold records as
            # per_frame (one per roll) — only when cross-validation ran
            folds = res.get("per_frame") or []
        return folds or []
    return (res.get(key) or {}).get("folds") or []


def recorded_fold_rolls(session_dir, key, bw=False):
    """The rolls a recorded session has leave-one-roll-out fold records for
    (key as in `recorded`) — what a refold of it must rebuild, and no more."""
    return {f.get("roll") for f in _fold_list(_results(Path(session_dir)), key, bw)
            if isinstance(f, dict) and f.get("roll")}


def _sessions_of(model, key, bw=False):
    """The sessions `model` was trained in (a carried B&W prior: the session
    holding that prior's record, `bw_prior_session`)."""
    meta = getattr(model, "meta", None) or {}
    if key == "nn_direct" and bw and meta.get("bw_prior_session"):
        return [CALIB_DIR / meta["bw_prior_session"]]
    return training_sessions(getattr(model, "path", None))


def recorded(model, key, bw=False):
    """(session name, {roll: held-out record}) for the rolls `model` was trained
    on, from its training session's leave-one-roll-out results; (None, {}) when
    that session or its held-out results can't be found.

    key: the trainer's results key — "crop_nn" (folds: objective …),
    "nn_direct" (folds: median_total, over_clip; bw=True: the B&W prior's
    folds) or "film_base_nn" (one record per roll: error_d, right, stem,
    gt_source).

    A B&W prior CARRIED over from an older model (its own retrain lost the B&W
    verdict; since 2026-12-07) names the session its held-out result is in,
    `bw_prior_session`: the sessions holding this model's weights recorded the
    prior that was NOT written."""
    meta = getattr(model, "meta", None) or {}
    for s in _sessions_of(model, key, bw):
        folds = _fold_list(_results(s), key, bw)
        if key == "nn_direct" and bw:
            trained = set(meta.get("bw_prior_rolls")
                          or [f.get("roll") for f in folds])
        else:
            trained = set(meta.get("trained_on_rolls") or [])
        rec = {f["roll"]: f for f in folds
               if isinstance(f, dict) and f.get("roll") in trained}
        if rec:
            return s.name, rec
    return None, {}


# ---------------------------------------------------------------------------
# KEPT FOLD MODELS (user, 2026-12-10). A recorded held-out number goes stale when
# the roll's ground truth changes; the live score is no substitute (in-sample:
# the base model trained on the roll — and a GT re-saved ON the base preset
# starts from that model's own pictures, so it wins every roll). The user's rule:
# score the old and the new model on the NEW ground truth — both held out. So
# every cross-validated session keeps each fold's model (`folds/<roll>/`; a B&W
# prior fold keeps its `prior_bw` in its record), and a verdict scores the base
# model's fold model for a roll — trained WITHOUT that roll — on the roll's
# CURRENT ground truth and upstream (the trainers' `_heldout_baselines`, marked
# §). A session from before keeps no fold models: method `refold` rebuilds them
# (training is deterministic) from the session's own config and the ground
# truth AS IT WAS then (run_quality_tests.roll_as_of), verified by the GT
# digests it recorded.
# ---------------------------------------------------------------------------

FOLDS_DIR = "folds"


def fold_dir(session_dir, roll):
    """Where a session keeps the fold model that held `roll` out."""
    return Path(session_dir) / FOLDS_DIR / roll


def _kept(rec, bw):
    return isinstance(rec, dict) and bool(rec.get("prior_bw") if bw
                                          else rec.get("fold_model"))


def reproductions(session_name):
    """Sessions that REBUILT `session_name`'s fold models (method refold) on the
    ground truth it had — verified (`reproduction.gt_match`) — newest first."""
    out = []
    if not CALIB_DIR.is_dir():
        return out
    for d in sorted((d for d in CALIB_DIR.iterdir() if d.is_dir()),
                    key=lambda d: d.name, reverse=True):
        try:
            fit = json.loads((d / "config.json").read_text(encoding="utf-8")) \
                .get("fit") or {}
        except (OSError, ValueError):
            continue
        if fit.get("method") != "refold" or fit.get("session") != session_name:
            continue
        if (_results(d).get("reproduction") or {}).get("gt_match"):
            out.append(d)
    return out


def fold_source(model, key, bw=False):
    """(session name, {roll: fold record}) — the KEPT fold models of the session
    `model` was trained in: each record names its model folder (`fold_model`,
    relative to the session) or, for a B&W prior fold, carries its `prior_bw`.
    That session itself when it kept them (every cross-validated session since
    2026-12-10), else the newest session that rebuilt them (`reproductions`).
    (None, {}) when neither exists."""
    for s in _sessions_of(model, key, bw):
        for cand in [s] + reproductions(s.name):
            rec = {f["roll"]: f for f in _fold_list(_results(cand), key, bw)
                   if _kept(f, bw) and f.get("roll")}
            if rec:
                return cand.name, rec
    return None, {}


def fold_model_dir(session_name, record):
    """The folder of a kept fold model (a `fold_source` record)."""
    return CALIB_DIR / session_name / record["fold_model"]


def mark(rec):
    """The fold-table marker of a baseline: § = the base model's fold model on
    today's ground truth, † = its recorded held-out result."""
    return " §" if rec.get("base_refold") else " †" if rec.get("base_from") else ""


def refold_lines(folds):
    """Report lines for the folds whose baseline is the base model's own fold
    model re-scored on today's ground truth (fold["base_refold"] = its session,
    fold["base_refold_live"] = the live in-sample score it replaced)."""
    rf = [f for f in folds or [] if f.get("base_refold")]
    if not rf:
        return []
    out = ["§ held-out baseline on TODAY's ground truth: the base model's own fold "
           "model for the roll (trained WITHOUT it) scored on the roll's current "
           "ground truth and upstream — the same question the retrain answers:", ""]
    out += [f"- {f['roll']}: fold model from `{f['base_refold']}` (live in-sample "
            f"{f.get('base_refold_live')})" for f in rf]
    return out + [""]


def refold_setup(fit, kind):
    """Method `refold` of a trainer: rebuild the fold models of the recorded
    cross-validated session `fit["session"]`. Returns (its folder, its fit made a
    cross-validation-only run — no final model —, the rolls with their ground
    truth AS OF the session's start). It runs on the session's own base preset
    (a different `base_preset` is refused)."""
    name = str(fit.get("session") or "").strip()
    if not name:
        raise ValueError("refold needs `session`: the cross-validated calibration "
                         "session whose fold models to rebuild")
    sdir = CALIB_DIR / name
    try:
        cfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"no calibration session {name!r} ({e})") from e
    if cfg.get("kind") != kind:
        raise ValueError(f"{name} is a {cfg.get('kind')} session, not {kind}")
    old = dict(cfg.get("fit") or {})
    if old.get("method", "train") != "train" or not old.get("cross_validate"):
        raise ValueError(f"{name} did not train with cross-validation: it has no "
                         "fold models to rebuild")
    old_bp = old.get("base_preset") or cfg.get("base_preset") or ""
    bp = fit.get("base_preset") or ""
    if bp and bp != old_bp:
        raise ValueError(f"refold runs on {name}'s own base preset {old_bp!r}, "
                         f"not {bp!r}")
    import auto_negadoctor as an
    if old_bp and an.DEFAULT_PRESET != old_bp:
        # the analysis loaded another preset: run it through run_calibration.py,
        # which applies the session's base preset first
        raise ValueError(f"refold of {name} needs its base preset {old_bp!r}, but "
                         f"this process loaded {an.DEFAULT_PRESET!r} — run it via "
                         "run_calibration.py --config")
    old.update(method="train", cross_validate=True, cv_final_fit=False,
               base_preset=old_bp)
    import run_quality_tests as rqt
    by_id = {r["id"]: r for r in rqt.discover_rolls()}
    missing = [r for r in cfg.get("rolls") or [] if r not in by_id]
    if missing:
        raise ValueError(f"{name}'s rolls {missing} have no local TIFFs")
    when = cfg["created"]
    return sdir, old, [rqt.roll_as_of(by_id[r], when) for r in cfg["rolls"]]


def reproduction(sdir, key, value, folds, bw_folds=()):
    """A refold's rebuilt folds vs the session's recorded ones: per roll the
    recorded and rebuilt held-out `value` and whether the ground truth matched
    (the recorded `gt_digest`; a record without one: the value must reproduce
    within 1e-6). `gt_match` = every roll matched — only then do verdicts use
    the rebuilt fold models (`reproductions`)."""
    res = _results(Path(sdir))
    rows, ok_all, diffs = [], True, []
    for bw, new in ((False, folds), (True, bw_folds or ())):
        old = {f["roll"]: f for f in _fold_list(res, key, bw) if isinstance(f, dict)}
        for f in new:
            o = old.get(f["roll"])
            row = {"roll": f["roll"], "bw": bw, "now": f.get(value)}
            if o is None or o.get(value) is None:
                row.update(recorded=None, ok=False, why="no recorded fold")
            else:
                d = abs(float(f[value]) - float(o[value]))
                diffs.append(d)
                then = o.get("gt_digest")
                why = stale_reason(o, f["roll"], f.get("gt_digest"))
                ok = why is None and (bool(then) or d <= 1e-6)
                row.update(recorded=o[value], diff=d, ok=ok,
                           why=why or ("" if then else
                                       "no recorded digest" + ("" if ok else
                                                               ", value differs")))
            ok_all = ok_all and row["ok"]
            rows.append(row)
    return {"of": Path(sdir).name, "value": value, "rows": rows,
            "gt_match": bool(rows) and ok_all,
            "max_abs_diff": max(diffs) if diffs else None}


def reproduction_lines(rep, gt_as_of):
    """Report lines of a refold session."""
    out = [f"### Rebuilt the fold models of `{rep['of']}`\n",
           f"Its own config + base preset, the ground truth as of {gt_as_of}; "
           f"recorded vs rebuilt held-out `{rep['value']}` per roll:\n",
           "| roll | recorded | rebuilt | |Δ| | ground truth |", "|---|---|---|---|---|"]
    for r in rep["rows"]:
        rec = "-" if r.get("recorded") is None else f"{r['recorded']:.4f}"
        out.append(f"| {r['roll']}{' (B&W)' if r['bw'] else ''} | {rec} | "
                   f"{r['now']:.4f} | {r.get('diff', 0.0):.4f} | "
                   f"{'same' if r['ok'] else 'NOT the same'}"
                   f"{' — ' + r['why'] if r.get('why') else ''} |")
    out.append("")
    out.append("**" + ("The fold models stand for that session's: verdicts on its "
                       "model now score them on today's ground truth (§)."
                       if rep["gt_match"] else
                       "NOT used: the ground truth differs from what that session "
                       "had, so these are not its fold models.") + "**\n")
    return out


def frame_records(session_name, roll):
    """The per-frame held-out records of `roll` in a recorded session's
    results.json (a cross-validated session's per_frame = out-of-fold)."""
    res = _results(CALIB_DIR / session_name)
    return [r for r in res.get("per_frame") or []
            if isinstance(r, dict) and r.get("roll") == roll]


def note_lines(subs):
    """Report lines for the substitutions made: subs = [(roll, session, live)]."""
    if not subs:
        return []
    out = ["† held-out baseline: the base model was TRAINED on this roll, so its "
           "baseline is its own held-out result recorded in its training session "
           "(measured on that session's upstream stages + ground truth), not its "
           "in-sample score:", ""]
    for roll, sess, live in subs:
        out.append(f"- {roll}: from `{sess}` (live in-sample {live})")
    out.append("")
    return out
