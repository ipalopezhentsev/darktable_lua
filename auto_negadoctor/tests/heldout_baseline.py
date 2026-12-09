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
ground truth's digest by that formula (`.legacy` of the digest).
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


def gt_digest(fixtures, key):
    """Digest of what trainer `key` reads from one roll's ground truth (its
    annotation files `fixtures`)."""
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
    sessions = training_sessions(getattr(model, "path", None))
    if key == "nn_direct" and bw and meta.get("bw_prior_session"):
        sessions = [CALIB_DIR / meta["bw_prior_session"]]
    for s in sessions:
        res = _results(s)
        if key == "nn_direct" and bw:
            nd = res.get("nn_direct") or {}
            folds = nd.get("bw_folds") or (nd.get("bw") or {}).get("folds") or []
            trained = set(meta.get("bw_prior_rolls")
                          or [f.get("roll") for f in folds])
        elif key == "film_base_nn":
            fb = res.get("film_base_nn") or {}
            folds = fb.get("folds")
            if folds is None and res.get("verdict"):
                # sessions before 2026-12-05 kept the out-of-fold records as
                # per_frame (one per roll) — only when cross-validation ran
                folds = res.get("per_frame") or []
            folds = folds or []
            trained = set(meta.get("trained_on_rolls") or [])
        else:
            folds = (res.get(key) or {}).get("folds") or []
            trained = set(meta.get("trained_on_rolls") or [])
        rec = {f["roll"]: f for f in folds
               if isinstance(f, dict) and f.get("roll") in trained}
        if rec:
            return s.name, rec
    return None, {}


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
