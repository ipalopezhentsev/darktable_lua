"""Turn a darktable AutoNegadoctor session (its temp folder) into a ground-truth roll.

    uv run python auto_negadoctor/tests/add_gt_roll.py <session folder>
        [--roll ROLL_ID] [--session NAME] [--reviewed film_base,crop,look]

(also: the debug UI's Ground truth → "Save as ground-truth roll…", which calls
save_gt_roll on its own session). docs/adding_a_gt_roll.md.

A saved session re-opened in the debug UI (the calibration manager's Ground
truth tab) has Ground truth → "Save as new ground-truth session…" instead:
save_gt_session_as writes what the window shows as a new session of the same
roll, and restore_session puts the opened one back as snapshot_session saw it
when the window opened.

UNTOUCHED = APPROVED: the session records what you reviewed in it
(gt_session.json, default film base + crops + look). For a reviewed kind, a
frame you didn't touch counts as correct as the UI showed it — its stored auto
crop / auto look / the roll's film base is the ground truth
(run_quality_tests.gt_session_reviewed and the loaders there).

Puts the files where the calibrations read them:
  * <stem>.tif                  -> fixtures/rolls/<roll>/   HARD-LINKED (one copy
                                   on disk; a copy when the folders are on different
                                   drives). darktable never rewrites an export's
                                   TIFFs: a fresh export goes to a NEW temp folder.
  * exif_params.txt, source_paths.txt -> the same folder, merged per frame
  * every frame's <stem>_debug_nega.json (the settings shown) and
    <stem>_annotations.json (your edits; `{"stem": …}` for an untouched frame)
    + gt_session.json -> <roll>/<session>/   COPIED (the UI keeps rewriting its own)
What you reviewed also decides which calibrations use the roll
(run_quality_tests.roll_gt_kinds): only the film base -> only the film-base
calibrations (and the vignette check, which uses every roll). A second pass on
the same roll adds another session folder (the later one wins for what it
reviews); its TIFFs must match.
Finally prints check_gt_rolls' summary of the roll.
"""
import argparse
import collections
import json
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

TESTS = Path(__file__).resolve().parent
FIXTURES = TESTS / "fixtures"
ROLLS_DIR = FIXTURES / "rolls"
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# roll folders as the raws are filed: 2506-1, 2510-11-1, 2512-2601-1, 2404-06-1
ROLL_ID_RE = re.compile(r"\d{4}(-\d{2,4})*-\d+")
ANN, DBG = "_annotations.json", "_debug_nega.json"
MANIFEST = "gt_session.json"          # = run_quality_tests.GT_MANIFEST
REVIEW_KINDS = ("film_base", "crop", "look")   # = run_quality_tests.GT_REVIEW_KINDS


def _kv_lines(path):
    """{key: line} of a `key|…` text file, in file order."""
    out = collections.OrderedDict()
    if Path(path).is_file():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                out[line.split("|", 1)[0].strip()] = line.rstrip()
    return out


def guess_roll_id(session_dir):
    """The roll folder the raws sit in (from source_paths.txt): the nearest
    parent named like a roll id (2510-11-1), else the raws' own folder name."""
    srcs = [line.split("|", 1)[1] for line in _kv_lines(
        Path(session_dir) / "source_paths.txt").values() if "|" in line]
    votes = collections.Counter()
    for s in srcs:
        parts = Path(s.replace("\\", "/")).parent.parts
        hit = next((p for p in reversed(parts) if ROLL_ID_RE.fullmatch(p)), None)
        votes[hit or (parts[-1] if parts else "")] += 1
    best = votes.most_common(1)
    return best[0][0] if best and best[0][0] else None


def default_session_name(now=None):
    return "gt_" + (now or datetime.now()).strftime("%Y-%m-%d_%H%M")


def _reviewed(reviewed, film_base_only):
    kinds = {"film_base"} if film_base_only else set(reviewed or REVIEW_KINDS)
    bad = kinds - set(REVIEW_KINDS)
    if bad or not kinds:
        raise ValueError(f"reviewed must be some of {', '.join(REVIEW_KINDS)} "
                         f"(got {sorted(kinds) or 'nothing'})")
    return kinds


def plan_save(session_dir, roll_id, session_name, reviewed=None, film_base_only=False,
              stems=None, rolls_dir=None):
    """Check everything before touching a file. Returns the plan dict; raises
    ValueError with a readable reason otherwise."""
    src = Path(session_dir)
    for what, name in (("roll id", roll_id), ("session folder name", session_name)):
        if not name or not NAME_RE.fullmatch(name):
            raise ValueError(f"{what} {name!r}: use letters, digits, _ . - only")
    kinds = _reviewed(reviewed, film_base_only)
    roll = Path(rolls_dir or ROLLS_DIR) / roll_id
    tifs = {p.stem: p for p in sorted(src.glob("*.tif"))}
    if stems is not None:
        tifs = {s: p for s, p in tifs.items() if s in set(stems)}
    if not tifs:
        raise ValueError(f"no TIFF exports in {src}")
    if not (src / "exif_params.txt").is_file():
        raise ValueError(f"{src} has no exif_params.txt (the exposure compensation "
                         "needs it)")
    shown = [s for s in tifs if (src / f"{s}{DBG}").is_file()]
    if not shown:
        raise ValueError(f"no *{DBG} in {src} — open the roll in the debug UI "
                         "(AutoNegadoctor) first")
    sess = roll / session_name
    if sess.exists():
        raise ValueError(f"{sess} exists already — pick another session name")
    clash = [s for s, p in tifs.items() if (roll / p.name).exists()
             and (roll / p.name).stat().st_size != p.stat().st_size]
    if clash:
        raise ValueError(f"{roll} already holds DIFFERENT TIFFs for "
                         f"{', '.join(clash[:6])} — a re-export at another size? "
                         "Remove the old TIFFs first or use another roll id.")
    return {"src": src, "roll": roll, "session": sess, "tifs": tifs, "stems": shown,
            "edited": [s for s in shown if (src / f"{s}{ANN}").is_file()],
            "reviewed": sorted(kinds)}


def _write_session(src, sess, stems, reviewed, edited, origin):
    """Create the session folder `sess`: every frame's settings + marking copied
    from `src` (an empty marking for an untouched frame) + gt_session.json."""
    sess.mkdir(parents=True)
    for stem in stems:
        shutil.copy2(src / f"{stem}{DBG}", sess / f"{stem}{DBG}")
        ann = src / f"{stem}{ANN}"
        if ann.is_file():
            shutil.copy2(ann, sess / ann.name)
        else:      # untouched: an empty marking, so every frame shows up
            (sess / ann.name).write_text(json.dumps({"stem": stem}, indent=2) + "\n")
    (sess / MANIFEST).write_text(json.dumps({
        "reviewed": sorted(reviewed),
        "meaning": "for each reviewed kind, a frame without an edit is approved "
                   "as the UI showed it (its stored auto result is the ground "
                   "truth)",
        "saved": datetime.now().isoformat(timespec="seconds"),
        "frames": len(stems), "edited": edited,
        "from": origin}, indent=2) + "\n")


def save_gt_roll(session_dir, roll_id, session_name, reviewed=None,
                 film_base_only=False, stems=None, rolls_dir=None, log=print):
    """Do it (plan_save first). Returns a summary dict."""
    plan = plan_save(session_dir, roll_id, session_name, reviewed, film_base_only,
                     stems, rolls_dir)
    src, roll, sess = plan["src"], plan["roll"], plan["session"]
    roll.mkdir(parents=True, exist_ok=True)
    linked = copied = present = 0
    for stem, p in plan["tifs"].items():
        dst = roll / p.name
        if dst.exists():
            present += 1
            continue
        try:
            os.link(p, dst)
            linked += 1
        except OSError:
            shutil.copy2(p, dst)
            copied += 1
    for name in ("exif_params.txt", "source_paths.txt"):
        merged = _kv_lines(roll / name)
        new = _kv_lines(src / name)
        merged.update({k: v for k, v in new.items() if k in plan["tifs"]})
        if merged:
            (roll / name).write_text("\n".join(merged.values()) + "\n", encoding="utf-8")
    _write_session(src, sess, plan["stems"], plan["reviewed"],
                   len(plan["edited"]), str(src))
    out = {"roll": str(roll), "session": str(sess), "frames": len(plan["tifs"]),
           "shown": len(plan["stems"]), "edited": len(plan["edited"]),
           "reviewed": plan["reviewed"], "tifs_linked": linked,
           "tifs_copied": copied, "tifs_present": present}
    log(f"Saved {roll.name}: {len(plan['tifs'])} frame(s) "
        f"({linked} TIFF(s) hard-linked, {copied} copied, {present} already there); "
        f"session {sess.name}: {len(plan['edited'])} edited, "
        f"{len(plan['stems']) - len(plan['edited'])} untouched = approved for "
        f"{', '.join(plan['reviewed'])}")
    return out


# -- a saved session re-opened in the debug UI (the manager's Ground truth tab) ----
def gt_session_roll(session_dir, rolls_dir=None):
    """(roll folder, session name) when `session_dir` is a saved ground-truth
    session — it holds gt_session.json, or sits at <rolls>/<roll>/<session>/
    (a legacy one) — else None."""
    d = Path(session_dir).resolve()
    if (d / MANIFEST).is_file():
        return d.parent, d.name
    try:
        rel = d.relative_to(Path(rolls_dir or ROLLS_DIR).resolve()).parts
    except ValueError:
        return None
    return (d.parent, d.name) if len(rel) == 2 else None


def session_reviewed(session_dir):
    """What a saved session declares reviewed (gt_session.json), or None for a
    legacy session / an unreadable manifest."""
    try:
        man = json.loads((Path(session_dir) / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rev = man.get("reviewed") if isinstance(man, dict) else None
    return [k for k in rev if k in REVIEW_KINDS] if isinstance(rev, list) else None


def _has_edits(path):
    """A marking file that holds an actual edit (not just `{"stem": …}` or the
    UI's empty containers)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return any(v for k, v in data.items() if k != "stem") if isinstance(data, dict) else False


def save_gt_session_as(session_dir, session_name, reviewed=None, stems=None,
                       log=print):
    """Save an opened ground-truth session, as it is on disk NOW, as a NEW session
    of the same roll (<roll>/<session_name>/): every frame's settings + marking
    and a fresh gt_session.json. The roll folder already holds the TIFFs + EXIF.
    The source session is not touched here (the debug UI puts it back with
    restore_session). Returns a summary dict."""
    src = Path(session_dir)
    got = gt_session_roll(src)
    if got is None:
        raise ValueError(f"{src} is not a saved ground-truth session")
    roll, old = got
    if not session_name or not NAME_RE.fullmatch(session_name):
        raise ValueError(f"session folder name {session_name!r}: use letters, "
                         "digits, _ . - only")
    kinds = _reviewed(reviewed, False)
    sess = roll / session_name
    if sess.exists():
        raise ValueError(f"{sess} exists already — pick another session name")
    shown = sorted(p.name[:-len(DBG)] for p in src.glob(f"*{DBG}"))
    if stems is not None:
        shown = [s for s in shown if s in set(stems)]
    if not shown:
        raise ValueError(f"no *{DBG} in {src}")
    edited = [s for s in shown if _has_edits(src / f"{s}{ANN}")]
    _write_session(src, sess, shown, kinds, len(edited), f"{roll.name}/{old}")
    log(f"Saved {roll.name}/{sess.name} from {old}: {len(shown)} frame(s), "
        f"{len(edited)} edited, {len(shown) - len(edited)} untouched = approved "
        f"for {', '.join(sorted(kinds))}")
    return {"roll": str(roll), "session": str(sess), "from": old,
            "frames": len(shown), "edited": len(edited), "reviewed": sorted(kinds)}


def _is_session_file(name):
    return name.endswith(ANN) or name.endswith(DBG) or name == MANIFEST


def snapshot_session(session_dir):
    """{file name: bytes} of a session folder's settings, markings and manifest,
    to put the folder back later with restore_session."""
    return {p.name: p.read_bytes() for p in Path(session_dir).iterdir()
            if p.is_file() and _is_session_file(p.name)}


def restore_session(session_dir, snap):
    """Put a session folder's settings, markings and manifest back as
    snapshot_session saw them: rewrite the changed files, delete the ones made
    since. Other files (debug_report.txt) are left alone. Returns how many files
    changed."""
    d = Path(session_dir)
    changed = 0
    for p in list(d.iterdir()):
        if p.is_file() and _is_session_file(p.name) and p.name not in snap:
            p.unlink()
            changed += 1
    for name, data in snap.items():
        p = d / name
        if not p.is_file() or p.read_bytes() != data:
            p.write_bytes(data)
            changed += 1
    return changed


def check_text(roll_id):
    """check_gt_rolls' summary of one roll, as text."""
    import contextlib
    import io
    sys.path.insert(0, str(TESTS))
    import check_gt_rolls
    import run_quality_tests as rqt
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for r in rqt.discover_rolls():
            if r["id"] == roll_id:
                check_gt_rolls.check_roll(r)
    return buf.getvalue().strip()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session_dir", help="the darktable temp folder "
                                        "(%%TEMP%%\\darktable_autonegadoctor_<n>)")
    ap.add_argument("--roll", help="roll id (default: guessed from the raws' folder)")
    ap.add_argument("--session", default=None,
                    help="session subfolder name (default gt_<date>_<time>)")
    ap.add_argument("--reviewed", default=",".join(REVIEW_KINDS),
                    help="what you reviewed in this session, comma-separated "
                         "(untouched frames count as correct for these); "
                         "default film_base,crop,look")
    ap.add_argument("--film-base-only", action="store_true",
                    help="= --reviewed film_base (only the film-base calibrations "
                         "use the roll)")
    args = ap.parse_args(argv)
    roll_id = args.roll or guess_roll_id(args.session_dir)
    if not roll_id:
        print("error: can't guess the roll id — pass --roll")
        return 1
    try:
        res = save_gt_roll(args.session_dir, roll_id,
                           args.session or default_session_name(),
                           reviewed=[k.strip() for k in args.reviewed.split(",")
                                     if k.strip()],
                           film_base_only=args.film_base_only)
    except ValueError as ex:
        print(f"error: {ex}")
        return 1
    print(check_text(roll_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
