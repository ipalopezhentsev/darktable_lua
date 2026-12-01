"""Turn a darktable AutoNegadoctor session (its temp folder) into a ground-truth roll.

    uv run python auto_negadoctor/tests/add_gt_roll.py <session folder>
        [--roll ROLL_ID] [--session NAME] [--reviewed film_base,crop,look]

(also: the debug UI's Ground truth → "Save as ground-truth roll…", which calls
save_gt_roll on its own session). docs/adding_a_gt_roll.md.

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
Only the film base reviewed -> fixtures/film_base_rolls/ (only the film-base
calibrations read it). A second pass on the same roll adds another session
folder (the later one wins for what it reviews); its TIFFs must match.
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
FILM_BASE_ROLLS_DIR = FIXTURES / "film_base_rolls"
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
    fb_only = not ({"crop", "look"} & kinds)
    root = Path(rolls_dir) if rolls_dir else (FILM_BASE_ROLLS_DIR if fb_only
                                              else ROLLS_DIR)
    roll = root / roll_id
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
    other = (ROLLS_DIR if root == FILM_BASE_ROLLS_DIR else FILM_BASE_ROLLS_DIR) / roll_id
    return {"src": src, "roll": roll, "session": sess, "tifs": tifs, "stems": shown,
            "edited": [s for s in shown if (src / f"{s}{ANN}").is_file()],
            "reviewed": sorted(kinds), "film_base_only": fb_only,
            "also_in_other": other.is_dir() and rolls_dir is None}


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
    sess.mkdir(parents=True)
    for stem in plan["stems"]:
        shutil.copy2(src / f"{stem}{DBG}", sess / f"{stem}{DBG}")
        ann = src / f"{stem}{ANN}"
        if ann.is_file():
            shutil.copy2(ann, sess / ann.name)
        else:      # untouched: an empty marking, so every frame shows up
            (sess / ann.name).write_text(json.dumps({"stem": stem}, indent=2) + "\n")
    (sess / MANIFEST).write_text(json.dumps({
        "reviewed": plan["reviewed"],
        "meaning": "for each reviewed kind, a frame without an edit is approved "
                   "as the UI showed it (its stored auto result is the ground "
                   "truth)",
        "saved": datetime.now().isoformat(timespec="seconds"),
        "frames": len(plan["stems"]), "edited": len(plan["edited"]),
        "from": str(src)}, indent=2) + "\n")
    out = {"roll": str(roll), "session": str(sess), "frames": len(plan["tifs"]),
           "shown": len(plan["stems"]), "edited": len(plan["edited"]),
           "reviewed": plan["reviewed"], "tifs_linked": linked,
           "tifs_copied": copied, "tifs_present": present}
    log(f"Saved {roll.name}: {len(plan['tifs'])} frame(s) "
        f"({linked} TIFF(s) hard-linked, {copied} copied, {present} already there); "
        f"session {sess.name}: {len(plan['edited'])} edited, "
        f"{len(plan['stems']) - len(plan['edited'])} untouched = approved for "
        f"{', '.join(plan['reviewed'])}")
    if plan["also_in_other"]:
        log(f"note: a roll {roll_id} also exists under "
            f"{'film_base_rolls' if not plan['film_base_only'] else 'rolls'}/ "
            "— keep one")
    return out


def check_text(roll_id, film_base_only=False):
    """check_gt_rolls' summary of one roll, as text."""
    import contextlib
    import io
    sys.path.insert(0, str(TESTS))
    import check_gt_rolls
    import run_quality_tests as rqt
    rolls = (rqt.discover_film_base_rolls() if film_base_only else rqt.discover_rolls())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for r in rolls:
            if r["id"] == roll_id:
                check_gt_rolls.check_roll(r, film_base_only)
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
                    help="= --reviewed film_base (-> fixtures/film_base_rolls/)")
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
    print(check_text(roll_id, res["reviewed"] == ["film_base"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
