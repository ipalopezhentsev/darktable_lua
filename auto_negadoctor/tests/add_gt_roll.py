"""Turn a darktable AutoNegadoctor session (its temp folder) into a ground-truth roll.

    uv run python auto_negadoctor/tests/add_gt_roll.py <session folder>
        [--roll ROLL_ID] [--session NAME] [--reviewed film_base,crop,look]

(also: the debug UI's Ground truth → "Save as ground-truth roll…", which calls
save_gt_roll on its own session). docs/adding_a_gt_roll.md.

A saved session is READ-ONLY (2026-12-09, the user): re-opened in the debug UI
(the calibration manager's Ground truth tab, or darktable's Apply From Folder)
the window edits a WORKING COPY of it in the temp folder (open_working_copy), and
Ground truth → "Save as new ground-truth session…" (save_gt_session_as) is the
only way to keep edits: it writes what the window shows as a new session of the
same roll. A working copy a crashed window left behind is offered back on the
next open (leftover_copies / recover_into).

UNTOUCHED = APPROVED: the session records what you reviewed in it
(gt_session.json, default film base + crops + look; the ORIENTATION only when
you tick it — you went through the frames' turns). For a reviewed kind, a
frame you didn't touch counts as correct as the UI showed it — its stored auto
crop / auto look / the roll's film base / the turn it showed is the ground truth
(run_quality_tests.gt_session_reviewed and the loaders there).

Puts the files where the calibrations read them:
  * <stem>.tif                  -> fixtures/rolls/<roll>/   HARD-LINKED (one copy
                                   on disk; a copy when the folders are on different
                                   drives). darktable never rewrites an export's
                                   TIFFs: a fresh export goes to a NEW temp folder.
  * exif_params.txt, source_paths.txt -> the same folder, merged per frame
  * every frame's <stem>_debug_nega.json (the settings shown) and
    <stem>_annotations.json (your edits; `{"stem": …}` for an untouched frame)
    + gt_session.json + orientation_state.txt (darktable's orientation of each
    frame at export) -> <roll>/<session>/   COPIED (the UI keeps rewriting its own)
What you reviewed also decides which calibrations use the roll
(run_quality_tests.roll_gt_kinds): only the film base -> only the film-base
calibrations (and the vignette check, which uses every roll). A second pass on
the same roll adds another session folder (the later one wins for what it
reviews); its TIFFs must match.
Finally prints check_gt_rolls' summary of the roll.
"""
import argparse
import collections
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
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
REVIEW_KINDS = ("film_base", "crop", "look", "orientation")  # = rqt.GT_REVIEW_KINDS
# what a save declares reviewed unless told otherwise: the orientation only when
# you actually went through the frames' turns (2026-12-09)
DEFAULT_REVIEWED = ("film_base", "crop", "look")
ORIENT_STATE = "orientation_state.txt"   # = orientation.STATE_FILE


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


def _same_tiff(a, b):
    """True when TIFF `b` already in the roll shows the same picture as export `a`:
    the same file (hard link), the same bytes, or the same decoded pixels (a
    re-export whose metadata alone changed). A same-SIZE file isn't enough: a
    re-export after mirroring the raw in darktable keeps the size, and saving
    the session then kept the old TIFFs, so the markings sat on a mirrored image
    (roll 2410-1, 2026-12-07)."""
    import filecmp
    try:
        if os.path.samefile(a, b):
            return True
    except OSError:
        pass
    if a.stat().st_size == b.stat().st_size and filecmp.cmp(a, b, shallow=False):
        return True
    import cv2
    import numpy as np
    pa = cv2.imread(str(a), cv2.IMREAD_UNCHANGED)
    pb = cv2.imread(str(b), cv2.IMREAD_UNCHANGED)
    if pa is None or pb is None:       # can't decode: the bytes decide (they differ)
        return False
    return pa.shape == pb.shape and pa.dtype == pb.dtype and np.array_equal(pa, pb)


def _reviewed(reviewed, film_base_only):
    kinds = {"film_base"} if film_base_only else set(reviewed or DEFAULT_REVIEWED)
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
             and not _same_tiff(p, roll / p.name)]
    if clash:
        raise ValueError(
            f"{roll} already holds DIFFERENT TIFFs for {', '.join(clash[:6])}"
            f"{' …' if len(clash) > 6 else ''} ({len(clash)} of {len(tifs)}) — a "
            "re-export at another size, orientation or crop? Your markings are on "
            "THIS export, and the roll's older sessions on the TIFFs already "
            "there. Move the old TIFFs out first (then the older sessions no "
            "longer match them) or use another roll id.")
    return {"src": src, "roll": roll, "session": sess, "tifs": tifs, "stems": shown,
            "edited": [s for s in shown if _has_edits(src / f"{s}{ANN}")],
            "reviewed": sorted(kinds)}


def _write_session(src, sess, stems, reviewed, edited, origin, shown=None):
    """Create the session folder `sess`: every frame's settings + marking copied
    from `src` (an empty marking for an untouched frame) + gt_session.json.
    `shown` ({stem: record}, the debug UI's _shown_records): what each frame
    shows, written into its marking as `shown` — the picture calibration trains
    on (run_quality_tests reads it first)."""
    sess.mkdir(parents=True)
    shown = shown or {}
    for stem in stems:
        shutil.copy2(src / f"{stem}{DBG}", sess / f"{stem}{DBG}")
        ann = src / f"{stem}{ANN}"
        if stem in shown:
            try:
                data = (json.loads(ann.read_text(encoding="utf-8"))
                        if ann.is_file() else {})
            except ValueError:
                data = {}
            data = data if isinstance(data, dict) else {}
            data.setdefault("stem", stem)
            data["shown"] = shown[stem]
            (sess / ann.name).write_text(json.dumps(data, indent=2) + "\n")
        elif ann.is_file():
            shutil.copy2(ann, sess / ann.name)
        else:      # untouched: an empty marking, so every frame shows up
            (sess / ann.name).write_text(json.dumps({"stem": stem}, indent=2) + "\n")
    # darktable's orientation of each frame at export (the turns are relative
    # to the exported TIFF): the lines of the frames saved
    orient = _kv_lines(src / ORIENT_STATE)
    lines = [orient[s] for s in stems if s in orient]
    if lines:
        (sess / ORIENT_STATE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (sess / MANIFEST).write_text(json.dumps({
        "reviewed": sorted(reviewed),
        "meaning": "for each reviewed kind, a frame without an edit is approved "
                   "as the UI showed it (its stored auto result is the ground "
                   "truth)",
        "saved": datetime.now().isoformat(timespec="seconds"),
        "frames": len(stems), "edited": edited,
        "from": origin}, indent=2) + "\n")


def save_gt_roll(session_dir, roll_id, session_name, reviewed=None,
                 film_base_only=False, stems=None, rolls_dir=None, log=print,
                 shown=None):
    """Do it (plan_save first). `shown`: see _write_session. Returns a summary
    dict."""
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
                   len(plan["edited"]), str(src), shown=shown)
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
    (a legacy one) — else None. The debug UI's working copy of one (it holds
    WORK_META) is not: it tells its source session apart only through that
    file."""
    d = Path(session_dir).resolve()
    if (d / WORK_META).is_file():
        return None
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


# keys of a marking file that are not edits: the frame's name and the record of
# what it shows (the debug UI's _shown_record)
NOT_EDITS = ("stem", "shown")


def _has_edits(path):
    """A marking file that holds an actual edit (not just `{"stem": …}`, the
    UI's empty containers or the record of what the frame shows)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (any(v for k, v in data.items() if k not in NOT_EDITS)
            if isinstance(data, dict) else False)


def save_gt_session_as(session_dir, session_name, reviewed=None, stems=None,
                       log=print, shown=None, source=None):
    """Save a ground-truth session's files as they are on disk NOW as a NEW
    session of the same roll (<roll>/<session_name>/): every frame's settings +
    marking and a fresh gt_session.json. The roll folder already holds the TIFFs
    + EXIF. `session_dir` holds the files: the saved session itself, or the
    debug UI's working copy of `source` (the saved session it came from — that
    names the roll). Nothing is written to either. `shown`: see _write_session.
    Returns a summary dict."""
    src = Path(session_dir)
    got = gt_session_roll(source if source is not None else src)
    if got is None:
        raise ValueError(f"{source or src} is not a saved ground-truth session")
    roll, old = got
    if not session_name or not NAME_RE.fullmatch(session_name):
        raise ValueError(f"session folder name {session_name!r}: use letters, "
                         "digits, _ . - only")
    kinds = _reviewed(reviewed, False)
    sess = roll / session_name
    if sess.exists():
        raise ValueError(f"{sess} exists already — pick another session name")
    frames = sorted(p.name[:-len(DBG)] for p in src.glob(f"*{DBG}"))
    if stems is not None:
        frames = [s for s in frames if s in set(stems)]
    if not frames:
        raise ValueError(f"no *{DBG} in {src}")
    edited = [s for s in frames if _has_edits(src / f"{s}{ANN}")]
    _write_session(src, sess, frames, kinds, len(edited), f"{roll.name}/{old}",
                   shown=shown)
    log(f"Saved {roll.name}/{sess.name} from {old}: {len(frames)} frame(s), "
        f"{len(edited)} edited, {len(frames) - len(edited)} untouched = approved "
        f"for {', '.join(sorted(kinds))}")
    return {"roll": str(roll), "session": str(sess), "from": old,
            "frames": len(frames), "edited": len(edited), "reviewed": sorted(kinds)}


def _is_session_file(name):
    return (name.endswith(ANN) or name.endswith(DBG)
            or name in (MANIFEST, ORIENT_STATE))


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


# -- a saved session is READ-ONLY: the debug UI edits a working copy ------------
# (2026-12-09, the user: closing the window without "Save as new …" used to keep
# the edits IN the opened session — every edit auto-saved into it — so the ground
# truth the models were trained on changed under them, its manifest still
# describing the old state.)
WORK_ROOT = Path(tempfile.gettempdir()) / "negadoctor_gt_edit"
WORK_META = ".gt_work.json"


def session_state(session_dir):
    """{file name: digest} of what an edit changes in a session's files: the
    settings, the manifest and the markings — without a marking's `shown` record
    (derived from the rest) and its empty containers (no edit), so a re-save of
    an unchanged frame is no change."""
    out = {}
    for p in sorted(Path(session_dir).iterdir()):
        if not (p.is_file() and _is_session_file(p.name)):
            continue
        raw = p.read_bytes()
        try:
            data = json.loads(raw)
        except ValueError:
            data = None
        if isinstance(data, dict):
            if p.name.endswith(ANN):
                data = {k: v for k, v in data.items()
                        if k != "shown" and v not in ({}, [], None, "")}
            raw = json.dumps(data, sort_keys=True).encode()
        out[p.name] = hashlib.sha256(raw).hexdigest()[:16]
    return out


def _work_meta(work):
    try:
        meta = json.loads((Path(work) / WORK_META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def _write_work_meta(work, meta):
    (Path(work) / WORK_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def open_working_copy(session_dir, root=None):
    """A fresh working copy of saved session `session_dir` for the debug UI to
    edit: its settings, markings and manifest copied into a new folder under
    `root` (default WORK_ROOT) + .gt_work.json (the source, this process, the
    state it started from). Returns the folder."""
    src = Path(session_dir).resolve()
    roll, name = gt_session_roll(src) or (src.parent, src.name)
    root = Path(root or WORK_ROOT)
    for attempt in range(5):
        root.mkdir(parents=True, exist_ok=True)
        try:
            work = Path(tempfile.mkdtemp(prefix=f"{roll.name}__{name}__", dir=root))
            break
        except FileNotFoundError:   # another window removed the empty root
            if attempt == 4:        # (discard_working_copy) just now: again
                raise
    for p in src.iterdir():
        if p.is_file() and _is_session_file(p.name):
            shutil.copy2(p, work / p.name)
    _write_work_meta(work, {"source": str(src), "pid": os.getpid(),
                            "opened": datetime.now().isoformat(timespec="seconds"),
                            "baseline": session_state(work)})
    return work


def set_baseline(work):
    """What the working copy holds now counts as unchanged (after the debug UI
    moved it off a deleted model by itself, which is no edit of yours)."""
    meta = _work_meta(work) or {}
    meta["baseline"] = session_state(work)
    _write_work_meta(work, meta)


def work_changed(work):
    """The working copy's files differ from what it started from (or its last
    set_baseline): there is something to save."""
    meta = _work_meta(work)
    return meta is None or session_state(work) != meta.get("baseline")


def changed_frames(work):
    """Names of the frames whose files differ from the working copy's start."""
    meta = _work_meta(work) or {}
    base, now = meta.get("baseline") or {}, session_state(work)
    names = {n for n in set(base) | set(now) if base.get(n) != now.get(n)}
    return sorted({n[:-len(ANN)] if n.endswith(ANN) else
                   n[:-len(DBG)] if n.endswith(DBG) else n for n in names})


def _pid_alive(pid):
    """Is process `pid` still running? (False for a bad / missing pid.)"""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5   # access denied: it exists
        try:
            code = wintypes.DWORD()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and code.value == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def leftover_copies(session_dir, root=None):
    """Working copies of saved session `session_dir` that a debug UI window
    left behind (it crashed or was killed — a closed window removes its own),
    newest first: [(folder, changed)]. A window still running is no leftover."""
    src = str(Path(session_dir).resolve())
    root = Path(root or WORK_ROOT)
    out = []
    if not root.is_dir():
        return out
    for d in root.iterdir():
        meta = _work_meta(d) if d.is_dir() else None
        if not meta or meta.get("source") != src or _pid_alive(meta.get("pid")):
            continue
        claim = CLAIMED.search(d.name)
        if claim and _pid_alive(claim.group(1)):   # being recovered right now
            continue
        try:                # another window opening this session may have
            out.append((d, work_changed(d), d.stat().st_mtime))   # taken it
        except OSError:
            continue
    out.sort(key=lambda t: t[2], reverse=True)
    return [(d, changed) for d, changed, _m in out]


CLAIMED = re.compile(r"__claimed(\d+)$")


def claim_leftover(leftover):
    """Take a leftover working copy for this window: a rename (atomic), so two
    windows opening the same session at once can't both take it. Returns the
    claimed folder, or None when another window was first."""
    d = Path(leftover)
    to = d.with_name(f"{CLAIMED.sub('', d.name)}__claimed{os.getpid()}")
    try:
        d.rename(to)
    except OSError:
        return None
    meta = _work_meta(to)
    if meta is None:
        return None
    _write_work_meta(to, dict(meta, pid=os.getpid()))
    return to


def recover_into(leftover, work):
    """Put a leftover working copy's files into the fresh working copy `work`
    (its start stays the saved session's, so they count as unsaved edits)."""
    restore_session(work, snapshot_session(leftover))


def discard_working_copy(work):
    """Remove a working copy (only ever a folder with .gt_work.json), and the
    folder holding the working copies once it is empty."""
    if work and _work_meta(work) is not None:
        shutil.rmtree(work, ignore_errors=True)
        with contextlib.suppress(OSError):      # not empty: other windows' copies
            Path(work).parent.rmdir()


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
    ap.add_argument("--reviewed", default=",".join(DEFAULT_REVIEWED),
                    help="what you reviewed in this session, comma-separated, of "
                         f"{','.join(REVIEW_KINDS)} (untouched frames count as "
                         "correct for these); default film_base,crop,look")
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
