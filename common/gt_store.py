"""Ground-truth ROLLS + SESSIONS on disk — shared by auto_negadoctor and auto_retouch.

One folder per roll under the feature's `tests/fixtures/rolls/<roll>/`: the
roll's exports (hard-linked from the darktable temp folder) + per-frame `stem|…`
text files merged per frame (`GTSpec.merged_files`), and one SUBFOLDER per saved
session: every frame's settings (`<stem><dbg>`) + marking (`<stem>_annotations.json`)
+ `gt_session.json` (what was reviewed, when, from where).

UNTOUCHED = APPROVED (the user's rule): for each kind a session declares
reviewed, a frame without an edit counts as correct exactly as the UI showed it.
The UI writes that picture into every frame's marking as `shown` (passed here as
`shown={stem: record}`), so the ground truth never depends on the code or model
that produced the frame.

A saved session is READ-ONLY: the debug UI edits a WORKING COPY in the temp
folder (`open_working_copy`), and "Save as new ground-truth session"
(`save_gt_session_as`) is the only way to keep edits. A copy a crashed window
left behind is offered back on the next open (`leftover_copies` / `recover_into`).

A feature describes its files with a `GTSpec` and works through a `GTStore`;
every method that touches the rolls folder or the working-copy root takes it as
an argument, so a feature module can keep module-level ROLLS_DIR / WORK_ROOT
that its tests repoint (auto_negadoctor/tests/add_gt_roll.py does).
"""
import collections
import contextlib
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# roll folders as the raws are filed: 2506-1, 2510-11-1, 2512-2601-1, 2404-06-1
ROLL_ID_RE = re.compile(r"\d{4}(-\d{2,4})*-\d+")
MANIFEST = "gt_session.json"
WORK_META = ".gt_work.json"
# keys of a marking file that are not edits: the frame's name and the record of
# what it shows (the debug UI's _shown_record)
NOT_EDITS = ("stem", "shown")
CLAIMED = re.compile(r"__claimed(\d+)$")
MEANING = ("for each reviewed kind, a frame without an edit is approved as the UI "
           "showed it (its stored auto result is the ground truth)")


@dataclass(frozen=True)
class GTSpec:
    """What a feature's ground-truth files are called."""
    feature: str                 # names the working-copy root: <temp>/<feature>_gt_edit
    image_globs: tuple           # the exports in a temp folder / roll folder
    image_noun: str              # "TIFF" / "JPEG" (messages)
    dbg: str                     # per-frame settings file suffix
    review_kinds: tuple          # what a session may declare reviewed
    default_reviewed: tuple      # what a save declares unless told otherwise
    merged_files: tuple = ()     # roll-level `stem|…` files, merged per frame
    required_files: tuple = ()   # ((name, why), …) a save refuses without
    session_kv_files: tuple = () # per-session `stem|…` files, the saved frames' lines
    action: str = "the darktable action"   # what makes a session (messages)
    ann: str = "_annotations.json"


def kv_lines(path):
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
    srcs = [line.split("|", 1)[1] for line in kv_lines(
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


def same_image(a, b):
    """True when image `b` already in the roll shows the same picture as export
    `a`: the same file (hard link), the same bytes, or the same decoded pixels (a
    re-export whose metadata alone changed). A same-SIZE file isn't enough: a
    re-export after mirroring the raw in darktable keeps the size, and saving
    the session then kept the old exports, so the markings sat on a mirrored
    image (negadoctor roll 2410-1, 2026-12-07)."""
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


def has_edits(path):
    """A marking file that holds an actual edit (not just `{"stem": …}`, the
    UI's empty containers or the record of what the frame shows)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (any(v for k, v in data.items() if k not in NOT_EDITS)
            if isinstance(data, dict) else False)


def work_meta(work):
    try:
        meta = json.loads((Path(work) / WORK_META).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def write_work_meta(work, meta):
    (Path(work) / WORK_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def pid_alive(pid):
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
    meta = work_meta(to)
    if meta is None:
        return None
    write_work_meta(to, dict(meta, pid=os.getpid()))
    return to


def discard_working_copy(work):
    """Remove a working copy (only ever a folder with .gt_work.json), and the
    folder holding the working copies once it is empty."""
    if work and work_meta(work) is not None:
        shutil.rmtree(work, ignore_errors=True)
        with contextlib.suppress(OSError):      # not empty: other windows' copies
            Path(work).parent.rmdir()


class GTStore:
    """The ground-truth files of one feature (see the module doc)."""

    def __init__(self, spec):
        self.spec = spec

    @property
    def default_work_root(self):
        return Path(tempfile.gettempdir()) / f"{self.spec.feature}_gt_edit"

    # -- what a session declares reviewed --------------------------------------
    def check_reviewed(self, reviewed):
        """The reviewed kinds as a set (`None` / empty = the spec's default);
        ValueError when one is unknown."""
        kinds = set(reviewed or self.spec.default_reviewed)
        bad = kinds - set(self.spec.review_kinds)
        if bad or not kinds:
            raise ValueError(f"reviewed must be some of {', '.join(self.spec.review_kinds)} "
                             f"(got {sorted(kinds) or 'nothing'})")
        return kinds

    def session_reviewed(self, session_dir):
        """What a saved session declares reviewed (gt_session.json), or None for
        a legacy session / an unreadable manifest."""
        try:
            man = json.loads((Path(session_dir) / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        rev = man.get("reviewed") if isinstance(man, dict) else None
        return ([k for k in rev if k in self.spec.review_kinds]
                if isinstance(rev, list) else None)

    # -- saving a darktable session as a ground-truth roll ----------------------
    def _images(self, folder):
        out = {}
        for g in self.spec.image_globs:
            for p in sorted(Path(folder).glob(g)):
                out.setdefault(p.stem, p)
        return dict(sorted(out.items()))

    def plan_save(self, session_dir, roll_id, session_name, reviewed=None, stems=None,
                  rolls_dir=None):
        """Check everything before touching a file. Returns the plan dict;
        raises ValueError with a readable reason otherwise."""
        sp = self.spec
        src = Path(session_dir)
        for what, name in (("roll id", roll_id), ("session folder name", session_name)):
            if not name or not NAME_RE.fullmatch(name):
                raise ValueError(f"{what} {name!r}: use letters, digits, _ . - only")
        kinds = self.check_reviewed(reviewed)
        roll = Path(rolls_dir) / roll_id
        imgs = self._images(src)
        if stems is not None:
            imgs = {s: p for s, p in imgs.items() if s in set(stems)}
        if not imgs:
            raise ValueError(f"no {sp.image_noun} exports in {src}")
        for name, why in sp.required_files:
            if not (src / name).is_file():
                raise ValueError(f"{src} has no {name} ({why})")
        shown = [s for s in imgs if (src / f"{s}{sp.dbg}").is_file()]
        if not shown:
            raise ValueError(f"no *{sp.dbg} in {src} — open the roll in the debug UI "
                             f"({sp.action}) first")
        sess = roll / session_name
        if sess.exists():
            raise ValueError(f"{sess} exists already — pick another session name")
        clash = [s for s, p in imgs.items() if (roll / p.name).exists()
                 and not same_image(p, roll / p.name)]
        if clash:
            n = sp.image_noun
            raise ValueError(
                f"{roll} already holds DIFFERENT {n}s for {', '.join(clash[:6])}"
                f"{' …' if len(clash) > 6 else ''} ({len(clash)} of {len(imgs)}) — a "
                "re-export at another size, orientation or crop? Your markings are on "
                f"THIS export, and the roll's older sessions on the {n}s already "
                f"there. Move the old {n}s out first (then the older sessions no "
                "longer match them) or use another roll id.")
        return {"src": src, "roll": roll, "session": sess, "images": imgs,
                "stems": shown,
                "edited": [s for s in shown if has_edits(src / f"{s}{sp.ann}")],
                "reviewed": sorted(kinds)}

    def write_session(self, src, sess, stems, reviewed, edited, origin, shown=None):
        """Create the session folder `sess`: every frame's settings + marking
        copied from `src` (an empty marking for an untouched frame) + the
        manifest. `shown` ({stem: record}, the debug UI's shown records): what
        each frame shows, written into its marking as `shown` — the picture
        calibration scores against (the loaders read it first)."""
        sp = self.spec
        sess.mkdir(parents=True)
        shown = shown or {}
        for stem in stems:
            shutil.copy2(src / f"{stem}{sp.dbg}", sess / f"{stem}{sp.dbg}")
            ann = src / f"{stem}{sp.ann}"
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
        for name in sp.session_kv_files:      # the lines of the frames saved
            kv = kv_lines(src / name)
            lines = [kv[s] for s in stems if s in kv]
            if lines:
                (sess / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        (sess / MANIFEST).write_text(json.dumps({
            "reviewed": sorted(reviewed),
            "meaning": MEANING,
            "saved": datetime.now().isoformat(timespec="seconds"),
            "frames": len(stems), "edited": edited,
            "from": origin}, indent=2) + "\n")

    def save_gt_roll(self, session_dir, roll_id, session_name, reviewed=None,
                     stems=None, rolls_dir=None, log=print, shown=None):
        """Do it (plan_save first). `shown`: see write_session. Returns a
        summary dict."""
        sp = self.spec
        plan = self.plan_save(session_dir, roll_id, session_name, reviewed, stems,
                              rolls_dir)
        src, roll, sess = plan["src"], plan["roll"], plan["session"]
        roll.mkdir(parents=True, exist_ok=True)
        linked = copied = present = 0
        for stem, p in plan["images"].items():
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
        for name in sp.merged_files:
            merged = kv_lines(roll / name)
            new = kv_lines(src / name)
            merged.update({k: v for k, v in new.items() if k in plan["images"]})
            if merged:
                (roll / name).write_text("\n".join(merged.values()) + "\n",
                                         encoding="utf-8")
        self.write_session(src, sess, plan["stems"], plan["reviewed"],
                           len(plan["edited"]), str(src), shown=shown)
        n = sp.image_noun
        out = {"roll": str(roll), "session": str(sess), "frames": len(plan["images"]),
               "shown": len(plan["stems"]), "edited": len(plan["edited"]),
               "reviewed": plan["reviewed"], "images_linked": linked,
               "images_copied": copied, "images_present": present}
        log(f"Saved {roll.name}: {len(plan['images'])} frame(s) "
            f"({linked} {n}(s) hard-linked, {copied} copied, {present} already there); "
            f"session {sess.name}: {len(plan['edited'])} edited, "
            f"{len(plan['stems']) - len(plan['edited'])} untouched = approved for "
            f"{', '.join(plan['reviewed'])}")
        return out

    # -- a saved session re-opened in the debug UI ------------------------------
    def gt_session_roll(self, session_dir, rolls_dir=None):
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
        if rolls_dir is None:
            return None
        try:
            rel = d.relative_to(Path(rolls_dir).resolve()).parts
        except ValueError:
            return None
        return (d.parent, d.name) if len(rel) == 2 else None

    def save_gt_session_as(self, session_dir, session_name, reviewed=None, stems=None,
                           log=print, shown=None, source=None, rolls_dir=None):
        """Save a ground-truth session's files as they are on disk NOW as a NEW
        session of the same roll (<roll>/<session_name>/): every frame's settings
        + marking and a fresh manifest. The roll folder already holds the
        exports. `session_dir` holds the files: the saved session itself, or the
        debug UI's working copy of `source` (the saved session it came from —
        that names the roll). Nothing is written to either. `shown`: see
        write_session. Returns a summary dict."""
        sp = self.spec
        src = Path(session_dir)
        got = self.gt_session_roll(source if source is not None else src, rolls_dir)
        if got is None:
            raise ValueError(f"{source or src} is not a saved ground-truth session")
        roll, old = got
        if not session_name or not NAME_RE.fullmatch(session_name):
            raise ValueError(f"session folder name {session_name!r}: use letters, "
                             "digits, _ . - only")
        kinds = self.check_reviewed(reviewed)
        sess = roll / session_name
        if sess.exists():
            raise ValueError(f"{sess} exists already — pick another session name")
        frames = sorted(p.name[:-len(sp.dbg)] for p in src.glob(f"*{sp.dbg}"))
        if stems is not None:
            frames = [s for s in frames if s in set(stems)]
        if not frames:
            raise ValueError(f"no *{sp.dbg} in {src}")
        edited = [s for s in frames if has_edits(src / f"{s}{sp.ann}")]
        self.write_session(src, sess, frames, kinds, len(edited), f"{roll.name}/{old}",
                           shown=shown)
        log(f"Saved {roll.name}/{sess.name} from {old}: {len(frames)} frame(s), "
            f"{len(edited)} edited, {len(frames) - len(edited)} untouched = approved "
            f"for {', '.join(sorted(kinds))}")
        return {"roll": str(roll), "session": str(sess), "from": old,
                "frames": len(frames), "edited": len(edited), "reviewed": sorted(kinds)}

    def is_session_file(self, name):
        sp = self.spec
        return (name.endswith(sp.ann) or name.endswith(sp.dbg)
                or name == MANIFEST or name in sp.session_kv_files)

    def snapshot_session(self, session_dir):
        """{file name: bytes} of a session folder's settings, markings and
        manifest, to put the folder back later with restore_session."""
        return {p.name: p.read_bytes() for p in Path(session_dir).iterdir()
                if p.is_file() and self.is_session_file(p.name)}

    def restore_session(self, session_dir, snap):
        """Put a session folder's settings, markings and manifest back as
        snapshot_session saw them: rewrite the changed files, delete the ones
        made since. Other files (debug_report.txt) are left alone. Returns how
        many files changed."""
        d = Path(session_dir)
        changed = 0
        for p in list(d.iterdir()):
            if p.is_file() and self.is_session_file(p.name) and p.name not in snap:
                p.unlink()
                changed += 1
        for name, data in snap.items():
            p = d / name
            if not p.is_file() or p.read_bytes() != data:
                p.write_bytes(data)
                changed += 1
        return changed

    # -- a saved session is READ-ONLY: the debug UI edits a working copy --------
    def session_state(self, session_dir):
        """{file name: digest} of what an edit changes in a session's files: the
        settings, the manifest and the markings — without a marking's `shown`
        record (derived from the rest) and its empty containers (no edit), and
        with numbers compared by value (a re-save writing 150.0 for 150 is no
        edit), so a re-save of an unchanged frame is no change."""
        out = {}
        for p in sorted(Path(session_dir).iterdir()):
            if not (p.is_file() and self.is_session_file(p.name)):
                continue
            raw = p.read_bytes()
            try:
                data = json.loads(raw, parse_int=float)
            except ValueError:
                data = None
            if isinstance(data, dict):
                if p.name.endswith(self.spec.ann):
                    data = {k: v for k, v in data.items()
                            if k != "shown" and v not in ({}, [], None, "")}
                raw = json.dumps(data, sort_keys=True).encode()
            out[p.name] = hashlib.sha256(raw).hexdigest()[:16]
        return out

    def open_working_copy(self, session_dir, root=None, rolls_dir=None):
        """A fresh working copy of saved session `session_dir` for the debug UI
        to edit: its settings, markings and manifest copied into a new folder
        under `root` (default `default_work_root`) + .gt_work.json (the source,
        this process, the state it started from). Returns the folder."""
        src = Path(session_dir).resolve()
        roll, name = self.gt_session_roll(src, rolls_dir) or (src.parent, src.name)
        root = Path(root or self.default_work_root)
        for attempt in range(5):
            root.mkdir(parents=True, exist_ok=True)
            try:
                work = Path(tempfile.mkdtemp(prefix=f"{roll.name}__{name}__", dir=root))
                break
            except FileNotFoundError:   # another window removed the empty root
                if attempt == 4:        # (discard_working_copy) just now: again
                    raise
        for p in src.iterdir():
            if p.is_file() and self.is_session_file(p.name):
                shutil.copy2(p, work / p.name)
        write_work_meta(work, {"source": str(src), "pid": os.getpid(),
                               "opened": datetime.now().isoformat(timespec="seconds"),
                               "baseline": self.session_state(work)})
        return work

    def set_baseline(self, work):
        """What the working copy holds now counts as unchanged (after the debug
        UI moved it by itself, which is no edit of yours)."""
        meta = work_meta(work) or {}
        meta["baseline"] = self.session_state(work)
        write_work_meta(work, meta)

    def work_changed(self, work):
        """The working copy's files differ from what it started from (or its
        last set_baseline): there is something to save."""
        meta = work_meta(work)
        return meta is None or self.session_state(work) != meta.get("baseline")

    def changed_frames(self, work):
        """Names of the frames whose files differ from the working copy's start."""
        sp = self.spec
        meta = work_meta(work) or {}
        base, now = meta.get("baseline") or {}, self.session_state(work)
        names = {n for n in set(base) | set(now) if base.get(n) != now.get(n)}
        return sorted({n[:-len(sp.ann)] if n.endswith(sp.ann) else
                       n[:-len(sp.dbg)] if n.endswith(sp.dbg) else n for n in names})

    def leftover_copies(self, session_dir, root=None, changed=None):
        """Working copies of saved session `session_dir` that a debug UI window
        left behind (it crashed or was killed — a closed window removes its
        own), newest first: [(folder, changed)]. A window still running is no
        leftover. `changed(folder)`: the "has edits" test (default
        work_changed; a feature module passes its own name so tests can swap
        it)."""
        changed = changed or self.work_changed
        src = str(Path(session_dir).resolve())
        root = Path(root or self.default_work_root)
        out = []
        if not root.is_dir():
            return out
        for d in root.iterdir():
            meta = work_meta(d) if d.is_dir() else None
            if not meta or meta.get("source") != src or pid_alive(meta.get("pid")):
                continue
            claim = CLAIMED.search(d.name)
            if claim and pid_alive(claim.group(1)):   # being recovered right now
                continue
            try:                # another window opening this session may have
                out.append((d, changed(d), d.stat().st_mtime))  # taken it
            except OSError:
                continue
        out.sort(key=lambda t: t[2], reverse=True)
        return [(d, changed) for d, changed, _m in out]

    def recover_into(self, leftover, work):
        """Put a leftover working copy's files into the fresh working copy `work`
        (its start stays the saved session's, so they count as unsaved edits)."""
        self.restore_session(work, self.snapshot_session(leftover))
