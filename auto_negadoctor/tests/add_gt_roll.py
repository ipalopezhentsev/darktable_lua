"""Turn a darktable AutoNegadoctor session (its temp folder) into a ground-truth roll.

    uv run python auto_negadoctor/tests/add_gt_roll.py <session folder>
        [--roll ROLL_ID] [--session NAME] [--reviewed film_base,crop,look]

(also: the debug UI's Ground truth → "Save as ground-truth roll…", which calls
save_gt_roll on its own session). docs/adding_a_gt_roll.md.

The file handling is SHARED with auto_retouch: `common/gt_store.py` (GTStore);
this module is negadoctor's spec of it + the same module-level API as before
(ROLLS_DIR / WORK_ROOT stay module globals the tests repoint; every call passes
their current values).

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
import sys
import tempfile  # noqa: F401  (tests patch add_gt_roll.tempfile.mkdtemp)
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS.parent.parent))         # the repo root: common/
from common import gt_store as _gs                   # noqa: E402

FIXTURES = TESTS / "fixtures"
ROLLS_DIR = FIXTURES / "rolls"
NAME_RE = _gs.NAME_RE
ROLL_ID_RE = _gs.ROLL_ID_RE
ANN, DBG = "_annotations.json", "_debug_nega.json"
MANIFEST = _gs.MANIFEST               # = run_quality_tests.GT_MANIFEST
REVIEW_KINDS = ("film_base", "crop", "look", "orientation")  # = rqt.GT_REVIEW_KINDS
# what a save declares reviewed unless told otherwise: the orientation only when
# you actually went through the frames' turns (2026-12-09)
DEFAULT_REVIEWED = ("film_base", "crop", "look")
ORIENT_STATE = "orientation_state.txt"   # = orientation.STATE_FILE

SPEC = _gs.GTSpec(
    feature="negadoctor", image_globs=("*.tif",), image_noun="TIFF", dbg=DBG,
    review_kinds=REVIEW_KINDS, default_reviewed=DEFAULT_REVIEWED,
    merged_files=("exif_params.txt", "source_paths.txt"),
    required_files=(("exif_params.txt", "the exposure compensation needs it"),),
    session_kv_files=(ORIENT_STATE,), action="AutoNegadoctor", ann=ANN)
STORE = _gs.GTStore(SPEC)

# a saved session is READ-ONLY: the debug UI edits a working copy here
# (2026-12-09, the user: closing the window without "Save as new …" used to keep
# the edits IN the opened session — every edit auto-saved into it — so the ground
# truth the models were trained on changed under them, its manifest still
# describing the old state.)
WORK_ROOT = STORE.default_work_root          # <temp>/negadoctor_gt_edit
WORK_META = _gs.WORK_META
NOT_EDITS = _gs.NOT_EDITS
CLAIMED = _gs.CLAIMED

_kv_lines = _gs.kv_lines
guess_roll_id = _gs.guess_roll_id
default_session_name = _gs.default_session_name
_same_tiff = _gs.same_image
_has_edits = _gs.has_edits
_work_meta = _gs.work_meta
_write_work_meta = _gs.write_work_meta
_pid_alive = _gs.pid_alive
claim_leftover = _gs.claim_leftover
discard_working_copy = _gs.discard_working_copy


def _reviewed(reviewed, film_base_only):
    return STORE.check_reviewed(["film_base"] if film_base_only else reviewed)


def plan_save(session_dir, roll_id, session_name, reviewed=None, film_base_only=False,
              stems=None, rolls_dir=None):
    """Check everything before touching a file. Returns the plan dict; raises
    ValueError with a readable reason otherwise."""
    plan = STORE.plan_save(session_dir, roll_id, session_name,
                           ["film_base"] if film_base_only else reviewed, stems,
                           rolls_dir or ROLLS_DIR)
    plan["tifs"] = plan["images"]
    return plan


def _write_session(src, sess, stems, reviewed, edited, origin, shown=None):
    """See GTStore.write_session (+ orientation_state.txt: darktable's
    orientation of each saved frame at export — the turns are relative to the
    exported TIFF)."""
    STORE.write_session(src, sess, stems, reviewed, edited, origin, shown=shown)


def save_gt_roll(session_dir, roll_id, session_name, reviewed=None,
                 film_base_only=False, stems=None, rolls_dir=None, log=print,
                 shown=None):
    """Do it (plan_save first). `shown`: see GTStore.write_session. Returns a
    summary dict."""
    out = STORE.save_gt_roll(session_dir, roll_id, session_name,
                             ["film_base"] if film_base_only else reviewed, stems,
                             rolls_dir or ROLLS_DIR, log=log, shown=shown)
    for k in ("linked", "copied", "present"):
        out[f"tifs_{k}"] = out.pop(f"images_{k}")
    return out


# -- a saved session re-opened in the debug UI (the manager's Ground truth tab) ----
def gt_session_roll(session_dir, rolls_dir=None):
    """(roll folder, session name) when `session_dir` is a saved ground-truth
    session, else None (GTStore.gt_session_roll)."""
    return STORE.gt_session_roll(session_dir, rolls_dir or ROLLS_DIR)


def session_reviewed(session_dir):
    """What a saved session declares reviewed (gt_session.json), or None for a
    legacy session / an unreadable manifest."""
    return STORE.session_reviewed(session_dir)


def save_gt_session_as(session_dir, session_name, reviewed=None, stems=None,
                       log=print, shown=None, source=None):
    """Save a ground-truth session's files as they are on disk NOW as a NEW
    session of the same roll (GTStore.save_gt_session_as)."""
    return STORE.save_gt_session_as(session_dir, session_name, reviewed, stems,
                                    log=log, shown=shown, source=source,
                                    rolls_dir=ROLLS_DIR)


def _is_session_file(name):
    return STORE.is_session_file(name)


def snapshot_session(session_dir):
    return STORE.snapshot_session(session_dir)


def restore_session(session_dir, snap):
    return STORE.restore_session(session_dir, snap)


def session_state(session_dir):
    return STORE.session_state(session_dir)


def open_working_copy(session_dir, root=None):
    """A fresh working copy of saved session `session_dir` under `root`
    (default WORK_ROOT). Returns the folder."""
    return STORE.open_working_copy(session_dir, root or WORK_ROOT, ROLLS_DIR)


def set_baseline(work):
    STORE.set_baseline(work)


def work_changed(work):
    return STORE.work_changed(work)


def changed_frames(work):
    return STORE.changed_frames(work)


def leftover_copies(session_dir, root=None):
    return STORE.leftover_copies(session_dir, root or WORK_ROOT,
                                 changed=lambda d: work_changed(d))


def recover_into(leftover, work):
    STORE.recover_into(leftover, work)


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
