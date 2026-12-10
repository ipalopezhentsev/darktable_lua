"""auto_retouch ground truth: the healed picture the screen showed, and the
score of a candidate spot set against it.

GROUND TRUTH = WHAT THE SCREEN SHOWED (the negadoctor rule, 2026-12-08). Every
debug-UI save records each frame's `shown` set: the brushes darktable gets on
apply (detected - false positives, with the user's radius / source / path
edits, + hand-added dust and strokes). Untouched = approved, so an unedited
frame records its detections as they are. The record is normalized:
positions as fractions of the frame's width / height, radii as fractions of its
short side — valid at any export resolution.

THE SCORE judges a candidate by the picture it heals to, not by where its
brushes sit: two brush sets that turn a speck in a blue sky into the same clear
sky are equally right. Both sets are healed with heal_render (darktable's heal,
measured against darktable-cli) on the frame's gray (the heal is linear: the
gray of the healed colour frame is the heal of the gray). Where either set
heals, the two pictures are compared region by region:

  * a REGION = brushes of either set closer than MERGE_FRAC of the short side,
    grouped (one speck covered by both sets is one region);
  * each picture's local STRUCTURE E = its band-passed contrast (a difference
    of Gaussians, BAND_FINE_FRAC .. BAND_COARSE_FRAC of the short side: film
    grain below, the picture's shading above), magnitude, averaged over
    ENERGY_FRAC — how much is going on around each pixel, not which exact
    grains or texture sit there (two equally good heals copy different ones);
  * pixel by pixel: over the pixels the GROUND TRUTH heals, the largest excess
    of the candidate's structure over the ground truth's is LEFT; over the
    pixels the CANDIDATE heals, the largest shortfall is LOST (an untouched
    pixel can't have lost anything); each less TOLERANCE_LEVEL;
  * where the ground truth heals: LEFT = dust the candidate didn't heal
    (weight w_miss), LOST = detail the candidate wiped beyond the approved heal
    (w_fp);
  * where only the candidate heals: the larger of the two is harm (w_fp) — a
    brush on a flat patch costs ~0, one on detail costs what it wiped.

Score = w_fp * lost + w_miss * left, in gray levels (0..255); 0 = the same
picture. Counts of regions past VISIBLE_LEVEL stay as diagnostics (missed /
false positives), as do the brush counts.

DOMAIN: darktable heals the negative before negadoctor inverts it, this heals
the exported positive (see heal_render). Both sides of the comparison are
healed here, so it is the same yardstick for both.

THE FILES: the same rolls + sessions layout as auto_negadoctor, through the
SHARED common/gt_store.py — `tests/fixtures/rolls/<roll>/` holds the roll's
JPEG exports (hard-linked) + transform_params.txt / source_paths.txt, and one
`gt_<date>_<time>/` folder per saved session: every frame's
`<stem>_debug_spots.json` (the detections) + `<stem>_annotations.json` (the
marking + its `shown` record) + gt_session.json (reviewed: ["dust"]). A saved
session is read-only (Save as new keeps edits). CLI:
  uv run python auto_retouch/retouch_gt.py --save <temp session> --roll <id> [--session NAME]
  uv run python auto_retouch/retouch_gt.py --check
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root: common/
import heal_render as hr                                          # noqa: E402
from common import gt_store as gs                                 # noqa: E402

ROLLS_DIR = Path(__file__).resolve().parent / "tests" / "fixtures" / "rolls"
ANN = "_annotations.json"
DBG = "_debug_spots.json"
SPEC = gs.GTSpec(feature="retouch", image_globs=("*.jpg", "*.jpeg"), image_noun="JPEG",
                 dbg=DBG, review_kinds=("dust",), default_reviewed=("dust",),
                 merged_files=("transform_params.txt", "source_paths.txt"),
                 action="AutoRetouch", ann=ANN)
STORE = gs.GTStore(SPEC)
# the debug UI's working copies of saved sessions; None = STORE.default_work_root
# (<temp>/retouch_gt_edit). Tests repoint it, like ROLLS_DIR.
WORK_ROOT = None

RECORD_VERSION = 1
_ROUND = 7

MERGE_FRAC = 0.005          # brushes closer than this (× short side) form one region
BAND_FINE_FRAC = 0.0003     # band-pass: grain scale (× short side)
BAND_COARSE_FRAC = 0.01     # band-pass: shading scale (× short side)
ENERGY_FRAC = 0.0005        # structure averaged over this radius (× short side)
TOLERANCE_LEVEL = 2.0       # gray levels two equally good heals may differ by
VISIBLE_LEVEL = 8.0         # a region worse by this much counts as missed / FP


# ---------------------------------------------------------------- the record

def _r(v):
    return round(float(v), _ROUND)


def shown_record(spots, width, height):
    """The normalized record of the spot set a frame shows (module doc)."""
    width, height = int(width), int(height)
    md = float(min(width, height))
    out = []
    for s in spots:
        e = {"kind": "stroke" if s.get("kind") == "stroke" else "dot",
             "r": _r(float(s["brush_radius_px"]) / md)}
        if e["kind"] == "stroke":
            e["path"] = [[_r(float(x) / width), _r(float(y) / height)] for x, y in s["path"]]
        else:
            e["x"], e["y"] = _r(float(s["cx"]) / width), _r(float(s["cy"]) / height)
        if s.get("src_cx") is not None and s.get("src_cy") is not None:
            e["sx"], e["sy"] = _r(float(s["src_cx"]) / width), _r(float(s["src_cy"]) / height)
        out.append(e)
    return {"version": RECORD_VERSION, "size": [width, height], "spots": out}


def spots_from_record(rec, width, height):
    """The record's spots as spot dicts in pixels of a `width` x `height`
    export (kind, cx/cy or path, brush_radius_px, src_cx/src_cy)."""
    md = float(min(width, height))
    out = []
    for e in (rec or {}).get("spots") or []:
        s = {"kind": e.get("kind", "dot"), "brush_radius_px": float(e["r"]) * md}
        if s["kind"] == "stroke":
            s["path"] = [[float(x) * width, float(y) * height] for x, y in e["path"]]
            s["cx"], s["cy"] = s["path"][0]
        else:
            s["cx"], s["cy"] = float(e["x"]) * width, float(e["y"]) * height
        if e.get("sx") is not None:
            s["src_cx"], s["src_cy"] = float(e["sx"]) * width, float(e["sy"]) * height
        out.append(s)
    return out


# ---------------------------------------------------------------- the score

def load_gray(path):
    """The export's gray (cv2's luma weights), float32."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return g.astype(np.float32)


def _heal_with_windows(gray, spots, with_index=False):
    """(healed copy, [(x0, y0, mask)] of the spots that heal something);
    `with_index`: [(spot index, (x0, y0, mask))]."""
    img = gray.copy()
    h, w = img.shape[:2]
    wins = []
    for k, s in enumerate(spots):
        win = hr.heal_one(img, s, w, h)
        if win is not None:
            wins.append((k, win) if with_index else win)
    return img, wins


class FrameTruth:
    """One frame's ground truth, healed once: the frame's gray, the approved
    spots, the picture they heal to and where they heal."""

    def __init__(self, gray, gt_spots):
        self.gray = gray
        self.gt_spots = list(gt_spots)
        self.healed, self.windows = _heal_with_windows(gray, self.gt_spots)

    @property
    def min_dim(self):
        return min(self.gray.shape[:2])


def _groups(boxes, gap):
    """Indices of `boxes` ((x0, y0, x1, y1)) grouped by overlap after growing
    each by `gap` (union-find; transitive)."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = boxes[j]
            if ax0 - gap <= bx1 and bx0 - gap <= ax1 and ay0 - gap <= by1 and by0 - gap <= ay1:
                parent[find(i)] = find(j)
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def _structure(img, fine, coarse, energy):
    """Local structure: |band-pass| averaged over `energy` (module doc)."""
    band = cv2.GaussianBlur(img, (0, 0), fine) - cv2.GaussianBlur(img, (0, 0), coarse)
    return cv2.GaussianBlur(np.abs(band), (0, 0), energy)


def structure_scales(min_dim):
    """(fine, coarse, energy) sigmas of the score's structure on a frame whose
    short side is `min_dim`."""
    return (max(0.5, BAND_FINE_FRAC * min_dim), max(2.0, BAND_COARSE_FRAC * min_dim),
            max(0.5, ENERGY_FRAC * min_dim))


def structure_map(gray):
    """The score's local structure (gray levels) over a whole frame — what a
    heal changes; the NN dust trainer prices each candidate with it."""
    return _structure(gray, *structure_scales(min(gray.shape[:2])))


def _region_diffs(healed_a, a_wins, healed_b, b_wins):
    """The score's regions of two healed pictures of one frame: `a_wins` /
    `b_wins` = [(tag, (x0, y0, mask))] of the brushes each set healed with.
    Brushes of either set closer than MERGE_FRAC of the short side form one
    region (module doc). Yields per region (members = [(is_a, tag)], d = B's
    structure − A's over the region + a margin, in_a / in_b = the pixels A /
    B heal there)."""
    h, w = healed_a.shape[:2]
    md = min(h, w)
    items = [(win, True, t) for t, win in a_wins] + [(win, False, t) for t, win in b_wins]
    boxes = [(x0, y0, x0 + m.shape[1], y0 + m.shape[0]) for (x0, y0, m), _a, _t in items]
    fine, coarse, energy = structure_scales(md)
    margin = int(math.ceil(3 * coarse))
    for members in _groups(boxes, MERGE_FRAC * md):
        x0 = max(0, min(boxes[i][0] for i in members) - margin)
        y0 = max(0, min(boxes[i][1] for i in members) - margin)
        x1 = min(w, max(boxes[i][2] for i in members) + margin)
        y1 = min(h, max(boxes[i][3] for i in members) + margin)
        in_a = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        in_b = np.zeros_like(in_a)
        for i in members:
            (mx, my, m), is_a, _t = items[i]
            dst = in_a if is_a else in_b
            dst[my - y0:my - y0 + m.shape[0], mx - x0:mx - x0 + m.shape[1]] |= m
        d = (_structure(healed_b[y0:y1, x0:x1], fine, coarse, energy)
             - _structure(healed_a[y0:y1, x0:x1], fine, coarse, energy))
        yield [(items[i][1], items[i][2]) for i in members], d, in_a, in_b


def score_frame(truth, cand_spots, w_fp=3.0, w_miss=1.0):
    """Score a candidate spot set against a FrameTruth (module doc). Returns a
    dict: score, left, lost (gray levels), n_regions, n_missed, n_fp (regions
    past VISIBLE_LEVEL), n_gt, n_cand (brushes that heal)."""
    healed_c, cwins = _heal_with_windows(truth.gray, cand_spots)
    seen = VISIBLE_LEVEL - TOLERANCE_LEVEL
    left = lost = 0.0
    n_missed = n_fp = n_regions = 0
    for _members, d, in_gt, in_c in _region_diffs(
            truth.healed, list(enumerate(truth.windows)), healed_c, list(enumerate(cwins))):
        n_regions += 1
        # dust is LEFT where the ground truth healed; detail is LOST where the
        # candidate healed (an untouched pixel can't have lost anything)
        more = max(0.0, float(d[in_gt].max()) - TOLERANCE_LEVEL) if in_gt.any() else 0.0
        less = max(0.0, float(-d[in_c].min()) - TOLERANCE_LEVEL) if in_c.any() else 0.0
        if in_gt.any():
            left += more
            lost += less
            n_missed += more > seen
            n_fp += less > seen
        else:                       # only the candidate heals here: any change harms
            worst = max(less, max(0.0, float(d[in_c].max()) - TOLERANCE_LEVEL))
            lost += worst
            n_fp += worst > seen
    return {"score": w_fp * lost + w_miss * left, "left": left, "lost": lost,
            "n_regions": n_regions, "n_missed": int(n_missed), "n_fp": int(n_fp),
            "n_gt": len(truth.windows), "n_cand": len(cwins)}


def same_picture(gray, a_spots, b_spots):
    """Which brushes of two spot sets heal the frame to the SAME picture, by the
    score's eyes: in a region (score_frame's grouping) where the two healed
    pictures' structure differs by at most TOLERANCE_LEVEL on every pixel
    either set heals, both sets' brushes there are interchangeable. Brushes
    that heal nothing count as the same too. Returns (indices into a_spots,
    indices into b_spots) of those brushes. The debug UI's re-detect of a saved
    ground-truth frame keeps the approved picture with it (picture mode)."""
    healed_a, a_wins = _heal_with_windows(gray, a_spots, with_index=True)
    healed_b, b_wins = _heal_with_windows(gray, b_spots, with_index=True)
    same_a = set(range(len(a_spots))) - {k for k, _w in a_wins}
    same_b = set(range(len(b_spots))) - {k for k, _w in b_wins}
    for members, d, in_a, in_b in _region_diffs(healed_a, a_wins, healed_b, b_wins):
        if float(np.abs(d[in_a | in_b]).max()) <= TOLERANCE_LEVEL:
            for is_a, k in members:
                (same_a if is_a else same_b).add(k)
    return same_a, same_b


# ---------------------------------------------------------------- the rolls

def dust_sessions(roll_dir):
    """The roll's saved sessions that reviewed the dust, oldest first (session
    folders sort by name: gt_0_converted_… before gt_<date>_<time>)."""
    roll_dir = Path(roll_dir)
    if not roll_dir.is_dir():
        return []
    return sorted(d for d in roll_dir.iterdir()
                  if d.is_dir() and "dust" in (STORE.session_reviewed(d) or []))


def roll_image(roll_dir, stem):
    for ext in (".jpg", ".jpeg", ".JPG", ".JPEG"):
        p = Path(roll_dir) / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def gt_frames(roll_dir, session=None):
    """The ground truth of a roll: [{stem, image, size, spots, recorded}] from
    its newest dust session (or `session`). A frame's spots = its `shown`
    record; a frame saved without one (never, by the UI or the conversion) but
    also without an edit is approved as detected; an edited frame without a
    record is left out (its picture can't be rebuilt). `image` is None when the
    roll's export is missing."""
    sess = Path(session) if session else (dust_sessions(roll_dir) or [None])[-1]
    if sess is None:
        return []
    out = []
    for dbg in sorted(sess.glob(f"*{DBG}")):
        stem = dbg.name[:-len(DBG)]
        ann_p = sess / f"{stem}{ANN}"
        try:
            ann = json.loads(ann_p.read_text(encoding="utf-8")) if ann_p.is_file() else {}
        except ValueError:
            ann = {}
        rec = ann.get("shown") if isinstance(ann, dict) else None
        if rec:
            w, h = rec["size"]
            spots, recorded = spots_from_record(rec, w, h), True
        elif not gs.has_edits(ann_p):
            d = json.loads(dbg.read_text(encoding="utf-8"))
            w, h = d["width"], d["height"]
            spots, recorded = list(d.get("detected") or []), False
        else:
            continue
        out.append({"stem": stem, "image": roll_image(roll_dir, stem), "size": (w, h),
                    "spots": spots, "recorded": recorded, "session": sess.name})
    return out


def gt_rolls(rolls_dir=None):
    """Roll folders holding a dust ground-truth session, by name."""
    rolls_dir = Path(rolls_dir or ROLLS_DIR)
    if not rolls_dir.is_dir():
        return []
    return sorted(d for d in rolls_dir.iterdir() if dust_sessions(d))


def _count_kinds(spots):
    n_str = sum(1 for s in spots if s.get("kind") == "stroke")
    return len(spots) - n_str, n_str


def roll_check_lines(roll):
    """The summary lines of one roll's ground truth."""
    roll = Path(roll)
    sessions = dust_sessions(roll)
    if not sessions:
        return [f"{roll.name}: no dust session"]
    frames = gt_frames(roll)
    n_dot, n_str = _count_kinds([s for f in frames for s in f["spots"]])
    no_img = [f["stem"] for f in frames if f["image"] is None]
    no_rec = [f["stem"] for f in frames if not f["recorded"]]
    lines = [f"{roll.name}: {len(frames)} frame(s) from {sessions[-1].name} "
             f"({len(sessions)} dust session(s)); {n_dot} dot(s) + {n_str} "
             f"stroke(s) approved"]
    if no_img:
        lines.append(f"  missing export(s): {', '.join(no_img[:8])}"
                     f"{' …' if len(no_img) > 8 else ''}")
    if no_rec:
        lines.append(f"  {len(no_rec)} frame(s) without a shown record "
                     "(approved as detected)")
    return lines


def check_text(rolls_dir=None):
    """A per-roll summary of the ground truth (the save's echo / --check)."""
    lines = [ln for roll in gt_rolls(rolls_dir) for ln in roll_check_lines(roll)]
    return "\n".join(lines) or f"no dust ground truth under {rolls_dir or ROLLS_DIR}"


def roll_sessions(roll_dir):
    """Every session folder of a roll (a subfolder holding frames' detections),
    by name — dust-reviewed or not."""
    roll_dir = Path(roll_dir)
    if not roll_dir.is_dir():
        return []
    return sorted(d for d in roll_dir.iterdir()
                  if d.is_dir() and next(d.glob(f"*{DBG}"), None) is not None)


def session_text(session_dir):
    """The calibration manager's Ground truth tab: ONE session described — its
    manifest (saved when / from where / reviewed), its frames, the spots it
    approves (what calibration scores against) vs the ones detected, what its
    markings edit, and whether a newer dust session of the roll overrides it
    (the newest one is the roll's ground truth)."""
    d = Path(session_dir)
    lines = [f"Session {d.name}"]

    def row(label, value):
        lines.append(f"  {label + ':':<17}{value}")

    try:
        man = json.loads((d / gs.MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        man = {}
    if man:
        row("saved", str(man.get("saved", "?")).replace("T", " "))
        if man.get("from"):
            row("from", man["from"])
        row("reviewed", ", ".join(sorted(man.get("reviewed") or [])) or "nothing")
    else:
        lines.append("  no gt_session.json: not a saved ground-truth session")

    detected, frames = [], []
    for f in sorted(d.glob(f"*{DBG}")):
        try:
            detected += json.loads(f.read_text(encoding="utf-8")).get("detected") or []
        except (OSError, ValueError):
            continue
        frames.append(f.name[:-len(DBG)])
    n_ann = len(list(d.glob(f"*{ANN}")))
    row("frames", f"{len(frames)} detected, {n_ann} marking files"
        + (f", {man['edited']} edited when saved" if "edited" in man else ""))
    det_dot, det_str = _count_kinds(detected)
    row("detected", f"{det_dot} dot(s) + {det_str} stroke(s)")
    if "dust" in (STORE.session_reviewed(d) or []):
        gt = gt_frames(d.parent, d)
        dot, st = _count_kinds([s for f in gt for s in f["spots"]])
        unrec = sum(1 for f in gt if not f["recorded"])
        row("approved", f"{dot} dot(s) + {st} stroke(s) on {len(gt)} frame(s)"
            + (f" ({unrec} without a shown record: as detected)" if unrec else ""))

    edits = {}
    for f in sorted(d.glob(f"*{ANN}")):
        try:
            a = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(a, dict):
            continue
        for key, label in (("false_positives", "false positives"),
                           ("missed_dust", "missed dust"),
                           ("missed_strokes", "missed threads"),
                           ("radius_overrides", "radius edits"),
                           ("source_overrides", "source edits"),
                           ("path_overrides", "thread path edits"),
                           ("param_overrides", "detection-param edits"),
                           ("spot_notes", "notes")):
            n = len(a.get(key) or [])
            if n:
                frames_n, spots_n = edits.get(label, (0, 0))
                edits[label] = (frames_n + 1, spots_n + n)
    row("edits", ", ".join(f"{k} {n} on {fr} frame(s)" for k, (fr, n) in edits.items())
        or "none — every frame approved as detected")

    newer = [s.name for s in dust_sessions(d.parent) if s.name > d.name]
    if newer:
        row("overridden by", f"{newer[-1]} (the roll's newest dust session is its "
            "ground truth)")
    elif "dust" in (STORE.session_reviewed(d) or []):
        row("status", "the roll's ground truth (newest dust session)")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="auto_retouch ground-truth rolls")
    ap.add_argument("--save", metavar="SESSION_DIR",
                    help="save a darktable session (the debug UI's folder) as a GT roll")
    ap.add_argument("--roll", help="roll id (default: guessed from source_paths.txt)")
    ap.add_argument("--session", help="session folder name (default gt_<date>_<time>)")
    ap.add_argument("--check", action="store_true", help="summarize the GT rolls")
    a = ap.parse_args(argv)
    if a.save:
        roll = a.roll or gs.guess_roll_id(a.save)
        if not roll:
            ap.error("no --roll and none could be guessed from source_paths.txt")
        name = a.session or gs.default_session_name()
        try:
            plan = STORE.plan_save(a.save, roll, name, rolls_dir=ROLLS_DIR)
            if plan["edited"]:
                raise ValueError(
                    f"{len(plan['edited'])} frame(s) carry edits ({', '.join(plan['edited'][:6])}"
                    f"{' …' if len(plan['edited']) > 6 else ''}): save from the debug UI "
                    "(Ground truth → Save as ground-truth roll…), which records the "
                    "spots the screen shows")
            shown = {}
            for stem in plan["stems"]:
                d = json.loads((Path(a.save) / f"{stem}{DBG}").read_text(encoding="utf-8"))
                shown[stem] = shown_record(d.get("detected") or [], d["width"], d["height"])
            STORE.save_gt_roll(a.save, roll, name, rolls_dir=ROLLS_DIR, shown=shown)
        except ValueError as e:
            sys.exit(f"not saved: {e}")
        print(check_text())
    elif a.check:
        print(check_text())
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
