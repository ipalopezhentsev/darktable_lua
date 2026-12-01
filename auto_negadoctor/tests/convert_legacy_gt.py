"""Convert a roll's LEGACY ground-truth sessions into ONE session in the current
format, with exactly the same ground truth.

    uv run python auto_negadoctor/tests/convert_legacy_gt.py [roll_id ...] [--write]

Legacy = a session folder without gt_session.json: the four rolls marked before
2026-12-01 (`correct-crops/` + `correct-inversion/`) and the film-base-only night
rolls (`darktable-session/`). There only explicit edits count (+ the base a look
was tuned on), and a roll's ground truth is spread over several folders.

The converted session `<roll>/gt_0_converted_<date>/` holds, for every frame, the
`*_annotations.json` with the frame's resolved edits (the hand crop, the look
fields, a film-base override) and the `*_debug_nega.json` the look was tuned on,
plus a gt_session.json that declares a kind reviewed only where EVERY frame
already has explicit ground truth for it (so "untouched = approved" adds nothing
the legacy sessions didn't say). Its name sorts after the legacy folders and
before any dated `gt_<date>_<time>` session, so it wins over the legacy ones and
a later review wins over it.

Always checked first, in a temp copy: the converted session ALONE (legacy folders
removed) and together with them must give exactly what the legacy sessions give
— crops, look, the settings the look renders from, the film base. Without
--write that check is all it does (a dry run). With --write it adds the session
to the real fixtures; the legacy folders are left in place — delete them yourself
(git rm) once you're happy, then the roll is purely new-format.
"""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS.parent), str(TESTS)]

import run_quality_tests as rqt  # noqa: E402

ANN, DBG, MANIFEST = "_annotations.json", "_debug_nega.json", rqt.GT_MANIFEST
WB_KEYS = {"wb_low": "shadows", "wb_high": "highlights"}


class ConvertError(Exception):
    pass


def roll_dirs(ids=None):
    """Every ground-truth roll folder (fixtures/rolls + film_base_rolls)."""
    out = []
    for root in (rqt.ROLLS_DIR, rqt.FILM_BASE_ROLLS_DIR):
        if root.is_dir():
            out += [d for d in sorted(root.iterdir()) if d.is_dir()
                    and (not ids or d.name in ids)]
    return out


def _sessions(roll_dir):
    """(legacy session dirs, saved session dirs) of a roll, sorted."""
    dirs = sorted({f.parent for f in Path(roll_dir).rglob(f"*{ANN}")})
    legacy = [d for d in dirs if rqt.gt_session_reviewed(d) is None]
    saved = [d for d in dirs if rqt.gt_session_reviewed(d) is not None]
    return legacy, saved


def _fixtures(dirs):
    return sorted(f for d in dirs for f in Path(d).glob(f"*{ANN}"))


def fingerprint(fixtures):
    """Everything the calibrations read from a roll's ground truth, minus which
    folder it came from."""
    look = {s: {k: v for k, v in g.items() if k != "session"}
            for s, g in rqt._load_ground_truth(fixtures).items()}
    base = {s: hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
            for s, p in rqt._load_gt_base(fixtures).items()}
    fb = rqt._load_gt_film_base(fixtures)
    if fb:
        fb = {k: v for k, v in fb.items() if k != "session"}
    return {"crops": rqt._load_gt_crops(fixtures), "look": look, "base": base,
            "film_base": fb}


def session_name(legacy, saved, now=None):
    name = "gt_0_converted_" + (now or datetime.now()).strftime("%Y-%m-%d")
    if legacy and max(d.name for d in legacy) >= name:
        raise ConvertError(f"a legacy session sorts after {name!r} — it would win "
                           "over the converted one")
    if saved and min(d.name for d in saved) <= name:
        raise ConvertError(f"a saved session sorts before {name!r} — the converted "
                           "one would win over it")
    return name


def build(legacy, dst):
    """Write the converted session for the legacy session dirs into `dst`.
    Returns {"stems", "reviewed"}."""
    fx = _fixtures(legacy)
    by_name = {d.name: d for d in legacy}
    look = rqt._load_ground_truth(fx)
    crops = rqt._gt_crops_detail(fx)
    fb = rqt._load_gt_film_base(fx)
    ann_src, dbg_src = {}, {}
    for d, files in rqt._by_session(fx):
        for f in files:
            stem = f.name[:-len(ANN)]
            ann_src[stem] = f
            if (d / f"{stem}{DBG}").is_file():
                dbg_src[stem] = d / f"{stem}{DBG}"
    for stem, g in look.items():       # a look renders from its own session's settings
        p = by_name[g["session"]] / f"{stem}{DBG}"
        if p.is_file():
            dbg_src[stem] = p
    stems = sorted(ann_src)

    def has_params(stem):
        try:
            return bool(json.loads(dbg_src[stem].read_text()).get("params"))
        except Exception:      # noqa: BLE001
            return False

    reviewed = []
    if fb:
        reviewed.append("film_base")
    if stems and all(crops.get(s, {}).get("source") == "hand" for s in stems):
        reviewed.append("crop")
    lookable = [s for s in stems if s in dbg_src and has_params(s)]
    if lookable and all(s in look for s in lookable):
        reviewed.append("look")

    dst.mkdir(parents=True)
    for stem in stems:
        src = look[stem]["session"] if stem in look else None
        a = json.loads(((by_name[src] / f"{stem}{ANN}") if src
                        else ann_src[stem]).read_text())
        a["stem"] = stem
        a.pop("global_base", None)
        a.pop("crop_correction", None)
        if stem in crops:                  # the winning hand crop, as stored
            c = json.loads((by_name[crops[stem]["session"]] / f"{stem}{ANN}")
                           .read_text()).get("crop_correction")
            a["crop_correction"] = c
        for key, val in (look.get(stem) or {}).items():   # the merged look fields
            if key in WB_KEYS:
                e = a.setdefault("wb_overrides", {}).setdefault(WB_KEYS[key], {})
                e["corrected"] = val
            elif key in rqt.GT_PRINT_PARAMS:
                e = a.setdefault("print_overrides", {}).setdefault(key, {})
                e["corrected"] = val
        if fb and fb["source"] == "override" and fb["stem"] == stem:
            o = json.loads((by_name[fb["session"]] / f"{stem}{ANN}").read_text())
            a["global_base"] = o["global_base"]
            patch = (o.get("patch_corrections") or {}).get("film_base")
            if patch is not None:
                a.setdefault("patch_corrections", {})["film_base"] = patch
        (dst / f"{stem}{ANN}").write_text(json.dumps(a, indent=2) + "\n")
        if stem in dbg_src:
            shutil.copy2(dbg_src[stem], dst / f"{stem}{DBG}")
    (dst / MANIFEST).write_text(json.dumps({
        "reviewed": sorted(reviewed),
        "meaning": "for each reviewed kind, a frame without an edit is approved as "
                   "the UI showed it (its stored auto result is the ground truth)",
        "converted_from": [d.name for d in legacy],
        "note": "converted by tests/convert_legacy_gt.py: the same ground truth as "
                "the legacy sessions; a kind is reviewed only where every frame "
                "already had explicit ground truth for it",
        "saved": datetime.now().isoformat(timespec="seconds"),
        "frames": len(stems)}, indent=2) + "\n")
    return {"stems": stems, "reviewed": sorted(reviewed)}


def _diff(a, b):
    out = []
    for k in a:
        if a[k] != b[k]:
            ka, kb = a[k] or {}, b[k] or {}
            if isinstance(ka, dict) and isinstance(kb, dict):
                bad = sorted(s for s in set(ka) | set(kb) if ka.get(s) != kb.get(s))
                out.append(f"{k}: {', '.join(map(str, bad[:8]))}")
            else:
                out.append(f"{k}: {ka} != {kb}")
    return out


def convert(roll_dir, write=False, now=None, log=print):
    """Check (and with write, do) one roll's conversion. Returns a summary dict;
    raises ConvertError when it can't be done exactly."""
    roll_dir = Path(roll_dir)
    legacy, saved = _sessions(roll_dir)
    if not legacy:
        return {"roll": roll_dir.name, "status": "nothing to convert"}
    name = session_name(legacy, saved, now)
    want = fingerprint(_fixtures(legacy))
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / roll_dir.name
        for d in legacy + saved:
            rel = d.relative_to(roll_dir)
            (copy / rel).mkdir(parents=True, exist_ok=True)
            for f in d.glob("*.json"):
                shutil.copy2(f, copy / rel / f.name)
        c_legacy = [copy / d.relative_to(roll_dir) for d in legacy]
        res = build(c_legacy, copy / name)
        alone = fingerprint(_fixtures([copy / name]))
        both = fingerprint(_fixtures(c_legacy + [copy / name]))
    problems = _diff(want, alone) + _diff(want, both)
    if problems:
        raise ConvertError("the converted session would NOT give the same ground "
                           "truth: " + "; ".join(problems))
    if write:
        if (roll_dir / name).exists():
            raise ConvertError(f"{roll_dir / name} exists already")
        build(legacy, roll_dir / name)
        if fingerprint(_fixtures(legacy + [roll_dir / name])) != want:
            raise ConvertError("after writing, the ground truth differs — remove "
                               f"{roll_dir / name}")
    return {"roll": roll_dir.name, "status": "written" if write else "ok (dry run)",
            "session": name, "legacy": [d.name for d in legacy],
            "reviewed": res["reviewed"], "frames": len(res["stems"]),
            "crops": len(want["crops"]), "looks": len(want["look"]),
            "film_base": (want["film_base"] or {}).get("source")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("rolls", nargs="*", help="roll ids (default: every roll)")
    ap.add_argument("--write", action="store_true",
                    help="add the converted session to the fixtures (default: "
                         "check only)")
    args = ap.parse_args(argv)
    bad = 0
    for d in roll_dirs(args.rolls):
        try:
            r = convert(d, write=args.write)
        except ConvertError as ex:
            bad += 1
            print(f"{d.name}: REFUSED — {ex}")
            continue
        if "session" not in r:
            print(f"{d.name}: {r['status']}")
            continue
        print(f"{d.name}: {r['status']} — {', '.join(r['legacy'])} -> {r['session']} "
              f"[reviewed: {', '.join(r['reviewed']) or 'nothing'}], {r['frames']} "
              f"frames; same ground truth (crops {r['crops']}, looks {r['looks']}, "
              f"film base {r['film_base'] or 'none'})")
    if args.write and not bad:
        print("\nThe legacy folders are still there (the converted sessions win over "
              "them). Once you're happy, delete them — e.g. git rm -r "
              "<roll>/correct-crops <roll>/correct-inversion — and the rolls are "
              "purely new-format.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
