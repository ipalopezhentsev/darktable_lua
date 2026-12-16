"""Pre-flight report for a full auto_negadoctor recalibration (retrain_chain).

Read-only unless --delete-dead-caches. Run from the repo root:

    uv run python .claude/skills/full-recalibration/preflight.py [--delete-dead-caches]

Reports:
  1. per GT roll: its newest session (saved / reviewed / from), and whether a
     roll is NEW (one session only, never trained on) — plus check_gt_rolls's
     "!" notes (each one must be resolved or consciously accepted);
  2. the approved looks vs the direct inversion's per-frame reach: a frame whose
     shown offset / soft_clip / D_max / gamma lies beyond the median ± the
     model's RANGES cannot be reproduced by the network (worth knowing when the
     user changed how they grade, e.g. a new bias approach);
  3. how far each roll's approved look moved since the active inversion model
     was trained — rolls that moved next to rolls that didn't make two looks in
     one training pool;
  4. the environment: torch + CUDA, free disk on the drive of the repo, the
     tests/nn_cache sizes and its DEAD files — every dataset cache key hashes
     the roll's annotation files, so a cache file older than its roll's newest
     GT session (that reviewed what the dataset learns) can never be hit again.
"""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
NEGA = REPO / "auto_negadoctor"
ROLLS = NEGA / "tests" / "fixtures" / "rolls"
CACHE = NEGA / "tests" / "nn_cache"
# nn_cache subfolder -> the reviewed GT kind its dataset learns from
CACHE_KIND = {"direct": "look", "crop": "crop", "film_base": "film_base",
              "orientation": "orientation"}
GB = 1024 ** 3


def sessions(roll):
    """[(name, manifest dict)] of a roll's saved sessions, oldest first."""
    out = []
    for d in sorted(p for p in roll.glob("gt_*") if p.is_dir()):
        mf = d / "gt_session.json"
        man = json.loads(mf.read_text(encoding="utf-8")) if mf.is_file() else {}
        out.append((d, man))
    return out


def saved_time(sess_dir, man):
    s = man.get("saved")
    if s:
        return datetime.fromisoformat(s).timestamp()
    return sess_dir.stat().st_mtime


def report_rolls():
    print("== GT rolls (newest session)")
    newest = {}
    for roll in sorted(p for p in ROLLS.iterdir() if p.is_dir()):
        ss = sessions(roll)
        if not ss:
            continue
        d, man = ss[-1]
        newest[roll.name] = ss
        tag = "  NEW ROLL (one session)" if len(ss) == 1 else ""
        print(f"  {roll.name:14s} {d.name:28s} saved {man.get('saved', '?')}  "
              f"reviewed {','.join(man.get('reviewed', [])) or '(legacy)'}{tag}")
    return newest


def report_check_gt():
    print("\n== check_gt_rolls notes")
    r = subprocess.run([sys.executable, str(NEGA / "tests" / "check_gt_rolls.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", cwd=REPO)
    roll, notes = None, 0
    for line in r.stdout.splitlines():
        if line.startswith("ROLL "):
            roll = line[5:].strip()
        elif line.strip().startswith("!"):
            notes += 1
            print(f"  {roll}: {line.strip()[:400]}")
    tail = [l for l in r.stdout.splitlines() if "roll(s) checked" in l]
    print(f"  {tail[-1] if tail else '(no summary line)'}; {notes} note(s)")


def report_reach(newest):
    print("\n== approved looks vs the direct inversion's per-frame reach")
    sys.path.insert(0, str(NEGA))
    try:
        import nn_direct
        rng = nn_direct.RANGES
    except Exception as e:      # noqa: BLE001 — a report, not a gate
        print(f"  (skipped: nn_direct not importable: {e})")
        return
    vals = {k: [] for k in ("offset", "soft_clip", "D_max", "gamma")}
    where = {k: [] for k in vals}
    for roll, ss in newest.items():
        d = ss[-1][0]
        for f in sorted(d.glob("*_annotations.json")):
            p = (json.loads(f.read_text(encoding="utf-8")).get("shown") or {}).get("params")
            if not p:
                continue
            for k in vals:
                vals[k].append(float(p[k]))
                where[k].append(f"{roll}/{f.name.replace('_annotations.json', '')}")
    for k, v in vals.items():
        if not v:
            continue
        v = np.asarray(v)
        logk = k in ("D_max", "gamma")            # decoded as exp(prior + R*tanh)
        x = np.log(v) if logk else v
        med = np.median(x)
        out = np.abs(x - med) > rng[k]
        lo, hi = ((np.exp(med - rng[k]), np.exp(med + rng[k])) if logk
                  else (med - rng[k], med + rng[k]))
        msg = (f"  {k:9s} {len(v)} frames, range [{v.min():.3f} .. {v.max():.3f}], "
               f"reach around the median [{lo:.3f} .. {hi:.3f}]: "
               f"{int(out.sum())} outside")
        if out.any():
            worst = sorted(zip(np.abs(x - med)[out], np.asarray(where[k])[out],
                               v[out]), reverse=True)[:5]
            msg += " — e.g. " + ", ".join(f"{w} {val:.3f}" for _d, w, val in worst)
        print(msg)
    print("  (the prior is re-fitted from the GT at training, so the median is "
          "the centre; B&W rolls use their own prior)")


def active_inversion_created():
    """(preset, model name, ISO date) of darktable's active preset's direct
    inversion model, or None."""
    try:
        entry = next(l.strip() for l in (NEGA / "presets" / "active.txt")
                     .read_text(encoding="utf-8").splitlines()
                     if l.strip() and not l.lstrip().startswith("#"))
        stages = json.loads((NEGA / "presets" / f"{entry}.json").read_text(encoding="utf-8"))
        st = json.loads((NEGA / "presets" / "stages" / "inversion"
                         / f"{stages['inversion']}.json").read_text(encoding="utf-8"))
        model = next(v for k, v in _flat(st).items() if k == "INVERSION_NN_MODEL")
        meta = json.loads((NEGA / "presets" / "stages" / "inversion" / model
                           / "model.json").read_text(encoding="utf-8"))
        return entry, model, meta["created"]
    except (OSError, ValueError, KeyError, StopIteration):
        return None


def _flat(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and k != "_meta":
            out.update(_flat(v))
        elif k != "_meta":
            out[k] = v
    return out


def report_look_moves(newest):
    """Per roll: how far the approved look moved since the active inversion model
    was trained (its newest session saved before then vs today's newest). Rolls
    that moved a lot NEXT TO rolls that didn't = two looks in one training pool:
    the retrain then wins on the first and loses on the second (16Dec2026)."""
    info = active_inversion_created()
    print("\n== approved looks since the active inversion model was trained")
    if info is None:
        print("  (skipped: can't resolve the active preset's inversion model)")
        return
    entry, model, created = info
    print(f"  {entry} -> {model}, trained {created}")
    keys = ("offset", "exposure", "gamma", "black")
    for roll, ss in newest.items():
        before = [(d, m) for d, m in ss if saved_time(d, m)
                  < datetime.fromisoformat(created).timestamp()]
        if not before:
            print(f"  {roll:14s} NEW since then")
            continue
        a, b = _shown(before[-1][0]), _shown(ss[-1][0])
        common = sorted(set(a) & set(b))
        if not common:
            continue
        moved = sum(1 for s in common
                    if any(abs(float(b[s][k]) - float(a[s][k])) > 1e-6 for k in keys)
                    or any(abs(x - y) > 1e-6 for x, y in zip(b[s]["wb_low"], a[s]["wb_low"])))
        med = {k: float(np.median([float(b[s][k]) - float(a[s][k]) for s in common]))
               for k in keys}
        tag = "  LOOK MOVED" if abs(med["offset"]) > 0.01 or abs(med["gamma"]) > 0.1 else ""
        print(f"  {roll:14s} {moved:3d}/{len(common)} frames edited; median change "
              + ", ".join(f"{k} {v:+.3f}" for k, v in med.items()) + tag)
    print("  (LOOK MOVED on some rolls but not others: ask the user whether the "
          "unmoved rolls should get the same treatment before training)")


def _shown(sess):
    out = {}
    for f in sess.glob("*_annotations.json"):
        p = (json.loads(f.read_text(encoding="utf-8")).get("shown") or {}).get("params")
        if p:
            out[f.name.replace("_annotations.json", "")] = p
    return out


def dead_caches(newest):
    """[(path, size)] of nn_cache files older than their roll's newest session
    that reviewed the kind the dataset learns."""
    dead = []
    for sub, kind in CACHE_KIND.items():
        d = CACHE / sub
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if not f.is_file() or "__" not in f.name:
                continue
            roll = f.name.split("__", 1)[0]
            ss = newest.get(roll)
            if not ss:
                continue        # a roll no longer in fixtures: leave it
            rev = [saved_time(sd, m) for sd, m in ss
                   if not m or kind in m.get("reviewed", [])]
            if rev and f.stat().st_mtime < max(rev):
                dead.append((f, f.stat().st_size))
    return dead


def report_env(newest, delete):
    print("\n== environment")
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"  torch {torch.__version__}, CUDA "
              f"{torch.cuda.get_device_name(0) if cuda else 'NOT available'}")
    except ImportError:
        print("  torch NOT installed: run `uv sync --group nn` (the trainers need it)")
    free = shutil.disk_usage(REPO).free / GB
    print(f"  free disk: {free:.1f} GB  (a 14-roll chain writes ~6 GB of caches; "
          f"keep >= 15 GB: the mono crop once grew the pagefile until C: was full)")
    for sub in sorted(p for p in CACHE.iterdir() if p.is_dir()) if CACHE.is_dir() else []:
        size = sum(f.stat().st_size for f in sub.rglob("*") if f.is_file()) / GB
        print(f"  nn_cache/{sub.name}: {size:.1f} GB")
    dead = dead_caches(newest)
    total = sum(s for _f, s in dead) / GB
    print(f"  dead cache files (older than their roll's newest GT session): "
          f"{len(dead)}, {total:.1f} GB")
    if delete and dead:
        for f, _s in dead:
            f.unlink()
        print(f"  deleted {len(dead)} dead cache file(s), {total:.1f} GB freed")
    elif dead:
        print("  (--delete-dead-caches removes exactly these; they are rebuilt "
              "automatically and can never be hit again)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--delete-dead-caches", action="store_true")
    args = ap.parse_args()
    newest = report_rolls()
    report_check_gt()
    report_reach(newest)
    report_look_moves(newest)
    report_env(newest, args.delete_dead_caches)


if __name__ == "__main__":
    main()
