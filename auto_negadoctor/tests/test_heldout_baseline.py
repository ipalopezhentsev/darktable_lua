"""Held-out baselines for the NN trainers' verdicts (tests/heldout_baseline.py) —
fixture-free.

On a roll the base preset's model was TRAINED on, the verdict baseline is that
model's own held-out result, recorded in the calibration session it was trained
in, not a live in-sample score. The session is found by its weights file. Runs
in a TEMP calibrations folder — the real sessions are never touched.

Run: uv run python tests/test_heldout_baseline.py
"""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(TESTS_DIR)))   # repo root
sys.path.insert(0, os.path.dirname(TESTS_DIR))
sys.path.insert(0, TESTS_DIR)
import heldout_baseline as hb  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def _session(calib, name, weights, results):
    d = calib / name
    (d / "model").mkdir(parents=True)
    (d / "model" / "weights.npz").write_bytes(weights)
    (d / "model" / "model.json").write_text("{}")
    (d / "results.json").write_text(json.dumps(results))
    return d


def _model(root, name, weights, meta):
    d = root / name
    d.mkdir(parents=True)
    (d / "weights.npz").write_bytes(weights)
    (d / "model.json").write_text(json.dumps(meta))     # may differ from the session's
    return types.SimpleNamespace(path=d, meta=meta)


def test_recorded():
    print("recorded held-out results, found by the weights file:")
    with tempfile.TemporaryDirectory() as t:
        calib, presets = Path(t) / "calibrations", Path(t) / "presets"
        old = hb.CALIB_DIR
        hb.CALIB_DIR = calib
        try:
            folds = [{"roll": "A", "n": 3, "objective": 0.5, "containment_weight": 5.0},
                     {"roll": "B", "n": 4, "objective": 0.3, "containment_weight": 5.0}]
            _session(calib, "2026-01-01_000000_crop_nn_01", b"W1",
                     {"crop_nn": {"folds": folds}})
            _session(calib, "2026-01-02_000000_crop_nn_02", b"W2",
                     {"crop_nn": {"folds": [{"roll": "A", "n": 3, "objective": 9.0}]}})
            m = _model(presets, "m1", b"W1", {"trained_on_rolls": ["A"]})
            sess, rec = hb.recorded(m, "crop_nn")
            check("the session with the same weights is found",
                  sess == "2026-01-01_000000_crop_nn_01", sess)
            check("only rolls the model was trained on",
                  set(rec) == {"A"} and rec["A"]["objective"] == 0.5, rec)
            other = _model(presets, "m3", b"W3", {"trained_on_rolls": ["A"]})
            check("no session with these weights -> nothing",
                  hb.recorded(other, "crop_nn") == (None, {}))
            # B&W prior folds (bw_prior session layout) + film base per_frame
            _session(calib, "2026-01-03_000000_inversion_nn_direct_01", b"W4",
                     {"nn_direct": {"bw": {"folds": [
                         {"roll": "C", "median_total": 0.02, "over_clip": 0}]}}})
            m4 = _model(presets, "m4", b"W4", {"bw_prior_rolls": ["C"]})
            sess, rec = hb.recorded(m4, "nn_direct", bw=True)
            check("B&W prior folds", rec.get("C", {}).get("median_total") == 0.02, rec)
            _session(calib, "2026-01-04_000000_film_base_nn_01", b"W5",
                     {"verdict": {"adopt": True}, "per_frame": [
                         {"roll": "D", "error_d": 0.004, "stem": "X", "gt_source": "override"}]})
            m5 = _model(presets, "m5", b"W5", {"trained_on_rolls": ["D"]})
            sess, rec = hb.recorded(m5, "film_base_nn")
            check("film base: older sessions' out-of-fold per_frame records",
                  rec.get("D", {}).get("error_d") == 0.004, rec)
            check("note lines name the session",
                  any("2026-01-04" in ln
                      for ln in hb.note_lines([("D", sess, "0.0010 D")])))
        finally:
            hb.CALIB_DIR = old


def test_crop_substitution():
    print("crop trainer: baseline swapped only where the record is comparable:")
    import crop_nn_train as cnt
    with tempfile.TemporaryDirectory() as t:
        calib, presets = Path(t) / "calibrations", Path(t) / "presets"
        old_dir, old_for = hb.CALIB_DIR, cnt.an.crop_model_for
        hb.CALIB_DIR = calib
        try:
            _session(calib, "2026-01-01_000000_crop_nn_01", b"W1",
                     {"crop_nn": {"folds": [
                         {"roll": r, "n": n, "objective": o, "total_overtrim_area": o,
                          "total_undertrim_area": 0.0, "containment_violations": 1,
                          "median_edge_err": 0.001, "containment_weight": 5.0}
                         for r, n, o in (("A", 3, 0.5), ("B", 4, 0.6))]}})
            m = _model(presets, "m1", b"W1", {"trained_on_rolls": ["A", "B"]})
            cnt.an.crop_model_for = lambda cfg, bw: (m, None)
            folds = [{"roll": "A", "n": 3, "base_objective": 0.1},
                     {"roll": "B", "n": 5, "base_objective": 0.2},     # frames differ
                     {"roll": "C", "n": 2, "base_objective": 0.3}]     # never seen
            subs = cnt._heldout_baselines(folds, None, [], 5.0)
            check("trained roll: recorded held-out baseline",
                  folds[0]["base_objective"] == 0.5
                  and folds[0]["base_objective_insample"] == 0.1, folds[0])
            check("frame count differs: live baseline kept",
                  folds[1]["base_objective"] == 0.2 and "base_from" not in folds[1])
            check("roll it never saw: live baseline kept",
                  folds[2]["base_objective"] == 0.3 and "base_from" not in folds[2])
            check("one substitution reported", [s[0] for s in subs] == ["A"], subs)
            folds = [{"roll": "A", "n": 3, "base_objective": 0.1}]
            cnt._heldout_baselines(folds, None, [], 3.0)
            check("another containment weight: live baseline kept",
                  folds[0]["base_objective"] == 0.1)
        finally:
            hb.CALIB_DIR, cnt.an.crop_model_for = old_dir, old_for


def test_crop_redecide():
    print("crop: a record from before the roll guard is re-scored under it:")
    import crop_nn_train as cnt
    gm = (0.03, 0.03, 0.03, 0.03)
    frames = [{"stem": f"F{i}", "dims": [1000, 1500], "gt_margins": list(gm),
               "gt_rect": [0.03, 0.03, 0.94, 0.94]} for i in range(5)]
    old = [{"stem": f"F{i}", "edge_errs": [0.005, 0.0, 0.0, 0.0]} for i in range(5)]
    old[0]["edge_errs"][1] = 0.30            # ate 30% of the top (dense sky)
    red = cnt._redecide(old, frames, 5.0, use_wide=False)
    check("the deep edge is guarded", red and red["guarded_edges"] == 1, red)
    # after the guard each of the 5 frames over-trims only its 0.5% left edge
    # (0.5% of the width x the crop's 94% height; px rounding aside)
    check("objective = the guarded crops' cost",
          red and abs(red["objective"] - 5 * (0.005 * 0.94)) < 2e-3, red)
    check("a record decided with the guard is kept as it is",
          cnt._redecide([dict(r, deep_guard=False) for r in old], frames, 5.0,
                        use_wide=False) is None)
    check("frames that don't match -> None",
          cnt._redecide(old[:4], frames, 5.0, use_wide=False) is None)


def test_gt_digest():
    print("ground-truth digest: only the parts the trainer reads:")
    import convert_legacy_gt as clg
    fp = {"crops": {"F1": [0.1, 0.1, 0.9, 0.9]}, "look": {"F1": {"gamma": 5.0}},
          "base": {"F1": "abc"}, "film_base": {"stem": "F1", "rgb": [1, 0.5, 0.3]}}
    old = clg.fingerprint
    clg.fingerprint = lambda fixtures: fixtures
    try:
        d0 = {k: hb.gt_digest(fp, k) for k in hb.GT_PARTS}
        look = dict(fp, look={"F1": {"gamma": 5.2}})
        check("a look edit moves the direct inversion's digest only",
              hb.gt_digest(look, "nn_direct") != d0["nn_direct"]
              and hb.gt_digest(look, "crop_nn") == d0["crop_nn"]
              and hb.gt_digest(look, "film_base_nn") == d0["film_base_nn"])
        crop = dict(fp, crops={"F1": [0.1, 0.1, 0.9, 0.8]})
        check("a crop edit moves the crop's and the direct inversion's (scored "
              "over the crop)",
              hb.gt_digest(crop, "crop_nn") != d0["crop_nn"]
              and hb.gt_digest(crop, "nn_direct") != d0["nn_direct"]
              and hb.gt_digest(crop, "film_base_nn") == d0["film_base_nn"])
        base = dict(fp, film_base={"stem": "F2", "rgb": [1, 0.5, 0.3]})
        check("a film-base change moves the film base's only",
              hb.gt_digest(base, "film_base_nn") != d0["film_base_nn"]
              and hb.gt_digest(base, "crop_nn") == d0["crop_nn"])
        check("gt_digests skips a roll without ground-truth files",
              set(hb.gt_digests([{"id": "A", "fixtures": fp}, {"id": "B"}],
                                "crop_nn")) == {"A"})
    finally:
        clg.fingerprint = old
    model = types.SimpleNamespace(meta={"heldout_gt_digests": {"A": "d1"}})
    check("same digest in the record -> usable",
          hb.stale_reason({"gt_digest": "d1"}, "A", "d1") is None)
    check("another digest in the record -> stale",
          "d0 -> d1" in (hb.stale_reason({"gt_digest": "d0"}, "A", "d1") or ""))
    check("no digest in the record -> the model's backfilled one decides",
          hb.stale_reason({}, "A", "d2", model) is not None
          and hb.stale_reason({}, "A", "d1", model) is None)
    check("neither (an older session) -> trusted",
          hb.stale_reason({}, "B", "d1", model) is None)
    check("no current digest -> can't tell, trusted",
          hb.stale_reason({"gt_digest": "d0"}, "A", None) is None)


def test_crop_stale_gt():
    print("crop trainer: a record made on older ground truth is not used:")
    import crop_nn_train as cnt
    with tempfile.TemporaryDirectory() as t:
        calib, presets = Path(t) / "calibrations", Path(t) / "presets"
        old_dir, old_for = hb.CALIB_DIR, cnt.an.crop_model_for
        hb.CALIB_DIR = calib
        try:
            _session(calib, "2026-01-01_000000_crop_nn_01", b"W1",
                     {"crop_nn": {"folds": [
                         {"roll": r, "n": 3, "objective": 0.5, "total_overtrim_area": 0.5,
                          "total_undertrim_area": 0.0, "containment_violations": 1,
                          "median_edge_err": 0.001, "containment_weight": 5.0,
                          "gt_digest": g}
                         for r, g in (("A", "a1"), ("B", "b1"), ("C", None))]}})
            m = _model(presets, "m1", b"W1", {"trained_on_rolls": ["A", "B", "C"],
                                              "heldout_gt_digests": {"C": "c0"}})
            cnt.an.crop_model_for = lambda cfg, bw: (m, None)
            folds = [{"roll": r, "n": 3, "base_objective": 0.1} for r in "ABC"]
            subs = cnt._heldout_baselines(folds, None, [], 5.0,
                                          gt_now={"A": "a1", "B": "b2", "C": "c1"})
            check("unchanged ground truth: recorded held-out baseline",
                  folds[0]["base_objective"] == 0.5 and "base_stale" not in folds[0])
            check("re-saved ground truth: live baseline kept, marked stale",
                  folds[1]["base_objective"] == 0.1
                  and "b1 -> b2" in folds[1].get("base_stale", ""), folds[1])
            check("an older record judged by the model's backfilled digest",
                  folds[2]["base_objective"] == 0.1 and folds[2].get("base_stale"),
                  folds[2])
            check("only the valid record substituted", [s[0] for s in subs] == ["A"],
                  subs)
            lines = hb.stale_lines(folds)
            check("the report names the stale rolls (‡)",
                  lines and lines[0].startswith("‡")
                  and sum(ln.startswith("- ") for ln in lines) == 2, lines)
            check("no stale fold -> no report lines", hb.stale_lines(folds[:1]) == [])
        finally:
            hb.CALIB_DIR, cnt.an.crop_model_for = old_dir, old_for


def main():
    test_recorded()
    test_crop_substitution()
    test_crop_redecide()
    test_gt_digest()
    test_crop_stale_gt()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
