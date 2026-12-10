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
    old, old_pic = clg.fingerprint, hb._picture_part
    clg.fingerprint = lambda fixtures: fixtures
    # the direct inversion's picture: here the "look" stands for it
    hb._picture_part = lambda fx: {"crops": fx["crops"],
                                   "picture": fx.get("picture", fx["look"])}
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
        # 2026-12-09: the direct inversion's digest is of the PICTURE ("2:…")
        d = d0["nn_direct"]
        check("the direct inversion's digest is the picture's ('2:'), the older "
              "formula's kept as .legacy; the others unchanged",
              d.startswith("2:") and d.legacy and not d.legacy.startswith("2:")
              and not d0["crop_nn"].startswith("2:")
              and getattr(d0["crop_nn"], "legacy", None) is None, (d, d.legacy))
        moved = dict(fp, look={"F1": {"gamma": 5.2}}, picture=fp["look"])
        m = hb.gt_digest(moved, "nn_direct")
        check("other edits, the same picture (a session moved onto another "
              "preset): the same digest, only the older formula's moves",
              m == d and m.legacy != d.legacy)
        check("a record by the older formula is compared by it",
              hb.stale_reason({"gt_digest": d.legacy}, "A", d) is None
              and hb.stale_reason({"gt_digest": d.legacy}, "A", m) is not None)
        check("a record by the picture formula is compared by it",
              hb.stale_reason({"gt_digest": str(d)}, "A", m) is None
              and hb.stale_reason({"gt_digest": str(d)}, "A",
                                  hb.gt_digest(look, "nn_direct")) is not None)
        check("…and it is stored as a plain string",
              json.loads(json.dumps({"gt_digest": d}))["gt_digest"] == str(d))
    finally:
        clg.fingerprint, hb._picture_part = old, old_pic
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


def test_carried_bw_prior():
    print("a B&W prior carried over from the base model (its retrain lost):")
    import nn_direct_train as ndt
    with tempfile.TemporaryDirectory() as t:
        calib, presets = Path(t) / "calibrations", Path(t) / "presets"
        old_dir = hb.CALIB_DIR
        old_cfg, old_get = ndt.nn_direct_dataset._base_cfg, ndt.nd.get_model
        hb.CALIB_DIR = calib
        try:
            bw_folds = lambda v: {"nn_direct": {"bw_folds": [   # noqa: E731
                {"roll": "C", "median_total": v, "over_clip": 0}]}}
            # the base model's own training session: its B&W prior's record
            _session(calib, "2026-01-01_000000_inversion_nn_direct_01", b"OLD",
                     bw_folds(0.02))
            prior = {"D_max": 0.6, "offset": 0.01, "gamma": 1.5, "soft_clip": 0.75}
            base = _model(presets, "base", b"OLD",
                          {"prior_bw": prior, "bw_prior_rolls": ["C"],
                           "upstream_digests": {"crop": "c1"}})
            base.name, base.prior_bw = "base", prior
            ndt.nn_direct_dataset._base_cfg = lambda preset: types.SimpleNamespace(
                INVERSION_NN_MODEL="base")
            ndt.nd.get_model = lambda name: base
            new = types.SimpleNamespace(meta={"prior": {}}, prior_bw=None)
            src = ndt._carry_base_prior_bw(new, "some_preset")
            check("carried from the base model", src == "base", src)
            check("the base's prior is in the new model (meta + runtime)",
                  new.meta.get("prior_bw") == prior and new.prior_bw is not None
                  and float(new.prior_bw["gamma"]) == 1.5, new.meta)
            check("it names the session of that prior's held-out record",
                  new.meta.get("bw_prior_session")
                  == "2026-01-01_000000_inversion_nn_direct_01", new.meta)
            check("and the upstream that prior was fitted on",
                  new.meta.get("bw_prior_upstream_digests") == {"crop": "c1"})
            # the new model's own session recorded the prior that was NOT written
            _session(calib, "2026-01-02_000000_inversion_nn_direct_02", b"NEW",
                     bw_folds(0.05))
            m = _model(presets, "new", b"NEW", new.meta)
            sess, rec = hb.recorded(m, "nn_direct", bw=True)
            check("its B&W baseline = the carried prior's record, not the losing one",
                  sess == "2026-01-01_000000_inversion_nn_direct_01"
                  and rec.get("C", {}).get("median_total") == 0.02, (sess, rec))
            # the next retrain loses too: carried from the carried model
            m.name, m.prior_bw = "new", new.prior_bw
            ndt.nd.get_model = lambda name: m
            again = types.SimpleNamespace(meta={}, prior_bw=None)
            check("carried again: the original record's session is kept",
                  ndt._carry_base_prior_bw(again, "p") == "new"
                  and again.meta.get("bw_prior_session")
                  == "2026-01-01_000000_inversion_nn_direct_01", again.meta)
            ndt.nd.get_model = lambda name: base
            base.prior_bw = None
            base.meta = {}
            check("a base model without a B&W prior: nothing to carry",
                  ndt._carry_base_prior_bw(
                      types.SimpleNamespace(meta={}, prior_bw=None), "p") is None)
        finally:
            hb.CALIB_DIR = old_dir
            ndt.nn_direct_dataset._base_cfg, ndt.nd.get_model = old_cfg, old_get


def test_bw_prior_always():
    print("bw_prior_always: a losing B&W prior is still written (from-scratch retrain):")
    import numpy as np
    import nn_direct_train as ndt
    names = ("score_frames", "fit_prior_bw", "predict_bw", "prior_model",
             "_heldout_baselines", "_hb")
    saved = {k: getattr(ndt, k) for k in names}
    data = types.SimpleNamespace(n=4, feats=np.zeros((4, 3)), roll_ids=["A", "B"],
                                 rolls=["A", "A", "B", "B"], base=[None] * 4)
    prior = {"D_max": 0.6, "offset": 0.01, "gamma": 1.5, "soft_clip": 0.75,
             "tone_lo": 0.1, "tone_hi": 0.9}
    out = {}
    try:
        # the baseline (data.base: None) scores 0.01, the B&W prior 0.05: it loses
        ndt.score_frames = lambda d, idx, ps, clip: [
            {"total": 0.01 if p is None else 0.05, "clip": 0.0, "over_clip": False}
            for p in ps]
        ndt.fit_prior_bw = lambda d, idx, modes: dict(prior)
        ndt.predict_bw = lambda m, d, idx: ["P"] * len(idx)
        ndt.prior_model = lambda *a, **k: None
        ndt._heldout_baselines = lambda *a, **k: []
        ndt._hb = lambda: types.SimpleNamespace(note_lines=lambda s: [],
                                                refold_lines=lambda f: [],
                                                stale_lines=lambda f: [],
                                                mark=lambda f: "")
        for always in (False, True):
            md = []
            res = ndt.bw_section(data, {"bw_prior_always": always, "base_preset": "x"},
                                 None, 0.003, True, lambda m: None, md)
            out[always] = (res, "".join(md))
    finally:
        for k, v in saved.items():
            setattr(ndt, k, v)
    (p0, _r0, v0, _e0), md0 = out[False]
    (p1, _r1, v1, e1), md1 = out[True]
    check("the B&W verdict loses either way",
          v0["adopt"] is False and v1["adopt"] is False, (v0, v1))
    check("default: not written (the base model's prior gets carried instead)",
          p0 is None and "NOT written" in md0)
    check("bw_prior_always: the fresh prior is written, and the report says so",
          p1 == prior and e1["written_despite_verdict"]
          and "DESPITE the lost verdict" in md1, md1[-200:])


def _refold_session(calib, name, of, gt_match, results):
    """A `refold` session that rebuilt `of`'s fold models."""
    d = calib / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(
        {"kind": "x", "fit": {"method": "refold", "session": of}}))
    (d / "results.json").write_text(json.dumps(
        dict(results, reproduces=of, reproduction={"gt_match": gt_match})))
    return d


def test_roll_as_of():
    print("ground truth AS OF a time: only the sessions saved before it:")
    import run_quality_tests as rqt
    with tempfile.TemporaryDirectory() as t:
        roll = Path(t) / "R"
        s1, s2 = roll / "gt_2026-01-01_1200", roll / "gt_2026-01-05_0930"
        for d in (s1, s2):
            d.mkdir(parents=True)
            (d / "F1_annotations.json").write_text(json.dumps({"stem": "F1"}))
        (s1 / "gt_session.json").write_text(json.dumps(
            {"reviewed": ["crop"], "saved": "2026-01-01T12:00:07"}))
        check("saved time from gt_session.json",
              rqt.gt_session_saved(s1) == "2026-01-01T12:00:07")
        check("…else from the folder name",
              rqt.gt_session_saved(s2) == "2026-01-05T09:30:00")
        check("a converted session's name (date only)",
              rqt.gt_session_saved(Path(t) / "gt_0_converted_2026-12-01")
              == "2026-12-01T00:00:00")
        fx = sorted(roll.rglob("*_annotations.json"))
        r = {"id": "R", "dir": roll, "fixtures": fx, "gt": {"crop"}}
        then = rqt.roll_as_of(r, "2026-01-03T00:00:00")
        check("a session saved later is left out",
              [f.parent.name for f in then["fixtures"]] == [s1.name],
              then["fixtures"])
        check("…the rest of the roll is unchanged, kinds re-derived",
              then["id"] == "R" and then["dir"] == roll and "crop" in then["gt"]
              and r["fixtures"] == fx)
        check("as of later: both sessions",
              len(rqt.roll_as_of(r, "2026-02-01T00:00:00")["fixtures"]) == 2)


def test_fold_source():
    print("kept fold models: the training session's own, else a verified refold's:")
    with tempfile.TemporaryDirectory() as t:
        calib, presets = Path(t) / "calibrations", Path(t) / "presets"
        old = hb.CALIB_DIR
        hb.CALIB_DIR = calib
        try:
            _session(calib, "2026-01-01_000000_crop_nn_01", b"W1", {"crop_nn": {
                "folds": [{"roll": "A", "objective": 0.5, "fold_model": "folds/A"},
                          {"roll": "B", "objective": 0.6}]}})
            m1 = _model(presets, "m1", b"W1", {"trained_on_rolls": ["A", "B"]})
            sess, rec = hb.fold_source(m1, "crop_nn")
            check("the training session keeps them itself",
                  sess == "2026-01-01_000000_crop_nn_01" and set(rec) == {"A"}, rec)
            check("fold_model_dir is inside that session",
                  hb.fold_model_dir(sess, rec["A"])
                  == calib / "2026-01-01_000000_crop_nn_01" / "folds" / "A")
            # an older session without fold models, rebuilt twice: one refold
            # whose ground truth didn't match (not used), a newer one that did
            old_s = "2026-01-02_000000_crop_nn_02"
            _session(calib, old_s, b"W2", {"crop_nn": {"folds": [
                {"roll": "A", "objective": 0.4}]}})
            m2 = _model(presets, "m2", b"W2", {"trained_on_rolls": ["A"]})
            check("no fold models anywhere -> nothing",
                  hb.fold_source(m2, "crop_nn") == (None, {}))
            folds = {"crop_nn": {"folds": [{"roll": "A", "objective": 0.4,
                                            "fold_model": "folds/A"}]}}
            _refold_session(calib, "2026-01-03_000000_crop_nn_03", old_s, False, folds)
            check("a refold on other ground truth is not used",
                  hb.fold_source(m2, "crop_nn") == (None, {}))
            _refold_session(calib, "2026-01-04_000000_crop_nn_04", old_s, True, folds)
            sess, rec = hb.fold_source(m2, "crop_nn")
            check("the verified refold stands in for the session",
                  sess == "2026-01-04_000000_crop_nn_04" and set(rec) == {"A"},
                  (sess, rec))
            check("reproductions lists only the verified one",
                  [d.name for d in hb.reproductions(old_s)]
                  == ["2026-01-04_000000_crop_nn_04"])
            # B&W prior folds keep the prior itself
            _session(calib, "2026-01-05_000000_inversion_nn_direct_01", b"W5",
                     {"nn_direct": {"bw_folds": [
                         {"roll": "C", "median_total": 0.02, "prior_bw": {"gamma": 1.5}},
                         {"roll": "D", "median_total": 0.03}]}})
            m5 = _model(presets, "m5", b"W5", {"bw_prior_rolls": ["C", "D"]})
            sess, rec = hb.fold_source(m5, "nn_direct", bw=True)
            check("B&W: the folds that kept their prior",
                  set(rec) == {"C"} and rec["C"]["prior_bw"]["gamma"] == 1.5, rec)
            check("markers: § fold model, † recorded, none live",
                  hb.mark({"base_from": "s", "base_refold": "s"}) == " §"
                  and hb.mark({"base_from": "s"}) == " †" and hb.mark({}) == "")
        finally:
            hb.CALIB_DIR = old


def test_reproduction():
    print("refold: rebuilt folds checked against the session's records:")
    with tempfile.TemporaryDirectory() as t:
        calib = Path(t) / "calibrations"
        old = hb.CALIB_DIR
        hb.CALIB_DIR = calib
        try:
            legacy = hb.Digest("2:zz")
            legacy.legacy = "bb"
            s = _session(calib, "2026-01-01_000000_inversion_nn_direct_01", b"W", {
                "nn_direct": {"folds": [
                    {"roll": "A", "median_total": 0.03, "gt_digest": "2:aa"},
                    {"roll": "B", "median_total": 0.04, "gt_digest": "bb"},
                    {"roll": "C", "median_total": 0.05}],
                    "bw_folds": [{"roll": "D", "median_total": 0.02,
                                  "gt_digest": "2:dd"}]}})
            new = [{"roll": "A", "median_total": 0.03, "gt_digest": hb.Digest("2:aa")},
                   {"roll": "B", "median_total": 0.041, "gt_digest": legacy},
                   {"roll": "C", "median_total": 0.05, "gt_digest": None}]
            bw = [{"roll": "D", "median_total": 0.02, "gt_digest": hb.Digest("2:dd")}]
            rep = hb.reproduction(s, "nn_direct", "median_total", new, bw)
            check("same ground truth everywhere (an older record by its formula, one "
                  "without a digest by its value) -> used",
                  rep["gt_match"] and len(rep["rows"]) == 4
                  and abs(rep["max_abs_diff"] - 0.001) < 1e-12, rep)
            other = [dict(new[0], gt_digest=hb.Digest("2:xx"))] + new[1:]
            rep2 = hb.reproduction(s, "nn_direct", "median_total", other, bw)
            check("another ground truth on one roll -> not used",
                  not rep2["gt_match"] and not rep2["rows"][0]["ok"], rep2["rows"][0])
            moved = new[:2] + [dict(new[2], median_total=0.06)]
            check("no digest and the value moved -> not used",
                  not hb.reproduction(s, "nn_direct", "median_total", moved,
                                      bw)["gt_match"])
            check("a roll the session never held out -> not used",
                  not hb.reproduction(s, "nn_direct", "median_total",
                                      new + [{"roll": "E", "median_total": 0.1}],
                                      bw)["gt_match"])
            lines = "\n".join(hb.reproduction_lines(rep2, "2026-01-01T00:00:00"))
            check("the report says when it is not used",
                  "NOT used" in lines and "NOT the same" in lines, lines[-300:])
        finally:
            hb.CALIB_DIR = old


def test_refold_setup():
    print("refold setup: the session's own options + base preset, GT as of then:")
    import auto_negadoctor as an
    import run_quality_tests as rqt
    with tempfile.TemporaryDirectory() as t:
        calib = Path(t) / "calibrations"
        saved = (hb.CALIB_DIR, rqt.discover_rolls, rqt.roll_as_of)
        hb.CALIB_DIR = calib
        asked = []
        rqt.discover_rolls = lambda *a, **k: [{"id": "A"}, {"id": "B"}]
        rqt.roll_as_of = lambda r, when: (asked.append(when), dict(r, then=when))[1]

        def sess(name, kind="crop_nn", **fit):
            d = calib / name
            d.mkdir(parents=True)
            (d / "config.json").write_text(json.dumps(
                {"kind": kind, "rolls": ["A", "B"], "created": "2026-01-01T10:00:00",
                 "base_preset": an.DEFAULT_PRESET,
                 "fit": dict({"method": "train", "cross_validate": True,
                              "cv_final_fit": True, "epochs": 7}, **fit)}))
            return name

        def refused(fit, kind="crop_nn"):
            try:
                hb.refold_setup(fit, kind)
            except ValueError as e:
                return str(e)
            return None
        try:
            ok = sess("S1")
            d, fit, rolls = hb.refold_setup({"session": ok}, "crop_nn")
            check("its options, cross-validation only, no final model, its base",
                  d.name == ok and fit["epochs"] == 7 and fit["method"] == "train"
                  and fit["cross_validate"] and fit["cv_final_fit"] is False
                  and fit["base_preset"] == an.DEFAULT_PRESET, fit)
            check("its rolls, each with the ground truth as of its start",
                  [r["id"] for r in rolls] == ["A", "B"]
                  and asked == ["2026-01-01T10:00:00"] * 2, asked)
            check("no session named -> refused", refused({}))
            check("another kind's session -> refused",
                  refused({"session": ok}, "film_base_nn"))
            check("a session without cross-validation -> refused",
                  refused({"session": sess("S2", cross_validate=False)}))
            check("another base preset asked for -> refused",
                  "own base preset" in (refused({"session": ok,
                                                 "base_preset": "other"}) or ""))
            check("a base preset this process did not load -> refused",
                  "this process loaded" in (refused(
                      {"session": sess("S3", base_preset="chain_x")}) or ""))
            rqt.discover_rolls = lambda *a, **k: [{"id": "A"}]
            check("a roll without local TIFFs -> refused",
                  "no local TIFFs" in (refused({"session": ok}) or ""))
        finally:
            hb.CALIB_DIR, rqt.discover_rolls, rqt.roll_as_of = saved


def test_fold_baselines():
    print("trainers: the base model's fold model on today's ground truth (§) "
          "comes first:")
    import crop_nn_train as cnt
    import nn_direct_train as ndt
    import film_base_nn_train as fbt
    with tempfile.TemporaryDirectory() as t:
        calib, presets = Path(t) / "calibrations", Path(t) / "presets"
        old_dir, old_for, old_fb = hb.CALIB_DIR, cnt.an.crop_model_for, cnt._fold_baseline
        hb.CALIB_DIR = calib
        try:
            _session(calib, "2026-01-01_000000_crop_nn_01", b"W1", {"crop_nn": {
                "folds": [{"roll": r, "n": 3, "objective": 0.5,
                           "total_overtrim_area": 0.5, "total_undertrim_area": 0.0,
                           "containment_violations": 1, "median_edge_err": 0.001,
                           "containment_weight": 5.0, "gt_digest": r.lower() + "0",
                           **({"fold_model": f"folds/{r}"} if r != "B" else {})}
                          for r in "ABC"]}})
            m = _model(presets, "m1", b"W1", {"trained_on_rolls": ["A", "B", "C"]})
            m.mono = False
            cnt.an.crop_model_for = lambda cfg, bw: (m, None)
            seen = []

            def fake(fsess, rec, data, roll, W):
                seen.append((fsess, rec["fold_model"], roll))
                return None if roll == "C" else {
                    "objective": 0.7, "total_overtrim_area": 0.6,
                    "total_undertrim_area": 0.02, "containment_violations": 2,
                    "median_edge_err": 0.002}
            cnt._fold_baseline = fake
            folds = [{"roll": r, "n": 3, "base_objective": 0.1} for r in "ABC"]
            subs = cnt._heldout_baselines(folds, None, [], 5.0,
                                          data=types.SimpleNamespace(frames=[], rolls=[]),
                                          gt_now={"A": "a1", "B": "b0", "C": "c0"})
            a, b, c = folds
            check("re-saved ground truth + a kept fold model: § on today's GT",
                  a["base_objective"] == 0.7 and a["base_refold"]
                  and a["base_containment_violations"] == 2
                  and a["base_objective_insample"] == 0.1 and "base_stale" not in a, a)
            check("no fold model kept: the recorded held-out result (†)",
                  b["base_objective"] == 0.5 and not b.get("base_refold")
                  and b["base_from"], b)
            check("a fold model that can't run here: falls back to the record",
                  c["base_objective"] == 0.5 and not c.get("base_refold"), c)
            check("only the † ones are returned as substitutions",
                  sorted(s_[0] for s_ in subs) == ["B", "C"], subs)
            check("the fold model was looked up in its session",
                  ("2026-01-01_000000_crop_nn_01", "folds/A", "A") in seen, seen)
            lines = hb.refold_lines(folds)
            check("§ report lines name the fold model's session",
                  lines and lines[0].startswith("§") and "2026-01-01" in lines[2]
                  and sum(ln.startswith("- ") for ln in lines) == 1, lines)
            folds = [{"roll": "A", "n": 3, "base_objective": 0.1}]
            cnt._heldout_baselines(folds, None, [], 5.0, gt_now={"A": "a1"})
            check("without the data (no frames to score): as before (‡ stale)",
                  folds[0]["base_objective"] == 0.1 and folds[0].get("base_stale"))
        finally:
            hb.CALIB_DIR, cnt.an.crop_model_for = old_dir, old_for
            cnt._fold_baseline = old_fb
        # the direct inversion (colour + B&W) and the film base, same rule
        calib2 = Path(t) / "calibrations2"
        old_cfg, old_get, old_nfb = (ndt.nn_direct_dataset._base_cfg, ndt.nd.get_model,
                                     ndt._fold_baseline)
        hb.CALIB_DIR = calib2
        try:
            _session(calib2, "2026-01-01_000000_inversion_nn_direct_01", b"D1",
                     {"nn_direct": {
                         "folds": [{"roll": "A", "median_total": 0.03,
                                    "over_clip": 0, "gt_digest": "a0",
                                    "fold_model": "folds/A"}],
                         "bw_folds": [{"roll": "C", "median_total": 0.02,
                                       "over_clip": 0, "prior_bw": {"gamma": 1.5}}]}})
            base = _model(presets, "d1", b"D1", {"trained_on_rolls": ["A"],
                                                 "bw_prior_rolls": ["C"]})
            base.prior_bw = {"gamma": 1.5}
            ndt.nn_direct_dataset._base_cfg = lambda preset: types.SimpleNamespace(
                INVERSION_NN_MODEL="d1")
            ndt.nd.get_model = lambda name: base
            ndt._fold_baseline = (lambda b_, fsess, rec, data, roll, clip, bw:
                                  (0.05 if bw else 0.04, 1))
            folds = [{"roll": "A", "median_base_total": 0.01, "base_over_clip": 0}]
            ndt._heldout_baselines(folds, "p", gt_now={"A": "a1"}, data=object(),
                                   clip_budget=0.01)
            check("direct inversion: § on today's GT",
                  folds[0]["median_base_total"] == 0.04 and folds[0]["base_over_clip"] == 1
                  and folds[0]["base_refold"], folds[0])
            bwf = [{"roll": "C", "median_base_total": 0.01, "base_over_clip": 0}]
            ndt._heldout_baselines(bwf, "p", bw=True, data=object(), clip_budget=0.01)
            check("…and its B&W prior's fold prior",
                  bwf[0]["median_base_total"] == 0.05 and bwf[0]["base_refold"], bwf[0])
        finally:
            ndt.nn_direct_dataset._base_cfg, ndt.nd.get_model = old_cfg, old_get
            ndt._fold_baseline = old_nfb
            hb.CALIB_DIR = old_dir
        calib3 = Path(t) / "calibrations3"
        o_load, o_get, o_tl, o_score = (fbt.fbn.FilmBaseModel.load, fbt.fbn.get_model,
                                        fbt.an._tuning.load, fbt.score_roll)
        hb.CALIB_DIR = calib3
        try:
            _session(calib3, "2026-01-01_000000_film_base_nn_01", b"F1",
                     {"film_base_nn": {"folds": [
                         {"roll": "A", "error_d": 0.004, "stem": "S",
                          "gt_source": "override", "fold_model": "folds/A"}]}})
            fm = _model(presets, "f1", b"F1", {"trained_on_rolls": ["A"]})
            fbt.an._tuning.load = lambda preset: types.SimpleNamespace(
                FILM_BASE_NN_MODEL="f1")
            fbt.fbn.get_model = lambda name: fm
            fbt.fbn.FilmBaseModel.load = classmethod(lambda cls, p: "FOLD")
            fbt.score_roll = lambda ds, model, tol: {"error_d": 0.031 if model == "FOLD"
                                                     else 0.0}
            recs = [{"roll": "A", "stem": "S2", "gt_source": "approved_auto",
                     "base_error_d": 0.001, "base_right": True}]
            fbt._heldout_baselines(recs, "p", 0.02, data=[{"roll": "A"}])
            check("film base: § even where the approved base moved to another frame",
                  recs[0]["base_error_d"] == 0.031 and recs[0]["base_right"] is False
                  and recs[0]["base_refold"], recs[0])
        finally:
            fbt.fbn.FilmBaseModel.load, fbt.fbn.get_model = o_load, o_get
            fbt.an._tuning.load, fbt.score_roll = o_tl, o_score
            hb.CALIB_DIR = old_dir


def main():
    test_recorded()
    test_crop_substitution()
    test_crop_redecide()
    test_gt_digest()
    test_crop_stale_gt()
    test_carried_bw_prior()
    test_bw_prior_always()
    test_roll_as_of()
    test_fold_source()
    test_reproduction()
    test_refold_setup()
    test_fold_baselines()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
