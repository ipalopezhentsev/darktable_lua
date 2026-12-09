"""Continuous-edit annotation seeding follows the darktable state (fixture-free).

The annotate-apply flow seeds the debug UI from the durable sidecar next to the
raw (`<stem>.negadoctor_annotations.json`), else from the applied XMP. The XMP is
the source of truth: a saved edit must NOT come back once the inversion was
removed in darktable (AutoNegadoctor_Remove), even when the export folder is
reused and still holds the previous session's `{stem}_annotations.json`.

Simulates the user-reported sequence end to end on the Python side:
  1. clean frame, session edits, close with apply + keep temp
  2. Remove in darktable (XMP has no negadoctor any more)
  3. re-run on the SAME (reused) folder -> must start fresh
plus: re-run without Remove continues the edit; a darkroom tweak of negadoctor
wins over the sidecar; unapplied work on a still-clean frame carries over; a
legacy (unstamped) sidecar is ignored once the frame is clean.
Orientation (orientation_state.txt): the sidecar is stamped with the flip state
the apply leaves; a changed BASE orientation makes it stale (its rects are in
another frame), a turn made in darktable since drops only its turn marking; a
crop rebuilt from a turned XMP is mapped back into the export's frame.

Run: uv run python auto_negadoctor/tests/test_continuous_edit.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import auto_negadoctor as an
import nega_model as nm
from common import orientation as ori

_fail = 0


def check(cond, msg):
    global _fail
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        _fail += 1


def _params_hex(exposure):
    p = {"film_stock": 1, "Dmin": [0.8, 0.33, 0.17, 1.0],
         "wb_high": [1.0, 1.1, 1.2, 1.0], "wb_low": [1.0, 0.9, 0.8, 1.0],
         "D_max": 1.72, "offset": 0.006, "black": 0.02, "gamma": 5.0,
         "soft_clip": 0.75, "exposure": exposure}
    return nm.encode_negadoctor_params(p)


USER_EDIT = {"stem": "DSC_0001", "notes": "my edit",
             "print_overrides": {"exposure": {"corrected": 1.5}}}


def _session_ann(session):
    p = Path(session) / "DSC_0001_annotations.json"
    return json.loads(p.read_text()) if p.exists() else None


def _close(session, stem_to_src, applied_state, apply, params_hex=None):
    """Emulate the UI closing (it saved USER_EDIT) + main()'s persist step."""
    (Path(session) / "DSC_0001_annotations.json").write_text(json.dumps(USER_EDIT))
    (Path(session) / "close_choices.txt").write_text(
        f"apply={1 if apply else 0}\ndelete_temp=0\n")
    if apply:
        (Path(session) / "applied_results.txt").write_text(
            f"OK|DSC_0001|params={params_hex}|crop=0.1,0.1,0.9,0.9\n")
    an.persist_durable_annotations(stem_to_src, session, applied_state)


def _reuse(session):
    """What the Lua reuse branch deletes before re-running."""
    for name in ("close_choices.txt", "applied_results.txt", "applied_state.txt"):
        (Path(session) / name).unlink(missing_ok=True)


def _state(session, base, now):
    (Path(session) / ori.STATE_FILE).write_text(f"DSC_0001|base={base}|now={now}\n")


def orientation(tmp):
    import struct
    raw_dir = Path(tmp) / "roll_o"
    raw_dir.mkdir()
    session = Path(tmp) / "darktable_autonegadoctor_2"
    session.mkdir()
    stem_to_src = {"DSC_0001": str(raw_dir / "DSC_0001.NEF")}
    durable = raw_dir / ("DSC_0001" + an.DURABLE_ANN_SUFFIX)
    applied = _params_hex(1.5)
    turned = ori.compose(1, ori.CW)          # the preset FLIP_Y, turned clockwise
    edit = dict(USER_EDIT, orientation={"auto": 0, "corrected": ori.CW})

    print("7) a turn applied: the sidecar records the flip state it leaves")
    _state(session, 1, 1)
    (session / "DSC_0001_annotations.json").write_text(json.dumps(edit))
    (session / "close_choices.txt").write_text("apply=1\ndelete_temp=0\n")
    (session / "applied_results.txt").write_text(
        f"OK|DSC_0001|params={applied}|crop=0.1,0.1,0.9,0.9|flip={turned}|flip_base=1\n")
    an.persist_durable_annotations(stem_to_src, session, {})
    stamp = json.loads(durable.read_text()).get(an.DURABLE_FLIP_KEY)
    check(stamp == {"base": 1, "now": turned}, f"stamped {stamp}")

    print("8) re-run: darktable shows the turn -> the sidecar continues")
    _reuse(session)
    _state(session, 1, turned)
    st_applied = {"DSC_0001": {"negadoctor": applied, "crop": None}}
    an.seed_session_annotations(stem_to_src, st_applied, session)
    ann = _session_ann(session) or {}
    check(ann.get("notes") == "my edit"
          and (ann.get("orientation") or {}).get("corrected") == ori.CW,
          "sidecar used, its turn kept")

    print("9) turned again in darktable since -> only the turn marking is dropped")
    _state(session, 1, ori.compose(1, ori.HALF))
    an.seed_session_annotations(stem_to_src, st_applied, session)
    ann = _session_ann(session) or {}
    check(ann.get("notes") == "my edit" and "orientation" not in ann,
          "darktable's newer turn wins over the sidecar's")

    print("10) base orientation changed -> the sidecar is stale; the crop is "
          "rebuilt from the XMP in the export's frame")
    # darktable shows the export turned 90° clockwise (base 0, now CW); its crop
    # [l, t, r, b] is in that turned frame
    _state(session, 0, ori.CW)
    crop_now = [0.10, 0.20, 0.70, 0.95]
    crop_hex = struct.pack("<4f", *crop_now).hex() + "0" * 16
    an.seed_session_annotations(
        stem_to_src, {"DSC_0001": {"negadoctor": applied, "crop": crop_hex}}, session)
    ann = _session_ann(session) or {}
    x, y, w, h = ann["crop_correction"]["corrected"]
    back = ori.map_positions(ori.CW, [x, y, x + w, y + h])
    check("notes" not in ann and all(abs(a - b) < 1e-6 for a, b in zip(back, crop_now)),
          f"reconstructed, crop in the export's frame {[round(v, 4) for v in (x, y, w, h)]}")


def run():
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "roll"
        raw_dir.mkdir()
        session = Path(tmp) / "darktable_autonegadoctor_1"
        session.mkdir()
        stem_to_src = {"DSC_0001": str(raw_dir / "DSC_0001.NEF")}
        durable = raw_dir / ("DSC_0001" + an.DURABLE_ANN_SUFFIX)
        applied = _params_hex(1.5)

        print("1) first run on a clean frame, edit, apply + keep temp")
        an.seed_session_annotations(stem_to_src, {}, session)
        check(_session_ann(session) is None, "clean frame starts fresh")
        _close(session, stem_to_src, {}, apply=True, params_hex=applied)
        stamped = json.loads(durable.read_text())
        check(stamped.get(an.DURABLE_XMP_STATE_KEY) == applied.lower(),
              "durable sidecar stamped with the applied params")

        print("2) re-run WITHOUT Remove (XMP = applied) continues the edit")
        _reuse(session)
        st_applied = {"DSC_0001": {"negadoctor": applied, "crop": None}}
        an.seed_session_annotations(stem_to_src, st_applied, session)
        ann = _session_ann(session)
        check(ann is not None and ann.get("notes") == "my edit",
              "rich sidecar used while the XMP still matches")

        print("3) Remove in darktable, re-run on the reused folder -> fresh")
        _reuse(session)
        (session / "DSC_0001_annotations.json").write_text(json.dumps(USER_EDIT))
        an.seed_session_annotations(stem_to_src, {}, session)
        check(_session_ann(session) is None,
              "no carry-over: stale session file + stale sidecar both ignored")

        print("4) darkroom tweak of negadoctor wins over the sidecar")
        tweaked = _params_hex(0.7)
        an.seed_session_annotations(
            stem_to_src, {"DSC_0001": {"negadoctor": tweaked, "crop": None}}, session)
        ann = _session_ann(session)
        check(ann is not None and "notes" not in ann
              and abs(ann["print_overrides"]["exposure"]["corrected"] - 0.7) < 1e-6,
              "reconstructed from the CURRENT XMP, not the old sidecar")

        print("5) unapplied work on a still-clean frame carries over")
        _reuse(session)
        an.seed_session_annotations(stem_to_src, {}, session)
        _close(session, stem_to_src, {}, apply=False)
        check(json.loads(durable.read_text()).get(an.DURABLE_XMP_STATE_KEY) == "",
              "close without apply stamps the session-start state (none)")
        _reuse(session)
        an.seed_session_annotations(stem_to_src, {}, session)
        ann = _session_ann(session)
        check(ann is not None and ann.get("notes") == "my edit",
              "unapplied edit resumes on the next run")

        print("6) legacy unstamped sidecar")
        durable.write_text(json.dumps(USER_EDIT))
        an.seed_session_annotations(stem_to_src, {}, session)
        check(_session_ann(session) is None, "ignored once the frame is clean")
        an.seed_session_annotations(stem_to_src, st_applied, session)
        ann = _session_ann(session)
        check(ann is not None and ann.get("notes") == "my edit",
              "still used while the frame is inverted (old behaviour)")

        orientation(tmp)

    if _fail:
        print(f"\n{_fail} CHECK(S) FAILED")
        sys.exit(1)
    print("\nALL CONTINUOUS-EDIT CHECKS PASSED")


if __name__ == "__main__":
    run()
