"""A saved global film-base override darker than the roll's own pixels is
impossible for a film base (unexposed film is the lightest part of a negative):
it made the NN crop fail most frames (roll 2205-07-1, 2026-12-25: 36 of 40).
process_roll ignores such an override and analyzes with the automatic base; a
valid override (the auto base itself) is still honored.

Run: uv run python auto_negadoctor/tests/test_base_override.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_negadoctor as an
import test_bw

_fail = 0


def check(cond, msg):
    global _fail
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        _fail += 1


def _ok(frames):
    return [f for f in frames if not f.get("error")]


def run():
    print("test_base_override:")
    with tempfile.TemporaryDirectory() as tmp, test_bw.crop_fallback():
        paths = test_bw._make_roll(tmp, test_bw.ORANGE_TINT, "OV")
        frames_a, roll_a = an.process_roll(paths, {}, bw_mode="off")
        ok_a = _ok(frames_a)
        check(roll_a is not None and len(ok_a) == len(paths),
              f"auto run analyzes every frame ({len(ok_a)}/{len(paths)})")
        rgb = roll_a["winner_rgb"]
        fac = roll_a["winner_factor"]

        valid = {"source_stem": "OV_0000", "winner_rgb": list(rgb),
                 "winner_factor": fac}
        frames_v, roll_v = an.process_roll(paths, {}, bw_mode="off",
                                           base_override=valid)
        check(roll_v is not None and len(_ok(frames_v)) == len(paths),
              "a valid override (the roll's own base) still analyzes every frame")
        check(roll_v.get("base_override") and
              not roll_v.get("base_override_rejected"),
              "the valid override is applied, not rejected")

        bad = {"source_stem": "OV_0000",
               "winner_rgb": [v * 0.35 for v in rgb],
               "winner_factor": fac}
        frac = an.base_override_brighter_frac(
            [{"error": None, "exposure_factor": fac,
              "_loaded": (None, an.load_frame(paths[0])[1])} for _ in paths],
            an._valid_base_override(bad))
        check(frac is not None and frac > an.BASE_OVERRIDE_MAX_BRIGHTER_FRAC,
              f"the too-dark override is detected as impossible "
              f"({frac:.0%} of pixels brighter)")
        frames_b, roll_b = an.process_roll(paths, {}, bw_mode="off",
                                           base_override=bad)
        rej = (roll_b or {}).get("base_override_rejected")
        check(bool(rej) and rej.get("source_stem") == "OV_0000",
              "an override darker than the roll's pixels is rejected")
        check(roll_b is not None and not roll_b.get("base_override"),
              "the rejected override is not applied")
        check(roll_b is not None and len(_ok(frames_b)) == len(paths),
              "the roll falls back to the automatic base and analyzes every frame")
        check(roll_b is not None and
              abs(roll_b["winner_rgb"][0] - rgb[0]) < 1e-6,
              "the fallback used the automatic NN base")

    print(f"\n{'PASS' if _fail == 0 else 'FAIL'} test_base_override ({_fail} failures)")
    return _fail


if __name__ == "__main__":
    raise SystemExit(1 if run() else 0)
