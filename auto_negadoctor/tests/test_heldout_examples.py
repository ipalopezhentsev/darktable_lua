"""The held-out-misses tool's pure parts (tests/heldout_examples.py) —
fixture-free: argument parsing, which frames a sheet shows (pick_clusters), the
captions and the sheet layout. The training + rendering half needs the GT rolls
and torch; run the tool itself for that.

Run: uv run python tests/test_heldout_examples.py
"""
import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS_DIR)
from PIL import Image  # noqa: E402

import heldout_examples as he  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    line = f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "")
    print(line.encode("ascii", "backslashreplace").decode())   # cp1252 consoles
    if not cond:
        FAILURES.append(name)


def _stems(n):
    return [f"DSC_{i:04d}" for i in range(1, n + 1)]


def test_parse():
    print("parse_target / parse_set")
    check("roll alone", he.parse_target("2404-06-1") == ("2404-06-1", None))
    check("roll + frames",
          he.parse_target("2404-06-1:DSC_0015, DSC_0016,") ==
          ("2404-06-1", ["DSC_0015", "DSC_0016"]))
    for bad in (":DSC_0001", "2404-06-1:", "2404-06-1: , "):
        try:
            he.parse_target(bad)
            check(f"refuses {bad!r}", False)
        except ValueError:
            check(f"refuses {bad!r}", True)
    got = he.parse_set(["spatial=1", "hidden=16,8", "seed=2", "tone_mode=quantile"])
    check("--set values: JSON when it parses, else the string",
          got == {"spatial": 1, "hidden": "16,8", "seed": 2, "tone_mode": "quantile"},
          got)
    try:
        he.parse_set(["spatial"])
        check("--set refuses no '='", False)
    except ValueError:
        check("--set refuses no '='", True)


def test_pick_clusters():
    print("pick_clusters")
    s = _stems(12)
    e = [0.03] * 12
    e[5] = 0.12                                     # one spike
    got = he.pick_clusters(s, e, factor=2, n=3, context=1)
    check("one spike -> one sheet, a neighbour each side",
          len(got) == 1 and got[0]["stems"] == s[4:7] and got[0]["worst"] == s[5]
          and abs(got[0]["max_error"] - 0.12) < 1e-12, got)

    e = [0.03] * 12
    e[3], e[5] = 0.10, 0.09                         # two runs, one good frame apart
    got = he.pick_clusters(s, e, context=1)
    check("runs <= 2*context apart merge into one sheet",
          len(got) == 1 and got[0]["stems"] == s[2:7] and got[0]["worst"] == s[3], got)
    got = he.pick_clusters(s, e, context=0)
    check("…and stay apart without context",
          [c["stems"] for c in got] == [[s[3]], [s[5]]], got)

    e = [0.03] * 12
    e[0], e[11] = 0.08, 0.15                        # at both ends
    got = he.pick_clusters(s, e, context=1)
    check("clamped at the roll's ends, ranked by the worst frame",
          [c["stems"] for c in got] == [s[10:12], s[0:2]], got)
    check("n limits the sheets",
          [c["worst"] for c in he.pick_clusters(s, e, n=1)] == [s[11]])

    e = [0.03 + 0.001 * i for i in range(12)]       # nothing reaches 2x the median
    got = he.pick_clusters(s, e, context=1)
    check("no miss -> the single worst frame + context",
          len(got) == 1 and got[0]["worst"] == s[11] and got[0]["stems"] == s[10:12],
          got)

    s30 = _stems(30)
    e = [0.03] * 30
    for i in range(10, 18):
        e[i] = 0.10
    e[16] = 0.20                                    # a long run, worst near its end
    got = he.pick_clusters(s30, e, context=1, max_frames=5)
    st = got[0]["stems"]
    check("a long run is capped around its worst frame",
          len(got) == 1 and st == s30[14:19] and got[0]["worst"] == s30[16], st)

    check("empty roll -> nothing", he.pick_clusters([], []) == [])
    try:
        he.pick_clusters(s, [0.1])
        check("refuses mismatched lengths", False)
    except ValueError:
        check("refuses mismatched lengths", True)


def test_captions_and_luma():
    print("model_captions / mean_luma")
    bad = he.model_captions(0.12, 0.05, -31.6)
    check("a miss is flagged red", bad[0] == ("error 0.120  ◄ worst", he.BAD), bad)
    check("darker by the luma gap", bad[1][0] == "darker by 32/255", bad)
    ok = he.model_captions(0.04, 0.05, 3.2)
    check("not a miss: green, brighter", ok[0] == ("error 0.040", he.GOOD)
          and ok[1][0] == "brighter by 3/255", ok)
    grey = Image.new("RGB", (4, 4), (100, 100, 100))
    check("grey luma = its level", abs(he.mean_luma(grey) - 100) < 1e-9)
    red = Image.new("RGB", (4, 4), (255, 0, 0))
    check("red luma = 0.2126 x 255", abs(he.mean_luma(red) - 0.2126 * 255) < 1e-9)


def test_compose_sheet():
    print("compose_sheet")
    h = 60
    cols = []
    for k, (w, c) in enumerate([(90, (200, 30, 30)), (40, (30, 200, 30))]):
        top = Image.new("RGB", (w * 2, h * 2), c)          # scaled down 2x
        low = Image.new("RGB", (w * 2, h * 2), (30, 30, 200))
        cols.append({"stem": f"DSC_{k}", "images": [top, low],
                     "captions": [[], he.model_captions(0.1, 0.03, -5)]})
    sheet = he.compose_sheet("Roll X", ["approved", "model"], cols, tile_h=h)
    width = he.PAD + (90 + he.PAD) + (40 + he.PAD)
    check("sheet size", sheet.size == (width + he.LABEL_W,
                                       he.HEAD + 2 * (h + he.CAP) + he.PAD), sheet.size)
    check("RGB", sheet.mode == "RGB")
    px = sheet.getpixel((he.PAD + 45, he.HEAD + h // 2))
    check("first tile, top row", px == (200, 30, 30), px)
    px = sheet.getpixel((he.PAD + 90 + he.PAD + 20, he.HEAD + h // 2))
    check("second tile scaled to the row height, beside it", px == (30, 200, 30), px)
    px = sheet.getpixel((he.PAD + 45, he.HEAD + h + he.CAP + h // 2))
    check("second row under the caption band", px == (30, 30, 200), px)
    try:
        he.compose_sheet("x", ["a", "b"], [{"stem": "s", "images": [cols[0]["images"][0]],
                                            "captions": [[]]}])
        check("refuses a column missing a row", False)
    except ValueError:
        check("refuses a column missing a row", True)


def main():
    test_parse()
    test_pick_clusters()
    test_captions_and_luma()
    test_compose_sheet()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
