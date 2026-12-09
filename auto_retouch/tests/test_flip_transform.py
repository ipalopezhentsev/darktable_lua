"""The flip (orientation) part of the mask coordinate transform — fixture-free.

detect_dust maps dust between the export and the raw through darktable's flip
module. Since 2026-12-09 it uses the shared common/orientation.py, which
auto_negadoctor's tests prove against darktable-cli renders. Before that it had
its own copy, which mirrored AFTER the transpose: codes 5 and 6 (the plain 90°
turns) came out swapped, and "autodetect" (-1, darktable's default = the raw's
EXIF orientation) was written as 0.

  * _original_to_export / _export_to_original == orientation.map_point /
    unmap_point for all 8 codes, with and without a crop; they invert each other;
  * code 5 turns clockwise (the raw's top-left corner lands top-right);
  * parse_transform_params resolves -1 from the raw's EXIF (source_paths.txt
    beside the file); an unreadable raw counts as not turned.

Run: uv run python auto_retouch/tests/test_flip_transform.py
"""
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import detect_dust as d                    # noqa: E402
from common import orientation as ori      # noqa: E402  (detect_dust put the root on the path)

FAILURES = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


POINTS = [(0.1, 0.2), (0.9, 0.3), (0.25, 0.75), (0.5, 0.5), (0.0, 1.0)]


def close(a, b, tol=1e-9):
    return a is not None and b is not None and all(abs(x - y) <= tol for x, y in zip(a, b))


def test_maps():
    print("detect_dust's flip maps = darktable's (common/orientation.py):")
    W, H = 300, 200                        # the raw buffer (before the flip)
    for crop in ((0.0, 0.0, 1.0, 1.0), (0.043, 0.127, 0.913, 0.947)):
        bad = []
        for code in range(8):
            ow, oh = ori.out_size(code, W, H)
            l, t, r, b = crop
            ew, eh = ow * (r - l), oh * (b - t)          # the export (after the crop)
            for x, y in POINTS:
                fx, fy = ori.map_point(code, x * W, y * H, W, H)
                want = ((fx / ow - l) / (r - l) * ew, (fy / oh - t) / (b - t) * eh)
                if not (l <= fx / ow <= r and t <= fy / oh <= b):
                    want = None                            # outside the crop
                got = d._original_to_export(x, y, code, crop, ew, eh)
                if not (got is None and want is None or close(got, want)):
                    bad.append((code, (x, y), got, want))
                if want is not None:
                    back = d._export_to_original(want[0] / ew, want[1] / eh, code, crop)
                    if not close(back, (x, y)):
                        bad.append((code, "inverse", (x, y), back))
        check(f"all 8 codes, crop {crop}: forward = orientation.map_point, "
              "inverse round-trips", not bad, bad[:3])
    W, H = 300, 200
    ow, oh = ori.out_size(ori.CW, W, H)
    check("code 5 is 90° clockwise: the raw's top-left corner lands top-right",
          close(d._original_to_export(0.0, 0.0, ori.CW, (0, 0, 1, 1), ow, oh), (ow, 0.0)))
    check("code 6 is 90° counter-clockwise: top-left lands bottom-left",
          close(d._original_to_export(0.0, 0.0, ori.CCW, (0, 0, 1, 1), ow, oh), (0.0, oh)))


def _tiff_with_orientation(path, value):
    """A minimal little-endian TIFF-structured file (as NEF / DNG raws are)
    whose IFD0 carries EXIF orientation `value` (tag 274)."""
    entries = [(256, 4, 6000), (274, 3, value)]
    data = b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", len(entries))
    for tag, typ, val in entries:
        data += struct.pack("<HHI", tag, typ, 1) + (
            struct.pack("<H", val) + b"\x00\x00" if typ == 3 else struct.pack("<I", val))
    data += struct.pack("<I", 0)
    with open(path, "wb") as f:
        f.write(data)


def test_autodetect():
    print("autodetect (-1) is resolved from the raw's EXIF:")
    with tempfile.TemporaryDirectory() as tmp:
        raws = {"A": os.path.join(tmp, "A.nef"), "B": os.path.join(tmp, "B.nef")}
        _tiff_with_orientation(raws["A"], 6)    # EXIF 6 = turn 90° clockwise to view
        _tiff_with_orientation(raws["B"], 8)    # EXIF 8 = counter-clockwise
        with open(os.path.join(tmp, "source_paths.txt"), "w", encoding="utf-8") as f:
            f.write(f"A|{raws['A']}\nB|{raws['B']}\nC|{os.path.join(tmp, 'gone.nef')}\n")
        with open(os.path.join(tmp, "transform_params.txt"), "w") as f:
            for stem in ("A", "B", "C"):
                f.write(f"{stem}|flip=-1|crop=0.000000,0.000000,1.000000,1.000000\n")
            f.write("D|flip=4|crop=0.000000,0.000000,1.000000,1.000000\n")
        t = d.parse_transform_params(os.path.join(tmp, "transform_params.txt"))
    got = {s: t[s]["flip"] for s in t}
    check("EXIF 6 -> 5 (clockwise), EXIF 8 -> 6, unreadable raw -> 0, a set code kept",
          got == {"A": ori.CW, "B": ori.CCW, "C": ori.NONE, "D": 4}, got)


def main():
    sys.stdout.reconfigure(errors="replace")
    test_maps()
    test_autodetect()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
