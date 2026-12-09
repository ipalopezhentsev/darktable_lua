"""Frame orientation — common/orientation.py (the code algebra, EXIF, the state file)
and common/dt_flip.lua (the XMP side), fixture-free.

  * the 8 darktable codes form a group: compose / inverse / relative / turned
    agree with the pixel maps (turn_array, turn_pil, map_point, map_rect,
    map_positions, map_border);
  * the EXIF reader (TIFF-structured raws, both byte orders) and darktable's
    EXIF -> code table; orientation_state.txt parsing; the turn and apply code;
  * common/dt_flip.lua through darktable's own lua54.dll (SKIPPED when it isn't
    installed): the state of an XMP (base / now / marked), neutralize, the
    entry it writes, the params hex both ways;
  * darktable-cli (SKIPPED when absent, or with NEGA_SKIP_DARKTABLE_CLI=1):
    every code turns a picture the way orientation.py says, and a base flip +
    our marked turn (dt_flip's entry) + a crop given in the turned frame
    renders exactly the predicted picture; the neutralized XMP renders the
    export again. Runs in a temp folder with a throwaway darktable config.

Run: uv run python tests/test_orientation.py
"""
import ctypes
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

TESTS_DIR = Path(__file__).resolve().parent
PKG = TESTS_DIR.parent
sys.path.insert(0, str(PKG))
sys.path.insert(1, str(PKG.parent))        # the repo root: common/
from common import orientation as ori  # noqa: E402

DT_BIN = Path(os.environ.get("DARKTABLE_BIN", r"C:/Program Files/darktable/bin"))
LUA_DLL = DT_BIN / "lua54.dll"
DT_CLI = DT_BIN / "darktable-cli.exe"
FAILURES = []


def check(name, cond, detail=""):
    line = f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else "")
    print(line.encode("ascii", "backslashreplace").decode())
    if not cond:
        FAILURES.append(name)


def _probe(w=7, h=5):
    """An asymmetric labelled image: pixel value = its own (x, y)."""
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([xx, yy, np.zeros_like(xx)], -1).astype(np.int32)


# ---------------------------------------------------------------------------
# The code algebra vs the pixel maps
# ---------------------------------------------------------------------------

def test_algebra():
    print("code algebra")
    codes = range(8)
    check("8 distinct matrices", len({ori.matrix(c) for c in codes}) == 8)
    ok = all(ori.compose(ori.inverse(c), c) == 0 == ori.compose(c, ori.inverse(c))
             for c in codes)
    check("inverse", ok)
    ok = all(ori.relative(b, ori.compose(b, r)) == r for b in codes for r in codes)
    check("relative(base, compose(base, r)) == r", ok)
    a = _probe()
    ok = all(np.array_equal(ori.turn_array(ori.turn_array(a, c1), c2),
                            ori.turn_array(a, ori.compose(c1, c2)))
             for c1 in codes for c2 in codes)
    check("compose == turning twice (arrays)", ok)
    check("quarter turns", [ori.turned(0, k) for k in range(5)] ==
          [0, ori.CW, ori.HALF, ori.CCW, 0] and ori.turned(ori.CW, -1) == 0)
    check("quarter_turns / mirrored",
          [ori.quarter_turns(c) for c in codes] == [0, None, None, 2, None, 1, 3, None]
          and ori.is_mirrored(1) and not ori.is_mirrored(5))
    # clockwise: the top-left corner goes to the top-right
    t = ori.turn_array(a, ori.CW)
    check("CW = clockwise", tuple(t[0, -1, :2]) == (0, 0) and t.shape[:2] == (7, 5),
          (t.shape, tuple(t[0, -1, :2])))
    t = ori.turn_array(a, ori.CCW)
    check("CCW = counter-clockwise", tuple(t[-1, 0, :2]) == (0, 0))


def test_maps():
    print("point / rect / border maps")
    a = _probe()
    h, w = a.shape[:2]
    ok = True
    for c in range(8):
        t = ori.turn_array(a, c)
        for y in range(h):
            for x in range(w):
                ox, oy = ori.map_point(c, x + 0.5, y + 0.5, w, h)
                ok &= tuple(t[int(oy), int(ox), :2]) == (x, y)
                bx, by = ori.unmap_point(c, ox, oy, w, h)
                ok &= abs(bx - (x + 0.5)) < 1e-9 and abs(by - (y + 0.5)) < 1e-9
    check("map_point follows the pixels (+ unmap_point)", ok)
    ok = True
    for c in range(8):
        img = Image.fromarray(np.uint8(a[..., 0] * 30 + a[..., 1]))
        ok &= np.array_equal(np.asarray(ori.turn_pil(img, c)),
                             np.uint8(ori.turn_array(a, c)[..., 0] * 30
                                      + ori.turn_array(a, c)[..., 1]))
    check("turn_pil == turn_array", ok)
    rect = [1, 1, 4, 2]                           # x, y, w, h in px
    ok = True
    for c in range(8):
        sub = a[1:3, 1:5]
        t = ori.turn_array(a, c)
        x, y, rw, rh = (int(v) for v in ori.map_rect(c, rect, w, h))
        ok &= np.array_equal(t[y:y + rh, x:x + rw], ori.turn_array(sub, c))
    check("map_rect crops the turned image like turning the crop", ok)
    ltrb = [0.1, 0.2, 0.7, 0.9]
    ok = all(np.allclose(ori.map_positions(c, ltrb),
                         [p for p in _rect_pos(ori.map_rect(c, [0.1, 0.2, 0.6, 0.7],
                                                            1.0, 1.0))])
             for c in range(8))
    check("map_positions", ok)
    border = [5, 1, 2, 3]                         # l, t, r, b margins
    ok = True
    for c in range(8):
        W, H = 40, 30
        l, t, r, b = border
        inner = [l, t, W - l - r, H - t - b]
        ow, oh = ori.out_size(c, W, H)
        x, y, rw, rh = ori.map_rect(c, inner, W, H)
        ok &= ori.map_border(c, border) == [x, y, ow - x - rw, oh - y - rh]
    check("map_border = the margins of the mapped content rect", ok)
    check("describe", ori.describe(ori.CW) == "turned 90° clockwise"
          and ori.describe(0) == "as scanned" and "mirrored" in ori.describe(1))


def _rect_pos(r):
    x, y, w, h = r
    return [x, y, x + w, y + h]


# ---------------------------------------------------------------------------
# EXIF + the state file
# ---------------------------------------------------------------------------

def _tiff_ifd0(order, entries):
    e = "<" if order == "II" else ">"
    head = (b"II*\x00" if order == "II" else b"MM\x00*") + struct.pack(e + "I", 8)
    ifd = struct.pack(e + "H", len(entries))
    for tag, typ, val in entries:
        ifd += struct.pack(e + "HHI", tag, typ, 1) + (
            struct.pack(e + "H", val) + b"\x00\x00" if typ == 3 else struct.pack(e + "I", val))
    return head + ifd + struct.pack(e + "I", 0)


def test_exif_and_state():
    print("EXIF + orientation_state.txt")
    tmp = Path(tempfile.mkdtemp(prefix="ori_test_"))
    try:
        for order in ("II", "MM"):
            p = tmp / f"x_{order}.nef"
            p.write_bytes(_tiff_ifd0(order, [(256, 4, 6000), (274, 3, 6)]))
            check(f"EXIF orientation ({order})", ori.raw_exif_orientation(p) == 6)
        (tmp / "none.nef").write_bytes(_tiff_ifd0("II", [(256, 4, 10)]))
        (tmp / "raf.raf").write_bytes(b"FUJIFILMCCD-RAW 0201")
        check("no tag / not TIFF -> None",
              ori.raw_exif_orientation(tmp / "none.nef") is None
              and ori.raw_exif_orientation(tmp / "raf.raf") is None
              and ori.raw_exif_orientation(tmp / "missing.nef") is None)
        check("darktable's EXIF table", ori.EXIF_TO_CODE[6] == ori.CW
              and ori.EXIF_TO_CODE[8] == ori.CCW and ori.EXIF_TO_CODE[3] == ori.HALF
              and ori.EXIF_TO_CODE[1] == 0)
        check("resolve", ori.resolve(1) == 1 and ori.resolve(-1, tmp / "x_II.nef") == ori.CW
              and ori.resolve(-1, tmp / "raf.raf") is None and ori.resolve(None) is None)
        sf = tmp / ori.STATE_FILE
        sf.write_text("A|base=1|now=1\nB|base=1|now=4\nC|base=-1|now=-1\nbad\nD|base=x\n")
        st = ori.parse_state(sf)
        check("parse_state", st == {"A": {"base": 1, "now": 1}, "B": {"base": 1, "now": 4},
                                    "C": {"base": -1, "now": -1}}, st)
        fs = ori.load_states(sf, {"C": str(tmp / "x_II.nef")})
        check("auto turn = darktable's turn relative to the export",
              fs["A"]["auto"] == 0 and fs["B"]["auto"] == ori.relative(1, 4)
              and ori.compose(1, fs["B"]["auto"]) == 4, fs["B"])
        check("autodetect resolved through the raw's EXIF",
              fs["C"]["base_code"] == ori.CW and fs["C"]["auto"] == 0)
        check("apply_code = compose(base, turn); None when the base is unknown",
              ori.apply_code(fs["A"], ori.CW) == ori.compose(1, ori.CW)
              and ori.apply_code(ori.frame_state({"base": -1, "now": -1}), ori.CW) is None)
        (tmp / "roll" / "sess").mkdir(parents=True)
        shutil.copy(sf, tmp / "roll" / ori.STATE_FILE)
        check("find_state_file: the roll folder above a session",
              ori.find_state_file(tmp / "roll" / "sess") == tmp / "roll" / ori.STATE_FILE)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# common/dt_flip.lua through darktable's lua54.dll
# ---------------------------------------------------------------------------

class Lua:
    """A minimal Lua 5.4 state over darktable's lua54.dll (ctypes)."""

    def __init__(self, dll):
        self.lib = lib = ctypes.CDLL(str(dll))
        lib.luaL_newstate.restype = ctypes.c_void_p
        lib.luaL_openlibs.argtypes = [ctypes.c_void_p]
        lib.luaL_loadstring.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.lua_pcallk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        lib.lua_tolstring.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                      ctypes.POINTER(ctypes.c_size_t)]
        lib.lua_tolstring.restype = ctypes.c_void_p
        lib.lua_settop.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.lua_pushlstring.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.lua_setglobal.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.L = lib.luaL_newstate()
        lib.luaL_openlibs(self.L)

    def set(self, name, text):
        b = text.encode("utf-8")
        self.lib.lua_pushlstring(self.L, b, len(b))
        self.lib.lua_setglobal(self.L, name.encode())

    def run(self, code):
        """Run a chunk returning one string; raises on a Lua error."""
        lib, L = self.lib, self.L
        if lib.luaL_loadstring(L, code.encode("utf-8")) != 0 \
                or lib.lua_pcallk(L, 0, 1, 0, None, None) != 0:
            err = self._str(-1)
            lib.lua_settop(L, 0)
            raise RuntimeError(err)
        out = self._str(-1)
        lib.lua_settop(L, 0)
        return out

    def _str(self, idx):
        n = ctypes.c_size_t()
        p = self.lib.lua_tolstring(self.L, idx, ctypes.byref(n))
        return ctypes.string_at(p, n.value).decode("utf-8") if p else None


BLEND = "gz11eJxjYIAACQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAGpyHQU="


def _li(num, op, params, modv=2, name="", hand="0", enabled=1):
    return (f'     <rdf:li\n      darktable:num="{num}"\n      darktable:operation="{op}"\n'
            f'      darktable:enabled="{enabled}"\n      darktable:modversion="{modv}"\n'
            f'      darktable:params="{params}"\n      darktable:multi_name="{name}"\n'
            f'      darktable:multi_name_hand_edited="{hand}"\n'
            f'      darktable:multi_priority="0"\n      darktable:blendop_version="14"\n'
            f'      darktable:blendop_params="{BLEND}"/>')


def xmp_doc(entries, history_end=None, source="probe.png"):
    he = len(entries) if history_end is None else history_end
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:darktable="http://darktable.sf.net/"
   xmpMM:DerivedFrom="{source}"
   darktable:xmp_version="5"
   darktable:raw_params="0"
   darktable:auto_presets_applied="1"
   darktable:history_end="{he}"
   darktable:iop_order_version="4">
   <darktable:masks_history>
    <rdf:Seq/>
   </darktable:masks_history>
   <darktable:history>
    <rdf:Seq>
{chr(10).join(entries)}
    </rdf:Seq>
   </darktable:history>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def _flip_hex(code):
    return struct.pack("<i", code).hex()


def lua_state():
    if not LUA_DLL.is_file():
        return None
    lua = Lua(LUA_DLL)
    lua.set("MODULE_PATH", str(PKG.parent / "common" / "dt_flip.lua").replace("\\", "/"))
    lua.run("NF = dofile(MODULE_PATH) return 'ok'")
    return lua


def test_lua(lua):
    print("common/dt_flip.lua (darktable's lua54.dll)")
    if lua is None:
        print(f"  SKIP: {LUA_DLL} not found")
        return

    def state(xmp):
        lua.set("X", xmp)
        got = lua.run("local s = NF.state(X) return s.base .. ',' .. s.now .. ',' .. "
                      "tostring(s.marked)")
        b, n, m = got.split(",")
        return int(b), int(n), m == "true"

    def ours(num, code):
        lua.run(f"ENTRY = NF.entry_xml({num}, {code}) return ENTRY")
        return lua.run("return ENTRY")

    check("params hex both ways (-1..7)", all(
        lua.run(f"return tostring(NF.code_of_params(NF.params_hex({c})))") == str(c)
        and lua.run(f"return NF.params_hex({c})") == _flip_hex(c) for c in range(-1, 8)))
    other = _li(0, "rawprepare", "00" * 8)
    preset = _li(1, "flip", _flip_hex(1), name="_builtin_flip vertically")
    check("no flip entry: autodetect, nothing marked",
          state(xmp_doc([other])) == (-1, -1, False))
    check("your preset alone: base = now = it",
          state(xmp_doc([other, preset])) == (1, 1, False))
    n = ori.compose(1, ori.CW)
    x = xmp_doc([other, preset, _li(2, "exposure", "00"), ours(3, n)])
    check("+ our turn: base = the preset, now = ours", state(x) == (1, n, True),
          state(x))
    manual = _li(4, "flip", _flip_hex(3), name="_builtin_rotate by 180")
    x2 = xmp_doc([other, preset, ours(2, n), _li(3, "exposure", "00"), manual])
    check("+ a later manual turn: base stays, now = the manual one",
          state(x2) == (1, 3, True))
    check("an entry past history_end does not count",
          state(xmp_doc([other, preset, ours(2, n)], history_end=2)) == (1, 1, False))
    check("our turn on a frame without a flip entry: base = autodetect",
          state(xmp_doc([other, ours(1, ori.CW)])) == (-1, ori.CW, True))
    off = _li(1, "flip", _flip_hex(1), enabled=0)
    check("a disabled flip = no orientation (0)",
          state(xmp_doc([other, off])) == (0, 0, False))
    # neutralize: darktable then shows the base; nothing else changes
    for name, doc in (("preset + ours", x), ("preset + ours + manual", x2),
                      ("ours alone", xmp_doc([other, ours(1, ori.CW)]))):
        lua.set("X", doc)
        out = lua.run("local y, changed = NF.neutralize(X) return y")
        b, _n, _m = state(doc)
        nb, nn, _nm = state(out)
        rest_same = ([ln for ln in doc.splitlines() if "flip" not in ln and "params" not in
                      ln and "enabled" not in ln and "version" not in ln]
                     == [ln for ln in out.splitlines() if "flip" not in ln and "params"
                         not in ln and "enabled" not in ln and "version" not in ln])
        check(f"neutralize ({name}): darktable shows the base", nn == b == nb and rest_same,
              (b, nb, nn))
    lua.set("X", xmp_doc([other, preset]))
    check("neutralize leaves an unmarked XMP alone", lua.run(
        "local y, changed = NF.neutralize(X) return tostring(y == X and not changed)")
        == "true")
    e = ours(7, ori.CCW)
    check("our entry: marked, enabled, modversion 2, the code",
          'darktable:multi_name="auto_negadoctor"' in e and 'darktable:num="7"' in e
          and 'darktable:enabled="1"' in e and f'darktable:params="{_flip_hex(6)}"' in e
          and lua.run(f"return tostring(NF.is_marked([[{e}]]))") == "true"
          and lua.run(f"return tostring(NF.is_marked([[{preset}]]))") == "false")


# ---------------------------------------------------------------------------
# darktable-cli: the codes and the whole apply chain, rendered by darktable
# ---------------------------------------------------------------------------

def _render(src, xmp_text, tmp, tag):
    x = tmp / f"{tag}.xmp"
    x.write_text(xmp_text, encoding="utf-8")
    out = tmp / f"{tag}.png"
    # forward slashes: darktable-cli drops backslashes from its paths
    subprocess.run([str(DT_CLI), src.as_posix(), x.as_posix(), out.as_posix(),
                    "--apply-custom-presets", "0", "--core", "--configdir",
                    (tmp / f"cfg_{tag}").as_posix(), "--library", ":memory:"],
                   capture_output=True, text=True, timeout=300)
    return np.asarray(Image.open(out).convert("RGB")).astype(float) if out.is_file() \
        else None


def test_darktable_cli(lua):
    print("darktable-cli renders")
    if not DT_CLI.is_file() or os.environ.get("NEGA_SKIP_DARKTABLE_CLI") == "1":
        print("  SKIP: darktable-cli not found (or NEGA_SKIP_DARKTABLE_CLI=1)")
        return
    tmp = Path(tempfile.mkdtemp(prefix="ori_dtcli_"))
    try:
        w, h = 120, 80
        yy, xx = np.mgrid[0:h, 0:w]
        a = np.stack([xx * 255 / w, yy * 255 / h, (xx + yy) % 32 * 8], -1).astype(np.uint8)
        a[8:24, 12:36] = (255, 255, 255)
        src = tmp / "probe.png"
        Image.fromarray(a).save(src)
        worst = 0.0
        for c in range(8):
            got = _render(src, xmp_doc([_li(0, "flip", _flip_hex(c), name="x", hand="1")]),
                          tmp, f"code{c}")
            want = ori.turn_array(a, c).astype(float)
            d = (float(np.abs(got - want).mean()) if got is not None
                 and got.shape == want.shape else 999.0)
            worst = max(worst, d)
        check("each code turns the picture as orientation.py says", worst < 0.5,
              f"worst mean |diff| {worst:.2f}/255")
        if lua is None:
            print("  SKIP the apply chain: no lua54.dll for our entry")
            return
        base = ori.FLIP_Y                          # the scan rig's 'flip vertically'
        export = ori.turn_array(a, base)           # what the analysis export shows
        crop_export = [0.10, 0.05, 0.80, 0.90]     # l, t, r, b in the export's frame
        preset = _li(0, "flip", _flip_hex(base), name="_builtin_flip vertically")
        worst, worst_n = 0.0, 0.0
        for turn in ori.QUARTERS:
            code = ori.compose(base, turn)
            entry = lua.run(f"return NF.entry_xml(1, {code})")
            pos = ori.map_positions(turn, crop_export)
            crop = _li(2, "crop", struct.pack("<4f", *pos).hex() + "00" * 8, modv=3)
            doc = xmp_doc([preset, entry, crop])
            got = _render(src, doc, tmp, f"chain{turn}")
            full = ori.turn_array(export, turn)
            H, W = full.shape[:2]
            l, t, r, b = pos
            want = full[round(t * H):round(b * H), round(l * W):round(r * W)].astype(float)
            d = (float(np.abs(got - want).mean()) if got is not None
                 and got.shape == want.shape else 999.0)
            worst = max(worst, d)
            lua.set("X", xmp_doc([preset, entry]))
            neut = lua.run("local y = NF.neutralize(X) return y")
            got_n = _render(src, neut, tmp, f"neutral{turn}")
            dn = (float(np.abs(got_n - export).mean()) if got_n is not None
                  and got_n.shape == export.shape else 999.0)
            worst_n = max(worst_n, dn)
        check("base flip + our turn + crop in the turned frame = the prediction",
              worst < 0.5, f"worst mean |diff| {worst:.2f}/255")
        check("the neutralized XMP renders the export (the base) again", worst_n < 0.5,
              f"worst {worst_n:.2f}/255")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    test_algebra()
    test_maps()
    test_exif_and_state()
    lua = lua_state()
    test_lua(lua)
    test_darktable_cli(lua)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
