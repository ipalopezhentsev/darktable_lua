"""auto_negadoctor.lua's orientation handling, run for real: the plugin file is
loaded into darktable's own lua54.dll (ctypes) with the darktable API stubbed
(export = record the XMP the export saw; the Python run = write the files the
debug UI would). Fixture-free; SKIPPED when lua54.dll isn't installed.

  * the analysis export sees the CLEAN negative at the BASE orientation: an
    inverted frame with negadoctor/crop disabled, our own flip entries
    neutralized — and the user's XMP is restored byte for byte afterwards;
  * orientation_state.txt (`stem|base=|now=`) is in place when the UI starts;
  * apply: a turn adds ONE marked flip entry before the crop, a frame already
    showing the target keeps its flip, a frame whose base orientation changed
    since the export gets neither the turn nor the crop (with a warning), and
    an older session (no flip fields) keeps darktable's orientation;
  * applying our turn does not force a re-export (the fingerprint is taken on
    the neutralized XMP), and re-applying the same turn adds nothing;
  * Remove strips our flip entries only; Apply From Folder turns as well.

common/dt_flip.lua itself (codes, state, neutralize, the entry) and the rendered
pictures are proven by tests/test_orientation.py (incl. darktable-cli).

Scanner banding (specs/12_scanner_banding.md), the same way:
  * common/dt_utils.lua's masks_history helpers: insert_masks_rows /
    drop_masks_rows are exact byte inverses (empty `<rdf:Seq/>`, no section, a
    populated one); add / remove_instance_from_iop_order (the v4 template is
    expanded when the XMP has no explicit list);
  * apply (banding_results.txt, PATTERN / NOPATTERN): a frame's whole fix (the
    main stripe, the faint bands, the offset columns: one mask file next to
    the scanner file) = 3 rasterfile + 3 exposure instances of ours
    ("auto_negadoctor pattern R/G/B"): red = the rasterfile BASE instance (0;
    darktable wires the green consumer to the red mask when all three are new
    instances), the others new priorities after every existing instance (yours
    stay; a frame whose base rasterfile instance is yours gets nothing,
    warning), each exposure's blend reading the raster mask of ITS rasterfile
    instance (raster_mask_instance), listed right after the rasterfile
    instances (before flip); the same results again add nothing, new ones a new
    entry of each of the SAME instances; NOPATTERN turns them off; another size
    / a missing mask file gets nothing (warning);
  * the fingerprint ignores them (re-run reuses the export), the analysis export
    sees them disabled, Remove strips them and their iop pairs (the mask files
    stay), Apply From Folder applies them too;
  * the RETIRED drawn stripe fix (until 2026-12-15 one exposure instance
    "auto_negadoctor banding" with a drawn mask): an apply turns it off once the
    new fix replaced it (or NOPATTERN), a frame the new fix skips keeps it; the
    analysis export sees it disabled, the fingerprint ignores it; Remove strips
    it, its forms (also those carried into a later retouch's snapshot) and its
    iop pair; banding_results.txt of an older debug UI (BAND / FORM lines)
    leaves banding untouched;
  * darktable-cli renders a scanner file with the main stripe, a per-column,
    per-channel pattern and an offset column flat — landscape (the mask file
    n x OFF_ROWS) and portrait (OFF_ROWS x n).

Run: uv run python tests/test_lua_plugin.py
"""
import os
import re
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
PKG = TESTS_DIR.parent
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(2, str(PKG.parent))        # the repo root: common/
import banding  # noqa: E402
import banding_pattern  # noqa: E402
from common import orientation as ori  # noqa: E402
from test_banding import COLORIN_LIN2020, _band, _render, stripe  # noqa: E402
from test_orientation import (DT_CLI, FAILURES, LUA_DLL, Lua, _flip_hex, _li,  # noqa: E402
                              check, xmp_doc)

PLUGIN = PKG / "auto_negadoctor.lua"
NF = PKG.parent / "common" / "dt_flip.lua"
PARAMS = "0" * 152                         # a 76-byte negadoctor blob
TURN = ori.compose(1, ori.CW)              # the user's preset FLIP_Y, turned CW

STUBS = r"""
T = { prints = {}, logs = {}, exports = {}, actions = {}, popen = {}, sizes = {} }
local function slurp(p)
  local f = io.open(p, "r")
  if not f then return nil end
  local s = f:read("a")
  f:close()
  return s
end
local function put(path, text)
  if text then
    local h = io.open(path, "w")
    h:write(text)
    h:close()
  end
end
package.preload["darktable"] = function()
  local dt = { gettext = { gettext = function(s) return s end },
               configuration = { running_os = "windows" },
               preferences = { read = function() return 0 end,
                               write = function() end } }
  dt.print = function(s) T.prints[#T.prints + 1] = s end
  dt.register_event = function() end
  dt.destroy_event = function() end
  dt.gui = { selection = function() return T.selection end,
             libs = { image = {
               register_action = function(name, label, fn) T.actions[name] = fn end,
               destroy_action = function() end } } }
  dt.new_format = function()
    local f = {}
    function f:write_image(image, filename)
      T.exports[#T.exports + 1] = { name = image.filename, xmp = slurp(image.sidecar) }
      put(filename, "tif")
      return true
    end
    return f
  end
  return dt
end
package.preload["lib/dtutils"] = function()
  return { check_min_api_version = function() end }
end
package.preload["lib/dtutils.file"] = function()
  return { mkdir = function(p) return os.execute('mkdir "' .. p:gsub("/", "\\") .. '"') end,
           check_if_file_exists = function(p) return slurp(p) ~= nil end,
           sanitize_filename = function(s) return s end,
           rmdir = function(p) T.rmdir = p end }
end
package.preload["lib/dtutils.log"] = function()
  return { info = 1, warn = 2, error = 3, log_level = function() end,
           msg = function(l, ctx, m) T.logs[#T.logs + 1] = ctx .. ": " .. m end }
end
os.getenv = function(k) if k == "TEMP" or k == "TMP" then return TMP end return nil end
-- the Python run: write what the debug UI would, from T.files
io.popen = function(cmd)
  T.popen[#T.popen + 1] = cmd
  local out
  if cmd:find("--choose-dir", 1, true) then
    out = { "CHOSEN_DIR|" .. T.chosen_dir }
  else
    local dir = cmd:match('"([^"]+)/[^/"]+%.tif"')
    T.ui_dir = dir
    T.state_at_ui = slurp(dir .. "/orientation_state.txt")
    for name, text in pairs(T.files) do put(dir .. "/" .. name, text) end
    out = { "PROGRESS|1|1" }
  end
  local i = 0
  return { lines = function() return function() i = i + 1 return out[i] end end,
           close = function() return true, "exit", 0 end }
end
function T.image(stem, sidecar)
  local size = T.sizes[stem] or { 6000, 4000 }
  local im = { filename = stem .. ".NEF", path = RAWS, sidecar = sidecar,
               width = size[1], height = size[2], exif_exposure = 0.01, exif_aperture = 8,
               exif_iso = 100, exif_focal_length = 60, exif_model = "D750",
               exif_lens = "lens" }
  function im:apply_sidecar(p) end
  return im
end
T.slurp = slurp
dofile(PLUGIN)
return "ok"
"""


def _crop_hex(ltrb):
    return struct.pack("<4f", *ltrb).hex() + "0" * 16


def _entries(xmp, op):
    """[(num, enabled, params, multi_name)] of `op`'s history entries."""
    out = []
    for li in re.findall(r"<rdf:li\b.*?/>", xmp, re.S):
        if f'darktable:operation="{op}"' not in li:
            continue
        g = lambda k: (re.search(rf'darktable:{k}="([^"]*)"', li) or [None, None])[1]  # noqa: E731
        out.append((int(g("num")), g("enabled") == "1", g("params"), g("multi_name")))
    return out


def _latest(xmp, op):
    he = int(re.search(r'darktable:history_end="(\d+)"', xmp)[1])
    live = [e for e in _entries(xmp, op) if e[0] < he]
    return max(live) if live else None


class Plugin:
    def __init__(self, tmp):
        self.tmp = tmp
        self.lua = Lua(LUA_DLL)
        for k, v in (("TMP", tmp / "temp"), ("RAWS", tmp / "raws"), ("PLUGIN", PLUGIN)):
            self.lua.set(k, str(v).replace("\\", "/"))
        (tmp / "temp").mkdir()
        (tmp / "raws").mkdir()
        self.lua.run(STUBS)
        self.lua.set("NFP", str(NF).replace("\\", "/"))
        self.lua.run("NF = dofile(NFP) return 'ok'")

    def xmp_path(self, stem):
        return self.tmp / "raws" / f"{stem}.NEF.xmp"

    def write_xmp(self, stem, xmp):
        self.xmp_path(stem).write_text(xmp, encoding="utf-8")

    def xmp(self, stem):
        return self.xmp_path(stem).read_text(encoding="utf-8")

    def select(self, stems):
        self.lua.run("T.selection = {} return 'ok'")
        for s in stems:
            self.lua.set("STEM", s)
            self.lua.set("SIDECAR", str(self.xmp_path(s)).replace("\\", "/"))
            self.lua.run("T.selection[#T.selection + 1] = T.image(STEM, SIDECAR) return 'ok'")

    def size(self, stem, w, h):
        """The image size darktable reports for `stem` (default 6000 x 4000)."""
        self.lua.set("STEM", stem)
        self.lua.run(f"T.sizes[STEM] = {{{int(w)}, {int(h)}}} return 'ok'")

    def files(self, mapping):
        self.lua.run("T.files = {} return 'ok'")
        for name, text in mapping.items():
            self.lua.set("FNAME", name)
            self.lua.set("FTEXT", text)
            self.lua.run("T.files[FNAME] = FTEXT return 'ok'")

    def action(self, name):
        self.lua.run("T.prints = {} T.exports = {} T.state_at_ui = nil return 'ok'")
        self.lua.set("ACTION", name)
        self.lua.run("T.actions[ACTION]() return 'ok'")

    def prints(self):
        return self.lua.run("return table.concat(T.prints, '\\n')")

    def exported(self):
        n = int(self.lua.run("return tostring(#T.exports)"))
        return {self.lua.run(f"return T.exports[{i}].name"): self.lua.run(f"return T.exports[{i}].xmp")
                for i in range(1, n + 1)}

    def state(self, xmp):
        self.lua.set("X", xmp)
        b, n, m = self.lua.run("local s = NF.state(X) return s.base .. ',' .. s.now .. ',' .. "
                               "tostring(s.marked)").split(",")
        return int(b), int(n), m == "true"

    def ours(self, num, code):
        return self.lua.run(f"return NF.entry_xml({num}, {code})")


def _ok_line(stem, crop, flip=None, base=None):
    line = f"OK|{stem}|params={PARAMS}|crop=" + (",".join(f"{v:.6f}" for v in crop)
                                                  if crop else "none")
    if flip is not None:
        line += f"|flip={flip}|flip_base={base}"
    return line


def test_plugin(tmp):
    print("auto_negadoctor.lua through lua54.dll (darktable API stubbed)")
    p = Plugin(tmp)
    raw = _li(0, "rawprepare", "00" * 8)
    preset = _li(1, "flip", _flip_hex(1), name="_builtin_flip vertically")
    neg_on = _li(3, "negadoctor", PARAMS)
    old_crop = _li(4, "crop", _crop_hex([0.1, 0.1, 0.9, 0.9]), modv=3)
    originals = {
        # A: your preset only, never touched by us
        "A": xmp_doc([raw, preset]),
        # B: inverted + turned by us earlier + cropped in that frame
        "B": xmp_doc([raw, preset, p.ours(2, TURN), neg_on, old_crop]),
        # C: no flip entry at all (autodetect) - its result claims base 1
        "C": xmp_doc([raw]),
        # D: an older session's line: no orientation fields
        "D": xmp_doc([raw, preset]),
    }
    for stem, x in originals.items():
        p.write_xmp(stem, x)
    p.select(list(originals))
    crop = [0.05, 0.08, 0.93, 0.95]
    p.files({
        "negadoctor_results.txt": "".join(f"OK|{s}|params={PARAMS}\n" for s in originals),
        "close_choices.txt": "apply=1\ndelete_temp=0\n",
        "applied_results.txt": "\n".join([
            _ok_line("A", crop, TURN, 1), _ok_line("B", crop, TURN, 1),
            _ok_line("C", crop, TURN, 1), _ok_line("D", crop)]) + "\n",
    })
    p.action("AutoNegadoctor")

    seen = p.exported()
    check("every frame exported", sorted(seen) == [f"{s}.NEF" for s in "ABCD"], sorted(seen))
    check("the export sees every frame at its BASE orientation",
          all(p.state(x)[0] == p.state(x)[1] for x in seen.values()),
          {k: p.state(x) for k, x in seen.items()})
    check("... B's turn neutralized to the preset, its negadoctor + crop off",
          p.state(seen["B.NEF"])[1] == 1 and not _latest(seen["B.NEF"], "negadoctor")[1]
          and not _latest(seen["B.NEF"], "crop")[1])
    state_txt = p.lua.run("return T.state_at_ui or ''")
    check("orientation_state.txt ready for the UI",
          sorted(state_txt.split()) == sorted(["A|base=1|now=1", f"B|base=1|now={TURN}",
                                               "C|base=-1|now=-1", "D|base=1|now=1"]),
          state_txt)
    for stem, before in originals.items():
        kept = all(li in p.xmp(stem) for li in re.findall(r"<rdf:li\b.*?/>", before, re.S))
        check(f"{stem}: the user's history entries restored verbatim", kept)

    xa, xb, xc, xd = (p.xmp(s) for s in "ABCD")
    check("A: turned by ONE marked flip entry", p.state(xa) == (1, TURN, True)
          and sum(e[3] == "auto_negadoctor" for e in _entries(xa, "flip")) == 1)
    fa, ca = _latest(xa, "flip"), _latest(xa, "crop")
    check("A: the flip entry precedes the crop, the crop is as given",
          fa[0] < ca[0] and ca[2] == _crop_hex(crop), (fa, ca))
    check("B: already showing the target - no new flip entry",
          len(_entries(xb, "flip")) == 2 and p.state(xb) == (1, TURN, True))
    check("B: new crop + negadoctor on top", _latest(xb, "crop")[2] == _crop_hex(crop)
          and _latest(xb, "negadoctor")[0] > 4)
    check("C: base changed since the export -> no turn, no crop, still inverted",
          not _entries(xc, "flip") and not _entries(xc, "crop")
          and _latest(xc, "negadoctor")[1])
    out = p.prints()
    check("C: the user is told", "C.NEF was re-oriented in darktable" in out, out[-300:])
    check("D: no orientation fields -> darktable's kept, cropped",
          p.state(xd) == (1, 1, False) and _latest(xd, "crop")[2] == _crop_hex(crop))
    check("summary counts the turn and the skip",
          "1 turned" in out and "1 NOT turned/cropped" in out, out[-300:])
    he = int(re.search(r'darktable:history_end="(\d+)"', xa)[1])
    check("A: history_end past the new entries", he == _latest(xa, "negadoctor")[0] + 1)

    # re-run on the same selection: our turn must not force a fresh export
    p.files({
        "negadoctor_results.txt": "".join(f"OK|{s}|params={PARAMS}\n" for s in originals),
        "close_choices.txt": "apply=1\ndelete_temp=0\n",
        "applied_results.txt": _ok_line("A", crop, TURN, 1) + "\n",
    })
    p.action("AutoNegadoctor")
    out = p.prints()
    check("re-run reuses the export (turn + inversion don't change the fingerprint)",
          "Reusing the existing export" in out and not p.exported(), out[:300])
    state_txt = p.lua.run("return T.state_at_ui or ''")
    check("... and rewrites orientation_state.txt (A now turned)",
          f"A|base=1|now={TURN}" in state_txt.split(), state_txt)
    check("... re-applying the same turn adds no flip entry",
          sum(e[3] == "auto_negadoctor" for e in _entries(p.xmp("A"), "flip")) == 1)

    # Remove: our flip entries go, your preset stays
    p.action("AutoNegadoctor_Remove")
    out = p.prints()
    check("Remove: A + B back to the preset, no marked entry left",
          all(p.state(p.xmp(s)) == (1, 1, False) for s in "AB")
          and all(_entries(p.xmp(s), "flip")[0][3] == "_builtin_flip vertically"
                  for s in "AB"))
    check("Remove reports the orientation entries", "2 orientation" in out, out)

    # Apply From Folder turns too
    chosen = tmp / "chosen"
    chosen.mkdir()
    (chosen / "negadoctor_results.txt").write_text(f"OK|A|params={PARAMS}\n")
    (chosen / "applied_results.txt").write_text(_ok_line("A", crop, TURN, 1) + "\n")
    p.lua.set("CHOSEN", str(chosen).replace("\\", "/"))
    p.lua.run("T.chosen_dir = CHOSEN return 'ok'")
    p.select(["A"])
    p.action("AutoNegadoctor_Apply_From_Folder")
    xa = p.xmp("A")
    check("Apply From Folder: turned, then cropped", p.state(xa) == (1, TURN, True)
          and _latest(xa, "flip")[0] < _latest(xa, "crop")[0], p.prints()[-200:])


def _row(mask_num, mask_id):
    return (f'     <rdf:li\n      darktable:mask_num="{mask_num}"\n'
            f'      darktable:mask_id="{mask_id}"\n      darktable:mask_type="72"\n'
            f'      darktable:mask_name="brush #1"\n      darktable:mask_version="6"\n'
            f'      darktable:mask_points="00"\n      darktable:mask_nb="1"\n'
            f'      darktable:mask_src="0000000000000000"/>')


def _rows(xmp):
    masks = re.search(r"<darktable:masks_history>(.*?)</darktable:masks_history>", xmp, re.S)[1]
    return sorted((int(re.search(r'mask_num="(\d+)"', li)[1]), int(re.search(r'mask_id="(\d+)"', li)[1]))
                  for li in re.findall(r"<rdf:li\b.*?/>", masks, re.S))


def test_remove_moves_masks(tmp):
    """2026-12-09: Remove renumbered the history but not masks_history, so the
    forms of a retouch applied after the inversion were filed under a number no
    step had any more — darktable dropped them and the retouch healed nothing
    (proven by darktable-cli in auto_retouch/tests/test_remove_retouch.py)."""
    print("AutoNegadoctor_Remove keeps the drawn forms with their steps")
    p = Plugin(tmp)
    hist = [_li(0, "rawprepare", "00" * 8), _li(1, "negadoctor", PARAMS),
            _li(2, "crop", _crop_hex([0.1, 0.1, 0.9, 0.9]), modv=3),
            _li(3, "retouch", "00"), _li(4, "exposure", "00")]
    rows = [_row(2, 111),           # a darkroom crop step's snapshot: goes with it
            _row(3, 222),           # the retouch step's forms: 3 -> 1
            _row(4, 222),           # the edit after it: 4 -> 2
            _row(38, 333)]          # names no step (an older rewrite): kept as is
    doc = xmp_doc(hist).replace("<rdf:Seq/>", "<rdf:Seq>\n" + "\n".join(rows)
                                + "\n    </rdf:Seq>", 1)
    p.write_xmp("M", doc)
    p.write_xmp("N", xmp_doc(hist[:3]))        # no masks at all
    p.select(["M", "N"])
    p.action("AutoNegadoctor_Remove")
    x = p.xmp("M")
    nums = [(e[0], op) for op in ("rawprepare", "retouch", "exposure") for e in _entries(x, op)]
    check("history renumbered: rawprepare 0, retouch 1, exposure 2",
          sorted(nums) == [(0, "rawprepare"), (1, "retouch"), (2, "exposure")], nums)
    check("the forms follow their steps; the removed step's snapshot goes",
          _rows(x) == [(1, 222), (2, 222), (38, 333)], _rows(x))
    check("history_end 5 -> 3", 'darktable:history_end="3"' in x)
    xn = p.xmp("N")
    check("a frame without masks: just its history", "<rdf:Seq/>" in xn
          and [e[0] for e in _entries(xn, "rawprepare")] == [0], xn[-400:])


# ---------------------------------------------------------------------------
# Scanner banding (specs/12_scanner_banding.md)
# ---------------------------------------------------------------------------

def _attrs(li):
    return dict(re.findall(r'darktable:(\w+)="([^"]*)"', li))


def _hist(xmp):
    sec = re.search(r"<darktable:history>(.*?)</darktable:history>", xmp, re.S)[1]
    return [_attrs(li) for li in re.findall(r"<rdf:li\b.*?/>", sec, re.S)]


def _mrows(xmp, num=None):
    m = re.search(r"<darktable:masks_history>(.*?)</darktable:masks_history>", xmp, re.S)
    rows = [_attrs(li) for li in re.findall(r"<rdf:li\b.*?/>", m[1], re.S)] if m else []
    return [r for r in rows if num is None or int(r["mask_num"]) == int(num)]


def _forms(rows):
    return {(r["mask_id"], r["mask_type"], r["mask_nb"], r["mask_name"], r["mask_points"])
            for r in rows}


def _iop(xmp):
    m = re.search(r'darktable:iop_order_list="([^"]*)"', xmp)
    if not m:
        return None
    t = m[1].split(",")
    return list(zip(t[0::2], map(int, t[1::2])))


def _exposure_pairs(xmp):
    return [p for p in (_iop(xmp) or []) if p[0] == "exposure"]


def _v4_template():
    lua = (PKG.parent / "common" / "dt_utils.lua").read_text(encoding="utf-8")
    return re.search(r'\["4"\] = "([^"]+)"', lua)[1]


def test_dt_utils_masks(tmp):
    """common/dt_utils.lua's masks_history + pipe-order helpers: insert and drop
    are exact inverses (an export fingerprint of the rest stays the same)."""
    print("dt_utils: masks rows + iop_order instances")
    p = Plugin(tmp)
    p.lua.run("DTU = require('dt_utils') return 'ok'")
    base = xmp_doc([_li(0, "colorin", "00", modv=7)])
    populated = base.replace("<rdf:Seq/>", "<rdf:Seq>\n" + _row(0, 111) + "\n    </rdf:Seq>", 1)
    no_section = re.sub(r"\s*<darktable:masks_history>.*?</darktable:masks_history>", "",
                        base, flags=re.S)
    rows = [_row(0, 901), _row(0, 902)]
    p.lua.set("R1", rows[0])
    p.lua.set("R2", rows[1])
    for tag, doc in (("<rdf:Seq/>", base), ("populated", populated), ("no section", no_section)):
        p.lua.set("X", doc)
        added = p.lua.run("return (DTU.insert_masks_rows(X, { R1, R2 }))")
        got = sorted(int(r["mask_id"]) for r in _mrows(added))
        want = sorted([901, 902] + ([111] if tag == "populated" else []))
        check(f"insert_masks_rows ({tag}): the rows land in masks_history", got == want, got)
        p.lua.set("Y", added)
        back = p.lua.run("return (DTU.drop_masks_rows(Y, function(li) "
                         "return li:find('mask_id=\"90', 1, true) ~= nil end))")
        if tag == "no section":
            check("... dropped again: an empty <rdf:Seq/> section is left",
                  "<rdf:Seq/>" in back and not _mrows(back))
        else:
            check(f"... dropped again: byte for byte the original ({tag})", back == doc)
    p.lua.set("X", base)
    added, changed = p.lua.run(
        "local x, c = DTU.add_instance_to_iop_order(X, 'exposure', 1) "
        "return x .. '\\0' .. tostring(c)").split("\0")
    pairs = _exposure_pairs(added)
    check("add_instance_to_iop_order: built-in order v4 expanded, exposure,1 after exposure,0",
          changed == "true" and pairs == [("exposure", 0), ("exposure", 1)]
          and len(_iop(added)) == len(_v4_template().split(",")) // 2 + 1, pairs)
    p.lua.set("Y", added)
    again = p.lua.run("local x, c = DTU.add_instance_to_iop_order(Y, 'exposure', 1) "
                      "return tostring(c)")
    check("... a second time: already listed, unchanged", again == "false")
    removed = p.lua.run("return (DTU.remove_instance_from_iop_order(Y, 'exposure', 1))")
    base0 = p.lua.run("return (DTU.remove_instance_from_iop_order(Y, 'exposure', 0))")
    check("remove_instance_from_iop_order: exposure,1 gone, the base instance never",
          _exposure_pairs(removed) == [("exposure", 0)] and base0 == added)


DRAWN = banding.MULTI_NAME      # the RETIRED drawn stripe fix: its instance + forms


def _drawn(xmp):
    """Entries of the retired drawn stripe fix (until 2026-12-15), by num."""
    return sorted((e for e in _hist(xmp) if e["operation"] == "exposure"
                   and e["multi_name"] == DRAWN), key=lambda e: int(e["num"]))


def _drawn_row(mask_num, mask_id, name):
    return _row(mask_num, mask_id).replace('mask_name="brush #1"', f'mask_name="{name}"')


def _drawn_doc(extra=(), extra_rows=()):
    """What an apply before 2026-12-15 left: colorin + the drawn fix (num 1,
    exposure instance 1, listed in iop_order_list) + its 2 forms in its step's
    masks snapshot [+ `extra` entries, `extra_rows` masks rows]."""
    drawn = _li(1, "exposure", banding.exposure_params_hex(-0.1), modv=7, name=DRAWN,
                hand="1").replace('multi_priority="0"', 'multi_priority="1"')
    rows = [_drawn_row(1, 901, DRAWN), _drawn_row(1, 902, DRAWN + " 1a"), *extra_rows]
    iop = _v4_template().replace("exposure,0", "exposure,0,exposure,1", 1)
    return (xmp_doc([_li(0, "colorin", "00", modv=7), drawn, *extra])
            .replace("<rdf:Seq/>", "<rdf:Seq>\n" + "\n".join(rows) + "\n    </rdf:Seq>", 1)
            .replace('darktable:iop_order_version="4">',
                     f'darktable:iop_order_version="4"\n   darktable:iop_order_list="{iop}">',
                     1))


def _tick_clock(p):
    """Every os.time() a second later: two fresh exports within one real
    second would otherwise get the same temp folder name."""
    p.lua.run("local t0, k = os.time, 0 "
              "os.time = function(...) if select('#', ...) > 0 then return t0(...) end "
              "k = k + 1 return t0() + k end return 'ok'")


def _apply_files(stems, banding_text=None):
    files = {
        "negadoctor_results.txt": "".join(f"OK|{s}|params={PARAMS}\n" for s in stems),
        "close_choices.txt": "apply=1\ndelete_temp=0\n",
        "applied_results.txt": "".join(f"OK|{s}|params={PARAMS}|crop=none\n" for s in stems),
    }
    if banding_text is not None:
        files[banding.RESULTS_FILENAME] = banding_text
    return files


def _pattern_ours(xmp, op):
    """Our banding entries of `op` (rasterfile / exposure), by num."""
    return sorted((e for e in _hist(xmp) if e["operation"] == op
                   and e["multi_name"].startswith(banding_pattern.MULTI_NAME + " ")),
                  key=lambda e: int(e["num"]))


def _pattern_e(n, seed, amp=0.006):
    """A (3, n) log-gain error: smooth bands of a few % of n, per channel."""
    rng = np.random.default_rng(seed)
    e = np.empty((3, n))
    for c in range(3):
        raw = rng.standard_normal(n)
        k = max(3, int(n * 0.012)) | 1
        sm = cv2.GaussianBlur(raw[None, :], (k, 1), 0)[0]
        e[c] = amp * sm / np.abs(sm).max()
    return e


def _pattern_band(src, w, h, axis="x", seed=1, e=None, pos_frac=0.674):
    """A band dict for scanner file `src` (w x h): the main stripe at
    pos_frac of the normal + a faint pattern (`e`, default a random one)."""
    n = w if axis == "x" else h
    band = dict(_band(n=n, pos=pos_frac * n, axis=axis), w=w, h=h)
    e = _pattern_e(n, seed) if e is None else e
    band["pattern"] = {"version": banding_pattern.VERSION, "n": n,
                       "corr": banding_pattern.encode_corr(e),
                       "rms": [0.3, 0.3, 0.3], "mix": [[1, 0]] * 3, "unit": 1.0,
                       "strength": 1.0, "offsets": []}
    return band


def _pattern_design(src, band, strength=None):
    des = banding_pattern.design([band], src, strength)
    banding_pattern.write_pfm(des)
    return des


def _pattern_text(designs):
    """banding_results.txt for {stem: design | None}."""
    return "".join(line + "\n" for stem, des in designs.items()
                   for line in banding_pattern.results_lines(stem, des))


def _blend_instance(blend_hex):
    b = bytes.fromhex(blend_hex)
    return (struct.unpack_from("<I", b, 0)[0], struct.unpack_from("<I", b, 8)[0],
            b[388:408].rstrip(b"\0").decode(),
            struct.unpack_from("<i", b, banding_pattern.BLEND_RASTER_INSTANCE_OFFSET)[0])


def test_banding_lua(tmp):
    """The scanner-banding fix through the plugin (lua54.dll, darktable stubbed)."""
    print("scanner banding through auto_negadoctor.lua")
    p = Plugin(tmp)
    _tick_clock(p)
    scans = tmp / "scans"
    scans.mkdir()
    colorin = _li(0, "colorin", "00", modv=7)
    raster_user = _li(1, "rasterfile", "00", modv=1, name="mine")
    raster_user1 = raster_user.replace('multi_priority="0"', 'multi_priority="1"')
    v_iop = _v4_template().replace("rasterfile,0", "rasterfile,0,rasterfile,1", 1)
    originals = {
        "P": xmp_doc([colorin]),                         # nothing yet
        "U": xmp_doc([colorin, raster_user]),            # your rasterfile instance 0
        "V": xmp_doc([colorin, raster_user1]).replace(   # your rasterfile instance 1
            'darktable:iop_order_version="4">',
            f'darktable:iop_order_version="4"\n   darktable:iop_order_list="{v_iop}">', 1),
        "S": xmp_doc([colorin]),                         # another size
        "M": xmp_doc([colorin]),                         # its mask file is missing
        "R": xmp_doc([colorin]),                         # NOPATTERN, never fixed
    }
    for stem, x in originals.items():
        p.write_xmp(stem, x)
    p.size("S", 5000, 3000)
    p.select(list(originals))
    src = {s: str(scans / f"{s}.tif") for s in originals}
    bands = {s: _pattern_band(src[s], 6000, 4000, seed=i + 1)
             for i, s in enumerate(originals)}
    pd = {s: _pattern_design(src[s], bands[s]) for s in "PUVSM"}
    Path(pd["M"]["pfm"]).unlink()
    p.files(_apply_files(originals, _pattern_text({**pd, "R": None})))
    p.action("AutoNegadoctor")
    out = p.prints()

    xp = p.xmp("P")
    ras, exp_ = _pattern_ours(xp, "rasterfile"), _pattern_ours(xp, "exposure")
    names = [banding_pattern.MULTI_NAME + " " + c for c in "RGB"]
    check("P: 3 rasterfile + 3 exposure entries of ours, enabled, named R/G/B",
          [e["multi_name"] for e in ras] == names and [e["multi_name"] for e in exp_] == names
          and all(e["enabled"] == "1" for e in ras + exp_), (ras, exp_))
    check("P: rasterfile instances 0 (the base one), 1, 2; exposure 1, 2, 3",
          [e["multi_priority"] for e in ras] == ["0", "1", "2"]
          and [e["multi_priority"] for e in exp_] == ["1", "2", "3"] and not _drawn(xp))
    check("P: params as designed (the mask file's path, each channel's EV)",
          [e["params"] for e in ras] == pd["P"]["raster"]
          and [e["params"] for e in exp_] == pd["P"]["exposure"]
          and all(e["modversion"] == "1" for e in ras)
          and all(e["modversion"] == "7" for e in exp_))
    bl = [_blend_instance(e["blendop_params"]) for e in exp_]
    check("P: each exposure reads ITS rasterfile instance's mask (raster, RGB "
          "channel blend)",
          bl == [(9, ch, "rasterfile", k) for ch, k in zip(banding_pattern.CHANNEL_BLEND,
                                                            (0, 1, 2))], bl)
    iop = _iop(xp)
    i_r = [iop.index(("rasterfile", k)) for k in (0, 1, 2)]
    i_e = [iop.index(("exposure", k)) for k in (1, 2, 3)]
    check("P: pipe order rasterfile 0,1,2 then our exposures 1,2,3, all before flip",
          i_r == sorted(i_r) and i_e[0] == i_r[-1] + 1 and i_e == list(range(i_e[0], i_e[0] + 3))
          and i_e[-1] < iop.index(("flip", 0)), iop[:12])
    check("U: your rasterfile base instance -> no banding fix, told; yours untouched",
          not _pattern_ours(p.xmp("U"), "rasterfile")
          and "U.NEF - scanner banding NOT fixed (the frame uses darktable's raster "
              "file module" in out
          and sum(e["operation"] == "rasterfile" for e in _hist(p.xmp("U"))) == 1, out[-600:])
    xv = p.xmp("V")
    rv = _pattern_ours(xv, "rasterfile")
    pv = [q for q in _iop(xv) if q[0] == "rasterfile"]
    check("V: your rasterfile instance 1 kept; ours 0, 2, 3 (listed 0, 2, 3, then yours)",
          [e["multi_priority"] for e in rv] == ["0", "2", "3"]
          and sum(e["operation"] == "rasterfile" for e in _hist(xv)) == 4
          and pv == [("rasterfile", 0), ("rasterfile", 2), ("rasterfile", 3),
                     ("rasterfile", 1)], pv)
    check("S: another size -> no banding fix, told",
          not _pattern_ours(p.xmp("S"), "exposure")
          and "S.NEF - scanner banding NOT fixed" in out, out[-500:])
    check("M: its mask file missing -> no banding fix, told",
          not _pattern_ours(p.xmp("M"), "exposure")
          and "M.NEF - scanner banding NOT fixed (mask file missing" in out, out[-500:])
    check("R: NOPATTERN, never fixed -> nothing", not _pattern_ours(p.xmp("R"), "rasterfile"))
    check("summary counts the banding", "scanner banding: 2 fixed, 0 turned off, 3 NOT fixed"
          in out and "replaced" not in out, out[-300:])

    # the same results again: nothing new; P at another strength: new entries of
    # the same instances; V: NOPATTERN turns them off
    before_v = p.xmp("V")
    pd2 = _pattern_design(src["P"], bands["P"], strength=1.5)
    p.files(_apply_files(originals, _pattern_text({"P": pd2, "V": None, "S": pd["S"]})))
    p.action("AutoNegadoctor")
    out = p.prints()
    check("re-run reuses the export (our banding entries don't change the fingerprint)",
          "Reusing the existing export" in out and not p.exported(), out[:300])
    xp = p.xmp("P")
    ras, exp_ = _pattern_ours(xp, "rasterfile"), _pattern_ours(xp, "exposure")
    check("P: a new entry of each of the SAME instances, the new mask file + EVs",
          len(ras) == 6 and len(exp_) == 6
          and [e["multi_priority"] for e in ras[3:]] == ["0", "1", "2"]
          and [e["multi_priority"] for e in exp_[3:]] == ["1", "2", "3"]
          and [e["params"] for e in ras[3:]] == pd2["raster"]
          and [e["params"] for e in exp_[3:]] == pd2["exposure"]
          and pd2["pfm"] != pd["P"]["pfm"], (len(ras), len(exp_)))
    rv = _pattern_ours(p.xmp("V"), "rasterfile") + _pattern_ours(p.xmp("V"), "exposure")
    check("V: NOPATTERN -> each instance of ours turned off by a new entry",
          len(rv) == 12 and sum(e["enabled"] == "0" for e in rv) == 6
          and p.xmp("V") != before_v)
    check("summary: 1 fixed, 1 turned off", "scanner banding: 1 fixed, 1 turned off" in out,
          out[-300:])
    p.files(_apply_files(originals, _pattern_text({"P": pd2})))
    p.action("AutoNegadoctor")
    check("P: the same fix again -> no new entry",
          len(_pattern_ours(p.xmp("P"), "exposure")) == 6
          and len(_pattern_ours(p.xmp("P"), "rasterfile")) == 6
          and "scanner banding: 1 fixed" in p.prints())

    # a fresh export (another set) renders without them
    p.select(["P", "V"])
    p.files({"negadoctor_results.txt": f"OK|P|params={PARAMS}\nOK|V|params={PARAMS}\n",
             "close_choices.txt": "apply=0\ndelete_temp=0\n"})
    p.action("AutoNegadoctor")
    seen = p.exported()
    check("the analysis export sees our banding entries DISABLED",
          sorted(seen) == ["P.NEF", "V.NEF"]
          and all(e["enabled"] == "0" for x in seen.values()
                  for op in ("rasterfile", "exposure") for e in _pattern_ours(x, op))
          and _pattern_ours(seen["P.NEF"], "rasterfile"))
    check("... your own rasterfile instance stays on",
          all(e["enabled"] == "1" for e in _hist(seen["V.NEF"])
              if e["operation"] == "rasterfile" and e["multi_name"] == "mine"))

    # Remove
    p.select(["P", "V"])
    p.action("AutoNegadoctor_Remove")
    out = p.prints()
    xp, xv = p.xmp("P"), p.xmp("V")
    check("Remove: no banding entry of ours left",
          not any(_pattern_ours(x, op) for x in (xp, xv) for op in ("rasterfile", "exposure")))
    check("Remove: our pipe-order pairs gone, yours kept",
          [q for q in _iop(xp) if q[0] in ("rasterfile", "exposure")]
          == [("rasterfile", 0), ("exposure", 0)]
          and [q for q in _iop(xv) if q[0] == "rasterfile"]
          == [("rasterfile", 0), ("rasterfile", 1)]
          and [e["multi_name"] for e in _hist(xv) if e["operation"] == "rasterfile"]
          == ["mine"], [q for q in _iop(xp) if q[0] in ("rasterfile", "exposure")])
    check("Remove reports the banding entries (P 12, V 12)", "24 banding" in out, out)
    check("Remove: the mask files stay (next to the scanner files)",
          Path(pd["P"]["pfm"]).is_file() and Path(pd2["pfm"]).is_file())

    # Apply From Folder applies it too
    chosen = tmp / "chosen"
    chosen.mkdir()
    (chosen / "negadoctor_results.txt").write_text(f"OK|P|params={PARAMS}\n")
    (chosen / "applied_results.txt").write_text(f"OK|P|params={PARAMS}|crop=none\n")
    (chosen / banding.RESULTS_FILENAME).write_text(_pattern_text({"P": pd["P"]}))
    p.lua.set("CHOSEN", str(chosen).replace("\\", "/"))
    p.lua.run("T.chosen_dir = CHOSEN return 'ok'")
    p.select(["P"])
    p.action("AutoNegadoctor_Apply_From_Folder")
    exp_ = _pattern_ours(p.xmp("P"), "exposure")
    check("Apply From Folder: the fix applied",
          [e["params"] for e in exp_] == pd["P"]["exposure"]
          and "scanner banding: 1 fixed" in p.prints(), p.prints()[-300:])


def test_drawn_retired(tmp):
    """The main stripe's own drawn-mask exposure instance (until 2026-12-15) is
    replaced by the one banding fix: turned off where the new fix lands (or
    NOPATTERN says none is needed), kept where the new fix is skipped; Remove
    strips it, its forms and its pipe-order pair."""
    print("scanner banding: the retired drawn stripe fix")
    p = Plugin(tmp)
    _tick_clock(p)
    scans = tmp / "scans"
    scans.mkdir()
    q_rows = [_drawn_row(2, 901, DRAWN), _drawn_row(2, 902, DRAWN + " 1a"), _row(2, 111)]
    originals = {
        "P": _drawn_doc(),
        "Q": _drawn_doc([_li(2, "retouch", "00", modv=3)], q_rows),   # a retouch after it
        "S": _drawn_doc(),                                          # another size
        "N": _drawn_doc(),                                          # NOPATTERN
    }
    for stem, x in originals.items():
        p.write_xmp(stem, x)
    p.size("S", 5000, 3000)
    p.select(list(originals))
    des = {}
    for s in "PQS":                       # the main stripe alone
        band = dict(_band(n=6000, pos=0.674 * 6000), w=6000, h=4000)
        des[s] = _pattern_design(str(scans / f"{s}.tif"), band)
    p.files(_apply_files(originals, _pattern_text({**des, "N": None})))
    p.action("AutoNegadoctor")
    out = p.prints()
    seen = p.exported()
    check("the analysis export sees the old fix DISABLED",
          sorted(seen) == [f"{s}.NEF" for s in sorted(originals)]
          and all(_drawn(x) and all(e["enabled"] == "0" for e in _drawn(x))
                  for x in seen.values()))
    xp = p.xmp("P")
    d = _drawn(xp)
    check("P: the old fix turned off by a new entry of its instance (1)",
          [e["enabled"] for e in d] == ["1", "0"] and d[-1]["multi_priority"] == "1", d)
    check("P: the new fix: rasterfile 0, 1, 2 + exposure 2, 3, 4 (after the old 1)",
          [e["multi_priority"] for e in _pattern_ours(xp, "rasterfile")] == ["0", "1", "2"]
          and [e["multi_priority"] for e in _pattern_ours(xp, "exposure")] == ["2", "3", "4"])
    check("P: the old fix's forms stay where they were (no new masks rows)",
          _forms(_mrows(xp)) == _forms(_mrows(originals["P"])))
    xq = p.xmp("Q")
    check("Q: the old fix off, the retouch's step + snapshot untouched",
          [e["enabled"] for e in _drawn(xq)] == ["1", "0"]
          and _forms(_mrows(xq, 2)) == _forms(_mrows(originals["Q"], 2)))
    xs = p.xmp("S")
    check("S: the new fix skipped (another size) -> the old one stays ON, told",
          [e["enabled"] for e in _drawn(xs)] == ["1"] and not _pattern_ours(xs, "exposure")
          and "S.NEF - scanner banding NOT fixed" in out, out[-500:])
    xn = p.xmp("N")
    check("N: NOPATTERN -> the old fix turned off, nothing new",
          [e["enabled"] for e in _drawn(xn)] == ["1", "0"]
          and not _pattern_ours(xn, "rasterfile"))
    check("summary: 2 fixed (2 old fixes replaced), 1 turned off, 1 NOT fixed",
          "scanner banding: 2 fixed, 1 turned off, 1 NOT fixed (2 old stripe fix(es) "
          "replaced)" in out, out[-400:])

    # the same again: the export is reused, nothing changes
    before = {s: p.xmp(s) for s in originals}
    p.action("AutoNegadoctor")
    out = p.prints()
    check("re-run reuses the export (neither fix changes the fingerprint)",
          "Reusing the existing export" in out and not p.exported(), out[:300])
    check("... and adds nothing (P, Q, N's fixes as they were)",
          all(_drawn(p.xmp(s)) == _drawn(before[s])
              and _pattern_ours(p.xmp(s), "exposure") == _pattern_ours(before[s], "exposure")
              for s in originals)
          and "scanner banding: 2 fixed, 0 turned off, 1 NOT fixed" in out
          and "replaced" not in out, out[-300:])

    # Remove: both fixes, the old forms (also in the retouch's snapshot) and
    # pipe-order pairs go; the retouch and its own form stay
    p.select(["P", "Q", "S"])
    p.action("AutoNegadoctor_Remove")
    out = p.prints()
    xs = {s: p.xmp(s) for s in "PQS"}
    check("Remove: no entry of either fix left",
          not any(_drawn(x) or _pattern_ours(x, op) for x in xs.values()
                  for op in ("rasterfile", "exposure")))
    check("Remove: no form of the old fix left in any snapshot",
          not any(r["mask_name"].startswith(DRAWN) for x in xs.values() for r in _mrows(x)))
    check("Remove: the pipe-order pairs of both fixes gone",
          all(_exposure_pairs(x) == [("exposure", 0)] for x in xs.values())
          and [q for q in _iop(xs["P"]) if q[0] == "rasterfile"] == [("rasterfile", 0)],
          {s: _exposure_pairs(x) for s, x in xs.items()})
    check("Remove: the retouch and its own form stay (renumbered with it)",
          [e["operation"] for e in _hist(xs["Q"])] == ["colorin", "retouch"]
          and [(r["mask_num"], r["mask_id"]) for r in _mrows(xs["Q"])] == [("1", "111")],
          _mrows(xs["Q"]))
    check("Remove reports the banding entries (P 8, Q 8, S 1)", "17 banding" in out, out)

    # a banding_results.txt of an older debug UI (the drawn fix's lines): untouched
    p.write_xmp("O", _drawn_doc())
    p.select(["O"])
    old = ("BAND|O|ev=-0.1|w=6000|h=4000|exposure=00|blend=00|forms=1\n"
           "FORM|O|1|2|3|name|00\n" + _pattern_text({"O": des["P"]}))
    p.files(_apply_files(["O"], old))
    p.action("AutoNegadoctor")
    logs = p.lua.run("return table.concat(T.logs, '\\n')")
    xo = p.xmp("O")
    check("an older debug UI's results: banding left untouched, logged",
          [e["enabled"] for e in _drawn(xo)] == ["1"] and not _pattern_ours(xo, "exposure")
          and "older debug UI" in logs and "scanner banding" not in p.prints(),
          p.prints()[-300:])


def test_banding_darktable(tmp):
    """What the Lua writes, rendered by darktable-cli: a scanner file with the
    main stripe, a faint per-column, per-channel pattern and an offset column
    (an error ADDED to one column of one channel: as a gain it changes down the
    column with the scene's brightness, here a ramp) comes out flat —
    landscape (the mask file n x OFF_ROWS) and portrait (OFF_ROWS x n: the
    band normal along y, the mask's columns stretched across x)."""
    print("scanner banding: the Lua's XMP rendered by darktable-cli")
    if not DT_CLI.is_file() or os.environ.get("NEGA_SKIP_DARKTABLE_CLI") == "1":
        print("  SKIP: darktable-cli not found (or NEGA_SKIP_DARKTABLE_CLI=1)")
        return
    p = Plugin(tmp)
    cases = {"L": (2400, 300, "x"), "T": (300, 2400, "y")}
    oc, oa = 2, 0.012                 # the offset column: blue, + 0.012 of full scale
    srcs, info = {}, {}
    for i, (stem, (w, h, axis)) in enumerate(cases.items()):
        n, m = (w, h) if axis == "x" else (h, w)
        e = _pattern_e(n, 20 + i)
        pos, jo = 0.674 * n, int(0.3 * n)
        level = 0.12 + 0.5 * np.arange(m) / (m - 1)       # the scene: a ramp down the columns
        j = np.arange(n)
        S = (level[:, None, None] * (1.0 + stripe((j - pos) / n))[None, :, None]
             * np.exp(e).T[None, :, :])
        S[:, jo, oc] += oa
        img = S if axis == "x" else S.transpose(1, 0, 2)
        src = tmp / f"{stem}.tif"
        cv2.imwrite(str(src), np.round(img[..., ::-1] * 65535).astype(np.uint16))
        band = _pattern_band(str(src), w, h, axis=axis, e=e)
        band["pattern"]["offsets"] = banding_pattern.offset_rows(
            banding_pattern.read_source(src, band), band, [(oc, jo, oa)])
        srcs[stem], info[stem] = src, (band, jo, n)
        p.write_xmp(stem, xmp_doc([_li(0, "colorin", COLORIN_LIN2020, modv=7)],
                                  source=src.name))
        p.size(stem, w, h)
    pd = {s: _pattern_design(str(srcs[s]), info[s][0]) for s in cases}
    p.select(list(cases))
    p.files(_apply_files(list(cases), _pattern_text(pd)))
    p.action("AutoNegadoctor")
    rows = banding_pattern.OFF_ROWS
    for stem, (w, h, axis) in cases.items():
        band, jo, n = info[stem]
        xmp = p.xmp(stem)
        xmp = re.sub(r'(darktable:operation="negadoctor"\s+darktable:enabled=")1"',
                     r'\g<1>0"', xmp)
        head = Path(pd[stem]["pfm"]).read_bytes().split(b"\n")[1].decode()
        check(f"{stem}: the Lua wrote 3 + 3 instances of ours; the mask file "
              f"{'n x rows' if axis == 'x' else 'rows x n'} (an offset column)",
              len(_pattern_ours(xmp, "rasterfile")) == 3
              and len(_pattern_ours(xmp, "exposure")) == 3
              and head == (f"{n} {rows}" if axis == "x" else f"{rows} {n}"), head)
        off = re.sub(r'(darktable:operation="(?:exposure|rasterfile)"\s+darktable:enabled=")1'
                     r'("(?:(?!/>).)*' + re.escape(banding_pattern.MULTI_NAME) + ')',
                     r'\g<1>0\2', xmp, flags=re.S)

        def measure(text, tag):
            out = _render(srcs[stem], text, tmp, f"{stem}_{tag}")
            if out is None:
                return None
            A = out if axis == "x" else out.transpose(1, 0, 2)     # (m, n, 3)
            prof = np.median(A / np.median(A, axis=1, keepdims=True), axis=0)   # (n, 3)
            keep = np.ones(n, bool)
            k = max(2, int(0.01 * n))
            keep[:k] = keep[n - k:] = False
            keep[jo] = False
            flat = [float(np.abs(prof[keep, c] - 1).max()) for c in range(3)]
            nb = A[:, [jo - 3, jo - 2, jo + 2, jo + 3], oc].mean(axis=1)
            return flat, float(np.abs(A[:, jo, oc] / nb - 1).max())
        before, after = measure(off, "off"), measure(xmp, "on")
        kind = "landscape" if axis == "x" else "portrait"
        check(f"{stem} ({kind}): darktable renders the stripe (7%) + the pattern (~0.6%) "
              "flat to < 0.05% in every channel",
              before is not None and after is not None and min(before[0]) > 0.004
              and max(after[0]) < 0.0005, f"without {before}, with {after}")
        check(f"{stem} ({kind}): ... and the offset column (2-10% of the ramp) to < 0.3% "
              "on every row", before is not None and after is not None
              and before[1] > 0.05 and after[1] < 0.003,
              f"without {before and before[1]}, with {after and after[1]}")


def main():
    if not LUA_DLL.is_file():
        print(f"SKIP: {LUA_DLL} not found")
        return
    tmp = Path(tempfile.mkdtemp(prefix="nega_lua_plugin_"))
    try:
        test_plugin(tmp)
        (tmp / "masks").mkdir()
        test_remove_moves_masks(tmp / "masks")
        (tmp / "dtu").mkdir()
        test_dt_utils_masks(tmp / "dtu")
        (tmp / "band").mkdir()
        test_banding_lua(tmp / "band")
        (tmp / "drawn").mkdir()
        test_drawn_retired(tmp / "drawn")
        (tmp / "band_dt").mkdir()
        test_banding_darktable(tmp / "band_dt")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
