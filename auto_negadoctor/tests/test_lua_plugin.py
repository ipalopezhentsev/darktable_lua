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
  * apply (banding_results.txt): ONE exposure instance named
    "auto_negadoctor banding" per frame, above the user's own exposure
    instances, listed in iop_order_list; its masks_history snapshot carries the
    forms of earlier steps (a retouch's) + ours; a re-run REPLACES ours (same
    instance, no stale forms); a frame whose size differs from the scanner file
    the mask was drawn for gets nothing (warning); NOBAND = a disabled entry;
  * applying does not force a re-export (the fingerprint drops our entries +
    rows) and the fresh analysis export sees our instance disabled;
  * Remove strips our entries, forms and iop pair only; Apply From Folder
    applies the folder's banding_results.txt;
  * darktable-cli renders the XMP the Lua wrote: the stripe is gone.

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


def _ours(xmp):
    """Our banding exposure entries, by num."""
    return sorted((e for e in _hist(xmp) if e["operation"] == "exposure"
                   and e["multi_name"] == banding.MULTI_NAME), key=lambda e: int(e["num"]))


def _mrows(xmp, num=None):
    m = re.search(r"<darktable:masks_history>(.*?)</darktable:masks_history>", xmp, re.S)
    rows = [_attrs(li) for li in re.findall(r"<rdf:li\b.*?/>", m[1], re.S)] if m else []
    return [r for r in rows if num is None or int(r["mask_num"]) == int(num)]


def _forms(rows):
    return {(r["mask_id"], r["mask_type"], r["mask_nb"], r["mask_name"], r["mask_points"])
            for r in rows}


def _des_forms(des):
    return {(str(fid), str(typ), str(nb), name, hexs) for fid, typ, nb, name, hexs in des["forms"]}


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


def _band_design(w=6000, h=4000, seed=1, u=0.674):
    band = dict(_band(n=w, pos=u * w), w=w, h=h)
    return banding.design([band], flip_code=0, seed=seed)


def _band_text(designs):
    """banding_results.txt for {stem: design | None}."""
    return "".join(line + "\n" for stem, des in designs.items()
                   for line in banding.results_lines(stem, des))


def _apply_files(stems, banding_text=None):
    files = {
        "negadoctor_results.txt": "".join(f"OK|{s}|params={PARAMS}\n" for s in stems),
        "close_choices.txt": "apply=1\ndelete_temp=0\n",
        "applied_results.txt": "".join(f"OK|{s}|params={PARAMS}|crop=none\n" for s in stems),
    }
    if banding_text is not None:
        files[banding.RESULTS_FILENAME] = banding_text
    return files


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


def test_banding_lua(tmp):
    """The scanner-banding fix through the plugin (lua54.dll, darktable stubbed)."""
    print("scanner banding through auto_negadoctor.lua")
    p = Plugin(tmp)
    # every os.time() a second later: two fresh exports within one real second
    # would otherwise get the same temp folder name
    p.lua.run("local t0, k = os.time, 0 "
              "os.time = function(...) if select('#', ...) > 0 then return t0(...) end "
              "k = k + 1 return t0() + k end return 'ok'")
    colorin = _li(0, "colorin", "00", modv=7)
    user_exp = banding.exposure_params_hex(0.3)
    q_masks = "<rdf:Seq>\n" + _row(1, 111) + "\n" + _row(1, 112) + "\n    </rdf:Seq>"
    u_iop = _v4_template().replace("exposure,0", "exposure,0,exposure,1", 1)
    originals = {
        "P": xmp_doc([colorin]),                                      # nothing yet
        "Q": xmp_doc([colorin, _li(1, "retouch", "00", modv=3)]).replace(
            "<rdf:Seq/>", q_masks, 1),                                # a retouch's forms
        "S": xmp_doc([colorin]),                                      # another size
        "U": xmp_doc([colorin, _li(1, "exposure", user_exp, modv=7),  # two exposures of yours
                      _li(2, "exposure", user_exp, modv=7, name="mine").replace(
                          'multi_priority="0"', 'multi_priority="1"')]).replace(
            'darktable:iop_order_version="4">',
            f'darktable:iop_order_version="4"\n   darktable:iop_order_list="{u_iop}">', 1),
        "R": xmp_doc([colorin]),                                      # NOBAND, never fixed
    }
    for stem, x in originals.items():
        p.write_xmp(stem, x)
    p.size("S", 5000, 3000)
    p.select(list(originals))
    d1 = {s: _band_design(seed=i + 1) for i, s in enumerate("PQSU")}
    p.files(_apply_files(originals, _band_text({**d1, "R": None})))
    p.action("AutoNegadoctor")
    out = p.prints()

    xp = p.xmp("P")
    ours = _ours(xp)
    check("P: ONE exposure entry of ours, enabled, a new instance (priority 1)",
          len(ours) == 1 and ours[0]["enabled"] == "1" and ours[0]["multi_priority"] == "1"
          and ours[0]["modversion"] == "7" and ours[0]["multi_name_hand_edited"] == "1",
          ours)
    check("P: its params + blend (the mask's group) as designed",
          ours and ours[0]["params"] == d1["P"]["exposure"]
          and ours[0]["blendop_params"] == d1["P"]["blend"])
    check("P: registered in the pipe order (built-in v4 expanded): exposure,0 then ,1",
          _exposure_pairs(xp) == [("exposure", 0), ("exposure", 1)], _exposure_pairs(xp))
    check("P: the step's masks snapshot = exactly the designed forms",
          ours and _forms(_mrows(xp, ours[0]["num"])) == _des_forms(d1["P"])
          and len(_mrows(xp)) == len(d1["P"]["forms"]))
    xq = p.xmp("Q")
    oq = _ours(xq)
    snap = _forms(_mrows(xq, oq[0]["num"])) if oq else set()
    retouch_forms = _forms(_mrows(xq, 1))
    check("Q: our snapshot carries the retouch's forms forward + ours",
          oq and snap == retouch_forms | _des_forms(d1["Q"])
          and {f[0] for f in retouch_forms} == {"111", "112"}, len(snap))
    check("Q: the retouch step's own snapshot untouched", len(_mrows(xq, 1)) == 2)
    check("S: another size than the mask was drawn for -> not applied, told",
          not _ours(p.xmp("S")) and "S.NEF - scanner banding fix NOT applied" in out,
          out[-400:])
    xu = p.xmp("U")
    ou = _ours(xu)
    check("U: your exposure instances 0 + 1 kept; ours is instance 2, listed after them",
          len(ou) == 1 and ou[0]["multi_priority"] == "2"
          and _exposure_pairs(xu) == [("exposure", 0), ("exposure", 1), ("exposure", 2)]
          and sum(e["operation"] == "exposure" for e in _hist(xu)) == 3, _exposure_pairs(xu))
    check("R: NOBAND and never fixed -> no entry", not _ours(p.xmp("R")))
    check("summary counts the banding", "scanner banding: 3 fixed, 0 turned off, 1 NOT fixed"
          in out, out[-300:])

    # re-run on the same selection: the fix must not force a fresh export; P gets
    # a new design, Q none any more
    d2 = _band_design(seed=99, u=0.676)
    p.files(_apply_files(originals, _band_text({"P": d2, "Q": None})))
    p.action("AutoNegadoctor")
    out = p.prints()
    check("re-run reuses the export (our banding doesn't change the fingerprint)",
          "Reusing the existing export" in out and not p.exported(), out[:300])
    xp = p.xmp("P")
    ours = _ours(xp)
    check("P: a new entry of the SAME instance (1), the pipe order unchanged",
          len(ours) == 2 and {e["multi_priority"] for e in ours} == {"1"}
          and ours[-1]["params"] == d2["exposure"]
          and _exposure_pairs(xp) == [("exposure", 0), ("exposure", 1)], _exposure_pairs(xp))
    check("P: its snapshot holds the new forms only (the old ones not carried)",
          _forms(_mrows(xp, ours[-1]["num"])) == _des_forms(d2))
    oq = _ours(p.xmp("Q"))
    check("Q: NOBAND -> our instance turned off by a new entry (no new forms)",
          len(oq) == 2 and oq[-1]["enabled"] == "0" and oq[-1]["multi_priority"] == "1"
          and not _mrows(p.xmp("Q"), oq[-1]["num"]))
    check("summary: 1 fixed, 1 turned off", "scanner banding: 1 fixed, 1 turned off" in out,
          out[-300:])

    # a FRESH export (another set of frames) renders without our fix
    before = p.xmp("P")
    p.select(["P", "U"])
    p.files({"negadoctor_results.txt": f"OK|P|params={PARAMS}\nOK|U|params={PARAMS}\n",
             "close_choices.txt": "apply=0\ndelete_temp=0\n"})
    p.action("AutoNegadoctor")
    seen = p.exported()
    check("the analysis export sees our banding exposure DISABLED (every entry)",
          sorted(seen) == ["P.NEF", "U.NEF"]
          and all(e["enabled"] == "0" for x in seen.values() for e in _ours(x))
          and all(_ours(x) for x in seen.values()))
    check("... your own exposure instances stay on",
          all(e["enabled"] == "1" for e in _hist(seen["U.NEF"])
              if e["operation"] == "exposure" and e["multi_name"] != banding.MULTI_NAME))
    check("... and P's XMP is restored byte for byte", p.xmp("P") == before)

    # Remove: our entries, forms and pipe-order pair go; the retouch's stay
    p.select(["P", "Q", "U"])
    p.action("AutoNegadoctor_Remove")
    out = p.prints()
    xp, xq, xu = p.xmp("P"), p.xmp("Q"), p.xmp("U")
    check("Remove: no entry of ours left", not (_ours(xp) or _ours(xq) or _ours(xu)))
    check("Remove: no form of ours left in any snapshot",
          not any(r["mask_name"].startswith(banding.MULTI_NAME)
                  for x in (xp, xq, xu) for r in _mrows(x)))
    check("Remove: our pipe-order pair gone, yours kept",
          _exposure_pairs(xp) == [("exposure", 0)]
          and _exposure_pairs(xu) == [("exposure", 0), ("exposure", 1)],
          (_exposure_pairs(xp), _exposure_pairs(xu)))
    check("Remove: the retouch's forms stay with its step only",
          {int(r["mask_num"]) for r in _mrows(xq)} == {1}
          and _forms(_mrows(xq)) == retouch_forms
          and [e["operation"] for e in _hist(xq)] == ["colorin", "retouch"])
    check("Remove reports the banding entries", "5 banding" in out, out)

    # Apply From Folder applies it too
    chosen = tmp / "chosen"
    chosen.mkdir()
    (chosen / "negadoctor_results.txt").write_text(f"OK|P|params={PARAMS}\n")
    (chosen / "applied_results.txt").write_text(f"OK|P|params={PARAMS}|crop=none\n")
    (chosen / banding.RESULTS_FILENAME).write_text(_band_text({"P": d1["P"]}))
    p.lua.set("CHOSEN", str(chosen).replace("\\", "/"))
    p.lua.run("T.chosen_dir = CHOSEN return 'ok'")
    p.select(["P"])
    p.action("AutoNegadoctor_Apply_From_Folder")
    ours = _ours(p.xmp("P"))
    check("Apply From Folder: the fix applied", len(ours) == 1
          and ours[0]["params"] == d1["P"]["exposure"]
          and "scanner banding: 1 fixed" in p.prints(), p.prints()[-300:])


def test_banding_darktable(tmp):
    """What the Lua writes, rendered by darktable-cli: a stripe flattened, with
    your own exposure instance in front of ours."""
    print("scanner banding: the Lua's XMP rendered by darktable-cli")
    if not DT_CLI.is_file() or os.environ.get("NEGA_SKIP_DARKTABLE_CLI") == "1":
        print("  SKIP: darktable-cli not found (or NEGA_SKIP_DARKTABLE_CLI=1)")
        return
    n, h, pos = 2400, 400, 1617.3
    j = np.arange(n)
    img = np.tile((0.4 * (1.0 + stripe((j - pos) / n)))[None, :, None], (h, 1, 3))
    src = tmp / "stripe.tif"
    cv2.imwrite(str(src), np.round(img * 65535).astype(np.uint16))
    band = dict(_band(n=n, pos=pos), w=n, h=h)
    jj = np.arange(band["j0"], band["j0"] + len(band["gain"]))
    band["gain"] = list(1.0 / (1.0 + stripe((jj - pos) / n)))
    des = banding.design([band], flip_code=0, seed=4)

    p = Plugin(tmp)
    p.write_xmp("Z", xmp_doc([_li(0, "colorin", COLORIN_LIN2020, modv=7),
                              _li(1, "exposure", banding.exposure_params_hex(0.3), modv=7)],
                             source="stripe.tif"))
    p.size("Z", n, h)
    p.select(["Z"])
    p.files(_apply_files(["Z"], _band_text({"Z": des})))
    p.action("AutoNegadoctor")
    xmp = p.xmp("Z")
    # the test's negadoctor params are zeros: render without the inversion
    xmp = re.sub(r'(darktable:operation="negadoctor"\s+darktable:enabled=")1"', r'\g<1>0"', xmp)
    check("the Lua wrote our instance (priority 1) behind yours",
          [e["multi_priority"] for e in _ours(xmp)] == ["1"])

    def flatness(text, tag):
        out = _render(src, text, tmp, tag)
        if out is None:
            return None
        prof = np.median(out.mean(axis=2), axis=0)
        return float(np.abs(prof / np.median(prof) - 1).max())
    off = re.sub(r'(darktable:operation="exposure"\s+darktable:enabled=")1("(?:(?!/>).)*'
                 + re.escape(banding.MULTI_NAME) + ')', r'\g<1>0\2', xmp, flags=re.S)
    before, after = flatness(off, "off"), flatness(xmp, "on")
    check("darktable renders it: the stripe (7%) flattened to < 0.4%",
          before is not None and after is not None and before > 0.05 and after < 0.004,
          f"without our instance {before}, with it {after}")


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
