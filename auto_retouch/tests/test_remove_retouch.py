"""AutoRetouch_Remove: taking auto_retouch's own retouch instances ("film dust" +
"sensor dust") out of an XMP, fixture-free.

  * remove_retouch.remove_instances on a history like the real ones: a retouch
    you drew (unlabelled), our film dust, a darkroom edit after it, our sensor
    dust, a negadoctor step, a redo step above history_end, an extra instance
    in iop_order_list, and rows left at a mask_num that names no step (what
    AutoNegadoctor_Remove used to leave). Ours go — history renumbered, every
    form row filed under its step's new number, none of our forms anywhere,
    our iop_order pairs gone —, yours stays, and a second run finds nothing.
  * darktable-cli (SKIPPED when absent, or NEGA_SKIP_DARKTABLE_CLI=1): the
    picture after the removal == the picture with only your retouch; forms
    filed under a number no step has heal nothing (why the renumbering matters).
  * auto_retouch.lua's AutoRetouch_Remove through darktable's own lua54.dll
    (SKIPPED when absent), the darktable API stubbed but remove_retouch.py run
    for real: the right sidecars rewritten + reloaded, a frame without our
    retouch untouched, the originals backed up, the summary.

Run: uv run python tests/test_remove_retouch.py
"""
import copy
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

TESTS = Path(__file__).resolve().parent
PKG = TESTS.parent
REPO = PKG.parent
sys.path[:0] = [str(PKG), str(TESTS), str(REPO / "auto_negadoctor" / "tests"), str(REPO)]

import detect_dust                                      # noqa: E402
import import_retouch                                   # noqa: E402
import remove_retouch as rr                             # noqa: E402
from test_import_retouch import _history_entry, _mask_entries_xml   # noqa: E402
from test_orientation import (DT_CLI, LUA_DLL, Lua, _li, _render,    # noqa: E402
                              check, xmp_doc, FAILURES)

FILM, SENSOR = "film dust", "sensor dust"
LABELS = [FILM, SENSOR]
W, H = 200, 140
GAMMA = "0000000000000000"
DOTS = {"U": (50.0, 70.0), "F": (100.0, 70.0), "S": (150.0, 70.0)}


def _instance(name):
    cx, cy = DOTS[name[0]]                 # "F3" = another film-dust apply on F's dot
    spot = [{"kind": "dot", "cx": cx, "cy": cy, "brush_radius_px": 8.0,
             "src_cx": cx, "src_cy": 30.0}]
    return detect_dust.generate_xmp_data_for_spots(copy.deepcopy(spot), W, H)


def _iop_list(extra_prios):
    # darktable's built-in pipe order, as the Lua side synthesizes it (the
    # template moved to common/dt_utils.lua on 2026-12-11)
    lua = (REPO / "common" / "dt_utils.lua").read_text(encoding="utf-8")
    tpl = re.search(r'\["4"\] = "([^"]+)"', lua)[1]
    add = "".join(f",retouch,{p}" for p in extra_prios)
    return tpl.replace("retouch,0", "retouch,0" + add, 1)


STAMP = ('darktable:change_timestamp="63900000000000000"\n'
         '   darktable:history_current_hash="0123456789abcdef0123456789abcdef"\n   ')


def build(steps, history_end=None, orphans=(), iop_prios=(), inst=None):
    """steps: [(kind, arg, snapshot)] in history order; kind 'ret' (arg = (name,
    prio, label)), 'gamma', or 'op' (arg = operation); snapshot = instance names
    whose forms are filed under that step (None = no rows). `inst` reuses the
    instances (their forms) of another build."""
    inst = {} if inst is None else inst
    hist, rows = [], []
    for num, (kind, arg, snap) in enumerate(steps):
        if kind == "ret":
            name, prio, label = arg
            x = inst.setdefault(name, _instance(name))
            hist.append(_history_entry(num, x["retouch_params"], x["blendop_params"],
                                       prio, label))
        elif kind == "gamma":
            hist.append(_li(num, "gamma", GAMMA))
        else:
            hist.append(_li(num, arg, GAMMA))
        for name in snap or ():
            rows.append(_mask_entries_xml(inst.setdefault(name, _instance(name)), num))
    for name, mnum in orphans:
        rows.append(_mask_entries_xml(inst.setdefault(name, _instance(name)), mnum))
    doc = xmp_doc(hist, history_end=history_end).replace(
        "darktable:xmp_version=", STAMP + "darktable:xmp_version=", 1)
    if rows:
        doc = doc.replace("<rdf:Seq/>", "<rdf:Seq>\n" + "\n".join(rows) + "\n    </rdf:Seq>", 1)
    if iop_prios:
        doc = doc.replace('darktable:iop_order_version="4">',
                          'darktable:iop_order_version="4"\n   darktable:iop_order_list="'
                          + _iop_list(iop_prios) + '">', 1)
    return doc, inst


def _ids(x):
    return {int(b["mask_id"]) for b in x["brushes"]} | {int(x["group"]["mask_id"])}


def _parse(doc):
    hist = re.search(r"<darktable:history>(.*?)</darktable:history>", doc, re.S)[1]
    masks = re.search(r"<darktable:masks_history>(.*?)</darktable:masks_history>", doc, re.S)[1]
    entries = [import_retouch._attrs(li) for li in import_retouch._iter_rdf_li(hist)]
    rows = [import_retouch._attrs(li) for li in import_retouch._iter_rdf_li(masks)]
    end = int(re.search(r'darktable:history_end="(\d+)"', doc)[1])
    return entries, rows, end, masks


# The full history: yours (U), our film dust (F), a darkroom edit, our sensor
# dust (S), a negadoctor step, a redo step; F's forms also left at 38.
FULL = [("gamma", None, None),
        ("ret", ("U", 0, ""), ["U"]),
        ("ret", ("F", 1, FILM), ["U", "F"]),
        ("gamma", None, ["U", "F"]),
        ("ret", ("S", 2, SENSOR), ["U", "F", "S"]),
        ("op", "negadoctor", None),
        ("gamma", None, None)]


def test_remove_instances():
    print("remove_instances (pure)")
    doc, inst = build(FULL, history_end=6, orphans=[("F", 38)], iop_prios=(1, 2))
    new, info = rr.remove_instances(doc, LABELS)
    check("something removed", new is not None, info)
    if new is None:
        return
    entries, rows, end, masks = _parse(new)
    ops = [(e["operation"], e.get("multi_name", "")) for e in entries]
    check("history: ours gone, the rest in order",
          ops == [("gamma", ""), ("retouch", ""), ("gamma", ""), ("negadoctor", ""),
                  ("gamma", "")], ops)
    check("history renumbered 0..n-1", [int(e["num"]) for e in entries] == list(range(5)))
    check("history_end moved down by the 2 removed below it (6 -> 4)", end == 4, end)
    nums = {int(e["num"]) for e in entries}
    check("every form row names a step", all(int(r["mask_num"]) in nums for r in rows),
          sorted({r["mask_num"] for r in rows}))
    ids = {int(r["mask_id"]) for r in rows}
    check("none of our forms left (also not the orphaned ones)",
          not (ids & (_ids(inst["F"]) | _ids(inst["S"]))))
    by_num = {}
    for r in rows:
        by_num.setdefault(int(r["mask_num"]), set()).add(int(r["mask_id"]))
    check("your forms: filed under your step (1) and the darkroom edit's (3 -> 2)",
          by_num == {1: _ids(inst["U"]), 2: _ids(inst["U"])}, by_num)
    iop = re.search(r'darktable:iop_order_list="([^"]*)"', new)[1]
    check("iop_order_list: retouch,1 + retouch,2 gone, the base instance kept",
          "retouch,0" in iop and "retouch,1" not in iop and "retouch,2" not in iop)
    # rows dropped: step 2's 4 (U+F) + step 4's 6 (U+F+S), F's 2 out of step 3,
    # F's 2 orphans
    check("info", info["entries"] == 2 and info["by_label"] == {FILM: 1, SENSOR: 1}
          and info["forms"] == 14, info)
    check("the stamp is left to the CLI", rr.stamp(new) != new and STAMP in new)
    spots = import_retouch.decode_xmp_masks(new, import_retouch.DEFAULT_TRANSFORM, W, H,
                                            sensor_label=SENSOR)
    check("your retouch still decodes: one dot where you drew it",
          len(spots) == 1 and abs(spots[0]["cx"] - DOTS["U"][0]) < 1.5, spots)
    again, _info = rr.remove_instances(new, LABELS)
    check("a second run finds nothing", again is None)

    # only ours: the masks list empties into darktable's <rdf:Seq/>
    doc2, _inst = build([("gamma", None, None), ("ret", ("F", 0, FILM), ["F"]),
                         ("gamma", None, None)])
    new2, _info = rr.remove_instances(doc2, LABELS)
    entries2, rows2, end2, masks2 = _parse(new2)
    check("only ours: no form rows left, <rdf:Seq/>", not rows2 and "<rdf:Seq/>" in masks2)
    check("... the base instance's iop pair isn't touched, history 0..1, end 2",
          [int(e["num"]) for e in entries2] == [0, 1] and end2 == 2)

    # nothing of ours: unchanged
    doc3, _inst = build([("gamma", None, None), ("ret", ("U", 0, ""), ["U"])])
    check("no labelled instance -> None", rr.remove_instances(doc3, LABELS)[0] is None)


def test_keep_guard():
    print("a form a surviving entry still references stays")
    doc, inst = build([("gamma", None, None), ("ret", ("F", 0, FILM), ["F"]),
                       ("ret", ("U", 1, ""), ["F", "U"])])
    # make your instance reference our first brush too (never happens in
    # practice: each instance has its own forms) - the guard must keep it
    shared = int(inst["F"]["brushes"][0]["mask_id"])
    blob = bytearray(import_retouch._dt_decode_blob(inst["U"]["retouch_params"]))
    blob[44:48] = shared.to_bytes(4, "little", signed=True)   # slot 1's form id
    doc = doc.replace(inst["U"]["retouch_params"], detect_dust.dt_xmp_encode(bytes(blob)))
    new, _info = rr.remove_instances(doc, LABELS)
    _e, rows, _end, _m = _parse(new)
    ids = {int(r["mask_id"]) for r in rows}
    check("the shared brush kept, our group gone",
          shared in ids and int(inst["F"]["group"]["mask_id"]) not in ids)


def test_darktable_cli():
    print("darktable-cli renders")
    if not DT_CLI.is_file() or os.environ.get("NEGA_SKIP_DARKTABLE_CLI") == "1":
        print("  SKIP: darktable-cli not found (or NEGA_SKIP_DARKTABLE_CLI=1)")
        return
    tmp = Path(tempfile.mkdtemp(prefix="rm_retouch_dtcli_"))
    try:
        rng = np.random.default_rng(0)
        a = (np.full((H, W, 3), 90) + rng.integers(0, 6, (H, W, 3))).astype(np.uint8)
        for cx, cy in DOTS.values():
            a[int(cy) - 4:int(cy) + 4, int(cx) - 4:int(cx) + 4] = 250
        src = tmp / "probe.png"
        Image.fromarray(a).save(src)

        def dot(img, name):
            cx, cy = DOTS[name]
            return float(img[int(cy) - 4:int(cy) + 4, int(cx) - 4:int(cx) + 4].mean())

        steps = [s for s in FULL if s[0] != "op"]          # no negadoctor in a render
        full, inst = build(steps, orphans=[("F", 38)], iop_prios=(1, 2))
        only_u, _i = build([("gamma", None, None), ("ret", ("U", 0, ""), ["U"])], inst=inst)
        removed, _info = rr.remove_instances(full, LABELS)

        r_full = _render(src, full, tmp, "full")
        r_removed = _render(src, removed, tmp, "removed")
        r_u = _render(src, only_u, tmp, "only_u")
        if r_full is None or r_removed is None or r_u is None:
            check("darktable-cli rendered all three", False)
            return
        check("the test XMP heals all three dots",
              all(dot(r_full, n) < 150 for n in DOTS), {n: dot(r_full, n) for n in DOTS})
        check("after the removal: your dot healed, ours back",
              dot(r_removed, "U") < 150 and dot(r_removed, "F") > 240
              and dot(r_removed, "S") > 240, {n: dot(r_removed, n) for n in DOTS})
        diff = float(np.abs(r_removed - r_u).max())
        check("... the picture == the one with only your retouch", diff <= 1.0,
              f"max |diff| {diff}")

        # ours BEFORE yours (9 film-dust applies + sensor dust): your step moves
        # down 11 -> 1 and your forms must move with it. Left at 11 they'd name
        # no step and heal nothing. (Far enough: darktable-cli appends a few
        # default-module steps of its own to a PNG's history, so a stale row at
        # 2..4 would still land on one of those.)
        ours = [f"F{i}" for i in range(9)]
        steps2 = [("gamma", None, None)]
        for i, name in enumerate(ours):
            steps2.append(("ret", (name, i, FILM), ours[:i + 1]))
        steps2.append(("ret", ("S", 9, SENSOR), ours + ["S"]))
        steps2.append(("ret", ("U", 10, ""), ours + ["S", "U"]))
        before, _i = build(steps2, iop_prios=range(1, 11), inst=inst)
        removed2, _info = rr.remove_instances(before, LABELS)
        r_removed2 = _render(src, removed2, tmp, "removed2")
        check("ours before yours: your forms move down with your step and still heal",
              r_removed2 is not None and dot(r_removed2, "U") < 150
              and dot(r_removed2, "F") > 240 and dot(r_removed2, "S") > 240,
              r_removed2 is not None and {n: dot(r_removed2, n) for n in DOTS})

        stale = only_u.replace('darktable:mask_num="1"', 'darktable:mask_num="40"')
        r_stale = _render(src, stale, tmp, "stale")
        check("forms filed under a number no step has heal nothing (why we renumber)",
              r_stale is not None and dot(r_stale, "U") > 240,
              r_stale is not None and dot(r_stale, "U"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


STUBS = r"""
T = { prints = {}, logs = {}, reloaded = {}, actions = {} }
package.preload["darktable"] = function()
  local dt = { gettext = { gettext = function(s) return s end },
               configuration = { running_os = "windows" } }
  dt.print = function(s) T.prints[#T.prints + 1] = s end
  dt.register_event = function() end
  dt.destroy_event = function() end
  dt.gui = { selection = function() return T.selection end,
             libs = { image = {
               register_action = function(name, label, fn) T.actions[name] = fn end,
               destroy_action = function() end } } }
  return dt
end
package.preload["lib/dtutils"] = function()
  return { check_min_api_version = function() end }
end
package.preload["lib/dtutils.file"] = function()
  return { mkdir = function(p) return os.execute('mkdir "' .. p:gsub("/", "\\") .. '"') end,
           check_if_file_exists = function(p) local f = io.open(p) if f then f:close() end
                                                return f ~= nil end,
           sanitize_filename = function(s) return s end,
           rmdir = function() end }
end
package.preload["lib/dtutils.log"] = function()
  return { info = 1, warn = 2, error = 3, log_level = function() end,
           msg = function(l, ctx, m) T.logs[#T.logs + 1] = ctx .. ": " .. m end }
end
package.preload["lib/dtutils.debug"] = function() return {} end
os.getenv = function(k) if k == "TEMP" or k == "TMP" then return TMP end return nil end
function T.image(name, sidecar)
  local im = { filename = name, sidecar = sidecar }
  function im:apply_sidecar(p) T.reloaded[#T.reloaded + 1] = self.filename end
  return im
end
dofile(PLUGIN)
return "ok"
"""


def test_lua_action():
    print("AutoRetouch_Remove through lua54.dll (darktable stubbed, Python for real)")
    if not LUA_DLL.is_file():
        print(f"  SKIP: {LUA_DLL} not found")
        return
    tmp = Path(tempfile.mkdtemp(prefix="rm_retouch_lua_"))
    try:
        (tmp / "temp").mkdir()
        raws = tmp / "raws"
        raws.mkdir()
        docs = {
            "A.NEF": build(FULL, history_end=6, iop_prios=(1, 2))[0],        # yours + ours
            "B.NEF": build([("gamma", None, None), ("ret", ("U", 0, ""), ["U"])])[0],
            "C.NEF": build([("gamma", None, None), ("ret", ("F", 0, FILM), None),  # forms
                            ("op", "negadoctor", None)], orphans=[("F", 38)])[0],  # orphaned
        }
        for name, doc in docs.items():
            (raws / f"{name}.xmp").write_text(doc, encoding="utf-8", newline="")
        lua = Lua(LUA_DLL)
        lua.set("TMP", str(tmp / "temp").replace("\\", "/"))
        lua.set("PLUGIN", str(PKG / "auto_retouch.lua").replace("\\", "/"))
        lua.run(STUBS)
        lua.run("T.selection = {} return 'ok'")
        for name in docs:
            lua.set("NAME", name)
            lua.set("SIDECAR", str(raws / f"{name}.xmp"))     # darktable's own: backslashes
            lua.run("T.selection[#T.selection + 1] = T.image(NAME, SIDECAR) return 'ok'")
        lua.run("T.actions['AutoRetouch_Remove']() return 'ok'")

        out = lua.run("return table.concat(T.prints, '\\n')")
        reloaded = lua.run("return table.concat(T.reloaded, ',')").split(",")
        check("A + C reloaded, B (no retouch of ours) not", sorted(reloaded) == ["A.NEF", "C.NEF"],
              reloaded)
        xa = (raws / "A.NEF.xmp").read_text(encoding="utf-8")
        ea, ra, enda, _m = _parse(xa)
        check("A: only your retouch left, renumbered",
              [(e["operation"], e.get("multi_name", "")) for e in ea if e["operation"] == "retouch"]
              == [("retouch", "")] and [int(e["num"]) for e in ea] == list(range(5))
              and enda == 4)
        check("A: re-stamped for darktable's reload (new timestamp + history hash)",
              STAMP not in xa and "darktable:change_timestamp=" in xa
              and re.search(r'darktable:history_current_hash="[0-9a-f]{32}"', xa) is not None)
        check("B: byte for byte untouched",
              (raws / "B.NEF.xmp").read_text(encoding="utf-8") == docs["B.NEF"])
        ec, rc, endc, mc = _parse((raws / "C.NEF.xmp").read_text(encoding="utf-8"))
        check("C: no retouch, the orphaned forms gone too",
              all(e["operation"] != "retouch" for e in ec) and not rc and "<rdf:Seq/>" in mc
              and endc == 2)
        check("summary", "2 frame(s) cleaned (2 film dust, 1 sensor dust instance(s)" in out
              and "1 had none, 0 failed" in out, out)
        backups = list((tmp / "temp").glob("darktable_autoretouch_remove_*/backup/*"))
        check("originals of A + C backed up, byte for byte",
              sorted(p.name for p in backups) == ["1_A.NEF.xmp", "3_C.NEF.xmp"]
              and all(p.read_text(encoding="utf-8") == docs[p.name[2:-4]] for p in backups),
              [p.name for p in backups])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    test_remove_instances()
    test_keep_guard()
    test_darktable_cli()
    test_lua_action()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
