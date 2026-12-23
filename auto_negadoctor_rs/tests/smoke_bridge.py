"""Smoke test for the Rust debug UI.

Runs the real `nega-debug --analyze --annotate-apply` path on a tiny synthetic
TIFF roll: Rust runs the analysis, writes the session, opens the Rust UI (which
auto-closes through the test hook `NEGA_UI_AUTOCLOSE=apply`) and writes its
hand-off files. Then compares the Rust outputs with Python's own debug UI on the
same session, and checks the read-only ground-truth-session behaviour (temp
working copy, hand-off files in the chosen folder, GT files untouched).

Run from the repo root:
    uv run python auto_negadoctor_rs/tests/smoke_bridge.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "auto_negadoctor_rs" / "target" / "release" / ("nega-debug.exe" if os.name == "nt" else "nega-debug")
PRESET = "chain_12Dec2026"
FAILED = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILED.append(msg)


def write_tiff(path, lin):
    bgr = cv2.cvtColor(lin.astype(np.float32), cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(path), bgr), path


def write_roll(folder, n=2, w=480, h=360):
    """Orange-base colour roll: a dense ramp scene inside a bright orange
    rebate and a dark holder border (the chain_12Dec2026 crop model gives a
    valid crop on 480x360 frames at scene brightness 0.93)."""
    tint = np.array([1.30, 0.76, 0.40], dtype=np.float32)
    tifs = []
    for i in range(n):
        lin = np.empty((h, w, 3), dtype=np.float32)
        lin[:] = tint
        ramp = np.linspace(0.25, 0.78, w, dtype=np.float32)[None, :, None]
        scene = np.broadcast_to(tint[None, None, :] * ramp * 0.93, (h, w, 3)).copy()
        y0, y1, x0, x1 = 60, 300, 70, 410
        lin[y0:y1, x0:x1] = scene[y0:y1, x0:x1]
        for k in range(8):
            yy = y0 + int((y1 - y0) * (k + 1) / 9)
            lin[yy:yy + 3, x0:x1] *= 0.7
        lin[:15, :] = 0.001
        lin[-15:, :] = 0.001
        lin[:, :15] = 0.001
        lin[:, -15:] = 0.001
        p = folder / f"SYN_{i:04d}.tif"
        write_tiff(p, lin)
        tifs.append(p)
    lines = []
    for p in tifs:
        lines.append(f"{p.stem}|exposure=0.008000|aperture=8.000000|iso=100.000000"
                     f"|focal=60.000000|camera=NIKON D750|lens=Test 60mm")
    (folder / "exif_params.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tifs


def run_rust_bridge(roll, log_path, autoclose="apply", tifs=None):
    """Run the Rust UI's own --analyze --annotate-apply flow (no Python bridge)."""
    if tifs is None:
        tifs = [roll / "SYN_0000.tif", roll / "SYN_0001.tif"]
    env = dict(os.environ)
    env["NEGA_UI_AUTOCLOSE"] = autoclose
    cmd = [str(RUST), "--analyze", "--annotate-apply",
           "--preset", PRESET] + [str(p) for p in tifs]
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    log_path.write_text(r.stdout + r.stderr, encoding="utf-8")
    return r


def write_bw_roll(folder, n=3, w=480, h=360):
    """Grey-base B&W roll (3 frames): same layout as write_roll; the film-type
    detection picks B&W and the mono crop model nn_crop_bw_10Dec2026 runs."""
    tint = np.array([0.8075, 0.782, 0.765], dtype=np.float32)
    tifs = []
    for i in range(n):
        lin = np.empty((h, w, 3), dtype=np.float32)
        lin[:] = tint
        ramp = np.linspace(0.25, 0.78, w, dtype=np.float32)[None, :, None]
        scene = np.broadcast_to(tint[None, None, :] * ramp * 0.93, (h, w, 3)).copy()
        y0, y1, x0, x1 = 60, 300, 70, 410
        lin[y0:y1, x0:x1] = scene[y0:y1, x0:x1]
        for k in range(8):
            yy = y0 + int((y1 - y0) * (k + 1) / 9)
            lin[yy:yy + 3, x0:x1] *= 0.7
        lin[:15, :] = 0.001
        lin[-15:, :] = 0.001
        lin[:, :15] = 0.001
        lin[:, -15:] = 0.001
        p = folder / f"BWS_{i:04d}.tif"
        write_tiff(p, lin)
        tifs.append(p)
    lines = []
    for p in tifs:
        lines.append(f"{p.stem}|exposure=0.008000|aperture=8.000000|iso=100.000000"
                     f"|focal=60.000000|camera=NIKON D750|lens=Test 60mm")
    (folder / "exif_params.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tifs


def paint_wide_rebate(roll, y0=40, x0=180):
    """Overwrite both roll TIFFs with a deliberately WIDE base-coloured rebate
    on the left (Y partial change makes the top edge's wide-rebate check fire;
    base tint chosen so the clamped film-base hue stays on the band's colour)."""
    tint = np.array([0.95, 0.558, 0.291], dtype=np.float32)
    w, h = 480, 360
    for p in sorted(roll.glob("SYN_*.tif")):
        im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        lin = np.empty_like(rgb)
        lin[:] = tint
        ramp = np.linspace(0.25, 0.78, w, dtype=np.float32)[None, :, None]
        scene = np.broadcast_to(
            np.array([1.30, 0.76, 0.40], np.float32)[None, None, :] * ramp * 0.93,
            (h, w, 3)).copy()
        lin[y0:300, x0:410] = scene[y0:300, x0:410]
        for k in range(8):
            yy = y0 + int((300 - y0) * (k + 1) / 9)
            lin[yy:yy + 3, x0:410] *= 0.7
        lin[:15, :] = 0.001
        lin[-15:, :] = 0.001
        lin[:, :15] = 0.001
        lin[:, -15:] = 0.001
        cv2.imwrite(str(p), cv2.cvtColor(lin, cv2.COLOR_RGB2BGR))


def python_reference(src, dst):
    """Python debug UI's own applied_results / debug_report for the session."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(ROOT / "auto_negadoctor"))
    sys.path.insert(0, str(ROOT))
    import debug_ui
    ui = debug_ui.NegadoctorDebugUI(str(dst))
    ui.write_apply_results()
    ui._write_banding_results([img for img in ui.images if img.get("params")])
    ui._write_debug_report()
    ui._destroy()


def strip_volatile(lines):
    return [("Generated: X" if l.startswith("Generated:") else
             "Export dir: X" if l.startswith("Export dir:") else l)
            for l in lines]


def edit_parity(roll, tmp, ui_edit, label):
    """One edit mode (crop / film base / global base): Python debug UI writes
    the annotations + applied results; Rust opens a copy with the same
    annotations and applies. Checks applied_results equal and the annotation
    `shown` params equal (the Phase-2 direct-NN repredict parity)."""
    py = tmp / f"py_{label}"
    rs = tmp / f"rs_{label}"
    for d in (py, rs):
        shutil.copytree(roll, d)
        for fn in list(d.glob("*_annotations.json")) + [
            d / "applied_results.txt", d / "debug_report.txt", d / "close_choices.txt"
        ]:
            if fn.exists():
                fn.unlink()
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, str(ROOT / "auto_negadoctor"))
    sys.path.insert(0, str(ROOT))
    import debug_ui
    ui = debug_ui.NegadoctorDebugUI(str(py))
    ui_edit(ui)
    for img in ui.images:
        ui._auto_save(img["stem"])
    ui.write_apply_results()
    ui._write_debug_report()
    ui._destroy()
    for p in py.glob("*_annotations.json"):
        shutil.copy2(p, rs / p.name)
    env = dict(os.environ)
    env.pop("NEGA_UI_AUTOCLOSE", None)
    env["NEGA_UI_AUTOCLOSE"] = "apply"
    r = subprocess.run([str(RUST), str(rs), "--apply"], env=env,
                       capture_output=True, text=True)
    check(r.returncode == 0, f"{label}: Rust UI apply exit 0 (got {r.returncode})")
    a = (py / "applied_results.txt").read_text(encoding="utf-8").splitlines()
    b = (rs / "applied_results.txt").read_text(encoding="utf-8").splitlines()
    check(a == b, f"{label}: applied_results equals Python's")
    for stem in ("SYN_0000", "SYN_0001"):
        ap = json.loads((py / f"{stem}_annotations.json").read_text(encoding="utf-8"))
        ar = json.loads((rs / f"{stem}_annotations.json").read_text(encoding="utf-8"))
        sp, sr = ap["shown"]["params"], ar["shown"]["params"]
        md = 0.0
        for k in ("D_max", "offset", "black", "gamma", "soft_clip", "exposure"):
            md = max(md, abs(sp[k] - sr[k]))
        for k in ("wb_low", "wb_high", "Dmin"):
            md = max(md, max(abs(x - y) for x, y in zip(sp[k], sr[k])))
        check(md <= 1e-12, f"{label}: {stem} shown params match Python (maxdiff {md:.2e})")
        check(ap["shown"].get("crop") == ar["shown"].get("crop"),
              f"{label}: {stem} shown crop matches")


def film_base_parity(roll):
    """Film-base NN: Rust `--film-base-check` / `--film-base-predict` match the
    stored record and Python's model output (colour + B&W bias fallback)."""
    print("film-base NN: --film-base-check reproduces the stored model output")
    r = subprocess.run([str(RUST), "--film-base-check", str(roll)],
                       capture_output=True, text=True)
    check(r.returncode == 0 and "film-base check:" in r.stdout
          and r.stdout.strip().splitlines()[-1].endswith("OK"),
          "film-base-check OK (" + (r.stdout.strip().splitlines()[-1]
                                    if r.stdout.strip() else r.stderr.strip()) + ")")
    stored = None
    for p in sorted(roll.glob("*_debug_nega.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        nn = (j.get("film_base") or {}).get("nn")
        if nn:
            stored = nn
            break
    check(stored is not None, "stored film_base.nn record present")
    if stored is None:
        return
    r = subprocess.run([str(RUST), "--film-base-predict", str(roll)],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"film-base-predict exit 0 (got {r.returncode})")
    if r.returncode != 0:
        print(r.stderr)
        return
    pred = json.loads(r.stdout)["film_base"]
    for k in ("winner_stem", "model", "cells", "bw", "rect"):
        check(pred[k] == stored[k], f"film-base {k} matches stored ({pred[k]})")
    for k in ("rgb_norm", "winner_rgb"):
        md = max(abs(x - y) for x, y in zip(pred[k], stored[k]))
        check(md <= 1e-6, f"film-base {k} maxdiff {md:.2e} <= 1e-6")
    check(abs(pred["mass"] - stored["mass"]) <= 1e-6,
          f"film-base mass maxdiff {abs(pred['mass'] - stored['mass']):.2e} <= 1e-6")

    print("film-base NN: --film-base-predict --bw 1 matches Python's B&W mode")
    sys.path.insert(0, str(ROOT / "auto_negadoctor"))
    import auto_negadoctor as an
    import film_base_nn as fbn
    frames, stems, factors = [], [], []
    for p in sorted(roll.glob("*_debug_nega.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        _enc, lin = an.load_frame(j["negative_path"], j.get("vignette"))
        fac = j["exif"]["exposure_factor"]
        frames.append(fbn.frame_pixels(lin, fac))
        stems.append(j["stem"])
        factors.append(fac)
    res_py = fbn.get_model(stored["model"]).predict_roll(
        frames, stems, factors, bw=True)
    r = subprocess.run([str(RUST), "--film-base-predict", str(roll), "--bw", "1"],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"film-base-predict --bw 1 exit 0 (got {r.returncode})")
    if r.returncode != 0:
        print(r.stderr)
        return
    pb = json.loads(r.stdout)["film_base"]
    check(pb["bw"] is True, "film-base --bw 1 reports bw true")
    check(pb["winner_stem"] == res_py["winner_stem"],
          f"B&W winner_stem matches Python ({pb['winner_stem']})")
    for k in ("rgb_norm", "winner_rgb"):
        md = max(abs(x - y) for x, y in zip(pb[k], res_py[k]))
        check(md <= 1e-6, f"B&W {k} maxdiff {md:.2e} <= 1e-6")
    check(abs(pb["mass"] - res_py["mass"]) <= 1e-6,
          f"B&W mass maxdiff {abs(pb['mass'] - res_py['mass']):.2e} <= 1e-6")


def crop_parity(roll, expect_model=None):
    """Crop NN: Rust `--crop-check` / `--crop-predict` reproduce the stored
    Python crop record (borders, margins, spread, sources, model)."""
    r = subprocess.run([str(RUST), "--crop-check", str(roll)],
                       capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    last = lines[-1] if lines else r.stderr.strip()
    check(r.returncode == 0 and last.endswith("OK"),
          f"crop-check OK ({last})")
    if expect_model:
        check(f"model: {expect_model}" in r.stdout,
              f"crop-check used model {expect_model}")
    md = 0.0
    for line in r.stdout.splitlines():
        if "margin maxdiff" in line:
            try:
                md = float(line.split("margin maxdiff")[1].strip().split(",")[0])
            except ValueError:
                pass
    check(md <= 1e-9, f"crop-check margin maxdiff {md:.2e} <= 1e-9")

    r = subprocess.run([str(RUST), "--crop-predict", str(roll)],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"crop-predict exit 0 (got {r.returncode})")
    if r.returncode != 0:
        print(r.stderr)
        return
    pred = json.loads(r.stdout)
    if expect_model:
        check(pred["model"] == expect_model,
              f"crop-predict model {pred['model']} == {expect_model}")
    stored = {}
    for p in sorted(roll.glob("*_debug_nega.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        stored[j["stem"]] = j
    check({f["stem"] for f in pred["frames"]} == set(stored),
          "crop-predict covers every frame")
    for f in pred["frames"]:
        j = stored.get(f["stem"], {})
        check(list(f["border"] or []) == list(j.get("border") or []),
              f"crop-predict {f['stem']} border matches stored")
        info = f["crop_nn"]
        sinfo = j.get("crop_nn") or {}
        check(info.get("source") == sinfo.get("source"),
              f"crop-predict {f['stem']} sources match stored ({info.get('source')})")
        for k in ("margins", "spread_p10_p90"):
            a = info.get(k) or []
            b = sinfo.get(k) or []
            md = max((abs(x - y) for x, y in zip(a, b)), default=0.0) if len(a) == len(b) else 1.0
            check(md <= 1e-9, f"crop-predict {f['stem']} {k} maxdiff {md:.2e} <= 1e-9")


def direct_pipeline_parity(tmp, ref_roll):
    """Rust `--analyze` runs the whole pipeline without Python: results and
    debug sessions match the Python analysis of the same roll; direct
    `--analyze --annotate-apply` writes applied_results like Python's flow."""
    print("direct Rust pipeline: --analyze matches Python's roll analysis")
    rs = tmp / "direct_roll"
    rs.mkdir()
    for p in ref_roll.glob("SYN_*.tif"):
        shutil.copy2(p, rs / p.name)
    shutil.copy2(ref_roll / "exif_params.txt", rs / "exif_params.txt")
    r = subprocess.run([str(RUST), "--analyze", "--preset", PRESET,
                        str(rs / "SYN_0000.tif"), str(rs / "SYN_0001.tif")],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"analyze exit 0 (got {r.returncode}: {r.stderr.strip()[:200]})")
    if r.returncode != 0:
        return

    def norm_results(path):
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VIGNETTE"):
                line = line.split("|params=")[0]  # zlib blob differs by compressor
            out.append(line)
        return out
    check(norm_results(rs / "negadoctor_results.txt")
          == norm_results(ref_roll / "negadoctor_results.txt"),
          "analyze negadoctor_results.txt matches Python (VIGNETTE gz blob aside)")

    def diff_num(a, b, path, diffs, tol=1e-6):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k in ("processing_time_s", "run_wall_time_s", "negative_path"):
                    continue
                if k not in a:
                    diffs.append(("missing_py", path + "/" + k, None, None))
                elif k not in b:
                    diffs.append(("missing_rs", path + "/" + k, None, None))
                else:
                    diff_num(a[k], b[k], path + "/" + k, diffs, tol)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append(("len", path, len(a), len(b)))
                return
            for i, (x, y) in enumerate(zip(a, b)):
                diff_num(x, y, f"{path}[{i}]", diffs, tol)
        elif (isinstance(a, (int, float)) and isinstance(b, (int, float))
              and not isinstance(a, bool) and not isinstance(b, bool)):
            if abs(a - b) > max(tol, 1e-9 * max(1.0, abs(a), abs(b))):
                diffs.append(("num", path, a, b))
        else:
            if a != b:
                diffs.append(("diff", path, a, b))

    for stem in ("SYN_0000", "SYN_0001"):
        py = json.loads((ref_roll / f"{stem}_debug_nega.json").read_text(encoding="utf-8"))
        rsj = json.loads((rs / f"{stem}_debug_nega.json").read_text(encoding="utf-8"))
        diffs = []
        diff_num(py, rsj, "", diffs)
        check(not diffs,
              f"analyze {stem} session matches Python "
              + (f"({diffs[0]})" if diffs else "(border/params/crop/orientation/constants)"))
        check(rsj.get("params_hex") == py.get("params_hex"),
              f"analyze {stem} params_hex matches Python")

    print("direct Rust pipeline: --analyze --annotate-apply flow")
    rd = tmp / "direct_apply"
    rd.mkdir()
    for p in ref_roll.glob("SYN_*.tif"):
        shutil.copy2(p, rd / p.name)
    shutil.copy2(ref_roll / "exif_params.txt", rd / "exif_params.txt")
    env = dict(os.environ)
    env["NEGA_UI_AUTOCLOSE"] = "apply"
    r = subprocess.run([str(RUST), "--analyze", "--annotate-apply",
                        str(rd / "SYN_0000.tif"), str(rd / "SYN_0001.tif")],
                       env=env, capture_output=True, text=True)
    check(r.returncode == 0 and "APPLIED_RESULTS_READY" in r.stdout,
          f"analyze --annotate-apply exit 0 + APPLIED_RESULTS_READY "
          f"(rc {r.returncode})")
    a = (ref_roll / "applied_results.txt").read_text(encoding="utf-8").splitlines()
    b = (rd / "applied_results.txt").read_text(encoding="utf-8").splitlines()
    check(a == b, "direct apply applied_results.txt equals Python flow's")
    ca = (ref_roll / "close_choices.txt").read_text(encoding="utf-8")
    cb = (rd / "close_choices.txt").read_text(encoding="utf-8")
    check(ca == cb, "direct apply close_choices.txt equals Python flow's")
    ra = strip_volatile((ref_roll / "debug_report.txt").read_text(encoding="utf-8").splitlines())
    rb = strip_volatile((rd / "debug_report.txt").read_text(encoding="utf-8").splitlines())
    ra = [l for l in ra if not l.startswith("Run wall time:")]
    rb = [l for l in rb if not l.startswith("Run wall time:")]
    check(ra == rb, "direct apply debug_report.txt equals Python flow's (timings aside)")


def write_scanner_roll(folder, scans):
    """A synthetic film-scanner roll (16-bit scanner TIFFs + downscaled float
    exports): an orange-rebate colour scene, a 7% main sensor stripe and a
    faint per-column pattern; no shutter time in the EXIF (film scanner)."""
    sys.path.insert(0, str(ROOT / "auto_negadoctor" / "tests"))
    import test_banding as tb
    scans.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    tint = np.array([1.30, 0.76, 0.40], dtype=np.float64)
    w, h = 960, 720
    tifs = []
    exif_lines, src_lines = [], []
    pat = None
    for i in range(4):
        lin = np.empty((h, w, 3), dtype=np.float64)
        lin[:] = tint
        ramp = np.linspace(0.25, 0.78, w, dtype=np.float64)[None, :, None]
        scene = np.broadcast_to(tint[None, None, :] * ramp * 0.93, (h, w, 3)).copy()
        y0, y1, x0, x1 = 120, 600, 140, 820
        vgrad = (0.78 + 0.34 * np.arange(h) / h)[:, None, None]
        scene = scene * vgrad
        lin[y0:y1, x0:x1] = scene[y0:y1, x0:x1]
        for k in range(8):
            yy = y0 + int((y1 - y0) * (k + 1) / 9)
            lin[yy:yy + 6, x0:x1] *= 0.7
        lin[:30, :] = 0.001
        lin[-30:, :] = 0.001
        lin[:, :30] = 0.001
        lin[:, -30:] = 0.001
        pos = 0.67 * w + (i - 1.5) * 1.7
        j = np.arange(w)
        ratio = 1.0 + tb.stripe((j - pos) / w)
        if pat is None:
            rng = np.random.default_rng(123)
            pat = (rng.uniform(0, 2 * np.pi, 3), rng.uniform(0, 2 * np.pi, 3),
                   np.array([[0.0040, 0.0030], [0.0038, 0.0032], [0.0042, 0.0028]]))
        ph1, ph2, amp = pat
        sm = np.stack([amp[c, 0] * np.sin(2 * np.pi * j / 19.0 + ph1[c])
                       + amp[c, 1] * np.sin(2 * np.pi * j / 43.0 + ph2[c])
                       for c in range(3)])
        img = lin * ratio[None, :, None] * np.exp(sm.T)[None, :, :]
        img[:, 300, 2] += 0.004
        src = scans / f"f{i:02d}.tif"
        cv2.imwrite(str(src), np.round(np.clip(img, 0, 1)[..., ::-1] * 65535).astype(np.uint16))
        exp = tb.dt_export(img, 480)
        p = folder / f"f{i:02d}.tif"
        cv2.imwrite(str(p), exp[..., ::-1].astype(np.float32))
        tifs.append(p)
        exif_lines.append(f"f{i:02d}|exposure=0.000000|aperture=8.000000|iso=100.000000")
        src_lines.append(f"f{i:02d}|{src}")
    (folder / "exif_params.txt").write_text("\n".join(exif_lines) + "\n", encoding="utf-8")
    (folder / "source_paths.txt").write_text("\n".join(src_lines) + "\n", encoding="utf-8")
    return tifs


def scanner_banding_parity(tmp):
    """Scanner-banding analysis: Rust `--analyze` produces the same banding_roll
    / banding records as Python's process_roll + scanner_banding (main stripe,
    faint per-column pattern, offsets, mirrored flags); the Rust apply flow
    writes the PATTERN hand-off lines + PFM mask files."""
    print("scanner banding: Rust --analyze matches Python's banding analysis")
    scans = tmp / "scanner_scans"
    exports = tmp / "scanner_roll"
    tifs = write_scanner_roll(exports, scans)
    sys.path.insert(0, str(ROOT / "auto_negadoctor"))
    sys.path.insert(0, str(ROOT))
    import auto_negadoctor as an
    import tuning as _tuning
    cfg = _tuning.load(PRESET)
    exif = an.parse_exif_params(str(exports / "exif_params.txt"))
    frames, roll = an.process_roll([str(p) for p in tifs], exif, cfg=cfg, bw_mode="auto")
    py_dir = tmp / "scanner_py"
    py_dir.mkdir()
    an.write_results(frames, roll, py_dir)
    an.write_debug_sessions(frames, roll, py_dir, wall_time_s=None, cfg=cfg, preset=PRESET)
    rs_dir = tmp / "scanner_rs"
    rs_dir.mkdir()
    for p in tifs:
        shutil.copy2(p, rs_dir / p.name)
    for nm in ("exif_params.txt", "source_paths.txt"):
        shutil.copy2(exports / nm, rs_dir / nm)
    r = subprocess.run([str(RUST), "--analyze", "--preset", PRESET]
                       + [str(rs_dir / p.name) for p in tifs],
                       capture_output=True, text=True)
    check(r.returncode == 0, f"scanner analyze exit 0 (got {r.returncode}: {r.stderr.strip()[:200]})")
    if r.returncode != 0:
        return
    check(not any("scanner-banding analysis is not ported" in ln for ln in r.stderr.splitlines()),
          "scanner analyze prints no unported-banding warning")

    def cmp_banding(a, b, path, diffs, tol=1e-4):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a:
                    diffs.append(("missing_py", path + "/" + k, None, None))
                elif k not in b:
                    diffs.append(("missing_rs", path + "/" + k, None, None))
                else:
                    cmp_banding(a[k], b[k], path + "/" + k, diffs, tol)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append(("len", path, len(a), len(b)))
                return
            for i, (x, y) in enumerate(zip(a, b)):
                cmp_banding(x, y, f"{path}[{i}]", diffs, tol)
        elif path.endswith("/corr") and isinstance(a, str) and isinstance(b, str):
            import base64
            aa = np.frombuffer(base64.b64decode(a), dtype="<f4").astype(float)
            bb = np.frombuffer(base64.b64decode(b), dtype="<f4").astype(float)
            if aa.shape != bb.shape or float(np.max(np.abs(aa - bb), initial=0.0)) > 1e-5:
                diffs.append(("corr", path, None, None))
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                and not isinstance(a, bool) and not isinstance(b, bool):
            if abs(a - b) > max(tol, 1e-7 * max(1.0, abs(a), abs(b))):
                diffs.append(("num", path, a, b))
        elif a != b:
            diffs.append(("diff", path, str(a)[:80], str(b)[:80]))

    for p in sorted(py_dir.glob("*_debug_nega.json")):
        py = json.loads(p.read_text(encoding="utf-8"))
        rs = json.loads((rs_dir / p.name).read_text(encoding="utf-8"))
        stem = py["stem"]
        check("banding_roll" in py and "banding_roll" in rs,
              f"scanner {stem}: banding_roll written by both")
        check(bool(py.get("banding")) and bool(rs.get("banding")),
              f"scanner {stem}: per-frame banding present")
        diffs = []
        cmp_banding(py.get("banding_roll"), rs.get("banding_roll"),
                    "banding_roll", diffs)
        cmp_banding(py.get("banding"), rs.get("banding"), "banding", diffs)
        check(not diffs, f"scanner {stem}: banding matches Python"
              + (f" ({diffs[0]})" if diffs else ""))
        pa = (py.get("banding") or [{}])[0].get("pattern") or {}
        check(len(pa.get("offsets") or []) >= 1 and pa.get("corr"),
              f"scanner {stem}: faint pattern + offset columns present")
        # parameters match within float noise (1-ulp scanner-file L differences)
        pp, pr = py["params"], rs["params"]
        md = max(abs(pp[k] - pr[k]) for k in
                 ("D_max", "offset", "black", "gamma", "soft_clip", "exposure"))
        md = max(md, max(abs(x - y) for x, y in zip(pp["Dmin"], pr["Dmin"])))
        md = max(md, max(abs(x - y) for x, y in zip(pp["wb_low"], pr["wb_low"])))
        md = max(md, max(abs(x - y) for x, y in zip(pp["wb_high"], pr["wb_high"])))
        check(md <= 1e-5, f"scanner {stem}: params match Python (maxdiff {md:.2e})")
        check(py.get("border") == rs.get("border"),
              f"scanner {stem}: crop border matches Python")

    # apply flow: banding_results.txt PATTERN lines + PFM mask files
    ap_dir = tmp / "scanner_apply"
    ap_dir.mkdir()
    for p in tifs:
        shutil.copy2(p, ap_dir / p.name)
    for nm in ("exif_params.txt", "source_paths.txt"):
        shutil.copy2(exports / nm, ap_dir / nm)
    env = dict(os.environ)
    env["NEGA_UI_AUTOCLOSE"] = "apply"
    r = subprocess.run([str(RUST), "--analyze", "--annotate-apply", "--preset", PRESET]
                       + [str(ap_dir / p.name) for p in tifs],
                       env=env, capture_output=True, text=True)
    check(r.returncode == 0 and "APPLIED_RESULTS_READY" in r.stdout,
          f"scanner apply flow exit 0 + APPLIED_RESULTS_READY (rc {r.returncode})")
    br = ap_dir / "banding_results.txt"
    check(br.is_file(), "scanner apply wrote banding_results.txt")
    if br.is_file():
        lines = br.read_text(encoding="utf-8").splitlines()
        check(len(lines) == 4 and all(l.startswith("PATTERN|") for l in lines),
              "banding_results.txt has 4 PATTERN lines")
        pfms = []
        for l in lines:
            parts = dict(x.split("=", 1) for x in l.split("|")[2:] if "=" in x)
            pfms.append(Path(parts.get("pfm", "")))
        check(all(p.is_file() and p.stat().st_size > 1000 for p in pfms),
              "every PATTERN line's PFM mask file exists")
        check(all(p.parent == scans for p in pfms),
              "PFM mask files sit next to the scanner files")


def reanalysis_gt_parity(tmp):
    """Preset re-analysis + film-type plumbing + Save as new GT session in the
    Rust UI: switching the preset re-runs the Rust pipeline (matching Python's
    analysis under the new preset), a GT session stays read-only and Save as new
    writes a new sibling session from the working copy."""
    print("Rust UI: preset re-analysis + Save as new GT session")
    sys.path.insert(0, str(ROOT / "auto_negadoctor"))
    sys.path.insert(0, str(ROOT))
    import auto_negadoctor as an
    import tuning as _tuning
    roll = tmp / "reanalysis_roll"
    roll.mkdir()
    tifs = write_roll(roll)
    cfg0 = _tuning.load(PRESET)
    exif = an.parse_exif_params(str(roll / "exif_params.txt"))
    frames, roll_info = an.process_roll([str(p) for p in tifs], exif, cfg=cfg0, bw_mode="auto")
    an.write_results(frames, roll_info, roll)
    an.write_debug_sessions(frames, roll_info, roll, wall_time_s=None, cfg=cfg0, preset=PRESET)
    cfg1 = _tuning.load("default")
    frames1, _r1 = an.process_roll([str(p) for p in tifs], exif, cfg=cfg1, bw_mode="auto")
    ref = {f["stem"]: f["params"] for f in frames1}
    env = dict(os.environ)
    env["NEGA_UI_AUTOCLOSE"] = "discard"
    env["NEGA_UI_AUTOSWITCH_PRESET"] = "default"
    r = subprocess.run([str(RUST), str(roll)], env=env, capture_output=True, text=True)
    check(r.returncode == 0, f"reanalysis UI exit 0 (got {r.returncode}: {r.stderr.strip()[:160]})")
    for stem in ("SYN_0000", "SYN_0001"):
        j = json.loads((roll / f"{stem}_debug_nega.json").read_text(encoding="utf-8"))
        check(j.get("preset") == "default", f"reanalysis {stem}: preset baked as default")
        p, rp = j["params"], ref[stem]
        md = max(abs(p[k] - rp[k]) for k in ("D_max", "offset", "black", "gamma", "soft_clip", "exposure"))
        md = max(md, max(abs(x - y) for x, y in zip(p["Dmin"], rp["Dmin"])))
        check(md <= 1e-6, f"reanalysis {stem}: params match Python default analysis (maxdiff {md:.2e})")
        ap = roll / f"{stem}_annotations.json"
        check(ap.is_file() and "shown" in json.loads(ap.read_text(encoding="utf-8")),
              f"reanalysis {stem}: annotations saved with shown record")

    # saved GT session with an override: Save as new keeps the old session and
    # writes a new sibling session from the working copy
    gt = roll / "gt_old"
    gt.mkdir()
    an.write_results(frames, roll_info, gt)
    an.write_debug_sessions(frames, roll_info, gt, wall_time_s=None, cfg=cfg0, preset=PRESET)
    for stem in ("SYN_0000", "SYN_0001"):
        f = next(x for x in frames if x["stem"] == stem)
        p = f["params"]
        ann = {"stem": stem, "patch_corrections": {}, "print_overrides": {}, "wb_overrides": {}, "patch_notes": {}}
        if stem == "SYN_0000":
            ann["print_overrides"] = {"black": {"applied": p["black"], "corrected": p["black"] + 0.03}}
        (gt / f"{stem}_annotations.json").write_text(json.dumps(ann, indent=2), encoding="utf-8")
    (gt / "gt_session.json").write_text(json.dumps({
        "reviewed": ["film_base", "crop", "look"], "saved": "2026-12-22T10:00:00",
        "frames": 2, "edited": 1, "from": "x/y"}), encoding="utf-8")
    old_files = {p.name: p.read_bytes() for p in gt.iterdir() if p.is_file()}
    env = dict(os.environ)
    env["NEGA_UI_AUTOCLOSE"] = "apply"
    env["NEGA_UI_AUTOSWITCH_PRESET"] = "default"
    env["NEGA_UI_TEST_SAVE_GT"] = "gt_saved_1"
    r = subprocess.run([str(RUST), str(gt), "--apply"], env=env, capture_output=True, text=True)
    check(r.returncode == 0, f"GT save-as-new UI exit 0 (got {r.returncode}: {r.stderr.strip()[:160]})")
    new_sess = roll / "gt_saved_1"
    check(new_sess.is_dir(), "Save as new wrote the sibling session folder")
    if new_sess.is_dir():
        files = {p.name for p in new_sess.iterdir()}
        for name in ("gt_session.json", "SYN_0000_debug_nega.json", "SYN_0001_debug_nega.json",
                     "SYN_0000_annotations.json", "SYN_0001_annotations.json"):
            check(name in files, f"Save as new session has {name}")
        man = json.loads((new_sess / "gt_session.json").read_text(encoding="utf-8"))
        check(man.get("from") == "reanalysis_roll/gt_old", f"manifest from = roll/old ({man.get('from')})")
        check(man.get("reviewed") == ["crop", "film_base", "look"], "manifest reviewed kinds kept")
        j = json.loads((new_sess / "SYN_0000_debug_nega.json").read_text(encoding="utf-8"))
        check(j.get("preset") == "default", "Save as new baked the switched preset")
        a = json.loads((new_sess / "SYN_0000_annotations.json").read_text(encoding="utf-8"))
        check("shown" in a, "Save as new annotation carries shown record")
    changed = [n for n, b in old_files.items() if (gt / n).read_bytes() != b]
    check(not changed, f"Save as new left the opened GT session untouched ({changed})")


def orientation_parity(roll, expect_model=None):
    """Orientation NN: Rust `--orientation-check` reproduces the stored
    orientation_nn suggestion (turn/quarters/p/conf/flag) on every frame."""
    r = subprocess.run([str(RUST), "--orientation-check", str(roll)],
                       capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    last = lines[-1] if lines else r.stderr.strip()
    check(r.returncode == 0 and last.endswith("OK"),
          f"orientation-check OK ({last})")
    if expect_model:
        check(f"model: {expect_model}" in r.stdout,
              f"orientation-check used model {expect_model}")


def main():
    if not RUST.is_file():
        print(f"Rust binary not found: {RUST}\n"
              "Build it with: cargo build --release --manifest-path auto_negadoctor_rs/Cargo.toml")
        return 2
    with tempfile.TemporaryDirectory(prefix="nega_rs_bridge_") as tmp:
        tmp = Path(tmp)
        roll = tmp / "roll"
        roll.mkdir()
        write_roll(roll)
        print("Rust UI: --analyze --annotate-apply (NEGA_UI_AUTOCLOSE=apply)")
        r = run_rust_bridge(roll, tmp / "bridge.log")
        log = (tmp / "bridge.log").read_text(encoding="utf-8")
        check(r.returncode == 0, f"bridge exit code 0 (got {r.returncode})")
        check("APPLIED_RESULTS_READY" in log, "bridge printed APPLIED_RESULTS_READY")
        check((roll / "close_choices.txt").read_text(encoding="utf-8").splitlines()
              == ["apply=1", "delete_temp=0"], "close_choices.txt apply=1 delete_temp=0")
        check((roll / "applied_results.txt").is_file(), "applied_results.txt written")
        check((roll / "debug_report.txt").is_file(), "debug_report.txt written")
        expected_stems = ["SYN_0000", "SYN_0001"]
        applied = (roll / "applied_results.txt").read_text(encoding="utf-8").splitlines()
        check([l.split("|")[1] for l in applied] == expected_stems,
              "applied_results covers both frames")
        ann0 = json.loads((roll / "SYN_0000_annotations.json").read_text(encoding="utf-8"))
        ann1 = json.loads((roll / "SYN_0001_annotations.json").read_text(encoding="utf-8"))
        check(ann0.get("print_overrides") == {} and ann1.get("print_overrides") == {},
              "untouched frames carry no print overrides")
        check("shown" in ann0 and "shown" in ann1, "annotations carry the shown record")

        print("compare Rust outputs with Python debug UI")
        py = tmp / "pyref"
        python_reference(roll, py)
        ra = (roll / "applied_results.txt").read_text(encoding="utf-8").splitlines()
        rb = (py / "applied_results.txt").read_text(encoding="utf-8").splitlines()
        check(ra == rb, "applied_results.txt equals Python's")
        rrep = strip_volatile((roll / "debug_report.txt").read_text(encoding="utf-8").splitlines())
        prep = strip_volatile((py / "debug_report.txt").read_text(encoding="utf-8").splitlines())
        check(rrep == prep, "debug_report.txt equals Python's (volatile lines normalized)")

        print("direct-NN repredict: --nn-check reproduces the stored params")
        r = subprocess.run([str(RUST), "--nn-check", str(roll)],
                           capture_output=True, text=True)
        check(r.returncode == 0 and "worst maxdiff" in r.stdout,
              f"nn-check exit 0 ({r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()})")
        worst = 0.0
        for line in r.stdout.splitlines():
            if "worst maxdiff" in line:
                worst = float(line.split("worst maxdiff")[1])
        check(worst <= 1e-12, f"nn-check worst maxdiff {worst:.2e} <= 1e-12")

        film_base_parity(roll)

        print("crop NN: --crop-check / --crop-predict reproduce the stored output")
        crop_parity(roll, "nn_crop_10Dec2026")

        print("crop NN: wide-rebate colour path (source 'wide rebate' + unsupported)")
        wide_roll = tmp / "wide_roll"
        wide_roll.mkdir()
        write_roll(wide_roll)
        paint_wide_rebate(wide_roll)
        r = run_rust_bridge(wide_roll, tmp / "wide.log")
        check(r.returncode == 0, f"wide-rebate roll UI exit 0 (got {r.returncode})")
        if r.returncode != 0:
            print((tmp / "wide.log").read_text(encoding="utf-8", errors="replace")[-1500:])
        else:
            saw = set()
            for p in wide_roll.glob("*_debug_nega.json"):
                j = json.loads(p.read_text(encoding="utf-8"))
                saw.update((j.get("crop_nn") or {}).get("source") or [])
            check("wide rebate" in saw, "wide-rebate source present (accepted branch)")
            check(any(str(s).startswith("nn (wide rebate") for s in saw),
                  "wide-rebate unsupported source present")
            crop_parity(wide_roll, "nn_crop_10Dec2026")
            orientation_parity(wide_roll, "nn_orient_12Dec2026")

        print("crop NN: mono model on a B&W roll")
        bw_roll = tmp / "bw_roll"
        bw_roll.mkdir()
        bw_tifs = write_bw_roll(bw_roll)
        r = run_rust_bridge(bw_roll, tmp / "bw.log", tifs=bw_tifs)
        check(r.returncode == 0, f"B&W roll UI exit 0 (got {r.returncode})")
        if r.returncode != 0:
            print((tmp / "bw.log").read_text(encoding="utf-8", errors="replace")[-1500:])
        else:
            crop_parity(bw_roll, "nn_crop_bw_10Dec2026")
            orientation_parity(bw_roll, "nn_orient_12Dec2026")

        print("orientation NN: --orientation-check reproduces stored suggestions")
        orientation_parity(roll, "nn_orient_12Dec2026")

        direct_pipeline_parity(tmp, roll)
        scanner_banding_parity(tmp)
        reanalysis_gt_parity(tmp)

        print("direct-NN repredict: corrected crop / film base / global base match Python")
        edit_parity(roll, tmp,
                    lambda ui: [ui.annotations[i["stem"]].__setitem__("crop_correction", [60, 50, 330, 230])
                                for i in ui.images], "crop")
        edit_parity(roll, tmp,
                    lambda ui: [ui.annotations[i["stem"]]["patch_corrections"].__setitem__("film_base", [16, 16, 120, 30])
                                for i in ui.images], "film_base")
        edit_parity(roll, tmp,
                    lambda ui: [i.__setitem__("global_base", {"winner_rgb": [1.25, 0.72, 0.38], "winner_factor": 1.0})
                                for i in ui.images], "global_base")

        print("saved GT session is read-only (working copy + hand-off in chosen folder)")
        gt = tmp / "gtroll"
        gtx = gt / "gt_x"
        gtx.mkdir(parents=True)
        for p in roll.glob("SYN_*.tif"):
            shutil.copy2(p, gt / p.name)
        shutil.copy2(roll / "exif_params.txt", gt / "exif_params.txt")
        for pat in ("SYN_*_debug_nega.json", "SYN_*_annotations.json"):
            for p in roll.glob(pat):
                shutil.copy2(p, gtx / p.name)
        shutil.copy2(roll / "negadoctor_results.txt", gtx / "negadoctor_results.txt")
        (gtx / "gt_session.json").write_text(json.dumps({
            "reviewed": ["crop", "film_base", "look"], "frames": 2,
            "saved": "2026-12-20T00:00:00"}), encoding="utf-8")
        for p in gtx.glob("*_debug_nega.json"):
            d = json.loads(p.read_text(encoding="utf-8"))
            d["negative_path"] = r"C:\does\not\exist\synth.tif"  # must relocate
            p.write_text(json.dumps(d, indent=2), encoding="utf-8")
        before = {p.name: p.read_bytes() for p in gtx.iterdir() if p.is_file()}
        env = dict(os.environ)
        env["NEGA_UI_AUTOCLOSE"] = "apply"
        r = subprocess.run([str(RUST), str(gtx), "--apply"], env=env,
                           capture_output=True, text=True)
        check(r.returncode == 0, f"GT session UI exit code 0 (got {r.returncode})")
        unchanged = all((gtx / name).read_bytes() == data
                        for name, data in before.items())
        check(unchanged, "GT files (settings, annotations, manifest) untouched")
        check((gtx / "applied_results.txt").is_file(), "hand-off applied_results.txt in GT folder")
        check((gtx / "close_choices.txt").is_file(), "hand-off close_choices.txt in GT folder")
        check(not (gtx / "debug_report.txt").exists(), "debug_report stayed out of the GT folder")
        work_root = Path(tempfile.gettempdir()) / "negadoctor_rs_gt_edit"
        leftovers = list(work_root.iterdir()) if work_root.is_dir() else []
        check(not leftovers, "working copy cleaned up")
        # negatives were relocated from the roll folder (one level up)
        out_png = tmp / "reloc.png"
        r = subprocess.run([str(RUST), "--render", str(gtx), "SYN_0000", str(out_png)],
                           capture_output=True, text=True)
        check(r.returncode == 0 and out_png.is_file(), "relocated negative renders")

    print("\nFAILED:" if FAILED else "\nALL PASSED")
    for f in FAILED:
        print("  -", f)
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
