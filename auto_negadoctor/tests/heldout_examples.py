"""Look at the direct NN inversion's held-out misses — contact sheets of your
approved picture vs the picture a model that never saw the roll makes.

    uv run python auto_negadoctor/tests/heldout_examples.py ROLL[:STEM,STEM,...] [ROLL ...]
        [--clusters 3] [--factor 2] [--context 1] [--max-frames 8]
        [--current] [--base-preset NAME] [--config NAME|PATH] [--set KEY=VALUE ...]
        [--out DIR] [--tile-height 300]

For each roll it trains that roll's leave-one-roll-out model the way the
`inversion_nn_direct` trainer's cross-validation does (all OTHER colour look
rolls, same data, seeds and knobs: training is deterministic, so with the same
knobs it is exactly that session's fold model and gives its numbers), predicts
the roll's frames and scores them with the trainer's picture metric (histogram
EMD vs your approved picture over your crop). Then it draws sheets: your
approved picture on top, the held-out model's below, each frame captioned with
its error and how much brighter / darker the model's picture is (mean luma, of
255). `--current` adds a third row: the base preset's own model, which (when
it was trained on this roll) has SEEN the roll — the in-sample contrast.

Which frames: given `ROLL:STEM,…`, exactly those (one sheet). Otherwise the
worst ones: frames with an error >= `--factor` x the roll's median, grouped
into runs of neighbouring frames (a run is usually one scene), runs a few good
frames apart merged, ranked by their worst frame; the top `--clusters` each get
a sheet with `--context` neighbours on each side (at most `--max-frames`
frames, kept around the worst one). When no frame reaches the factor, the
single worst frame is shown.

Knobs: the trainer's defaults (nn_direct.TRAIN_DEFAULTS); `--config` takes the
`fit` knobs of a calibration config (a name in tests/calibrations/configs/, or
a path — a recorded session's config.json reproduces that session's folds);
`--set KEY=VALUE` (repeatable, VALUE read as JSON when it parses) overrides
one, e.g. `--set spatial=1`, `--set hidden=16`, `--set seed=1`. The base
preset (whose vignette / film base / crop feed the model; flag > the config's
`base_preset` > presets/active.txt > `default`) is applied as $NEGA_PRESET
before the analysis is imported, like run_calibration does.

Colour look rolls only (B&W rolls have no network — their look is the B&W
prior alone). The sheets are YOUR photos: they go to a temp folder
(%TEMP%/negadoctor_heldout_examples/<date_time>/) unless `--out` says
otherwise — never into the repo. Next to them, `errors_<roll>.txt` lists every
frame's held-out error. Needs the torch stack (`uv sync --group nn`).
"""
import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
CONFIGS_DIR = HERE / "calibrations" / "configs"
ACTIVE_FILE = PKG / "presets" / "active.txt"

BG = (40, 40, 40)
FG = (235, 235, 235)
DIM = (200, 200, 200)
BAD = (255, 120, 100)
GOOD = (170, 220, 170)
LUMA_W = (0.2126, 0.7152, 0.0722)
PAD, HEAD, CAP = 12, 44, 46       # sheet layout (px): gap, title band, caption band
LABEL_W = 170                     # the row labels' column on the right


# ---------------------------------------------------------------------------
# Pure helpers (fixture-free tests: tests/test_heldout_examples.py)
# ---------------------------------------------------------------------------

def parse_target(arg):
    """'ROLL' -> (ROLL, None); 'ROLL:S1,S2' -> (ROLL, ['S1', 'S2'])."""
    roll, sep, stems = arg.partition(":")
    if not roll:
        raise ValueError(f"{arg!r}: no roll id")
    if not sep:
        return roll, None
    got = [s.strip() for s in stems.split(",") if s.strip()]
    if not got:
        raise ValueError(f"{arg!r}: no frames after ':'")
    return roll, got


def parse_set(items):
    """['k=v', …] -> {k: v}; v read as JSON when it parses, else the string."""
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k.strip():
            raise ValueError(f"--set {it!r}: expected KEY=VALUE")
        try:
            out[k.strip()] = json.loads(v)
        except ValueError:
            out[k.strip()] = v
    return out


def pick_clusters(stems, errors, factor=2.0, n=3, context=1, max_frames=8):
    """The roll's worst runs of neighbouring frames, as sheets to draw.

    stems: the roll's frames in roll order; errors: their errors (same order).
    A frame is bad at >= factor x the median error; runs of bad frames at most
    2·context good frames apart are merged (their context frames would touch);
    groups are ranked by their worst error. Returns up to `n` dicts {stems,
    worst, max_error}: each group + `context` neighbours on each side, at most
    `max_frames` frames, kept around the worst frame."""
    if len(stems) != len(errors):
        raise ValueError("stems and errors differ in length")
    if not stems:
        return []
    med = statistics.median(errors)
    bad = [i for i, e in enumerate(errors) if e >= factor * med]
    if not bad:
        bad = [max(range(len(errors)), key=lambda i: errors[i])]
    groups = [[bad[0]]]
    for i in bad[1:]:
        if i - groups[-1][-1] - 1 <= 2 * context:
            groups[-1].append(i)
        else:
            groups.append([i])
    out = []
    for g in groups:
        worst = max(g, key=lambda i: errors[i])
        lo, hi = max(0, g[0] - context), min(len(stems) - 1, g[-1] + context)
        cap = max(1, int(max_frames))
        if hi - lo + 1 > cap:
            lo = max(lo, min(worst - (cap - 1) // 2, hi - cap + 1))
            hi = lo + cap - 1
        out.append({"stems": list(stems[lo:hi + 1]), "worst": stems[worst],
                    "max_error": float(errors[worst]),
                    "sum_error": float(sum(errors[i] for i in g))})
    out.sort(key=lambda c: (-c["max_error"], -c["sum_error"]))
    for c in out:
        del c["sum_error"]
    return out[:max(0, int(n))]


def mean_luma(im):
    """Mean Rec.709 luma of an RGB PIL image / array, 0–255."""
    a = np.asarray(im, np.float64)[..., :3]
    return float((a @ np.array(LUMA_W)).mean())


def _font(size, bold=False):
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold
                 else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def compose_sheet(title, row_labels, columns, tile_h=300):
    """One contact sheet: a title band, then one row per `row_labels` entry.

    columns: [{"stem", "images": [PIL per row], "captions": [[(text, rgb), …]
    per row]}]; each image is scaled to `tile_h` high. The stem is written
    under the first row's tile, a row's captions under its tile (≤ 2 lines).
    Returns an RGB PIL image."""
    font, font_b = _font(15), _font(17, bold=True)
    nrows = len(row_labels)
    cols = []
    for c in columns:
        if len(c["images"]) != nrows:
            raise ValueError(f"{c.get('stem')}: {len(c['images'])} images for "
                             f"{nrows} rows")
        im0 = c["images"][0]
        size = (max(1, round(im0.width * tile_h / im0.height)), tile_h)
        cols.append((c, [im.convert("RGB").resize(size, Image.LANCZOS)
                         for im in c["images"]]))
    width = PAD + sum(t[0].width + PAD for _c, t in cols)
    height = HEAD + nrows * (tile_h + CAP) + PAD
    sheet = Image.new("RGB", (width + LABEL_W, height), BG)
    d = ImageDraw.Draw(sheet)
    d.text((PAD, 12), title, fill=FG, font=font_b)
    for r, label in enumerate(row_labels):
        d.text((width + 8, HEAD + r * (tile_h + CAP) + tile_h // 2 - 10), label,
               fill=FG, font=font)
    x = PAD
    for c, tiles in cols:
        for r, tile in enumerate(tiles):
            y = HEAD + r * (tile_h + CAP)
            sheet.paste(tile, (x, y))
            caps = list((c.get("captions") or [[]] * nrows)[r] or [])
            if r == 0:
                caps = [(c["stem"], FG)] + caps
            for k, (text, rgb) in enumerate(caps[:2]):
                d.text((x, y + tile_h + 4 + 19 * k), text, fill=rgb, font=font)
        x += tiles[0].width + PAD
    return sheet


def model_captions(error, median, d_luma, factor=2.0):
    """The two caption lines under a model's tile."""
    bad = error >= factor * median
    return [(f"error {error:.3f}{'  ◄ worst' if bad else ''}", BAD if bad else GOOD),
            (f"{'brighter' if d_luma > 0 else 'darker'} by {abs(d_luma):.0f}/255", DIM)]


# ---------------------------------------------------------------------------
# The base preset — set before the analysis is imported
# ---------------------------------------------------------------------------

def _active_entry():
    """presets/active.txt's entry (its first line that is not blank or a `#`
    comment), or None. Mirrors auto_negadoctor.read_active_preset, which can't
    be imported yet: $NEGA_PRESET must be set first."""
    if not ACTIVE_FILE.is_file():
        return None
    for raw in ACTIVE_FILE.read_text(encoding="utf-8-sig").splitlines():
        entry = raw.strip()
        if entry and not entry.startswith("#"):
            return entry
    return None


def _config_fit(ref):
    """The `fit` knobs of a calibration config: a name in configs/ or a path."""
    if not ref:
        return {}
    p = Path(ref)
    if not p.is_file():
        p = CONFIGS_DIR / (ref if ref.endswith(".json") else f"{ref}.json")
    if not p.is_file():
        raise SystemExit(f"--config {ref!r}: no such config (a name in {CONFIGS_DIR} "
                         "or a path to a config.json)")
    return dict(json.loads(p.read_text(encoding="utf-8")).get("fit") or {})


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

def _shown_vignettes(rqt, roll):
    """{stem: the vignette correction your approved picture was seen with}:
    the `shown` record's, else the stored session's (the GT look's session)."""
    out = dict(rqt.gt_shown_vignettes(roll["fixtures"]))
    for stem, g in rqt._load_ground_truth(roll["fixtures"]).items():
        if stem in out:
            continue
        ann = roll["dir"] / g["session"] / f"{stem}_annotations.json"
        out[stem] = (rqt._debug_json(ann) or {}).get("vignette")
    return out


def run(args):
    fit = _config_fit(args.config)
    fit.update(parse_set(args.set))
    preset = (args.base_preset or fit.get("base_preset") or _active_entry()
              or "default")
    if preset.lower().startswith("nn:"):
        raise SystemExit(f"{preset!r}: not a preset (spec 07's nn: entries are gone)")
    os.environ["NEGA_PRESET"] = preset
    sys.path[:0] = [str(PKG), str(HERE), str(PKG.parent / "common")]
    import auto_negadoctor as an           # noqa: PLC0415 (after NEGA_PRESET)
    import nega_model as nm                # noqa: PLC0415
    import nn_direct_dataset as ndd        # noqa: PLC0415
    import nn_direct_train as ndt          # noqa: PLC0415
    import run_quality_tests as rqt        # noqa: PLC0415

    targets = [parse_target(t) for t in args.rolls]
    rolls = {r["id"]: r for r in rqt.discover_rolls(gt="look")}
    for rid, _s in targets:
        if rid not in rolls:
            raise SystemExit(f"roll {rid!r} is not a look ground-truth roll with "
                             f"local TIFFs; these are: {', '.join(sorted(rolls))}")
    fit["base_preset"] = preset
    o = ndt.resolve_opts(fit)
    clip = float(o["tolerances"]["clip_max_frac"])
    out_dir = Path(args.out) if args.out else (
        Path(tempfile.gettempdir()) / "negadoctor_heldout_examples"
        / time.strftime("%Y-%m-%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        if args.verbose or "member" not in msg or "trained in" in msg:
            print(msg, flush=True)

    print(f"base preset {preset}; knobs: hidden {list(o['hidden'])}, spatial "
          f"{int(o['spatial'])}, seed {o['seed']}, {o['ensemble']} members, "
          f"{o['epochs']} epochs, device {o['device']}", flush=True)
    datasets = [ndd.load_roll(r, o["base_preset"], log) for r in rolls.values()]
    col = [ds for ds in datasets if len(ds["stems"]) and not ds["bw"]]
    by_roll = {ds["roll"]: ds for ds in col}
    for rid, _s in targets:
        if rid not in by_roll:
            raise SystemExit(f"roll {rid!r} is black & white (or has no look GT "
                             "frames): B&W rolls have no network — their look is "
                             "the B&W prior alone")
    data = ndt.Data(col, 1 + o["jitter_views"], spatial=o["spatial"])
    td = ndt._net().TorchData(data, o["device"])
    all_idx = list(range(data.n))
    seen_by_current = _trained_on(an) if args.current else ()
    written = []
    for held, want in targets:
        tr = [i for i in all_idx if data.rolls[i] != held]
        te = [i for i in all_idx if data.rolls[i] == held]
        print(f"\n{held}: training its held-out model on {len(tr)} frames of "
              f"{len(data.roll_ids) - 1} other roll(s)…", flush=True)
        t0 = time.perf_counter()
        model, _curves = ndt.build_model(data, td, tr, o, log, te, f" {held}")
        params = ndt.predict(model, data, te)
        recs = ndt.score_frames(data, te, params, clip)
        stems = [data.stems[i] for i in te]
        err = {r["stem"]: r["total"] for r in recs}
        med = statistics.median(err.values())
        cur = None
        if args.current:
            cur = {r["stem"]: r["total"] for r in ndt.score_frames(
                data, te, [data.base[i] for i in te], clip)}
        print(f"{held}: held-out median error {med:.4f} ({len(te)} frames, "
              f"{time.perf_counter() - t0:.0f} s)"
              + (f"; the current model (in-sample) {statistics.median(cur.values()):.4f}"
                 if cur else ""), flush=True)
        lines = [f"# {held}: held-out error per frame (median {med:.4f}); base "
                 f"preset {preset}" + ("; current = the base preset's own model"
                                       if cur else "")]
        lines += [f"{s}\t{err[s]:.4f}" + (f"\t{cur[s]:.4f}" if cur else "")
                  for s in stems]
        (out_dir / f"errors_{held}.txt").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")
        if want:
            missing = [s for s in want if s not in err]
            if missing:
                print(f"  not look GT frames of {held}: {', '.join(missing)} — skipped")
            sheets = [{"stems": [s for s in want if s in err]}] if len(missing) < len(want) else []
        else:
            sheets = pick_clusters(stems, [err[s] for s in stems], args.factor,
                                   args.clusters, args.context, args.max_frames)
        ds, roll = by_roll[held], rolls[held]
        vig = _shown_vignettes(rqt, roll)
        # a film-scanner roll: the banding fix your picture was shown with
        bands = {s: b["bands"] for s, b in rqt.gt_shown_banding(roll["fixtures"]).items()}
        k_of = {data.stems[i]: k for k, i in enumerate(te)}
        for sh in sheets:
            columns = []
            for s in sh["stems"]:
                k = k_of[s]
                i, j = te[k], ds["stems"].index(s)
                lin = an.load_frame(str(roll["dir"] / f"{s}.tif"), vig.get(s),
                                    bands.get(s))[1]
                h, w = lin.shape[:2]
                l, t, r, b = (int(v) for v in ds["score_border"][j])
                crop = np.ascontiguousarray(lin[t:h - b, l:w - r])

                def render(p, crop=crop):
                    return Image.fromarray(nm.render_negadoctor_srgb8(crop, p))
                gt_im = render(data.gt[i])
                ims, caps = [gt_im], [[]]
                rows = [(params[k], err[s])]
                if cur:
                    rows.append((data.base[i], cur[s]))
                for p, e in rows:
                    im = render(p)
                    ims.append(im)
                    caps.append(model_captions(e, med, mean_luma(im) - mean_luma(gt_im),
                                               args.factor))
                columns.append({"stem": s, "images": ims, "captions": caps})
            labels = ["your approved\npicture", "held-out model\n(never saw\nthis roll)"]
            if cur:
                labels.append("current model\n(saw this roll)" if held in seen_by_current
                              else "current model")
            sheet = compose_sheet(
                f"Roll {held} — held-out median error {med:.3f} (the model never "
                "saw this roll)", labels, columns, args.tile_height)
            name = (f"heldout_{held}_{sh['stems'][0]}"
                    + (f"-{sh['stems'][-1]}" if len(sh["stems"]) > 1 else "") + ".png")
            sheet.save(out_dir / name)
            written.append(out_dir / name)
            print(f"  {', '.join(f'{s} {err[s]:.3f}' for s in sh['stems'])}"
                  f"\n  -> {out_dir / name}", flush=True)
    print(f"\n{len(written)} sheet(s) + the per-frame errors in {out_dir}")
    return written


def _trained_on(an):
    """The rolls the base preset's direct model was trained on (its model.json
    `trained_on_rolls`), or () when unknown."""
    try:
        import nn_direct as nd     # noqa: PLC0415
        meta = nd.model_meta(an.DEFAULT_TUNING.INVERSION_NN_MODEL)
    except Exception:              # noqa: BLE001
        return ()
    return tuple(meta.get("trained_on_rolls") or ())


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Contact sheets of the direct NN inversion's held-out misses: "
                    "your approved picture vs a model that never saw the roll.")
    ap.add_argument("rolls", nargs="+", metavar="ROLL[:STEM,…]",
                    help="a colour look GT roll; with :STEM,… exactly those frames")
    ap.add_argument("--clusters", type=int, default=3,
                    help="sheets per roll when no frames are given (default 3)")
    ap.add_argument("--factor", type=float, default=2.0,
                    help="a frame is a miss at >= this x the roll's median (default 2)")
    ap.add_argument("--context", type=int, default=1,
                    help="neighbours shown on each side of a run (default 1)")
    ap.add_argument("--max-frames", type=int, default=8,
                    help="frames per sheet at most (default 8)")
    ap.add_argument("--current", action="store_true",
                    help="add a row: the base preset's own model")
    ap.add_argument("--base-preset", default=None,
                    help="default: the config's, else presets/active.txt")
    ap.add_argument("--config", default=None,
                    help="take the trainer knobs from this calibration config")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one trainer knob (repeatable)")
    ap.add_argument("--out", default=None, help="output folder (default: a temp one)")
    ap.add_argument("--tile-height", type=int, default=300)
    ap.add_argument("--verbose", action="store_true", help="print every training line")
    args = ap.parse_args(argv)
    try:
        for t in args.rolls:
            parse_target(t)
        parse_set(args.set)
    except ValueError as e:
        ap.error(str(e))
    run(args)


if __name__ == "__main__":
    main()
