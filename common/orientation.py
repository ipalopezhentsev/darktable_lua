"""Frame orientation — darktable's flip ("orientation") module: the code algebra,
the point / rect / pixel maps, the raw's EXIF orientation and the state file.
Shared by both plugins: auto_negadoctor reads, shows, records and applies
orientations with it; auto_retouch maps its dust masks between the export and
the raw through it (detect_dust._export_to_original / _original_to_export). Its
Lua twin (reading / writing the flip entries of an XMP) is common/dt_flip.lua.

darktable stores an orientation as one int32 CODE of three bits: FLIP_Y (1),
FLIP_X (2), SWAP_XY (4); -1 = "autodetect" = the image's own EXIF orientation.
For an input of W x H pixels the code maps a point by first mirroring the input
axes (FLIP_X: x -> W - x, FLIP_Y: y -> H - y), then swapping them (SWAP_XY:
(x, y) -> (y, x); the output is then H x W) — darktable's
dt_imageio_flip_buffers. So 5 (FLIP_Y | SWAP_XY) turns the picture 90°
clockwise, 6 counter-clockwise, 3 by 180°, and the codes with an odd number of
mirror bits flip it. (auto_negadoctor/tests/test_orientation.py proves these through
darktable-cli when it is installed.)

How a frame's orientation flows:
  * the analysis export is always taken at the frame's BASE orientation — what
    darktable had before auto_negadoctor ever turned it (the Lua side,
    dt_flip.lua, neutralizes our own flip entries for the export), so a
    turned frame is analysed unturned like the rest of the roll (the vignette's
    per-pixel envelope and the crop's roll guard need one geometry);
  * `orientation_state.txt` (Lua, per frame `stem|base=<code>|now=<code>`) says
    what that base is and what darktable shows now;
  * a frame's TURN is relative to its export: darktable's own turn is
    relative(base, now) (the "auto" turn), your marking replaces it;
  * on apply, the flip written is compose(base, turn) and the crop is mapped by
    the turn into that frame (darktable's crop runs after the flip).
"""
import struct
from pathlib import Path

FLIP_Y, FLIP_X, SWAP_XY = 1, 2, 4
AUTODETECT = -1
NONE = 0
CW, HALF, CCW = 5, 3, 6          # quarter turns as darktable codes
QUARTERS = (NONE, CW, HALF, CCW)  # 0, 1, 2, 3 quarter turns clockwise
STATE_FILE = "orientation_state.txt"


def _check(code):
    if code not in range(8):
        raise ValueError(f"orientation code {code!r}: expected 0..7")
    return code


def matrix(code):
    """2x2 integer matrix of `code` acting on centred (x, y) (y down): the
    mirror(s) first, then the swap."""
    _check(code)
    fx = -1 if code & FLIP_X else 1
    fy = -1 if code & FLIP_Y else 1
    return ((0, fy), (fx, 0)) if code & SWAP_XY else ((fx, 0), (0, fy))


def _mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2))
                 for i in range(2))


_BY_MATRIX = {matrix(c): c for c in range(8)}


def compose(first, then):
    """The code of applying `first`, then `then`."""
    return _BY_MATRIX[_mul(matrix(then), matrix(first))]


def inverse(code):
    m = matrix(code)
    return _BY_MATRIX[((m[0][0], m[1][0]), (m[0][1], m[1][1]))]  # orthogonal: transpose


def relative(base, now):
    """The turn r with now = compose(base, r): what darktable shows (`now`)
    relative to the frame as exported (`base`)."""
    return compose(inverse(base), now)


def turned(code, quarters):
    """`code` then `quarters` quarter turns clockwise (negative: counter-)."""
    for _i in range(quarters % 4):
        code = compose(code, CW)
    return code


def quarter_turns(code):
    """0..3 quarter turns clockwise, or None for a mirrored code."""
    return QUARTERS.index(code) if code in QUARTERS else None


def is_mirrored(code):
    return quarter_turns(code) is None


def describe(code):
    """Words for a turn relative to the scan."""
    q = quarter_turns(code)
    if q is not None:
        return ("as scanned", "turned 90° clockwise", "turned 180°",
                "turned 90° counter-clockwise")[q]
    return {FLIP_X: "mirrored left-right", FLIP_Y: "mirrored top-bottom",
            SWAP_XY: "mirrored on the diagonal",
            SWAP_XY | FLIP_X | FLIP_Y: "mirrored on the anti-diagonal"}[code]


def out_size(code, w, h):
    return (h, w) if code & SWAP_XY else (w, h)


def map_point(code, x, y, w, h):
    """A continuous point of a w x h input (pixel EDGES: 0..w) in the output."""
    if code & FLIP_X:
        x = w - x
    if code & FLIP_Y:
        y = h - y
    return (y, x) if code & SWAP_XY else (x, y)


def unmap_point(code, x, y, w, h):
    """The input point (w x h input) that `code` maps to output point (x, y)."""
    ow, oh = out_size(code, w, h)
    return map_point(inverse(code), x, y, ow, oh)


def map_rect(code, rect, w, h):
    """An [x, y, rw, rh] rect of a w x h input, in the output frame."""
    x, y, rw, rh = rect
    (ax, ay), (bx, by) = (map_point(code, x, y, w, h),
                          map_point(code, x + rw, y + rh, w, h))
    return [min(ax, bx), min(ay, by), abs(bx - ax), abs(by - ay)]


def map_positions(code, ltrb):
    """Normalized [left, top, right, bottom] edge positions in the unit square
    (darktable's crop params) in the output frame."""
    l, t, r, b = ltrb
    x, y, w, h = map_rect(code, [l, t, r - l, b - t], 1.0, 1.0)
    return [x, y, x + w, y + h]


def map_border(code, border):
    """An (l, t, r, b) MARGIN border (px or fractions) in the output frame: the
    margin that lands on each output side."""
    l, t, r, b = border
    # the margin on each side follows that side: map the unit square's sides
    sides = {"l": l, "t": t, "r": r, "b": b}
    out = {}
    for name, (x, y) in (("l", (0.0, 0.5)), ("r", (1.0, 0.5)),
                         ("t", (0.5, 0.0)), ("b", (0.5, 1.0))):
        ox, oy = map_point(code, x, y, 1.0, 1.0)
        dest = ("l" if ox == 0 else "r" if ox == 1 else "t" if oy == 0 else "b")
        out[dest] = sides[name]
    return [out["l"], out["t"], out["r"], out["b"]]


def turn_array(arr, code):
    """An image array (H x W x …) turned by `code` (a view where possible)."""
    if code & FLIP_X:
        arr = arr[:, ::-1]
    if code & FLIP_Y:
        arr = arr[::-1]
    if code & SWAP_XY:
        arr = arr.swapaxes(0, 1)
    return arr


def turn_pil(img, code):
    """A PIL image turned by `code`."""
    from PIL import Image
    if not code:
        return img
    if code & FLIP_X:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if code & FLIP_Y:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if code & SWAP_XY:
        img = img.transpose(Image.Transpose.TRANSPOSE)
    return img


# ---------------------------------------------------------------------------
# EXIF ("autodetect"): darktable's dt_image_orientation_to_flip_bits
# ---------------------------------------------------------------------------

EXIF_TO_CODE = {1: NONE, 2: FLIP_X, 3: HALF, 4: FLIP_Y, 5: SWAP_XY, 6: CW,
                7: SWAP_XY | FLIP_X | FLIP_Y, 8: CCW}


def raw_exif_orientation(path):
    """The EXIF Orientation (1..8) in IFD0 of a TIFF-structured file (NEF, DNG,
    CR2, ARW, PEF, TIFF …), or None (another format, no tag, unreadable)."""
    try:
        with open(path, "rb") as f:
            head = f.read(8)
            if head[:4] == b"II*\x00":
                e = "<"
            elif head[:4] == b"MM\x00*":
                e = ">"
            else:
                return None
            f.seek(struct.unpack(e + "I", head[4:8])[0])
            n = struct.unpack(e + "H", f.read(2))[0]
            for _i in range(min(n, 512)):
                tag, typ, _cnt, val = struct.unpack(e + "HHI4s", f.read(12))
                if tag == 0x0112 and typ == 3:          # SHORT
                    v = struct.unpack(e + "H", val[:2])[0]
                    return v if 1 <= v <= 8 else None
    except (OSError, struct.error):
        return None
    return None


def resolve(raw, source_path=None):
    """A code as darktable applies it: `raw` itself (0..7), or for -1
    (autodetect) the source raw's EXIF orientation; None when unknown."""
    if raw is None:
        return None
    if raw >= 0:
        return raw if raw < 8 else None
    o = raw_exif_orientation(source_path) if source_path else None
    return EXIF_TO_CODE.get(o) if o else None


# ---------------------------------------------------------------------------
# orientation_state.txt (written by the Lua side next to the exports)
# ---------------------------------------------------------------------------

def parse_state(path):
    """{stem: {"base": raw code, "now": raw code}} from orientation_state.txt
    (`stem|base=<int>|now=<int>`); {} when missing."""
    out = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        parts = line.strip().split("|")
        if len(parts) < 2 or not parts[0]:
            continue
        kv = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
        try:
            out[parts[0]] = {"base": int(kv["base"]), "now": int(kv["now"])}
        except (KeyError, ValueError):
            continue
    return out


def frame_state(raw, source_path=None):
    """One frame's orientation facts from its state line (None = not known):
    {"base", "now"} as darktable stores them, their resolved codes
    "base_code" / "now_code" (None when autodetect can't be read), and "auto"
    = darktable's own turn relative to the export (0 when not known)."""
    raw = raw or {}
    base, now = raw.get("base"), raw.get("now")
    bc, nc = resolve(base, source_path), resolve(now, source_path)
    # the same stored code is no turn, even when autodetect can't be resolved
    auto = (relative(bc, nc) if bc is not None and nc is not None and base != now
            else NONE)
    return {"base": base, "now": now, "base_code": bc, "now_code": nc, "auto": auto}


def apply_code(state, turn):
    """The flip code darktable must carry to show the export turned by `turn`,
    or None when the base orientation is unknown."""
    bc = (state or {}).get("base_code")
    return None if bc is None else compose(bc, turn)


def load_states(state_path, stem_to_src=None):
    """{stem: frame_state} for every frame in an orientation_state.txt."""
    stem_to_src = stem_to_src or {}
    return {stem: frame_state(raw, stem_to_src.get(stem))
            for stem, raw in parse_state(state_path).items()}


def find_state_file(*dirs, parents=2):
    """The nearest orientation_state.txt in `dirs` (or up to `parents` levels
    above each), or None."""
    for d in dirs:
        if not d:
            continue
        p = Path(d)
        for _i in range(parents + 1):
            f = p / STATE_FILE
            if f.is_file():
                return f
            if p.parent == p:
                break
            p = p.parent
    return None

