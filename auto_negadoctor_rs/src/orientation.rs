//! darktable flip/orientation algebra and state file handling.
//! Port of `common/orientation.py`.

pub const FLIP_Y: i32 = 1;
pub const FLIP_X: i32 = 2;
pub const SWAP_XY: i32 = 4;
pub const AUTODETECT: i32 = -1;
pub const NONE: i32 = 0;
pub const CW: i32 = 5;
pub const HALF: i32 = 3;
pub const CCW: i32 = 6;
pub const QUARTERS: [i32; 4] = [NONE, CW, HALF, CCW];
pub const STATE_FILE: &str = "orientation_state.txt";

fn matrix(code: i32) -> [[i32; 2]; 2] {
    let fx = if code & FLIP_X != 0 { -1 } else { 1 };
    let fy = if code & FLIP_Y != 0 { -1 } else { 1 };
    if code & SWAP_XY != 0 { [[0, fy], [fx, 0]] } else { [[fx, 0], [0, fy]] }
}

pub fn compose(first: i32, then: i32) -> i32 {
    let a = matrix(then);
    let b = matrix(first);
    let mut m = [[0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            let mut s = 0;
            for k in 0..2 { s += a[i][k] * b[k][j]; }
            m[i][j] = s;
        }
    }
    for c in 0..8 {
        if matrix(c) == m { return c; }
    }
    0
}

pub fn inverse(code: i32) -> i32 {
    let m = matrix(code);
    let t = [[m[0][0], m[1][0]], [m[0][1], m[1][1]]];
    for c in 0..8 {
        if matrix(c) == t { return c; }
    }
    0
}

pub fn relative(base: i32, now: i32) -> i32 {
    compose(inverse(base), now)
}

pub fn turned(code: i32, quarters: i32) -> i32 {
    let mut c = code;
    for _ in 0..quarters.rem_euclid(4) {
        c = compose(c, CW);
    }
    c
}

pub fn quarter_turns(code: i32) -> Option<usize> {
    QUARTERS.iter().position(|&c| c == code)
}

pub fn describe(code: i32) -> String {
    match quarter_turns(code) {
        Some(0) => "as scanned".into(),
        Some(1) => "turned 90° clockwise".into(),
        Some(2) => "turned 180°".into(),
        Some(3) => "turned 90° counter-clockwise".into(),
        _ => match code {
            FLIP_X => "mirrored left-right".into(),
            FLIP_Y => "mirrored top-bottom".into(),
            SWAP_XY => "mirrored on the diagonal".into(),
            c if c == (SWAP_XY | FLIP_X | FLIP_Y) => "mirrored on the anti-diagonal".into(),
            _ => format!("orientation {code}"),
        },
    }
}

pub fn out_size(code: i32, w: usize, h: usize) -> (usize, usize) {
    if code & SWAP_XY != 0 { (h, w) } else { (w, h) }
}

pub fn map_point(code: i32, mut x: f64, mut y: f64, w: f64, h: f64) -> (f64, f64) {
    if code & FLIP_X != 0 { x = w - x; }
    if code & FLIP_Y != 0 { y = h - y; }
    if code & SWAP_XY != 0 { (y, x) } else { (x, y) }
}

pub fn unmap_point(code: i32, x: f64, y: f64, w: f64, h: f64) -> (f64, f64) {
    let (ow, oh) = out_size(code, w as usize, h as usize);
    map_point(inverse(code), x, y, ow as f64, oh as f64)
}

pub fn map_rect(code: i32, rect: [f64; 4], w: f64, h: f64) -> [f64; 4] {
    let [x, y, rw, rh] = rect;
    let (ax, ay) = map_point(code, x, y, w, h);
    let (bx, by) = map_point(code, x + rw, y + rh, w, h);
    [(ax.min(bx)), (ay.min(by)), (bx - ax).abs(), (by - ay).abs()]
}

pub fn map_positions(code: i32, ltrb: [f64; 4]) -> [f64; 4] {
    let [l, t, r, b] = ltrb;
    let [x, y, w, h] = map_rect(code, [l, t, r - l, b - t], 1.0, 1.0);
    [x, y, x + w, y + h]
}

/// Turn an RGB8 buffer by `code`. Width/height of output returned too.
pub fn turn_rgb8(buf: &[u8], w: usize, h: usize, code: i32) -> (Vec<u8>, usize, usize) {
    if code == 0 { return (buf.to_vec(), w, h); }
    let (ow, oh) = out_size(code, w, h);
    let mut out = vec![0u8; ow * oh * 3];
    for oy in 0..oh {
        for ox in 0..ow {
            // inverse map output point (pixel centre) to input pixel centre
            let (ixf, iyf) = map_point(inverse(code), ox as f64 + 0.5, oy as f64 + 0.5, ow as f64, oh as f64);
            let ix = ixf.floor() as isize;
            let iy = iyf.floor() as isize;
            if ix >= 0 && iy >= 0 && (ix as usize) < w && (iy as usize) < h {
                let si = (iy as usize * w + ix as usize) * 3;
                let di = (oy * ow + ox) * 3;
                out[di] = buf[si];
                out[di + 1] = buf[si + 1];
                out[di + 2] = buf[si + 2];
            }
        }
    }
    (out, ow, oh)
}

// ---------------------------------------------------------------------------
// orientation_state.txt
// ---------------------------------------------------------------------------

use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default)]
pub struct RawState {
    pub base: i32,
    pub now: i32,
}

#[derive(Clone, Debug, Default)]
pub struct FrameState {
    pub base: Option<i32>,
    pub now: Option<i32>,
    pub base_code: Option<i32>,
    pub now_code: Option<i32>,
    pub auto: i32,
}

pub fn parse_state(path: &Path) -> HashMap<String, RawState> {
    let mut out = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else { return out; };
    for line in text.lines() {
        let parts: Vec<&str> = line.trim().split('|').collect();
        if parts.len() < 2 || parts[0].is_empty() { continue; }
        let mut base = None;
        let mut now = None;
        for p in &parts[1..] {
            if let Some((k, v)) = p.split_once('=') {
                match k {
                    "base" => base = v.trim().parse::<i32>().ok(),
                    "now" => now = v.trim().parse::<i32>().ok(),
                    _ => {}
                }
            }
        }
        if let (Some(b), Some(n)) = (base, now) {
            out.insert(parts[0].to_string(), RawState { base: b, now: n });
        }
    }
    out
}

pub fn raw_exif_orientation(path: &Path) -> Option<u16> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 8];
    f.read_exact(&mut head).ok()?;
    let le = match &head[0..4] {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let u16_at = |b: &[u8]| -> u16 {
        if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) }
    };
    let u32_at = |b: &[u8]| -> u32 {
        if le { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) }
        else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) }
    };
    let ifd = u32_at(&head[4..8]);
    f.seek(SeekFrom::Start(ifd as u64)).ok()?;
    let mut nb = [0u8; 2];
    f.read_exact(&mut nb).ok()?;
    let n = u16_at(&nb).min(512);
    for _ in 0..n {
        let mut e = [0u8; 12];
        f.read_exact(&mut e).ok()?;
        let tag = u16_at(&e[0..2]);
        let typ = u16_at(&e[2..4]);
        if tag == 0x0112 && typ == 3 {
            let v = u16_at(&e[8..10]);
            if (1..=8).contains(&v) { return Some(v); }
        }
    }
    None
}

pub fn resolve(raw: Option<i32>, source_path: Option<&Path>) -> Option<i32> {
    let raw = raw?;
    if raw >= 0 {
        if raw < 8 { Some(raw) } else { None }
    } else {
        let o = source_path.and_then(raw_exif_orientation)?;
        let code = match o {
            1 => NONE,
            2 => FLIP_X,
            3 => HALF,
            4 => FLIP_Y,
            5 => SWAP_XY,
            6 => CW,
            7 => SWAP_XY | FLIP_X | FLIP_Y,
            8 => CCW,
            _ => return None,
        };
        Some(code)
    }
}

pub fn frame_state(raw: &RawState, source_path: Option<&Path>) -> FrameState {
    let bc = resolve(Some(raw.base), source_path);
    // both auto (-1) is the common case: the EXIF read needs the source file
    // (a network round trip for scanner rolls), so don't repeat it
    let nc = if raw.now == raw.base { bc } else { resolve(Some(raw.now), source_path) };
    let auto = if bc.is_some() && nc.is_some() && raw.base != raw.now {
        relative(bc.unwrap(), nc.unwrap())
    } else { NONE };
    FrameState {
        base: Some(raw.base),
        now: Some(raw.now),
        base_code: bc,
        now_code: nc,
        auto,
    }
}

pub fn apply_code(state: &FrameState, turn: i32) -> Option<i32> {
    state.base_code.map(|bc| compose(bc, turn))
}

pub fn find_state_file(dirs: &[PathBuf], parents: usize) -> Option<PathBuf> {
    for d in dirs {
        let mut p = d.clone();
        for _ in 0..=parents {
            let f = p.join(STATE_FILE);
            if f.is_file() { return Some(f); }
            if !p.pop() { break; }
        }
    }
    None
}

pub fn load_states(path: &Path, stem_to_src: &HashMap<String, String>) -> HashMap<String, FrameState> {
    use rayon::prelude::*;
    let raw = parse_state(path);
    let items: Vec<(String, RawState)> = raw.into_iter().collect();
    items
        .into_par_iter()
        .map(|(stem, r)| {
            let src = stem_to_src.get(&stem).map(PathBuf::from);
            let st = frame_state(&r, src.as_deref());
            (stem, st)
        })
        .collect()
}
