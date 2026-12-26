//! NN film-base runtime (Phase 2): the Rust port of Python's
//! `auto_negadoctor/film_base_nn.py` - per-frame brightest pixels at canonical
//! width, roll-wide colour cells, the MLP ensemble, mode-seeking pool, and
//! the display rect.  Used to build a Python-free analysis pipeline and to
//! verify parity with Python (`--film-base-predict` / `--film-base-check`).

use crate::npz::load_npz;
use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

pub const FEATURE_VERSION: i64 = 1;
pub const MODEL_KIND: &str = "film_base_nn";
const BW_PREFIX: &str = "bw.";

pub const CANON_W: usize = 800;
const FRAME_TOP_PCT: f64 = 99.9;
const FRAME_KEEP_D: f64 = 0.8;
const TOP_ANCHOR: f64 = 0.01;
const ROLL_KEEP_D: f64 = 0.3;
const REF_TOP: f64 = 0.99;
const CELL_D: f64 = 0.01;
const CH_BIN: f64 = 0.01;
const CH_NB: usize = 3;
pub const N_FEATURES: usize = 13;
pub const FEATURE_NAMES: [&str; N_FEATURES] = [
    "log_frac_brighter",
    "log_frac_brighter_similar_colour",
    "rg_vs_ref",
    "gb_vs_ref",
    "log_mass",
    "log_mass_nbhd",
    "log_texture",
    "log2_frames_nbhd",
    "log2_frames",
    "level_vs_anchor",
    "rg",
    "gb",
    "min_chroma",
];
pub const BW_RG_MAX: f64 = 0.15;
const I_RG: usize = 10;
const MODE_TOP: usize = 400;
const RECT_STRIDE_FRAC: f64 = 0.004;
const RECT_SOLID_FRAC: f64 = 0.7;
pub const BASE_MASK_RADIUS: f64 = 0.02;

// ---------------------------------------------------------------------------
// cv2.resize(INTER_AREA) / cv2.blur(3x3) ports for float32 images
// ---------------------------------------------------------------------------

/// OpenCV `computeResizeAreaTab`: per destination index, the list of
/// (source index, weight) pairs.
fn area_tab(slen: usize, dlen: usize) -> Vec<Vec<(usize, f64)>> {
    let scale = slen as f64 / dlen as f64;
    let mut out = Vec::with_capacity(dlen);
    for dx in 0..dlen {
        let fsx1 = dx as f64 * scale;
        let fsx2 = fsx1 + scale;
        let cell_width = scale.min(slen as f64 - fsx1);
        let mut sx1 = fsx1.ceil() as i64;
        let mut sx2 = fsx2.floor() as i64;
        sx2 = sx2.min(slen as i64 - 1);
        sx1 = sx1.min(sx2);
        let mut terms = Vec::new();
        if (sx1 as f64 - fsx1) > 1e-3 {
            terms.push((sx1 as usize - 1, (sx1 as f64 - fsx1) / cell_width));
        }
        let mut sx = sx1;
        while sx < sx2 {
            terms.push((sx as usize, 1.0 / cell_width));
            sx += 1;
        }
        if fsx2 - sx2 as f64 > 1e-3 {
            let w = (fsx2 - sx2 as f64).min(1.0).min(cell_width) / cell_width;
            terms.push((sx2 as usize, w));
        }
        out.push(terms);
    }
    out
}

/// OpenCV `resize` with INTER_AREA for float32 (all channel counts), following
/// `modules/imgproc/src/resize.cpp`: exact-integer downscale fast path, the
/// area-tab separable resize (float32 weights / accumulation), and the
/// bilinear area-mode path used when enlarging.
pub fn area_resize(src: &[f32], sw: usize, sh: usize, c: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let scale_x = sw as f64 / dw as f64;
    let scale_y = sh as f64 / dh as f64;
    let is_area = (scale_x >= 1.0 && scale_y >= 1.0)
        || (scale_x > 1.0 && scale_y < 1.0)
        || (scale_y > 1.0 && scale_x < 1.0);
    if !is_area {
        // Generic linear (bilinear) path with INTER_AREA weights.
        let tx = up_tab(sw, dw);
        let ty = up_tab(sh, dh);
        let mut tmp = vec![0.0f32; sh * dw * c];
        for y in 0..sh {
            for x in 0..dw {
                let (sx, a0, a1) = tx[x];
                let sx1 = (sx + 1).min(sw - 1);
                for ch in 0..c {
                    let v0 = src[(y * sw + sx) * c + ch];
                    let v1 = src[(y * sw + sx1) * c + ch];
                    tmp[(y * dw + x) * c + ch] = v0 * a0 + v1 * a1;
                }
            }
        }
        let mut out = vec![0.0f32; dh * dw * c];
        for y in 0..dh {
            let (sy, b0, b1) = ty[y];
            let sy1 = (sy + 1).min(sh - 1);
            for x in 0..dw {
                for ch in 0..c {
                    let v0 = tmp[(sy * dw + x) * c + ch];
                    let v1 = tmp[(sy1 * dw + x) * c + ch];
                    out[(y * dw + x) * c + ch] = v0 * b0 + v1 * b1;
                }
            }
        }
        return out;
    }
    // OpenCV's INTER_AREA fast path: when both ratios are exact integers, it
    // sums each kx x ky block sequentially in float32 (row-major) and scales
    // by the float32 reciprocal; matching that keeps downsampling bit-exact.
    if sw % dw == 0 && sh % dh == 0 {
        let kx = sw / dw;
        let ky = sh / dh;
        let scale = 1.0f32 / (kx * ky) as f32;
        let mut out = vec![0.0f32; dh * dw * c];
        for y in 0..dh {
            for x in 0..dw {
                for ch in 0..c {
                    let mut acc = 0.0f32;
                    for dy in 0..ky {
                        let row = (y * ky + dy) * sw;
                        for dx in 0..kx {
                            acc += src[(row + x * kx + dx) * c + ch];
                        }
                    }
                    out[(y * dw + x) * c + ch] = acc * scale;
                }
            }
        }
        return out;
    }
    // Area-tab separable path: weights are float32 and accumulation is float32.
    let tx: Vec<Vec<(usize, f32)>> = if scale_x >= 1.0 {
        area_tab(sw, dw)
            .into_iter()
            .map(|v| v.into_iter().map(|(i, a)| (i, a as f32)).collect())
            .collect()
    } else {
        up_tab(sw, dw)
            .into_iter()
            .map(|(sx, a0, a1)| {
                if a1 > 0.0 {
                    vec![(sx, a0), (sx + 1, a1)]
                } else {
                    vec![(sx, a0)]
                }
            })
            .collect()
    };
    let mut tmp = vec![0.0f32; sh * dw * c];
    for y in 0..sh {
        let srow = &src[y * sw * c..(y + 1) * sw * c];
        let trow = &mut tmp[y * dw * c..(y + 1) * dw * c];
        for x in 0..dw {
            let terms = &tx[x];
            for ch in 0..c {
                let mut acc = 0.0f32;
                for &(sx, a) in terms {
                    acc += srow[sx * c + ch] * a;
                }
                trow[x * c + ch] = acc;
            }
        }
    }
    if sh == dh {
        return tmp;
    }
    let ty: Vec<Vec<(usize, f32)>> = if scale_y >= 1.0 {
        area_tab(sh, dh)
            .into_iter()
            .map(|v| v.into_iter().map(|(i, a)| (i, a as f32)).collect())
            .collect()
    } else {
        up_tab(sh, dh)
            .into_iter()
            .map(|(sy, a0, a1)| {
                if a1 > 0.0 {
                    vec![(sy, a0), (sy + 1, a1)]
                } else {
                    vec![(sy, a0)]
                }
            })
            .collect()
    };
    let mut out = vec![0.0f32; dh * dw * c];
    for y in 0..dh {
        let terms = &ty[y];
        for x in 0..dw {
            for ch in 0..c {
                let mut acc = 0.0f32;
                for &(sy, a) in terms {
                    acc += tmp[(sy * dw + x) * c + ch] * a;
                }
                out[(y * dw + x) * c + ch] = acc;
            }
        }
    }
    out
}

/// OpenCV's area weights for an ENLARGING axis (`computeResizeAreaUpTab` /
/// the generic linear area-mode loop): per dest index, source index + f32
/// weights (sx, a0, a1) where a1 is 0 at the clamped last source pixel.
fn up_tab(slen: usize, dlen: usize) -> Vec<(usize, f32, f32)> {
    let scale = slen as f64 / dlen as f64;
    let inv_scale = dlen as f64 / slen as f64;
    let mut out = Vec::with_capacity(dlen);
    for dx in 0..dlen {
        let mut sx = (dx as f64 * scale).floor() as i64;
        let mut fx = ((dx + 1) as f64 - (sx + 1) as f64 * inv_scale) as f32;
        if fx <= 0.0 {
            fx = 0.0;
        } else {
            fx = fx - (fx.floor()) as i32 as f32;
        }
        if sx >= slen as i64 - 1 {
            fx = 0.0;
            sx = slen as i64 - 1;
        }
        if sx < 0 {
            fx = 0.0;
            sx = 0;
        }
        let sx = sx as usize;
        let a0 = 1.0f32 - fx;
        out.push((sx, a0, fx));
    }
    out
}

/// cv2.blur(src, (3, 3)) on a single-channel float32 image (BORDER_REFLECT_101;
/// double accumulation matched cv2's result bit-for-bit in testing).
pub fn blur3(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let idx = |i: isize, n: usize| -> usize {
        if i < 0 {
            1
        } else if i as usize >= n {
            n - 2
        } else {
            i as usize
        }
    };
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let y0 = idx(y as isize - 1, h);
        let y1 = y;
        let y2 = idx(y as isize + 1, h);
        let r0 = &src[y0 * w..(y0 + 1) * w];
        let r1 = &src[y1 * w..(y1 + 1) * w];
        let r2 = &src[y2 * w..(y2 + 1) * w];
        let orow = &mut out[y * w..(y + 1) * w];
        if w < 2 {
            continue;
        }
        // x = 0: reflect101 maps -1 -> 1
        {
            let s = r0[1] as f64
                + r0[0] as f64
                + r0[1] as f64
                + r1[1] as f64
                + r1[0] as f64
                + r1[1] as f64
                + r2[1] as f64
                + r2[0] as f64
                + r2[1] as f64;
            orow[0] = (s / 9.0) as f32;
        }
        for x in 1..w - 1 {
            let s = r0[x - 1] as f64
                + r0[x] as f64
                + r0[x + 1] as f64
                + r1[x - 1] as f64
                + r1[x] as f64
                + r1[x + 1] as f64
                + r2[x - 1] as f64
                + r2[x] as f64
                + r2[x + 1] as f64;
            orow[x] = (s / 9.0) as f32;
        }
        // x = w-1: reflect101 maps w -> w-2
        {
            let x = w - 1;
            let s = r0[w - 2] as f64
                + r0[x] as f64
                + r0[w - 2] as f64
                + r1[w - 2] as f64
                + r1[x] as f64
                + r1[w - 2] as f64
                + r2[w - 2] as f64
                + r2[x] as f64
                + r2[w - 2] as f64;
            orow[x] = (s / 9.0) as f32;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// numpy helpers
// ---------------------------------------------------------------------------

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let quantile = q / 100.0;
    let vi = quantile * (n as f64 - 1.0);
    let lo = vi.floor() as usize;
    let hi = vi.ceil() as usize;
    let t = vi - lo as f64;
    if lo == hi {
        sorted[lo.min(n - 1)]
    } else {
        let a = sorted[lo.min(n - 1)];
        let b = sorted[hi.min(n - 1)];
        a + (b - a) * t
    }
}

fn sorted_f64(v: &mut [f64]) {
    v.sort_by(|a, b| a.total_cmp(b));
}

/// Linear-interpolated quantile (numpy default) on an unsorted slice using
/// quickselect instead of a full sort (values preserved, only reordered).
fn quantile_unsorted(v: &mut [f64], q: f64) -> f64 {
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return v[0];
    }
    let vi = q * (n as f64 - 1.0);
    let lo = vi.floor() as usize;
    let hi = vi.ceil() as usize;
    v.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let a = v[lo];
    if lo == hi {
        return a;
    }
    let rest = &mut v[lo + 1..];
    let k = hi - lo - 1;
    rest.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    let b = rest[k];
    let t = vi - lo as f64;
    a + (b - a) * t
}

#[inline]
fn pow10(x: f64) -> f64 {
    (x * std::f64::consts::LN_10).exp()
}

fn median(v: &mut [f64]) -> f64 {
    sorted_f64(v);
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

// ---------------------------------------------------------------------------
// Per-frame pixels and roll-wide colour cells
// ---------------------------------------------------------------------------

/// One frame's contribution (Python `frame_pixels`).
pub struct FramePixels {
    pub l: Vec<[f32; 3]>,
    pub rs: Vec<f32>,
    pub x: Vec<i16>,
    pub y: Vec<i16>,
    pub canon_h: usize,
    pub canon_w: usize,
}

/// Python `frame_pixels`: an RGB linear frame (interleaved f32, `width` x
/// `height`) -> its brightest smoothed pixels at canonical width.
pub fn frame_pixels(lin: &[f32], width: usize, height: usize, factor: f64) -> FramePixels {
    let ch = ((height as f64 * CANON_W as f64 / width as f64).round_ties_even() as i64).max(1) as usize;
    let s = area_resize(lin, width, height, 3, CANON_W, ch);
    // m = cv2.blur(s, (3,3)) - each channel independently
    let mut m = vec![0.0f32; CANON_W * ch * 3];
    for c in 0..3 {
        let plane: Vec<f32> = (0..ch * CANON_W).map(|i| s[i * 3 + c]).collect();
        let bl = blur3(&plane, CANON_W, ch);
        for i in 0..ch * CANON_W {
            m[i * 3 + c] = bl[i];
        }
    }
    // lu = s.mean(axis=2) in float32 (numpy sums the 3 lanes in f32)
    let mut lu = vec![0.0f32; ch * CANON_W];
    for i in 0..ch * CANON_W {
        lu[i] = (s[i * 3] + s[i * 3 + 1] + s[i * 3 + 2]) / 3.0f32;
    }
    let ml = blur3(&lu, CANON_W, ch);
    let lu2: Vec<f32> = lu.iter().map(|v| v * v).collect();
    let ml2 = blur3(&lu2, CANON_W, ch);
    let mut rs = vec![0.0f32; ch * CANON_W];
    for i in 0..ch * CANON_W {
        let diff = (ml2[i] - ml[i] * ml[i]).max(0.0f32);
        rs[i] = diff.sqrt() / ml[i].max(1e-9f32);
    }
    let f = factor as f32;
    let mut l = vec![0.0f32; ch * CANON_W * 3];
    for i in 0..ch * CANON_W {
        for c in 0..3 {
            l[i * 3 + c] = (m[i * 3 + c] / f).max(1e-6f32).log10();
        }
    }
    let mut ll = vec![0.0f32; ch * CANON_W];
    for i in 0..ch * CANON_W {
        ll[i] = (ml[i] / f).max(1e-6f32).log10();
    }
    // np.percentile(ll, 99.9) returns float32; keep = ll >= pct - 0.8 (float32)
    let mut sll: Vec<f64> = ll.iter().map(|&v| v as f64).collect();
    sorted_f64(&mut sll);
    let pct32 = percentile_sorted(&sll, FRAME_TOP_PCT) as f32;
    let thr = pct32 - FRAME_KEEP_D as f32;
    let mut out = FramePixels {
        l: Vec::new(),
        rs: Vec::new(),
        x: Vec::new(),
        y: Vec::new(),
        canon_h: ch,
        canon_w: CANON_W,
    };
    for y in 0..ch {
        for x in 0..CANON_W {
            let i = y * CANON_W + x;
            if ll[i] >= thr {
                out.l.push([l[i * 3], l[i * 3 + 1], l[i * 3 + 2]]);
                out.rs.push(rs[i]);
                out.x.push(x as i16);
                out.y.push(y as i16);
            }
        }
    }
    out
}

/// Roll-wide colour cells (Python `roll_cells`).
pub struct RollCells {
    pub x: Vec<[f64; N_FEATURES]>,
    pub m: Vec<[f64; 3]>,
    pub cnt: Vec<i64>,
    pub anchor: f64,
    pub pair_cell: Vec<usize>,
    pub pair_frame: Vec<usize>,
    pub pair_cnt: Vec<i64>,
}

pub fn roll_cells(frames: &[FramePixels]) -> Result<RollCells> {
    let total: usize = frames.iter().map(|f| f.l.len()).sum();
    if total < 100 {
        bail!("too few pixels for the NN film base");
    }
    let mut l: Vec<[f64; 3]> = Vec::with_capacity(total);
    let mut rs: Vec<f64> = Vec::with_capacity(total);
    let mut fidx: Vec<i64> = Vec::with_capacity(total);
    for (i, fp) in frames.iter().enumerate() {
        for j in 0..fp.l.len() {
            l.push([fp.l[j][0] as f64, fp.l[j][1] as f64, fp.l[j][2] as f64]);
            rs.push(fp.rs[j] as f64);
            fidx.push(i as i64);
        }
    }
    let n_all = l.len();
    let mut luma: Vec<f64> = (0..n_all)
        .into_par_iter()
        .map(|i| {
            let v = &l[i];
            let mean = (pow10(v[0]) + pow10(v[1]) + pow10(v[2])) / 3.0;
            mean.log10()
        })
        .collect();
    let mut luma_q = luma.clone();
    let anchor = quantile_unsorted(&mut luma_q, 1.0 - TOP_ANCHOR);
    // keep = luma >= anchor - ROLL_KEEP_D
    let keep_thr = anchor - ROLL_KEEP_D;
    let mut kl = Vec::new();
    let mut krs = Vec::new();
    let mut kf = Vec::new();
    let mut kluma = Vec::new();
    for i in 0..n_all {
        if luma[i] >= keep_thr {
            kl.push(l[i]);
            krs.push(rs[i]);
            kf.push(fidx[i]);
            kluma.push(luma[i]);
        }
    }
    l = kl;
    rs = krs;
    fidx = kf;
    luma = kluma;
    if l.is_empty() {
        bail!("too few pixels for the NN film base");
    }
    let mut luma_q = luma.clone();
    let q_ref = quantile_unsorted(&mut luma_q, REF_TOP);
    let mut c_all: Vec<[f64; 2]> = l.iter().map(|v| [v[0] - v[1], v[1] - v[2]]).collect();
    let mut cref_v: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for (i, c) in c_all.iter().enumerate() {
        if luma[i] >= q_ref {
            cref_v[0].push(c[0]);
            cref_v[1].push(c[1]);
        }
    }
    let cref = [median(&mut cref_v[0]), median(&mut cref_v[1])];
    let _ = &mut c_all;

    let nc_pts = l.len();
    let mut qv: Vec<[i64; 3]> = Vec::with_capacity(nc_pts);
    let mut qmin = [i64::MAX; 3];
    for v in &l {
        let q = [
            (v[0] / CELL_D).floor() as i64,
            (v[1] / CELL_D).floor() as i64,
            (v[2] / CELL_D).floor() as i64,
        ];
        for c in 0..3 {
            qmin[c] = qmin[c].min(q[c]);
        }
        qv.push(q);
    }
    let mut qmax = [i64::MIN; 3];
    for q in &mut qv {
        for c in 0..3 {
            q[c] -= qmin[c];
            qmax[c] = qmax[c].max(q[c]);
        }
    }
    let dims = [
        (qmax[0] + 1) as usize,
        (qmax[1] + 1) as usize,
        (qmax[2] + 1) as usize,
    ];
    let dim1 = dims[1] as i64;
    let dim2 = dims[2] as i64;
    let keys: Vec<i64> = qv
        .par_iter()
        .map(|q| (q[0] * dim1 + q[1]) * dim2 + q[2])
        .collect();
    // np.unique(key, return_inverse, return_counts)
    let mut sorted_keys = keys.clone();
    sorted_keys.par_sort_unstable();
    sorted_keys.dedup();
    let nc = sorted_keys.len();
    let inv: Vec<usize> = keys
        .par_iter()
        .map(|k| sorted_keys.binary_search(k).unwrap())
        .collect();
    let mut cnt = vec![0i64; nc];
    let mut m = vec![[0.0f64; 3]; nc];
    let mut lrs = vec![0.0f64; nc];
    for i in 0..nc_pts {
        let c = inv[i];
        cnt[c] += 1;
        for ch in 0..3 {
            m[c][ch] += l[i][ch];
        }
        lrs[c] += (rs[i] + 1e-4).log10();
    }
    for c in 0..nc {
        let cf = cnt[c] as f64;
        for ch in 0..3 {
            m[c][ch] /= cf;
        }
        lrs[c] /= cf;
    }
    // per-frame make-up: pk = inv * 65536 + frame index
    let mut pk: Vec<i64> = (0..nc_pts).map(|i| inv[i] as i64 * 65536 + fidx[i]).collect();
    pk.par_sort_unstable();
    let mut pair_cell = Vec::new();
    let mut pair_frame = Vec::new();
    let mut pair_cnt = Vec::new();
    let mut j = 0;
    while j < pk.len() {
        let k = pk[j];
        let mut e = j + 1;
        while e < pk.len() && pk[e] == k {
            e += 1;
        }
        pair_cell.push((k / 65536) as usize);
        pair_frame.push((k % 65536) as usize);
        pair_cnt.push((e - j) as i64);
        j = e;
    }
    let mut nfr = vec![0i64; nc];
    for (i, &pc) in pair_cell.iter().enumerate() {
        let _ = i;
        nfr[pc] += 1;
    }

    // grid of counts per (q0, q1, q2), indexed row-major [q0][q1][q2]
    let gsize = dims[0] * dims[1] * dims[2];
    let mut grid = vec![0.0f64; gsize];
    let mut gfr = vec![0.0f64; gsize];
        let gi = |q0: i64, q1: i64, q2: i64| -> usize {
            (q0 as usize * dims[1] + q1 as usize) * dims[2] + q2 as usize
        };
    for i in 0..nc {
        let k = sorted_keys[i];
        let q2 = (k % dim2) as i64;
        let q1 = ((k / dim2) % dim1) as i64;
        let q0 = k / (dim1 * dim2);
        grid[gi(q0, q1, q2)] = cnt[i] as f64;
        gfr[gi(q0, q1, q2)] = nfr[i] as f64;
    }
    // nb = uniform_filter(grid, size=5, constant) * 125 = 5x5x5 window sum
    let mut nb = vec![0.0f64; nc];
    let mut nbfr = vec![0.0f64; nc];
    for i in 0..nc {
        let k = sorted_keys[i];
        let q2 = (k % dim2) as i64;
        let q1 = ((k / dim2) % dim1) as i64;
        let q0 = k / (dim1 * dim2);
        let mut sum = 0.0f64;
        let mut mx = 0.0f64;
        for dz in -2i64..=2 {
            let z = q0 + dz;
            if z < 0 || z >= dims[0] as i64 {
                continue;
            }
            for dy in -2i64..=2 {
                let y = q1 + dy;
                if y < 0 || y >= dims[1] as i64 {
                    continue;
                }
                for dx in -2i64..=2 {
                    let x = q2 + dx;
                    if x < 0 || x >= dims[2] as i64 {
                        continue;
                    }
                    sum += grid[gi(z, y, x)];
                }
            }
        }
        for dz in -1i64..=1 {
            let z = q0 + dz;
            if z < 0 || z >= dims[0] as i64 {
                continue;
            }
            for dy in -1i64..=1 {
                let y = q1 + dy;
                if y < 0 || y >= dims[1] as i64 {
                    continue;
                }
                for dx in -1i64..=1 {
                    let x = q2 + dx;
                    if x < 0 || x >= dims[2] as i64 {
                        continue;
                    }
                    mx = mx.max(gfr[gi(z, y, x)]);
                }
            }
        }
        nb[i] = sum;
        nbfr[i] = mx;
    }

    let cl: Vec<f64> = m
        .iter()
        .map(|v| {
            let mean = (pow10(v[0]) + pow10(v[1]) + pow10(v[2])) / 3.0;
            mean.log10()
        })
        .collect();
    let cc: Vec<[f64; 2]> = m.iter().map(|v| [v[0] - v[1], v[1] - v[2]]).collect();
    let mut order: Vec<usize> = (0..nc).collect();
    order.sort_by(|&a, &b| {
        cl[b]
            .total_cmp(&cl[a])
            .then_with(|| a.cmp(&b))
    });
    let mut brighter = vec![0.0f64; nc];
    let mut cum = 0i64;
    for &i in &order {
        brighter[i] = cum as f64;
        cum += cnt[i];
    }
    let mut cb_min = [f64::INFINITY; 2];
    let mut cb_max = [i64::MIN; 2];
    let mut cb = vec![[0i64; 2]; nc];
    for i in 0..nc {
        for c in 0..2 {
            cb_min[c] = cb_min[c].min(cc[i][c]);
        }
    }
    for i in 0..nc {
        for c in 0..2 {
            cb[i][c] = ((cc[i][c] - cb_min[c]) / CH_BIN).floor() as i64;
            cb_max[c] = cb_max[c].max(cb[i][c]);
        }
    }
    let hh = (cb_max[0] + 1 + 2 * CH_NB as i64) as usize;
    let hw = (cb_max[1] + 1 + 2 * CH_NB as i64) as usize;
    let mut hist = vec![0.0f64; hh * hw];
    let mut loc = vec![0.0f64; nc];
    for &i in &order {
        let a = (cb[i][0] + CH_NB as i64) as usize;
        let b = (cb[i][1] + CH_NB as i64) as usize;
        let mut sum = 0.0f64;
        for da in -(CH_NB as i64)..=(CH_NB as i64) {
            let ra = (a as i64 + da) as usize;
            for db in -(CH_NB as i64)..=(CH_NB as i64) {
                let rb = (b as i64 + db) as usize;
                sum += hist[ra * hw + rb];
            }
        }
        loc[i] = sum;
        hist[a * hw + b] += cnt[i] as f64;
    }
    let nall = n_all as f64;
    let mut xs = Vec::with_capacity(nc);
    for i in 0..nc {
        let f0 = (brighter[i] / nall + 1e-7).log10();
        let f1 = (loc[i] / nall + 1e-7).log10();
        let f2 = cc[i][0] - cref[0];
        let f3 = cc[i][1] - cref[1];
        let f4 = (cnt[i] as f64 / nall).log10();
        let f5 = (nb[i] / nall + 1e-9).log10();
        let f6 = lrs[i];
        let f7 = (nbfr[i] + 1.0).log2();
        let f8 = (nfr[i] as f64 + 1.0).log2();
        let f9 = cl[i] - anchor;
        let f10 = cc[i][0];
        let f11 = cc[i][1];
        let f12 = cc[i][0].min(cc[i][1]);
        xs.push([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12]);
    }
    Ok(RollCells {
        x: xs,
        m,
        cnt,
        anchor,
        pair_cell,
        pair_frame,
        pair_cnt,
    })
}

fn weighted_median(vals: &[f64], weights: &[f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]).then_with(|| a.cmp(&b)));
    let total: f64 = weights.iter().sum();
    let half = total / 2.0;
    let mut c = 0.0f64;
    for &i in &order {
        c += weights[i];
        if c >= half {
            return vals[i];
        }
    }
    vals[order[n - 1]]
}

/// Python `film_type`: (bw, per-frame median log10 R/G of the roll's bright
/// cells). B&W requires BOTH the pooled (mass-weighted) median and the
/// unweighted median of each frame's own mass-weighted median to be below
/// BW_RG_MAX: a few reference frames (a blank lightfield/light-box shot is one
/// neutral, very bright cell with huge mass) cannot outvote the roll's colour
/// film, while a B&W roll is neutral frame by frame.
pub fn film_type(cells: &RollCells) -> (bool, f64) {
    let nc = cells.x.len();
    let rg: Vec<f64> = cells.x.iter().map(|x| x[I_RG]).collect();
    let w: Vec<f64> = cells.cnt.iter().map(|&v| v as f64).collect();
    let pooled = weighted_median(&rg, &w);
    let mut med = pooled;
    if !cells.pair_frame.is_empty() {
        let mut frames: Vec<usize> = cells.pair_frame.clone();
        frames.sort_unstable();
        frames.dedup();
        let mut fmeds: Vec<f64> = Vec::with_capacity(frames.len());
        for fi in frames {
            let mut vals: Vec<f64> = Vec::new();
            let mut ws: Vec<f64> = Vec::new();
            for k in 0..cells.pair_frame.len() {
                if cells.pair_frame[k] == fi {
                    let ci = cells.pair_cell[k];
                    if ci < nc {
                        vals.push(rg[ci]);
                        ws.push(cells.pair_cnt[k] as f64);
                    }
                }
            }
            if !vals.is_empty() {
                fmeds.push(weighted_median(&vals, &ws));
            }
        }
        if !fmeds.is_empty() {
            med = median(&mut fmeds);
        }
    }
    (pooled < BW_RG_MAX && med < BW_RG_MAX, med)
}

/// Python `frame_rg`: a frame's OWN orange-mask statistic - the median
/// log10(R/G) of its kept bright pixels. Every colour negative frame's
/// brightest pixels carry the orange mask (~+0.3..+0.6); a blank neutral
/// lightfield / light-box reference shot through the empty scanner is ~0.
pub fn frame_rg(fp: &FramePixels) -> f64 {
    if fp.l.is_empty() {
        return f64::NAN;
    }
    let mut v: Vec<f64> = fp.l.iter().map(|p| p[0] as f64 - p[1] as f64).collect();
    median(&mut v)
}

/// Python `non_film_frame_mask`: true for NON-film frames. On a COLOUR roll a
/// neutral reference frame (frame_rg below BW_RG_MAX - a lightfield /
/// light-box shot through the empty scanner, no orange film mask) cannot be
/// the film base nor feed the film-base cells. A B&W roll is neutral frame by
/// frame, so nothing is excluded there. All-true falls back to all-false.
pub fn non_film_frame_mask(frames: &[FramePixels], bw: bool) -> Vec<bool> {
    let n = frames.len();
    if bw || n == 0 {
        return vec![false; n];
    }
    let skip: Vec<bool> = frames
        .iter()
        .map(|fp| {
            let rg = frame_rg(fp);
            rg.is_finite() && rg < BW_RG_MAX
        })
        .collect();
    if skip.iter().all(|&b| b) {
        return vec![false; n];
    }
    skip
}

// ---------------------------------------------------------------------------
// erf (fdlibm / musl) for exact GELU parity with scipy.special.erf
// ---------------------------------------------------------------------------

/// fdlibm / musl `erf` (matches `scipy.special.erf` to ~1 ulp).
fn erf(x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    const ONE: f64 = 1.0;
    const ERX: f64 = 8.45062911510467529297e-01;
    const EFX8: f64 = 1.02703333676410069053e+00;
    const PP0: f64 = 1.28379167095512558561e-01;
    const PP1: f64 = -3.25042107247001499370e-01;
    const PP2: f64 = -2.84817495755985104766e-02;
    const PP3: f64 = -5.77027029648944159157e-03;
    const PP4: f64 = -2.37630166566501626084e-05;
    const QQ1: f64 = 3.97917223959155352819e-01;
    const QQ2: f64 = 6.50222499887672944485e-02;
    const QQ3: f64 = 5.08130628187576562776e-03;
    const QQ4: f64 = 1.32494738004321644526e-04;
    const QQ5: f64 = -3.96022827877536812320e-06;
    const PA0: f64 = -2.36211856075265944077e-03;
    const PA1: f64 = 4.14856118683748331666e-01;
    const PA2: f64 = -3.72207876027343483330e-01;
    const PA3: f64 = 3.18346619901159508498e-01;
    const PA4: f64 = -1.10894694282396677476e-01;
    const PA5: f64 = 3.54783043256182359371e-02;
    const PA6: f64 = -2.16637559486879084300e-03;
    const QA1: f64 = 1.06420880400844228286e-01;
    const QA2: f64 = 5.40397917702171048937e-01;
    const QA3: f64 = 7.18286544141962662868e-02;
    const QA4: f64 = 1.26171219808761642112e-01;
    const QA5: f64 = 1.36370839120290507362e-02;
    const QA6: f64 = 1.19844998467991074170e-02;

    if x.is_nan() || x.is_infinite() {
        return if x.is_nan() { x } else if x > 0.0 { ONE } else { -ONE };
    }
    let hx = x.to_bits() >> 32;
    let ix = (hx & 0x7fffffff) as u32;
    if ix < 0x3feb0000 {
        // |x| < 0.84375
        if ix < 0x3e300000 {
            return 0.125 * (8.0 * x + EFX8 * x);
        }
        let t = x * x;
        let r = PP0 + t * (PP1 + t * (PP2 + t * (PP3 + t * PP4)));
        let s = ONE + t * (QQ1 + t * (QQ2 + t * (QQ3 + t * (QQ4 + t * QQ5))));
        return x + x * (r / s);
    }
    if ix < 0x3ff40000 {
        // 0.84375 <= |x| < 1.25
        let s = x.abs() - ONE;
        let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
        let q = ONE + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
        if hx & 0x80000000 == 0 {
            return ERX + p / q;
        } else {
            return -ERX - p / q;
        }
    }
    if ix >= 0x40180000 {
        // |x| >= 6
        return if hx & 0x80000000 == 0 { ONE - TINY } else { TINY - ONE };
    }
    // |x| >= 1.25
    let ax = x.abs();
    let r = erfc_large(ax, ix);
    if hx & 0x80000000 == 0 {
        ONE - r
    } else {
        r - ONE
    }
}

fn erfc_large(ax: f64, ix: u32) -> f64 {
    const RA0: f64 = -9.86494403484714822705e-03;
    const RA1: f64 = -6.93858572707181764372e-01;
    const RA2: f64 = -1.05586262253232909814e+01;
    const RA3: f64 = -6.23753324503260060396e+01;
    const RA4: f64 = -1.62396669462573470355e+02;
    const RA5: f64 = -1.84605092906711035994e+02;
    const RA6: f64 = -8.12874355063065934246e+01;
    const RA7: f64 = -9.81432934416914548592e+00;
    const SA1: f64 = 1.96512716674392571292e+01;
    const SA2: f64 = 1.37657754143519042600e+02;
    const SA3: f64 = 4.34565877475229228821e+02;
    const SA4: f64 = 6.45387271733267880336e+02;
    const SA5: f64 = 4.29008140027567833386e+02;
    const SA6: f64 = 1.08635005541779435134e+02;
    const SA7: f64 = 6.57024977031928170135e+00;
    const SA8: f64 = -6.04244152148580987438e-02;
    const RB0: f64 = -9.86494292470009928597e-03;
    const RB1: f64 = -7.99283237680523006574e-01;
    const RB2: f64 = -1.77579549177547519889e+01;
    const RB3: f64 = -1.60636384855821916062e+02;
    const RB4: f64 = -6.37566443368389627722e+02;
    const RB5: f64 = -1.02509513161107724954e+03;
    const RB6: f64 = -4.83519191608651397019e+02;
    const SB1: f64 = 3.03380607434824582924e+01;
    const SB2: f64 = 3.25792512996573918826e+02;
    const SB3: f64 = 1.53672958608443695994e+03;
    const SB4: f64 = 3.19985821950859553908e+03;
    const SB5: f64 = 2.55305040643316442583e+03;
    const SB6: f64 = 4.74528541206955367215e+02;
    const SB7: f64 = -2.24409524465858183362e+01;
    let s = 1.0 / (ax * ax);
    let (r, q) = if ix < 0x4006db6e {
        let r = RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7))))));
        let q = 1.0 + s * (SA1 + s * (SA2 + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8)))))));
        (r, q)
    } else {
        let r = RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6)))));
        let q = 1.0 + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7))))));
        (r, q)
    };
    let z = f64::from_bits(ax.to_bits() & 0xffffffff00000000);
    let rr = (-z * z - 0.5625).exp() * ((z - ax) * (z + ax) + r / q).exp();
    rr / ax
}

fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

struct Layer {
    w: Vec<f64>, // (out, in)
    b: Vec<f64>, // (out,)
    out: usize,
    in_: usize,
}

struct Member {
    layers: Vec<Layer>,
    head_w: Vec<f64>, // (1, last)
    head_b: f64,
}

struct NetWeights {
    mu: Vec<f64>,
    sd: Vec<f64>,
    members: Vec<Member>,
}

pub struct FilmBaseModel {
    pub path: PathBuf,
    pub members: usize,
    pub radius: f64,
    pub bias: [f64; 3],
    pub bias_bw: Option<f64>,
    net: NetWeights,
    bw_model: Option<Box<FilmBaseModel>>,
}

fn mat(name: &str, w: &HashMap<String, crate::npz::NpyArray>) -> Result<(Vec<usize>, Vec<f64>)> {
    let a = w
        .get(name)
        .ok_or_else(|| anyhow!("weights.npz missing {}", name))?;
    Ok((a.shape.clone(), a.data.clone()))
}

fn load_net(meta: &Value, weights: &HashMap<String, crate::npz::NpyArray>) -> Result<NetWeights> {
    let members = meta.get("members").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
    let hidden: Vec<usize> = meta
        .get("hidden")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as usize)).collect())
        .unwrap_or_default();
    let mu = weights.get("mu").ok_or_else(|| anyhow!("no mu"))?.data.clone();
    let sd = weights.get("sd").ok_or_else(|| anyhow!("no sd"))?.data.clone();
    if mu.len() != N_FEATURES || sd.len() != N_FEATURES {
        bail!("film base model input count {} (expected {})", mu.len(), N_FEATURES);
    }
    let mut ms = Vec::with_capacity(members);
    for k in 0..members {
        let mut layers = Vec::with_capacity(hidden.len());
        let mut prev = N_FEATURES;
        for (i, &h) in hidden.iter().enumerate() {
            let (ws, w) = mat(&format!("m{}.l{}.w", k, i), weights)?;
            let (_, b) = mat(&format!("m{}.l{}.b", k, i), weights)?;
            if ws.len() != 2 || ws[0] != h || ws[1] != prev {
                bail!("unexpected hidden weight shape {:?} for m{}.l{}", ws, k, i);
            }
            layers.push(Layer { w, b, out: h, in_: prev });
            prev = h;
        }
        let (ws, head_w) = mat(&format!("m{}.head.w", k), weights)?;
        let (_, head_b) = mat(&format!("m{}.head.b", k), weights)?;
        if ws.len() != 2 || ws[0] != 1 || ws[1] != prev {
            bail!("unexpected head weight shape {:?}", ws);
        }
        ms.push(Member {
            layers,
            head_w,
            head_b: head_b.first().copied().unwrap_or(0.0),
        });
    }
    Ok(NetWeights {
        mu,
        sd,
        members: ms,
    })
}

impl FilmBaseModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let meta_text = std::fs::read_to_string(dir.join("model.json"))
            .map_err(|e| anyhow!("cannot read {}/model.json: {}", dir.display(), e))?;
        let meta: Value = serde_json::from_str(&meta_text).map_err(|e| anyhow!("bad model.json: {}", e))?;
        if meta.get("kind").and_then(|v| v.as_str()) != Some(MODEL_KIND) {
            bail!(
                "not an NN film-base model (kind {:?})",
                meta.get("kind").and_then(|v| v.as_str())
            );
        }
        if meta.get("feature_version").and_then(|v| v.as_i64()).unwrap_or(-1) != FEATURE_VERSION {
            bail!(
                "NN film-base model {} was trained with feature version {:?}, this code has {} - retrain it (calibration kind film_base_nn)",
                dir.display(),
                meta.get("feature_version"),
                FEATURE_VERSION
            );
        }
        let weights = load_npz(&dir.join("weights.npz"))?;
        Self::from_parts(&meta, &weights, dir)
    }

    fn from_parts(
        meta: &Value,
        weights: &HashMap<String, crate::npz::NpyArray>,
        dir: &Path,
    ) -> Result<Self> {
        let members = meta.get("members").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        let radius = meta.get("mode_radius").and_then(|v| v.as_f64()).unwrap_or(0.01);
        let bias = parse_bias(meta.get("bias"));
        let bias_bw = meta
            .get("bias_bw")
            .and_then(|v| if v.is_null() { None } else { v.as_f64() });
        let net = load_net(meta, weights)?;
        let bw_model = match meta.get("bw_net") {
            Some(sub) if sub.is_object() => {
                let mut m2 = sub.clone();
                if let Some(obj) = m2.as_object_mut() {
                    obj.insert("kind".into(), Value::String(MODEL_KIND.into()));
                    obj.insert(
                        "feature_version".into(),
                        meta.get("feature_version").cloned().unwrap_or(Value::from(FEATURE_VERSION)),
                    );
                }
                let sw: HashMap<String, crate::npz::NpyArray> = weights
                    .iter()
                    .filter(|(k, _)| k.starts_with(BW_PREFIX))
                    .map(|(k, v)| (k[BW_PREFIX.len()..].to_string(), crate::npz::NpyArray { shape: v.shape.clone(), data: v.data.clone() }))
                    .collect();
                Some(Box::new(Self::from_parts(&m2, &sw, dir)?))
            }
            _ => None,
        };
        Ok(Self {
            path: dir.to_path_buf(),
            members,
            radius,
            bias,
            bias_bw,
            net,
            bw_model,
        })
    }

    pub fn name(&self) -> String {
        self.path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "(unsaved)".to_string())
    }

    fn forward_member(m: &Member, x: &[f64]) -> f64 {
        let mut h: Vec<f64> = x.to_vec();
        for l in &m.layers {
            let mut out = vec![0.0f64; l.out];
            for j in 0..l.out {
                let row = &l.w[j * l.in_..(j + 1) * l.in_];
                let mut acc = 0.0f64;
                for i in 0..l.in_ {
                    acc += h[i] * row[i];
                }
                out[j] = gelu(acc + l.b[j]);
            }
            h = out;
        }
        let mut acc = 0.0f64;
        for i in 0..h.len() {
            acc += h[i] * m.head_w[i];
        }
        acc + m.head_b
    }

    fn scores(&self, x: &[[f64; N_FEATURES]]) -> Vec<f64> {
        let n = x.len();
        let mut out = vec![0.0f64; n];
        let mut raw = Vec::with_capacity(n);
        for row in x {
            let mut z = [0.0f64; N_FEATURES];
            for i in 0..N_FEATURES {
                z[i] = ((row[i] - self.net.mu[i]) / self.net.sd[i]).clamp(-8.0, 8.0);
            }
            raw.push(z);
        }
        let k = self.net.members.len() as f64;
        for j in 0..n {
            let mut sum = 0.0f64;
            for m in &self.net.members {
                sum += Self::forward_member(m, &raw[j]);
            }
            out[j] = sum / k;
        }
        out
    }

    fn cell_weights(&self, z: &[f64], cnt: &[i64]) -> Vec<f64> {
        let n = z.len();
        let mut s = vec![0.0f64; n];
        let mut mx = f64::NEG_INFINITY;
        for i in 0..n {
            s[i] = z[i] + (cnt[i] as f64).ln();
            if s[i] > mx {
                mx = s[i];
            }
        }
        let mut p: Vec<f64> = s.iter().map(|&v| (v - mx).exp()).collect();
        let sum: f64 = p.iter().sum();
        for v in &mut p {
            *v /= sum;
        }
        p
    }

    fn pool_mode(&self, m: &[[f64; 3]], p: &[f64]) -> ([f64; 3], Vec<bool>) {
        let nc = m.len();
        let mut order: Vec<usize> = (0..nc).collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then_with(|| a.cmp(&b)));
        let top: Vec<usize> = order.into_iter().take(MODE_TOP).collect();
        let mut best = -1.0f64;
        let mut bi = top[0];
        for (j, &i) in top.iter().enumerate() {
            let mj = m[i];
            let mut w = 0.0f64;
            for &t in &top {
                let mt = m[t];
                let d = (mt[0] - mj[0]).abs().max((mt[1] - mj[1]).abs()).max((mt[2] - mj[2]).abs());
                if d <= self.radius {
                    w += p[t];
                }
            }
            let _ = j;
            if w > best {
                best = w;
                bi = i;
            }
        }
        let mb = m[bi];
        let mut near = vec![false; nc];
        let mut sum = [0.0f64; 3];
        let mut wsum = 0.0f64;
        for i in 0..nc {
            let mi = m[i];
            let d = (mi[0] - mb[0]).abs().max((mi[1] - mb[1]).abs()).max((mi[2] - mb[2]).abs());
            if d <= self.radius {
                near[i] = true;
                for c in 0..3 {
                    sum[c] += p[i] * mi[c];
                }
                wsum += p[i];
            }
        }
        (if wsum > 0.0 {
            [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum]
        } else {
            [0.0, 0.0, 0.0]
        }, near)
    }

    pub fn predict_cells(&self, cells: &RollCells, bias: bool, bw: bool) -> Result<([f64; 3], Vec<f64>, Vec<bool>)> {
        if bw {
            if let Some(bwm) = &self.bw_model {
                return bwm.predict_cells(cells, bias, true);
            }
        }
        let z = self.scores(&cells.x);
        let p = self.cell_weights(&z, &cells.cnt);
        let (mut col, near) = self.pool_mode(&cells.m, &p);
        if bias {
            if bw {
                let corr = self.bias_bw.unwrap_or((self.bias[0] + self.bias[1] + self.bias[2]) / 3.0);
                for c in 0..3 {
                    col[c] -= corr;
                }
            } else {
                for c in 0..3 {
                    col[c] -= self.bias[c];
                }
            }
        }
        Ok((col, p, near))
    }

    pub fn predict_roll(
        &self,
        frames: &[FramePixels],
        stems: &[String],
        factors: &[f64],
        bw: bool,
        cells: Option<&RollCells>,
    ) -> Result<RollPrediction> {
        let owned;
        let cells = match cells {
            Some(c) => c,
            None => {
                owned = roll_cells(frames)?;
                &owned
            }
        };
        let (col, p, near) = self.predict_cells(cells, true, bw)?;
        let mut wts = Vec::new();
        let mut pf_idx = Vec::new();
        for (idx, &pc) in cells.pair_cell.iter().enumerate() {
            if near[pc] {
                let w = p[pc] * cells.pair_cnt[idx] as f64 / cells.cnt[pc] as f64;
                wts.push(w);
                pf_idx.push(cells.pair_frame[idx]);
            }
        }
        let mut per_frame = vec![0.0f64; frames.len()];
        for (i, &f) in pf_idx.iter().enumerate() {
            if f < per_frame.len() {
                per_frame[f] += wts[i];
            }
        }
        let mut wi = 0usize;
        let mut best = f64::NEG_INFINITY;
        for (i, &v) in per_frame.iter().enumerate() {
            if i == 0 || v > best {
                best = v;
                wi = i;
            }
        }
        let rgb_norm = [10.0f64.powf(col[0]), 10.0f64.powf(col[1]), 10.0f64.powf(col[2])];
        let fac = factors[wi];
        let mass: f64 = near
            .iter()
            .enumerate()
            .filter(|(_, b)| **b)
            .map(|(i, _)| p[i])
            .sum();
        Ok(RollPrediction {
            rgb_norm,
            winner_index: wi,
            winner_stem: stems[wi].clone(),
            winner_factor: fac,
            winner_rgb: [rgb_norm[0] * fac, rgb_norm[1] * fac, rgb_norm[2] * fac],
            mass,
            cells_count: p.len(),
            model: self.name(),
        })
    }
}

fn parse_bias(v: Option<&Value>) -> [f64; 3] {
    if let Some(a) = v.and_then(|x| x.as_array()) {
        if a.len() >= 3 {
            return [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            ];
        }
    }
    [0.0, 0.0, 0.0]
}

pub struct RollPrediction {
    pub rgb_norm: [f64; 3],
    pub winner_index: usize,
    pub winner_stem: String,
    pub winner_factor: f64,
    pub winner_rgb: [f64; 3],
    pub mass: f64,
    pub cells_count: usize,
    pub model: String,
}

// ---------------------------------------------------------------------------
// Base mask / rect
// ---------------------------------------------------------------------------

/// Python `base_mask`: canonical-resolution boolean mask of a frame's pixels
/// within `radius` (worst channel, D) of the base colour.
pub fn base_mask(fp: &FramePixels, rgb_norm: [f64; 3], radius: f64) -> Vec<bool> {
    let mut mask = vec![false; fp.canon_h * fp.canon_w];
    let lc = [rgb_norm[0].log10(), rgb_norm[1].log10(), rgb_norm[2].log10()];
    for i in 0..fp.l.len() {
        let d = (fp.l[i][0] as f64 - lc[0])
            .abs()
            .max((fp.l[i][1] as f64 - lc[1]).abs())
            .max((fp.l[i][2] as f64 - lc[2]).abs());
        if d <= radius {
            let x = fp.x[i] as usize;
            let y = fp.y[i] as usize;
            if y < fp.canon_h && x < fp.canon_w {
                mask[y * fp.canon_w + x] = true;
            }
        }
    }
    mask
}

/// Python `largest_true_rectangle`: (x, y, w, h, area).
pub fn largest_true_rectangle(mask: &[bool], w: usize, h: usize) -> (usize, usize, usize, usize, usize) {
    let mut heights = vec![0usize; w];
    let mut best = (0usize, 0usize, 0usize, 0usize, 0usize);
    for row in 0..h {
        for c in 0..w {
            if mask[row * w + c] {
                heights[c] += 1;
            } else {
                heights[c] = 0;
            }
        }
        let mut stack: Vec<usize> = Vec::new();
        let mut c = 0usize;
        while c <= w {
            let cur = if c < w { heights[c] } else { 0 };
            if stack.is_empty() || cur >= heights[*stack.last().unwrap()] {
                stack.push(c);
                c += 1;
            } else {
                let top = stack.pop().unwrap();
                let ht = heights[top];
                let left = if let Some(&s) = stack.last() { s + 1 } else { 0 };
                let area = ht * (c - left);
                if area > best.4 {
                    best = (left, row + 1 - ht, c - left, ht, area);
                }
            }
        }
    }
    best
}

/// Python `largest_mask_rect`: ((x, y, w, h), area fraction) or None.
pub fn largest_mask_rect(mask: &[bool], w: usize, h: usize) -> Option<((usize, usize, usize, usize), f64)> {
    let stride = ((w as f64 * RECT_STRIDE_FRAC).round_ties_even() as i64).max(1) as usize;
    let cw = (w / stride).max(1);
    let ch = (h / stride).max(1);
    let src: Vec<f32> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let coarse = if cw == w && ch == h {
        src
    } else {
        area_resize(&src, w, h, 1, cw, ch)
    };
    let solid_thr = RECT_SOLID_FRAC as f32 as f64;
    let solid: Vec<bool> = coarse.iter().map(|&v| v as f64 >= solid_thr).collect();
    let (cx, cy, crw, crh, carea) = largest_true_rectangle(&solid, cw, ch);
    if carea == 0 {
        return None;
    }
    let sx = w as f64 / cw as f64;
    let sy = h as f64 / ch as f64;
    let px = ((cx as f64 * sx).round_ties_even() as i64).clamp(0, w as i64 - 1) as usize;
    let py = ((cy as f64 * sy).round_ties_even() as i64).clamp(0, h as i64 - 1) as usize;
    let pw = ((crw as f64 * sx).round_ties_even() as i64)
        .max(1)
        .min((w - px) as i64) as usize;
    let ph = ((crh as f64 * sy).round_ties_even() as i64)
        .max(1)
        .min((h - py) as i64) as usize;
    Some(((px, py, pw, ph), carea as f64 / (cw * ch) as f64))
}

// ---------------------------------------------------------------------------
// Model resolution + cache
// ---------------------------------------------------------------------------

fn has_model(dir: &Path) -> bool {
    dir.join("model.json").is_file() && dir.join("weights.npz").is_file()
}

/// `film_base_nn.resolve_model_dir`: a model NAME (folder under
/// `auto_negadoctor/presets/stages/film_base/`), a model folder, or a
/// calibration session folder (its `model/` subfolder).
pub fn resolve_model_dir(name_or_path: &str, session_dir: Option<&Path>) -> Option<PathBuf> {
    let p = Path::new(name_or_path);
    for cand in [p.to_path_buf(), p.join("model")] {
        if has_model(&cand) {
            return Some(cand);
        }
    }
    let rels = [format!("auto_negadoctor/presets/stages/film_base/{}", name_or_path)];
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut d = exe.parent().map(|x| x.to_path_buf());
        while let Some(cur) = d {
            roots.push(cur.clone());
            d = cur.parent().map(|x| x.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut d = Some(cwd);
        while let Some(cur) = d {
            roots.push(cur.clone());
            d = cur.parent().map(|x| x.to_path_buf());
        }
    }
    if let Some(sd) = session_dir {
        let mut d = Some(sd.to_path_buf());
        while let Some(cur) = d {
            roots.push(cur.clone());
            d = cur.parent().map(|x| x.to_path_buf());
        }
    }
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        if let Some(repo) = Path::new(manifest).parent() {
            roots.push(repo.to_path_buf());
        }
    }
    for root in roots {
        for rel in &rels {
            let cand = root.join(rel);
            if has_model(&cand) {
                return Some(cand);
            }
        }
        if !Path::new(name_or_path).is_absolute() {
            let calib = root.join(format!("auto_negadoctor/tests/calibrations/{}/model", name_or_path));
            if has_model(&calib) {
                return Some(calib);
            }
        }
    }
    None
}

static MODEL_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<FilmBaseModel>>>> = OnceLock::new();

pub fn get_model(name_or_path: &str, session_dir: Option<&Path>) -> Result<Arc<FilmBaseModel>> {
    let dir = resolve_model_dir(name_or_path, session_dir)
        .ok_or_else(|| anyhow!("no NN film-base model at {:?}", name_or_path))?;
    let key = dir.canonicalize().unwrap_or_else(|_| dir.clone());
    let cache = MODEL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = cache.lock() {
        if let Some(m) = map.get(&key) {
            return Ok(m.clone());
        }
    }
    let model = Arc::new(FilmBaseModel::load(&dir)?);
    if let Ok(mut map) = cache.lock() {
        map.insert(key, model.clone());
    }
    Ok(model)
}
