//! Pure math for darktable's negadoctor module: forward render, B&W
//! neutralization, sRGB display path, parameter blob codec, colour wheels and
//! the manual-vignette correction field.  Exact port of `nega_model.py`.

use serde::{Deserialize, Serialize};

pub const THR: f64 = 2.3283064365386963e-10;

pub const DMIN_RANGE: (f64, f64) = (1e-5, 1.5);
pub const WB_RANGE: (f64, f64) = (0.25, 2.0);
pub const DMAX_RANGE: (f64, f64) = (0.1, 6.0);
pub const OFFSET_RANGE: (f64, f64) = (-1.0, 1.0);
pub const BLACK_RANGE: (f64, f64) = (-0.5, 0.5);
pub const GAMMA_RANGE: (f64, f64) = (1.0, 8.0);
pub const SOFT_CLIP_RANGE: (f64, f64) = (1e-4, 1.0);
pub const EXPOSURE_RANGE: (f64, f64) = (0.5, 2.0);

pub const GAMMA_DEFAULT: f64 = 4.0;
pub const SOFT_CLIP_DEFAULT: f64 = 0.75;

pub const PRINT_PARAMS: [&str; 6] = [
    "D_max", "offset", "black", "gamma", "soft_clip", "exposure",
];
pub const WB_NAMES: [&str; 2] = ["wb_shadows", "wb_highlights"];

pub fn clamp(v: f64, r: (f64, f64)) -> f64 {
    v.max(r.0).min(r.1)
}

pub fn print_range(name: &str) -> (f64, f64) {
    match name {
        "D_max" => DMAX_RANGE,
        "offset" => OFFSET_RANGE,
        "black" => BLACK_RANGE,
        "gamma" => GAMMA_RANGE,
        "soft_clip" => SOFT_CLIP_RANGE,
        "exposure" => EXPOSURE_RANGE,
        _ => (-1.0e30, 1.0e30),
    }
}

pub const SRGB_TO_REC2020: [[f64; 3]; 3] = [
    [0.6274039, 0.3292830, 0.0433131],
    [0.0690973, 0.9195404, 0.0113623],
    [0.0163914, 0.0880133, 0.8955953],
];
pub const REC2020_TO_SRGB: [[f64; 3]; 3] = [
    [1.6604909894931006, -0.5876410557006542, -0.0728499337924463],
    [-0.12455049334510543, 1.1328998900507576, -0.00834939670565247],
    [-0.01815068934511653, -0.10057890912624558, 1.118729598471362],
];
pub const M_REC2020_TO_XYZ: [[f64; 3]; 3] = [
    [0.6369580, 0.1446169, 0.1688810],
    [0.2627002, 0.6779981, 0.0593017],
    [0.0, 0.0280727, 1.0609851],
];
pub const M_XYZ_TO_REC2020: [[f64; 3]; 3] = [
    [1.7166513102780556, -0.35567078095901633, -0.25336633660535957],
    [-0.6666843406705346, 1.6164811609006098, 0.01576858834059109],
    [0.01763986081457856, -0.04277062013935403, 0.942103082456192],
];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Params {
    #[serde(default = "default_film_stock")]
    pub film_stock: i32,
    #[serde(rename = "Dmin")]
    pub dmin: [f64; 3],
    pub wb_high: [f64; 3],
    pub wb_low: [f64; 3],
    #[serde(rename = "D_max")]
    pub d_max: f64,
    pub offset: f64,
    pub black: f64,
    pub gamma: f64,
    pub soft_clip: f64,
    pub exposure: f64,
}

fn default_film_stock() -> i32 { 1 }

impl Default for Params {
    fn default() -> Self {
        Self {
            film_stock: 1,
            dmin: [1.13, 0.49, 0.27],
            wb_high: [1.0; 3],
            wb_low: [1.0; 3],
            d_max: 1.6,
            offset: -0.05,
            black: 0.0755,
            gamma: GAMMA_DEFAULT,
            soft_clip: SOFT_CLIP_DEFAULT,
            exposure: 0.9245,
        }
    }
}

impl Params {
    pub fn encode_hex(&self) -> String {
        let mut b = Vec::with_capacity(76);
        b.extend_from_slice(&(self.film_stock as i32).to_le_bytes());
        let f = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
        f(&mut b, self.dmin[0] as f32);
        f(&mut b, self.dmin[1] as f32);
        f(&mut b, self.dmin[2] as f32);
        f(&mut b, 0.0);
        f(&mut b, self.wb_high[0] as f32);
        f(&mut b, self.wb_high[1] as f32);
        f(&mut b, self.wb_high[2] as f32);
        f(&mut b, 1.0);
        f(&mut b, self.wb_low[0] as f32);
        f(&mut b, self.wb_low[1] as f32);
        f(&mut b, self.wb_low[2] as f32);
        f(&mut b, 1.0);
        f(&mut b, self.d_max as f32);
        f(&mut b, self.offset as f32);
        f(&mut b, self.black as f32);
        f(&mut b, self.gamma as f32);
        f(&mut b, self.soft_clip as f32);
        f(&mut b, self.exposure as f32);
        hex_encode(&b)
    }

    pub fn decode_hex(hex: &str) -> Option<Self> {
        let b = hex_decode(hex)?;
        if b.len() < 76 { return None; }
        let stock = i32::from_le_bytes(b[0..4].try_into().ok()?);
        let get = |i: usize| -> f64 {
            f32::from_le_bytes(b[4 + i * 4..8 + i * 4].try_into().unwrap()) as f64
        };
        Some(Self {
            film_stock: stock,
            dmin: [get(0), get(1), get(2)],
            wb_high: [get(4), get(5), get(6)],
            wb_low: [get(8), get(9), get(10)],
            d_max: get(12),
            offset: get(13),
            black: get(14),
            gamma: get(15),
            soft_clip: get(16),
            exposure: get(17),
        })
    }

    pub fn effective_dmin(&self) -> [f64; 3] {
        if self.film_stock == 0 {
            [self.dmin[0]; 3]
        } else {
            self.dmin
        }
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 15) as usize] as char);
    }
    s
}

pub fn hex_decode(s: &str) -> Option<Vec<u8>> {
    let s = s.trim();
    if s.len() % 2 != 0 { return None; }
    let val = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len() / 2);
    for i in (0..b.len()).step_by(2) {
        out.push((val(b[i])? << 4) | val(b[i + 1])?);
    }
    Some(out)
}

#[inline]
pub fn linear_to_srgb_one(a: f64) -> f64 {
    let a = a.max(0.0).min(1.0);
    if a <= 0.0031308 { a * 12.92 } else { 1.055 * a.powf(1.0 / 2.4) - 0.055 }
}

#[inline]
pub fn srgb_to_linear_one(x: f64) -> f64 {
    if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
}

/// One pixel of negadoctor's forward model in linear Rec2020.
pub struct RenderCoeffs {
    dmin: [f64; 3],
    wb_high_c: [f64; 3],
    offset_c: [f64; 3],
    black_c: f64,
    gamma: f64,
    soft_clip: f64,
    soft_comp: f64,
    exposure: f64,
}

impl RenderCoeffs {
    pub fn new(p: &Params) -> Self {
        let dmin = p.effective_dmin();
        let wb_high_c = [p.wb_high[0] / p.d_max, p.wb_high[1] / p.d_max, p.wb_high[2] / p.d_max];
        let offset_c = [
            p.wb_high[0] * p.offset * p.wb_low[0],
            p.wb_high[1] * p.offset * p.wb_low[1],
            p.wb_high[2] * p.offset * p.wb_low[2],
        ];
        Self {
            dmin,
            wb_high_c,
            offset_c,
            black_c: -p.exposure * (1.0 + p.black),
            gamma: p.gamma,
            soft_clip: p.soft_clip,
            soft_comp: 1.0 - p.soft_clip,
            exposure: p.exposure,
        }
    }

    #[inline]
    pub fn apply_one(&self, c: usize, lin: f64) -> f64 {
        let pix = lin.max(THR);
        let log_density = (pix / self.dmin[c]).log10();
        let corrected = self.wb_high_c[c] * log_density + self.offset_c[c];
        let print_linear = (-(self.exposure * 10f64.powf(corrected) + self.black_c)).max(0.0);
        let pg = print_linear.powf(self.gamma);
        if pg > self.soft_clip {
            self.soft_clip
                + (1.0 - (-(pg - self.soft_clip) / self.soft_comp).exp()) * self.soft_comp
        } else {
            pg.min(1.0)
        }
    }

    #[inline]
    pub fn apply_pixel(&self, rgb: [f64; 3]) -> [f64; 3] {
        [self.apply_one(0, rgb[0]), self.apply_one(1, rgb[1]), self.apply_one(2, rgb[2])]
    }
}

const PREVIEW_E_MIN: i32 = -24;
const PREVIEW_E_MAX: i32 = 6;
const PREVIEW_MANT_BITS: usize = 10;
const PREVIEW_MANT_N: usize = 1 << PREVIEW_MANT_BITS;
const PREVIEW_ROWS: usize = (PREVIEW_E_MAX - PREVIEW_E_MIN + 2) as usize;

static PREVIEW_SRGB_LUT: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
fn preview_srgb_lut() -> &'static [f64] {
    PREVIEW_SRGB_LUT.get_or_init(|| {
        const N: usize = 4096;
        let mut t = vec![0.0f64; N + 1];
        for i in 0..=N {
            t[i] = linear_to_srgb_one(i as f64 / N as f64);
        }
        t
    })
}

/// Fast interactive-render variant of `render_srgb8` for the UI preview: the
/// per-channel print transfer function is tabulated per 2^-10 relative step
/// with linear interpolation (max error ~2.5e-7 linear) and the sRGB OETF is
/// looked up in a 4096-entry table.  Output is visually identical to
/// `render_srgb8` (u8 differences only at rare rounding boundaries) while
/// running an order of magnitude faster during live edits.
pub fn render_srgb8_preview(lin: &[f32], w: usize, h: usize, params: &Params) -> Vec<u8> {
    use rayon::prelude::*;
    let rc = RenderCoeffs::new(params);
    let stride = PREVIEW_ROWS * PREVIEW_MANT_N;
    let mut tbl = vec![0.0f64; 3 * stride];
    tbl.par_chunks_mut(stride).enumerate().for_each(|(c, chunk)| {
        for ei in 0..PREVIEW_ROWS {
            let e = PREVIEW_E_MIN + ei as i32;
            for m in 0..PREVIEW_MANT_N {
                let bits = (((e + 127) as u32) << 23) | ((m as u32) << (23 - PREVIEW_MANT_BITS));
                chunk[ei * PREVIEW_MANT_N + m] = rc.apply_one(c, f32::from_bits(bits) as f64);
            }
        }
    });
    let thr_v = [rc.apply_one(0, THR), rc.apply_one(1, THR), rc.apply_one(2, THR)];
    let sl = preview_srgb_lut();
    let low_mask = (1u32 << (23 - PREVIEW_MANT_BITS)) - 1;
    let low_scale = 1.0 / (1u32 << (23 - PREVIEW_MANT_BITS)) as f64;
    let mut out = vec![0u8; w * h * 3];
    let row_fn = |y: usize, row: &mut [u8]| {
        let base = y * w * 3;
        for x in 0..w {
            let i = base + x * 3;
            let mut pc = [0.0f64; 3];
            for c in 0..3 {
                let xv = lin[i + c];
                pc[c] = if (xv as f64) <= THR {
                    thr_v[c]
                } else {
                    let bits = xv.to_bits();
                    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
                    if exp < PREVIEW_E_MIN || exp > PREVIEW_E_MAX {
                        rc.apply_one(c, xv as f64)
                    } else {
                        let m = ((bits >> (23 - PREVIEW_MANT_BITS)) & (PREVIEW_MANT_N as u32 - 1)) as usize;
                        let low = bits & low_mask;
                        let idx = c * stride + (exp - PREVIEW_E_MIN) as usize * PREVIEW_MANT_N + m;
                        let v0 = tbl[idx];
                        let v1 = tbl[idx + 1];
                        v0 + (v1 - v0) * (low as f64 * low_scale)
                    }
                };
            }
            for c in 0..3 {
                let m = (REC2020_TO_SRGB[c][0] * pc[0]
                    + REC2020_TO_SRGB[c][1] * pc[1]
                    + REC2020_TO_SRGB[c][2] * pc[2])
                    .max(0.0)
                    .min(1.0);
                let u = m * 4096.0;
                let idx = (u as usize).min(4095);
                let s = sl[idx] + (sl[idx + 1] - sl[idx]) * (u - idx as f64);
                row[x * 3 + c] = (s * 255.0 + 0.5).floor().max(0.0).min(255.0) as u8;
            }
        }
    };
    if w * h >= 100_000 {
        out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| row_fn(y, row));
    } else {
        for (y, row) in out.chunks_mut(w * 3).enumerate() {
            row_fn(y, row);
        }
    }
    out
}

/// Full display path for one linear Rec2020 pixel: render -> Rec2020->sRGB
/// matrix + clip -> sRGB OETF -> 0..255.
#[inline]
pub fn render_pixel_srgb8(rc: &RenderCoeffs, lin: [f64; 3]) -> [u8; 3] {
    let p = rc.apply_pixel(lin);
    let mut out = [0u8; 3];
    for c in 0..3 {
        let m = REC2020_TO_SRGB[c][0] * p[0]
            + REC2020_TO_SRGB[c][1] * p[1]
            + REC2020_TO_SRGB[c][2] * p[2];
        let s = linear_to_srgb_one(m);
        out[c] = (s * 255.0 + 0.5).floor().max(0.0).min(255.0) as u8;
    }
    out
}

/// Render a linear Rec2020 float image (row-major RGB f32) to sRGB RGB8.
/// Uses rayon across rows for large frames.
pub fn render_srgb8(lin: &[f32], w: usize, h: usize, params: &Params) -> Vec<u8> {
    use rayon::prelude::*;
    let rc = RenderCoeffs::new(params);
    let mut out = vec![0u8; w * h * 3];
    if w * h >= 100_000 {
        out.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
            let base = y * w * 3;
            for x in 0..w {
                let i = base + x * 3;
                let px = [lin[i] as f64, lin[i + 1] as f64, lin[i + 2] as f64];
                let q = render_pixel_srgb8(&rc, px);
                row[x * 3] = q[0];
                row[x * 3 + 1] = q[1];
                row[x * 3 + 2] = q[2];
            }
        });
    } else {
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let px = [lin[i] as f64, lin[i + 1] as f64, lin[i + 2] as f64];
                let q = render_pixel_srgb8(&rc, px);
                out[i] = q[0];
                out[i + 1] = q[1];
                out[i + 2] = q[2];
            }
        }
    }
    out
}

/// sRGB uint8 -> linear Rec2020 (used for JPEG/PNG fallback).
pub fn linearize_srgb_export(rgb: &[u8]) -> Vec<f32> {
    linearize_srgb8(rgb)
}

pub fn linearize_srgb8(rgb: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rgb.len());
    for px in rgb.chunks_exact(3) {
        let r = srgb_to_linear_one(px[0] as f64 / 255.0);
        let g = srgb_to_linear_one(px[1] as f64 / 255.0);
        let b = srgb_to_linear_one(px[2] as f64 / 255.0);
        let v = [r, g, b];
        for c in 0..3 {
            let x = SRGB_TO_REC2020[c][0] * v[0]
                + SRGB_TO_REC2020[c][1] * v[1]
                + SRGB_TO_REC2020[c][2] * v[2];
            out.push(x.max(0.0) as f32);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Black & white neutralization helpers
// ---------------------------------------------------------------------------

pub const BW_SLOPE_RANGE: (f64, f64) = (0.95, 1.05);
pub const BW_MIN_RANGE_D: f64 = 0.3;
pub const BW_TINT_MAX_D: f64 = 0.002;

pub fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() { return 0.0; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Linear-interpolated percentile (numpy's default linear method).
pub fn percentile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() { return 0.0; }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pos = (q / 100.0) * (values.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi { values[lo] } else {
        let t = pos - lo as f64;
        values[lo] * (1.0 - t) + values[hi] * t
    }
}

/// Fit (a, k) of a B&W frame from its linear-negative pixels.
pub fn bw_neutral_fit(rows: &[[f32; 3]], dmin: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let n = rows.len();
    if n < 16 { return ([0.0; 3], [1.0; 3]); }
    let mut m = Vec::with_capacity(n);
    let mut d = Vec::with_capacity(n);
    for r in rows {
        let mut drow = [0.0; 3];
        for c in 0..3 {
            let px = (r[c] as f64).max(THR);
            drow[c] = (dmin[c].max(THR) / px).log10();
        }
        m.push((drow[0] + drow[1] + drow[2]) / 3.0);
        d.push(drow);
    }
    let mut m_sorted = m.clone();
    let lo = percentile(&mut m_sorted, 1.0);
    let mut m_sorted2 = m.clone();
    let hi = percentile(&mut m_sorted2, 99.0);
    let mut sel_idx: Vec<usize> = (0..n).filter(|&i| m[i] >= lo && m[i] <= hi).collect();
    if sel_idx.len() < 16 { sel_idx = (0..n).collect(); }
    let mean_m: f64 = sel_idx.iter().map(|&i| m[i]).sum::<f64>() / sel_idx.len() as f64;
    let mut a = [0.0; 3];
    let mut k = [1.0; 3];
    if hi - lo < BW_MIN_RANGE_D {
        for c in 0..3 {
            let mut diffs: Vec<f64> = sel_idx.iter().map(|&i| d[i][c] - m[i]).collect();
            a[c] = median(&mut diffs);
        }
    } else {
        let mut dmean = [0.0; 3];
        for c in 0..3 {
            dmean[c] = sel_idx.iter().map(|&i| d[i][c]).sum::<f64>() / sel_idx.len() as f64;
        }
        let sum_mc2: f64 = sel_idx.iter().map(|&i| (m[i] - mean_m).powi(2)).sum();
        let denom = sum_mc2.max(THR);
        for c in 0..3 {
            let num: f64 = sel_idx.iter().map(|&i| (m[i] - mean_m) * (d[i][c] - dmean[c])).sum();
            k[c] = (num / denom).max(BW_SLOPE_RANGE.0).min(BW_SLOPE_RANGE.1);
            a[c] = dmean[c] - k[c] * mean_m;
        }
    }
    let km = (k[0] + k[1] + k[2]) / 3.0;
    let am = (a[0] + a[1] + a[2]) / 3.0;
    ([a[0] - am, a[1] - am, a[2] - am], [k[0] / km, k[1] / km, k[2] / km])
}

/// (Dmin, wb_low, wb_high) that print a B&W frame neutral grey.
pub fn bw_neutralize(dmin: [f64; 3], a: [f64; 3], k: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let mut d = [0.0; 3];
    let mut wh = [0.0; 3];
    let mut wl = [0.0; 3];
    for c in 0..3 {
        d[c] = dmin[c] * 10f64.powf(-a[c]);
        wh[c] = 1.0 / k[c];
        wl[c] = k[c];
    }
    let wh_min = wh[0].min(wh[1]).min(wh[2]);
    let wl_max = wl[0].max(wl[1]).max(wl[2]);
    for c in 0..3 { wh[c] /= wh_min; wl[c] /= wl_max; }
    (d, wl, wh)
}

pub fn bw_film_stock(dmins: &[[f64; 3]]) -> (i32, Vec<[f64; 3]>) {
    let mut dev = 0.0f64;
    let logs: Vec<[f64; 3]> = dmins.iter().map(|d| {
        [d[0].max(THR).log10(), d[1].max(THR).log10(), d[2].max(THR).log10()]
    }).collect();
    for row in &logs {
        let m = (row[0] + row[1] + row[2]) / 3.0;
        for c in 0..3 { dev = dev.max((row[c] - m).abs()); }
    }
    if dev <= BW_TINT_MAX_D {
        let out = logs.iter().map(|row| {
            let g = 10f64.powf((row[0] + row[1] + row[2]) / 3.0);
            [g, g, g]
        }).collect();
        (0, out)
    } else {
        (1, dmins.to_vec())
    }
}

/// B&W film-base pick moves only the Dmin LEVEL: scale the grey Dmin so its
/// geometric mean matches `rgb`'s.
pub fn bw_level(dmin: [f64; 3], rgb: [f64; 3]) -> [f64; 3] {
    let cur = (dmin[0].max(THR) * dmin[1].max(THR) * dmin[2].max(THR)).powf(1.0 / 3.0);
    let want = (rgb[0].max(THR) * rgb[1].max(THR) * rgb[2].max(THR)).powf(1.0 / 3.0);
    if cur <= 0.0 { return dmin; }
    let s = want / cur;
    [dmin[0] * s, dmin[1] * s, dmin[2] * s]
}

// ---------------------------------------------------------------------------
// Colour wheel <-> white balance
// ---------------------------------------------------------------------------

pub const WHEEL_MAX_CHROMA: f64 = 0.9;

pub fn wheel_axes() -> [[f64; 2]; 3] {
    let a = [90.0f64.to_radians(), 210.0f64.to_radians(), 330.0f64.to_radians()];
    [[a[0].cos(), a[0].sin()], [a[1].cos(), a[1].sin()], [a[2].cos(), a[2].sin()]]
}

pub fn wb_to_wheel(wb: [f64; 3]) -> (f64, f64) {
    let lw = [
        wb[0].max(WB_RANGE.0).min(WB_RANGE.1).ln(),
        wb[1].max(WB_RANGE.0).min(WB_RANGE.1).ln(),
        wb[2].max(WB_RANGE.0).min(WB_RANGE.1).ln(),
    ];
    let mean = (lw[0] + lw[1] + lw[2]) / 3.0;
    let d = [lw[0] - mean, lw[1] - mean, lw[2] - mean];
    let axes = wheel_axes();
    // _WHEEL_AXES.T @ d
    let px = axes[0][0] * d[0] + axes[1][0] * d[1] + axes[2][0] * d[2];
    let py = axes[0][1] * d[0] + axes[1][1] * d[1] + axes[2][1] * d[2];
    (py.atan2(px), (px.hypot(py) / WHEEL_MAX_CHROMA).min(1.0))
}

pub fn wheel_to_wb(angle: f64, radius: f64, kind: &str) -> [f64; 3] {
    let mag = radius.max(0.0).min(1.0) * WHEEL_MAX_CHROMA;
    let p = [angle.cos() * mag, angle.sin() * mag];
    let axes = wheel_axes();
    let mut wb = [0.0; 3];
    for c in 0..3 {
        let d = (2.0 / 3.0) * (axes[c][0] * p[0] + axes[c][1] * p[1]);
        wb[c] = d.exp();
    }
    if kind == "low" {
        let m = wb[0].max(wb[1]).max(wb[2]);
        for v in &mut wb { *v /= m; }
    } else {
        let m = wb[0].min(wb[1]).min(wb[2]);
        for v in &mut wb { *v /= m; }
    }
    [clamp(wb[0], WB_RANGE), clamp(wb[1], WB_RANGE), clamp(wb[2], WB_RANGE)]
}

// ---------------------------------------------------------------------------
// Vignette (darktable lens manual vignette)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Vignette {
    pub strength: f64,
    pub radius: f64,
    pub steepness: f64,
}

pub fn vignette_spline(r: f64, strength: f64, radius: f64, steepness: f64) -> f64 {
    let b = 1.0 + radius * 10.0;
    let mul = -steepness / b.tanh();
    let s = steepness + mul * (b * (1.0 - r)).tanh();
    1.0 + 2.0 * strength * s
}

pub fn vignette_field(h: usize, w: usize, p: &Vignette) -> Vec<f32> {
    let mut out = vec![1.0f32; w * h];
    if p.strength <= 0.0 { return out; }
    let cx = (w as f64 - 1.0) / 2.0;
    let cy = (h as f64 - 1.0) / 2.0;
    let diag = cx.hypot(cy);
    if diag <= 0.0 { return out; }
    for y in 0..h {
        let dy = y as f64 - cy;
        for x in 0..w {
            let dx = x as f64 - cx;
            let r = (dx.hypot(dy) / diag).min(1.0);
            out[y * w + x] = vignette_spline(r, p.strength, p.radius, p.steepness) as f32;
        }
    }
    out
}
