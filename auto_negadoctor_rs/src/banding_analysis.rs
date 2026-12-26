//! Scanner-banding analysis: port of `banding.py` (main stripe detection and
//! measurement) + the analysis part of `banding_pattern.py` (faint column
//! pattern, offsets, registration and per-frame correction).  The correction
//! side lives in `banding.rs`.

use crate::banding::{Band, BandPattern, OffsetCol};
use crate::orientation;
use base64::Engine;
use rayon::prelude::*;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

fn prof_on() -> bool {
    std::env::var("NEGA_PROFILE").ok().as_deref() == Some("1")
}

macro_rules! bmark {
    ($label:expr, $since:expr) => {
        if prof_on() {
            println!("PROFILE|{}|{:.3}s", $label, $since.elapsed().as_secs_f64());
        }
    };
}

/// Progress units allocated to scanner-banding work per roll frame (the
/// pipeline adds `progress_units(n_frames)` to its total for scanner rolls).
/// Units are millisecond-scale wall estimates calibrated to the current
/// per-stage speeds (sum 2282 + the per-frame remainder filled by finish()).
pub const PROGRESS_UNITS_PER_FRAME: u64 = 2300;
pub fn progress_units(frames: usize) -> u64 {
    frames as u64 * PROGRESS_UNITS_PER_FRAME
}

const PROG_MAIN_READ: u64 = 1700; // per scanner file read + strip extraction
const PROG_MAIN_MEASURE: u64 = 40; // per profile frame (after measurement)
const PROG_PAT_PREP: u64 = 200; // per frame prepared for the pattern fit
const PROG_PAT_ALIGN: u64 = 2; // per frame
const PROG_PAT_REG: u64 = 70; // per frame
const PROG_PAT_OFF: u64 = 30; // per frame
const PROG_PAT_FIT: u64 = 60; // per channel per frame (3 channels = 180)
pub const PROG_APPLY: u64 = 60; // per frame: apply_export to the loaded export

/// Scanner-banding progress sink: forwards delta units to the pipeline's
/// progress callback (thread-safe, called from rayon/prefetch workers too).
pub struct BandProgress {
    cb: Option<Arc<dyn Fn(u64) + Send + Sync>>,
    done: AtomicU64,
    total: u64,
}

impl BandProgress {
    pub fn new(cb: Option<Arc<dyn Fn(u64) + Send + Sync>>, total: u64) -> Self {
        Self { cb, done: AtomicU64::new(0), total }
    }
    #[inline]
    pub fn tick(&self, units: u64) {
        if let Some(cb) = &self.cb {
            let prev = self.done.fetch_add(units, Ordering::Relaxed);
            if prev < self.total {
                let left = self.total - prev;
                cb(units.min(left));
            }
        }
    }
    /// Fill any unused budget of this stage so later stages start at the right
    /// place (e.g. a scanner roll without a main stripe skips the pattern fit).
    pub fn finish(&self) {
        if let Some(cb) = &self.cb {
            let done = self.done.load(Ordering::Relaxed);
            if self.total > done {
                let left = self.total - done;
                self.done.fetch_add(left, Ordering::Relaxed);
                cb(left);
            }
        }
    }
}

// --- banding.py constants -------------------------------------------------
const EDGE_FRAC: f64 = 0.03;
const HP_FRAC: f64 = 0.015;
const PEAK_MIN: f64 = 0.008;
const PEAKS_PER_FRAME: usize = 6;
const CONSENSUS_TOL_FRAC: f64 = 0.012;
const MIN_SUPPORT_FRAC: f64 = 0.4;
const MIN_SUPPORT_FRAMES: usize = 3;
const MAX_BANDS: usize = 3;
const SHAPE_TOL_FRAC: f64 = 0.02;
const HALF_FRAC: f64 = 0.02;
const FLANK_IN_FRAC: f64 = 0.007;
const FLANK_OUT_FRAC: f64 = 0.02;
const CORE_FRAC: f64 = 0.004;
const ALIGN_FRAC: f64 = 0.006;
const SUPPORT_FRAC: f64 = 0.0045;
const TAPER_FRAC: f64 = 0.001;
const BASE_FLOOR: f64 = 0.02;
const TEMPLATE_STEP: f64 = 0.25;
const ALIGN_SEARCH: f64 = 3.0;
const AMP_RANGE: (f64, f64) = (0.0, 2.5);
const GROUP_FRAC: f64 = 0.005;
const CLEAN_TEX_REL: f64 = 1.5;
const CLEAN_TEX_ABS: f64 = 0.01;
const CLEAN_MIN_FRAC: f64 = 0.05;
const MIN_GAIN: f64 = 0.01;

// --- banding_pattern.py constants -----------------------------------------
pub const VERSION: i32 = 5;
const BIN_FRAC: f64 = 0.0067;
const TEX_FRAC: f64 = 0.0088;
const TEX_REL: f64 = 1.5;
const FLOOR: f32 = 0.03;
const CHUNK_FRAC: f64 = 0.09;
const MINLEN_FRAC: f64 = 0.0135;
const REJECT: f64 = 1.5;
const BORDER_FRAC: f64 = 0.01;
const HP_FRAC2: f64 = 0.073;
const MIX_LO_FRAC: f64 = 0.00114;
const MIX_HI_FRAC: f64 = 0.073;
const ITERS: usize = 12;
const ANDERSON: usize = 5;
const MIN_FRAMES: usize = 4;
const REG_HI_FRAC: f64 = 0.0093;
const REG_MAX_FRAC: f64 = 0.005;
const REG_MIN_LAG: f64 = 0.6;
const REG_MIN_R: f64 = 0.3;
const REG_WINDOWS: usize = 8;
const REG_ROUNDS: usize = 2;
const MIN_BINS: usize = 4;
const NEAR: usize = 8;
const RIDGE: f64 = 0.05;
const EDGE_FRAC2: f64 = 0.005;
const OWN_BANDS: (f64, f64) = (0.004, 0.016);
const MAX_CORR: f64 = 0.03;
const MIN_RMS: f64 = 0.0002;
const OFF_NB: [i64; 3] = [2, 3, 4];
const OFF_SPREAD: f64 = 0.03;
const OFF_WCAP: f64 = 2.0;
const OFF_Z: f64 = 5.5;
const OFF_SIGN: f64 = 0.85;
const OFF_MIN: f64 = 0.01;
const OFF_ROWS: usize = 25;

// ---------------------------------------------------------------------------
// numeric helpers (numpy-compatible)
// ---------------------------------------------------------------------------

fn round_n(v: f64, n: usize) -> f64 {
    format!("{:.*}", n, v).parse::<f64>().unwrap_or(v)
}

fn py_round_i(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// banding.py `_odd(round(...))`: max(3, int(k)) made odd.
fn odd_from_int(k: i64) -> usize {
    let k = k.max(3) as usize;
    if k % 2 == 0 { k + 1 } else { k }
}

/// banding_pattern.py `_odd(k)`: max(3, int(round(k))) made odd.
fn odd_py(k: f64) -> usize {
    odd_from_int(py_round_i(k))
}

fn median_f64(vals: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    if n % 2 == 1 {
        *vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
    } else {
        let hi = *vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1;
        let mut lo = f64::NEG_INFINITY;
        for &v in &vals[..mid] {
            if v > lo {
                lo = v;
            }
        }
        0.5 * (lo + hi)
    }
}

fn median_slice(vals: &[f64]) -> f64 {
    let mut v = vals.to_vec();
    median_f64(&mut v)
}

#[inline]
fn f64_sort_key(v: f64) -> u64 {
    let b = v.to_bits();
    let mask = ((b as i64) >> 63) as u64;
    b ^ (mask | 0x8000_0000_0000_0000)
}

#[inline]
fn sort_key_to_f64(k: u64) -> f64 {
    let b = if k & 0x8000_0000_0000_0000 != 0 { k ^ 0x8000_0000_0000_0000 } else { !k };
    f64::from_bits(b)
}

#[inline]
fn f32_sort_key(v: f32) -> u32 {
    let b = v.to_bits();
    let mask = ((b as i32) >> 31) as u32;
    b ^ (mask | 0x8000_0000)
}

#[inline]
fn sort_key_to_f32(k: u32) -> f32 {
    let b = if k & 0x8000_0000 != 0 { k ^ 0x8000_0000 } else { !k };
    f32::from_bits(b)
}

/// Median of sort keys (ascending u64 order); the caller fills them from
/// f64 values with `f64_sort_key`.
fn median_keys(keys: &mut [u64]) -> f64 {
    let n = keys.len();
    if n == 0 {
        return f64::NAN;
    }
    let mid = n / 2;
    keys.select_nth_unstable(mid);
    if n % 2 == 1 {
        sort_key_to_f64(keys[mid])
    } else {
        let hi = sort_key_to_f64(keys[mid]);
        let lo_k = *keys[..mid].iter().max().unwrap_or(&0);
        let lo = sort_key_to_f64(lo_k);
        0.5 * (lo + hi)
    }
}

/// numpy.quantile(vals, q) linear interpolation from f32 sort keys.
fn quantile_linear_keys(mut keys: Vec<u32>, q: f64) -> f64 {
    let n = keys.len();
    if n == 0 {
        return f64::NAN;
    }
    let pos = (n as f64 - 1.0) * q;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    keys.select_nth_unstable(lo);
    let vlo = sort_key_to_f32(keys[lo]) as f64;
    if lo == hi {
        return vlo;
    }
    let k = hi - lo - 1;
    let vhi = if k == 0 {
        sort_key_to_f32(*keys[lo + 1..].iter().min().unwrap()) as f64
    } else {
        let rest = &mut keys[lo + 1..];
        rest.select_nth_unstable(k);
        sort_key_to_f32(rest[k]) as f64
    };
    let t = pos - lo as f64;
    vlo + (vhi - vlo) * t
}

fn median_f32(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return f32::NAN;
    }
    let mut v: Vec<f32> = vals.to_vec();
    let n = v.len();
    let mid = n / 2;
    v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        v[mid]
    } else {
        let hi = v[mid];
        let mut lo = f32::NEG_INFINITY;
        for &x in &v[..mid] {
            if x > lo {
                lo = x;
            }
        }
        0.5f32 * (lo + hi)
    }
}

fn nanmedian(vals: &[f64]) -> f64 {
    let mut v: Vec<f64> = vals.iter().copied().filter(|x| x.is_finite()).collect();
    median_f64(&mut v)
}

/// numpy.quantile(vals, q) linear interpolation; vals are finite.
#[allow(dead_code)]
fn quantile_linear(vals: &[f64], q: f64) -> f64 {
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    let mut v = vals.to_vec();
    v.sort_unstable_by(|a, b| a.total_cmp(b));
    let pos = (n as f64 - 1.0) * q;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        v[lo]
    } else {
        let t = pos - lo as f64;
        v[lo] + (v[hi] - v[lo]) * t
    }
}

/// quantile of an owned vector without a full sort (same linear
/// interpolation as numpy.quantile)
fn reflect_index(i: isize, n: usize, reflect101: bool) -> usize {
    if n <= 1 {
        return 0;
    }
    if reflect101 {
        let period = 2 * n - 2;
        let r = i.rem_euclid(period as isize) as usize;
        if r >= n { period - r } else { r }
    } else {
        let period = 2 * n;
        let r = i.rem_euclid(period as isize) as usize;
        if r >= n { period - 1 - r } else { r }
    }
}

/// cv2.blur 1D on a float64 vector: kernel width `k`, anchor floor(k/2).
fn blur1d_f64(src: &[f64], k: usize, reflect101: bool) -> Vec<f64> {
    let n = src.len();
    let k = k.max(1);
    let anchor = (k / 2) as isize;
    let mut out = vec![0.0f64; n];
    if n == 0 {
        return out;
    }
    let inv = k as f64;
    let mut sum = 0.0f64;
    for j in 0..k {
        sum += src[reflect_index(j as isize - anchor, n, reflect101)];
    }
    out[0] = sum / inv;
    let n_i = n as isize;
    let i_lo = (anchor + 1).max(1) as usize;
    let i_hi_raw = n as isize + anchor - k as isize + 1;
    let i_hi = if i_hi_raw < 0 { 0 } else { (i_hi_raw as usize).min(n) };
    for i in 1..i_lo.min(n) {
        let out_i = reflect_index(i as isize - 1 - anchor, n, reflect101);
        let in_i = reflect_index(i as isize + k as isize - 1 - anchor, n, reflect101);
        sum += src[in_i] - src[out_i];
        out[i] = sum / inv;
    }
    for i in i_lo..i_hi {
        let oi = (i as isize - 1 - anchor) as usize;
        sum += src[oi + k] - src[oi];
        out[i] = sum / inv;
    }
    for i in i_hi.max(i_lo)..n {
        let _ = n_i;
        let out_i = reflect_index(i as isize - 1 - anchor, n, reflect101);
        let in_i = reflect_index(i as isize + k as isize - 1 - anchor, n, reflect101);
        sum += src[in_i] - src[out_i];
        out[i] = sum / inv;
    }
    out
}

/// cv2.blur on a float32 2D array (rows x cols), kernel k x k, reflect101.
/// Separable box filter with a sliding window (O(N), same border handling).
fn blur2d_f32(src: &[f32], rows: usize, cols: usize, k: usize) -> Vec<f32> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let k = k.max(1);
    let anchor = (k / 2) as isize;
    let inv = k as f64;
    let tmp = blur_rows_f32(src, rows, cols, k);
    let mut out = vec![0.0f32; rows * cols];
    let mut sums = vec![0.0f64; cols];
    for j in 0..k {
        let rr = reflect_index(j as isize - anchor, rows, true);
        let base = rr * cols;
        for c in 0..cols {
            sums[c] += tmp[base + c] as f64;
        }
    }
    for c in 0..cols {
        out[c] = (sums[c] / inv) as f32;
    }
    let rows_i = rows as isize;
    let r_lo = (anchor + 1).max(1) as usize;
    let r_hi_raw = rows as isize + anchor - k as isize + 1;
    let r_hi = if r_hi_raw < 0 { 0 } else { (r_hi_raw as usize).min(rows) };
    let update_row = |sums: &mut [f64], ob: usize, ib: usize, dst: usize, out: &mut [f32]| {
        let ob_slice = &tmp[ob..ob + cols];
        let ib_slice = &tmp[ib..ib + cols];
        let out_row = &mut out[dst..dst + cols];
        for c in 0..cols {
            sums[c] += ib_slice[c] as f64 - ob_slice[c] as f64;
            out_row[c] = (sums[c] / inv) as f32;
        }
    };
    for r in 1..r_lo.min(rows) {
        let oi = r as isize - 1 - anchor;
        let ii = r as isize + k as isize - 1 - anchor;
        let orow = if oi < 0 || oi >= rows_i { reflect_index(oi, rows, true) } else { oi as usize };
        let irow = if ii < 0 || ii >= rows_i { reflect_index(ii, rows, true) } else { ii as usize };
        update_row(&mut sums, orow * cols, irow * cols, r * cols, &mut out);
    }
    for r in r_lo..r_hi {
        let oi = (r as isize - 1 - anchor) as usize;
        let ib = (oi + k) * cols;
        update_row(&mut sums, oi * cols, ib, r * cols, &mut out);
    }
    for r in r_hi.max(r_lo)..rows {
        let oi = r as isize - 1 - anchor;
        let ii = r as isize + k as isize - 1 - anchor;
        let orow = if oi < 0 || oi >= rows_i { reflect_index(oi, rows, true) } else { oi as usize };
        let irow = if ii < 0 || ii >= rows_i { reflect_index(ii, rows, true) } else { ii as usize };
        update_row(&mut sums, orow * cols, irow * cols, r * cols, &mut out);
    }
    out
}

/// cv2.blur horizontal on each row of a float32 matrix (reflect101).
fn blur_rows_f32(src: &[f32], rows: usize, cols: usize, k: usize) -> Vec<f32> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let k = k.max(1);
    let anchor = (k / 2) as isize;
    let inv = k as f64;
    let mut out = vec![0.0f32; rows * cols];
    let cols_i = cols as isize;
    let c_lo = (anchor + 1).max(1) as usize;
    let c_hi_raw = cols as isize + anchor - k as isize + 1;
    let c_hi = if c_hi_raw < 0 { 0 } else { (c_hi_raw as usize).min(cols) };
    for r in 0..rows {
        let base = r * cols;
        let src_row = &src[base..base + cols];
        let out_row = &mut out[base..base + cols];
        let mut sum = 0.0f64;
        for j in 0..k {
            let idx = reflect_index(j as isize - anchor, cols, true);
            sum += src_row[idx] as f64;
        }
        out_row[0] = (sum / inv) as f32;
        for c in 1..c_lo.min(cols) {
            let oi = c as isize - 1 - anchor;
            let ii = c as isize + k as isize - 1 - anchor;
            let oi = if oi < 0 || oi >= cols_i { reflect_index(oi, cols, true) } else { oi as usize };
            let ii = if ii < 0 || ii >= cols_i { reflect_index(ii, cols, true) } else { ii as usize };
            sum += src_row[ii] as f64 - src_row[oi] as f64;
            out_row[c] = (sum / inv) as f32;
        }
        for c in c_lo..c_hi {
            let oi = (c as isize - 1 - anchor) as usize;
            sum += src_row[oi + k] as f64 - src_row[oi] as f64;
            out_row[c] = (sum / inv) as f32;
        }
        for c in c_hi.max(c_lo)..cols {
            let oi = c as isize - 1 - anchor;
            let ii = c as isize + k as isize - 1 - anchor;
            let oi = if oi < 0 || oi >= cols_i { reflect_index(oi, cols, true) } else { oi as usize };
            let ii = if ii < 0 || ii >= cols_i { reflect_index(ii, cols, true) } else { ii as usize };
            sum += src_row[ii] as f64 - src_row[oi] as f64;
            out_row[c] = (sum / inv) as f32;
        }
    }
    out
}

/// numpy.interp for a scalar x with left/right values.
fn interp_scalar(x: f64, xp: &[f64], fp: &[f64], left: f64, right: f64) -> f64 {
    let n = xp.len();
    if n == 0 {
        return f64::NAN;
    }
    if x.is_nan() {
        return f64::NAN;
    }
    if x < xp[0] {
        return left;
    }
    if x > xp[n - 1] {
        return right;
    }
    if x == xp[n - 1] {
        return fp[n - 1];
    }
    // xp ascending; find i with xp[i] <= x < xp[i+1]
    let mut lo = 0usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if xp[mid] <= x { lo = mid; } else { hi = mid; }
    }
    if x == xp[lo] {
        return fp[lo];
    }
    let slope = (fp[hi] - fp[lo]) / (xp[hi] - xp[lo]);
    slope * (x - xp[lo]) + fp[lo]
}

fn grid_arange(start: f64, stop_inclusive_eps: f64, step: f64) -> Vec<f64> {
    // numpy.arange(start, stop, step)
    let stop = stop_inclusive_eps;
    if !(stop > start) {
        return Vec::new();
    }
    let count = ((stop - start) / step).ceil() as usize;
    (0..count).map(|i| start + i as f64 * step).collect()
}

// ---------------------------------------------------------------------------
// raw scanner file reading (cv2.imread UNCHANGED semantics)
// ---------------------------------------------------------------------------

enum RawData {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

impl RawData {
    fn len(&self) -> usize {
        match self {
            RawData::U8(v) => v.len(),
            RawData::U16(v) => v.len(),
            RawData::F32(v) => v.len(),
        }
    }
    fn into_f32(self) -> Vec<f32> {
        match self {
            RawData::U8(v) => v.into_iter().map(|x| x as f32).collect(),
            RawData::U16(v) => v.into_iter().map(|x| x as f32).collect(),
            RawData::F32(v) => v,
        }
    }
}

struct RawImage {
    w: usize,
    h: usize,
    /// 1 (grey) or 3 (RGB)
    channels: usize,
    scale: f32,
    data: RawData,
}

impl RawImage {
    fn val(&self, idx: usize) -> f32 {
        match &self.data {
            RawData::U8(v) => v[idx] as f32,
            RawData::U16(v) => v[idx] as f32,
            RawData::F32(v) => v[idx],
        }
    }

    fn mem_bytes(&self) -> usize {
        match &self.data {
            RawData::U8(v) => v.len(),
            RawData::U16(v) => v.len() * 2,
            RawData::F32(v) => v.len() * 4,
        }
    }
}

fn raw_from_tiff(path: &Path) -> Result<RawImage, String> {
    if let Some((w, h, data)) = crate::imageio::fast_read_u16_rgb_tiff_lzw(path) {
        return Ok(RawImage { w, h, channels: 3, scale: 65535.0, data: RawData::U16(data) });
    }
    use tiff::decoder::DecodingResult as DR;
    let file = std::fs::File::open(path).map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
    let mut dec = tiff::decoder::Decoder::new(std::io::BufReader::new(file))
        .map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
    let (w, h) = dec.dimensions().map_err(|e| e.to_string())?;
    let color = dec.colortype().map_err(|e| e.to_string())?;
    let res = dec.read_image().map_err(|e| e.to_string())?;
    let (data, scale): (RawData, f32) = match res {
        DR::U8(v) => (RawData::U8(v), 255.0),
        DR::U16(v) => (RawData::U16(v), 65535.0),
        DR::U32(v) => (RawData::F32(v.into_iter().map(|x| x as f32).collect()), 1.0),
        DR::F32(v) => (RawData::F32(v), 1.0),
        DR::F64(v) => (RawData::F32(v.into_iter().map(|x| x as f32).collect()), 1.0),
        DR::F16(v) => (RawData::F32(v.into_iter().map(|x| x.to_f32()).collect()), 1.0),
        DR::I8(v) => (RawData::F32(v.into_iter().map(|x| x as f32).collect()), 1.0),
        DR::I16(v) => (RawData::F32(v.into_iter().map(|x| x as f32).collect()), 1.0),
        DR::I32(v) => (RawData::F32(v.into_iter().map(|x| x as f32).collect()), 1.0),
        DR::I64(v) => (RawData::F32(v.into_iter().map(|x| x as f32).collect()), 1.0),
        DR::U64(v) => (RawData::F32(v.into_iter().map(|x| x as f32).collect()), 1.0),
    };
    let cin = match color {
        tiff::ColorType::RGB(_) => 3usize,
        tiff::ColorType::RGBA(_) => 4,
        tiff::ColorType::Gray(_) => 1,
        tiff::ColorType::GrayA(_) => 2,
        other => return Err(format!("unsupported TIFF colour type {:?}", other)),
    };
    let w = w as usize;
    let h = h as usize;
    let data = if cin == 3 || cin == 1 {
        data
    } else {
        let vals = data.into_f32();
        let out: Vec<f32> = if cin == 4 {
            let mut out = Vec::with_capacity(w * h * 3);
            for px in vals.chunks_exact(4) {
                out.push(px[0]); out.push(px[1]); out.push(px[2]);
            }
            out
        } else {
            let mut out = Vec::with_capacity(w * h);
            for px in vals.chunks_exact(2) {
                out.push(px[0]);
            }
            out
        };
        RawData::F32(out)
    };
    let channels = if cin >= 3 { 3 } else { 1 };
    debug_assert!(data.len() >= w * h * channels);
    Ok(RawImage { w, h, channels, scale, data })
}

/// A scanner file is a full-resolution 16-bit RGB TIFF (58–200 MB compressed,
/// 50–200 MB decoded — plus the read buffer).  Each frame's raw is needed by
/// three passes (main-stripe measurement, faint-pattern preparation, offset
/// rows); on a NAS those reads dominate the analysis time.  Cache the decoded
/// raws up to a budget derived from the machine's free/total memory (leaving
/// headroom for exports, PFrame buffers and the OS), so a small/moderate roll
/// (e.g. 2208-1: 38 × 50 MB ≈ 1.9 GB) is read once, while a huge one
/// (2103-1: 40 × 200 MB) only caches what safely fits and falls back to
/// rereads — never the old unbounded ~8 GB prefetch that OOM-killed it.
struct RawCacheEntry {
    raw: Arc<RawImage>,
    bytes: usize,
    last_use: u64,
}

pub struct RawCache {
    budget: usize,
    inner: Mutex<RawCacheInner>,
    hits: AtomicU64,
    misses: AtomicU64,
}

struct RawCacheInner {
    entries: HashMap<String, RawCacheEntry>,
    bytes: usize,
    tick: u64,
}

#[cfg(windows)]
fn raw_cache_budget_bytes() -> usize {
    use std::ffi::c_void;
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }
    unsafe {
        let mut ms: MemoryStatusEx = std::mem::zeroed();
        ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut ms) == 0 {
            return 512 * 1024 * 1024;
        }
        let mut pmc: ProcessMemoryCounters = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        let mut ws: u64 = 0;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            ws = pmc.working_set_size as u64;
        }
        if ws == 0 {
            ws = 1536 * 1024 * 1024; // be conservative if the query failed
        }
        // use at most 62% of physical RAM for our growth (cache + working
        // buffers), minus what the process already holds and 600 MB for the
        // per-frame PFrame/strip buffers; never eat into the last 2 GB of
        // system commit.
        let phys_cap = ms.ull_total_phys as f64 * 0.62 - ws as f64 - 600.0 * 1024.0 * 1024.0;
        let commit_cap = ms.ull_avail_page_file as f64 - 2.0 * 1024.0 * 1024.0 * 1024.0;
        phys_cap.min(commit_cap).max(0.0) as usize
    }
}

#[cfg(not(windows))]
fn raw_cache_budget_bytes() -> usize {
    512 * 1024 * 1024
}

impl RawCache {
    fn new() -> Self {
        let mut budget = raw_cache_budget_bytes();
        if let Ok(v) = std::env::var("NEGA_RAW_CACHE_MB") {
            if let Ok(mb) = v.trim().parse::<usize>() {
                budget = mb.saturating_mul(1024 * 1024);
            }
        }
        if prof_on() {
            println!(
                "PROFILE|raw_cache_budget|{} MB",
                budget as f64 / (1024.0 * 1024.0)
            );
        }
        Self {
            budget,
            inner: Mutex::new(RawCacheInner { entries: HashMap::new(), bytes: 0, tick: 0 }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    fn contains(&self, stem: &str) -> bool {
        self.inner
            .lock()
            .map(|g| g.entries.contains_key(stem))
            .unwrap_or(false)
    }

    fn get(&self, stem: &str) -> Option<Arc<RawImage>> {
        let mut g = self.inner.lock().ok()?;
        g.tick += 1;
        let tick = g.tick;
        let hit = g.entries.get_mut(stem).map(|e| {
            e.last_use = tick;
            e.raw.clone()
        });
        if hit.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }

    fn insert(&self, stem: &str, raw: Arc<RawImage>) {
        let bytes = raw.mem_bytes();
        if self.budget == 0 || bytes > self.budget {
            return;
        }
        let Ok(mut g) = self.inner.lock() else { return };
        g.tick += 1;
        let tick = g.tick;
        if let Some(old) = g.entries.remove(stem) {
            g.bytes = g.bytes.saturating_sub(old.bytes);
        }
        while g.bytes + bytes > self.budget && !g.entries.is_empty() {
            let victim = g
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_use)
                .map(|(k, _)| k.clone());
            let Some(k) = victim else { break };
            if let Some(e) = g.entries.remove(&k) {
                g.bytes = g.bytes.saturating_sub(e.bytes);
            }
        }
        if g.bytes + bytes <= self.budget {
            g.entries.insert(
                stem.to_string(),
                RawCacheEntry { raw, bytes, last_use: tick },
            );
            g.bytes += bytes;
        }
    }

    fn report(&self) {
        if prof_on() {
            let (entries, bytes) = self
                .inner
                .lock()
                .map(|g| (g.entries.len(), g.bytes))
                .unwrap_or((0, 0));
            println!(
                "PROFILE|raw_cache|hits {} misses {} entries {} MB {:.1}",
                self.hits.load(Ordering::Relaxed),
                self.misses.load(Ordering::Relaxed),
                entries,
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }
}

/// A scanner file is a full-resolution 16-bit RGB TIFF (58–200 MB compressed,
/// 50–200 MB decoded — plus the read buffer). Keeping all of a roll's decoded
/// scanner files resident (the old prefetch cache) took ~8 GB for 39 frames
/// and OOM-killed the analysis on a 6.9 GB machine. Decode on demand and cap
/// the number of concurrent decodes so at most a couple of ~400 MB reads are
/// in flight at once.
struct RawReadGuard;

static RAW_READ_GATE: std::sync::OnceLock<(Mutex<usize>, Condvar)> = std::sync::OnceLock::new();

fn raw_read_slots() -> usize {
    std::env::var("NEGA_RAW_READERS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(2)
}

fn acquire_raw_read_slot() -> RawReadGuard {
    let (lock, cv) = RAW_READ_GATE.get_or_init(|| (Mutex::new(0), Condvar::new()));
    let max = raw_read_slots();
    let mut n = lock.lock().unwrap();
    while *n >= max {
        n = cv.wait(n).unwrap();
    }
    *n += 1;
    RawReadGuard
}

impl Drop for RawReadGuard {
    fn drop(&mut self) {
        if let Some((lock, cv)) = RAW_READ_GATE.get() {
            let mut n = lock.lock().unwrap();
            *n = n.saturating_sub(1);
            cv.notify_one();
        }
    }
}

fn read_raw(path: &Path) -> Result<RawImage, String> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "tif" || ext == "tiff" {
        return raw_from_tiff(path);
    }
    let img = image::open(path).map_err(|e| format!("cannot read {}: {}", path.display(), e))?;
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let data = RawData::U8(rgb.into_raw());
    Ok(RawImage { w, h, channels: 3, scale: 255.0, data })
}

// ---------------------------------------------------------------------------
// 1. Detection on the exports
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct FrameProfile {
    pub n: usize,
    pub m: usize,
    pub axis: char,
    pub peaks: Vec<(f64, f64)>,
}

pub fn frame_profile(lin: &[f32], w: usize, h: usize) -> Option<FrameProfile> {
    if w == 0 || h == 0 || lin.len() < w * h * 3 {
        return None;
    }
    let axis = if w >= h { 'x' } else { 'y' };
    let (rows, cols) = if axis == 'x' { (h, w) } else { (w, h) };
    if cols < 50 {
        return None;
    }
    let mut lum = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let (sy, sx) = if axis == 'x' { (r, c) } else { (c, r) };
            let i = (sy * w + sx) * 3;
            lum[r * cols + c] = (lin[i] + lin[i + 1] + lin[i + 2]) / 3.0f32;
        }
    }
    let n = cols;
    let k = odd_from_int(py_round_i(n as f64 * HP_FRAC));
    let mut lg = vec![0.0f32; rows * cols];
    for i in 0..rows * cols {
        lg[i] = lum[i].max(1e-5f32).ln();
    }
    let bl = blur_rows_f32(&lg, rows, cols, k);
    let mut hp = vec![0.0f64; cols];
    let mut colbuf = Vec::with_capacity(rows);
    for c in 0..cols {
        colbuf.clear();
        for r in 0..rows {
            let idx = r * cols + c;
            colbuf.push(lg[idx] - bl[idx]);
        }
        hp[c] = median_f32(&colbuf) as f64;
    }
    let edge = (n as f64 * EDGE_FRAC).ceil() as i64;
    let mut order: Vec<usize> = (0..cols).collect();
    order.sort_by(|&a, &b| {
        let aa = hp[a].abs();
        let bb = hp[b].abs();
        bb.total_cmp(&aa).then(a.cmp(&b))
    });
    let mut peaks: Vec<(usize, f64)> = Vec::new();
    for &i in &order {
        if peaks.len() >= PEAKS_PER_FRAME || hp[i].abs() < PEAK_MIN {
            break;
        }
        let ii = i as i64;
        if ii < edge || ii >= n as i64 - edge {
            continue;
        }
        if peaks.iter().any(|&(j, _)| (ii - j as i64).abs() < k as i64) {
            continue;
        }
        peaks.push((i, hp[i]));
    }
    let peaks = peaks
        .into_iter()
        .map(|(i, amp)| ((i as f64 + 0.5) / n as f64, amp))
        .collect();
    Some(FrameProfile { n, m: rows, axis, peaks })
}

fn fold_u(u: f64) -> f64 {
    u.min(1.0 - u)
}

struct ConsensusBand {
    fold: f64,
    sign: i32,
    support: usize,
    frames_n: usize,
}

fn roll_consensus(profiles: &[(String, Option<FrameProfile>)]) -> Vec<ConsensusBand> {
    let present: Vec<&FrameProfile> = profiles.iter().filter_map(|(_, p)| p.as_ref()).collect();
    if present.is_empty() {
        return Vec::new();
    }
    let need = (MIN_SUPPORT_FRAC * present.len() as f64).ceil() as usize;
    let need = need.max(MIN_SUPPORT_FRAMES);
    let mut pts: Vec<(f64, i32, usize)> = Vec::new();
    for (si, p) in present.iter().enumerate() {
        for &(u, amp) in &p.peaks {
            pts.push((fold_u(u), if amp > 0.0 { 1 } else { -1 }, si));
        }
    }
    let mut bands = Vec::new();
    while !pts.is_empty() && bands.len() < MAX_BANDS {
        let mut best: Option<(i32, HashMap<usize, f64>)> = None;
        for &(f0, s0, _) in &pts {
            let mut near: HashMap<usize, f64> = HashMap::new();
            for &(f, s, stem) in &pts {
                if s == s0 && (f - f0).abs() <= CONSENSUS_TOL_FRAC {
                    match near.get(&stem) {
                        Some(&old) if (old - f0).abs() <= (f - f0).abs() => {}
                        _ => { near.insert(stem, f); }
                    }
                }
            }
            if best.as_ref().map(|b| near.len() > b.1.len()).unwrap_or(true) {
                best = Some((s0, near));
            }
        }
        let (sign, near) = best.unwrap();
        if near.len() < need {
            break;
        }
        let mut vals: Vec<f64> = near.values().copied().collect();
        let centre = median_f64(&mut vals);
        bands.push(ConsensusBand { fold: centre, sign, support: near.len(), frames_n: present.len() });
        pts.retain(|p| (p.0 - centre).abs() > 2.0 * CONSENSUS_TOL_FRAC);
    }
    bands
}

// ---------------------------------------------------------------------------
// 2. Profile on the scanner file
// ---------------------------------------------------------------------------

struct Strip {
    x0: usize,
    /// rows = source short side (m), cols = strip width; row-major f32
    lum: Vec<f32>,
    cols: usize,
    u: f64,
}

struct SourceStrips {
    n: usize,
    m: usize,
    axis: char,
    w: usize,
    h: usize,
    strips: Vec<Strip>,
}

fn strip_hp(lum: &[f32], rows: usize, cols: usize, n: usize) -> Vec<f64> {
    let k = odd_from_int(py_round_i(n as f64 * HP_FRAC));
    let mut lg = vec![0.0f32; rows * cols];
    for i in 0..rows * cols {
        lg[i] = lum[i].max(1e-5f32).ln();
    }
    let bl = blur_rows_f32(&lg, rows, cols, k);
    let mut hp = vec![0.0f64; cols];
    let mut colbuf = Vec::with_capacity(rows);
    for c in 0..cols {
        colbuf.clear();
        for r in 0..rows {
            let idx = r * cols + c;
            colbuf.push(lg[idx] - bl[idx]);
        }
        hp[c] = median_f32(&colbuf) as f64;
    }
    hp
}

fn strip_peak(st: &Strip, rows: usize, n: usize, u: f64, sign: Option<i32>) -> (usize, f64) {
    let hp = strip_hp(&st.lum, rows, st.cols, n);
    let c = u * n as f64 - st.x0 as f64;
    let tol = n as f64 * CONSENSUS_TOL_FRAC;
    let lo = ((c - tol).trunc() as i64).max(0) as usize;
    let hi = std::cmp::min(hp.len(), ((c + tol).trunc() as i64 + 1).max(0) as usize);
    if hi <= lo {
        return (0, 0.0);
    }
    let mut best_i = lo;
    let mut best_v = f64::NEG_INFINITY;
    for i in lo..hi {
        let v = match sign {
            Some(s) => hp[i] * s as f64,
            None => hp[i].abs(),
        };
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    (best_i, hp[best_i])
}

#[allow(clippy::too_many_arguments)]
fn strip_lum<T: Copy, F: Fn(T) -> f32>(
    src: &[T],
    conv: F,
    channels: usize,
    axis_x: bool,
    w: usize,
    m: usize,
    cols: usize,
    x0: usize,
    scale: f32,
    lum: &mut [f32],
) {
    if channels == 3 {
        for r in 0..m {
            for cc in 0..cols {
                let col = x0 + cc;
                let pi = if axis_x { r * w + col } else { col * w + r };
                let s = pi * 3;
                let v = (conv(src[s]) + conv(src[s + 1]) + conv(src[s + 2])) / 3.0f32;
                lum[r * cols + cc] = v / scale;
            }
        }
    } else {
        for r in 0..m {
            for cc in 0..cols {
                let col = x0 + cc;
                let pi = if axis_x { r * w + col } else { col * w + r };
                lum[r * cols + cc] = conv(src[pi]) / scale;
            }
        }
    }
}

fn read_source_strips(raw: &RawImage, bands: &[ConsensusBand]) -> Result<SourceStrips, String> {
    let w = raw.w;
    let h = raw.h;
    let axis = if w >= h { 'x' } else { 'y' };
    let (n, m) = if axis == 'x' { (w, h) } else { (h, w) };
    let half = py_round_i(n as f64 * (CONSENSUS_TOL_FRAC + HALF_FRAC)) as i64 + 2;
    let mut out = SourceStrips {
        n, m, axis, w, h, strips: Vec::new(),
    };
    for band in bands {
        let f = band.fold;
        let sign = band.sign;
        let mut best: Option<(Strip, i32, f64)> = None;
        for &u in &[f, 1.0 - f] {
            let c = py_round_i(u * n as f64) as i64;
            let x0 = (c - half).max(0) as usize;
            let x1 = (c + half + 1).min(n as i64) as usize;
            let cols = x1.saturating_sub(x0);
            let mut lum = vec![0.0f32; m * cols];
            let scale = raw.scale;
            let axis_x = axis == 'x';
            match &raw.data {
                RawData::U8(v) => strip_lum(v, |x| x as f32, raw.channels, axis_x, w, m, cols, x0, scale, &mut lum),
                RawData::U16(v) => strip_lum(v, |x| x as f32, raw.channels, axis_x, w, m, cols, x0, scale, &mut lum),
                RawData::F32(v) => strip_lum(v, |x| x, raw.channels, axis_x, w, m, cols, x0, scale, &mut lum),
            }
            let st = Strip { x0, lum, cols, u };
            let peak = strip_peak(&st, m, n, u, Some(sign));
            let score = peak.1 * sign as f64;
            let take = match best.as_ref() {
                None => true,
                Some((_b, _s, old_score)) => score > *old_score,
            };
            if take {
                best = Some((st, peak.0 as i32, score));
            }
        }
        let (st, _, _) = best.unwrap();
        out.strips.push(st);
    }
    Ok(out)
}

fn source_mismatch(profile: &FrameProfile, src: &SourceStrips) -> Option<String> {
    let n_e = profile.n;
    let m_e = profile.m;
    if n_e == 0 || m_e == 0 {
        return None;
    }
    let r_e = m_e as f64 / n_e as f64;
    let r_s = src.m as f64 / src.n as f64;
    if (r_s - r_e).abs() > SHAPE_TOL_FRAC * r_e {
        return Some(format!(
            "scanner file's shape {}x{} is not its export's (short/long {:.3} vs {:.3})",
            src.w, src.h, r_s, r_e
        ));
    }
    if (src.n as f64) < n_e as f64 * (1.0 - SHAPE_TOL_FRAC) {
        return Some(format!(
            "scanner file {}x{} is smaller than its export (long side {})",
            src.w, src.h, n_e
        ));
    }
    None
}

struct RelRows {
    xs: Vec<f64>,
    rel: Vec<f64>,
    rows: usize,
    cols: usize,
}

fn rel_rows(lum: &[f32], strip_cols: usize, c: i64, n: usize, m: usize) -> Option<RelRows> {
    let half = py_round_i(n as f64 * HALF_FRAC) as i64;
    let f0 = (py_round_i(n as f64 * FLANK_IN_FRAC)).max(2) as i64;
    let f1 = py_round_i(n as f64 * FLANK_OUT_FRAC);
    if c - half < 0 || c + half + 1 > strip_cols as i64 || f1 <= f0 {
        return None;
    }
    let width = (2 * half + 1) as usize;
    let xs: Vec<f64> = (-half..=half).map(|x| x as f64).collect();
    let mut lm: Vec<usize> = Vec::new();
    let mut rm: Vec<usize> = Vec::new();
    for (j, &x) in xs.iter().enumerate() {
        if x <= -f0 as f64 && x >= -f1 as f64 { lm.push(j); }
        if x >= f0 as f64 && x <= f1 as f64 { rm.push(j); }
    }
    let mean_x = |idx: &[usize]| -> f64 {
        idx.iter().map(|&j| xs[j]).sum::<f64>() / idx.len() as f64
    };
    let lxm = mean_x(&lm);
    let rxm = mean_x(&rm);
    let c0 = (c - half) as usize;
    let mut ok_rows: Vec<usize> = Vec::new();
    let mut lv = vec![0.0f64; lm.len()];
    let mut rv = vec![0.0f64; rm.len()];
    let mut base_row = vec![0.0f64; width];
    for r in 0..m {
        for (k, &j) in lm.iter().enumerate() {
            lv[k] = lum[r * strip_cols + c0 + j] as f64;
        }
        for (k, &j) in rm.iter().enumerate() {
            rv[k] = lum[r * strip_cols + c0 + j] as f64;
        }
        let lmed = median_f64(&mut lv);
        let rmed = median_f64(&mut rv);
        let mut ok = true;
        for (j, &x) in xs.iter().enumerate() {
            let b = lmed + (rmed - lmed) * (x - lxm) / (rxm - lxm);
            base_row[j] = b;
            if !(b > BASE_FLOOR) {
                ok = false;
            }
        }
        if ok {
            ok_rows.push(r);
        }
    }
    if ok_rows.len() < (20usize).max(m / 10) {
        return None;
    }
    let rows = ok_rows.len();
    let mut rel = vec![0.0f64; rows * width];
    for (ri, &r) in ok_rows.iter().enumerate() {
        // recompute lmed/rmed/base for the kept row (cheap and avoids storing)
        for (k, &j) in lm.iter().enumerate() {
            lv[k] = lum[r * strip_cols + c0 + j] as f64;
        }
        for (k, &j) in rm.iter().enumerate() {
            rv[k] = lum[r * strip_cols + c0 + j] as f64;
        }
        let lmed = median_f64(&mut lv);
        let rmed = median_f64(&mut rv);
        for (j, &x) in xs.iter().enumerate() {
            let b = lmed + (rmed - lmed) * (x - lxm) / (rxm - lxm);
            rel[ri * width + j] = lum[r * strip_cols + c0 + j] as f64 / b;
        }
    }
    Some(RelRows { xs, rel, rows, cols: width })
}

fn clean_rows(xs: &[f64], rel: &RelRows, n: usize, m: usize) -> Vec<bool> {
    let nr = rel.rows;
    let allrows = vec![true; nr];
    let beside: Vec<usize> = xs
        .iter()
        .enumerate()
        .filter(|(_, x)| (*x).abs() > n as f64 * (SUPPORT_FRAC + TAPER_FRAC) + 2.0)
        .map(|(j, _)| j)
        .collect();
    if beside.len() < 4 {
        return allrows;
    }
    let g = (py_round_i(m as f64 * GROUP_FRAC).max(1)) as usize;
    let ng = nr / g;
    if ng < 4 {
        return allrows;
    }
    let nb = beside.len();
    let mut grp = vec![0.0f64; ng * nb];
    for gi in 0..ng {
        for (bi, &j) in beside.iter().enumerate() {
            let mut s = 0.0f64;
            for k in 0..g {
                s += rel.rel[(gi * g + k) * rel.cols + j];
            }
            grp[gi * nb + bi] = s / g as f64;
        }
    }
    let mut tex = vec![0.0f64; ng];
    let grp_means: Vec<f64> = (0..ng)
        .map(|gi| grp[gi * nb..(gi + 1) * nb].iter().sum::<f64>() / nb as f64)
        .collect();
    for gi in 0..ng {
        let mut s = 0.0f64;
        for bi in 0..nb {
            let d = grp[gi * nb + bi] - grp_means[gi];
            s += d * d;
        }
        tex[gi] = (s / nb as f64).sqrt();
    }
    let thr = CLEAN_TEX_ABS.max(CLEAN_TEX_REL * quantile_linear(&tex, 0.1));
    let mut clean = vec![false; nr];
    for r in 0..ng * g {
        clean[r] = tex[r / g] <= thr;
    }
    let count = clean.iter().filter(|&&b| b).count();
    if (count as f64) < 20.0f64.max(CLEAN_MIN_FRAC * nr as f64) {
        return allrows;
    }
    clean
}

fn centroid(xs: &[f64], prof: &[f64], sign: i32, n: usize) -> f64 {
    let core = n as f64 * CORE_FRAC;
    let core = 2.0f64.max(py_round_i(core) as f64);
    let mut sw = 0.0f64;
    let mut swx = 0.0f64;
    for (j, &x) in xs.iter().enumerate() {
        if x.abs() <= core {
            let w = (prof[j] * sign as f64).max(0.0);
            sw += w;
            swx += x * w;
        }
    }
    if sw <= 0.0 { 0.0 } else { swx / sw }
}

struct FrameBand {
    stem: String,
    sign: i32,
    n: usize,
    m: usize,
    axis: char,
    w: usize,
    h: usize,
    x0: usize,
    lum: Vec<f32>,
    strip_cols: usize,
    u: f64,
    c: i64,
    xs: Vec<f64>,
    rel: Option<RelRows>,
    prof: Vec<f64>,
    clean: Vec<bool>,
    cen: f64,
    shift: f64,
    rev: bool,
}

impl FrameBand {
    fn new(stem: &str, src: &SourceStrips, strip_idx: usize, sign: i32) -> FrameBand {
        let st = &src.strips[strip_idx];
        let rows = src.m;
        let (i, _v) = strip_peak(st, rows, src.n, st.u, Some(sign));
        let mut fb = FrameBand {
            stem: stem.to_string(),
            sign,
            n: src.n,
            m: src.m,
            axis: src.axis,
            w: src.w,
            h: src.h,
            x0: st.x0,
            lum: st.lum.clone(),
            strip_cols: st.cols,
            u: st.u,
            c: i as i64,
            xs: Vec::new(),
            rel: None,
            prof: Vec::new(),
            clean: Vec::new(),
            cen: 0.0,
            shift: 0.0,
            rev: false,
        };
        let c0 = fb.c;
        if fb.measure(c0) {
            fb.relocate();
        }
        fb
    }

    fn s(&self) -> f64 {
        if self.rev { -1.0 } else { 1.0 }
    }

    fn measure(&mut self, c: i64) -> bool {
        let rr = match rel_rows(&self.lum, self.strip_cols, c, self.n, self.m) {
            Some(r) => r,
            None => {
                self.xs.clear();
                self.rel = None;
                return false;
            }
        };
        self.c = c;
        let xs = rr.xs.clone();
        let clean = clean_rows(&xs, &rr, self.n, self.m);
        let mut prof = vec![0.0f64; rr.cols];
        let mut buf = Vec::with_capacity(rr.rows);
        for j in 0..rr.cols {
            buf.clear();
            for (ri, &cl) in clean.iter().enumerate() {
                if cl {
                    buf.push(rr.rel[ri * rr.cols + j]);
                }
            }
            prof[j] = median_f64(&mut buf) - 1.0;
        }
        self.cen = centroid(&xs, &prof, self.sign, self.n);
        self.xs = xs;
        self.clean = clean;
        self.prof = prof;
        self.rel = Some(rr);
        true
    }

    fn relocate(&mut self) {
        let tol = self.n as f64 * CONSENSUS_TOL_FRAC;
        let reach = self.n as f64 * SUPPORT_FRAC;
        let k = odd_from_int(py_round_i(reach));
        let signed: Vec<f64> = self.prof.iter().map(|&p| p * self.sign as f64).collect();
        let sm = blur1d_f64(&signed, k, true);
        let near: Vec<usize> = self.xs.iter().enumerate()
            .filter(|(_, x)| (*x).abs() <= tol)
            .map(|(j, _)| j)
            .collect();
        if near.is_empty() {
            return;
        }
        let mut best_j = near[0];
        let mut best_v = f64::NEG_INFINITY;
        for &j in &near {
            if sm[j] > best_v {
                best_v = sm[j];
                best_j = j;
            }
        }
        let i = self.xs[best_j].round_ties_even() as i64;
        let c0 = self.c;
        if i != 0 && !self.measure(c0 + i) {
            self.measure(c0);
        }
    }

    fn pos(&self, sc: f64) -> f64 {
        self.x0 as f64 + self.c as f64 + self.cen + self.shift * sc
    }
}

fn on_grid(fb: &FrameBand, grid: &[f64], sc: f64, shift: f64) -> Vec<f64> {
    let s = fb.s();
    let mut out = Vec::with_capacity(grid.len());
    for &g in grid {
        let x = fb.cen + shift * sc + s * g * sc;
        out.push(interp_scalar(x, &fb.xs, &fb.prof, f64::NAN, f64::NAN));
    }
    out
}

fn align_to(fb: &FrameBand, grid: &[f64], tmpl: &[f64], sc: f64, wref: f64) -> f64 {
    let core: Vec<usize> = grid.iter().enumerate()
        .filter(|(_, x)| (*x).abs() <= wref * ALIGN_FRAC)
        .map(|(j, _)| j)
        .collect();
    let mut tt = 0.0f64;
    for &j in &core {
        let t = tmpl[j];
        if t.is_finite() {
            tt += t * t;
        }
    }
    if tt <= 0.0 {
        return fb.shift;
    }
    let mut best: Option<(f64, f64)> = None;
    let mut dd = -ALIGN_SEARCH;
    while dd <= ALIGN_SEARCH + 1e-9 {
        let g_all = on_grid(fb, grid, sc, fb.shift + dd);
        let mut ok_idx: Vec<usize> = Vec::new();
        for &j in &core {
            if g_all[j].is_finite() {
                ok_idx.push(j);
            }
        }
        if (ok_idx.len() as f64) < 0.8 * core.len() as f64 {
            dd += TEMPLATE_STEP / 2.0;
            continue;
        }
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for &j in &ok_idx {
            num += g_all[j] * tmpl[j];
            den += tmpl[j] * tmpl[j];
        }
        let a = num / den.max(1e-12);
        let mut err = 0.0f64;
        for &j in &ok_idx {
            let d = g_all[j] - a * tmpl[j];
            err += d * d;
        }
        if best.map(|b| err < b.0).unwrap_or(true) {
            best = Some((err, dd));
        }
        dd += TEMPLATE_STEP / 2.0;
    }
    fb.shift + best.map(|b| b.1).unwrap_or(0.0)
}

fn make_template(fbs: &mut [FrameBand], wref: f64) -> (Vec<f64>, Vec<f64>) {
    let reach = wref * FLANK_IN_FRAC;
    let grid = grid_arange(-reach, reach + 1e-9, TEMPLATE_STEP);
    let mut tmpl = vec![0.0f64; grid.len()];
    for _round in 0..4 {
        let mut stack: Vec<Vec<f64>> = Vec::with_capacity(fbs.len());
        for fb in fbs.iter() {
            let sc = fb.n as f64 / wref;
            stack.push(on_grid(fb, &grid, sc, fb.shift));
        }
        for j in 0..grid.len() {
            let vals: Vec<f64> = stack.iter().map(|r| r[j]).collect();
            let m = nanmedian(&vals);
            tmpl[j] = if m.is_finite() { m } else { 0.0 };
        }
        for fb in fbs.iter_mut() {
            let sc = fb.n as f64 / wref;
            fb.shift = align_to(fb, &grid, &tmpl, sc, wref);
        }
    }
    let s0 = wref * (SUPPORT_FRAC - TAPER_FRAC);
    let s1 = wref * SUPPORT_FRAC;
    let denom = (s1 - s0).max(1e-9);
    let tapered: Vec<f64> = grid.iter().enumerate().map(|(j, &g)| {
        let taper = ((s1 - g.abs()) / denom).clamp(0.0, 1.0);
        tmpl[j] * taper
    }).collect();
    (grid, tapered)
}

fn fit_strength(fb: &FrameBand, grid: &[f64], tmpl: &[f64], wref: f64) -> (f64, f64) {
    let sc = fb.n as f64 / wref;
    let s = fb.s();
    let core_w = 2.0f64.max(fb.n as f64 * CORE_FRAC);
    let mut t_core: Vec<f64> = Vec::new();
    let mut core_idx: Vec<usize> = Vec::new();
    for (j, &x) in fb.xs.iter().enumerate() {
        let d = x - fb.cen - fb.shift * sc;
        if d.abs() <= core_w {
            let t = interp_scalar(s * d / sc, grid, tmpl, 0.0, 0.0);
            t_core.push(t);
            core_idx.push(j);
        }
    }
    let tt: f64 = t_core.iter().map(|&v| v * v).sum();
    if tt <= 0.0 {
        return (0.0, 0.0);
    }
    let rel = fb.rel.as_ref().unwrap();
    let mut a_rows: Vec<f64> = Vec::new();
    let mut res: Vec<f64> = Vec::new();
    for (ri, &cl) in fb.clean.iter().enumerate() {
        if !cl {
            continue;
        }
        let mut dot = 0.0f64;
        let mut v: Vec<f64> = Vec::with_capacity(core_idx.len());
        for (k, &j) in core_idx.iter().enumerate() {
            let rv = rel.rel[ri * rel.cols + j] - 1.0;
            v.push(rv);
            dot += rv * t_core[k];
        }
        let a = dot / tt;
        let mut ss = 0.0f64;
        for (k, &rv) in v.iter().enumerate() {
            let e = rv - a * t_core[k];
            ss += e * e;
        }
        a_rows.push(a);
        res.push((ss / v.len().max(1) as f64).sqrt());
    }
    let thr = quantile_linear(&res, 0.5);
    let mut good_a: Vec<f64> = Vec::new();
    let mut good_r: Vec<f64> = Vec::new();
    for (i, &r) in res.iter().enumerate() {
        if r <= thr {
            good_a.push(a_rows[i]);
            good_r.push(r);
        }
    }
    if good_a.is_empty() {
        return (0.0, 0.0);
    }
    let amp = median_f64(&mut good_a);
    let resmed = median_f64(&mut good_r);
    (amp.clamp(AMP_RANGE.0, AMP_RANGE.1), resmed)
}

fn gain_samples(fb: &FrameBand, grid: &[f64], tmpl: &[f64], wref: f64, amp: f64) -> (usize, Vec<f64>) {
    let sc = fb.n as f64 / wref;
    let pos = fb.pos(sc);
    let reach = fb.n as f64 * SUPPORT_FRAC;
    let j0 = ((pos - reach).floor() as i64 - 1).max(0) as usize;
    let j1 = ((pos + reach).ceil() as i64 + 1).min(fb.n as i64 - 1) as usize;
    let s = fb.s();
    let mut gain = Vec::new();
    for j in j0..=j1 {
        let x = s * (j as f64 - pos) / sc;
        let mut b = amp * interp_scalar(x, grid, tmpl, 0.0, 0.0);
        b = b.max(-0.9);
        gain.push(1.0 / (1.0 + b));
    }
    (j0, gain)
}

struct BandInfoFrame {
    need: f64,
}

struct BandInfo {
    fold: f64,
    sign: i32,
    support: usize,
    template_peak: f64,
    reference_px: f64,
    frames: Vec<(String, BandInfoFrame)>,
    note: Option<String>,
}

struct MainAnalysis {
    /// stem -> bands (rounded as Python writes them)
    per_stem: HashMap<String, Vec<Band>>,
    info_bands: Vec<BandInfo>,
    consensus_json: Vec<Value>,
    frames_n: usize,
    corrected: usize,
    skipped: HashMap<String, String>,
    /// stems (profiles order) -> flag: needed frame
    healed: Vec<String>,
}

fn analyse_main(
    profiles: &[(String, Option<FrameProfile>)],
    sources: &HashMap<String, String>,
    log: bool,
    cache: &RawCache,
    prog: &BandProgress,
) -> MainAnalysis {
    let mut info_bands: Vec<BandInfo> = Vec::new();
    let mut skipped: HashMap<String, String> = HashMap::new();
    let consensus = roll_consensus(profiles);
    let consensus_json: Vec<Value> = consensus.iter().map(|b| json!({
        "fold": b.fold,
        "sign": b.sign,
        "support": b.support,
        "frames": b.frames_n,
    })).collect();
    if consensus.is_empty() {
        return MainAnalysis {
            per_stem: HashMap::new(),
            info_bands,
            consensus_json,
            frames_n: 0,
            corrected: 0,
            skipped,
            healed: Vec::new(),
        };
    }
    let stems: Vec<String> = profiles.iter()
        .filter(|(s, p)| p.is_some() && sources.contains_key(s))
        .map(|(s, _)| s.clone())
        .collect();
    let missing: Vec<String> = profiles.iter()
        .filter(|(s, p)| p.is_some() && !sources.contains_key(s))
        .map(|(s, _)| s.clone())
        .collect();
    for s in &missing {
        skipped.insert(s.clone(), "no scanner file (source_paths.txt)".to_string());
    }
    // read every scanner file (parallel)
    struct ReadOut {
        stem: String,
        src: Option<SourceStrips>,
        err: Option<String>,
        decode_s: f64,
        strips_s: f64,
    }
    let t_read = Instant::now();
    let read_out: Vec<ReadOut> = stems.par_iter().map(|stem| {
        let out = (|| -> ReadOut {
            let t0 = Instant::now();
            let path = Path::new(&sources[stem]);
            let (raw, _slot) = if let Some(r) = cache.get(stem) {
                (r, None)
            } else {
                // hold the slot for the whole decode + strip extraction so
                // only a couple of uncached scanner images are resident at once
                let slot = acquire_raw_read_slot();
                let raw = match read_raw(path) {
                    Ok(r) => {
                        let a = Arc::new(r);
                        cache.insert(stem, a.clone());
                        a
                    }
                    Err(e) => {
                        return ReadOut {
                            stem: stem.clone(),
                            src: None,
                            err: Some(format!("scanner file unreadable: {}", e)),
                            decode_s: t0.elapsed().as_secs_f64(),
                            strips_s: 0.0,
                        };
                    }
                };
                (raw, Some(slot))
            };
            let decode_s = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            match read_source_strips(&raw, &consensus) {
                Ok(src) => {
                    let strips_s = t1.elapsed().as_secs_f64();
                    let prof = profiles.iter().find(|(s, _)| s == stem).unwrap().1.as_ref().unwrap();
                    match source_mismatch(prof, &src) {
                        Some(why) => ReadOut { stem: stem.clone(), src: None, err: Some(why), decode_s, strips_s },
                        None => ReadOut { stem: stem.clone(), src: Some(src), err: None, decode_s, strips_s },
                    }
                }
                Err(e) => ReadOut {
                    stem: stem.clone(),
                    src: None,
                    err: Some(format!("scanner file unreadable: {}", e)),
                    decode_s,
                    strips_s: t1.elapsed().as_secs_f64(),
                },
            }
        })();
        prog.tick(PROG_MAIN_READ);
        out
    }).collect();
    if prof_on() {
        let dec: f64 = read_out.iter().map(|r| r.decode_s).sum();
        let dec_max = read_out.iter().map(|r| r.decode_s).fold(0.0f64, f64::max);
        let st: f64 = read_out.iter().map(|r| r.strips_s).sum();
        let st_max = read_out.iter().map(|r| r.strips_s).fold(0.0f64, f64::max);
        println!(
            "PROFILE|banding_main_read_wall|{:.3}s decode_cpu {:.3}s (max {:.3}s) strips_cpu {:.3}s (max {:.3}s)",
            t_read.elapsed().as_secs_f64(), dec, dec_max, st, st_max
        );
    }
    // per-stem insertion order should follow profiles order: keep a Vec of
    // (stem, bands) and map
    let mut per_order: Vec<(String, Vec<Band>)> = Vec::new();
    let mut per_index: HashMap<String, usize> = HashMap::new();
    let mut healed: Vec<String> = Vec::new();

    let t_band = Instant::now();
    for (bi, band) in consensus.iter().enumerate() {
        let mut fbs: Vec<FrameBand> = Vec::new();
        for ro in &read_out {
            match ro.src.as_ref() {
                None => {
                    skipped.insert(ro.stem.clone(), ro.err.clone().unwrap_or_default());
                    continue;
                }
                Some(src) => {
                    let fb = FrameBand::new(&ro.stem, src, bi, band.sign);
                    if fb.xs.is_empty() {
                        skipped.insert(ro.stem.clone(), "band too near the edge / frame too dark".to_string());
                        continue;
                    }
                    fbs.push(fb);
                }
            }
        }
        if fbs.len() < MIN_SUPPORT_FRAMES {
            continue;
        }
        let near = fbs.iter().filter(|fb| fb.u < 0.5).count();
        let canon_low = near * 2 >= fbs.len();
        for fb in fbs.iter_mut() {
            fb.rev = (fb.u < 0.5) != canon_low;
        }
        let mut ns: Vec<f64> = fbs.iter().map(|fb| fb.n as f64).collect();
        let wref = median_f64(&mut ns);
        let (grid, tmpl) = make_template(&mut fbs, wref);
        let peak = tmpl.iter().map(|&v| v * band.sign as f64).fold(f64::NEG_INFINITY, f64::max);
        let mut bi_info = BandInfo {
            fold: band.fold,
            sign: band.sign,
            support: band.support,
            template_peak: round_n(peak, 5),
            reference_px: wref,
            frames: Vec::new(),
            note: None,
        };
        if peak < MIN_GAIN {
            bi_info.note = Some("template below MIN_GAIN".to_string());
            info_bands.push(bi_info);
            continue;
        }
        for fb in fbs.iter() {
            let (amp, res) = fit_strength(fb, &grid, &tmpl, wref);
            let (j0, gain) = gain_samples(fb, &grid, &tmpl, wref, amp);
            let need = gain.iter().map(|&g| (g - 1.0).abs()).fold(0.0f64, f64::max);
            let need_r = round_n(need, 5);
            let pos_sc = fb.pos(fb.n as f64 / wref);
            bi_info.frames.push((fb.stem.clone(), BandInfoFrame { need: need_r }));
            if need_r < MIN_GAIN {
                healed.push(fb.stem.clone());
            }
            if need < MIN_GAIN {
                continue;
            }
            let g_ext = if band.sign > 0 {
                gain.iter().copied().fold(f64::INFINITY, f64::min)
            } else {
                gain.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            };
            let b = Band {
                axis: fb.axis.to_string(),
                n: fb.n,
                w: fb.w,
                h: fb.h,
                pos: round_n(pos_sc, 4),
                amp: round_n(amp, 5),
                fit_residual: round_n(res, 5),
                j0,
                gain: gain.iter().map(|&v| round_n(v, 6)).collect(),
                pattern: None,
                export_mirrored: false,
                rows_mirrored: false,
                ev: Some(round_n(g_ext.log2(), 6)),
                sign: Some(band.sign),
                fold: Some(round_n(band.fold, 6)),
            };
            match per_index.get(&fb.stem) {
                Some(&idx) => per_order[idx].1.push(b),
                None => {
                    per_index.insert(fb.stem.clone(), per_order.len());
                    per_order.push((fb.stem.clone(), vec![b]));
                }
            }
        }
        info_bands.push(bi_info);
    }
    bmark!("banding_main_measure", t_band);
    prog.tick(PROG_MAIN_MEASURE * profiles.len() as u64);
    // one sign per frame: bands of its strongest band's sign
    let mut per_stem: HashMap<String, Vec<Band>> = HashMap::new();
    for (stem, bl) in per_order {
        if bl.is_empty() {
            continue;
        }
        let mut lead_idx = 0usize;
        let mut lead_abs = f64::NEG_INFINITY;
        for (i, b) in bl.iter().enumerate() {
            let a = b.ev.unwrap_or(0.0).abs();
            if a > lead_abs {
                lead_abs = a;
                lead_idx = i;
            }
        }
        let lead_sign = bl[lead_idx].sign.unwrap_or(0);
        let keep: Vec<Band> = bl.into_iter().filter(|b| b.sign.unwrap_or(0) == lead_sign).collect();
        per_stem.insert(stem, keep);
    }
    let corrected = per_stem.len();
    if log {
        for b in &info_bands {
            let ncorr = b.frames.iter().filter(|(_, f)| f.need >= MIN_GAIN).count();
            println!(
                "Scanner banding: band at {:.4} of the long side (either end), in {}/{} exports, template peak {:+.4}; corrected on {} frame(s)",
                b.fold, b.support, profiles.len(), b.template_peak, ncorr
            );
        }
        let mut sk: Vec<(&String, &String)> = skipped.iter().collect();
        sk.sort_by(|a, b| a.0.cmp(b.0));
        for (s, why) in sk {
            println!("  banding: {} skipped - {}", s, why);
        }
    }
    let mut healed_unique: Vec<String> = healed;
    healed_unique.sort();
    healed_unique.dedup();
    MainAnalysis {
        per_stem,
        info_bands,
        consensus_json,
        frames_n: profiles.len(),
        corrected,
        skipped,
        healed: healed_unique,
    }
}

// ---------------------------------------------------------------------------
// pattern: helper functions
// ---------------------------------------------------------------------------

fn nanbox(p: &[f64], k: usize) -> Vec<f64> {
    let n = p.len();
    let mut num = vec![0.0f64; n];
    let mut den = vec![0.0f64; n];
    for i in 0..n {
        if p[i].is_finite() {
            num[i] = p[i];
            den[i] = 1.0;
        }
    }
    let nb = blur1d_f64(&num, k, false);
    let db = blur1d_f64(&den, k, false);
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        // ratio of the unnormalised sums; db is the normalized indicator
        out[i] = if db[i] > 0.0 { nb[i] / db[i] } else { 0.0 };
    }
    out
}

fn highpass(p: &[f64], k: usize) -> Vec<f64> {
    let nb = nanbox(p, k);
    p.iter().enumerate().map(|(i, &v)| v - nb[i]).collect()
}

fn bandpass(p: &[f64], lo: usize, hi: usize) -> Vec<f64> {
    let n = p.len();
    let a = nanbox(p, lo);
    let b = nanbox(p, hi);
    let mut out = vec![f64::NAN; n];
    for i in 0..n {
        if p[i].is_finite() {
            out[i] = a[i] - b[i];
        }
    }
    out
}

fn gain_full(band: &Band) -> Vec<f64> {
    let mut g = vec![1.0f64; band.n];
    let take = band.gain.len().min(band.n.saturating_sub(band.j0));
    for i in 0..take {
        g[band.j0 + i] = band.gain[i];
    }
    g
}

/// read_source's luminance (mean of the 3 gain-applied channels) straight
/// from the raw buffer: rows (short side) x cols (long side)
fn source_lum<T: Copy, F: Fn(T) -> f32>(
    src: &[T],
    conv: F,
    raw: &RawImage,
    axis_x: bool,
    rows: usize,
    cols: usize,
    scale: f32,
    gf32: &[f32],
) -> Vec<f32> {
    let w = raw.w;
    let mut lum = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let pi = if axis_x { r * w + c } else { c * w + r };
            let g = gf32[c];
            let v = if raw.channels == 3 {
                let s = pi * 3;
                let a = (conv(src[s]) / scale) * g;
                let b = (conv(src[s + 1]) / scale) * g;
                let d = (conv(src[s + 2]) / scale) * g;
                (a + b + d) / 3.0f32
            } else {
                let a = (conv(src[pi]) / scale) * g;
                (a + a + a) / 3.0f32
            };
            lum[r * cols + c] = v;
        }
    }
    lum
}

/// prepare's per-channel log bin sums straight from the raw buffer (same
/// arithmetic and accumulation order as logging the RGB frame first)
#[allow(clippy::too_many_arguments)]
static LN_U16_TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();

fn ln_u16_table() -> &'static [f32] {
    LN_U16_TABLE.get_or_init(|| {
        let mut t = vec![0.0f32; 65536];
        let scale = 65535.0f32;
        for x in 1..65536usize {
            t[x] = (x as f32 / scale).ln();
        }
        t[0] = 1e-5f32.ln();
        t
    })
}

/// U16 fast path of `source_l_all`: log of each sample via a 64K lookup table
/// plus the column gain's log (exact clamp path for small gains).
#[allow(clippy::too_many_arguments)]
fn source_l_all_u16(
    src: &[u16],
    raw: &RawImage,
    axis_x: bool,
    cols: usize,
    scale: f32,
    gf32: &[f32],
    r_bins: usize,
    b: usize,
    keep: &[bool],
    cnt: &[i32],
    outs: &mut [Vec<f32>; 3],
) {
    let w = raw.w;
    let table = ln_u16_table();
    let ln_min = 1e-5f32.ln() as f64;
    let mut sums: [Vec<f64>; 3] = [
        vec![0.0f64; r_bins * cols],
        vec![0.0f64; r_bins * cols],
        vec![0.0f64; r_bins * cols],
    ];
    for row in 0..r_bins * b {
        let rbin = row / b;
        let base = row * cols;
        for c in 0..cols {
            if !keep[base + c] {
                continue;
            }
            let pi = if axis_x { row * w + c } else { c * w + row };
            let ki = rbin * cols + c;
            let g = gf32[c];
            if g >= 0.656 {
                let ln_g = g.ln();
                if raw.channels == 3 {
                    let s = pi * 3;
                    let l0 = if src[s] == 0 { ln_min } else { (table[src[s] as usize] + ln_g) as f64 };
                    let l1 = if src[s + 1] == 0 { ln_min } else { (table[src[s + 1] as usize] + ln_g) as f64 };
                    let l2 = if src[s + 2] == 0 { ln_min } else { (table[src[s + 2] as usize] + ln_g) as f64 };
                    sums[0][ki] += l0;
                    sums[1][ki] += l1;
                    sums[2][ki] += l2;
                } else {
                    let x = src[pi] as usize;
                    let lv = if x == 0 { ln_min } else { (table[x] + ln_g) as f64 };
                    sums[0][ki] += lv;
                    sums[1][ki] += lv;
                    sums[2][ki] += lv;
                }
            } else if raw.channels == 3 {
                let s = pi * 3;
                for ch in 0..3 {
                    let v = ((src[s + ch] as f32 / scale) * g).max(1e-5f32);
                    sums[ch][ki] += v.ln() as f64;
                }
            } else {
                let v = ((src[pi] as f32 / scale) * g).max(1e-5f32);
                let lv = v.ln() as f64;
                sums[0][ki] += lv;
                sums[1][ki] += lv;
                sums[2][ki] += lv;
            }
        }
    }
    for ch in 0..3 {
        let out = &mut outs[ch];
        for i in 0..r_bins * cols {
            let den = cnt[i].max(1) as f64;
            out[i] = (sums[ch][i] / den) as f32;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn source_l_all<T: Copy, F: Fn(T) -> f32>(
    src: &[T],
    conv: F,
    raw: &RawImage,
    axis_x: bool,
    cols: usize,
    scale: f32,
    gf32: &[f32],
    r_bins: usize,
    b: usize,
    keep: &[bool],
    cnt: &[i32],
    outs: &mut [Vec<f32>; 3],
) {
    let w = raw.w;
    let mut sums: [Vec<f64>; 3] = [
        vec![0.0f64; r_bins * cols],
        vec![0.0f64; r_bins * cols],
        vec![0.0f64; r_bins * cols],
    ];
    for row in 0..r_bins * b {
        let rbin = row / b;
        let base = row * cols;
        for c in 0..cols {
            if !keep[base + c] {
                continue;
            }
            let pi = if axis_x { row * w + c } else { c * w + row };
            let ki = rbin * cols + c;
            let g = gf32[c];
            if raw.channels == 3 {
                let s = pi * 3;
                for ch in 0..3 {
                    let v = ((conv(src[s + ch]) / scale) * g).max(1e-5f32);
                    sums[ch][ki] += v.ln() as f64;
                }
            } else {
                let v = ((conv(src[pi]) / scale) * g).max(1e-5f32);
                let lv = v.ln() as f64;
                sums[0][ki] += lv;
                sums[1][ki] += lv;
                sums[2][ki] += lv;
            }
        }
    }
    for ch in 0..3 {
        let out = &mut outs[ch];
        for i in 0..r_bins * cols {
            let den = cnt[i].max(1) as f64;
            out[i] = (sums[ch][i] / den) as f32;
        }
    }
}

struct PFrame {
    stem: String,
    n: usize,
    r_bins: usize,
    band: Band,
    unit: f64,
    ok: Vec<bool>,
    l: [Vec<f32>; 3],
    dir: f64,
    s: Vec<f64>,
    shift: f64,
    cr: Vec<i64>,
    n_run: Vec<f64>,
    su2: Vec<f64>,
    su4: Vec<f64>,
    starts: Vec<usize>,
    flat: Vec<usize>,
    u: Vec<f64>,
    gi: Vec<usize>,
}

fn unit_for(n: usize, ref_n: f64) -> f64 {
    let r = n as f64 / ref_n;
    if (0.75..=1.4).contains(&r) {
        return 1.0;
    }
    if r > 1.0 {
        (py_round_i(r).max(1)) as f64
    } else {
        1.0 / (py_round_i(1.0 / r).max(1)) as f64
    }
}

fn prepare_frame(stem: &str, raw: &RawImage, band: &Band, unit: f64) -> Result<PFrame, String> {
    if raw.w != band.w || raw.h != band.h {
        return Err(format!(
            "{}x{}, the band was measured on {}x{}",
            raw.w, raw.h, band.w, band.h
        ));
    }
    let axis_x = band.axis == "x";
    let h = if axis_x { raw.h } else { raw.w };
    let n = if axis_x { raw.w } else { raw.h };
    let scale = raw.scale;
    let gf = gain_full(band);
    let gf32: Vec<f32> = gf.iter().map(|&v| v as f32).collect();
    let lum = match &raw.data {
        RawData::U8(v) => source_lum(v, |x| x as f32, raw, axis_x, h, n, scale, &gf32),
        RawData::U16(v) => source_lum(v, |x| x as f32, raw, axis_x, h, n, scale, &gf32),
        RawData::F32(v) => source_lum(v, |x| x, raw, axis_x, h, n, scale, &gf32),
    };
    let mut lgl = vec![0.0f32; h * n];
    for i in 0..h * n {
        lgl[i] = lum[i].max(1e-5f32).ln();
    }
    let k = odd_py(n as f64 * TEX_FRAC);
    let bl = blur2d_f32(&lgl, h, n, k);
    let mut hp2 = vec![0.0f32; h * n];
    for i in 0..h * n {
        let d = lgl[i] - bl[i];
        hp2[i] = d * d;
    }
    drop(lgl);
    drop(bl);
    let mut tex = blur2d_f32(&hp2, h, n, k);
    drop(hp2);
    for v in tex.iter_mut() {
        *v = v.max(0.0).sqrt();
    }
    let mut valid_keys: Vec<u32> = Vec::with_capacity(h * n);
    for i in 0..h * n {
        if lum[i] > FLOOR {
            valid_keys.push(f32_sort_key(tex[i]));
        }
    }
    if valid_keys.len() < 1000 {
        return Err("frame too dark".to_string());
    }
    let q20 = quantile_linear_keys(valid_keys, 0.2);
    let thr = TEX_REL * q20;
    let mut keep = vec![false; h * n];
    for i in 0..h * n {
        keep[i] = lum[i] > FLOOR && (tex[i] as f64) <= thr;
    }
    let b = (py_round_i((h.min(n)) as f64 * BIN_FRAC)).max(2) as usize;
    let r_bins = h / b;
    if r_bins == 0 {
        return Err("frame too small".to_string());
    }
    // bin counts of keep per (bin row, column)
    let mut cnt = vec![0i32; r_bins * n];
    for r in 0..r_bins {
        for k in 0..b {
            let row = r * b + k;
            for c in 0..n {
                if keep[row * n + c] {
                    cnt[r * n + c] += 1;
                }
            }
        }
    }
    let mut ok = vec![false; r_bins * n];
    let eb = (py_round_i(n as f64 * BORDER_FRAC).max(1)) as usize;
    for r in 0..r_bins {
        for c in 0..n {
            let mut o = cnt[r * n + c] >= b as i32 - (1i32.max((b / 8) as i32));
            if c < eb || c >= n.saturating_sub(eb) {
                o = false;
            }
            ok[r * n + c] = o;
        }
    }
    let mut l = [
        vec![0.0f32; r_bins * n],
        vec![0.0f32; r_bins * n],
        vec![0.0f32; r_bins * n],
    ];
    match &raw.data {
        RawData::U8(v) => source_l_all(v, |x| x as f32, raw, axis_x, n, scale, &gf32, r_bins, b, &keep, &cnt, &mut l),
        RawData::U16(v) => {
            if scale == 65535.0 {
                source_l_all_u16(v, raw, axis_x, n, scale, &gf32, r_bins, b, &keep, &cnt, &mut l)
            } else {
                source_l_all(v, |x| x as f32, raw, axis_x, n, scale, &gf32, r_bins, b, &keep, &cnt, &mut l)
            }
        }
        RawData::F32(v) => source_l_all(v, |x| x, raw, axis_x, n, scale, &gf32, r_bins, b, &keep, &cnt, &mut l),
    };
    let pos = band.pos;
    let dir = if pos / (n as f64) < 0.5 { -1.0 } else { 1.0 };
    let mut s = vec![0.0f64; n];
    for j in 0..n {
        s[j] = (j as f64 - pos) * dir / unit;
    }
    let chunk = (py_round_i(n as f64 * CHUNK_FRAC).max(8)) as usize;
    let minlen = (py_round_i(n as f64 * MINLEN_FRAC).max(4)) as usize;
    let mut cr: Vec<i64> = Vec::new();
    let mut cs: Vec<i64> = Vec::new();
    let mut ct: Vec<i64> = Vec::new();
    for r in 0..r_bins {
        let mut c = 0usize;
        while c < n {
            if !ok[r * n + c] {
                c += 1;
                continue;
            }
            let a = c;
            while c < n && ok[r * n + c] {
                c += 1;
            }
            let e = c;
            if e - a < minlen {
                continue;
            }
            let off = (((r as f64 * 0.6180339887) % 1.0) * chunk as f64) as i64;
            let mut cuts: Vec<i64> = vec![a as i64];
            let start = a as i64 + ((off - a as i64).rem_euclid(chunk as i64));
            let mut p = start;
            while p < e as i64 {
                if p - a as i64 >= minlen as i64 && e as i64 - p >= minlen as i64 {
                    cuts.push(p);
                }
                p += chunk as i64;
            }
            cuts.push(e as i64);
            for w in cuts.windows(2) {
                cr.push(r as i64);
                cs.push(w[0]);
                ct.push(w[1]);
            }
        }
    }
    let nruns = cr.len();
    let mut n_run = Vec::with_capacity(nruns);
    let mut cm = Vec::with_capacity(nruns);
    let mut su2 = Vec::with_capacity(nruns);
    let mut su4 = Vec::with_capacity(nruns);
    for i in 0..nruns {
        let nn = (ct[i] - cs[i]) as f64;
        let cmv = (cs[i] + ct[i] - 1) as f64 / 2.0;
        n_run.push(nn);
        cm.push(cmv);
        su2.push(nn * (nn * nn - 1.0) / 12.0);
        su4.push(nn * (nn * nn - 1.0) * (3.0 * nn * nn - 7.0) / 240.0);
    }
    let lens: Vec<usize> = (0..nruns).map(|i| (ct[i] - cs[i]) as usize).collect();
    let total: usize = lens.iter().sum();
    let mut starts: Vec<usize> = Vec::with_capacity(nruns + 1);
    let mut acc = 0usize;
    for &ln in &lens {
        starts.push(acc);
        acc += ln;
    }
    starts.push(acc);
    let mut q = Vec::with_capacity(total);
    for (i, &ln) in lens.iter().enumerate() {
        for _ in 0..ln {
            q.push(i);
        }
    }
    let mut flat = Vec::with_capacity(total);
    for i in 0..nruns {
        let base = cr[i] as usize * n + cs[i] as usize;
        let ln = lens[i];
        for kx in 0..ln {
            flat.push(base + kx);
        }
    }
    let mut u = Vec::with_capacity(total);
    for i in 0..total {
        let col = (flat[i] % n) as f64;
        u.push(col - cm[q[i]]);
    }
    Ok(PFrame {
        stem: stem.to_string(),
        n,
        r_bins,
        band: band.clone(),
        unit,
        ok,
        l,
        dir,
        s,
        shift: 0.0,
        cr,
        n_run, su2, su4,
        starts, flat, u,
        gi: vec![0; n],
    })
}

fn chunk_fit(f: &PFrame, y: &[f64], use_mask: &[bool]) -> (Vec<f64>, Vec<f64>) {
    let nr = f.cr.len();
    let mut rms = vec![0.0f64; nr];
    let mut fit = vec![f64::NAN; f.r_bins * f.n];
    if nr == 0 {
        return (fit, rms);
    }
    let mut c0 = vec![0.0f64; nr];
    let mut c1 = vec![0.0f64; nr];
    let mut c2 = vec![0.0f64; nr];
    for r in 0..nr {
        let start = f.starts[r];
        let end = f.starts[r + 1];
        let len = end - start;
        // every run is a contiguous segment of the flattened (r_bins, n) grid
        let base = f.flat[start] as usize;
        let ys = &y[base..base + len];
        let us = &f.u[start..end];
        let mut sy = 0.0f64;
        let mut suy = 0.0f64;
        let mut su2y = 0.0f64;
        let mut syy = 0.0f64;
        for (&yv, &u) in ys.iter().zip(us.iter()) {
            sy += yv;
            suy += yv * u;
            su2y += yv * u * u;
            syy += yv * yv;
        }
        let nn = f.n_run[r];
        let su2 = f.su2[r];
        let det = f.su4[r] * nn - su2 * su2;
        let a1 = suy / su2;
        let a2 = (su2y * nn - su2 * sy) / det;
        let a0 = (f.su4[r] * sy - su2 * su2y) / det;
        c0[r] = a0;
        c1[r] = a1;
        c2[r] = a2;
        let rss = syy - (a0 * sy + a1 * suy + a2 * su2y);
        rms[r] = (rss.max(0.0) / nn).sqrt();
    }
    for r in 0..nr {
        if !use_mask.get(r).copied().unwrap_or(false) {
            continue;
        }
        let start = f.starts[r];
        let end = f.starts[r + 1];
        let len = end - start;
        let base = f.flat[start] as usize;
        let us = &f.u[start..end];
        let fit_slice = &mut fit[base..base + len];
        let (a0, a1, a2) = (c0[r], c1[r], c2[r]);
        for (fv, &u) in fit_slice.iter_mut().zip(us.iter()) {
            *fv = a0 + a1 * u + a2 * u * u;
        }
    }
    (fit, rms)
}

struct ColMedian {
    m: Vec<f64>,
    cnt: Vec<usize>,
}

fn colmedian(e: &[f64], rows: usize, cols: usize) -> ColMedian {
    let mut m = vec![f64::NAN; cols];
    let mut cnt = vec![0usize; cols];
    // transpose the sort keys into column-major layout with 16x16 tiles so
    // each column's median selects from a contiguous slice
    const T: usize = 16;
    let mut keys_col = vec![0u64; rows * cols];
    for r0 in (0..rows).step_by(T) {
        let r1 = (r0 + T).min(rows);
        for c0 in (0..cols).step_by(T) {
            let c1 = (c0 + T).min(cols);
            for r in r0..r1 {
                let base = r * cols;
                for c in c0..c1 {
                    let v = e[base + c];
                    if v.is_finite() {
                        let n = cnt[c];
                        keys_col[c * rows + n] = f64_sort_key(v);
                        cnt[c] = n + 1;
                    }
                }
            }
        }
    }
    for c in 0..cols {
        let n = cnt[c];
        if n > 0 {
            m[c] = median_keys(&mut keys_col[c * rows..c * rows + n]);
        }
    }
    ColMedian { m, cnt }
}

fn runs_used(f: &PFrame, y: &[f64], rowsel: Option<&[bool]>, iters: usize) -> Vec<bool> {
    let nr = f.cr.len();
    let base: Vec<bool> = (0..nr).map(|r| match rowsel {
        None => true,
        Some(rs) => rs[f.cr[r] as usize],
    }).collect();
    let mut use_mask = base.clone();
    for _ in 0..iters {
        let (_fit, rms) = chunk_fit(f, y, &use_mask);
        if !base.iter().any(|&b| b) {
            break;
        }
        let sel: Vec<f64> = (0..nr).filter(|&r| base[r]).map(|r| rms[r]).collect();
        let med = median_slice(&sel);
        for r in 0..nr {
            use_mask[r] = base[r] && rms[r] <= REJECT * med;
        }
    }
    use_mask
}

struct ProfileOut {
    m: Vec<f64>,
    cnt: Vec<usize>,
}

fn profile_chan(
    f: &PFrame,
    ch: usize,
    pred: &[f64],
    rowsel: Option<&[bool]>,
    iters: usize,
    use_opt: Option<&[bool]>,
) -> ProfileOut {
    let rn = f.r_bins * f.n;
    let mut y = vec![0.0f64; rn];
    for r in 0..f.r_bins {
        for c in 0..f.n {
            let idx = r * f.n + c;
            y[idx] = f.l[ch][idx] as f64 - pred[c];
        }
    }
    let use_owned;
    let use_ref: &[bool] = match use_opt {
        Some(u) => u,
        None => {
            use_owned = runs_used(f, &y, rowsel, iters);
            &use_owned
        }
    };
    let (fit, _rms) = chunk_fit(f, &y, use_ref);
    let mut e = vec![f64::NAN; rn];
    for i in 0..rn {
        let lv = f.l[ch][i] as f64;
        let fv = fit[i];
        if fv.is_finite() {
            e[i] = lv - fv;
        }
    }
    let cm = colmedian(&e, f.r_bins, f.n);
    let mut m = cm.m;
    let cnt = cm.cnt;
    for c in 0..f.n {
        if cnt[c] < MIN_BINS {
            m[c] = f64::NAN;
        }
    }
    ProfileOut { m, cnt }
}

fn resid_profile(f: &PFrame, c: &[f64], use_mask: &[bool]) -> Vec<f64> {
    let rn = f.r_bins * f.n;
    let mut y = vec![0.0f64; rn];
    for r in 0..f.r_bins {
        for col in 0..f.n {
            y[r * f.n + col] = c[col];
        }
    }
    let (fit, _rms) = chunk_fit(f, &y, use_mask);
    let mut sums = vec![0.0f64; f.n];
    let mut cnts = vec![0usize; f.n];
    for r in 0..f.r_bins {
        for col in 0..f.n {
            let idx = r * f.n + col;
            let cv = c[col];
            let fv = fit[idx];
            if cv.is_finite() && fv.is_finite() {
                sums[col] += cv - fv;
                cnts[col] += 1;
            }
        }
    }
    let mut out = vec![f64::NAN; f.n];
    for col in 0..f.n {
        if cnts[col] > 0 {
            out[col] = sums[col] / cnts[col].max(1) as f64;
        }
    }
    out
}

struct Grid {
    g0: i64,
    size: usize,
    ref_px: f64,
    hp: usize,
    mix_lo: usize,
    mix_hi: usize,
}

impl Grid {
    fn new(frames: &[PFrame]) -> Grid {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut ns: Vec<f64> = Vec::new();
        for f in frames {
            for &v in &f.s {
                if v < lo { lo = v; }
                if v > hi { hi = v; }
            }
            ns.push(f.n as f64 / f.unit);
        }
        let g0 = lo.floor() as i64 - 2;
        let size = (hi.ceil() as i64 + 3 - g0) as usize;
        let ref_px = median_f64(&mut ns);
        let hp = odd_py(ref_px * HP_FRAC2);
        let mix_lo = 2usize.max(py_round_i(ref_px * MIX_LO_FRAC).max(0) as usize);
        let mix_hi = odd_py(ref_px * MIX_HI_FRAC);
        Grid { g0, size, ref_px, hp, mix_lo, mix_hi }
    }

    fn update_gi(&self, frames: &mut [PFrame]) {
        for f in frames.iter_mut() {
            f.gi = f.s.iter().map(|&x| {
                let v = py_round_i(x) - self.g0;
                v.clamp(0, self.size as i64 - 1) as usize
            }).collect();
        }
    }

    fn at(&self, f: &PFrame, t: &[f64]) -> Vec<f64> {
        let last = self.size as i64 - 1;
        let mut out = Vec::with_capacity(f.n);
        for &x in &f.s {
            if x < self.g0 as f64 {
                out.push(t[0]);
            } else if x > (self.g0 + last) as f64 {
                out.push(t[self.size - 1]);
            } else {
                let xi = x.floor() as i64;
                let idx = (xi - self.g0) as usize;
                if idx >= self.size - 1 {
                    out.push(t[self.size - 1]);
                } else if x == (self.g0 + idx as i64) as f64 {
                    out.push(t[idx]);
                } else {
                    let slope = t[idx + 1] - t[idx];
                    out.push(slope * (x - (self.g0 + idx as i64) as f64) + t[idx]);
                }
            }
        }
        out
    }

    fn band(&self, t: &[f64]) -> Vec<f64> {
        let h = highpass(t, self.hp);
        h.into_iter().map(|v| if v.is_finite() { v } else { 0.0 }).collect()
    }
}

fn align_frames(frames: &mut [PFrame]) {
    let one: Vec<usize> = frames.iter().enumerate().filter(|(_, f)| f.unit == 1.0).map(|(i, _)| i).collect();
    if one.is_empty() {
        return;
    }
    let off: Vec<f64> = one.iter().map(|&i| -frames[i].dir * frames[i].band.pos).collect();
    let mut sc = 0.0f64;
    let mut ss = 0.0f64;
    for &o in &off {
        let a = 2.0 * std::f64::consts::PI * o;
        sc += a.cos();
        ss += a.sin();
    }
    let _n = off.len() as f64;
    let phase = ss.atan2(sc) / (2.0 * std::f64::consts::PI);
    for (k, &i) in one.iter().enumerate() {
        let f = &mut frames[i];
        let shift = py_round_i(off[k] - phase) as f64;
        f.shift = shift;
        f.s = (0..f.n).map(|j| f.dir * j as f64 + shift).collect();
    }
}

fn shifted(t: &[f64], d: i64) -> Vec<f64> {
    let n = t.len();
    let mut y = vec![f64::NAN; n];
    if d >= 0 {
        let dd = d as usize;
        if dd < n {
            y[..n - dd].copy_from_slice(&t[dd..]);
        }
    } else {
        let dd = (-d) as usize;
        if dd < n {
            y[dd..].copy_from_slice(&t[..n - dd]);
        }
    }
    y
}

fn corrcoef(a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for i in 0..a.len() {
        let da = a[i] - ma;
        let db = b[i] - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    let den = (va * vb).sqrt();
    let r = if den > 0.0 { cov / den } else { f64::NAN };
    (r, den)
}

fn register_frames(
    frames: &mut [PFrame],
    t_roll: &[f64],
    profs: &HashMap<String, Vec<f32>>,
    grid: &Grid,
) -> HashMap<String, i64> {
    let hi = odd_py(grid.ref_px * REG_HI_FRAC);
    let k_shift = (py_round_i(grid.ref_px * REG_MAX_FRAC).max(1)) as i64;
    let tb = bandpass(t_roll, grid.mix_lo, hi);
    let mut moved = HashMap::new();
    for f in frames.iter_mut() {
        if f.unit != 1.0 || !profs.contains_key(&f.stem) {
            continue;
        }
        let pf: Vec<f64> = profs[&f.stem].iter().map(|&v| v as f64).collect();
        let x = bandpass(&pf, grid.mix_lo, hi);
        let cols: Vec<usize> = x.iter().enumerate().filter(|(_, x)| (*x).is_finite()).map(|(i, _)| i).collect();
        if cols.len() < REG_WINDOWS * 50 {
            continue;
        }
        let start = cols[0] as f64;
        let stop = (cols[cols.len() - 1] + 1) as f64;
        let step = (stop - start) / REG_WINDOWS as f64;
        let mut edges: Vec<i64> = Vec::with_capacity(REG_WINDOWS + 1);
        for i in 0..=REG_WINDOWS {
            let v = if i == REG_WINDOWS { stop } else { start + i as f64 * step };
            edges.push(v.trunc() as i64);
        }
        let mut curves: Vec<Vec<f64>> = Vec::new();
        let ncur = (2 * k_shift + 1) as usize;
        for w in 0..REG_WINDOWS {
            let a = edges[w] as usize;
            let b = edges[w + 1] as usize;
            if b <= a || b > x.len() {
                continue;
            }
            let mut rw = vec![f64::NAN; ncur];
            for (i, d) in (-k_shift..=k_shift).enumerate() {
                let yd = shifted(&tb, d);
                let mut xs: Vec<f64> = Vec::new();
                let mut ys: Vec<f64> = Vec::new();
                for g in a..b {
                    let xv = x[g];
                    let yv = yd[g];
                    if xv.is_finite() && yv.is_finite() {
                        xs.push(xv);
                        ys.push(yv);
                    }
                }
                if xs.len() > 50 {
                    let (r, _den) = corrcoef(&xs, &ys);
                    rw[i] = r;
                }
            }
            if rw.iter().all(|v| v.is_finite()) {
                curves.push(rw);
            }
        }
        if curves.len() < REG_WINDOWS / 2 {
            continue;
        }
        let mut rs = vec![0.0f64; ncur];
        for c in &curves {
            for i in 0..ncur {
                rs[i] += c[i];
            }
        }
        let nc = curves.len() as f64;
        for v in rs.iter_mut() {
            *v /= nc;
        }
        let mut best = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &v) in rs.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        if !(best > 0 && best < ncur - 1) || rs[best] < REG_MIN_R {
            continue;
        }
        let c2 = rs[best - 1] - 2.0 * rs[best] + rs[best + 1];
        let peak = best as f64 - k_shift as f64
            + if c2 < 0.0 { 0.5 * (rs[best - 1] - rs[best + 1]) / c2 } else { 0.0 };
        let d = py_round_i(peak);
        if d != 0 && peak.abs() >= REG_MIN_LAG {
            f.s = f.s.iter().map(|&v| v + d as f64).collect();
            f.shift += d as f64;
            moved.insert(f.stem.clone(), d);
        }
    }
    moved
}

// --- linear algebra for Anderson acceleration (k <= 5) --------------------

fn jacobi_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut off = 0.0f64;
        for i in 0..n {
            for j in i + 1..n {
                off += a[i][j] * a[i][j];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-30 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                let app = a[p][p];
                let aqq = a[q][q];
                let apq = a[p][q];
                a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        a[k][p] = c * akp - s * akq;
                        a[p][k] = a[k][p];
                        a[k][q] = s * akp + c * akq;
                        a[q][k] = a[k][q];
                    }
                    let vkp = v[k][p];
                    let vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let vals: Vec<f64> = (0..n).map(|i| a[i][i]).collect();
    (vals, v)
}

/// np.linalg.lstsq(A, b, rcond=1e-6)[0] where A columns are dF entries.
fn lstsq_cols(df: &[Vec<f64>], b: &[f64], m: usize, rcond: f64) -> Vec<f64> {
    let k = df.len();
    if k == 0 {
        return Vec::new();
    }
    let mut g = vec![vec![0.0f64; k]; k];
    let mut rhs = vec![0.0f64; k];
    for i in 0..k {
        let ci = &df[i];
        let mut ri = 0.0f64;
        for r in 0..m {
            ri += ci[r] * b[r];
        }
        rhs[i] = ri;
        for j in i..k {
            let cj = &df[j];
            let mut s = 0.0f64;
            for r in 0..m {
                s += ci[r] * cj[r];
            }
            g[i][j] = s;
            g[j][i] = s;
        }
    }
    let (evals, evecs) = jacobi_eigen(g);
    let svals: Vec<f64> = evals.iter().map(|&e| e.max(0.0).sqrt()).collect();
    let smax = svals.iter().copied().fold(0.0f64, f64::max);
    let mut gam = vec![0.0f64; k];
    for e in 0..k {
        if svals[e] > rcond * smax && evals[e] > 0.0 {
            let mut dot = 0.0f64;
            for i in 0..k {
                dot += evecs[i][e] * rhs[i];
            }
            let coef = dot / evals[e];
            for i in 0..k {
                gam[i] += coef * evecs[i][e];
            }
        }
    }
    gam
}

fn roll_template(
    frames: &[PFrame],
    ch: usize,
    grid: &Grid,
    iters: usize,
) -> (Vec<f64>, HashMap<String, Vec<f32>>) {
    let fr_idx: Vec<usize> = frames.iter().enumerate().filter(|(_, f)| f.unit == 1.0).map(|(i, _)| i).collect();
    let fr: Vec<&PFrame> = fr_idx.iter().map(|&i| &frames[i]).collect();
    let mut uses: Vec<Vec<bool>> = fr.iter().map(|f| vec![true; f.cr.len()]).collect();
    let mut profs_rows: Vec<Vec<f32>> = vec![vec![f32::NAN; grid.size]; fr.len()];
    let nf = fr.len();

    let red = (0..nf)
        .into_par_iter()
        .map(|_| 0.0f64)
        .sum::<f64>();
    let _ = red;

    let mut x = vec![0.0f64; grid.size];
    let mut dx: Vec<Vec<f64>> = Vec::new();
    let mut df: Vec<Vec<f64>> = Vec::new();
    let mut xp: Option<Vec<f64>> = None;
    let mut fp: Option<Vec<f64>> = None;
    let mut last_g = vec![0.0f64; grid.size];
    let mut last_sup = vec![false; grid.size];

    for it in 0..iters {
        // one(i, b, it) parallel over frames; each returns (row, uses)
        let results: Vec<(Vec<bool>, Vec<f32>)> = (0..nf)
            .into_par_iter()
            .map(|i| {
                let f = fr[i];
                let mut use_i = uses[i].clone();
                let rn = f.r_bins * f.n;
                let mut y = vec![0.0f64; rn];
                for r in 0..f.r_bins {
                    for c in 0..f.n {
                        let idx = r * f.n + c;
                        y[idx] = f.l[ch][idx] as f64 - x[f.gi[c]];
                    }
                }
                let (fit, rms) = chunk_fit(f, &y, &use_i);
                if (1..=2).contains(&it) {
                    let mut r = rms.clone();
                    let med = median_f64(&mut r);
                    for j in 0..use_i.len() {
                        use_i[j] = rms[j] <= REJECT * med;
                    }
                }
                let cm = colmedian_minus_l(f, ch, &fit);
                let mut row = vec![f32::NAN; grid.size];
                for c in 0..f.n {
                    row[f.gi[c]] = cm[c];
                }
                (use_i, row)
            })
            .collect();
        for i in 0..nf {
            uses[i] = results[i].0.clone();
            profs_rows[i] = results[i].1.clone();
        }
        // F: nanmedian over frames + support
        let mut g = vec![0.0f64; grid.size];
        let mut sup = vec![false; grid.size];
        let mut colbuf: Vec<u64> = Vec::with_capacity(nf);
        for j in 0..grid.size {
            colbuf.clear();
            let mut cnt = 0usize;
            for i in 0..nf {
                let v = profs_rows[i][j];
                if v.is_finite() {
                    colbuf.push(f64_sort_key(v as f64));
                    cnt += 1;
                }
            }
            let med = if colbuf.is_empty() { f64::NAN } else { median_keys(&mut colbuf) };
            if med.is_finite() && cnt >= MIN_FRAMES {
                sup[j] = true;
                g[j] = med;
            } else {
                sup[j] = false;
                g[j] = 0.0;
            }
        }
        let mut fk = vec![0.0f64; grid.size];
        for j in 0..grid.size {
            fk[j] = if sup[j] { g[j] - x[j] } else { 0.0 };
        }
        if let Some(fp_v) = fp.as_ref() {
            let nfk = fk.iter().map(|v| v * v).sum::<f64>().sqrt();
            let nfp = fp_v.iter().map(|v| v * v).sum::<f64>().sqrt();
            if nfk > 2.0 * nfp {
                dx.clear();
                df.clear();
            } else {
                let xpv = xp.as_ref().unwrap();
                dx.push((0..grid.size).map(|j| x[j] - xpv[j]).collect());
                df.push((0..grid.size).map(|j| fk[j] - fp_v[j]).collect());
                if dx.len() > ANDERSON {
                    let drop = dx.len() - ANDERSON;
                    dx.drain(0..drop);
                    df.drain(0..drop);
                }
            }
        }
        xp = Some(x.clone());
        fp = Some(fk.clone());
        if !df.is_empty() {
            let gam = lstsq_cols(&df, &fk, grid.size, 1e-6);
            let mut new_x = vec![0.0f64; grid.size];
            for j in 0..grid.size {
                let mut a_sum = 0.0f64;
                for t in 0..df.len() {
                    a_sum += df[t][j] + dx[t][j];
                }
                // Python: g - (stack(dX,1) + A) @ gam
                // (stack(dX,1) + A)[j, t] = dx[t][j] + df[t][j]
                let mut corr = 0.0f64;
                for t in 0..df.len() {
                    corr += (dx[t][j] + df[t][j]) * gam[t];
                }
                let _ = a_sum;
                new_x[j] = g[j] - corr;
            }
            x = new_x;
        } else {
            x = g.clone();
        }
        for j in 0..grid.size {
            if !sup[j] {
                x[j] = 0.0;
            }
        }
        last_g = g;
        last_sup = sup;
    }
    let t_out: Vec<f64> = (0..grid.size)
        .map(|j| if last_sup[j] { last_g[j] } else { f64::NAN })
        .collect();
    let mut profs = HashMap::new();
    for (i, f) in fr.iter().enumerate() {
        profs.insert(f.stem.clone(), profs_rows[i].clone());
    }
    (t_out, profs)
}

/// colmedian of (f.L[ch] - fit) with cnt<MIN_BINS -> nan, as f32 profile row.
fn colmedian_minus_l(f: &PFrame, ch: usize, fit: &[f64]) -> Vec<f32> {
    let rows = f.r_bins;
    let cols = f.n;
    let l = &f.l[ch];
    let mut m = vec![f64::NAN; cols];
    let mut cnt = vec![0usize; cols];
    const T: usize = 16;
    let mut keys_col = vec![0u64; rows * cols];
    for r0 in (0..rows).step_by(T) {
        let r1 = (r0 + T).min(rows);
        for c0 in (0..cols).step_by(T) {
            let c1 = (c0 + T).min(cols);
            for r in r0..r1 {
                let base = r * cols;
                for c in c0..c1 {
                    let idx = base + c;
                    let fv = fit[idx];
                    if fv.is_finite() {
                        let n = cnt[c];
                        keys_col[c * rows + n] = f64_sort_key(l[idx] as f64 - fv);
                        cnt[c] = n + 1;
                    }
                }
            }
        }
    }
    for c in 0..cols {
        let n = cnt[c];
        if n >= MIN_BINS {
            m[c] = median_keys(&mut keys_col[c * rows..c * rows + n]);
        }
    }
    m.iter().map(|&v| v as f32).collect()
}

fn near_template(
    profs: &HashMap<String, Vec<f32>>,
    order: &[String],
    rank: &HashMap<String, usize>,
    stem: &str,
    grid_size: usize,
) -> Vec<f64> {
    let have: Vec<usize> = order.iter().enumerate().filter(|(_, s)| profs.contains_key(*s)).map(|(i, _)| i).collect();
    let Some(&me) = rank.get(stem) else {
        return vec![f64::NAN; grid_size];
    };
    if have.is_empty() {
        return vec![f64::NAN; grid_size];
    }
    let mut pick = have.clone();
    pick.sort_by_key(|&idx| (idx.abs_diff(me), idx));
    pick.truncate(NEAR + 1);
    let mut t = vec![f64::NAN; grid_size];
    let mut buf: Vec<u64> = Vec::with_capacity(pick.len());
    let min_need = MIN_FRAMES.min(pick.len());
    for j in 0..grid_size {
        buf.clear();
        for &idx in &pick {
            let v = profs[&order[idx]][j];
            if v.is_finite() {
                buf.push(f64_sort_key(v as f64));
            }
        }
        if buf.len() >= min_need {
            t[j] = median_keys(&mut buf);
        }
    }
    t
}

// --- offset columns --------------------------------------------------------

struct OffsetFit {
    a: Vec<f64>,
    se: Vec<f64>,
    dark: Option<f64>,
}

fn offset_fit(f: &PFrame, ch: usize) -> OffsetFit {
    let n = f.n;
    let rbn = f.r_bins;
    let shifts: Vec<i64> = {
        let mut v = Vec::new();
        for &d in &OFF_NB {
            v.push(-d);
            v.push(d);
        }
        v
    };
    let mut sum_n = vec![0.0f64; n];
    let mut sx = vec![0.0f64; n];
    let mut sxx = vec![0.0f64; n];
    let mut sy = vec![0.0f64; n];
    let mut sxy = vec![0.0f64; n];
    let mut syy = vec![0.0f64; n];
    let mut lvals6 = [0.0f64; 6];
    for r in 0..rbn {
        for j in 0..n {
            let idx = r * n + j;
            let mut valid = f.ok[idx];
            if valid {
                for &sh in &shifts {
                    let jj = j as i64 + sh;
                    if jj < 0 || jj >= n as i64 || !f.ok[r * n + jj as usize] {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                continue;
            }
            for (k, &sh) in shifts.iter().enumerate() {
                let jj = (j as i64 + sh) as usize;
                lvals6[k] = f.l[ch][r * n + jj] as f64;
            }
            let mut v6 = lvals6;
            let nb = median_f64(&mut v6);
            let lv = f.l[ch][idx] as f64;
            let iv = nb.exp();
            let dv = lv.exp() - iv;
            sum_n[j] += 1.0;
            sx[j] += iv;
            sxx[j] += iv * iv;
            sy[j] += dv;
            sxy[j] += iv * dv;
            syy[j] += dv * dv;
        }
    }
    let mut a_out = vec![f64::NAN; n];
    let mut se_out = vec![f64::NAN; n];
    for j in 0..n {
        let nn = sum_n[j];
        let sxj = sx[j];
        let sxxj = sxx[j];
        let det = nn * sxxj - sxj * sxj;
        if det > 0.0 {
            let syj = sy[j];
            let sxyj = sxy[j];
            let syyj = syy[j];
            let a = (sxxj * syj - sxj * sxyj) / det;
            let k = (nn * sxyj - sxj * syj) / det;
            let rss = (syyj - a * syj - k * sxyj).max(0.0);
            let se_arg = rss / (nn - 2.0).max(1.0) * sxxj / det;
            if se_arg >= 0.0 {
                let se = se_arg.sqrt();
                if nn >= 2.0 * MIN_BINS as f64
                    && det > OFF_SPREAD * OFF_SPREAD * sxj * sxj
                    && se > 0.0
                {
                    a_out[j] = a;
                    se_out[j] = se;
                }
            }
        }
    }
    // dark level: np.percentile(exp(L[ok]), 5)
    let mut lv: Vec<f32> = Vec::new();
    for r in 0..rbn {
        for j in 0..n {
            if f.ok[r * n + j] {
                lv.push((f.l[ch][r * n + j]).exp());
            }
        }
    }
    let dark = if lv.is_empty() {
        None
    } else {
        let lv64: Vec<f64> = lv.iter().map(|&x| x as f64).collect();
        Some(quantile_linear(&lv64, 0.05))
    };
    OffsetFit { a: a_out, se: se_out, dark }
}

fn nanmedian_cols(rows: &[Vec<f64>], cols: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; cols];
    let mut buf: Vec<f64> = Vec::with_capacity(rows.len());
    for c in 0..cols {
        buf.clear();
        for r in rows {
            let v = r[c];
            if v.is_finite() {
                buf.push(v);
            }
        }
        if !buf.is_empty() {
            out[c] = median_f64(&mut buf);
        }
    }
    out
}

fn wmedian_grid(a: &[Vec<f64>], w: &[Vec<f64>], cols: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; cols];
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(a.len());
    for c in 0..cols {
        pairs.clear();
        for i in 0..a.len() {
            let av = a[i][c];
            let wv = w[i][c];
            if av.is_finite() && wv > 0.0 {
                pairs.push((av, wv));
            }
        }
        if pairs.is_empty() {
            continue;
        }
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
        let total: f64 = pairs.iter().map(|p| p.1).sum();
        if total > 0.0 {
            let mut acc = 0.0f64;
            for &(av, wv) in &pairs {
                acc += wv;
                if acc >= 0.5 * total {
                    out[c] = av;
                    break;
                }
            }
        }
    }
    out
}

fn wmedian_single(vals: &[f64], weights: &[f64]) -> f64 {
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    for i in 0..vals.len() {
        if vals[i].is_finite() && weights[i] > 0.0 {
            pairs.push((vals[i], weights[i]));
        }
    }
    if pairs.is_empty() {
        return f64::NAN;
    }
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    let total: f64 = pairs.iter().map(|p| p.1).sum();
    let mut acc = 0.0f64;
    for &(av, wv) in &pairs {
        acc += wv;
        if acc >= 0.5 * total {
            return av;
        }
    }
    pairs[pairs.len() - 1].0
}

fn py_sign(x: f64) -> Option<i32> {
    if x.is_nan() {
        None
    } else if x > 0.0 {
        Some(1)
    } else if x < 0.0 {
        Some(-1)
    } else {
        Some(0)
    }
}

#[derive(Clone, Debug)]
struct FoundOffset {
    ch: usize,
    s: i64,
    a: f64,
    z: f64,
    frames: usize,
}

fn find_offsets(
    frames: &[PFrame],
    grid: &Grid,
    order: &[String],
) -> (HashMap<String, Vec<(usize, usize, f64)>>, Vec<FoundOffset>) {
    let mut out: HashMap<String, Vec<(usize, usize, f64)>> =
        frames.iter().map(|f| (f.stem.clone(), Vec::new())).collect();
    let mut found: Vec<FoundOffset> = Vec::new();
    let fr: Vec<&PFrame> = frames.iter().filter(|f| f.unit == 1.0).collect();
    if fr.len() < MIN_FRAMES {
        return (out, found);
    }
    let mut rank: HashMap<String, usize> = HashMap::new();
    for (i, s) in order.iter().enumerate() {
        rank.insert(s.clone(), i);
    }
    for ch in 0..3 {
        let nf = fr.len();
        let cols = grid.size;
        // fit per frame in parallel
        let fits: Vec<OffsetFit> = fr.par_iter().map(|f| offset_fit(f, ch)).collect();
        let mut ag = vec![vec![f64::NAN; cols]; nf];
        let mut sg = vec![vec![f64::NAN; cols]; nf];
        let mut dark: Vec<f64> = Vec::new();
        for (i, f) in fr.iter().enumerate() {
            let g = gain_full(&f.band);
            let a = &fits[i].a;
            let se = &fits[i].se;
            for j in 0..f.n {
                let gi = f.gi[j];
                ag[i][gi] = a[j] / g[j];
                sg[i][gi] = se[j] / g[j];
            }
            if let Some(d) = fits[i].dark {
                dark.push(d);
            }
            let _ = i;
        }
        if dark.is_empty() {
            continue;
        }
        let dark_m = median_slice(&dark);
        // weights: 1/se^2 capped at OFF_WCAP * column median
        let mut w = vec![vec![0.0f64; cols]; nf];
        let mut rows_w: Vec<Vec<f64>> = vec![vec![f64::NAN; cols]; nf];
        for i in 0..nf {
            for c in 0..cols {
                let s = sg[i][c];
                if s.is_finite() && s > 0.0 {
                    let wv = 1.0 / s.max(1e-12).powi(2);
                    w[i][c] = wv;
                    rows_w[i][c] = wv;
                }
            }
        }
        let med_w = nanmedian_cols(&rows_w, cols);
        for i in 0..nf {
            for c in 0..cols {
                let lim = if med_w[c].is_finite() { OFF_WCAP * med_w[c] } else { 0.0 };
                if w[i][c] > lim {
                    w[i][c] = lim;
                }
            }
        }
        // cnt finite Ag per column
        let mut cnt = vec![0usize; cols];
        for c in 0..cols {
            let mut k = 0;
            for i in 0..nf {
                if ag[i][c].is_finite() {
                    k += 1;
                }
            }
            cnt[c] = k;
        }
        let med = wmedian_grid(&ag, &w, cols);
        let mut c_scale = vec![1.0f64; cols];
        let mut z = vec![f64::NAN; cols];
        let mut share = vec![0.0f64; cols];
        for col in 0..cols {
            // nanmedian of abs(Ag - med)/Sg
            let mut buf: Vec<f64> = Vec::new();
            for i in 0..nf {
                let av = ag[i][col];
                let sv = sg[i][col];
                let mv = med[col];
                if av.is_finite() && sv.is_finite() && mv.is_finite() {
                    buf.push((av - mv).abs() / sv);
                }
            }
            let mad = if buf.is_empty() { f64::NAN } else { median_f64(&mut buf) };
            c_scale[col] = if mad.is_nan() { f64::NAN } else { (1.4826 * mad).max(1.0) };
            let mut sw = 0.0f64;
            let mut w2s2 = 0.0f64;
            let mut shw = 0.0f64;
            let msign = py_sign(med[col]);
            for i in 0..nf {
                sw += w[i][col];
                let s = sg[i][col];
                if s.is_finite() && w[i][col].is_finite() {
                    w2s2 += w[i][col] * w[i][col] * s * s;
                }
                if let (Some(ag_s), Some(m_s)) = (py_sign(ag[i][col]), msign) {
                    if ag_s == m_s {
                        shw += w[i][col];
                    }
                }
            }
            if sw > 0.0 && c_scale[col].is_finite() {
                let denom = c_scale[col] * w2s2.sqrt();
                z[col] = if denom > 0.0 { med[col] * sw / denom } else { f64::NAN };
                share[col] = shw / sw;
            } else {
                z[col] = f64::NAN;
                share[col] = f64::NAN;
            }
        }
        let need_cnt = MIN_FRAMES.max(fr.len() / 3);
        let mut cand_cols: Vec<usize> = Vec::new();
        for col in 0..cols {
            if cnt[col] >= need_cnt
                && z[col].is_finite() && z[col].abs() >= OFF_Z
                && share[col] >= OFF_SIGN
                && med[col].abs() >= OFF_MIN * dark_m
            {
                cand_cols.push(col);
            }
        }
        for gcol in cand_cols {
            let col_vals: Vec<f64> = (0..nf).map(|i| ag[i][gcol]).collect();
            let col_w: Vec<f64> = (0..nf).map(|i| w[i][gcol]).collect();
            let have: Vec<usize> = (0..nf)
                .filter(|&i| col_vals[i].is_finite() && col_w[i] > 0.0)
                .collect();
            found.push(FoundOffset {
                ch,
                s: gcol as i64 + grid.g0,
                a: med[gcol],
                z: round_n(z[gcol], 1),
                frames: have.len(),
            });
            for (i, f) in fr.iter().enumerate() {
                let js: Vec<usize> = f.gi.iter().enumerate().filter(|(_, x)| **x == gcol).map(|(j, _)| j).collect();
                if js.len() != 1 || !(js[0] > 0 && js[0] < f.n - 1) {
                    continue;
                }
                let me = rank.get(&f.stem).copied().unwrap_or(i);
                let mut near = have.clone();
                near.sort_by_key(|&q| {
                    let rq = rank.get(&fr[q].stem).copied().unwrap_or(q);
                    (rq.abs_diff(me), rq)
                });
                near.truncate(NEAR + 1);
                let vals: Vec<f64> = near.iter().map(|&q| col_vals[q]).collect();
                let ws: Vec<f64> = near.iter().map(|&q| col_w[q]).collect();
                let a = wmedian_single(&vals, &ws);
                out.get_mut(&f.stem).unwrap().push((ch, js[0], a));
            }
        }
    }
    (out, found)
}

fn remove_offsets(f: &mut PFrame, offs: &[(usize, usize, f64)]) {
    let g = gain_full(&f.band);
    for &(ch, j, a) in offs {
        for r in 0..f.r_bins {
            let idx = r * f.n + j;
            let v = (f.l[ch][idx] as f64).exp() - a * g[j];
            f.l[ch][idx] = v.max(1e-5).ln() as f32;
        }
    }
}

fn line_through(x: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    let n = xp.len();
    let mut v = vec![0.0f64; x.len()];
    for (i, &xi) in x.iter().enumerate() {
        let mut val = if xi < xp[0] {
            fp[0]
        } else if xi > xp[n - 1] {
            fp[n - 1]
        } else {
            let mut lo = 0usize;
            let mut hi = n - 1;
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if xp[mid] <= xi { lo = mid; } else { hi = mid; }
            }
            if xi == xp[n - 1] {
                fp[n - 1]
            } else if xi == xp[lo] {
                fp[lo]
            } else {
                let slope = (fp[hi] - fp[lo]) / (xp[hi] - xp[lo]);
                slope * (xi - xp[lo]) + fp[lo]
            }
        };
        if n >= 2 {
            if xi < xp[0] && xp[1] > xp[0] {
                val = fp[0] + (fp[1] - fp[0]) * (xi - xp[0]) / (xp[1] - xp[0]);
            } else if xi > xp[n - 1] && xp[n - 1] > xp[n - 2] {
                val = fp[n - 2] + (fp[n - 1] - fp[n - 2]) * (xi - xp[n - 2]) / (xp[n - 1] - xp[n - 2]);
            }
        }
        v[i] = val;
    }
    v
}

fn offset_rows(raw: &RawImage, band: &Band, offs: &[(usize, usize, f64)], rows: usize) -> Result<Vec<OffsetCol>, String> {
    if offs.is_empty() {
        return Ok(Vec::new());
    }
    if raw.w != band.w || raw.h != band.h {
        return Err(format!(
            "{}x{}, the band was measured on {}x{}",
            raw.w, raw.h, band.w, band.h
        ));
    }
    let axis_x = band.axis == "x";
    let m = if axis_x { raw.h } else { raw.w };
    let scale = raw.scale;
    let g = gain_full(band);
    let gf32: Vec<f32> = g.iter().map(|&v| v as f32).collect();
    let yk: Vec<f64> = (0..rows).map(|i| i as f64 * m as f64 / rows as f64).collect();
    let half = m as f64 / (2.0 * rows as f64);
    let mut out = Vec::new();
    for &(ch, j, a) in offs {
        let mut col = vec![0.0f64; m];
        for r in 0..m {
            let pi = if axis_x { r * raw.w + j } else { j * raw.w + r };
            let idx = if raw.channels == 3 { pi * 3 + ch } else { pi };
            let v32 = (raw.val(idx) / scale) * gf32[j];
            let v = v32 as f64 / g[j];
            col[r] = 1.0 / v.max(1e-4);
        }
        let mut cen = Vec::with_capacity(rows);
        let mut med = Vec::with_capacity(rows);
        for &y0 in &yk {
            let lo = (y0 - half).floor().max(0.0) as usize;
            let hi_raw = (y0 + half).ceil().min(m as f64) as usize;
            let hi = hi_raw.max(lo + 1);
            cen.push(0.5 * (lo as f64 + hi as f64 - 1.0));
            med.push(median_slice(&col[lo..hi.min(m)]));
        }
        let vals = line_through(&yk, &cen, &med);
        let inv = vals.iter().map(|&v| round_n(v.max(0.0), 3)).collect();
        out.push(OffsetCol { c: ch, j, a, inv });
    }
    Ok(out)
}

// --- per-frame correction fit ---------------------------------------------

fn own_part(h: &[f64], ha: &[f64], hb: &[f64], ok: &[bool], ks: &[usize]) -> Vec<f64> {
    let n = h.len();
    let bands = |x: &[f64]| -> Vec<Vec<f64>> {
        let xz: Vec<f64> = (0..n).map(|i| if ok[i] { x[i] } else { f64::NAN }).collect();
        let mut sm: Vec<Vec<f64>> = vec![xz.clone()];
        for &k in &ks[..ks.len() - 1] {
            sm.push(nanbox(&xz, k));
        }
        let mut out = Vec::new();
        for i in 0..sm.len() - 1 {
            out.push((0..n).map(|j| sm[i][j] - sm[i + 1][j]).collect());
        }
        out.push(sm[sm.len() - 1].clone());
        out
    };
    let bh = bands(h);
    let ba = bands(ha);
    let bb = bands(hb);
    let mut out = vec![0.0f64; n];
    for (bi, part) in bh.iter().enumerate() {
        let pa = &ba[bi];
        let pb = &bb[bi];
        let mut okp: Vec<usize> = Vec::new();
        for j in 0..n {
            if ok[j] && part[j].is_finite() && pa[j].is_finite() && pb[j].is_finite() {
                okp.push(j);
            }
        }
        if okp.len() < 50 {
            continue;
        }
        let power = okp.iter().map(|&j| part[j] * part[j]).sum::<f64>() / okp.len() as f64;
        if !(power > 0.0) {
            continue;
        }
        let cov = okp.iter().map(|&j| pa[j] * pb[j]).sum::<f64>() / okp.len() as f64;
        let gain = (cov / power).clamp(0.0, 1.0);
        for j in 0..n {
            if ok[j] && part[j].is_finite() {
                out[j] += gain * part[j];
            }
        }
    }
    out
}

fn solve_small(mut g: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let k = b.len();
    for col in 0..k {
        let mut piv = col;
        for r in col + 1..k {
            if g[r][col].abs() > g[piv][col].abs() {
                piv = r;
            }
        }
        if g[piv][col].abs() < 1e-300 {
            return None;
        }
        g.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..k {
            let f = g[r][col] / g[col][col];
            for c in col..k {
                g[r][c] -= f * g[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0f64; k];
    for i in (0..k).rev() {
        let mut s = b[i];
        for c in i + 1..k {
            s -= g[i][c] * x[c];
        }
        x[i] = s / g[i][i];
    }
    Some(x)
}

fn fit_frame(
    f: &PFrame,
    ch: usize,
    raw: &[Vec<f64>],
    hp: &[Vec<f64>],
    grid: &Grid,
    rowsel: Option<&[bool]>,
) -> (Vec<f64>, Vec<f64>) {
    let n = f.n;
    let k = raw.len();
    let okc: Vec<bool> = (0..n).map(|j| raw.iter().all(|r| r[j].is_finite())).collect();
    let raw0: Vec<Vec<f64>> = raw.iter().map(|r| {
        (0..n).map(|j| if okc[j] { r[j] } else { 0.0 }).collect()
    }).collect();
    let lo = 2usize.max(py_round_i(grid.mix_lo as f64 * f.unit).max(2) as usize);
    let hi = odd_py(grid.mix_hi as f64 * f.unit);
    let mut w = vec![1.0f64 / k as f64; k];
    let zeros = vec![0.0f64; n];
    for _ in 0..2 {
        let mut pred0 = vec![0.0f64; n];
        for j in 0..n {
            let mut s = 0.0;
            for t in 0..k {
                s += w[t] * raw0[t][j];
            }
            pred0[j] = s;
        }
        let rn = f.r_bins * n;
        let mut y = vec![0.0f64; rn];
        for r in 0..f.r_bins {
            for c in 0..n {
                let idx = r * n + c;
                y[idx] = f.l[ch][idx] as f64 - pred0[c];
            }
        }
        let use_mask = runs_used(f, &y, rowsel, 3);
        let prof = profile_chan(f, ch, &zeros, rowsel, 3, Some(&use_mask));
        let m = prof.m;
        let mut rvecs: Vec<Vec<f64>> = Vec::with_capacity(k);
        for t in 0..k {
            let c_t: Vec<f64> = (0..n).map(|j| if okc[j] { raw[t][j] } else { f64::NAN }).collect();
            rvecs.push(resid_profile(f, &c_t, &use_mask));
        }
        let sup: Vec<bool> = (0..n).map(|j| {
            m[j].is_finite() && okc[j] && rvecs.iter().all(|r| r[j].is_finite())
        }).collect();
        let m_masked: Vec<f64> = (0..n).map(|j| if sup[j] { m[j] } else { f64::NAN }).collect();
        let pm = bandpass(&m_masked, lo, hi);
        let pc: Vec<Vec<f64>> = rvecs.iter().map(|r| {
            let masked: Vec<f64> = (0..n).map(|j| if sup[j] { r[j] } else { f64::NAN }).collect();
            bandpass(&masked, lo, hi)
        }).collect();
        let ok_idx: Vec<usize> = (0..n).filter(|&j| {
            pm[j].is_finite() && pc.iter().all(|p| p[j].is_finite())
        }).collect();
        if ok_idx.len() < 50 {
            return (vec![0.0; k], vec![0.0; n]);
        }
        let mut gg = vec![vec![0.0f64; k]; k];
        let mut rhs = vec![0.0f64; k];
        for t in 0..k {
            let mut s = 0.0f64;
            for &j in &ok_idx {
                s += pc[t][j] * pm[j];
            }
            rhs[t] = s;
            for u in t..k {
                let mut s2 = 0.0f64;
                for &j in &ok_idx {
                    s2 += pc[t][j] * pc[u][j];
                }
                gg[t][u] = s2;
                gg[u][t] = s2;
            }
        }
        let tr: f64 = (0..k).map(|i| gg[i][i]).sum();
        if !(tr > 0.0) {
            return (vec![0.0; k], vec![0.0; n]);
        }
        for i in 0..k {
            for j in 0..k {
                if i == j {
                    gg[i][j] += RIDGE * tr / k as f64;
                }
            }
        }
        match solve_small(gg, rhs) {
            Some(nw) => w = nw,
            None => return (vec![0.0; k], vec![0.0; n]),
        }
    }
    let mut pred = vec![0.0f64; n];
    for j in 0..n {
        let mut s = 0.0;
        for t in 0..k {
            s += w[t] * raw0[t][j];
        }
        pred[j] = s;
    }
    let prof = profile_chan(f, ch, &pred, rowsel, 3, None);
    let m = prof.m;
    let cnt = prof.cnt;
    let khp = odd_py(grid.hp as f64 * f.unit);
    let m_minus: Vec<f64> = (0..n).map(|j| m[j] - pred[j]).collect();
    let h = highpass(&m_minus, khp);
    let ok: Vec<bool> = (0..n).map(|j| h[j].is_finite() && cnt[j] >= 2 * MIN_BINS).collect();
    let mut own = vec![0.0f64; n];
    if ok.iter().filter(|&&b| b).count() > 50 {
        let sel: Vec<bool> = match rowsel {
            None => vec![true; f.r_bins],
            Some(rs) => rs.to_vec(),
        };
        let idx: Vec<usize> = (0..f.r_bins).filter(|&r| sel[r]).collect();
        let mut top = vec![false; f.r_bins];
        for &r in idx.iter().take(idx.len() / 2) {
            top[r] = true;
        }
        let ha_prof = profile_chan(f, ch, &pred, Some(&top), 3, None);
        let ha_m: Vec<f64> = (0..n).map(|j| ha_prof.m[j] - pred[j]).collect();
        let ha = highpass(&ha_m, khp);
        let bottom: Vec<bool> = (0..f.r_bins).map(|r| sel[r] && !top[r]).collect();
        let hb_prof = profile_chan(f, ch, &pred, Some(&bottom), 3, None);
        let hb_m: Vec<f64> = (0..n).map(|j| hb_prof.m[j] - pred[j]).collect();
        let hb = highpass(&hb_m, khp);
        let ks = vec![
            odd_py(n as f64 * OWN_BANDS.0),
            odd_py(n as f64 * OWN_BANDS.1),
            khp,
        ];
        own = own_part(&h, &ha, &hb, &ok, &ks);
        let e = py_round_i(n as f64 * EDGE_FRAC2).max(1) as i64;
        let eb = py_round_i(n as f64 * BORDER_FRAC).max(1) as i64;
        for j in 0..n {
            let t = ((j.min(n - 1 - j) as i64 - eb) as f64) / e as f64;
            own[j] *= t.clamp(0.0, 1.0);
        }
    }
    let mut e_out = vec![0.0f64; n];
    for j in 0..n {
        let mut s = 0.0;
        for t in 0..k {
            s += w[t] * hp[t][j];
        }
        e_out[j] = (s + own[j]).clamp(-MAX_CORR, MAX_CORR);
    }
    (w, e_out)
}

fn encode_corr(corr: &[Vec<f64>], n: usize) -> String {
    let mut bytes = Vec::with_capacity(3 * n * 4);
    for ch in 0..3 {
        for j in 0..n {
            let v = corr[ch][j] as f32;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    base64::engine::general_purpose::STANDARD.encode(&bytes)
}

// ---------------------------------------------------------------------------
// pattern analyse_roll
// ---------------------------------------------------------------------------

struct PatternAnalysis {
    out: HashMap<String, BandPattern>,
    corrected: usize,
    template_rms: Option<Vec<f64>>,
    offsets: Vec<Value>,
    skipped: HashMap<String, String>,
    note: Option<String>,
}

fn analyse_pattern(
    per_stem: &HashMap<String, Vec<Band>>,
    sources: &HashMap<String, String>,
    order: &[String],
    cache: &RawCache,
    prog: &BandProgress,
) -> PatternAnalysis {
    let mut info_skipped: HashMap<String, String> = HashMap::new();
    let mut note: Option<String> = None;
    let mut stems: Vec<String> = per_stem.iter()
        .filter(|(s, b)| !b.is_empty() && sources.contains_key(*s))
        .map(|(s, _)| s.clone())
        .collect();
    stems.sort();
    if stems.len() < MIN_FRAMES {
        note = Some(format!("{} frame(s) with a main stripe: too few", stems.len()));
        return PatternAnalysis {
            out: HashMap::new(),
            corrected: 0,
            template_rms: None,
            offsets: Vec::new(),
            skipped: info_skipped,
            note,
        };
    }
    let order: Vec<String> = {
        let ord = if order.is_empty() {
            let mut s: Vec<String> = per_stem.keys().cloned().collect();
            s.sort();
            s
        } else {
            order.to_vec()
        };
        ord.into_iter().filter(|s| stems.contains(s)).collect()
    };
    let mut ref_ns: Vec<f64> = stems.iter().map(|s| per_stem[s][0].n as f64).collect();
    let ref_n = median_f64(&mut ref_ns);
    // load + prepare in parallel over order. Process the frames already in the
    // raw cache FIRST (when the cache couldn't hold the whole roll): the first
    // misses then evict only already-done entries, so the partial cache still
    // saves its full capacity of rereads.
    let t_load = Instant::now();
    let mut proc_idx: Vec<usize> = (0..order.len()).collect();
    proc_idx.sort_by_key(|&i| !cache.contains(&order[i]));
    let mut loaded_by_idx: Vec<Option<(Option<PFrame>, Option<String>, f64)>> =
        (0..order.len()).map(|_| None).collect();
    let results: Vec<(usize, (Option<PFrame>, Option<String>, f64))> = proc_idx.par_iter().map(|&i| {
        let stem = &order[i];
        let band = &per_stem[stem][0];
        let out = (|| -> (Option<PFrame>, Option<String>, f64) {
            // hold the slot through prepare_frame: bounds the per-thread
            // temporary buffers (a couple of frames at a time)
            let _slot = acquire_raw_read_slot();
            let raw = if let Some(r) = cache.get(stem) {
                r
            } else {
                match read_raw(Path::new(&sources[stem])) {
                    Ok(r) => {
                        let a = Arc::new(r);
                        cache.insert(stem, a.clone());
                        a
                    }
                    Err(e) => return (None, Some(format!("{}: {}", stem, e)), 0.0),
                }
            };
            let unit = unit_for(band.n, ref_n);
            let t0 = Instant::now();
            let res = match prepare_frame(stem, &raw, band, unit) {
                Ok(f) => (Some(f), None),
                Err(e) => (None, Some(format!("{}: {}", stem, e))),
            };
            (res.0, res.1, t0.elapsed().as_secs_f64())
        })();
        prog.tick(PROG_PAT_PREP);
        (i, out)
    }).collect();
    for (i, out) in results {
        loaded_by_idx[i] = Some(out);
    }
    let mut loaded: Vec<(Option<PFrame>, Option<String>, f64)> = loaded_by_idx
        .into_iter()
        .map(|o| o.unwrap_or((None, None, 0.0)))
        .collect();
    if prof_on() {
        let sum: f64 = loaded.iter().map(|x| x.2).sum();
        let mx = loaded.iter().map(|x| x.2).fold(0.0f64, f64::max);
        println!("PROFILE|banding_pattern_prepare_cpu|{:.3}s max {:.3}s", sum, mx);
    }
    let mut frames: Vec<PFrame> = Vec::new();
    for (i, stem) in order.iter().enumerate() {
        if loaded[i].0.is_none() {
            info_skipped.insert(stem.clone(), loaded[i].1.clone().unwrap_or_default());
        }
    }
    for (f, _err, _) in loaded.drain(..) {
        if let Some(fr) = f {
            frames.push(fr);
        }
    }
    if frames.iter().filter(|f| f.unit == 1.0).count() < MIN_FRAMES {
        note = Some("too few frames at the roll's resolution".to_string());
        return PatternAnalysis {
            out: HashMap::new(),
            corrected: 0,
            template_rms: None,
            offsets: Vec::new(),
            skipped: info_skipped,
            note,
        };
    }
    bmark!("banding_pattern_load_prepare", t_load);
    let t_align = Instant::now();
    align_frames(&mut frames);
    let mut grid = Grid::new(&frames);
    grid.update_gi(&mut frames);
    bmark!("banding_pattern_align", t_align);
    prog.tick(PROG_PAT_ALIGN * frames.len() as u64);
    let t_reg = Instant::now();
    let mut green: Option<(Vec<f64>, HashMap<String, Vec<f32>>)> = None;
    for _round in 0..REG_ROUNDS {
        let (t, profs) = roll_template(&frames, 1, &grid, ITERS);
        let moved = register_frames(&mut frames, &t, &profs, &grid);
        if moved.is_empty() {
            green = Some((t, profs));
            break;
        }
        grid = Grid::new(&frames);
        grid.update_gi(&mut frames);
    }
    bmark!("banding_pattern_register", t_reg);
    prog.tick(PROG_PAT_REG * frames.len() as u64);
    let t_off = Instant::now();
    let (offs, found) = find_offsets(&frames, &grid, &order);
    bmark!("banding_pattern_offsets", t_off);
    prog.tick(PROG_PAT_OFF * frames.len() as u64);
    for f in frames.iter_mut() {
        if let Some(o) = offs.get(&f.stem) {
            if !o.is_empty() {
                remove_offsets(f, o);
            }
        }
    }
    let offsets_json: Vec<Value> = found.iter().map(|o| json!({
        "ch": o.ch,
        "s": o.s,
        "a": o.a,
        "z": o.z,
        "frames": o.frames,
    })).collect();
    // offset rows: re-read source for frames with offsets
    let t_reread = Instant::now();
    let mut rows_out: HashMap<String, Vec<OffsetCol>> = HashMap::new();
    let mut todo: Vec<usize> = (0..frames.len()).filter(|&i| offs.get(&frames[i].stem).map(|v| !v.is_empty()).unwrap_or(false)).collect();
    // cached frames first: with a partial cache this hits its capacity again
    todo.sort_by_key(|&i| !cache.contains(&frames[i].stem));
    let reread: Vec<(String, Result<Vec<OffsetCol>, String>)> = todo.par_iter().map(|&i| {
        let f = &frames[i];
        let os = &offs[&f.stem];
        let _slot = acquire_raw_read_slot();
        let raw = match cache.get(&f.stem) {
            Some(r) => r,
            None => match read_raw(Path::new(&sources[&f.stem])) {
                Ok(r) => Arc::new(r),
                Err(e) => return (f.stem.clone(), Err(format!("offset rows: {}", e))),
            },
        };
        match offset_rows(&raw, &f.band, os, OFF_ROWS) {
            Ok(v) => (f.stem.clone(), Ok(v)),
            Err(e) => (f.stem.clone(), Err(format!("offset rows: {}", e))),
        }
    }).collect();
    for (stem, r) in reread {
        match r {
            Ok(v) => { rows_out.insert(stem, v); }
            Err(e) => { info_skipped.insert(stem, e); }
        }
    }
    bmark!("banding_pattern_reread_offsets", t_reread);
    let t_fit = Instant::now();
    let mut corr: Vec<[Vec<f64>; 3]> = frames.iter().map(|f| [vec![0.0; f.n], vec![0.0; f.n], vec![0.0; f.n]]).collect();
    let mut mix: Vec<Vec<Vec<f64>>> = vec![Vec::new(); frames.len()];
    let mut roll_rms: Vec<f64> = Vec::new();
    let mut rank: HashMap<String, usize> = HashMap::new();
    for (i, s) in order.iter().enumerate() {
        rank.insert(s.clone(), i);
    }
    for ch in 0..3 {
        let (t_roll, profs) = if ch == 1 && green.is_some() {
            green.clone().unwrap()
        } else {
            roll_template(&frames, ch, &grid, ITERS)
        };
        let t_hp = grid.band(&t_roll);
        // template rms
        let bp = bandpass(&t_hp, grid.mix_lo, grid.mix_hi);
        let mut sumsq = 0.0f64;
        let mut cnt = 0usize;
        for c in 0..grid.size {
            if t_roll[c].is_finite() {
                sumsq += bp[c] * bp[c];
                cnt += 1;
            }
        }
        roll_rms.push(if cnt == 0 { f64::NAN } else { (sumsq / cnt as f64).sqrt() * 100.0 });
        // fit_frame per frame in parallel (collect preserves frame order)
        let fitres: Vec<(Vec<f64>, Vec<f64>)> = frames.par_iter().map(|f| {
            let tn = near_template(&profs, &order, &rank, &f.stem, grid.size);
            let raw = vec![grid.at(f, &tn), grid.at(f, &t_roll)];
            let tn_band = grid.band(&tn);
            let hp = vec![grid.at(f, &tn_band), grid.at(f, &t_hp)];
            let out = fit_frame(f, ch, &raw, &hp, &grid, None);
            prog.tick(PROG_PAT_FIT);
            out
        }).collect();
        for (i, (w, e)) in fitres.into_iter().enumerate() {
            corr[i][ch] = e;
            mix[i].push(w.iter().map(|&v| round_n(v, 4)).collect());
        }
    }
    bmark!("banding_pattern_fit", t_fit);
    let mut out = HashMap::new();
    for (i, f) in frames.iter().enumerate() {
        let c = &corr[i];
        let rms: Vec<f64> = (0..3).map(|k| {
            let mut s = 0.0f64;
            for &v in &c[k] {
                s += v * v;
            }
            (s / f.n as f64).sqrt()
        }).collect();
        let max_rms = rms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ofs = rows_out.get(&f.stem).cloned().unwrap_or_default();
        if max_rms < MIN_RMS && ofs.is_empty() {
            info_skipped.entry(f.stem.clone()).or_insert_with(|| "pattern below MIN_RMS".to_string());
            continue;
        }
        let use_corr: Vec<Vec<f64>> = if max_rms < MIN_RMS {
            vec![vec![0.0; f.n], vec![0.0; f.n], vec![0.0; f.n]]
        } else {
            c.to_vec()
        };
        let pat = BandPattern {
            version: VERSION,
            n: f.n,
            corr: encode_corr(&use_corr, f.n),
            rms: rms.iter().map(|&v| round_n(v * 100.0, 4)).collect(),
            mix: mix[i].clone(),
            unit: f.unit,
            strength: 1.0,
            offsets: ofs,
        };
        out.insert(f.stem.clone(), pat);
    }
    let corrected = out.len();
    let template_rms: Vec<f64> = roll_rms.iter().map(|&v| round_n(v, 4)).collect();
    PatternAnalysis {
        out,
        corrected,
        template_rms: Some(template_rms),
        offsets: offsets_json,
        skipped: info_skipped,
        note,
    }
}

// ---------------------------------------------------------------------------
// public entry: auto_negadoctor.scanner_banding equivalent
// ---------------------------------------------------------------------------

pub struct ScannerBandingResult {
    /// stem -> bands (with pattern on the first, export_mirrored/rows_mirrored set)
    pub per_stem: HashMap<String, Vec<Band>>,
    /// the `banding_roll` summary written to sessions
    pub summary: Value,
}


pub fn scanner_banding(
    profiles: &[(String, Option<FrameProfile>)],
    stem_to_src: &HashMap<String, String>,
    dirs: &[PathBuf],
    progress: Option<&BandProgress>,
) -> Option<ScannerBandingResult> {
    let dummy = BandProgress::new(None, 0);
    let prog = progress.unwrap_or(&dummy);
    if !profiles.iter().any(|(_, p)| p.is_some()) {
        return None;
    }
    let mut sources: HashMap<String, String> = HashMap::new();
    let mut missing: HashMap<String, String> = HashMap::new();
    for (stem, _p) in profiles {
        match stem_to_src.get(stem) {
            Some(p) if Path::new(p).is_file() => {
                sources.insert(stem.clone(), p.clone());
            }
            Some(p) => {
                missing.insert(stem.clone(), format!("scanner file not found: {}", p));
            }
            None => {
                missing.insert(stem.clone(), "no scanner file (source_paths.txt)".to_string());
            }
        }
    }
    let cache = RawCache::new();
    let t = Instant::now();
    let mut main = analyse_main(profiles, &sources, false, &cache, prog);
    bmark!("banding_main", t);
    let mut pat_info = PatternAnalysis {
        out: HashMap::new(),
        corrected: 0,
        template_rms: None,
        offsets: Vec::new(),
        skipped: HashMap::new(),
        note: Some("no main stripe".to_string()),
    };
    if !main.per_stem.is_empty() {
        let mut order: Vec<String> = profiles.iter().map(|(s, _)| s.clone()).collect();
        order.sort();
        let t = Instant::now();
        pat_info = analyse_pattern(&main.per_stem, &sources, &order, &cache, prog);
        bmark!("banding_pattern", t);
        for (stem, p) in &pat_info.out {
            if let Some(bl) = main.per_stem.get_mut(stem) {
                if let Some(b0) = bl.get_mut(0) {
                    b0.pattern = Some(p.clone());
                }
            }
        }
    }
    // orientation state
    let state_file = orientation::find_state_file(dirs, 2);
    let states = match state_file {
        Some(p) => orientation::load_states(&p, stem_to_src),
        None => HashMap::new(),
    };
    // set export_mirrored / rows_mirrored on every band
    for (stem, bands) in main.per_stem.iter_mut() {
        let base_code = states.get(stem).and_then(|st| st.base_code);
        let prof = profiles.iter().find(|(s, _)| s == stem).and_then(|(_, p)| p.as_ref());
        let peaks: &[(f64, f64)] = match prof {
            Some(p) => &p.peaks,
            None => &[],
        };
        for b in bands.iter_mut() {
            let near = peaks.iter().find(|(u, _)| {
                (fold_u(*u) - b.fold.unwrap_or(0.0)).abs() <= CONSENSUS_TOL_FRAC
            }).map(|(u, _)| *u);
            let code_ok = base_code.filter(|&c| c >= 0);
            b.export_mirrored = match code_ok {
                Some(code) => {
                    let bit = if b.axis == "x" { 2 } else { 1 };
                    code & bit != 0
                }
                None => match near {
                    Some(u) => {
                        let ub = b.pos / b.n as f64;
                        (u - (1.0 - ub)).abs() < (u - ub).abs()
                    }
                    None => false,
                },
            };
            b.rows_mirrored = match code_ok {
                Some(code) => {
                    let bit = if b.axis == "x" { 1 } else { 2 };
                    code & bit != 0
                }
                None => false,
            };
        }
    }
    // summary
    let bands_json: Vec<Value> = main.info_bands.iter().map(|b| {
        let mut m = Map::new();
        m.insert("fold".into(), json!(b.fold));
        m.insert("sign".into(), json!(b.sign));
        m.insert("support".into(), json!(b.support));
        m.insert("template_peak".into(), json!(b.template_peak));
        m.insert("reference_px".into(), json!(b.reference_px));
        if let Some(nt) = b.note.as_ref() {
            m.insert("note".into(), json!(nt));
        }
        Value::Object(m)
    }).collect();
    let mut skipped = main.skipped.clone();
    if !main.info_bands.is_empty() {
        for (s, why) in &missing {
            if skipped.contains_key(s) {
                skipped.insert(s.clone(), why.clone());
            }
        }
    }
    let mut skipped_json = Map::new();
    let mut skv: Vec<(&String, &String)> = skipped.iter().collect();
    skv.sort_by(|a, b| a.0.cmp(b.0));
    for (s, why) in skv {
        skipped_json.insert(s.clone(), json!(why));
    }
    let mut pat_json = Map::new();
    pat_json.insert("corrected".into(), json!(pat_info.corrected));
    pat_json.insert(
        "template_rms".into(),
        match pat_info.template_rms.as_ref() {
            Some(v) => json!(v),
            None => Value::Null,
        },
    );
    pat_json.insert("offsets".into(), json!(pat_info.offsets));
    let mut pat_skipped = Map::new();
    let mut psk: Vec<(&String, &String)> = pat_info.skipped.iter().collect();
    psk.sort_by(|a, b| a.0.cmp(b.0));
    for (s, why) in psk {
        pat_skipped.insert(s.clone(), json!(why));
    }
    pat_json.insert("skipped".into(), Value::Object(pat_skipped));
    if let Some(nt) = pat_info.note.as_ref() {
        pat_json.insert("note".into(), json!(nt));
    }
    let mut summary = Map::new();
    summary.insert("bands".into(), Value::Array(bands_json));
    summary.insert("version".into(), json!(VERSION));
    summary.insert("frames".into(), json!(main.frames_n));
    summary.insert("corrected".into(), json!(main.corrected));
    summary.insert("healed".into(), json!(main.healed));
    summary.insert("skipped".into(), Value::Object(skipped_json));
    summary.insert("pattern".into(), Value::Object(pat_json));
    let _ = &main.consensus_json;
    cache.report();
    Some(ScannerBandingResult {
        per_stem: main.per_stem,
        summary: Value::Object(summary),
    })
}
