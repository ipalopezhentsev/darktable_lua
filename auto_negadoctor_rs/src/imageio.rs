//! Negative loading: TIFF/PNG decode, embedded-ICC colour management to linear
//! Rec2020, vignette and scanner-banding correction.  Port of
//! `auto_negadoctor.load_frame` and its ICC helpers.

use crate::banding::{self, Band};
use crate::params;
use anyhow::{anyhow, Result};
use std::path::Path;

pub static IMAGE_PROF_NS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

#[inline]
fn img_prof_add(slot: usize, t: std::time::Instant) {
    IMAGE_PROF_NS[slot].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

pub struct LoadedFrame {
    pub width: usize,
    pub height: usize,
    /// Linear Rec2020 working-space negative, RGB f32.
    pub lin: Vec<f32>,
    /// True for an integer TIFF export (pipeline clamped at 1.0; Python's
    /// `source_16bit_tiff`).
    pub source_16bit_tiff: bool,
    /// Pre-flag clipped pixels of an 8/16-bit input (stored-encoding any
    /// channel >= CLIP_SRGB_THR); None for float exports.
    pub clip_mask: Option<Vec<bool>>,
}

fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}
fn be_i32(b: &[u8]) -> i32 {
    i32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn read_file_at(f: &mut std::fs::File, off: u64, len: usize) -> Option<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    if len > 64 * 1024 * 1024 {
        return None;
    }
    f.seek(SeekFrom::Start(off)).ok()?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf).ok()?;
    Some(buf)
}

/// Read just the TIFF header + IFD and the embedded ICC profile tag (the
/// header/IFD live near the start of the file, the ICC block is small) instead
/// of slurping the whole export just to find the profile.
pub fn read_icc_from_tiff(path: &Path) -> Option<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let head = read_file_at(&mut f, 0, 8)?;
    let le = match &head[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |b: &[u8]| -> u16 {
        if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) }
    };
    let u32_at = |b: &[u8]| -> u32 {
        if le { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) }
        else { u32::from_be_bytes([b[0], b[1], b[2], b[3]]) }
    };
    let mut ifd = u32_at(&head[4..8]) as u64;
    let mut guard = 0;
    while ifd != 0 && guard < 8 {
        guard += 1;
        f.seek(SeekFrom::Start(ifd)).ok()?;
        let mut nb = [0u8; 2];
        f.read_exact(&mut nb).ok()?;
        let n = u16_at(&nb) as usize;
        let entries = read_file_at(&mut f, ifd + 2, n.checked_mul(12)?)?;
        for i in 0..n {
            let e = &entries[i * 12..(i + 1) * 12];
            let tag = u16_at(&e[0..2]);
            if tag == 34675 {
                let cnt = u32_at(&e[4..8]) as usize;
                if cnt <= 4 {
                    return Some(e[8..8 + cnt].to_vec());
                }
                let off = u32_at(&e[8..12]) as u64;
                return read_file_at(&mut f, off, cnt);
            }
        }
        let next = read_file_at(&mut f, ifd + 2 + (n as u64) * 12, 4)?;
        ifd = u32_at(&next) as u64;
    }
    None
}

fn icc_tag_table(icc: &[u8]) -> Option<std::collections::HashMap<String, Vec<u8>>> {
    if icc.len() < 132 { return None; }
    let n = be_u32(&icc[128..132]) as usize;
    let mut tags = std::collections::HashMap::new();
    for i in 0..n {
        let o = 132 + i * 12;
        if o + 12 > icc.len() { break; }
        let sig = String::from_utf8_lossy(&icc[o..o + 4]).to_string();
        let a = be_u32(&icc[o + 4..o + 8]) as usize;
        let sz = be_u32(&icc[o + 8..o + 12]) as usize;
        if a <= icc.len() && a + sz <= icc.len() {
            tags.insert(sig, icc[a..a + sz].to_vec());
        }
    }
    Some(tags)
}

fn icc_xyz(d: &[u8]) -> [f64; 3] {
    if d.len() < 20 { return [0.0; 3]; }
    let mut out = [0.0; 3];
    for i in 0..3 {
        out[i] = be_i32(&d[8 + i * 4..12 + i * 4]) as f64 / 65536.0;
    }
    out
}

fn icc_mat3(d: &[u8]) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..9 {
        if 8 + i * 4 + 4 <= d.len() {
            let v = be_i32(&d[8 + i * 4..12 + i * 4]) as f64 / 65536.0;
            m[i / 3][i % 3] = v;
        }
    }
    m
}

fn icc_trc_is_linear(d: &[u8]) -> bool {
    if d.len() < 8 { return false; }
    match &d[0..4] {
        b"curv" => {
            if d.len() < 12 { return false; }
            let cnt = be_u32(&d[8..12]) as usize;
            if cnt == 0 { return true; }
            if cnt == 1 {
                if d.len() < 14 { return false; }
                let v = u16::from_be_bytes([d[12], d[13]]) as f64 / 256.0;
                return (v - 1.0).abs() < 1e-3;
            }
            let mut max_dev = 0.0f64;
            for i in 0..cnt {
                let p = 12 + i * 2;
                if p + 2 > d.len() { break; }
                let v = u16::from_be_bytes([d[p], d[p + 1]]) as f64;
                let target = i as f64 * 65535.0 / (cnt - 1).max(1) as f64;
                max_dev = max_dev.max((v - target).abs());
            }
            max_dev < 64.0
        }
        b"para" => {
            if d.len() < 16 { return false; }
            let ftype = u16::from_be_bytes([d[8], d[9]]);
            let g = be_i32(&d[12..16]) as f64 / 65536.0;
            ftype == 0 && (g - 1.0).abs() < 1e-3
        }
        _ => false,
    }
}

const SRGB_LUT_N: usize = 32768;

fn srgb_lut() -> &'static [f64] {
    static LUT: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = Vec::with_capacity(SRGB_LUT_N + 1);
        for i in 0..=SRGB_LUT_N {
            let t = i as f64 / SRGB_LUT_N as f64;
            v.push(if t <= 0.04045 { t / 12.92 } else { ((t + 0.055) / 1.055).powf(2.4) });
        }
        v
    })
    .as_slice()
}

/// Fast sRGB EOTF for encoded [0,1] export values using a precomputed dense
/// table with linear interpolation (error < 1e-10, far below f32 output
/// rounding), avoiding a pow() call per channel per pixel.
#[inline]
fn srgb_eotf_lut(x: f64, lut: &[f64]) -> f64 {
    let a = x.abs();
    let s = if a <= 0.04045 {
        a / 12.92
    } else if a <= 1.0 {
        let t = a * SRGB_LUT_N as f64;
        let idx = (t as usize).min(SRGB_LUT_N - 1);
        let frac = t - idx as f64;
        let v0 = lut[idx];
        v0 + (lut[idx + 1] - v0) * frac
    } else {
        ((a + 0.055) / 1.055).powf(2.4)
    };
    if x < 0.0 { -s } else { s }
}

fn mat3_mul_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn invert3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let a = m[0][0]; let b = m[0][1]; let c = m[0][2];
    let d = m[1][0]; let e = m[1][1]; let f = m[1][2];
    let g = m[2][0]; let h = m[2][1]; let i = m[2][2];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < 1e-15 { return None; }
    Some([
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ])
}

/// Encoded export RGB -> linear Rec2020 D65 via the embedded matrix ICC.
pub fn lin_rec2020_from_export(rgb: &[f32], icc: &[u8]) -> Vec<f32> {
    let Some(t) = icc_tag_table(icc) else { return rgb.to_vec(); };
    let (Some(rtrc), Some(gtrc), Some(btrc), Some(rxyz), Some(gxyz), Some(bxyz)) = (
        t.get("rTRC"), t.get("gTRC"), t.get("bTRC"),
        t.get("rXYZ"), t.get("gXYZ"), t.get("bXYZ")) else {
        return rgb.to_vec();
    };
    let lr = icc_trc_is_linear(rtrc);
    let lg = icc_trc_is_linear(gtrc);
    let lb = icc_trc_is_linear(btrc);
    let r = icc_xyz(rxyz);
    let g = icc_xyz(gxyz);
    let b = icc_xyz(bxyz);
    // np.column_stack([rXYZ, gXYZ, bXYZ]) -> rows are xyz components, cols are dev channels
    let m_dev = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    let chad = t.get("chad").map(|d| icc_mat3(d)).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let Some(chad_inv) = invert3(&chad) else { return rgb.to_vec(); };
    // combine the three 3x3 matrices once (device -> XYZ D50 -> D65 -> Rec2020)
    let m_d65 = mat3_mul(&chad_inv, &m_dev);
    let m = mat3_mul(&params::M_XYZ_TO_REC2020, &m_d65);
    let all_linear = lr && lg && lb;
    let lut = if all_linear { None } else { Some(srgb_lut()) };
    let mut out = Vec::with_capacity(rgb.len());
    for px in rgb.chunks_exact(3) {
        let lin = if all_linear {
            [px[0] as f64, px[1] as f64, px[2] as f64]
        } else {
            let l = lut.unwrap();
            [
                if lr { px[0] as f64 } else { srgb_eotf_lut(px[0] as f64, l) },
                if lg { px[1] as f64 } else { srgb_eotf_lut(px[1] as f64, l) },
                if lb { px[2] as f64 } else { srgb_eotf_lut(px[2] as f64, l) },
            ]
        };
        let rec = mat3_mul_vec(&m, lin);
        out.push(rec[0] as f32);
        out.push(rec[1] as f32);
        out.push(rec[2] as f32);
    }
    out
}

fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn rgb_from_decoded(
    res: tiff::decoder::DecodingResult,
    color: tiff::ColorType,
) -> Result<(Vec<f32>, bool)> {
    use tiff::decoder::DecodingResult as DR;
    let channels: usize = match color {
        tiff::ColorType::RGB(_) => 3,
        tiff::ColorType::RGBA(_) => 4,
        tiff::ColorType::Gray(_) => 1,
        tiff::ColorType::GrayA(_) => 2,
        _ => return Err(anyhow!("unsupported TIFF colour type {:?}", color)),
    };
    let is_float = matches!(res, DR::F32(_) | DR::F64(_) | DR::F16(_));
    let vals: Vec<f32> = match res {
        DR::U8(v) => v.into_iter().map(|x| x as f32 / 255.0).collect(),
        DR::U16(v) => v.into_iter().map(|x| x as f32 / 65535.0).collect(),
        DR::U32(v) => v.into_iter().map(|x| x as f32 / 4294967295.0).collect(),
        DR::F32(v) => v,
        DR::F64(v) => v.into_iter().map(|x| x as f32).collect(),
        DR::F16(v) => v.into_iter().map(|x| x.to_f32()).collect(),
        DR::I8(v) => v.into_iter().map(|x| (x as f32) / 127.0).collect(),
        DR::I16(v) => v.into_iter().map(|x| (x as f32) / 32767.0).collect(),
        DR::I32(v) => v.into_iter().map(|x| x as f32).collect(),
        DR::U64(_) => return Err(anyhow!("unsupported U64 TIFF")),
        DR::I64(v) => v.into_iter().map(|x| x as f32).collect(),
    };
    if channels == 3 {
        return Ok((vals, is_float));
    }
    let mut out = Vec::with_capacity((vals.len() / channels) * 3);
    for px in vals.chunks_exact(channels) {
        if channels == 1 || channels == 2 {
            out.push(px[0]); out.push(px[0]); out.push(px[0]);
        } else if channels == 4 {
            out.push(px[0]); out.push(px[1]); out.push(px[2]);
        }
    }
    Ok((out, is_float))
}

/// Multiply a linear RGB frame in place by a precomputed vignette field.
pub fn apply_vignette_field(lin: &mut [f32], width: usize, height: usize, field: &[f32]) {
    for i in 0..width * height {
        let m = field[i];
        lin[i * 3] *= m;
        lin[i * 3 + 1] *= m;
        lin[i * 3 + 2] *= m;
    }
}

/// Multiply a linear RGB frame in place by the lens vignette field.
pub fn apply_vignette(lin: &mut [f32], width: usize, height: usize, v: &params::Vignette) {
    if v.strength > 0.0 {
        let field = params::vignette_field(height, width, v);
        apply_vignette_field(lin, width, height, &field);
    }
}

// ---------------------------------------------------------------------------
// Fast TIFF path: darktable's 32-bit float RGB exports are little-endian TIFFs
// with one deflate+predictor-3 strip per row.  The tiff crate re-initializes a
// zlib decoder and allocates/copies buffers for every one of the thousands of
// row strips; here we read the file once and reuse one Decompress + scratch
// buffer, falling back to the tiff crate for anything outside this layout.
// ---------------------------------------------------------------------------

fn tiff_tag_values(data: &[u8], le: bool, typ: u16, cnt: usize, entry: &[u8]) -> Option<Vec<u64>> {
    let size = match typ {
        3 => 2usize,
        4 => 4usize,
        _ => return None,
    };
    let total = size.checked_mul(cnt)?;
    let src: &[u8] = if total <= 4 {
        entry.get(8..8 + total)?
    } else {
        let off = if le {
            u32::from_le_bytes(entry[8..12].try_into().ok()?) as usize
        } else {
            u32::from_be_bytes(entry[8..12].try_into().ok()?) as usize
        };
        data.get(off..off.checked_add(total)?)?
    };
    let mut out = Vec::with_capacity(cnt);
    for i in 0..cnt {
        let b = &src[i * size..(i + 1) * size];
        let v = if size == 2 {
            if le { u16::from_le_bytes([b[0], b[1]]) as u64 } else { u16::from_be_bytes([b[0], b[1]]) as u64 }
        } else if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as u64
        };
        out.push(v);
    }
    Some(out)
}

fn fast_read_float_tiff(path: &Path) -> Option<(usize, usize, Vec<f32>, Option<Vec<u8>>)> {
    use flate2::{Decompress, FlushDecompress, Status};
    let data = std::fs::read(path).ok()?;
    if data.len() < 8 || &data[0..2] != b"II" {
        return None;
    }
    if u16::from_le_bytes([data[2], data[3]]) != 42 {
        return None;
    }
    let le = true;
    let u16_at = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    let u32_at = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let mut ifd = u32_at(&data[4..8]) as usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut compression = 0u64;
    let mut photometric = 0u64;
    let mut spp = 0u64;
    let mut rows_per_strip = 0u64;
    let mut planar = 1u64;
    let mut predictor = 1u64;
    let mut bps_ok = false;
    let mut sfmt_ok = false;
    let mut strip_offsets: Option<Vec<u64>> = None;
    let mut strip_counts: Option<Vec<u64>> = None;
    let mut icc: Option<Vec<u8>> = None;
    let mut has_tiles = false;
    let mut guard = 0;
    while ifd != 0 && ifd + 2 <= data.len() && guard < 8 {
        guard += 1;
        let n = u16_at(&data[ifd..ifd + 2]) as usize;
        let entries = data.get(ifd + 2..ifd + 2 + n * 12)?;
        for i in 0..n {
            let e = &entries[i * 12..(i + 1) * 12];
            let tag = u16_at(&e[0..2]);
            let typ = u16_at(&e[2..4]);
            let cnt = u32_at(&e[4..8]) as usize;
            match tag {
                256 => width = tiff_tag_values(&data, le, typ, cnt, e).and_then(|v| v.first().copied()).unwrap_or(0) as usize,
                257 => height = tiff_tag_values(&data, le, typ, cnt, e).and_then(|v| v.first().copied()).unwrap_or(0) as usize,
                258 => {
                    let v = tiff_tag_values(&data, le, typ, cnt, e)?;
                    bps_ok = v.len() == 3 && v.iter().all(|&x| x == 32);
                }
                259 => compression = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied().unwrap_or(0),
                262 => photometric = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied().unwrap_or(0),
                273 => strip_offsets = Some(tiff_tag_values(&data, le, typ, cnt, e)?),
                277 => spp = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied().unwrap_or(0),
                278 => rows_per_strip = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied().unwrap_or(0),
                279 => strip_counts = Some(tiff_tag_values(&data, le, typ, cnt, e)?),
                284 => planar = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied().unwrap_or(1),
                317 => predictor = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied().unwrap_or(1),
                322 | 323 | 324 | 325 => has_tiles = true,
                339 => {
                    let v = tiff_tag_values(&data, le, typ, cnt, e)?;
                    sfmt_ok = v.len() == 3 && v.iter().all(|&x| x == 3);
                }
                34675 => {
                    let size = cnt;
                    let src: &[u8] = if size <= 4 {
                        e.get(8..8 + size)?
                    } else {
                        let off = u32_at(&e[8..12]) as usize;
                        data.get(off..off.checked_add(size)?)?
                    };
                    icc = Some(src.to_vec());
                }
                _ => {}
            }
        }
        let next = ifd + 2 + n * 12;
        if next + 4 > data.len() {
            break;
        }
        ifd = u32_at(&data[next..next + 4]) as usize;
    }
    if has_tiles
        || width == 0
        || height == 0
        || compression != 8
        || photometric != 2
        || spp != 3
        || planar != 1
        || predictor != 3
        || !bps_ok
        || !sfmt_ok
    {
        return None;
    }
    let offsets = strip_offsets?;
    let counts = strip_counts?;
    let rps = if rows_per_strip == 0 || rows_per_strip > height as u64 {
        height as u64
    } else {
        rows_per_strip
    } as usize;
    let n_strips = (height + rps - 1) / rps;
    if offsets.len() < n_strips || counts.len() < n_strips {
        return None;
    }
    let row_vals = width.checked_mul(3)?;
    let row_bytes = row_vals.checked_mul(4)?;
    let strip_max_bytes = rows_min(rps, height).checked_mul(row_bytes)?;
    let mut out = vec![0.0f32; width.checked_mul(height)?.checked_mul(3)?];
    let mut scratch = vec![0u8; strip_max_bytes];
    let mut dec = Decompress::new(true);
    for s in 0..n_strips {
        let y0 = s * rps;
        let rows = rows_min(rps, height - y0);
        let expected = rows * row_bytes;
        let off = offsets[s] as usize;
        let len = counts[s] as usize;
        let comp = data.get(off..off.checked_add(len)?)?;
        scratch.resize(expected, 0);
        dec.reset(true);
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        loop {
            let prev_in = in_pos;
            let prev_out = out_pos;
            let status = dec
                .decompress(&comp[in_pos..], &mut scratch[out_pos..expected], FlushDecompress::Finish)
                .ok()?;
            in_pos = dec.total_in() as usize;
            out_pos = dec.total_out() as usize;
            match status {
                Status::StreamEnd => break,
                Status::Ok | Status::BufError => {
                    if in_pos >= comp.len() && out_pos >= expected {
                        let st2 = dec.decompress(&[], &mut [], FlushDecompress::Finish).ok()?;
                        if st2 == Status::StreamEnd {
                            break;
                        }
                        return None;
                    }
                    if in_pos == prev_in && out_pos == prev_out {
                        return None;
                    }
                }
            }
        }
        if out_pos != expected {
            return None;
        }
        for r in 0..rows {
            let row = &mut scratch[r * row_bytes..(r + 1) * row_bytes];
            // floating-point predictor: byte-plane prefix sum with lag 3
            for res in 0..3 {
                let mut acc = 0u8;
                let mut i = res;
                while i < row_bytes {
                    acc = acc.wrapping_add(row[i]);
                    row[i] = acc;
                    i += 3;
                }
            }
            let q = row_vals;
            let out_base = (y0 + r) * row_vals;
            for i in 0..q {
                let word = u32::from_be_bytes([row[i], row[q + i], row[2 * q + i], row[3 * q + i]]);
                out[out_base + i] = f32::from_bits(word);
            }
        }
    }
    Some((width, height, out, icc))
}

#[inline]
fn rows_min(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

/// Fast path for film-scanner TIFFs: 16-bit RGB LZW (compression 5) with
/// optional horizontal predictor (2), one or more row strips, no tiles.
/// Reads the file once and decodes each strip directly with weezl (the tiff
/// crate's per-read streaming loop is an order of magnitude slower here).
pub fn fast_read_u16_rgb_tiff_lzw(path: &Path) -> Option<(usize, usize, Vec<u16>)> {
    let data = std::fs::read(path).ok()?;
    if data.len() < 8 {
        return None;
    }
    let le = match &data[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |b: &[u8]| {
        if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    };
    let u32_at = |b: &[u8]| {
        if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        }
    };
    if u16_at(&data[2..4]) != 42 {
        return None;
    }
    let ifd = u32_at(&data[4..8]) as usize;
    if ifd == 0 || ifd + 2 > data.len() {
        return None;
    }
    let n = u16_at(&data[ifd..ifd + 2]) as usize;
    let entries = data.get(ifd + 2..ifd + 2 + n * 12)?;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut compression = 0u64;
    let mut photometric = 0u64;
    let mut spp = 0u64;
    let mut rows_per_strip = 0u64;
    let mut planar = 1u64;
    let mut predictor = 1u64;
    let mut bps_ok = false;
    let mut sfmt_ok = true;
    let mut strip_offsets: Option<Vec<u64>> = None;
    let mut strip_counts: Option<Vec<u64>> = None;
    for i in 0..n {
        let e = &entries[i * 12..(i + 1) * 12];
        let tag = u16_at(&e[0..2]);
        let typ = u16_at(&e[2..4]);
        let cnt = u32_at(&e[4..8]) as usize;
        match tag {
            256 => width = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied()? as usize,
            257 => height = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied()? as usize,
            258 => {
                let v = tiff_tag_values(&data, le, typ, cnt, e)?;
                bps_ok = v.len() == 3 && v.iter().all(|&x| x == 16);
            }
            259 => compression = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied()?,
            262 => photometric = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied()?,
            273 => strip_offsets = Some(tiff_tag_values(&data, le, typ, cnt, e)?),
            277 => spp = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied()?,
            278 => rows_per_strip = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied()?,
            279 => strip_counts = Some(tiff_tag_values(&data, le, typ, cnt, e)?),
            284 => planar = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied()?,
            317 => predictor = tiff_tag_values(&data, le, typ, cnt, e)?.first().copied()?,
            322 | 323 | 324 | 325 => return None,
            339 => {
                let v = tiff_tag_values(&data, le, typ, cnt, e)?;
                sfmt_ok = v.iter().all(|&x| x == 1 || x == 0);
            }
            _ => {}
        }
    }
    if width == 0
        || height == 0
        || compression != 5
        || photometric != 2
        || spp != 3
        || planar != 1
        || !(predictor == 1 || predictor == 2)
        || !bps_ok
        || !sfmt_ok
    {
        return None;
    }
    let offsets = strip_offsets?;
    let counts = strip_counts?;
    let rps = if rows_per_strip == 0 || rows_per_strip > height as u64 {
        height
    } else {
        rows_per_strip as usize
    };
    let n_strips = (height + rps - 1) / rps;
    if offsets.len() < n_strips || counts.len() < n_strips {
        return None;
    }
    let row_vals = width.checked_mul(3)?;
    let row_bytes = row_vals.checked_mul(2)?;
    let strip_max_bytes = rows_min(rps, height).checked_mul(row_bytes)?;
    let mut out = vec![0u16; width.checked_mul(height)?.checked_mul(3)?];
    let mut scratch = vec![0u8; strip_max_bytes];
    let mut dec = weezl::decode::Configuration::with_tiff_size_switch(weezl::BitOrder::Msb, 8).build();
    for s in 0..n_strips {
        let y0 = s * rps;
        let rows = rows_min(rps, height - y0);
        let expected = rows * row_bytes;
        let off = offsets[s] as usize;
        let len = counts[s] as usize;
        let comp = data.get(off..off.checked_add(len)?)?;
        let mut in_pos = 0usize;
        let mut out_pos = 0usize;
        dec.reset();
        loop {
            let r = dec.decode_bytes(&comp[in_pos..], &mut scratch[out_pos..expected]);
            in_pos += r.consumed_in;
            out_pos += r.consumed_out;
            match r.status {
                Ok(weezl::LzwStatus::Done) => break,
                Ok(weezl::LzwStatus::Ok) => {
                    if out_pos >= expected {
                        break;
                    }
                    if r.consumed_in == 0 && r.consumed_out == 0 {
                        return None;
                    }
                }
                Ok(weezl::LzwStatus::NoProgress) => {
                    if out_pos >= expected {
                        break;
                    }
                    return None;
                }
                Err(_) => return None,
            }
        }
        if out_pos != expected {
            return None;
        }
        for r in 0..rows {
            let sb = r * row_bytes;
            let db = (y0 + r) * row_vals;
            if predictor == 2 {
                for i in 0..row_vals {
                    let v = u16_at(&scratch[sb + i * 2..sb + i * 2 + 2]);
                    out[db + i] = if i >= 3 { v.wrapping_add(out[db + i - 3]) } else { v };
                }
            } else {
                for i in 0..row_vals {
                    out[db + i] = u16_at(&scratch[sb + i * 2..sb + i * 2 + 2]);
                }
            }
        }
    }
    Some((width, height, out))
}

/// Load a frame with optional vignette and banding correction.
pub fn load_frame(
    path: &Path,
    vignette: Option<&params::Vignette>,
    bands: Option<&[Band]>,
) -> Result<LoadedFrame> {
    const CLIP_SRGB_THR: f32 = 0.97;
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    let is_tiff = ext == "tif" || ext == "tiff";
    let (width, height, mut lin, source_16bit_tiff, clip_mask) = if is_tiff {
        let t_dec = std::time::Instant::now();
        let (w, h, rgb, is_float, icc) = if let Some((w, h, rgb, icc)) = fast_read_float_tiff(path) {
            (w, h, rgb, true, icc)
        } else {
            let file = std::fs::File::open(path).map_err(|e| anyhow!("cannot read image {}: {}", path.display(), e))?;
            let mut dec = tiff::decoder::Decoder::new(std::io::BufReader::new(file))
                .map_err(|e| anyhow!("cannot read image {}: {}", path.display(), e))?;
            let (w, h) = dec.dimensions()?;
            let color = dec.colortype()?;
            let res = dec.read_image()?;
            let (rgb, is_float) = rgb_from_decoded(res, color)?;
            let t_icc = std::time::Instant::now();
            let icc = read_icc_from_tiff(path);
            img_prof_add(1, t_icc);
            (w as usize, h as usize, rgb, is_float, icc)
        };
        img_prof_add(0, t_dec);
        let t_col = std::time::Instant::now();
        let lin = if let Some(icc) = icc.as_deref() {
            lin_rec2020_from_export(&rgb, icc)
        } else {
            rgb.clone()
        };
        img_prof_add(2, t_col);
        let t_clip = std::time::Instant::now();
        let any_positive = is_float || rgb.iter().any(|&v| v > 0.0);
        let is_int_tiff = !is_float && any_positive;
        let clip = if is_int_tiff {
            let mut mask = Vec::with_capacity(w * h);
            for px in rgb.chunks_exact(3) {
                mask.push(px[0] >= CLIP_SRGB_THR || px[1] >= CLIP_SRGB_THR || px[2] >= CLIP_SRGB_THR);
            }
            Some(mask)
        } else {
            None
        };
        img_prof_add(3, t_clip);
        (w, h, lin, is_tiff && is_int_tiff, clip)
    } else {
        let img = image::open(path).map_err(|e| anyhow!("cannot read image {}: {}", path.display(), e))?;
        let rgb = img.to_rgb8();
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let raw = rgb.as_raw();
        let any_positive = raw.iter().any(|&v| v > 0);
        let clip = if any_positive {
            let mut mask = Vec::with_capacity(w * h);
            for px in raw.chunks_exact(3) {
                mask.push(
                    px[0] as f32 / 255.0f32 >= CLIP_SRGB_THR
                        || px[1] as f32 / 255.0f32 >= CLIP_SRGB_THR
                        || px[2] as f32 / 255.0f32 >= CLIP_SRGB_THR,
                );
            }
            Some(mask)
        } else {
            None
        };
        let lin = params::linearize_srgb_export(raw);
        (w, h, lin, false, clip)
    };
    for v in &mut lin {
        if *v < 0.0 { *v = 0.0; }
    }
    if let Some(v) = vignette {
        apply_vignette(&mut lin, width, height, v);
    }
    if let Some(bs) = bands {
        if !bs.is_empty() {
            banding::apply_export(&mut lin, width, height, bs, None);
        }
    }
    Ok(LoadedFrame { width, height, lin, source_16bit_tiff, clip_mask })
}

/// Downscale a linear RGB f32 image by area averaging.
pub fn downscale_lin(src: &[f32], w: usize, h: usize, dst_w: usize, dst_h: usize) -> Vec<f32> {
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    if dst_w >= w && dst_h >= h {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; dst_w * dst_h * 3];
    for y in 0..dst_h {
        let sy0 = y * h / dst_h;
        let sy1 = ((y + 1) * h / dst_h).max(sy0 + 1).min(h);
        for x in 0..dst_w {
            let sx0 = x * w / dst_w;
            let sx1 = ((x + 1) * w / dst_w).max(sx0 + 1).min(w);
            let mut sum = [0.0f64; 3];
            let mut n = 0.0f64;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let i = (sy * w + sx) * 3;
                    sum[0] += src[i] as f64;
                    sum[1] += src[i + 1] as f64;
                    sum[2] += src[i + 2] as f64;
                    n += 1.0;
                }
            }
            let di = (y * dst_w + x) * 3;
            if n > 0.0 {
                out[di] = (sum[0] / n) as f32;
                out[di + 1] = (sum[1] / n) as f32;
                out[di + 2] = (sum[2] / n) as f32;
            }
        }
    }
    out
}

/// Downscale RGB8 with area averaging (for thumbnails).
pub fn downscale_rgb8(src: &[u8], w: usize, h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    if dst_w == 0 || dst_h == 0 { return Vec::new(); }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for y in 0..dst_h {
        let sy0 = y * h / dst_h;
        let sy1 = ((y + 1) * h / dst_h).max(sy0 + 1).min(h);
        for x in 0..dst_w {
            let sx0 = x * w / dst_w;
            let sx1 = ((x + 1) * w / dst_w).max(sx0 + 1).min(w);
            let mut sum = [0u32; 3];
            let mut n = 0u32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let i = (sy * w + sx) * 3;
                    sum[0] += src[i] as u32;
                    sum[1] += src[i + 1] as u32;
                    sum[2] += src[i + 2] as u32;
                    n += 1;
                }
            }
            let di = (y * dst_w + x) * 3;
            if n > 0 {
                out[di] = (sum[0] / n) as u8;
                out[di + 1] = (sum[1] / n) as u8;
                out[di + 2] = (sum[2] / n) as u8;
            }
        }
    }
    out
}
