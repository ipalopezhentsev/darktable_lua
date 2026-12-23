//! Negative loading: TIFF/PNG decode, embedded-ICC colour management to linear
//! Rec2020, vignette and scanner-banding correction.  Port of
//! `auto_negadoctor.load_frame` and its ICC helpers.

use crate::banding::{self, Band};
use crate::params;
use anyhow::{anyhow, Result};
use std::path::Path;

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

pub fn read_icc_from_tiff(path: &Path) -> Option<Vec<u8>> {
    let data = std::fs::read(path).ok()?;
    if data.len() < 8 { return None; }
    let le = match &data[0..2] {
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
    let mut ifd = u32_at(data.get(4..8)?) as usize;
    let mut guard = 0;
    while ifd != 0 && ifd + 2 <= data.len() && guard < 8 {
        guard += 1;
        let n = u16_at(&data[ifd..ifd + 2]) as usize;
        for i in 0..n {
            let e = ifd + 2 + i * 12;
            if e + 12 > data.len() { break; }
            let tag = u16_at(&data[e..e + 2]);
            let cnt = u32_at(&data[e + 4..e + 8]) as usize;
            if tag == 34675 {
                let off = if cnt <= 4 { e + 8 } else { u32_at(&data[e + 8..e + 12]) as usize };
                if off <= data.len() && off + cnt <= data.len() {
                    return Some(data[off..off + cnt].to_vec());
                }
                return None;
            }
        }
        let next = ifd + 2 + n * 12;
        if next + 4 > data.len() { break; }
        ifd = u32_at(&data[next..next + 4]) as usize;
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

fn srgb_eotf(x: f64) -> f64 {
    let a = x.abs();
    let s = if a <= 0.04045 { a / 12.92 } else { ((a + 0.055) / 1.055).powf(2.4) };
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
    let mut out = Vec::with_capacity(rgb.len());
    for px in rgb.chunks_exact(3) {
        let lin = [
            if lr { px[0] as f64 } else { srgb_eotf(px[0] as f64) },
            if lg { px[1] as f64 } else { srgb_eotf(px[1] as f64) },
            if lb { px[2] as f64 } else { srgb_eotf(px[2] as f64) },
        ];
        let xyz_d50 = mat3_mul_vec(&m_dev, lin);
        // (flat @ m_dev.T) @ inv(chad).T => inv(chad) applied to row vector: xyz_d65 = inv(chad) * xyz_d50
        let xyz_d65 = mat3_mul_vec(&chad_inv, xyz_d50);
        let rec = mat3_mul_vec(&params::M_XYZ_TO_REC2020, xyz_d65);
        out.push(rec[0] as f32);
        out.push(rec[1] as f32);
        out.push(rec[2] as f32);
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
        let file = std::fs::File::open(path).map_err(|e| anyhow!("cannot read image {}: {}", path.display(), e))?;
        let mut dec = tiff::decoder::Decoder::new(std::io::BufReader::new(file))
            .map_err(|e| anyhow!("cannot read image {}: {}", path.display(), e))?;
        let (w, h) = dec.dimensions()?;
        let color = dec.colortype()?;
        let res = dec.read_image()?;
        let (rgb, is_float) = rgb_from_decoded(res, color)?;
        let icc = read_icc_from_tiff(path);
        let lin = if let Some(icc) = icc.as_deref() {
            lin_rec2020_from_export(&rgb, icc)
        } else {
            rgb.clone()
        };
        let any_positive = rgb.iter().any(|&v| v > 0.0);
        let is_int_tiff = !is_float && any_positive;
        let clip = if is_int_tiff {
            let mut mask = Vec::with_capacity((w as usize) * (h as usize));
            for px in rgb.chunks_exact(3) {
                mask.push(px[0] >= CLIP_SRGB_THR || px[1] >= CLIP_SRGB_THR || px[2] >= CLIP_SRGB_THR);
            }
            Some(mask)
        } else {
            None
        };
        (w as usize, h as usize, lin, is_tiff && is_int_tiff, clip)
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
        if v.strength > 0.0 {
            let field = params::vignette_field(height, width, v);
            for i in 0..width * height {
                let m = field[i];
                lin[i * 3] *= m;
                lin[i * 3 + 1] *= m;
                lin[i * 3 + 2] *= m;
            }
        }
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
