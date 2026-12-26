//! Scanner-banding correction: gain field, export resampling preview, PFM
//! design and darktable hand-off lines.  Port of `banding.py` and the
//! correction part of `banding_pattern.py`.

use base64::Engine;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const RESULTS_FILENAME: &str = "banding_results.txt";
pub const MULTI_NAME: &str = "auto_negadoctor banding";
pub const PATTERN_MULTI_NAME: &str = "auto_negadoctor pattern";
pub const OFF_ROWS: usize = 25;
pub const OFF_FACTOR: (f64, f64) = (0.5, 1.5);
const RASTERFILE_MAXFILE: usize = 2048;
const MASK_ENABLED: u32 = 1;
const MASK_RASTER: u32 = 8;
const BLEND_RASTER_INSTANCE_OFFSET: usize = 408;
pub const RASTER_MODES: [i32; 3] = [1, 2, 4];
pub const CHANNEL_BLEND: [u32; 3] = [0x21, 0x22, 0x23];
const BLEND_TEMPLATE: &str = "gz08eJxjYGBgYAFiCQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dlAx68oBEMbFxwX+AwGIBgCbGCeh";
const PFM_SUFFIX: &str = ".banding-";

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct BandPattern {
    #[serde(default)]
    pub version: i32,
    #[serde(default)]
    pub n: usize,
    #[serde(default)]
    pub corr: String,
    #[serde(default)]
    pub rms: Vec<f64>,
    #[serde(default)]
    pub mix: Vec<Vec<f64>>,
    #[serde(default)]
    pub unit: f64,
    #[serde(default = "one")]
    pub strength: f64,
    #[serde(default)]
    pub offsets: Vec<OffsetCol>,
}

fn one() -> f64 { 1.0 }

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct OffsetCol {
    pub c: usize,
    pub j: usize,
    pub a: f64,
    #[serde(default)]
    pub inv: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct Band {
    pub axis: String,
    pub n: usize,
    pub w: usize,
    pub h: usize,
    #[serde(default)]
    pub pos: f64,
    #[serde(default)]
    pub amp: f64,
    #[serde(default)]
    pub fit_residual: f64,
    #[serde(default)]
    pub j0: usize,
    #[serde(default)]
    pub gain: Vec<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pattern: Option<BandPattern>,
    #[serde(default)]
    pub export_mirrored: bool,
    #[serde(default)]
    pub rows_mirrored: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ev: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sign: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold: Option<f64>,
}

pub fn frame_strength(bands: &[Band], strength: Option<f64>) -> f64 {
    let pat = bands.first().and_then(|b| b.pattern.as_ref());
    match pat {
        Some(p) => strength.unwrap_or(p.strength),
        None => 0.0,
    }
}

/// Apply the user's pattern strength to a frame's bands (only the first band
/// carries the pattern).
pub fn frame_bands(bands: &[Band], strength: f64) -> Vec<Band> {
    let Some(first) = bands.first() else { return Vec::new(); };
    if first.pattern.is_none() { return bands.to_vec(); }
    let cur = first.pattern.as_ref().unwrap().strength;
    if (cur - strength).abs() < 1e-15 { return bands.to_vec(); }
    let mut out = bands.to_vec();
    if let Some(p) = out[0].pattern.as_mut() { p.strength = strength; }
    out
}

fn gain_full(band: &Band) -> Vec<f64> {
    let mut g = vec![1.0f64; band.n];
    let j0 = band.j0;
    let take = band.gain.len().min(band.n.saturating_sub(j0));
    for i in 0..take {
        g[j0 + i] = band.gain[i];
    }
    g
}

fn same_normal(bands: &[Band]) -> Vec<&Band> {
    let Some(b0) = bands.first() else { return Vec::new(); };
    bands.iter().filter(|b| b.axis == b0.axis && b.n == b0.n).collect()
}

pub fn decode_corr(p: &BandPattern) -> Vec<f64> {
    let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(p.corr.as_bytes()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64);
    }
    out
}

pub struct GainField {
    /// G[channel][row][column]
    pub g: Vec<Vec<Vec<f64>>>,
    pub gmin: [f64; 3],
    pub offs: Vec<(usize, usize)>,
}

pub fn field(bands: &[Band], strength: Option<f64>) -> Option<GainField> {
    if bands.is_empty() { return None; }
    let bs = same_normal(bands);
    let b0 = bs[0];
    let n = b0.n;
    let mut g = vec![vec![1.0f64; n]; 3];
    for b in &bs {
        let gb = gain_full(b);
        for c in 0..3 {
            for j in 0..n {
                g[c][j] *= gb.get(j).copied().unwrap_or(1.0);
            }
        }
    }
    let pat = b0.pattern.as_ref();
    let k = frame_strength(bands, strength);
    let mut offs: Vec<(usize, usize, Vec<f64>, f64)> = Vec::new();
    if let Some(p) = pat {
        if k != 0.0 {
            let e = decode_corr(p);
            let cols = if n > 0 && e.len() >= 3 * n { e.len() / 3 } else { 0 };
            if cols == n {
                for c in 0..3 {
                    for j in 0..n {
                        g[c][j] *= (-k * e[c * n + j]).exp();
                    }
                }
            }
            for o in &p.offsets {
                if o.j < n {
                    offs.push((o.c, o.j, o.inv.clone(), o.a));
                }
            }
        }
    }
    let rows = if offs.is_empty() { 1 } else { offs[0].2.len().max(1) };
    let mut big_g: Vec<Vec<Vec<f64>>> = (0..3)
        .map(|c| (0..rows).map(|_| (0..n).map(|j| g[c][j]).collect()).collect())
        .collect();
    for (c, j, inv, a) in &offs {
        if *c >= 3 { continue; }
        let invv: Vec<f64> = if inv.len() != rows {
            interp_linear_range(inv, rows)
        } else {
            inv.clone()
        };
        for r in 0..rows {
            let factor = (1.0 - k * a * invv.get(r).copied().unwrap_or(0.0))
                .max(OFF_FACTOR.0).min(OFF_FACTOR.1);
            big_g[*c][r][*j] = g[*c][*j] * factor;
        }
    }
    let mut gmin = [1.0; 3];
    for c in 0..3 {
        let mx = big_g[c].iter().flat_map(|r| r.iter()).cloned().fold(f64::NEG_INFINITY, f64::max);
        let mx = if mx.is_finite() && mx != 0.0 { mx } else { 1.0 };
        let mut mn = f64::INFINITY;
        for r in big_g[c].iter_mut() {
            for v in r.iter_mut() {
                *v /= mx;
                mn = mn.min(*v);
            }
        }
        gmin[c] = if mn.is_finite() { mn } else { 1.0 };
    }
    Some(GainField {
        g: big_g,
        gmin,
        offs: offs.iter().map(|o| (o.0, o.1)).collect(),
    })
}

/// numpy.interp(np.linspace(0, len-1, rows), np.arange(len), inv)
fn interp_linear_range(inv: &[f64], rows: usize) -> Vec<f64> {
    if inv.is_empty() || rows == 0 { return vec![0.0; rows]; }
    if inv.len() == 1 { return vec![inv[0]; rows]; }
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let x = if rows <= 1 { 0.0 } else { r as f64 * (inv.len() - 1) as f64 / (rows - 1) as f64 };
        let lo = x.floor() as usize;
        let hi = (lo + 1).min(inv.len() - 1);
        let t = x - lo as f64;
        out.push(inv[lo] * (1.0 - t) + inv[hi] * t);
    }
    out
}

fn fits(s: f64, pw: usize, ph: usize, ew: usize, eh: usize) -> bool {
    s > 0.0 && (s * pw as f64).floor() == ew as f64 && (s * ph as f64).floor() == eh as f64
}

pub fn export_scale(n: usize, m: usize, ne: usize, me: usize, width_long: bool) -> f64 {
    let (pw, ph, ew, eh) = if width_long { (n, m, ne, me) } else { (m, n, me, ne) };
    // auto_negadoctor.lua caps the LONGEST side at W and floors the short
    // side's box, so darktable's scale is floor(short * W / long) / short; the
    // export's long side can still floor to W - 1.
    let long_src = n.max(m);
    let short_src = n.min(m);
    let long_exp = ew.max(eh);
    let mut cands = Vec::new();
    for w in [long_exp, long_exp + 1, long_exp + 2] {
        let s = if long_src <= w {
            1.0
        } else {
            let sc = w as f64 / long_src as f64;
            let short_box = (short_src as f64 * sc).floor().max(1.0);
            (short_box / short_src as f64).min(1.0)
        };
        if fits(s, pw, ph, ew, eh) { cands.push(s); }
    }
    if !cands.is_empty() {
        let mut c = cands;
        c.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mid = c.len() / 2;
        return if c.len() % 2 == 1 { c[mid] } else { 0.5 * (c[mid - 1] + c[mid]) };
    }
    let mut cands = Vec::new();
    for (size, out) in [(n, ne), (m, me)] {
        for target in [out, out + 1] {
            let s = target as f64 / size as f64;
            if (s * n as f64).floor() == ne as f64 && (s * m as f64).floor() == me as f64 {
                cands.push(s);
            }
        }
    }
    if !cands.is_empty() {
        cands.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mid = cands.len() / 2;
        if cands.len() % 2 == 1 { cands[mid] } else { 0.5 * (cands[mid - 1] + cands[mid]) }
    } else {
        ne as f64 / n as f64
    }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) }
}

fn lanczos3(d: f64) -> f64 {
    if d.abs() < 3.0 { sinc(d) * sinc(d / 3.0) } else { 0.0 }
}

/// `band` with its own gain array; returns (export axis, gain per export pixel).
pub fn export_gain(band: &Band, gain: &[f64], exp_w: usize, exp_h: usize, mirrored: bool) -> (char, Vec<f32>) {
    let e_axis = if exp_w >= exp_h { 'x' } else { 'y' };
    let (ne, me) = if e_axis == 'x' { (exp_w, exp_h) } else { (exp_h, exp_w) };
    let n = band.n;
    let m = if band.axis == "x" { band.h } else { band.w };
    let s = export_scale(n, m, ne, me, e_axis == 'x');
    let mut g: Vec<f64> = gain.to_vec();
    if g.len() < n { g.resize(n, 1.0); }
    if mirrored { g.reverse(); }
    let unit = s.min(1.0);
    let r = (3.0 / unit).ceil() as isize + 1;
    let mut out = vec![0.0f32; ne];
    for i in 0..ne {
        let c = i as f64 / s;
        let jbase = c.floor() as isize;
        let mut num = 0.0;
        let mut den = 0.0;
        for dj in -r..=(r + 1) {
            let j = jbase + dj;
            let d = (j as f64 - c) * unit;
            let wgt = lanczos3(d);
            let jj = j.max(0).min(n as isize - 1) as usize;
            num += wgt * g[jj];
            den += wgt;
        }
        out[i] = (num / den.max(1e-12)) as f32;
    }
    (e_axis, out)
}

/// Apply the whole banding correction to a linear RGB image in place.
pub fn apply_export(lin: &mut [f32], w: usize, h: usize, bands: &[Band], strength: Option<f64>) {
    if bands.is_empty() { return; }
    let Some(fl) = field(bands, strength) else { return; };
    let bs = same_normal(bands);
    let Some(b0) = bs.first() else { return; };
    let g = &fl.g;
    let n = g[0][0].len();
    let r_count = g[0].len();
    let mutable_strength = strength.is_some();
    let _ = mutable_strength;
    let mirrored = b0.export_mirrored;
    let rows_mirrored = b0.rows_mirrored;
    let m = if b0.axis == "x" { b0.h } else { b0.w };
    for c in 0..3 {
        let mut band_tmp = (*b0).clone();
        band_tmp.j0 = 0;
        band_tmp.gain = g[c][0].clone();
        let (axis, ge) = export_gain(&band_tmp, &g[c][0], w, h, mirrored);
        let mut fac = vec![1.0f32; w * h];
        if axis == 'x' {
            for y in 0..h {
                for x in 0..w {
                    fac[y * w + x] = ge.get(x).copied().unwrap_or(1.0);
                }
            }
        } else {
            for y in 0..h {
                let v = ge.get(y).copied().unwrap_or(1.0);
                for x in 0..w { fac[y * w + x] = v; }
            }
        }
        for &(oc, j) in &fl.offs {
            if oc != c { continue; }
            let mut delta = vec![0.0f64; n];
            if j < n { delta[j] = 1.0; }
            let (ax2, wj) = export_gain(&band_tmp, &delta, w, h, mirrored);
            let (ne, me) = if axis == 'x' { (w, h) } else { (h, w) };
            let s = export_scale(n, m, ne, me, axis == 'x');
            // rows of G: sample G[c][:][j] at y = idx/s (or mirrored)
            let mut dv = vec![0.0f64; me];
            let g0j = g[c][0][j];
            for i in 0..me {
                let mut y = i as f64 / s;
                if rows_mirrored { y = (m as f64 - 1.0) - y; }
                // np.interp(y, arange(R)*m/R, values): linear, clamped
                let xp: Vec<f64> = (0..r_count).map(|r| r as f64 * m as f64 / r_count as f64).collect();
                let val = if y <= xp[0] { g[c][0][j] }
                    else if y >= *xp.last().unwrap() { g[c][r_count - 1][j] }
                    else {
                        let mut k = 0;
                        while k + 1 < r_count && xp[k + 1] < y { k += 1; }
                        let t = (y - xp[k]) / (xp[k + 1] - xp[k]);
                        g[c][k][j] * (1.0 - t) + g[c][k + 1][j] * t
                    };
                dv[i] = val - g0j;
            }
            let _ = ax2;
            if axis == 'x' {
                for y in 0..h {
                    let dy = dv.get(y).copied().unwrap_or(0.0);
                    for x in 0..w {
                        let wx = wj.get(x).copied().unwrap_or(0.0) as f64;
                        fac[y * w + x] += (wx * dy) as f32;
                    }
                }
            } else {
                for y in 0..h {
                    let wy = wj.get(y).copied().unwrap_or(0.0) as f64;
                    for x in 0..w {
                        let dx = dv.get(x).copied().unwrap_or(0.0);
                        fac[y * w + x] += (wy * dx) as f32;
                    }
                }
            }
        }
        for i in 0..w * h {
            lin[i * 3 + c] *= fac[i];
        }
    }
}

// ---------------------------------------------------------------------------
// darktable hand-off: PFM raster mask + params
// ---------------------------------------------------------------------------

fn gz_b64(raw: &[u8]) -> String {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).unwrap();
    let c = enc.finish().unwrap();
    let ratio = if c.is_empty() { 99 } else { raw.len() / c.len() + 1 };
    let hdr = format!("gz{:02}", ratio.min(99));
    format!("{}{}", hdr, base64::engine::general_purpose::STANDARD.encode(&c))
}

fn ungz(s: &str) -> Option<Vec<u8>> {
    let b = base64::engine::general_purpose::STANDARD.decode(&s.as_bytes()[4..]).ok()?;
    let mut d = ZlibDecoder::new(&b[..]);
    let mut out = Vec::new();
    d.read_to_end(&mut out).ok()?;
    Some(out)
}

pub fn exposure_params_hex(ev: f64) -> String {
    let mut b = Vec::with_capacity(28);
    b.extend_from_slice(&0i32.to_le_bytes());
    for v in [0.0f32, ev as f32, 50.0f32, -4.0f32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&0i32.to_le_bytes());
    b.extend_from_slice(&0i32.to_le_bytes());
    crate::params::hex_encode(&b)
}

pub struct Design {
    pub pfm: PathBuf,
    pub data: Vec<u8>,
    pub evs: [f64; 3],
    pub raster: [String; 3],
    pub exposure: [String; 3],
    pub blend: [String; 3],
    pub w: usize,
    pub h: usize,
}

pub fn pfm_bytes(bands: &[Band], strength: Option<f64>) -> Option<(Vec<u8>, [f64; 3], usize, usize)> {
    let fl = field(bands, strength)?;
    let mut mask: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; fl.g[0][0].len()]; fl.g[0].len()]; 3];
    for c in 0..3 {
        let span = 1.0 - fl.gmin[c];
        for r in 0..fl.g[c].len() {
            for j in 0..fl.g[c][r].len() {
                mask[c][r][j] = if span > 1e-9 {
                    ((1.0 - fl.g[c][r][j]) / span.max(1e-12)).max(0.0).min(1.0)
                } else { 0.0 };
            }
        }
    }
    // if one row, repeat to two
    if fl.g[0].len() == 1 {
        for c in 0..3 {
            let row = mask[c][0].clone();
            mask[c].push(row);
        }
    }
    let rows = mask[0].len();
    let n = mask[0][0].len();
    let b0 = same_normal(bands)[0];
    // img: for axis x -> rows x n x 3; for y -> transpose to n x rows x 3
    let (hgt, wid) = if b0.axis == "x" { (rows, n) } else { (n, rows) };
    let mut img = vec![0f32; hgt * wid * 3];
    for yy in 0..hgt {
        for xx in 0..wid {
            let (r, j) = if b0.axis == "x" { (yy, xx) } else { (xx, yy) };
            for c in 0..3 {
                img[(yy * wid + xx) * 3 + c] = mask[c][r][j] as f32;
            }
        }
    }
    let mut head = format!("PF\n{} {}\n-1.0\n", wid, hgt).into_bytes();
    let mut body = Vec::with_capacity(hgt * wid * 3 * 4);
    for yy in (0..hgt).rev() {
        let row = &img[yy * wid * 3..(yy + 1) * wid * 3];
        for v in row {
            body.extend_from_slice(&v.to_le_bytes());
        }
    }
    head.extend_from_slice(&body);
    let evs = [
        if fl.gmin[0] < 1.0 - 1e-9 { fl.gmin[0].log2() } else { 0.0 },
        if fl.gmin[1] < 1.0 - 1e-9 { fl.gmin[1].log2() } else { 0.0 },
        if fl.gmin[2] < 1.0 - 1e-9 { fl.gmin[2].log2() } else { 0.0 },
    ];
    Some((head, evs, b0.w, b0.h))
}

pub fn rasterfile_params(mode: i32, path: &Path) -> String {
    let folder = path.parent().map(|p| p.to_string_lossy().replace('\\', "/")).unwrap_or_default();
    let name = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let mut raw = Vec::with_capacity(4 + 2048 * 2);
    raw.extend_from_slice(&(mode as i32).to_le_bytes());
    let mut fb = folder.into_bytes();
    fb.resize(RASTERFILE_MAXFILE, 0);
    let mut nb = name.into_bytes();
    nb.resize(RASTERFILE_MAXFILE, 0);
    raw.extend_from_slice(&fb);
    raw.extend_from_slice(&nb);
    gz_b64(&raw)
}

pub fn raster_blend_hex(channel_mode: u32) -> String {
    let mut b = ungz(BLEND_TEMPLATE).unwrap_or_default();
    if b.len() < 420 { b.resize(420, 0); }
    b[0..4].copy_from_slice(&(MASK_ENABLED | MASK_RASTER).to_le_bytes());
    b[8..12].copy_from_slice(&channel_mode.to_le_bytes());
    b[24..28].copy_from_slice(&0i32.to_le_bytes());
    b[388..408].fill(0);
    let name = b"rasterfile";
    b[388..388 + name.len()].copy_from_slice(name);
    for i in 0..3 {
        b[BLEND_RASTER_INSTANCE_OFFSET + i * 4..BLEND_RASTER_INSTANCE_OFFSET + (i + 1) * 4]
            .copy_from_slice(&0i32.to_le_bytes());
    }
    crate::params::hex_encode(&b)
}

pub fn design(bands: &[Band], source: &Path, strength: Option<f64>) -> Option<Design> {
    if bands.is_empty() { return None; }
    let (data, evs, w, h) = pfm_bytes(bands, strength)?;
    if evs.iter().all(|v| v.abs() < 1e-7) { return None; }
    let digest = sha256_hex(&data);
    let stem = source.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let file = format!("{}{}{}.pfm", stem, PFM_SUFFIX, &digest[..10]);
    let pfm = source.with_file_name(file);
    let raster = RASTER_MODES.map(|m| rasterfile_params(m, &pfm));
    let exposure = evs.map(exposure_params_hex);
    let blend = CHANNEL_BLEND.map(raster_blend_hex);
    Some(Design { pfm, data, evs, raster, exposure, blend, w, h })
}

pub fn write_pfm(des: &Design) -> std::io::Result<()> {
    if let Ok(md) = std::fs::metadata(&des.pfm) {
        if md.len() as usize == des.data.len() { return Ok(()); }
    }
    let tmp = des.pfm.with_extension("pfm.tmp");
    std::fs::write(&tmp, &des.data)?;
    std::fs::rename(&tmp, &des.pfm)?;
    Ok(())
}

pub fn results_lines(stem: &str, des: Option<&Design>) -> Vec<String> {
    match des {
        None => vec![format!("NOPATTERN|{stem}")],
        Some(d) => vec![format!(
            "PATTERN|{}|w={}|h={}|pfm={}|ev={},{},{}|raster={}|exposure={}|blend={}",
            stem, d.w, d.h, d.pfm.to_string_lossy(),
            fmt6(d.evs[0]), fmt6(d.evs[1]), fmt6(d.evs[2]),
            d.raster.join(","), d.exposure.join(","), d.blend.join(",")
        )],
    }
}

fn fmt6(v: f64) -> String { format!("{:.6}", v) }

// Minimal SHA-256 (FIPS 180-4) for PFM content hashing.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 { msg.push(0); }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|v| format!("{:08x}", v)).collect()
}
