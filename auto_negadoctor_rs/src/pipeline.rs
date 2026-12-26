//! Roll analysis pipeline (Python-free `process_roll` port):
//! vignette estimation, film-type detection, NN film base, NN crop, B&W
//! neutralization / adaptive stock, direct-NN inversion, NN orientation,
//! `negadoctor_results.txt` + `{stem}_debug_nega.json` writing.

use crate::banding::{self, Band};
use crate::banding_analysis;
use crate::crop_nn;
use crate::film_base::{self, FramePixels};
use crate::imageio;
use crate::nn_direct;
use crate::orientation_nn;
use crate::params::{self, Params, Vignette};
use anyhow::{anyhow, bail, Result};
use base64::Engine;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use rayon::prelude::*;
use serde_json::{json, Map, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Tuning / presets
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Tuning {
    pub border_dark_thr: f64,
    pub border_max_frac: f64,
    pub border_pad_frac: f64,
    pub crop_nn_model: String,
    pub crop_nn_model_bw: String,
    pub film_base_nn_model: String,
    pub inversion_nn_model: String,
    pub orientation_nn_model: String,
    pub vig_downsample_frac: f64,
    pub vig_inset_frac: f64,
    pub vig_bins: usize,
    pub vig_profile_pct: f64,
    pub vig_min_bin_samples: usize,
    pub vig_min_strength: f64,
    pub vig_peak_center_frac: f64,
    pub vig_tail_cut_rel: f64,
    pub vig_tail_jump_max: f64,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            border_dark_thr: 0.02,
            border_max_frac: 0.08,
            border_pad_frac: 0.004,
            crop_nn_model: String::new(),
            crop_nn_model_bw: String::new(),
            film_base_nn_model: String::new(),
            inversion_nn_model: String::new(),
            orientation_nn_model: String::new(),
            vig_downsample_frac: 0.003625,
            vig_inset_frac: 0.005625,
            vig_bins: 18,
            vig_profile_pct: 98.77734375,
            vig_min_bin_samples: 25,
            vig_min_strength: 0.02,
            vig_peak_center_frac: 0.15,
            vig_tail_cut_rel: 0.97,
            vig_tail_jump_max: 1.5,
        }
    }
}

pub struct Preset {
    pub name: String,
    pub tuning: Tuning,
}

fn repo_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        if let Some(repo) = Path::new(manifest).parent() {
            roots.push(repo.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut d = Some(cwd);
        while let Some(cur) = d {
            roots.push(cur.clone());
            d = cur.parent().map(|x| x.to_path_buf());
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut d = exe.parent().map(|x| x.to_path_buf());
        while let Some(cur) = d {
            roots.push(cur.clone());
            d = cur.parent().map(|x| x.to_path_buf());
        }
    }
    roots
}

fn find_repo_path(rel: &str) -> Option<PathBuf> {
    for root in repo_roots() {
        let p = root.join(rel);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Locate a repo-relative path (for callers outside this module, e.g. the
/// calibration-review roll builder).
pub fn find_repo_path_pub(rel: &str) -> Option<PathBuf> {
    find_repo_path(rel)
}

fn presets_dir() -> Result<PathBuf> {
    find_repo_path("auto_negadoctor/presets")
        .ok_or_else(|| anyhow!("cannot find auto_negadoctor/presets"))
}

/// Bundled tuning presets (`presets/*.json`, sorted stems) for the UI dropdown.
pub fn list_preset_names() -> Vec<String> {
    let Ok(dir) = presets_dir() else { return Vec::new(); };
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("json")).unwrap_or(false))
                .filter_map(|p| p.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

/// darktable's active preset (presets/active.txt), else "default".
pub fn active_preset_name() -> String {
    read_active_preset_name().unwrap_or_else(|| "default".to_string())
}

fn read_active_preset_name() -> Option<String> {
    let p = presets_dir().ok()?.join("active.txt");
    let text = std::fs::read_to_string(p).ok()?;
    for raw in text.lines() {
        let entry = raw.trim();
        if entry.is_empty() || entry.starts_with('#') {
            continue;
        }
        return Some(entry.to_string());
    }
    None
}

fn preset_file_path(entry: &str) -> Result<PathBuf> {
    let p = Path::new(entry);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    if entry.ends_with(".json") {
        if let Some(found) = find_repo_path(&format!("auto_negadoctor/presets/{entry}")) {
            return Ok(found);
        }
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
    }
    let pd = presets_dir()?;
    let cand = pd.join(format!("{entry}.json"));
    if cand.is_file() {
        return Ok(cand);
    }
    if let Some(found) = find_repo_path(&format!("auto_negadoctor/presets/{entry}.json")) {
        return Ok(found);
    }
    bail!("bad preset {entry:?}: no preset file found")
}

fn set_tuning_field(t: &mut Tuning, key: &str, val: &Value) -> bool {
    let num = val.as_f64();
    let sval = val.as_str().map(|s| s.to_string());
    match key {
        "BORDER_DARK_THR" => { if let Some(v) = num { t.border_dark_thr = v; } }
        "BORDER_MAX_FRAC" => { if let Some(v) = num { t.border_max_frac = v; } }
        "BORDER_PAD_FRAC" => { if let Some(v) = num { t.border_pad_frac = v; } }
        "CROP_NN_MODEL" => { if let Some(v) = sval { t.crop_nn_model = v; } }
        "CROP_NN_MODEL_BW" => { if let Some(v) = sval { t.crop_nn_model_bw = v; } }
        "FILM_BASE_NN_MODEL" => { if let Some(v) = sval { t.film_base_nn_model = v; } }
        "INVERSION_NN_MODEL" => { if let Some(v) = sval { t.inversion_nn_model = v; } }
        "ORIENTATION_NN_MODEL" => { if let Some(v) = sval { t.orientation_nn_model = v; } }
        "VIG_DOWNSAMPLE_FRAC" => { if let Some(v) = num { t.vig_downsample_frac = v; } }
        "VIG_INSET_FRAC" => { if let Some(v) = num { t.vig_inset_frac = v; } }
        "VIG_BINS" => { if let Some(v) = num { t.vig_bins = v as usize; } }
        "VIG_PROFILE_PCT" => { if let Some(v) = num { t.vig_profile_pct = v; } }
        "VIG_MIN_BIN_SAMPLES" => { if let Some(v) = num { t.vig_min_bin_samples = v as usize; } }
        "VIG_MIN_STRENGTH" => { if let Some(v) = num { t.vig_min_strength = v; } }
        "VIG_PEAK_CENTER_FRAC" => { if let Some(v) = num { t.vig_peak_center_frac = v; } }
        "VIG_TAIL_CUT_REL" => { if let Some(v) = num { t.vig_tail_cut_rel = v; } }
        "VIG_TAIL_JUMP_MAX" => { if let Some(v) = num { t.vig_tail_jump_max = v; } }
        _ => return false,
    }
    true
}

fn walk_tuning(t: &mut Tuning, v: &Value) {
    match v {
        Value::Object(map) => {
            for (k, val) in map {
                if k == "_meta" {
                    continue;
                }
                if !set_tuning_field(t, k, val) {
                    walk_tuning(t, val);
                }
            }
        }
        _ => {}
    }
}

fn load_stage_json(t: &mut Tuning, stage: &str, name: &str) -> Result<()> {
    let rel = format!("auto_negadoctor/presets/stages/{stage}/{name}.json");
    let path = if Path::new(name).is_file() {
        PathBuf::from(name)
    } else if let Some(p) = find_repo_path(&rel) {
        p
    } else {
        find_repo_path(name).ok_or_else(|| anyhow!("required stage preset {stage}/{name}.json not found"))?
    };
    let text = std::fs::read_to_string(&path)?;
    let val: Value = serde_json::from_str(&text)?;
    walk_tuning(t, &val);
    Ok(())
}

pub fn resolve_preset(requested: Option<&str>) -> Result<Preset> {
    let entry = if let Some(r) = requested {
        r.to_string()
    } else if let Ok(env) = std::env::var("NEGA_PRESET") {
        if !env.trim().is_empty() {
            env
        } else if let Some(a) = read_active_preset_name() {
            a
        } else {
            "default".to_string()
        }
    } else if let Some(a) = read_active_preset_name() {
        a
    } else {
        "default".to_string()
    };
    let path = preset_file_path(&entry)?;
    let text = std::fs::read_to_string(&path)?;
    let val: Value = serde_json::from_str(&text)?;
    let mut tuning = Tuning::default();
    let obj = val
        .as_object()
        .ok_or_else(|| anyhow!("preset {} is not a JSON object", path.display()))?;
    for (stage, sv) in obj {
        if stage == "_meta" {
            continue;
        }
        match sv {
            Value::String(name) => {
                if stage == "vignette" || stage == "film_base" || stage == "crop" || stage == "inversion" || stage == "orientation" {
                    load_stage_json(&mut tuning, stage, name)?;
                }
            }
            _ => walk_tuning(&mut tuning, sv),
        }
    }
    // Some old presets may keep orientation inline under orientation; handled by walk.
    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| entry.clone());
    Ok(Preset { name, tuning })
}

// ---------------------------------------------------------------------------
// EXIF params
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct Exif {
    pub exposure_s: Option<f64>,
    pub aperture: Option<f64>,
    pub iso: Option<f64>,
    pub focal_mm: Option<f64>,
    pub camera: Option<String>,
    pub lens: Option<String>,
}

fn parse_f64_opt(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok()
}

pub fn parse_exif_params(path: &Path) -> std::collections::HashMap<String, Exif> {
    let mut out = std::collections::HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else { return out };
    for line in text.lines() {
        let parts: Vec<&str> = line.trim().split('|').collect();
        if parts.len() < 2 || parts[0].is_empty() {
            continue;
        }
        let mut e = Exif::default();
        for p in &parts[1..] {
            if let Some((k, v)) = p.split_once('=') {
                match k {
                    "exposure" => e.exposure_s = parse_f64_opt(v),
                    "aperture" => e.aperture = parse_f64_opt(v),
                    "iso" => e.iso = parse_f64_opt(v),
                    "focal" => e.focal_mm = parse_f64_opt(v),
                    "camera" => e.camera = Some(v.to_string()),
                    "lens" => e.lens = Some(v.to_string()),
                    _ => {}
                }
            }
        }
        out.insert(parts[0].to_string(), e);
    }
    out
}

fn exposure_factor(e: &Exif) -> (f64, bool) {
    let sh = e.exposure_s.unwrap_or(0.0);
    let iso = e.iso.unwrap_or(0.0);
    let ap = e.aperture.unwrap_or(0.0);
    if sh <= 0.0 || iso <= 0.0 || ap <= 0.0 {
        (1.0, true)
    } else {
        ((sh * iso) / (ap * ap), false)
    }
}

fn exif_json(e: &Exif, factor: f64, missing: bool) -> Value {
    json!({
        "exposure_s": e.exposure_s,
        "aperture": e.aperture,
        "iso": e.iso,
        "exposure_factor": factor,
        "missing_exif": missing,
        "camera": e.camera,
        "lens": e.lens,
        "focal_mm": e.focal_mm,
    })
}

// ---------------------------------------------------------------------------
// Vignette estimation
// ---------------------------------------------------------------------------

fn round_n(v: f64, n: usize) -> f64 {
    format!("{:.*}", n, v).parse::<f64>().unwrap_or(v)
}

pub fn detect_dark_border(lin: &[f32], w: usize, h: usize, t: &Tuning) -> (i64, i64, i64, i64) {
    let mut col_mean = vec![0.0f64; w];
    let mut row_mean = vec![0.0f64; h];
    for y in 0..h {
        let mut row_sum = 0.0f64;
        for x in 0..w {
            let i = (y * w + x) * 3;
            let luma = (lin[i] as f64 + lin[i + 1] as f64 + lin[i + 2] as f64) / 3.0;
            let lf = luma as f32 as f64;
            row_sum += lf;
            col_mean[x] += lf;
        }
        row_mean[y] = row_sum / w as f64;
    }
    for c in &mut col_mean {
        *c /= h as f64;
    }
    let border_pad = ((w as f64 * t.border_pad_frac).round_ties_even() as i64).max(1);
    let max_w = (w as f64 * t.border_max_frac) as i64;
    let max_h = (h as f64 * t.border_max_frac) as i64;
    let scan = |profile: Vec<f64>, limit: i64| -> i64 {
        let lim = limit.max(0) as usize;
        let mut n = 0i64;
        for &v in profile.iter().take(lim) {
            if v >= t.border_dark_thr {
                break;
            }
            n += 1;
        }
        if n > 0 { (n + border_pad).min(limit) } else { 0 }
    };
    let rev_col: Vec<f64> = col_mean.iter().rev().cloned().collect();
    let rev_row: Vec<f64> = row_mean.iter().rev().cloned().collect();
    (
        scan(col_mean, max_w),
        scan(row_mean, max_h),
        scan(rev_col, max_w),
        scan(rev_row, max_h),
    )
}

fn fit_vignette(radii: &[f64], targets: &[f64]) -> ((f64, f64, f64), f64) {
    let loss = |p: (f64, f64, f64)| -> f64 {
        let mut s = 0.0f64;
        for (r, t) in radii.iter().zip(targets.iter()) {
            let d = params::vignette_spline(*r, p.0, p.1, p.2) - *t;
            s += d * d;
        }
        (s / radii.len().max(1) as f64).sqrt()
    };
    let mut best = (0.0f64, 0.5f64, 0.5f64);
    let mut best_l = loss(best);
    let linspace = |a: f64, b: f64, n: usize| -> Vec<f64> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let x = if i + 1 == n { b } else { a + (b - a) * (i as f64) / ((n - 1) as f64) };
            v.push(x);
        }
        v
    };
    let mut grids: [Vec<f64>; 3] = [
        linspace(0.0, 1.0, 11),
        linspace(0.0, 1.0, 11),
        linspace(0.0, 1.0, 11),
    ];
    for _round in 0..3 {
        for &s in &grids[0] {
            for &rad in &grids[1] {
                for &st in &grids[2] {
                    let p = (s, rad, st);
                    let l = loss(p);
                    if l < best_l {
                        best = p;
                        best_l = l;
                    }
                }
            }
        }
        let vals = [best.0, best.1, best.2];
        for (g, v) in grids.iter_mut().zip(vals.iter()) {
            *g = linspace(v - 0.1, v + 0.1, 9)
                .into_iter()
                .map(|x| x.clamp(0.0, 1.0))
                .collect();
        }
    }
    ((round_n(best.0, 4), round_n(best.1, 4), round_n(best.2, 4)), best_l)
}

fn fit_vignette_profile(
    r_centers: &[f64],
    envs: &[f64],
    used: usize,
    t: &Tuning,
) -> (Option<Vignette>, Value) {
    let center_envs: Vec<f64> = r_centers
        .iter()
        .zip(envs.iter())
        .filter(|(r, _)| **r < t.vig_peak_center_frac)
        .map(|(_, e)| *e)
        .collect();
    let env_ref = if center_envs.is_empty() {
        envs[0]
    } else {
        center_envs.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    };
    let targets_all: Vec<f64> = envs.iter().map(|e| (env_ref / *e).max(1.0)).collect();
    let mut peak_i = 0usize;
    for (i, &v) in targets_all.iter().enumerate() {
        if v < targets_all[peak_i] {
            peak_i = i;
        }
    }
    let mut r_keep: Vec<f64> = r_centers[..=peak_i].to_vec();
    let mut t_keep: Vec<f64> = targets_all[..=peak_i].to_vec();
    let mut cm = targets_all[peak_i];
    for (r, tt) in r_centers[peak_i + 1..].iter().zip(targets_all[peak_i + 1..].iter()) {
        let tt = *tt;
        if tt < cm * t.vig_tail_cut_rel {
            break;
        }
        if let Some(&last) = t_keep.last() {
            if tt > last * t.vig_tail_jump_max {
                break;
            }
        }
        if tt > cm {
            cm = tt;
        }
        r_keep.push(*r);
        t_keep.push(tt);
    }
    if r_keep.len() < 6 {
        return (
            None,
            json!({"frames": used, "reason": "profile not vignette-like"}),
        );
    }
    let ((strength, radius, steepness), resid) = fit_vignette(&r_keep, &t_keep);
    let corner_mult = params::vignette_spline(1.0, strength, radius, steepness);
    let prof: Vec<Value> = r_keep
        .iter()
        .zip(t_keep.iter())
        .map(|(r, tt)| json!([round_n(*r, 3), round_n(*tt, 4)]))
        .collect();
    let info = json!({
        "frames": used,
        "bins": r_keep.len(),
        "residual": round_n(resid, 4),
        "corner_falloff": round_n(1.0 - 1.0 / corner_mult, 4),
        "profile": prof,
    });
    if strength < t.vig_min_strength {
        let mut obj = info.as_object().cloned().unwrap_or_default();
        obj.insert("reason".into(), Value::String("vignette negligible".into()));
        return (None, Value::Object(obj));
    }
    (Some(Vignette { strength, radius, steepness }), info)
}

struct VigItem {
    shape: (usize, usize),
    grid: (usize, usize),
    data: Vec<f32>,
}

struct PreloadedFrame {
    frame: imageio::LoadedFrame,
    border: (i64, i64, i64, i64),
}

type VigRaw<'a> = (&'a [f32], usize, usize, (i64, i64, i64, i64), Option<&'a [bool]>);

fn vignette_envelope(
    frames_raw: &[Option<VigRaw<'_>>],
    factors: &[f64],
    t: &Tuning,
) -> (Option<(Vec<f64>, Vec<f64>)>, usize, Option<&'static str>) {
    let mut items: Vec<VigItem> = Vec::new();
    for (fi, opt) in frames_raw.iter().enumerate() {
        let Some((lin, w, h, (l, tt, r, b), clip)) = *opt else { continue };
        let vig_inset = ((w as f64 * t.vig_inset_frac).round_ties_even() as i64).max(1);
        let vig_ds = ((w as f64 * t.vig_downsample_frac).round_ties_even() as i64).max(1) as usize;
        let y0 = tt + vig_inset;
        let y1 = h as i64 - b - vig_inset;
        let x0 = l + vig_inset;
        let x1 = w as i64 - r - vig_inset;
        if y1 <= y0 || x1 <= x0 {
            continue;
        }
        let factor = factors[fi].max(1e-12);
        let step_y = vig_ds;
        let step_x = vig_ds;
        let grid_w = (w + step_x - 1) / step_x;
        let grid_h = (h + step_y - 1) / step_y;
        let mut data = Vec::with_capacity(grid_w * grid_h);
        for gy in 0..grid_h {
            let y = gy * step_y;
            for gx in 0..grid_w {
                let x = gx * step_x;
                let mut valid = (y as i64) >= y0 && (y as i64) < y1 && (x as i64) >= x0 && (x as i64) < x1;
                if valid {
                    if let Some(cm) = clip {
                        if cm.get(y * w + x).copied().unwrap_or(false) {
                            valid = false;
                        }
                    }
                }
                if valid {
                    let idx = (y * w + x) * 3;
                    let luma = (lin[idx] as f64 + lin[idx + 1] as f64 + lin[idx + 2] as f64) / 3.0;
                    data.push((luma / factor) as f32);
                } else {
                    data.push(f32::NEG_INFINITY);
                }
            }
        }
        items.push(VigItem { shape: (h, w), grid: (grid_h, grid_w), data });
    }
    if items.is_empty() {
        return (None, 0, Some("too few frames"));
    }
    // most common (near) shape, ties earliest
    let mut uniq: Vec<(usize, usize)> = Vec::new();
    for it in &items {
        if !uniq.contains(&it.shape) {
            uniq.push(it.shape);
        }
    }
    let near = |a: (usize, usize), b: (usize, usize)| -> bool {
        (a.0 as f64 - b.0 as f64).abs() <= 0.02 * b.0 as f64
            && (a.1 as f64 - b.1 as f64).abs() <= 0.02 * b.1 as f64
    };
    let mut best_shape = uniq[0];
    let mut best_cnt = 0usize;
    for &s in &uniq {
        let cnt = items.iter().filter(|it| near(it.shape, s)).count();
        if cnt > best_cnt {
            best_cnt = cnt;
            best_shape = s;
        }
    }
    let grid = items
        .iter()
        .find(|it| it.shape == best_shape)
        .map(|it| it.grid)
        .unwrap();
    let mut acc: Option<Vec<f32>> = None;
    let mut used = 0usize;
    for it in &items {
        let ds: Vec<f32> = if it.shape == best_shape {
            it.data.clone()
        } else if near(it.shape, best_shape) {
            let (h1, w1) = it.grid;
            let (h2, w2) = grid;
            let mut out = Vec::with_capacity(h2 * w2);
            let ri: Vec<usize> = (0..h2)
                .map(|i| {
                    let v = ((i as f64 + 0.5) * h1 as f64 / h2 as f64) as usize;
                    v.min(h1.saturating_sub(1))
                })
                .collect();
            let ci: Vec<usize> = (0..w2)
                .map(|i| {
                    let v = ((i as f64 + 0.5) * w1 as f64 / w2 as f64) as usize;
                    v.min(w1.saturating_sub(1))
                })
                .collect();
            for &ry in &ri {
                for &cx in &ci {
                    out.push(it.data[ry * w1 + cx]);
                }
            }
            out
        } else {
            continue;
        };
        acc = Some(match acc {
            None => ds,
            Some(mut a) => {
                for i in 0..a.len() {
                    a[i] = a[i].max(ds[i]);
                }
                a
            }
        });
        used += 1;
    }
    if used < 2 || acc.is_none() {
        return (None, used, Some("too few frames"));
    }
    let acc = acc.unwrap();
    let (h, w) = best_shape;
    let (hh, ww) = grid;
    let vig_ds = ((w as f64 * t.vig_downsample_frac).round_ties_even() as i64).max(1) as f64;
    let cx = (w as f64 - 1.0) / 2.0;
    let cy = (h as f64 - 1.0) / 2.0;
    let diag = cx.hypot(cy);
    let mut r_centers = Vec::new();
    let mut envs = Vec::new();
    let nb = t.vig_bins.max(1);
    for k in 0..nb {
        let mut vals: Vec<f64> = Vec::new();
        let lo = k as f64 / nb as f64;
        let hi = (k + 1) as f64 / nb as f64;
        for gy in 0..hh {
            let yy = gy as f64 * vig_ds;
            for gx in 0..ww {
                let v = acc[gy * ww + gx];
                if !v.is_finite() {
                    continue;
                }
                let xx = gx as f64 * vig_ds;
                let rad = (xx - cx).hypot(yy - cy) / diag;
                if rad >= lo && rad < hi {
                    vals.push(v as f64);
                }
            }
        }
        if vals.len() < t.vig_min_bin_samples {
            continue;
        }
        let env = params::percentile(&mut vals, t.vig_profile_pct);
        if env <= 0.0 {
            continue;
        }
        r_centers.push((k as f64 + 0.5) / nb as f64);
        envs.push(env);
    }
    if r_centers.len() < 6 {
        return (None, used, Some("too few radial bins"));
    }
    (Some((r_centers, envs)), used, None)
}

fn estimate_vignette(
    image_paths: &[PathBuf],
    exif: &std::collections::HashMap<String, Exif>,
    t: &Tuning,
    on_frame: Option<&(dyn Fn() + Sync)>,
) -> (Option<Vignette>, Value, bool, Vec<Result<PreloadedFrame, String>>) {
    // decode every frame uncorrected for the envelope; keep the decoded frames
    // so stage A can apply the vignette without reading/decoding every export a
    // second time
    let factors: Vec<f64> = image_paths
        .iter()
        .map(|p| {
            let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let e = exif.get(&stem).cloned().unwrap_or_default();
            exposure_factor(&e).0
        })
        .collect();
    let prof = std::env::var("NEGA_PROFILE").ok().as_deref() == Some("1");
    let t_dec = Instant::now();
    let dec_border_ns = AtomicU64::new(0);
    let pre: Vec<Result<PreloadedFrame, String>> = image_paths
        .par_iter()
        .map(|p| {
            let tb = Instant::now();
            let out = match imageio::load_frame(p, None, None) {
                Ok(lf) => {
                    let b = detect_dark_border(&lf.lin, lf.width, lf.height, t);
                    Ok(PreloadedFrame { frame: lf, border: b })
                }
                Err(e) => Err(e.to_string()),
            };
            dec_border_ns.fetch_add(tb.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if let Some(cb) = on_frame {
                cb();
            }
            out
        })
        .collect();
    if prof {
        println!("PROFILE|vignette_decode_border_sum|{:.3}s", dec_border_ns.load(Ordering::Relaxed) as f64 / 1e9);
        let ip = &imageio::IMAGE_PROF_NS;
        println!(
            "PROFILE|image_sub|decode {:.3}s icc {:.3}s color {:.3}s clip {:.3}s",
            ip[0].load(Ordering::Relaxed) as f64 / 1e9,
            ip[1].load(Ordering::Relaxed) as f64 / 1e9,
            ip[2].load(Ordering::Relaxed) as f64 / 1e9,
            ip[3].load(Ordering::Relaxed) as f64 / 1e9,
        );
        println!("PROFILE|vignette_decode_wall|{:.3}s", t_dec.elapsed().as_secs_f64());
    }
    let t_env = Instant::now();
    let raw: Vec<Option<VigRaw>> = pre
        .iter()
        .map(|r| {
            r.as_ref().ok().map(|p| {
                (
                    p.frame.lin.as_slice(),
                    p.frame.width,
                    p.frame.height,
                    p.border,
                    p.frame.clip_mask.as_deref(),
                )
            })
        })
        .collect();
    let (env, used, reason) = vignette_envelope(&raw, &factors, t);
    if prof {
        println!("PROFILE|vignette_envelope|{:.3}s", t_env.elapsed().as_secs_f64());
    }
    if let Some((r, e)) = env {
        let t_fit = Instant::now();
        let (vig, info) = fit_vignette_profile(&r, &e, used, t);
        if prof {
            println!("PROFILE|vignette_fit|{:.3}s", t_fit.elapsed().as_secs_f64());
        }
        if vig.is_some() {
            return (vig, info, false, pre);
        }
        let reason = info
            .get("reason")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        let (vig, info, def) = vignette_fallback(&info, &reason, camera_scan(image_paths, exif));
        return (vig, info, def, pre);
    }
    let reason = reason.unwrap_or("?");
    let (vig, info, def) =
        vignette_fallback(&json!({"frames": used, "reason": reason}), reason, camera_scan(image_paths, exif));
    (vig, info, def, pre)
}

fn camera_scan(image_paths: &[PathBuf], exif: &std::collections::HashMap<String, Exif>) -> bool {
    for p in image_paths {
        let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        if let Some(e) = exif.get(&stem) {
            if e.exposure_s.unwrap_or(0.0) > 0.0 {
                return true;
            }
        }
    }
    false
}

fn vignette_fallback(info: &Value, reason: &str, camera: bool) -> (Option<Vignette>, Value, bool) {
    let mut obj = info.as_object().cloned().unwrap_or_default();
    if camera {
        let vig = Vignette { strength: 0.525, radius: 0.05, steepness: 0.375 };
        obj.insert("default".into(), json!(true));
        obj.insert("fit_reason".into(), json!(reason));
        (Some(vig), Value::Object(obj), true)
    } else {
        obj.insert("default".into(), json!(false));
        obj.insert("fit_reason".into(), json!(reason));
        obj.insert("no_camera".into(), json!(true));
        (None, Value::Object(obj), false)
    }
}

// ---------------------------------------------------------------------------
// Lens params blob
// ---------------------------------------------------------------------------

const LENS_TEMPLATE_HEX: &str = "0100000007000000000000000000803f0000803f0000704200009041bbe2403e010000004e696b6f6e2044373530000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000004e696b6f6e2041462d53204d6963726f204e696b6b6f722036306d6d20662f322e3847204544000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000803f0000803f0000803f0000803f0000803f0000803f0000803f000000000000803f010000008941403ff0a7c63d0000003f0000000000000000";

fn lens_params_raw(vig: &Vignette) -> Vec<u8> {
    let mut raw = params::hex_decode(LENS_TEMPLATE_HEX).unwrap_or_default();
    if raw.len() >= 4 {
        let flags = i32::from_le_bytes(raw[4..8].try_into().unwrap());
        raw[4..8].copy_from_slice(&(flags & !2i32).to_le_bytes());
    }
    if raw.len() >= 348 {
        raw[336..340].copy_from_slice(&(vig.strength as f32).to_le_bytes());
        raw[340..344].copy_from_slice(&(vig.radius as f32).to_le_bytes());
        raw[344..348].copy_from_slice(&(vig.steepness as f32).to_le_bytes());
    }
    raw
}

fn lens_params_gz(vig: &Vignette) -> String {
    let raw = lens_params_raw(vig);
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    let _ = enc.write_all(&raw);
    let compressed = enc.finish().unwrap_or_default();
    let ratio = (raw.len() / compressed.len().max(1) + 1).min(99);
    format!("gz{:02}{}", ratio, base64::engine::general_purpose::STANDARD.encode(&compressed))
}

// ---------------------------------------------------------------------------
// Frame state
// ---------------------------------------------------------------------------

struct Frame {
    stem: String,
    path: String,
    error: Option<String>,
    width: usize,
    height: usize,
    exif_val: Value,
    factor: f64,
    loaded: Option<imageio::LoadedFrame>,
    fbn: Option<FramePixels>,
    film_stock: i32,
    border: Option<[i64; 4]>,
    crop_item: Option<crop_nn::CropItem>,
    crop_nn: Option<Value>,
    dmin: Option<[f64; 3]>,
    _dmin_base: Option<[f64; 3]>,
    bw_neutral: Option<Value>,
    wb_low: Option<[f64; 3]>,
    wb_high: Option<[f64; 3]>,
    params: Option<Params>,
    params_hex: Option<String>,
    inversion_nn: Option<Value>,
    orientation_nn: Option<Value>,
    time_a: f64,
    time_crop: f64,
    time_b: f64,
    banding: Vec<Band>,
    band_profile: Option<banding_analysis::FrameProfile>,
    source_16bit_tiff: bool,
}

fn clamp_dmin(v: f64) -> f64 {
    v.max(params::DMIN_RANGE.0).min(params::DMIN_RANGE.1)
}

fn dmin_for_frame(winner_rgb: [f64; 3], winner_factor: f64, frame_factor: f64) -> [f64; 3] {
    let scale = frame_factor / winner_factor;
    [clamp_dmin(winner_rgb[0] * scale), clamp_dmin(winner_rgb[1] * scale), clamp_dmin(winner_rgb[2] * scale)]
}

// A film base is the unexposed, lightest part of the negative: no real film
// pixel can be CLEARER than it. A stale saved override (seeded from an old
// durable sidecar) can sit below the roll's own pixels and then the NN crop
// gives up on the roll (roll 2205-07-1, 2026-12-25: 36 of 40 frames failed).
// Reject an override that more than BASE_OVERRIDE_MAX_BRIGHTER_FRAC of the
// roll's pixels (median frame) exceed — the same rule as Python
// auto_negadoctor.base_override_brighter_frac.
pub const BASE_OVERRIDE_BRIGHTER_TOL: f64 = 1.05;
pub const BASE_OVERRIDE_MAX_BRIGHTER_FRAC: f64 = 0.20;

fn base_override_brighter_frac(frames: &[Frame], rgb: [f64; 3], fac: f64) -> Option<f64> {
    let vals: Vec<f64> = frames
        .par_iter()
        .filter_map(|fr| {
            if fr.error.is_some() {
                return None;
            }
            let lf = fr.loaded.as_ref()?;
            let (w, h) = (lf.width, lf.height);
            let longest = w.max(h);
            let small: Vec<f32>;
            let (sw, sh, data): (usize, usize, &[f32]) = if longest > 800 {
                let s = 800.0 / longest as f64;
                let dw = ((w as f64 * s).round()).max(1.0) as usize;
                let dh = ((h as f64 * s).round()).max(1.0) as usize;
                small = film_base::area_resize(&lf.lin, w, h, 3, dw, dh);
                (dw, dh, &small)
            } else {
                (w, h, &lf.lin)
            };
            let dmin = dmin_for_frame(rgb, fac, fr.factor);
            let thr = [
                dmin[0] * BASE_OVERRIDE_BRIGHTER_TOL,
                dmin[1] * BASE_OVERRIDE_BRIGHTER_TOL,
                dmin[2] * BASE_OVERRIDE_BRIGHTER_TOL,
            ];
            let total = sw * sh;
            if total == 0 {
                return None;
            }
            let mut n = 0usize;
            for i in 0..total {
                if data[i * 3] as f64 > thr[0]
                    || data[i * 3 + 1] as f64 > thr[1]
                    || data[i * 3 + 2] as f64 > thr[2]
                {
                    n += 1;
                }
            }
            Some(n as f64 / total as f64)
        })
        .collect();
    if vals.is_empty() {
        return None;
    }
    let mut v = vals;
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(v[v.len() / 2])
}

fn normalize_wb(wb: [f64; 3], kind: &str) -> [f64; 3] {
    let m = if kind == "shadows" {
        wb[0].max(wb[1]).max(wb[2])
    } else {
        wb[0].min(wb[1]).min(wb[2])
    };
    let denom = m.max(params::THR);
    let f = |v: f64| (v / denom).max(params::WB_RANGE.0).min(params::WB_RANGE.1);
    [f(wb[0]), f(wb[1]), f(wb[2])]
}

fn frame_constants(t: &Tuning) -> Value {
    let default_tuning = vec![
        json!(t.border_dark_thr),
        json!(t.border_max_frac),
        json!(t.border_pad_frac),
        json!(t.crop_nn_model),
        json!(t.crop_nn_model_bw),
        json!(t.film_base_nn_model),
        json!(t.inversion_nn_model),
        json!(t.orientation_nn_model),
        json!(t.vig_downsample_frac),
        json!(t.vig_inset_frac),
        json!(t.vig_bins),
        json!(t.vig_profile_pct),
        json!(t.vig_min_bin_samples),
        json!(t.vig_min_strength),
        json!(t.vig_peak_center_frac),
        json!(t.vig_tail_cut_rel),
        json!(t.vig_tail_jump_max),
    ];
    let tunable = vec![
        "BORDER_DARK_THR", "BORDER_MAX_FRAC", "BORDER_PAD_FRAC",
        "CROP_NN_MODEL", "CROP_NN_MODEL_BW", "FILM_BASE_NN_MODEL",
        "INVERSION_NN_MODEL", "ORIENTATION_NN_MODEL",
        "VIG_DOWNSAMPLE_FRAC", "VIG_INSET_FRAC", "VIG_BINS", "VIG_PROFILE_PCT",
        "VIG_MIN_BIN_SAMPLES", "VIG_MIN_STRENGTH", "VIG_PEAK_CENTER_FRAC",
        "VIG_TAIL_CUT_REL", "VIG_TAIL_JUMP_MAX",
    ];
    let mut m = Map::new();
    let mut ins = |k: &str, v: Value| {
        m.insert(k.to_string(), v);
    };
    ins("BORDER_DARK_THR", json!(t.border_dark_thr));
    ins("BORDER_MAX_FRAC", json!(t.border_max_frac));
    ins("BORDER_PAD_FRAC", json!(t.border_pad_frac));
    ins("BASE_OVERRIDE_BRIGHTER_TOL", json!(BASE_OVERRIDE_BRIGHTER_TOL));
    ins("BASE_OVERRIDE_MAX_BRIGHTER_FRAC", json!(BASE_OVERRIDE_MAX_BRIGHTER_FRAC));
    ins("BW_FIT_STRIDE_FRAC", json!(0.003));
    ins("BW_MODES", json!(["auto", "on", "off"]));
    ins("CLIP_BUDGET", json!(0.003));
    ins("CLIP_SRGB_THR", json!(0.97));
    ins("CROP_NN_MODEL", json!(t.crop_nn_model));
    ins("CROP_NN_MODEL_BW", json!(t.crop_nn_model_bw));
    ins("DEFAULT_TUNING", Value::Array(default_tuning));
    ins("FILM_BASE_NN_MODEL", json!(t.film_base_nn_model));
    ins("HIGHLIGHT_PCT", json!(99.9));
    ins("INVERSION_NN_MODEL", json!(t.inversion_nn_model));
    ins("LENS_MODFLAGS_OFFSET", json!(4));
    ins("LENS_MODFLAG_VIGNETTING", json!(2));
    ins("LENS_V_OFFSET", json!(336));
    ins("MASK_BORDER", json!(2));
    ins("MASK_USED", json!(0));
    ins("ORIENTATION_NN_MODEL", json!(t.orientation_nn_model));
    ins("PRINT_TUNE_SUBSAMPLE_FRAC", json!(0.003));
    ins("VIG_BINS", json!(t.vig_bins));
    ins("VIG_DOWNSAMPLE_FRAC", json!(t.vig_downsample_frac));
    ins("VIG_INSET_FRAC", json!(t.vig_inset_frac));
    ins("VIG_MIN_BIN_SAMPLES", json!(t.vig_min_bin_samples));
    ins("VIG_MIN_STRENGTH", json!(t.vig_min_strength));
    ins("VIG_PEAK_CENTER_FRAC", json!(t.vig_peak_center_frac));
    ins("VIG_PROFILE_PCT", json!(t.vig_profile_pct));
    ins("VIG_SHAPE_TOL", json!(0.02));
    ins("VIG_TAIL_CUT_REL", json!(t.vig_tail_cut_rel));
    ins("VIG_TAIL_JUMP_MAX", json!(t.vig_tail_jump_max));
    ins("_BANDING_CACHE_MAX", json!(4));
    ins("_FRAME_CACHE", json!(true));
    ins("_PROC_WORKERS_ENV", json!(0));
    ins("_PROG_W_A", json!(1.0));
    ins("_PROG_W_B1", json!(0.02));
    ins("_PROG_W_B2", json!(0.06));
    ins("_PROG_W_CROP", json!(2.4));
    ins("_PROG_W_ORIENT", json!(0.25));
    ins("_PROG_W_PREFIX", json!(1.9));
    ins("_PROG_W_TOTAL", json!(4.379999999999999));
    ins("_PROG_W_VIG", json!(0.9));
    ins("_TUNABLE_NAMES", json!(tunable));
    Value::Object(m)
}

/// Progress callback: `(done, total)` in the same weighted units Python's
/// `_Progress` reports (`PROGRESS|done|total` for the Lua foreground bar).
pub type ProgressCb = Arc<dyn Fn(u64, u64) + Send + Sync>;

pub struct AnalyzeOptions {
    pub preset: Option<String>,
    pub bw_mode: String,
    pub base_override: Option<Value>,
    pub wall_time_s: Option<f64>,
    /// Optional tuning-field overrides (JSON keys as in a preset, e.g.
    /// `{"INVERSION_NN_MODEL": "..."}`) applied after resolving the preset.
    pub tuning_overrides: Option<Value>,
    /// Optional weighted progress callback (per-frame stage ticks, like Python).
    pub progress: Option<ProgressCb>,
}

// Per-frame/global wall-cost weights in millisecond-scale units, calibrated
// to the current Rust pipeline speeds (camera scans vs film-scanner rolls),
// so the progress bar advances ~uniformly in time.
const PROG_W_B1: u64 = 2;
const PROG_W_FILM_BASE: u64 = 160;
const PROG_W_MODEL_LOAD: u64 = 110;
const PROG_W_SUMMARIES: u64 = 180;
const PROG_W_FILM_TYPE_CAMERA: u64 = 1000;
const PROG_W_FILM_TYPE_SCANNER: u64 = 2100;

struct Progress {
    cb: Option<ProgressCb>,
    done: AtomicU64,
    total: u64,
}

impl Progress {
    fn new(cb: Option<ProgressCb>, total: u64) -> Self {
        Self { cb, done: AtomicU64::new(0), total }
    }
    fn tick(&self, units: u64) {
        let d = self.done.fetch_add(units, Ordering::SeqCst) + units;
        if let Some(cb) = &self.cb {
            cb(d.min(self.total), self.total);
        }
    }
    fn emit(&self) {
        if let Some(cb) = &self.cb {
            cb(self.done.load(Ordering::SeqCst).min(self.total), self.total);
        }
    }
}

pub struct AnalyzeOutput {
    pub frames_ok: usize,
    pub frames_err: usize,
    pub wall_time_s: f64,
    /// Set when a saved/explicit film-base override was ignored as impossible
    /// (darker than the roll's own pixels); the run used the automatic base.
    pub base_override_rejected: Option<Value>,
}

fn read_saved_base_override(dir: &Path) -> Option<Value> {
    let Ok(rd) = std::fs::read_dir(dir) else { return None };
    let mut files: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|s| s.to_str()).map(|s| s.ends_with("_annotations.json")).unwrap_or(false))
        .collect();
    files.sort();
    for p in files {
        let Ok(text) = std::fs::read_to_string(&p) else { continue };
        let Ok(data) = serde_json::from_str::<Value>(&text) else { continue };
        let Some(gb) = data.get("global_base") else { continue };
        if gb.is_null() {
            continue;
        }
        let Some(rgb) = gb.get("winner_rgb").and_then(|v| v.as_array()) else { continue };
        let Some(fac) = gb.get("winner_factor").and_then(|v| v.as_f64()) else { continue };
        if rgb.len() < 3 {
            continue;
        }
        let r: Vec<f64> = rgb.iter().take(3).filter_map(|v| v.as_f64()).collect();
        if r.len() != 3 || !(fac > 0.0) || !r.iter().all(|v| *v > 0.0) {
            continue;
        }
        let stem = data
            .get("stem")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                name.trim_end_matches("_annotations.json").to_string()
            });
        return Some(json!({"source_stem": stem, "winner_rgb": r, "winner_factor": fac}));
    }
    None
}

/// Port of Python `process_roll` + `write_results` + `write_debug_sessions`.
pub fn run_analyze(image_paths: &[PathBuf], output_dir: &Path, opts: &AnalyzeOptions) -> Result<AnalyzeOutput> {
    let t0 = Instant::now();
    let prof = std::env::var("NEGA_PROFILE").ok().as_deref() == Some("1");
    macro_rules! mark {
        ($label:expr, $since:expr) => {
            if prof {
                println!("PROFILE|{}|{:.3}s", $label, $since.elapsed().as_secs_f64());
            }
        };
    }
    let mut preset = resolve_preset(opts.preset.as_deref())?;
    if let Some(ov) = opts.tuning_overrides.as_ref() {
        walk_tuning(&mut preset.tuning, ov);
    }
    let t = &preset.tuning;
    let bw_mode = if ["auto", "on", "off"].contains(&opts.bw_mode.as_str()) {
        opts.bw_mode.as_str()
    } else {
        "auto"
    };
    mark!("preset", t0);
    let exif_map = parse_exif_params(&output_dir.join("exif_params.txt"));
    let camera = camera_scan(image_paths, &exif_map);
    let mut scan_dirs: Vec<PathBuf> = Vec::new();
    let mut stem_to_src: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    if !camera {
        let mut dir_set = std::collections::BTreeSet::new();
        for p in image_paths {
            if let Some(par) = p.parent() {
                dir_set.insert(par.to_string_lossy().to_string());
            }
        }
        scan_dirs = dir_set.into_iter().map(PathBuf::from).collect();
        for d in &scan_dirs {
            let parsed = crate::session::parse_source_paths(&d.join("source_paths.txt"));
            for (k, v) in parsed {
                stem_to_src.insert(k, v);
            }
        }
    }
    let n_frames = image_paths.len() as u64;
    let (w_vig, w_a, w_crop, w_b2, w_orient, w_film_type) = if camera {
        (60u64, 38u64, 199u64, 9u64, 93u64, PROG_W_FILM_TYPE_CAMERA)
    } else {
        (80u64, 90u64, 234u64, 12u64, 106u64, PROG_W_FILM_TYPE_SCANNER)
    };
    let w_b2 = w_b2 + if !t.orientation_nn_model.is_empty() { w_orient } else { 0 };
    // film-scanner rolls also run the (network-bound) scanner-banding stage;
    // give it a real share of the progress budget and tick through its work
    let band_units = if !camera { banding_analysis::progress_units(image_paths.len()) } else { 0 };
    let global_units = w_film_type + PROG_W_FILM_BASE + PROG_W_MODEL_LOAD + PROG_W_SUMMARIES;
    let total_units =
        (w_vig + w_a + w_crop + PROG_W_B1 + w_b2) * n_frames + global_units + band_units;
    let prog = Arc::new(Progress::new(opts.progress.clone(), total_units));
    let band_prog: Option<Arc<banding_analysis::BandProgress>> = if !camera {
        let p2 = prog.clone();
        let cb: Arc<dyn Fn(u64) + Send + Sync> = Arc::new(move |u| p2.tick(u));
        Some(Arc::new(banding_analysis::BandProgress::new(Some(cb), band_units)))
    } else {
        None
    };
    // ---- Stage 0: roll-wide vignette ----
    let t_stage = Instant::now();
    let on_vig = || prog.tick(w_vig);
    let (vig, vig_info, _default_vig, preloaded) =
        estimate_vignette(image_paths, &exif_map, t, Some(&on_vig));
    mark!("vignette", t_stage);

    // ---- Stage A: vignette-correct the preloaded frames + frame pixels ----
    let t_stage = Instant::now();
    let want_pixels = !t.film_base_nn_model.is_empty() || bw_mode == "auto";
    // one vignette field per frame shape (all frames of a roll usually share it)
    let vig_fields: std::collections::HashMap<(usize, usize), Vec<f32>> = match vig.as_ref() {
        Some(v) if v.strength > 0.0 => {
            let mut shapes: Vec<(usize, usize)> = Vec::new();
            for r in &preloaded {
                if let Ok(p) = r {
                    let k = (p.frame.width, p.frame.height);
                    if !shapes.contains(&k) {
                        shapes.push(k);
                    }
                }
            }
            shapes
                .into_iter()
                .map(|(w, h)| ((w, h), params::vignette_field(h, w, v)))
                .collect()
        }
        _ => std::collections::HashMap::new(),
    };
    let pa_vig = AtomicU64::new(0);
    let pa_px = AtomicU64::new(0);
    let frames: Vec<Frame> = preloaded
        .into_par_iter()
        .enumerate()
        .map(|(i, pre)| {
            let p = &image_paths[i];
            let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let ta = Instant::now();
            let e = exif_map.get(&stem).cloned().unwrap_or_default();
            let (factor, missing) = exposure_factor(&e);
            let mut fr = Frame {
                stem: stem.clone(),
                path: p.to_string_lossy().to_string(),
                error: None,
                width: 0,
                height: 0,
                exif_val: exif_json(&e, factor, missing),
                factor,
                loaded: None,
                fbn: None,
                film_stock: 1,
                border: None,
                crop_item: None,
                crop_nn: None,
                dmin: None,
                _dmin_base: None,
                bw_neutral: None,
                wb_low: None,
                wb_high: None,
                params: None,
                params_hex: None,
                inversion_nn: None,
                orientation_nn: None,
                time_a: 0.0,
                time_crop: 0.0,
                time_b: 0.0,
                banding: Vec::new(),
                band_profile: None,
                source_16bit_tiff: false,
            };
            match pre {
                Ok(pre) => {
                    let mut lf = pre.frame;
                    let tv = Instant::now();
                    if let Some(field) = vig_fields.get(&(lf.width, lf.height)) {
                        imageio::apply_vignette_field(&mut lf.lin, lf.width, lf.height, field);
                    }
                    pa_vig.fetch_add(tv.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    fr.width = lf.width;
                    fr.height = lf.height;
                    fr.source_16bit_tiff = lf.source_16bit_tiff;
                    if want_pixels {
                        let tp = Instant::now();
                        fr.fbn = Some(film_base::frame_pixels(&lf.lin, lf.width, lf.height, factor));
                        pa_px.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    if !camera {
                        fr.band_profile = banding_analysis::frame_profile(&lf.lin, lf.width, lf.height);
                    }
                    fr.loaded = Some(lf);
                }
                Err(e) => {
                    fr.error = Some(e);
                }
            }
            fr.time_a = ta.elapsed().as_secs_f64();
            prog.tick(w_a);
            fr
        })
        .collect();
    if prof {
        println!("PROFILE|stage_a_vignette_sum|{:.3}s", pa_vig.load(Ordering::Relaxed) as f64 / 1e9);
        println!("PROFILE|stage_a_frame_pixels_sum|{:.3}s", pa_px.load(Ordering::Relaxed) as f64 / 1e9);
    }
    mark!("stage_a_decode", t_stage);
    let mut frames = frames;
    let n16 = frames
        .iter()
        .filter(|f| f.error.is_none() && f.source_16bit_tiff)
        .count();
    if n16 > 0 {
        println!(
            "WARNING: {n16} frame(s) are 16-bit TIFF - the pipeline was clamped at 1.0 and the film base's R channel is clipped. Reload auto_negadoctor.lua in darktable so exports use 32-bit float TIFF."
        );
    }

    // ---- scanner banding (film-scanner rolls, specs/12) ----
    let t_stage = Instant::now();
    let mut band_roll: Option<Value> = None;
    if !camera {
        let good_idx: Vec<usize> = frames.iter().enumerate().filter(|(_, f)| f.error.is_none()).map(|(i, _)| i).collect();
        let profiles: Vec<(String, Option<banding_analysis::FrameProfile>)> = good_idx
            .iter()
            .map(|&i| (frames[i].stem.clone(), frames[i].band_profile.take()))
            .collect();
        for fr in frames.iter_mut() {
            fr.band_profile = None;
        }
        let bp = band_prog.as_ref().unwrap();
        let band_res = banding_analysis::scanner_banding(&profiles, &stem_to_src, &scan_dirs, Some(bp.as_ref()));
        if let Some(res) = band_res {
            for fr in frames.iter_mut() {
                if fr.error.is_none() {
                    if let Some(bands) = res.per_stem.get(&fr.stem) {
                        if !bands.is_empty() {
                            if let Some(lf) = fr.loaded.as_mut() {
                                banding::apply_export(&mut lf.lin, lf.width, lf.height, bands, None);
                            }
                            fr.banding = bands.clone();
                        }
                    }
                }
                bp.tick(banding_analysis::PROG_APPLY);
            }
            band_roll = Some(res.summary);
        }
        bp.finish();
    }
    mark!("scanner_banding", t_stage);
    let t_stage = Instant::now();

    // ---- global film base: film type + NN ----
    let mut bw_active = bw_mode == "on";
    let mut cells: Option<film_base::RollCells> = None;
    let mut film_type: Option<Value> = None;

    // take frame pixels for the film-base roll prediction
    let mut fps: Vec<FramePixels> = Vec::new();
    let mut fps_idx: Vec<usize> = Vec::new();
    for (i, fr) in frames.iter_mut().enumerate() {
        if fr.error.is_some() {
            continue;
        }
        if let Some(fp) = fr.fbn.take() {
            fps.push(fp);
            fps_idx.push(i);
        }
    }
    if bw_mode == "auto" && !fps.is_empty() {
        match film_base::roll_cells(&fps) {
            Ok(c) => {
                let (is_bw, med) = film_base::film_type(&c);
                let ft_med = round_n(med, 4);
                film_type = Some(json!({
                    "median_rg": ft_med,
                    "threshold": film_base::BW_RG_MAX,
                    "bw": is_bw,
                }));
                if is_bw {
                    bw_active = true;
                }
                cells = Some(c);
            }
            Err(e) => {
                film_type = Some(json!({
                    "error": e.to_string(),
                    "fallback": "colour assumed",
                    "bw": false,
                }));
                bw_active = false;
            }
        }
    }

    mark!("film_type", t_stage);
    prog.tick(w_film_type);
    let t_stage = Instant::now();
    let mut base_nn: Option<Value> = None;
    let mut winner_stem: Option<String> = None;
    let mut winner_rgb: Option<[f64; 3]> = None;
    let mut winner_factor: Option<f64> = None;
    let mut winner_rect: Option<Vec<i64>> = None;
    let mut ignored_frames: Vec<String> = Vec::new();
    if !t.film_base_nn_model.is_empty() {
        if fps.is_empty() {
            base_nn = Some(json!({"model": t.film_base_nn_model, "error": "no frame pixels"}));
        } else {
            // A neutral reference frame on a COLOUR roll (a lightfield /
            // light-box shot through the empty scanner: no orange film mask)
            // cannot be the film base: drop it from the prediction and rebuild
            // the cells over the film frames only (roll 2103-1).
            if !bw_active {
                let skip = film_base::non_film_frame_mask(&fps, false);
                if skip.iter().any(|&b| b) {
                    let old_fps = std::mem::take(&mut fps);
                    let old_idx = std::mem::take(&mut fps_idx);
                    let mut kept_fps = Vec::with_capacity(old_fps.len());
                    let mut kept_idx = Vec::with_capacity(old_idx.len());
                    for ((fp, fi), &b) in old_fps.into_iter().zip(old_idx).zip(skip.iter()) {
                        if b {
                            ignored_frames.push(frames[fi].stem.clone());
                        } else {
                            kept_fps.push(fp);
                            kept_idx.push(fi);
                        }
                    }
                    println!(
                        "Film base: ignoring {} non-film frame(s) without the colour film's orange mask: {}",
                        ignored_frames.len(),
                        ignored_frames.join(", ")
                    );
                    fps = kept_fps;
                    fps_idx = kept_idx;
                    cells = None;
                }
            }
            match film_base::get_model(&t.film_base_nn_model, Some(output_dir)) {
                Err(e) => {
                    base_nn = Some(json!({"model": t.film_base_nn_model, "error": e.to_string()}));
                }
                Ok(model) => {
                    let stems: Vec<String> = fps_idx.iter().map(|&i| frames[i].stem.clone()).collect();
                    let factors: Vec<f64> = fps_idx.iter().map(|&i| frames[i].factor).collect();
                    match model.predict_roll(&fps, &stems, &factors, bw_active, cells.as_ref()) {
                        Ok(pred) => {
                            let wi = pred.winner_index;
                            let fi = fps_idx[wi];
                            let fp = &fps[wi];
                            let mask = film_base::base_mask(fp, pred.rgb_norm, 0.02);
                            let rect: Option<Vec<i64>> = if mask.iter().any(|&b| b) {
                                film_base::largest_mask_rect(&mask, fp.canon_w, fp.canon_h).map(|((cx, cy, cw, ch), _a)| {
                                    let sx = frames[fi].width as f64 / fp.canon_w as f64;
                                    let sy = frames[fi].height as f64 / fp.canon_h as f64;
                                    vec![
                                        (cx as f64 * sx).round_ties_even() as i64,
                                        (cy as f64 * sy).round_ties_even() as i64,
                                        ((cw as f64 * sx).round_ties_even() as i64).max(1),
                                        ((ch as f64 * sy).round_ties_even() as i64).max(1),
                                    ]
                                })
                            } else {
                                None
                            };
                            winner_stem = Some(pred.winner_stem.clone());
                            winner_rgb = Some(pred.winner_rgb);
                            winner_factor = Some(pred.winner_factor);
                            winner_rect = rect.clone();
                            let mut rec = json!({
                                "rgb_norm": pred.rgb_norm,
                                "winner_stem": pred.winner_stem,
                                "winner_factor": pred.winner_factor,
                                "winner_rgb": pred.winner_rgb,
                                "mass": pred.mass,
                                "cells": pred.cells_count,
                                "model": pred.model,
                                "rect": rect,
                                "bw": bw_active,
                            });
                            if !ignored_frames.is_empty() {
                                rec["ignored_frames"] = json!(ignored_frames);
                            }
                            base_nn = Some(rec);
                        }
                        Err(e) => {
                            base_nn = Some(json!({"model": t.film_base_nn_model, "error": e.to_string()}));
                        }
                    }
                }
            }
        }
    }
    drop(fps);
    drop(cells);
    mark!("film_base_nn", t_stage);
    prog.tick(PROG_W_FILM_BASE);

    // User base override (saved global_base in annotations)
    let override_val = opts
        .base_override
        .clone()
        .or_else(|| read_saved_base_override(output_dir));
    let mut auto_base: Option<Value> = None;
    let mut base_override_rec: Option<Value> = None;
    let mut rejected_override: Option<Value> = None;
    if let Some(ov) = override_val {
        let ok = (|| -> Option<(String, [f64; 3], f64, Option<Vec<i64>>)> {
            let rgb = ov.get("winner_rgb")?.as_array()?;
            if rgb.len() != 3 {
                return None;
            }
            let v: Vec<f64> = rgb.iter().map(|x| x.as_f64()).collect::<Option<Vec<f64>>>()?;
            let fac = ov.get("winner_factor")?.as_f64()?;
            if !(fac > 0.0) || !v.iter().all(|x| *x > 0.0) {
                return None;
            }
            let src = ov.get("source_stem").and_then(|s| s.as_str()).map(|s| s.to_string());
            // The source frame's effective film-base rect (the GLOBAL marker),
            // like Python's `_valid_base_override` / `winner_rect = override.get("rect")`.
            let rect = ov.get("rect").and_then(|r| r.as_array()).filter(|a| a.len() == 4).map(|a| {
                a.iter()
                    .map(|x| x.as_i64().or_else(|| x.as_f64().map(|v| v.round() as i64)).unwrap_or(0))
                    .collect::<Vec<i64>>()
            });
            Some((src.unwrap_or_default(), [v[0], v[1], v[2]], fac, rect))
        })();
        if let Some((src, rgb, fac, ov_rect)) = ok {
            let br = base_override_brighter_frac(&frames, rgb, fac);
            if let Some(b) = br.filter(|b| *b > BASE_OVERRIDE_MAX_BRIGHTER_FRAC) {
                let src_val = ov.get("source_stem").cloned().unwrap_or(Value::Null);
                println!(
                    "WARNING: ignoring the film-base override from {} rgb=[{:.4},{:.4},{:.4}]: {:.0}% of the roll's pixels are brighter than it (impossible for a film base) -- using the automatic base",
                    src_val.as_str().unwrap_or(""),
                    rgb[0], rgb[1], rgb[2], b * 100.0
                );
                rejected_override = Some(json!({
                    "source_stem": src_val,
                    "winner_rgb": rgb,
                    "winner_factor": fac,
                    "brighter_frac": round_n(b, 4),
                }));
            } else {
                let auto_winner_stem = winner_stem.clone();
                let auto_winner_rect = winner_rect.clone();
                auto_base = Some(json!({
                    "stem": winner_stem,
                    "winner_rgb": winner_rgb,
                    "winner_factor": winner_factor,
                    "rect": winner_rect,
                }));
                let src_stem = if !src.is_empty() {
                    Some(src.clone())
                } else {
                    auto_winner_stem.clone().or_else(|| Some("(override)".into()))
                };
                // A saved override carries no rect; when it came from the
                // frame the NN also picked as winner, its detected rect is
                // still the base's rect (so the GLOBAL / film-base box shows).
                let fallback_rect = if src.is_empty() || auto_winner_stem.as_deref() == Some(src.as_str()) {
                    auto_winner_rect
                } else {
                    None
                };
                winner_stem = src_stem;
                winner_rgb = Some(rgb);
                winner_factor = Some(fac);
                winner_rect = ov_rect.or(fallback_rect);
                base_override_rec = Some(json!({
                    "source_stem": ov.get("source_stem"),
                    "winner_rgb": rgb,
                    "winner_factor": fac,
                }));
            }
        }
    }

    // ---- failure checks (film base / models) ----
    let mut fail: Option<String> = None;
    if winner_stem.is_none() {
        fail = Some(match base_nn.as_ref().and_then(|b| b.get("error")).and_then(|e| e.as_str()) {
            Some(err) => format!(
                "NN film base {:?} failed: {}",
                t.film_base_nn_model, err
            ),
            None => "the preset's film_base stage names no film-base model (FILM_BASE_NN_MODEL) and no film base was set by hand".into(),
        });
    }
    let t_stage = Instant::now();
    let mut crop_model: Option<std::sync::Arc<crop_nn::CropModel>> = None;
    let mut direct: Option<std::sync::Arc<nn_direct::Model>> = None;
    let mut orient: Option<std::sync::Arc<orientation_nn::OrientationModel>> = None;
    if fail.is_none() {
        let crop_name = if bw_active {
            if !t.crop_nn_model_bw.is_empty() { t.crop_nn_model_bw.clone() } else { t.crop_nn_model.clone() }
        } else {
            t.crop_nn_model.clone()
        };
        let load_res: Result<()> = (|| {
            if crop_name.is_empty() {
                bail!(
                    "{}",
                    if bw_active {
                        "the preset's crop stage names no crop model (CROP_NN_MODEL_BW, a mono model for B&W rolls)"
                    } else {
                        "the preset's crop stage names no crop model (CROP_NN_MODEL)"
                    }
                );
            }
            let cm = crop_nn::get_model(&crop_name, Some(output_dir))
                .map_err(|e| anyhow!("NN model can't load: {e}"))?;
            if bw_active && !cm.mono {
                bail!(
                    "B&W roll: the preset's crop model {:?} is a colour model - B&W rolls need a MONO one (CROP_NN_MODEL_BW)",
                    crop_name
                );
            }
            crop_model = Some(cm);
            if t.inversion_nn_model.is_empty() {
                bail!("the preset's inversion stage names no direct NN model (INVERSION_NN_MODEL) - the analytical inversion was removed 2026-12-05");
            }
            let dm = nn_direct::get_model(&t.inversion_nn_model, Some(output_dir))
                .map_err(|e| anyhow!("NN model can't load: {e}"))?;
            if bw_active && !dm.has_bw_prior() {
                bail!(
                    "black & white roll: direct NN model {} has no B&W prior (prior_bw, fitted on B&W ground truth - calibration method bw_prior) - choose a preset whose inversion model has one",
                    dm.name()
                );
            }
            direct = Some(dm);
            if !t.orientation_nn_model.is_empty() {
                let om = orientation_nn::get_model(&t.orientation_nn_model, Some(output_dir))
                    .map_err(|e| anyhow!("NN model can't load: {e}"))?;
                orient = Some(om);
            }
            Ok(())
        })();
        if let Err(e) = load_res {
            fail = Some(e.to_string());
        }
    }
    mark!("model_load", t_stage);
    prog.tick(PROG_W_MODEL_LOAD);
    if let Some(msg) = fail {
        for fr in &mut frames {
            if fr.error.is_none() {
                fr.error = Some(msg.clone());
            }
            fr.loaded = None;
            fr.fbn = None;
        }
        let wall_time = t0.elapsed().as_secs_f64();
        write_results(&frames, None, vig.as_ref(), &vig_info, None, output_dir)?;
        return Ok(AnalyzeOutput {
            frames_ok: 0,
            frames_err: frames.len(),
            wall_time_s: wall_time,
            base_override_rejected: rejected_override,
        });
    }

    let winner_rgb = winner_rgb.unwrap();
    let winner_factor = winner_factor.unwrap();
    let winner_stem = winner_stem.unwrap();
    let crop_model = crop_model.unwrap();
    let direct = direct.unwrap();

    // ---- Stage B1a: NN content crop ----
    let t_stage = Instant::now();
    let pc_prep = AtomicU64::new(0);
    frames.par_iter_mut().for_each(|fr| {
        if fr.error.is_none() {
            let tc = Instant::now();
            let res: Result<crop_nn::CropItem> = (|| {
                let lin = fr.loaded.as_ref().ok_or_else(|| anyhow!("no loaded frame"))?;
                let dmin = dmin_for_frame(winner_rgb, winner_factor, fr.factor);
                fr._dmin_base = Some(dmin);
                let tp = Instant::now();
                let item = crop_model.prepare(&lin.lin, lin.width, lin.height, [dmin[0] as f32, dmin[1] as f32, dmin[2] as f32]);
                pc_prep.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
                item
            })();
            match res {
                Ok(item) => fr.crop_item = Some(item),
                Err(e) => fr.error = Some(e.to_string()),
            }
            fr.time_crop = tc.elapsed().as_secs_f64();
        }
        prog.tick(w_crop);
    });
    let tc_decide = Instant::now();
    {
        let mut idxs: Vec<usize> = Vec::new();
        let mut items: Vec<crop_nn::CropItem> = Vec::new();
        for (i, fr) in frames.iter_mut().enumerate() {
            if fr.error.is_none() {
                if let Some(it) = fr.crop_item.take() {
                    idxs.push(i);
                    items.push(it);
                }
            }
        }
        if !items.is_empty() {
            let dec = crop_model.decide_roll(&items, None);
            for (i, d) in idxs.into_iter().zip(dec.into_iter()) {
                let fr = &mut frames[i];
                if d.border.is_none() {
                    let err = d.info.get("error").and_then(|v| v.as_str()).unwrap_or("no NN crop").to_string();
                    fr.error = Some(format!("NN crop: {err}"));
                } else if let Some(b) = d.border {
                    fr.border = Some(b);
                }
                fr.crop_nn = Some(d.info);
            }
        }
    }
    if prof {
        println!("PROFILE|crop_prepare_sum|{:.3}s", pc_prep.load(Ordering::Relaxed) as f64 / 1e9);
        let cp = &crop_nn::CROP_PROF_NS;
        println!(
            "PROFILE|crop_sub|canon {:.3}s pixel_maps {:.3}s refs {:.3}s edges {:.3}s",
            cp[0].load(Ordering::Relaxed) as f64 / 1e9,
            cp[1].load(Ordering::Relaxed) as f64 / 1e9,
            cp[2].load(Ordering::Relaxed) as f64 / 1e9,
            cp[3].load(Ordering::Relaxed) as f64 / 1e9,
        );
        println!("PROFILE|crop_decide|{:.3}s", tc_decide.elapsed().as_secs_f64());
    }

    mark!("crop", t_stage);

    // ---- Stage B1b: Dmin (+ B&W neutralization) ----
    let t_stage = Instant::now();
    frames.par_iter_mut().for_each(|fr| {
        if fr.error.is_none() {
            let tb = Instant::now();
            let res: Result<()> = (|| {
                let mut dmin = fr._dmin_base.ok_or_else(|| anyhow!("no base dmin"))?;
                fr.film_stock = 1;
                if bw_active {
                    let lin = fr.loaded.as_ref().ok_or_else(|| anyhow!("no loaded frame"))?;
                    let b = fr.border.ok_or_else(|| anyhow!("no border"))?;
                    let (l, tt, r, bb) = (b[0] as i64, b[1] as i64, b[2] as i64, b[3] as i64);
                    let st = ((lin.width as f64 * 0.003).round_ties_even() as i64).max(1) as usize;
                    let mut rows: Vec<[f32; 3]> = Vec::new();
                    let y_end = (lin.height as i64 - bb).min(lin.height as i64);
                    let x_end = (lin.width as i64 - r).min(lin.width as i64);
                    let mut y = tt.max(0);
                    while y < y_end {
                        let mut x = l.max(0);
                        while x < x_end {
                            let idx = ((y as usize) * lin.width + x as usize) * 3;
                            rows.push([lin.lin[idx], lin.lin[idx + 1], lin.lin[idx + 2]]);
                            x += st as i64;
                        }
                        y += st as i64;
                    }
                    let (a_fit, k_fit) = params::bw_neutral_fit(&rows, dmin);
                    let (d2, bw_low, bw_high) = params::bw_neutralize(dmin, a_fit, k_fit);
                    dmin = d2;
                    fr.wb_low = Some(normalize_wb(bw_low, "shadows"));
                    fr.wb_high = Some(normalize_wb(bw_high, "highlights"));
                    fr.bw_neutral = Some(json!({
                        "offset_d": [round_n(a_fit[0], 5), round_n(a_fit[1], 5), round_n(a_fit[2], 5)],
                        "slope": [round_n(k_fit[0], 5), round_n(k_fit[1], 5), round_n(k_fit[2], 5)],
                    }));
                }
                fr.dmin = Some(dmin);
                Ok(())
            })();
            if let Err(e) = res {
                fr.error = Some(e.to_string());
            }
            fr.time_b = tb.elapsed().as_secs_f64();
        }
        prog.tick(PROG_W_B1);
    });
    for fr in &mut frames {
        fr._dmin_base = None;
    }
    if bw_active {
        let ok_idx: Vec<usize> = frames.iter().enumerate().filter(|(_, f)| f.error.is_none()).map(|(i, _)| i).collect();
        if !ok_idx.is_empty() {
            let dmins: Vec<[f64; 3]> = ok_idx.iter().map(|&i| frames[i].dmin.unwrap()).collect();
            let (stock, new_dmins) = params::bw_film_stock(&dmins);
            for (k, &i) in ok_idx.iter().enumerate() {
                frames[i].film_stock = stock;
                frames[i].dmin = Some(new_dmins[k]);
            }
        }
    }

    // roll dict pieces
    let roll_vig = vig.clone();
    let roll_vig_info = vig_info.clone();
    let roll_bw = bw_active;
    let roll_film_type = film_type.clone();
    let roll_base_nn = base_nn.clone();

    mark!("dmin", t_stage);

    // Check whether any frames remain (if all errored, still write results/sessions with errors)
    // ---- direct NN roll context ----
    let t_stage = Instant::now();
    let summary_opts: Vec<Option<Vec<f64>>> = frames
        .par_iter()
        .map(|fr| {
            if fr.error.is_some() {
                return None;
            }
            match (fr.loaded.as_ref(), fr.border, fr.dmin) {
                (Some(lin), Some(border), Some(dmin)) => {
                    let b4 = [border[0] as f64, border[1] as f64, border[2] as f64, border[3] as f64];
                    Some(nn_direct::density_summary(&lin.lin, lin.width, lin.height, b4, dmin))
                }
                _ => None,
            }
        })
        .collect();
    let summaries: Vec<Vec<f64>> = summary_opts.into_iter().flatten().collect();
    let roll_ctx = nn_direct::roll_context(&summaries);
    mark!("summaries", t_stage);
    prog.tick(PROG_W_SUMMARIES);

    // ---- Stage B2: direct inversion + orientation ----
    let t_stage = Instant::now();
    let pb_direct = AtomicU64::new(0);
    let pb_orient = AtomicU64::new(0);
    frames.par_iter_mut().for_each(|fr| {
        if fr.error.is_some() {
            prog.tick(w_b2);
            return;
        }
        let tb = Instant::now();
        let res: Result<()> = (|| {
            let lin = fr.loaded.as_ref().ok_or_else(|| anyhow!("no loaded frame"))?;
            let border = fr.border.ok_or_else(|| anyhow!("no border"))?;
            let dmin = fr.dmin.ok_or_else(|| anyhow!("no dmin"))?;
            let b4 = [border[0] as f64, border[1] as f64, border[2] as f64, border[3] as f64];
            let ef = fr.factor;
            let ratio = if winner_factor != 0.0 && ef > 0.0 { ef / winner_factor } else { 1.0 };
            let bw_wb = if bw_active {
                Some((fr.wb_low.unwrap_or([1.0; 3]), fr.wb_high.unwrap_or([1.0; 3])))
            } else {
                None
            };
            let tdir = Instant::now();
            let p = direct
                .predict_frame(&lin.lin, lin.width, lin.height, b4, dmin, &roll_ctx, ratio, bw_active, fr.film_stock, bw_wb)
                .map_err(|e| anyhow!("direct NN inversion: {e}"))?;
            pb_direct.fetch_add(tdir.elapsed().as_nanos() as u64, Ordering::Relaxed);
            let mut info = Map::new();
            info.insert("model".into(), Value::String(direct.name()));
            info.insert("tone_mode".into(), Value::String(direct.tone_mode().to_string()));
            if bw_active {
                info.insert(
                    "bw".into(),
                    Value::String(
                        if direct.has_bw_prior() {
                            "B&W prior".to_string()
                        } else {
                            "B&W mode on the colour prior (no B&W ground truth yet)".to_string()
                        },
                    ),
                );
            }
            info.insert("model_ref".into(), Value::String(t.inversion_nn_model.clone()));
            info.insert("roll_ctx".into(), json!(roll_ctx));
            info.insert("exposure_ratio".into(), json!(ratio));
            fr.params_hex = Some(p.encode_hex());
            fr.params = Some(p.clone());
            fr.inversion_nn = Some(Value::Object(info));
            if let Some(om) = orient.as_ref() {
                let to = Instant::now();
                let o = match om.predict_frame(&lin.lin, lin.width, lin.height, &p, border, Some(output_dir)) {
                    Ok(mut v) => {
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("model_ref".into(), Value::String(t.orientation_nn_model.clone()));
                        }
                        v
                    }
                    Err(e) => json!({"model_ref": t.orientation_nn_model, "error": e.to_string()}),
                };
                pb_orient.fetch_add(to.elapsed().as_nanos() as u64, Ordering::Relaxed);
                fr.orientation_nn = Some(o);
            }
            Ok(())
        })();
        if let Err(e) = res {
            fr.error = Some(e.to_string());
        }
        fr.time_b = fr.time_b.max(tb.elapsed().as_secs_f64());
        prog.tick(w_b2);
    });

    if prof {
        println!("PROFILE|inversion_direct_sum|{:.3}s", pb_direct.load(Ordering::Relaxed) as f64 / 1e9);
        println!("PROFILE|orientation_sum|{:.3}s", pb_orient.load(Ordering::Relaxed) as f64 / 1e9);
    }
    mark!("inversion_orientation", t_stage);

    // ---- write results + debug sessions ----
    let t_stage = Instant::now();
    let mut roll_info = json!({
        "winner_stem": winner_stem,
        "winner_rect": winner_rect,
        "winner_rgb": winner_rgb,
        "winner_factor": winner_factor,
        "vignette": roll_vig,
        "vignette_info": roll_vig_info,
        "bw": roll_bw,
        "film_type": roll_film_type,
        "base_nn": roll_base_nn,
        "base_override": base_override_rec,
        "auto_base": auto_base,
    });
    if let (Some(rej), Some(obj)) = (rejected_override.as_ref(), roll_info.as_object_mut()) {
        obj.insert("base_override_rejected".into(), rej.clone());
    }
    if let Some(br) = band_roll.as_ref() {
        if let Some(obj) = roll_info.as_object_mut() {
            obj.insert("banding".into(), br.clone());
        }
    }
    write_results(&frames, Some(&roll_info), vig.as_ref(), &vig_info, None, output_dir)?;
    let wall_time = t0.elapsed().as_secs_f64();
    write_debug_sessions(
        &frames,
        &roll_info,
        output_dir,
        Some(opts.wall_time_s.unwrap_or(wall_time)),
        t,
        Some(&preset.name),
    )?;
    prog.emit();
    mark!("write", t_stage);
    mark!("total", t0);

    let ok = frames.iter().filter(|f| f.error.is_none()).count();
    let err = frames.len() - ok;
    Ok(AnalyzeOutput {
        frames_ok: ok,
        frames_err: err,
        wall_time_s: wall_time,
        base_override_rejected: rejected_override,
    })
}

fn fmt3(v: &[f64; 3]) -> String {
    format!("{:.6},{:.6},{:.6}", v[0], v[1], v[2])
}

fn write_results(
    frames: &[Frame],
    roll: Option<&Value>,
    vig: Option<&Vignette>,
    viz_info: &Value,
    _wall: Option<f64>,
    output_dir: &Path,
) -> Result<()> {
    let path = output_dir.join("negadoctor_results.txt");
    let mut out = String::new();
    if let (Some(roll), Some(v)) = (roll, vig) {
        let info = roll.get("vignette_info").cloned().unwrap_or_else(|| viz_info.clone());
        let cf = info.get("corner_falloff").and_then(|x| x.as_f64()).unwrap_or(0.0);
        let raw = lens_params_raw(v);
        let params_hex = params::hex_encode(&raw);
        out.push_str(&format!(
            "VIGNETTE|strength={:.4}|radius={:.4}|steepness={:.4}|corner_falloff={:.4}|params_hex={}|params={}\n",
            v.strength,
            v.radius,
            v.steepness,
            cf,
            params_hex,
            lens_params_gz(v)
        ));
    }
    for fr in frames {
        if let Some(err) = fr.error.as_ref() {
            out.push_str(&format!("ERR|{}|{}\n", fr.stem, err));
            continue;
        }
        let Some(p) = fr.params.as_ref() else { continue };
        let hex = fr.params_hex.clone().unwrap_or_else(|| p.encode_hex());
        out.push_str(&format!("OK|{}|params={}\n", fr.stem, hex));
        let base_rect: Vec<i64> = roll
            .and_then(|r| r.get("winner_rect"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
            .filter(|v: &Vec<i64>| v.len() == 4)
            .unwrap_or_else(|| vec![-1, -1, 0, 0]);
        let base_winner = roll
            .and_then(|r| r.get("winner_stem"))
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        out.push_str(&format!(
            "DETAIL|{}|Dmin={}|D_max={:.4}|offset={:.4}|wb_low={}|wb_high={}|black={:.4}|exposure={:.4}|base_winner={}|base_rect={}\n",
            fr.stem,
            fmt3(&p.dmin),
            p.d_max,
            p.offset,
            fmt3(&p.wb_low),
            fmt3(&p.wb_high),
            p.black,
            p.exposure,
            base_winner,
            base_rect.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")
        ));
    }
    std::fs::write(&path, out)?;
    Ok(())
}

fn write_debug_sessions(
    frames: &[Frame],
    roll: &Value,
    output_dir: &Path,
    wall_time_s: Option<f64>,
    tuning: &Tuning,
    preset_name: Option<&str>,
) -> Result<()> {
    let constants = frame_constants(tuning);
    for fr in frames {
        if fr.error.is_some() {
            continue;
        }
        let Some(p) = fr.params.as_ref() else { continue };
        let border = fr.border.unwrap_or([0, 0, 0, 0]);
        let roll_vig = roll.get("vignette").cloned().unwrap_or(Value::Null);
        let roll_vig_info = roll.get("vignette_info").cloned().unwrap_or(Value::Null);
        let winner_stem = roll.get("winner_stem").cloned().unwrap_or(Value::Null);
        let winner_rect = roll.get("winner_rect").cloned().unwrap_or(Value::Null);
        let is_winner = winner_stem.as_str() == Some(fr.stem.as_str());
        let mut film_base = Map::new();
        film_base.insert("applied_dmin".into(), json!(p.dmin));
        film_base.insert("is_global_winner".into(), json!(is_winner));
        film_base.insert("global_winner_stem".into(), winner_stem);
        film_base.insert("global_rect_on_winner".into(), winner_rect);
        if let Some(base_override) = roll.get("base_override").filter(|v| !v.is_null()) {
            film_base.insert("base_override".into(), base_override.clone());
            film_base.insert("auto_base".into(), roll.get("auto_base").cloned().unwrap_or_else(|| json!({})));
        }
        if let Some(rej) = roll.get("base_override_rejected").filter(|v| !v.is_null()) {
            film_base.insert("base_override_rejected".into(), rej.clone());
        }
        if let Some(base_nn) = roll.get("base_nn").filter(|v| !v.is_null()) {
            film_base.insert("nn".into(), base_nn.clone());
        }
        let proc_time = round_n(fr.time_a + fr.time_crop + fr.time_b, 2);
        let mut data = Map::new();
        data.insert("stem".into(), json!(fr.stem));
        data.insert("negative_path".into(), json!(fr.path));
        data.insert("bw".into(), json!(roll.get("bw").and_then(|v| v.as_bool()).unwrap_or(false)));
        data.insert("film_type".into(), roll.get("film_type").cloned().unwrap_or(Value::Null));
        data.insert("bw_neutral".into(), fr.bw_neutral.clone().unwrap_or(Value::Null));
        data.insert("width".into(), json!(fr.width));
        data.insert("height".into(), json!(fr.height));
        data.insert("exif".into(), fr.exif_val.clone());
        data.insert("border".into(), json!(border));
        data.insert("film_base".into(), Value::Object(film_base));
        data.insert("patches".into(), json!({}));
        data.insert("source_16bit_tiff".into(), json!(fr.source_16bit_tiff));
        data.insert("vignette".into(), roll_vig);
        data.insert("vignette_info".into(), roll_vig_info);
        data.insert("params".into(), serde_json::to_value(p)?);
        data.insert("params_hex".into(), json!(fr.params_hex.clone().unwrap_or_default()));
        data.insert("processing_time_s".into(), json!(proc_time));
        if let Some(w) = wall_time_s {
            data.insert("run_wall_time_s".into(), json!(round_n(w, 2)));
        }
        if let Some(inv) = fr.inversion_nn.as_ref() {
            data.insert("inversion_nn".into(), inv.clone());
        }
        if let Some(c) = fr.crop_nn.as_ref() {
            data.insert("crop_nn".into(), c.clone());
        }
        if let Some(o) = fr.orientation_nn.as_ref() {
            data.insert("orientation_nn".into(), o.clone());
        }
        if let Some(br) = roll.get("banding").filter(|v| !v.is_null()) {
            data.insert("banding_roll".into(), br.clone());
        }
        if !fr.banding.is_empty() {
            data.insert("banding".into(), serde_json::to_value(&fr.banding)?);
        }
        data.insert("constants".into(), constants.clone());
        data.insert("preset".into(), preset_name.map(|s| json!(s)).unwrap_or(Value::Null));
        let out_path = output_dir.join(format!("{}_debug_nega.json", fr.stem));
        std::fs::write(&out_path, serde_json::to_string_pretty(&Value::Object(data))?)?;
    }
    Ok(())
}
