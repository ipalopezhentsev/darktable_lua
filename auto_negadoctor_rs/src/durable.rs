//! Continuous-edit durable annotations: seeding from sidecars / applied XMP
//! state and persisting back after the UI closes.  Port of the helper section
//! of Python `auto_negadoctor.py` (`seed_session_annotations` /
//! `persist_durable_annotations`).

use crate::orientation;
use crate::params::{self, Params};
use anyhow::Result;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub const DURABLE_ANN_SUFFIX: &str = ".negadoctor_annotations.json";
pub const DURABLE_XMP_STATE_KEY: &str = "xmp_negadoctor";
pub const DURABLE_FLIP_KEY: &str = "xmp_flip";

#[derive(Clone, Debug, Default)]
pub struct AppliedState {
    pub negadoctor: Option<String>,
    pub crop: Option<String>,
}

pub fn parse_source_paths(path: &Path) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else { return out };
    for line in text.lines() {
        if line.is_empty() || !line.contains('|') {
            continue;
        }
        if let Some((stem, p)) = line.split_once('|') {
            out.insert(stem.trim().to_string(), p.trim().to_string());
        }
    }
    out
}

pub fn parse_applied_state(path: &Path) -> HashMap<String, AppliedState> {
    let mut out = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else { return out };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || !line.contains('|') {
            continue;
        }
        let parts: Vec<&str> = line.split('|').collect();
        let mut st = AppliedState::default();
        for p in &parts[1..] {
            if let Some((k, v)) = p.split_once('=') {
                let v = v.trim();
                match k {
                    "negadoctor" if !v.is_empty() => st.negadoctor = Some(v.to_string()),
                    "crop" if !v.is_empty() => st.crop = Some(v.to_string()),
                    _ => {}
                }
            }
        }
        out.insert(parts[0].trim().to_string(), st);
    }
    out
}

fn durable_ann_path(src: &str, stem: &str) -> std::path::PathBuf {
    Path::new(src)
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(format!("{stem}{DURABLE_ANN_SUFFIX}"))
}

fn xmp_nega_hex(applied_state: &HashMap<String, AppliedState>, stem: &str) -> String {
    applied_state
        .get(stem)
        .and_then(|s| s.negadoctor.clone())
        .unwrap_or_default()
        .to_lowercase()
}

fn durable_matches_xmp(data: &Value, xmp_hex: &str) -> bool {
    match data.get(DURABLE_XMP_STATE_KEY) {
        None | Some(Value::Null) => !xmp_hex.is_empty(),
        Some(v) => {
            let s = match v {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            s.to_lowercase() == xmp_hex
        }
    }
}

/// Python `_durable_matches_flip`: (usable, keep_orientation).
fn durable_matches_flip(data: &Value, state: Option<&orientation::FrameState>) -> (bool, bool) {
    let rec = data.get(DURABLE_FLIP_KEY).and_then(|v| v.as_object());
    let base = state.and_then(|s| s.base);
    let now = state.and_then(|s| s.now);
    let (Some(rec), Some(base)) = (rec, base) else {
        return (true, true);
    };
    let rec_base = rec.get("base").and_then(|v| v.as_i64());
    if rec_base != Some(base as i64) {
        return (false, false);
    }
    let rec_now = rec.get("now").and_then(|v| v.as_i64());
    (true, rec_now == now.map(|n| n as i64))
}

fn annotation_from_applied(nega_hex: &str, crop_hex: Option<&str>, turn: i32) -> Option<Value> {
    let p = Params::decode_hex(nega_hex)?;
    let mut print_over = Map::new();
    for (name, val) in [
        ("D_max", p.d_max),
        ("offset", p.offset),
        ("black", p.black),
        ("gamma", p.gamma),
        ("soft_clip", p.soft_clip),
        ("exposure", p.exposure),
    ] {
        print_over.insert(name.to_string(), json!({"corrected": val}));
    }
    let mut ann = Map::new();
    ann.insert("print_overrides".into(), Value::Object(print_over));
    ann.insert(
        "wb_overrides".into(),
        json!({
            "shadows": {"corrected": p.wb_low},
            "highlights": {"corrected": p.wb_high},
        }),
    );
    if let Some(ch) = crop_hex {
        if let Some(bytes) = params::hex_decode(ch) {
            if bytes.len() >= 16 {
                let f = |i: usize| f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as f64;
                let mut l = f(0);
                let mut t = f(4);
                let mut r = f(8);
                let mut b = f(12);
                if turn != 0 {
                    let m = orientation::map_positions(orientation::inverse(turn), [l, t, r, b]);
                    l = m[0];
                    t = m[1];
                    r = m[2];
                    b = m[3];
                }
                ann.insert(
                    "crop_correction".into(),
                    json!({"corrected": [l, t, (r - l).max(0.0), (b - t).max(0.0)]}),
                );
            }
        }
    }
    Some(Value::Object(ann))
}

fn load_orientation_states(session_dir: &Path, stem_to_src: &HashMap<String, String>) -> HashMap<String, orientation::FrameState> {
    let f = session_dir.join(orientation::STATE_FILE);
    if f.is_file() {
        orientation::load_states(&f, stem_to_src)
    } else {
        HashMap::new()
    }
}

pub fn seed_session_annotations(
    stem_to_src: &HashMap<String, String>,
    applied_state: &HashMap<String, AppliedState>,
    session_dir: &Path,
) -> (usize, usize) {
    let states = load_orientation_states(session_dir, stem_to_src);
    let mut stems: HashSet<String> = stem_to_src.keys().cloned().collect();
    stems.extend(applied_state.keys().cloned());
    let mut n_durable = 0usize;
    let mut n_xmp = 0usize;
    let mut n_stale = 0usize;
    for stem in stems {
        let dest = session_dir.join(format!("{stem}_annotations.json"));
        let _ = std::fs::remove_file(&dest);
        let xmp_hex = xmp_nega_hex(applied_state, &stem);
        let src = stem_to_src.get(&stem);
        let durable = src.map(|s| durable_ann_path(s, &stem));
        if let Some(dp) = durable {
            if dp.exists() {
                match std::fs::read_to_string(&dp)
                    .ok()
                    .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                {
                    Some(mut data) => {
                        let st = states.get(&stem);
                        let (flip_ok, keep_turn) = durable_matches_flip(&data, st);
                        if durable_matches_xmp(&data, &xmp_hex) && flip_ok {
                            if !keep_turn {
                                if let Some(obj) = data.as_object_mut() {
                                    obj.remove("orientation");
                                }
                            }
                            if let Ok(txt) = serde_json::to_string_pretty(&data) {
                                let _ = std::fs::write(&dest, txt);
                                n_durable += 1;
                                continue;
                            }
                        } else {
                            n_stale += 1;
                        }
                    }
                    None => {
                        println!("  Warning: could not load saved annotations for {stem}");
                    }
                }
            }
        }
        if let Some(st) = applied_state.get(&stem) {
            if let Some(nega) = st.negadoctor.as_ref() {
                let turn = states.get(&stem).map(|s| s.auto).unwrap_or(orientation::NONE);
                if let Some(mut ann) = annotation_from_applied(nega, st.crop.as_deref(), turn) {
                    if let Some(obj) = ann.as_object_mut() {
                        obj.insert("stem".into(), json!(stem));
                    }
                    if let Ok(txt) = serde_json::to_string_pretty(&ann) {
                        if std::fs::write(&dest, txt).is_ok() {
                            n_xmp += 1;
                        }
                    }
                }
            }
        }
    }
    if n_durable > 0 || n_xmp > 0 || n_stale > 0 {
        println!(
            "Continuous edit: seeded {n_durable} frame(s) from saved annotations, {n_xmp} from the applied XMP; ignored {n_stale} saved edit(s) no longer matching darktable (e.g. after Remove)"
        );
    }
    (n_durable, n_xmp)
}

fn close_choices_applied(session_dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(session_dir.join("close_choices.txt")) else {
        return false;
    };
    text.split_whitespace().any(|t| t == "apply=1")
}

fn close_applied_params(session_dir: &Path) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if !close_choices_applied(session_dir) {
        return out;
    }
    let Ok(text) = std::fs::read_to_string(session_dir.join("applied_results.txt")) else {
        return out;
    };
    for line in text.lines() {
        let parts: Vec<&str> = line.trim().split('|').collect();
        if parts.len() >= 3 && parts[0] == "OK" && parts[2].starts_with("params=") {
            let hx = &parts[2]["params=".len()..];
            if hx.len() == 152 {
                out.insert(parts[1].to_string(), hx.to_lowercase());
            }
        }
    }
    out
}

fn close_applied_flips(session_dir: &Path) -> HashMap<String, i32> {
    let mut out = HashMap::new();
    if !close_choices_applied(session_dir) {
        return out;
    }
    let Ok(text) = std::fs::read_to_string(session_dir.join("applied_results.txt")) else {
        return out;
    };
    for line in text.lines() {
        let parts: Vec<&str> = line.trim().split('|').collect();
        if parts.len() < 2 || parts[0] != "OK" {
            continue;
        }
        for p in &parts[2..] {
            if let Some((k, v)) = p.split_once('=') {
                if k == "flip" {
                    if let Ok(code) = v.trim().parse::<i32>() {
                        out.insert(parts[1].to_string(), code);
                    }
                }
            }
        }
    }
    out
}

/// Drop `global_base` (an impossible film-base override) from the session's
/// annotation files and the durable sidecars they were seeded from, so it is
/// neither read by the UI nor re-seeded on the next run. Returns the number of
/// files changed.
pub fn clear_global_base_override(
    stem_to_src: &HashMap<String, String>,
    session_dir: &Path,
) -> usize {
    let mut changed = 0usize;
    let mut clear_file = |p: &Path| {
        let Ok(text) = std::fs::read_to_string(p) else { return };
        let Ok(mut data) = serde_json::from_str::<Value>(&text) else { return };
        let Some(obj) = data.as_object_mut() else { return };
        if obj.remove("global_base").is_some() {
            if let Ok(txt) = serde_json::to_string_pretty(&data) {
                if std::fs::write(p, txt).is_ok() {
                    changed += 1;
                }
            }
        }
    };
    if let Ok(rd) = std::fs::read_dir(session_dir) {
        let mut files: Vec<std::path::PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .map(|s| s.ends_with("_annotations.json"))
                    .unwrap_or(false)
            })
            .collect();
        files.sort();
        for p in files {
            clear_file(&p);
        }
    }
    let mut stems: Vec<&String> = stem_to_src.keys().collect();
    stems.sort();
    for stem in stems {
        let src = &stem_to_src[stem];
        let p = durable_ann_path(src, stem);
        if p.is_file() {
            clear_file(&p);
        }
    }
    changed
}

pub fn persist_durable_annotations(
    stem_to_src: &HashMap<String, String>,
    session_dir: &Path,
    applied_state: &HashMap<String, AppliedState>,
) -> Result<usize> {
    let states = load_orientation_states(session_dir, stem_to_src);
    let will_apply = close_applied_params(session_dir);
    let will_flip = close_applied_flips(session_dir);
    let mut saved = 0usize;
    let mut stems: Vec<&String> = stem_to_src.keys().collect();
    stems.sort();
    for stem in stems {
        let src = &stem_to_src[stem];
        let produced = session_dir.join(format!("{stem}_annotations.json"));
        if !produced.exists() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&produced) else { continue };
        let Ok(data) = serde_json::from_str::<Value>(&text) else { continue };
        let Some(orig) = data.as_object() else { continue };
        let mut obj = orig.clone();
        let start_hex = xmp_nega_hex(applied_state, stem);
        let xmp = will_apply.get(stem).cloned().unwrap_or(start_hex);
        obj.insert(DURABLE_XMP_STATE_KEY.into(), json!(xmp));
        if let Some(st) = states.get(stem) {
            if let Some(base) = st.base {
                let now = will_flip.get(stem).copied().unwrap_or(st.now.unwrap_or(base));
                obj.insert(DURABLE_FLIP_KEY.into(), json!({"base": base, "now": now}));
            }
        }
        let dest = durable_ann_path(src, stem);
        if let Ok(txt) = serde_json::to_string_pretty(&Value::Object(obj)) {
            match std::fs::write(&dest, txt) {
                Ok(_) => saved += 1,
                Err(e) => println!("  Warning: could not save annotations for {stem}: {e}"),
            }
        }
    }
    if saved > 0 {
        println!("Continuous edit: saved annotations for {saved} frame(s)");
    }
    Ok(saved)
}
