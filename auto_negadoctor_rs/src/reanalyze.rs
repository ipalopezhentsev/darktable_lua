//! Preset / film-type re-analysis for the debug UI, including the approved-
//! picture preservation rules for saved ground-truth sessions (port of
//! `debug_ui.py`'s `_start_reanalysis`, `_gt_capture` / `_gt_materialize`).

use crate::orientation;
use crate::params::{self, Params};
use crate::pipeline::{self, AnalyzeOptions};
use crate::session::{self, Annotation, GlobalBase, ImageData, Session};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const AS_EXPORTED: &str = "(as exported)";
const GT_MANIFEST: &str = "gt_session.json";
const GT_MEANING: &str =
    "for each reviewed kind, a frame without an edit is approved as the UI showed it (its stored auto result is the ground truth)";

/// The name the GT save dialogs suggest (`gt_YYYY-MM-DD_HHMM`).
pub fn default_gt_session_name() -> String {
    format!("gt_{}", chrono::Local::now().format("%Y-%m-%d_%H%M"))
}

/// The reviewed kinds of a saved ground-truth session (`session_reviewed`):
/// its manifest's reviewed list, defaulting to every kind but orientation for
/// a legacy session without a manifest.
pub fn source_reviewed(session: &Session) -> Vec<String> {
    let Some(src) = session.gt_source.as_ref() else { return Vec::new(); };
    let manifest = src.join(GT_MANIFEST);
    if !manifest.is_file() {
        return vec!["film_base".into(), "crop".into(), "look".into()];
    }
    if let Ok(text) = std::fs::read_to_string(&manifest) {
        if let Ok(v) = serde_json::from_str::<Value>(&text) {
            if let Some(arr) = v.get("reviewed").and_then(|r| r.as_array()) {
                let mut out: Vec<String> = arr
                    .iter()
                    .filter_map(|x| x.as_str())
                    .filter(|s| ["film_base", "crop", "look", "orientation"].contains(s))
                    .map(|s| s.to_string())
                    .collect();
                out.sort();
                out.dedup();
                return out;
            }
        }
    }
    Vec::new()
}

fn valid_gt_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() { return false; }
    let first = bytes[0];
    if !(first.is_ascii_alphanumeric()) { return false; }
    bytes.iter().all(|c| c.is_ascii_alphanumeric() || matches!(*c, b'_' | b'.' | b'-'))
}

fn json_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(_) => true,
    }
}

fn annotation_has_edits(path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else { return false; };
    let Ok(v) = serde_json::from_str::<Value>(&text) else { return false; };
    let Some(obj) = v.as_object() else { return false; };
    obj.iter().any(|(k, val)| k != "stem" && k != "shown" && json_truthy(val))
}

/// Port of `gt_store.save_gt_session_as`: write the working copy's current
/// settings + markings as a NEW sibling session of the same roll (manifest
/// rewritten with `from`), returning its folder. The opened session is never
/// written.
pub fn save_gt_session_as(session: &mut Session, name: &str, reviewed: &[String]) -> Result<PathBuf> {
    let source = session
        .gt_source
        .clone()
        .ok_or_else(|| anyhow!("not a saved ground-truth session"))?;
    let roll_dir = source
        .parent()
        .ok_or_else(|| anyhow!("bad ground-truth session path: {}", source.display()))?
        .to_path_buf();
    let old_name = source
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("session")
        .to_string();
    let roll_name = roll_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("roll")
        .to_string();
    if !valid_gt_name(name) {
        bail!("session folder name {name:?}: use letters, digits, _ . - only");
    }
    let sess = roll_dir.join(name);
    if sess.exists() {
        bail!("{} exists already - pick another session name", sess.display());
    }
    if session.images.is_empty() {
        bail!("no frames in this session");
    }
    // the working copy must be what the screen shows: persist its settings and
    // mark every frame with its `shown` record
    session::persist_debug_session(session, None)?;
    for img in &session.images {
        let lin = if session.needs_lin_for(img) {
            session.load_lin(img, true, true)
        } else {
            None
        };
        session.save_annotations(img, lin.as_ref())?;
    }
    std::fs::create_dir_all(&sess).map_err(|e| anyhow!("cannot create {}: {e}", sess.display()))?;
    let mut edited = 0usize;
    for img in &session.images {
        let dbg = session.dir.join(format!("{}_debug_nega.json", img.stem));
        if dbg.is_file() {
            std::fs::copy(&dbg, sess.join(dbg.file_name().unwrap()))?;
        }
        let ann = session.dir.join(format!("{}{}", img.stem, session::ANNOTATION_SUFFIX));
        if ann.is_file() {
            if annotation_has_edits(&ann) { edited += 1; }
            std::fs::copy(&ann, sess.join(ann.file_name().unwrap()))?;
        } else {
            let empty = json!({"stem": img.stem});
            std::fs::write(
                sess.join(format!("{}{}", img.stem, session::ANNOTATION_SUFFIX)),
                format!("{}\n", serde_json::to_string_pretty(&empty)?),
            )?;
        }
    }
    // per-session `stem|...` files (orientation_state.txt): the saved frames' lines
    let orient_src = session.dir.join(orientation::STATE_FILE);
    if orient_src.is_file() {
        if let Ok(text) = std::fs::read_to_string(&orient_src) {
            let mut out = Vec::new();
            for img in &session.images {
                let prefix = format!("{}|", img.stem);
                if let Some(line) = text.lines().find(|l| l.trim_start().starts_with(&prefix)) {
                    out.push(line.to_string());
                }
            }
            if !out.is_empty() {
                std::fs::write(sess.join(orientation::STATE_FILE), out.join("\n") + "\n")?;
            }
        }
    }
    let mut rev: Vec<String> = reviewed.to_vec();
    rev.sort();
    rev.dedup();
    let manifest = json!({
        "reviewed": rev,
        "meaning": GT_MEANING,
        "saved": chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        "frames": session.images.len(),
        "edited": edited,
        "from": format!("{}/{}", roll_name, old_name),
    });
    std::fs::write(
        sess.join(GT_MANIFEST),
        format!("{}\n", serde_json::to_string_pretty(&manifest)?),
    )?;
    Ok(sess)
}

fn is_roll_id(s: &str) -> bool {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() < 2 {
        return false;
    }
    if parts[0].len() != 4 || !parts[0].chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    let last = parts[parts.len() - 1];
    if last.is_empty() || !last.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    parts[1..parts.len() - 1].iter().all(|p| {
        (2..=4).contains(&p.len()) && p.chars().all(|c| c.is_ascii_digit())
    })
}

/// Port of `gt_store.guess_roll_id`: the roll folder the raws sit in, read from
/// `source_paths.txt` (nearest parent that looks like a roll id, else the raw's
/// own folder, majority vote over the frames).
pub fn guess_roll_id(session_dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(session_dir.join("source_paths.txt")).ok()?;
    let mut votes: Vec<(String, usize)> = Vec::new();
    for line in text.lines() {
        let Some((_, p)) = line.split_once('|') else { continue; };
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        let norm = p.replace('\\', "/");
        let parts: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
        if parts.len() < 2 {
            continue;
        }
        let parents = &parts[..parts.len() - 1];
        let hit = parents
            .iter()
            .rev()
            .find(|seg| is_roll_id(seg))
            .or_else(|| parents.last())
            .map(|s| s.to_string());
        if let Some(h) = hit {
            if let Some(e) = votes.iter_mut().find(|(k, _)| *k == h) {
                e.1 += 1;
            } else {
                votes.push((h, 1));
            }
        }
    }
    votes
        .into_iter()
        .max_by_key(|(_, n)| *n)
        .map(|(k, _)| k)
}

fn same_image(a: &Path, b: &Path) -> bool {
    if let (Ok(ca), Ok(cb)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        if ca == cb {
            return true;
        }
    }
    let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) else { return false; };
    if ma.len() != mb.len() {
        return false;
    }
    match (std::fs::read(a), std::fs::read(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

fn kv_lines(path: &Path) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let Ok(text) = std::fs::read_to_string(path) else { return out; };
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let key = line.split('|').next().unwrap_or("").trim().to_string();
        if let Some(e) = out.iter_mut().find(|(k, _)| *k == key) {
            e.1 = line.trim_end().to_string();
        } else {
            out.push((key, line.trim_end().to_string()));
        }
    }
    out
}

fn merge_kv_file(roll: &Path, src: &Path, keep: &HashSet<String>) -> Result<()> {
    let mut merged = kv_lines(roll);
    for (k, line) in kv_lines(src) {
        if !keep.contains(&k) {
            continue;
        }
        if let Some(e) = merged.iter_mut().find(|(mk, _)| *mk == k) {
            e.1 = line;
        } else {
            merged.push((k, line));
        }
    }
    if !merged.is_empty() {
        let text: Vec<String> = merged.into_iter().map(|(_, l)| l).collect();
        std::fs::write(roll, text.join("\n") + "\n")?;
    }
    Ok(())
}

pub struct GtRollSave {
    pub roll: PathBuf,
    pub session: PathBuf,
    pub frames: usize,
    pub shown: usize,
    pub edited: usize,
    pub linked: usize,
    pub copied: usize,
    pub present: usize,
    pub reviewed: Vec<String>,
}

/// Port of `gt_store.save_gt_roll` (auto_negadoctor's spec): put this session's
/// exports, EXIF/source manifests and markings into `fixtures/rolls/<roll>/`
/// (+ `<session>/`), hard-linking the TIFFs where possible. New ground-truth
/// rolls go to the repo's fixtures folder; `NEGA_GT_ROLLS_DIR` overrides it
/// (tests).
pub fn save_gt_roll(
    session: &mut Session,
    roll_id: &str,
    session_name: &str,
    reviewed: &[String],
) -> Result<GtRollSave> {
    if !valid_gt_name(roll_id) {
        bail!("roll id {roll_id:?}: use letters, digits, _ . - only");
    }
    if !valid_gt_name(session_name) {
        bail!("session folder name {session_name:?}: use letters, digits, _ . - only");
    }
    let mut rev: Vec<String> = reviewed.to_vec();
    rev.sort();
    rev.dedup();
    if rev.is_empty() || rev.iter().any(|k| !["film_base", "crop", "look", "orientation"].contains(&k.as_str())) {
        bail!("reviewed must be some of film_base, crop, look, orientation");
    }
    if session.images.is_empty() {
        bail!("no frames in this session");
    }
    let rolls_dir = std::env::var("NEGA_GT_ROLLS_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| pipeline::find_repo_path_pub("auto_negadoctor/tests/fixtures/rolls"))
        .ok_or_else(|| anyhow!("cannot find auto_negadoctor/tests/fixtures/rolls"))?;
    let src = session.dir.clone();
    if !src.join("exif_params.txt").is_file() {
        bail!(
            "{} has no exif_params.txt (the exposure compensation needs it)",
            src.display()
        );
    }
    let wanted: HashSet<String> = session.images.iter().map(|i| i.stem.clone()).collect();
    let mut images: Vec<(String, PathBuf)> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&src) {
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            let ext_ok = p
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("tif"))
                .unwrap_or(false);
            if !ext_ok {
                continue;
            }
            let Some(stem) = p.file_stem().and_then(|s| s.to_str()).map(|s| s.to_string()) else { continue; };
            if wanted.contains(&stem) {
                images.push((stem, p));
            }
        }
    }
    images.sort_by(|a, b| a.0.cmp(&b.0));
    if images.is_empty() {
        bail!("no TIFF exports in {}", src.display());
    }
    let stems: Vec<String> = images
        .iter()
        .filter(|(s, _)| src.join(format!("{s}_debug_nega.json")).is_file())
        .map(|(s, _)| s.clone())
        .collect();
    if stems.is_empty() {
        bail!(
            "no *_debug_nega.json in {} - open the roll in the debug UI (AutoNegadoctor) first",
            src.display()
        );
    }
    let roll = rolls_dir.join(roll_id);
    let sess = roll.join(session_name);
    if sess.exists() {
        bail!("{} exists already - pick another session name", sess.display());
    }
    let mut clash: Vec<String> = Vec::new();
    for (stem, p) in &images {
        let dst = roll.join(p.file_name().unwrap());
        if dst.exists() && !same_image(p, &dst) {
            clash.push(stem.clone());
        }
    }
    if !clash.is_empty() {
        bail!(
            "{} already holds DIFFERENT TIFFs for {} ({} of {}) - a re-export at another size, orientation or crop? Move the old TIFFs out first or use another roll id.",
            roll.display(),
            clash.iter().take(6).cloned().collect::<Vec<_>>().join(", "),
            clash.len(),
            images.len()
        );
    }

    // the on-disk session must be what the screen shows (as on close)
    session::persist_debug_session(session, None)?;
    for img in &session.images {
        let lin = if session.needs_lin_for(img) {
            session.load_lin(img, true, true)
        } else {
            None
        };
        session.save_annotations(img, lin.as_ref())?;
    }

    std::fs::create_dir_all(&roll).map_err(|e| anyhow!("cannot create {}: {e}", roll.display()))?;
    let (mut linked, mut copied, mut present) = (0usize, 0usize, 0usize);
    for (_, p) in &images {
        let dst = roll.join(p.file_name().unwrap());
        if dst.exists() {
            present += 1;
            continue;
        }
        match std::fs::hard_link(p, &dst) {
            Ok(()) => linked += 1,
            Err(_) => {
                std::fs::copy(p, &dst).map_err(|e| anyhow!("cannot copy {}: {e}", p.display()))?;
                copied += 1;
            }
        }
    }
    let keep: HashSet<String> = images.iter().map(|(s, _)| s.clone()).collect();
    for name in ["exif_params.txt", "source_paths.txt"] {
        let src_f = src.join(name);
        if src_f.is_file() {
            merge_kv_file(&roll.join(name), &src_f, &keep)?;
        }
    }

    std::fs::create_dir_all(&sess).map_err(|e| anyhow!("cannot create {}: {e}", sess.display()))?;
    let mut edited = 0usize;
    for stem in &stems {
        let dbg = src.join(format!("{stem}_debug_nega.json"));
        std::fs::copy(&dbg, sess.join(dbg.file_name().unwrap()))?;
        let ann = src.join(format!("{stem}{}", session::ANNOTATION_SUFFIX));
        let ann_dst = sess.join(ann.file_name().unwrap());
        if ann.is_file() {
            if annotation_has_edits(&ann) {
                edited += 1;
            }
            std::fs::copy(&ann, &ann_dst)?;
        } else {
            let empty = json!({"stem": stem});
            std::fs::write(
                &ann_dst,
                format!("{}\n", serde_json::to_string_pretty(&empty)?),
            )?;
        }
    }
    let orient_src = src.join(orientation::STATE_FILE);
    if orient_src.is_file() {
        if let Ok(text) = std::fs::read_to_string(&orient_src) {
            let mut out = Vec::new();
            for stem in &stems {
                let prefix = format!("{stem}|");
                if let Some(line) = text.lines().find(|l| l.trim_start().starts_with(&prefix)) {
                    out.push(line.to_string());
                }
            }
            if !out.is_empty() {
                std::fs::write(sess.join(orientation::STATE_FILE), out.join("\n") + "\n")?;
            }
        }
    }
    let manifest = json!({
        "reviewed": rev,
        "meaning": GT_MEANING,
        "saved": chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        "frames": stems.len(),
        "edited": edited,
        "from": src.display().to_string(),
    });
    std::fs::write(
        sess.join(GT_MANIFEST),
        format!("{}\n", serde_json::to_string_pretty(&manifest)?),
    )?;
    Ok(GtRollSave {
        roll,
        session: sess,
        frames: images.len(),
        shown: stems.len(),
        edited,
        linked,
        copied,
        present,
        reviewed: rev,
    })
}

/// The kinds a saved ground-truth session reviewed (`gt_session.json`):
/// approved ground truth the preset switch must preserve as overrides. Legacy
/// sessions without a manifest reviewed everything except orientation.
pub fn frozen_kinds(session: &Session) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(src) = session.gt_source.as_ref() else { return out; };
    let manifest = src.join("gt_session.json");
    if !manifest.is_file() {
        for k in ["film_base", "crop", "look"] { out.insert(k.to_string()); }
        return out;
    }
    let Ok(text) = std::fs::read_to_string(&manifest) else { return out; };
    let Ok(v) = serde_json::from_str::<Value>(&text) else { return out; };
    if let Some(arr) = v.get("reviewed").and_then(|r| r.as_array()) {
        for x in arr {
            if let Some(s) = x.as_str() {
                if ["film_base", "crop", "look", "orientation"].contains(&s) {
                    out.insert(s.to_string());
                }
            }
        }
    }
    out
}

/// The ACTIVE global film-base override as `process_roll`'s `base_override`
/// (adds the source frame's effective film-base rect for the GLOBAL marker).
pub fn override_for_analysis(session: &Session) -> Option<Value> {
    let (stem, gb) = session.global_base_override()?;
    let mut m = Map::new();
    m.insert("source_stem".into(), json!(stem));
    m.insert("winner_rgb".into(), json!(gb.winner_rgb));
    m.insert("winner_factor".into(), json!(gb.winner_factor));
    if let Some(img) = session.images.iter().find(|i| i.stem == stem) {
        let ann = session.annotations.get(&stem).cloned().unwrap_or_default();
        if let Some(r) = img.effective_rect(&ann, "film_base") {
            m.insert("rect".into(), json!([r[0].round() as i64, r[1].round() as i64, r[2].round() as i64, r[3].round() as i64]));
        }
    }
    Some(Value::Object(m))
}

/// The session's approved film base as a `process_roll` `base_override`
/// (`_approved_base_override`): the active override, else the one the frames
/// were analyzed with, else the stored NN/legacy winner.
pub fn approved_base_override(session: &Session) -> Option<Value> {
    if let Some(v) = override_for_analysis(session) {
        return Some(v);
    }
    for img in &session.images {
        let fb = &img.film_base;
        if let Some(baked) = fb.get("base_override").filter(|v| !v.is_null()) {
            if baked.is_object() {
                return Some(baked.clone());
            }
        }
    }
    for img in &session.images {
        let fb = &img.film_base;
        let nn = fb.get("nn").and_then(|n| n.as_object());
        let stem = nn.and_then(|n| n.get("winner_stem")).and_then(|v| v.as_str())
            .or_else(|| fb.get("global_winner_stem").and_then(|v| v.as_str()));
        let rgb = nn.and_then(|n| n.get("winner_rgb")).and_then(|v| v.as_array());
        let fac = nn.and_then(|n| n.get("winner_factor")).and_then(|v| v.as_f64());
        if let (Some(stem), Some(rgb), Some(fac)) = (stem, rgb, fac) {
            if rgb.len() >= 3 && fac > 0.0 {
                let mut m = Map::new();
                m.insert("source_stem".into(), json!(stem));
                m.insert("winner_rgb".into(), json!(rgb.iter().take(3).filter_map(|v| v.as_f64()).collect::<Vec<_>>()));
                m.insert("winner_factor".into(), json!(fac));
                let rect = nn.and_then(|n| n.get("rect")).or_else(|| fb.get("global_rect_on_winner"));
                if let Some(r) = rect {
                    m.insert("rect".into(), r.clone());
                }
                return Some(Value::Object(m));
            }
        }
    }
    for img in &session.images {
        let fb = &img.film_base;
        let is_win = fb.get("is_global_winner").and_then(|b| b.as_bool()).unwrap_or(false);
        let fac = img.frame_factor();
        let dmin = fb.get("applied_dmin").and_then(|v| v.as_array());
        if is_win {
            if let (Some(fac), Some(dmin)) = (fac, dmin) {
                if fac > 0.0 && dmin.len() >= 3 {
                    let mut m = Map::new();
                    m.insert("source_stem".into(), json!(img.stem));
                    m.insert("winner_rgb".into(), json!(dmin.iter().take(3).filter_map(|v| v.as_f64()).collect::<Vec<_>>()));
                    m.insert("winner_factor".into(), json!(fac));
                    if let Some(r) = fb.get("global_rect_on_winner") {
                        m.insert("rect".into(), r.clone());
                    }
                    return Some(Value::Object(m));
                }
            }
        }
    }
    None
}

/// Source-negative paths for (re)analysis: in run mode the exported roll's
/// TIFFs/JPEGs (including frames an earlier run failed), otherwise the loaded
/// frames whose negatives exist.
pub fn source_image_paths(session: &Session, run_mode: bool) -> Vec<PathBuf> {
    if !run_mode && !session.images.is_empty() {
        return session
            .images
            .iter()
            .filter_map(|im| im.negative_path.as_ref())
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .collect();
    }
    for pat in ["tif", "tiff", "jpg", "jpeg"] {
        let mut hits: Vec<PathBuf> = std::fs::read_dir(&session.dir)
            .map(|rd| {
                rd.filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| {
                        p.is_file()
                            && p.extension()
                                .and_then(|s| s.to_str())
                                .map(|s| s.eq_ignore_ascii_case(pat))
                                .unwrap_or(false)
                    })
                    .collect()
            })
            .unwrap_or_default();
        hits.sort();
        if !hits.is_empty() {
            return hits;
        }
    }
    if !session.images.is_empty() {
        return session
            .images
            .iter()
            .filter_map(|im| im.negative_path.as_ref())
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .collect();
    }
    Vec::new()
}

/// Locate `exif_params.txt`: next to the negatives, then the session folder
/// (the saved GT source for a working copy) and up to 3 parents.
pub fn find_exif_params(session: &Session, image_paths: &[PathBuf]) -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(p) = image_paths.first().and_then(|p| p.parent()) {
        cands.push(p.to_path_buf());
    }
    let base = session.gt_source.as_ref().unwrap_or(&session.dir);
    let mut d = Some(base.to_path_buf());
    for _ in 0..=3 {
        let Some(cur) = d else { break; };
        cands.push(cur.clone());
        d = cur.parent().map(|p| p.to_path_buf());
    }
    if let Some(p) = session.dir.parent() {
        cands.push(p.to_path_buf());
    }
    cands.push(session.dir.clone());
    for c in cands {
        let p = c.join("exif_params.txt");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// Run the full Rust pipeline for `preset_name` on `image_paths` into a
/// throw-away folder and return the resulting frames + constants. `exif_path`
/// supplies `exif_params.txt` (the pipeline reads it from its output folder).
pub fn run_reanalysis(
    preset_name: &str,
    bw_mode: &str,
    base_override: Option<Value>,
    image_paths: &[PathBuf],
    exif_path: Option<&Path>,
    progress: Option<pipeline::ProgressCb>,
) -> Result<(Vec<ImageData>, Value)> {
    if image_paths.is_empty() {
        bail!("no source negatives for this session");
    }
    let root = std::env::temp_dir().join("negadoctor_rs_reanalysis");
    std::fs::create_dir_all(&root)?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let out_dir = root.join(format!("{}_{}", std::process::id(), stamp));
    std::fs::create_dir_all(&out_dir)?;
    let cleanup = |dir: &Path| { let _ = std::fs::remove_dir_all(dir); };
    if let Some(ep) = exif_path {
        if let Err(e) = std::fs::copy(ep, out_dir.join("exif_params.txt")) {
            cleanup(&out_dir);
            return Err(anyhow!("cannot copy exif_params.txt: {e}"));
        }
    }
    let opts = AnalyzeOptions {
        preset: Some(preset_name.to_string()),
        bw_mode: bw_mode.to_string(),
        base_override,
        wall_time_s: None,
        tuning_overrides: None,
        progress,
    };
    let res = pipeline::run_analyze(image_paths, &out_dir, &opts);
    let loaded = match res {
        Ok(o) if o.frames_ok > 0 => session::load_debug_dir(&out_dir),
        Ok(_) => Err(anyhow!("no frames could be analyzed (source negatives missing?)")),
        Err(e) => Err(e),
    };
    cleanup(&out_dir);
    loaded
}

#[derive(Clone, Default)]
pub struct GtFrameState {
    pub border: Option<[f64; 4]>,
    pub old_crop_matches_want: bool,
    pub turn: Option<i32>,
    pub vignette: Option<Value>,
    pub vignette_info: Option<Value>,
    pub params: Option<Params>,
    pub bw_params: Option<([f64; 3], [f64; 3], [f64; 3])>,
    pub bw_record: Option<Value>,
}

#[derive(Clone, Default)]
pub struct GtCapture {
    pub pin: Option<Value>,
    pub frames: HashMap<String, GtFrameState>,
}

fn same_value(a: f64, b: f64) -> bool {
    (a - b).abs() <= (1e-6 * a.abs().max(b.abs())).max(1e-9)
}
fn same_rgb(a: &[f64; 3], b: &[f64; 3]) -> bool {
    (0..3).all(|i| same_value(a[i], b[i]))
}
fn same_border(a: [f64; 4], b: [f64; 4]) -> bool {
    (0..4).all(|i| (a[i] - b[i]).abs() <= 1e-6)
}
fn shown_border(img: &ImageData, ann: &Annotation) -> [f64; 4] {
    if let Some([x, y, cw, ch]) = ann.crop_correction {
        let w = img.width as f64;
        let h = img.height as f64;
        [
            x.max(0.0),
            y.max(0.0),
            (w - x - cw).max(0.0),
            (h - y - ch).max(0.0),
        ]
    } else {
        img.border_or_zero()
    }
}

/// Capture what the approved picture shows now, before a preset switch
/// replaces the frames (`_gt_capture`). `intent` "banding" is not handled
/// specially here except that the look still comes from the on-screen picture.
pub fn capture_gt(
    session: &Session,
    frozen: &HashSet<String>,
    pin: Option<Value>,
    saved_look: Option<&HashMap<String, Params>>,
) -> GtCapture {
    let look = frozen.contains("look");
    let crop = frozen.contains("crop");
    let orient = frozen.contains("orientation");
    let mut cap = GtCapture { pin, frames: HashMap::new() };
    if !look && !crop && !orient {
        return cap;
    }
    // shown params (parallel; each frame only loads its negative when needed)
    let shown: Vec<Option<Params>> = if look {
        use rayon::prelude::*;
        session.images.par_iter().map(|img| {
            if let Some(saved) = saved_look.and_then(|m| m.get(&img.stem)) {
                return Some(saved.clone());
            }
            let ann = session.annotations.get(&img.stem).cloned().unwrap_or_default();
            let lin = if session.needs_lin_for(img) {
                session.load_lin(img, true, true)
            } else {
                None
            };
            session.corrected_params(img, &ann, lin.as_ref()).or_else(|| img.params.clone())
        }).collect()
    } else {
        vec![None; session.images.len()]
    };
    for (i, img) in session.images.iter().enumerate() {
        let stem = img.stem.clone();
        let ann = session.annotations.get(&stem).cloned().unwrap_or_default();
        let mut st = GtFrameState::default();
        if crop {
            let want = shown_border(img, &ann);
            st.border = Some(want);
            if let Some(c) = ann.crop_correction {
                let w = img.width as f64;
                let h = img.height as f64;
                let from_crop = [
                    c[0].max(0.0),
                    c[1].max(0.0),
                    (w - c[0] - c[2]).max(0.0),
                    (h - c[1] - c[3]).max(0.0),
                ];
                st.old_crop_matches_want = same_border(from_crop, want);
            }
        }
        if orient {
            st.turn = Some(session.turn_of(img));
        }
        if look {
            st.vignette = img.raw.get("vignette").cloned();
            st.vignette_info = img.raw.get("vignette_info").cloned();
            if let Some(p) = shown[i].as_ref() {
                st.params = Some(p.clone());
                if img.bw {
                    st.bw_params = Some((p.dmin, p.wb_low, p.wb_high));
                    st.bw_record = img.raw.get("bw_neutral").cloned();
                }
            }
        }
        cap.frames.insert(stem, st);
    }
    cap
}

fn border_rect_from_want(want: [f64; 4], w: f64, h: f64) -> [f64; 4] {
    [want[0], want[1], w - want[0] - want[2], h - want[1] - want[3]]
}

/// Keep the approved picture on the freshly re-analyzed frames
/// (`_gt_materialize`): new values are AUTO, approved values that differ become
/// overrides (film base pin -> global_base, crop -> crop_correction, print/wb
/// differences -> overrides); the vignette, orientation and a B&W frame's
/// neutralization stay in the frames. Returns an informational note (or an
/// empty string when nothing was kept).
pub fn materialize_gt(session: &mut Session, cap: &GtCapture, frozen: &HashSet<String>) -> String {
    let look = frozen.contains("look");
    let crop = frozen.contains("crop");
    let orient = frozen.contains("orientation");
    let mut lines: Vec<String> = Vec::new();
    // --- film-base pin -> the source frame's global_base override
    if let Some(pin) = cap.pin.as_ref() {
        let src = pin.get("source_stem").and_then(|v| v.as_str()).map(|s| s.to_string());
        let rgb = pin.get("winner_rgb").and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_f64()).collect::<Vec<f64>>());
        let fac = pin.get("winner_factor").and_then(|v| v.as_f64());
        if let (Some(src), Some(rgb), Some(fac)) = (src, rgb, fac) {
            if rgb.len() >= 3
                && (session.annotations.contains_key(&src) || session.images.iter().any(|im| im.stem == src))
            {
                for (s, a) in session.annotations.iter_mut() {
                    if *s != src && a.global_base.is_some() {
                        a.global_base = None;
                    }
                }
                let ann = session.annotations.entry(src.clone()).or_default();
                ann.global_base = Some(GlobalBase { winner_rgb: [rgb[0], rgb[1], rgb[2]], winner_factor: fac });
                lines.push(format!("Film base: pinned as your global film base on {src}."));
            }
        }
    }
    // --- orientation, vignette, crop
    let mut crop_count = 0usize;
    let mut turn_count = 0usize;
    for i in 0..session.images.len() {
        let stem = session.images[i].stem.clone();
        let Some(st) = cap.frames.get(&stem) else { continue; };
        let mut ann = session.annotations.get(&stem).cloned().unwrap_or_default();
        if orient {
            if let Some(want) = st.turn {
                let auto = session.auto_turn(&session.images[i]);
                let new = if want == auto { None } else { Some(want) };
                if ann.orientation != new {
                    ann.orientation = new;
                }
                if new.is_some() { turn_count += 1; }
            }
        }
        if look {
            if let Some(v) = st.vignette.as_ref() {
                if let Some(obj) = session.images[i].raw.as_object_mut() {
                    obj.insert("vignette".into(), v.clone());
                    if let Some(vi) = st.vignette_info.as_ref() {
                        obj.insert("vignette_info".into(), vi.clone());
                    }
                }
                session.images[i].vignette = if v.is_null() {
                    None
                } else {
                    serde_json::from_value::<params::Vignette>(v.clone()).ok()
                };
            }
        }
        if crop {
            if let Some(want) = st.border {
                let old_crop = ann.crop_correction;
                let new_border = session.images[i].border_or_zero();
                if same_border(want, new_border) {
                    ann.crop_correction = None;
                } else if st.old_crop_matches_want && old_crop.is_some() {
                    ann.crop_correction = old_crop;
                } else {
                    let w = session.images[i].width as f64;
                    let h = session.images[i].height as f64;
                    ann.crop_correction = Some(border_rect_from_want(want, w, h));
                }
                if ann.crop_correction.is_some() { crop_count += 1; }
            }
        }
        session.annotations.insert(stem, ann);
    }
    if crop && cap.frames.values().any(|s| s.border.is_some()) {
        lines.push(format!("Crops: {crop_count} frame(s) differ from the new auto crop."));
    }
    if orient && cap.frames.values().any(|s| s.turn.is_some()) {
        lines.push(format!("Orientation: {turn_count} frame(s) differ from the new automatic turn (kept as your turns)."));
    }
    // --- look: approved print/wb values -> overrides against the new auto look
    if look {
        let need: Vec<usize> = (0..session.images.len())
            .filter(|&i| cap.frames.get(&session.images[i].stem).map(|s| s.params.is_some()).unwrap_or(false))
            .collect();
        let mut overridden = 0usize;
        for &i in &need {
            let stem = session.images[i].stem.clone();
            let st = cap.frames.get(&stem).cloned().unwrap_or_default();
            let want = st.params.unwrap();
            // B&W frame's own neutralization (no override for it)
            if session.images[i].bw {
                if let Some((dmin, wb_low, wb_high)) = st.bw_params {
                    if let Some(mut p) = session.images[i].params.clone() {
                        p.dmin = dmin;
                        p.wb_low = wb_low;
                        p.wb_high = wb_high;
                        session.images[i].set_params(&p);
                    }
                    if let Some(rec) = st.bw_record.as_ref() {
                        if let Some(obj) = session.images[i].raw.as_object_mut() {
                            obj.insert("bw_neutral".into(), rec.clone());
                        }
                    }
                }
            }
            let mut ann = session.annotations.get(&stem).cloned().unwrap_or_default();
            ann.print_overrides.clear();
            if !session.images[i].bw {
                ann.wb_overrides.clear();
            }
            // base = new auto look with crop/base overrides but no print/wb overrides
            let lin = if session.needs_lin_for(&session.images[i]) {
                session.load_lin(&session.images[i], true, true)
            } else {
                None
            };
            let base = session.corrected_params(&session.images[i], &ann, lin.as_ref())
                .or_else(|| session.images[i].params.clone())
                .unwrap_or_default();
            let mut po = std::collections::BTreeMap::new();
            let mut wo = std::collections::BTreeMap::new();
            for name in session::PRINT_PARAMS {
                let wv = match name {
                    "D_max" => want.d_max,
                    "offset" => want.offset,
                    "black" => want.black,
                    "gamma" => want.gamma,
                    "soft_clip" => want.soft_clip,
                    "exposure" => want.exposure,
                    _ => continue,
                };
                let bv = match name {
                    "D_max" => base.d_max,
                    "offset" => base.offset,
                    "black" => base.black,
                    "gamma" => base.gamma,
                    "soft_clip" => base.soft_clip,
                    "exposure" => base.exposure,
                    _ => continue,
                };
                if !same_value(wv, bv) {
                    po.insert(name.to_string(), wv);
                }
            }
            if !session.images[i].bw {
                if !same_rgb(&want.wb_low, &base.wb_low) {
                    wo.insert("shadows".to_string(), want.wb_low);
                }
                if !same_rgb(&want.wb_high, &base.wb_high) {
                    wo.insert("highlights".to_string(), want.wb_high);
                }
            }
            if !po.is_empty() || !wo.is_empty() {
                overridden += 1;
            }
            ann.print_overrides = po;
            ann.wb_overrides = wo;
            session.annotations.insert(stem, ann);
        }
        if !need.is_empty() {
            lines.push(format!(
                "Kept the picture this ground-truth session approved: the new analysis gives the AUTO values (X shows them), and what you approved is kept as your overrides where it differs (reset an override to take the preset's value)."
            ));
            lines.push(format!("Look: {overridden} of {} frame(s) carry overrides.", need.len()));
        }
    }
    lines.join("\n")
}
