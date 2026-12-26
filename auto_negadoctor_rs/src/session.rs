//! Session model: loading `{stem}_debug_nega.json` + annotations, applying the
//! user's live corrections, and writing the Python-compatible hand-off files
//! (`{stem}_annotations.json`, `applied_results.txt`, `banding_results.txt`,
//! `close_choices.txt`, `debug_report.txt`).
//!
//! Mirrors the relevant behaviour of `auto_negadoctor/debug_ui.py` and
//! `common/debug_ui_base.py`.  Phase 1 does not re-run the direct-NN inversion
//! model when a crop/film-base correction is made: the stored params are kept
//! (print/wb/film-base-preview overlays still apply).

use crate::banding::{self, Band};
use crate::imageio::{self, LoadedFrame};
use crate::orientation;
use crate::params::{self, Params, Vignette};
use anyhow::{anyhow, Result};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub const ANNOTATION_SUFFIX: &str = "_annotations.json";
pub const APPLIED_RESULTS_FILENAME: &str = "applied_results.txt";
pub const CLOSE_CHOICES_FILENAME: &str = "close_choices.txt";
pub const BANDING_RESULTS_FILENAME: &str = "banding_results.txt";
pub const REPORT_FILENAME: &str = "debug_report.txt";
pub const PATTERN_STRENGTH_MAX: f64 = 2.0;
pub const PATH_MAX_INVESTIGATION: f64 = 1.5;
const NORM_MAX: f64 = 1.5;
pub const FILM_BASE_PICK_WIN_FRAC: f64 = 0.016;

const NEG_EXTS: [&str; 4] = [".tif", ".tiff", ".jpg", ".jpeg"];
/// How many parent folders a missing `negative_path` is looked up in
/// (debug_ui.py's `_NEG_SEARCH_PARENTS` = 3: the session folder + 3 parents).
const NEG_SEARCH_PARENTS: usize = 3;

pub const PATCHES: [&str; 1] = ["film_base"];
pub const PRINT_PARAMS: [&str; 6] = [
    "D_max", "offset", "black", "gamma", "soft_clip", "exposure",
];
pub const WB_OVR_KEYS: [&str; 2] = ["shadows", "highlights"];

pub fn norm_xywh(rect: [f64; 4], w: f64, h: f64) -> [f64; 4] {
    [rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h]
}
pub fn denorm_xywh(rect: [f64; 4], w: f64, h: f64) -> [f64; 4] {
    if rect.iter().any(|v| v.abs() > NORM_MAX) {
        return rect.iter().map(|v| v.round()).collect::<Vec<_>>().try_into().unwrap();
    }
    [
        (rect[0] * w).round(),
        (rect[1] * h).round(),
        (rect[2] * w).round(),
        (rect[3] * h).round(),
    ]
}
pub fn norm_ltrb(border: [f64; 4], w: f64, h: f64) -> [f64; 4] {
    [border[0] / w, border[1] / h, border[2] / w, border[3] / h]
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct GlobalBase {
    pub winner_rgb: [f64; 3],
    pub winner_factor: f64,
}

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Annotation {
    pub patch_corrections: BTreeMap<String, [f64; 4]>,
    pub print_overrides: BTreeMap<String, f64>,
    pub wb_overrides: BTreeMap<String, [f64; 3]>,
    pub patch_notes: BTreeMap<String, String>,
    pub crop_correction: Option<[f64; 4]>,
    pub global_base: Option<GlobalBase>,
    pub orientation: Option<i32>,
    pub banding_strength: Option<f64>,
}

impl Annotation {
    pub fn has_any_edit(&self) -> bool {
        !self.patch_corrections.is_empty()
            || !self.print_overrides.is_empty()
            || !self.wb_overrides.is_empty()
            || self.crop_correction.is_some()
            || !self.patch_notes.is_empty()
    }
    pub fn clear_corrections(&mut self) {
        self.patch_corrections.clear();
        self.print_overrides.clear();
        self.wb_overrides.clear();
        self.crop_correction = None;
        self.orientation = None;
        self.banding_strength = None;
    }
}

#[derive(Clone, Debug)]
pub struct ImageData {
    pub stem: String,
    pub negative_path: Option<String>,
    pub bw: bool,
    pub width: usize,
    pub height: usize,
    pub exif: Value,
    pub border: Option<[f64; 4]>,
    pub film_base: Value,
    pub vignette: Option<Vignette>,
    pub params: Option<Params>,
    pub inversion_nn: Option<Value>,
    pub orientation_nn: Option<Value>,
    pub banding: Vec<Band>,
    pub banding_roll: Option<Value>,
    pub raw: Value,
}

fn num_array<const N: usize>(v: &Value) -> Option<[f64; N]> {
    let a = v.as_array()?;
    if a.len() < N { return None; }
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = a[i].as_f64()?;
    }
    Some(out)
}

impl ImageData {
    pub fn preset_label(&self) -> Option<String> {
        self.raw
            .get("preset")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
    }

    /// Update both the typed params and the stored JSON copy (`raw`) plus the
    /// hex blob (used when a materialized GT frame carries its approved look).
    pub fn set_params(&mut self, p: &Params) {
        self.params = Some(p.clone());
        if let Some(obj) = self.raw.as_object_mut() {
            obj.insert("params".into(), serde_json::to_value(p).unwrap_or(Value::Null));
            obj.insert("params_hex".into(), json!(p.encode_hex()));
        } else {
            self.raw = json!({"params": serde_json::to_value(p).unwrap_or(Value::Null)});
        }
    }

    pub fn from_value(v: Value) -> Result<Self> {
        let stem = v.get("stem").and_then(|x| x.as_str()).ok_or_else(|| anyhow!("session frame has no stem"))?.to_string();
        let width = v.get("width").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let height = v.get("height").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let params = v.get("params").and_then(|p| serde_json::from_value::<Params>(p.clone()).ok());
        let vignette = v.get("vignette").and_then(|p| {
            if p.is_null() { None } else { serde_json::from_value::<Vignette>(p.clone()).ok() }
        });
        let banding = v.get("banding").and_then(|b| serde_json::from_value::<Vec<Band>>(b.clone()).ok()).unwrap_or_default();
        let border = v.get("border").and_then(|b| num_array::<4>(b));
        let inversion_nn = v.get("inversion_nn").cloned();
        let orientation_nn = v.get("orientation_nn").cloned();
        let film_base = v.get("film_base").cloned().unwrap_or(Value::Null);
        let banding_roll = v.get("banding_roll").cloned().filter(|x| !x.is_null());
        Ok(Self {
            stem,
            negative_path: v.get("negative_path").and_then(|x| x.as_str()).map(|s| s.to_string()),
            bw: v.get("bw").and_then(|x| x.as_bool()).unwrap_or(false),
            width,
            height,
            exif: v.get("exif").cloned().unwrap_or(Value::Null),
            border,
            film_base,
            vignette,
            params,
            inversion_nn,
            orientation_nn,
            banding,
            banding_roll,
            raw: v,
        })
    }

    pub fn border_or_zero(&self) -> [f64; 4] {
        self.border.unwrap_or([0.0, 0.0, 0.0, 0.0])
    }

    pub fn frame_factor(&self) -> Option<f64> {
        let f = self.exif.get("exposure_factor")?.as_f64()?;
        if f > 0.0 { Some(f) } else { None }
    }

    /// The NN base's rect on THIS frame when this frame is the NN winner
    /// (`film_base.nn.rect`), or the recorded auto winner's rect
    /// (`film_base.auto_base.rect`). Fallback for saved sessions whose
    /// `global_rect_on_winner` is missing (a saved user override had no rect).
    pub fn nn_winner_rect_here(&self) -> Option<[f64; 4]> {
        let fb = &self.film_base;
        if let Some(auto) = fb.get("auto_base") {
            let stem = auto.get("stem").or_else(|| auto.get("winner_stem")).and_then(|v| v.as_str());
            if stem == Some(self.stem.as_str()) {
                if let Some(r) = auto.get("rect").and_then(|r| num_array::<4>(r)) {
                    return Some(r);
                }
            }
        }
        let nn = fb.get("nn")?;
        if nn.get("winner_stem").and_then(|v| v.as_str()) == Some(self.stem.as_str()) {
            return nn.get("rect").and_then(|r| num_array::<4>(r));
        }
        None
    }

    pub fn detected_rect(&self, patch: &str) -> Option<[f64; 4]> {
        if patch == "film_base" {
            let fb = &self.film_base;
            if let Some(local) = fb.get("local") {
                if let Some(r) = local.get("rect").and_then(|r| num_array::<4>(r)) {
                    return Some(r);
                }
            }
            let winner = fb.get("is_global_winner").and_then(|b| b.as_bool()).unwrap_or(false);
            if winner {
                if let Some(r) = fb.get("global_rect_on_winner").and_then(|r| num_array::<4>(r)) {
                    return Some(r);
                }
                return self.nn_winner_rect_here();
            }
            return None;
        }
        self.raw.get("patches").and_then(|p| p.get(patch)).and_then(|p| p.get("rect")).and_then(|r| num_array::<4>(r))
    }

    pub fn effective_rect(&self, ann: &Annotation, patch: &str) -> Option<[f64; 4]> {
        ann.patch_corrections.get(patch).copied().or_else(|| self.detected_rect(patch))
    }

    pub fn default_win(&self, ann: &Annotation, patch: &str) -> f64 {
        self.effective_rect(ann, patch)
            .map(|r| r[2])
            .unwrap_or_else(|| (self.width as f64 * FILM_BASE_PICK_WIN_FRAC).max(16.0))
    }

    pub fn effective_film_base_rgb(&self, ann: &Annotation, lin: Option<&LoadedFrame>) -> Option<[f64; 3]> {
        ann.patch_corrections.get("film_base")
            .and_then(|r| neg_rgb_at(lin?, *r))
            .or_else(|| self.detected_rect("film_base").and_then(|r| neg_rgb_at(lin?, r)))
    }

    pub fn block_name(&self) -> Option<i32> {
        self.orientation_nn.as_ref().and_then(|o| {
            if o.get("error").map(|e| !e.is_null() && e.as_bool().unwrap_or(false)).unwrap_or(false) { return None; }
            o.get("turn").and_then(|t| t.as_i64()).map(|t| t as i32)
        })
    }

    pub fn model_suggestion(&self) -> Option<Value> {
        let o = self.orientation_nn.as_ref()?;
        if !o.is_object() { return None; }
        if let Some(e) = o.get("error") {
            if !e.is_null() && e.as_bool().unwrap_or(true) { return None; }
        }
        let _ = o.get("turn")?.as_i64()?;
        Some(o.clone())
    }
}

#[derive(Clone)]
pub struct Session {
    /// Folder annotations/report are written to. For a saved ground-truth
    /// session this is the temp WORKING COPY; otherwise the opened folder.
    pub dir: PathBuf,
    /// Folder darktable's Lua reads the hand-off files from (`close_choices.txt`,
    /// `applied_results.txt`, `banding_results.txt`). The opened folder; for a
    /// saved ground-truth session its working copy hands off there.
    pub handoff_dir: PathBuf,
    /// Film-type mode last used for analysis (`auto` / `on` / `off`).
    pub bw_mode: String,
    pub images: Vec<ImageData>,
    pub annotations: HashMap<String, Annotation>,
    pub constants: Value,
    pub orient_states: HashMap<String, orientation::FrameState>,
    pub sources: HashMap<String, String>,
    pub apply_mode: bool,
    /// The opened saved ground-truth session, when editing a working copy.
    pub gt_source: Option<PathBuf>,
    /// Temp working copy to discard on exit (a saved ground-truth session).
    pub working_copy: Option<PathBuf>,
    pub read_only: bool,
}

/// debug_ui.py's `_relocate_negatives`: a moved/reopened session's
/// `negative_path` may point to an old temp export folder - look for
/// `<stem>.<ext>` in the session folder and up to 3 parents.
fn relocate_negatives(images: &mut [ImageData], base: &Path) {
    for img in images {
        let exists = img
            .negative_path
            .as_ref()
            .map(|p| Path::new(p).exists())
            .unwrap_or(false);
        if exists {
            continue;
        }
        let mut d = Some(base.to_path_buf());
        for _ in 0..=NEG_SEARCH_PARENTS {
            let Some(dir) = d else { break; };
            let mut found = None;
            for ext in NEG_EXTS {
                let cand = dir.join(format!("{}{}", img.stem, ext));
                if cand.exists() {
                    found = Some(cand);
                    break;
                }
            }
            if let Some(f) = found {
                img.negative_path = Some(f.to_string_lossy().to_string());
                break;
            }
            d = dir.parent().map(|p| p.to_path_buf());
        }
    }
}

fn is_session_file(name: &str) -> bool {
    name.ends_with(ANNOTATION_SUFFIX)
        || name.ends_with("_debug_nega.json")
        || name == "gt_session.json"
        || name == orientation::STATE_FILE
}

/// A saved ground-truth session (`gt_session.json` in the folder, not itself a
/// working copy) is READ-ONLY: copy its settings/markings to a fresh temp
/// folder and edit that instead (add_gt_roll.open_working_copy). Returns the
/// working copy folder.
fn make_working_copy(src: &Path) -> Result<PathBuf> {
    let root = std::env::temp_dir().join("negadoctor_rs_gt_edit");
    std::fs::create_dir_all(&root)
        .map_err(|e| anyhow!("cannot create {}: {}", root.display(), e))?;
    let roll = src
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("gt");
    let name = src
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("session");
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let work = root.join(format!("{}__{}__{}_{}", roll, name, std::process::id(), stamp));
    std::fs::create_dir_all(&work)
        .map_err(|e| anyhow!("cannot create {}: {}", work.display(), e))?;
    for entry in std::fs::read_dir(src).map_err(|e| anyhow!("cannot read {}: {}", src.display(), e))? {
        let entry = entry.map_err(|e| anyhow!("cannot read {}: {}", src.display(), e))?;
        let p = entry.path();
        let Some(fname) = p.file_name().and_then(|n| n.to_str()) else { continue; };
        if p.is_file() && is_session_file(fname) {
            let dest = work.join(fname);
            if let Err(e) = std::fs::copy(&p, &dest) {
                let _ = std::fs::remove_dir_all(&work);
                return Err(anyhow!("cannot copy {} to {}: {}", p.display(), dest.display(), e));
            }
        }
    }
    Ok(work)
}

/// Read every `*_debug_nega.json` in `dir` (sorted) -> (images without the
/// shared constants block, constants block from the first file).
pub fn load_debug_dir(dir: &Path) -> Result<(Vec<ImageData>, Value)> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| anyhow!("cannot read session dir {}: {}", dir.display(), e))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).map(|n| n.ends_with("_debug_nega.json")).unwrap_or(false))
        .collect();
    files.sort();
    let mut images = Vec::new();
    let mut constants = Value::Object(Map::new());
    for f in files {
        let text = std::fs::read_to_string(&f).map_err(|e| anyhow!("cannot read {}: {}", f.display(), e))?;
        let mut v: Value = serde_json::from_str(&text).map_err(|e| anyhow!("bad JSON in {}: {}", f.display(), e))?;
        if let Some(obj) = v.as_object_mut() {
            if constants.as_object().map(|o| o.is_empty()).unwrap_or(true) {
                if let Some(c) = obj.get("constants") {
                    constants = c.clone();
                }
            }
            obj.remove("constants");
        }
        images.push(ImageData::from_value(v)?);
    }
    if images.is_empty() {
        return Err(anyhow!("no *_debug_nega.json files in {}", dir.display()));
    }
    Ok((images, constants))
}

/// Re-write every `{stem}_debug_nega.json` from the in-memory frames (the
/// active preset's constants + label), matching Python's
/// `_persist_active_session` / `write_session_dicts` on a preset switch.
pub fn persist_debug_session(session: &Session, preset_label: Option<&str>) -> Result<()> {
    for img in &session.images {
        let mut v = img.raw.clone();
        if let Some(obj) = v.as_object_mut() {
            obj.insert("constants".into(), session.constants.clone());
            if let Some(label) = preset_label {
                obj.insert("preset".into(), json!(label));
            } else if !obj.contains_key("preset") {
                obj.insert("preset".into(), Value::Null);
            }
        }
        let path = session.dir.join(format!("{}_debug_nega.json", img.stem));
        std::fs::write(&path, serde_json::to_string_pretty(&v)?)
            .map_err(|e| anyhow!("cannot write {}: {}", path.display(), e))?;
    }
    Ok(())
}

pub fn parse_source_paths(path: &Path) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else { return out; };
    for line in text.lines() {
        if let Some((stem, p)) = line.split_once('|') {
            let s = stem.trim();
            let p = p.trim();
            if !s.is_empty() && !p.is_empty() {
                out.insert(s.to_string(), p.to_string());
            }
        }
    }
    out
}

fn find_sources(dirs: &[PathBuf]) -> HashMap<String, String> {
    for d in dirs {
        let mut cands = vec![d.clone()];
        if let Some(p) = d.parent() { cands.push(p.to_path_buf()); }
        for c in cands {
            let f = c.join("source_paths.txt");
            if f.is_file() {
                return parse_source_paths(&f);
            }
        }
    }
    HashMap::new()
}

impl Session {
    /// Open a session the UI edits. A saved ground-truth session is edited in
    /// a temp working copy (its folder gets only the hand-off files).
    pub fn load(dir: &Path, apply_mode: bool) -> Result<Self> {
        Self::load_inner(dir, apply_mode, true)
    }

    /// Open a session folder in place (CLI helpers: --headless-apply, --check,
    /// --render) - no ground-truth working-copy wrapper.
    pub fn load_plain(dir: &Path, apply_mode: bool) -> Result<Self> {
        Self::load_inner(dir, apply_mode, false)
    }

    fn load_inner(dir: &Path, apply_mode: bool, allow_work_copy: bool) -> Result<Self> {
        let has_debug = std::fs::read_dir(dir)
            .ok()
            .map(|rd| {
                rd.filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().to_string()))
                    .any(|n| n.ends_with("_debug_nega.json"))
            })
            .unwrap_or(false);
        if !has_debug && dir.join("review_meta.json").is_file() {
            // A meta-only calibration-review session: the UI builds its first
            // roll in-window (run_calibration.build_roll_review's port).
            return Ok(Self {
                dir: dir.to_path_buf(),
                handoff_dir: dir.to_path_buf(),
                bw_mode: "auto".to_string(),
                images: Vec::new(),
                annotations: HashMap::new(),
                constants: Value::Object(Map::new()),
                orient_states: HashMap::new(),
                sources: HashMap::new(),
                apply_mode,
                gt_source: None,
                working_copy: None,
                read_only: false,
            });
        }
        let (mut images, constants) = load_debug_dir(dir)?;
        relocate_negatives(&mut images, dir);
        let mut annotations = HashMap::new();
        for img in &images {
            let mut ann = Annotation::default();
            let p = dir.join(format!("{}{}", img.stem, ANNOTATION_SUFFIX));
            if let Ok(text) = std::fs::read_to_string(&p) {
                if let Ok(v) = serde_json::from_str::<Value>(&text) {
                    ann = annotation_from_json(img, &v);
                }
            }
            annotations.insert(img.stem.clone(), ann);
        }
        let dirs = vec![dir.to_path_buf()];
        let sources = find_sources(&dirs);
        let orient_states = orientation::find_state_file(&dirs, 0)
            .map(|p| orientation::load_states(&p, &sources))
            .unwrap_or_default();
        // A saved ground-truth session (gt_session.json + a roll folder layout)
        // is READ-ONLY: edit a temp working copy; the GT folder only receives
        // the hand-off files (applied_results.txt etc.), as Python's debug UI does.
        let is_gt = allow_work_copy
            && dir.join("gt_session.json").is_file()
            && !dir.join(".gt_work.json").is_file();
        let (work_dir, handoff_dir, working_copy) = if is_gt {
            match make_working_copy(dir) {
                Ok(w) => (w.clone(), dir.to_path_buf(), Some(w)),
                Err(e) => {
                    eprintln!("Warning: GT working copy failed ({e}); editing in place");
                    (dir.to_path_buf(), dir.to_path_buf(), None)
                }
            }
        } else {
            (dir.to_path_buf(), dir.to_path_buf(), None)
        };
        Ok(Self {
            dir: work_dir,
            handoff_dir,
            bw_mode: "auto".to_string(),
            images,
            annotations,
            constants,
            orient_states,
            sources,
            apply_mode,
            gt_source: if is_gt { Some(dir.to_path_buf()) } else { None },
            working_copy,
            read_only: is_gt,
        })
    }

    /// Remove the temp working copy of a saved ground-truth session (no-op for
    /// an ordinary opened folder). Idempotent.
    pub fn cleanup(&mut self) {
        if let Some(w) = self.working_copy.take() {
            let _ = std::fs::remove_dir_all(&w);
            if let Some(parent) = w.parent() {
                let _ = std::fs::remove_dir(parent); // only succeeds when empty
            }
        }
    }

    pub fn global_base_override(&self) -> Option<(String, GlobalBase)> {
        for img in &self.images {
            if let Some(ann) = self.annotations.get(&img.stem) {
                if let Some(gb) = &ann.global_base {
                    return Some((img.stem.clone(), gb.clone()));
                }
            }
        }
        None
    }

    pub fn dt_turn(&self, img: &ImageData) -> i32 {
        self.orient_states.get(&img.stem).map(|s| s.auto).unwrap_or(orientation::NONE)
    }

    pub fn auto_turn(&self, img: &ImageData) -> i32 {
        let dt = self.dt_turn(img);
        if dt != orientation::NONE { return dt; }
        img.block_name().unwrap_or(orientation::NONE)
    }

    pub fn turn_of(&self, img: &ImageData) -> i32 {
        let o = self.annotations.get(&img.stem).and_then(|a| a.orientation);
        match o {
            Some(c) => c,
            None => self.auto_turn(img),
        }
    }

    pub fn apply_flip(&self, img: &ImageData) -> (Option<(i32, i32)>, i32) {
        let dt = self.dt_turn(img);
        let Some(st) = self.orient_states.get(&img.stem) else { return (None, dt); };
        let Some(base) = st.base else { return (None, dt); };
        let turn = self.turn_of(img);
        if turn == dt {
            return (st.now.map(|n| (n, base)), dt);
        }
        let Some(code) = orientation::apply_code(st, turn) else { return (None, dt); };
        (Some((code, base)), turn)
    }

    pub fn pattern_strength(&self, img: &ImageData) -> f64 {
        self.annotations.get(&img.stem)
            .and_then(|a| a.banding_strength)
            .unwrap_or(1.0)
    }

    pub fn frame_bands(&self, img: &ImageData, banding_on: bool) -> Vec<Band> {
        if !banding_on || img.banding.is_empty() { return Vec::new(); }
        banding::frame_bands(&img.banding, self.pattern_strength(img))
    }

    pub fn load_lin(&self, img: &ImageData, vignette_on: bool, banding_on: bool) -> Option<LoadedFrame> {
        let path = img.negative_path.as_ref()?;
        let p = Path::new(path);
        if !p.exists() { return None; }
        let vig = if vignette_on { img.vignette.as_ref() } else { None };
        let bands = self.frame_bands(img, banding_on);
        imageio::load_frame(p, vig, if bands.is_empty() { None } else { Some(&bands) }).ok()
    }

    pub fn global_base_dmin(&self, img: &ImageData) -> Option<[f64; 3]> {
        let active = self.global_base_override().map(|(_, gb)| gb);
        global_base_dmin_for(img, active.as_ref())
    }

    /// Whether showing/recording this frame needs its linear negative loaded
    /// (a film-base rect correction is sampled on it; a corrected crop / moved
    /// film base re-runs the direct NN on it).
    pub fn needs_lin_for(&self, img: &ImageData) -> bool {
        let ann = self.annotations.get(&img.stem);
        if let Some(a) = ann {
            if a.patch_corrections.contains_key("film_base") {
                return true;
            }
            if a.crop_correction.is_some() && img.raw.get("inversion_nn").is_some() {
                return true;
            }
        }
        if self.global_base_dmin(img).is_some() && img.raw.get("inversion_nn").is_some() {
            return true;
        }
        false
    }

    pub fn corrected_params(
        &self,
        img: &ImageData,
        ann: &Annotation,
        lin: Option<&LoadedFrame>,
    ) -> Option<Params> {
        let active = self.global_base_override().map(|(_, gb)| gb);
        corrected_params_for(img, ann, lin, active.as_ref())
    }

    /// What the frame shows (overrides over stored params), or stored params.
    pub fn shown_params(&self, img: &ImageData, lin_with_corrections: Option<&LoadedFrame>) -> Option<Params> {
        if let Some(a) = self.annotations.get(&img.stem) {
            if let Some(p) = self.corrected_params(img, a, lin_with_corrections) {
                return Some(p);
            }
        }
        img.params.clone()
    }

    pub fn crop_positions(&self, img: &ImageData) -> Option<[f64; 4]> {
        let (w, h) = (img.width as f64, img.height as f64);
        if w <= 0.0 || h <= 0.0 { return None; }
        let ann = self.annotations.get(&img.stem);
        let (left, top, right, bottom) = if let Some(crop) = ann.and_then(|a| a.crop_correction) {
            let [x, y, cw, ch] = crop;
            (x / w, y / h, (x + cw) / w, (y + ch) / h)
        } else {
            let [l, t, r, b] = img.border?;
            (l / w, t / h, (w - r) / w, (h - b) / h)
        };
        let l = left.clamp(0.0, 1.0);
        let t = top.clamp(0.0, 1.0);
        let r = right.clamp(0.0, 1.0);
        let b = bottom.clamp(0.0, 1.0);
        if r <= l || b <= t { return None; }
        Some([l, t, r, b])
    }

    pub fn shown_film_base(&self) -> Option<Value> {
        let by_stem: HashMap<&str, &ImageData> = self.images.iter().map(|i| (i.stem.as_str(), i)).collect();
        if let Some((src, gb)) = self.global_base_override() {
            if let Some(img) = by_stem.get(src.as_str()) {
                let w = img.width as f64;
                let h = img.height as f64;
                let fac = gb.winner_factor;
                let corr = self.annotations.get(&img.stem).and_then(|a| a.patch_corrections.get("film_base")).copied();
                let win = img.detected_rect("film_base");
                let rect = corr.map(|r| norm_xywh(r, w, h))
                    .or_else(|| win.map(|r| norm_xywh(r, w, h)));
                let rgb_norm: Vec<f64> = gb.winner_rgb.iter().map(|v| v / fac).collect();
                return Some(json!({
                    "source": "override",
                    "stem": img.stem,
                    "rect": rect,
                    "rgb_norm": rgb_norm,
                }));
            }
        }
        let mut sorted: Vec<&ImageData> = self.images.iter().collect();
        sorted.sort_by(|a, b| a.stem.cmp(&b.stem));
        for img in sorted {
            let is_win = img.film_base.get("is_global_winner").and_then(|b| b.as_bool()).unwrap_or(false);
            let fac = img.frame_factor();
            let applied = img.film_base.get("applied_dmin").and_then(|r| num_array::<3>(r));
            if !is_win { continue; }
            let (Some(fac), Some(applied)) = (fac, applied) else { continue; };
            let win = img.detected_rect("film_base");
            let rect = win.map(|r| norm_xywh(r, img.width as f64, img.height as f64));
            let rgb_norm: Vec<f64> = applied.iter().map(|v| v / fac).collect();
            return Some(json!({
                "source": "approved_auto",
                "stem": img.stem,
                "rect": rect,
                "rgb_norm": rgb_norm,
            }));
        }
        None
    }

    pub fn shown_record(&self, img: &ImageData, lin_corrected: Option<&LoadedFrame>) -> Option<Value> {
        let params = self.shown_params(img, lin_corrected)?;
        let w = img.width as f64;
        let h = img.height as f64;
        let ann = self.annotations.get(&img.stem);
        let (crop, src) = if let Some(c) = ann.and_then(|a| a.crop_correction) {
            (norm_xywh(c, w, h), "hand")
        } else {
            let [l, t, r, b] = img.border_or_zero();
            ([l / w, t / h, (w - l - r) / w, (h - t - b) / h], "auto")
        };
        let mut rec = json!({
            "params": serde_json::to_value(&params).unwrap_or(Value::Null),
            "crop": crop,
            "crop_source": src,
            "vignette": img.vignette.as_ref().map(|v| serde_json::to_value(v).unwrap_or(Value::Null)),
            "orientation": self.turn_of(img),
        });
        if let Some(fb) = self.shown_film_base() {
            rec["film_base"] = fb;
        }
        Some(rec)
    }

    pub fn annotation_json(&self, img: &ImageData, lin_corrected: Option<&LoadedFrame>) -> Value {
        let ann = self.annotations.get(&img.stem).cloned().unwrap_or_default();
        let w = img.width as f64;
        let h = img.height as f64;
        let p = img.params.as_ref();
        let params_val = img.raw.get("params").cloned().unwrap_or(Value::Null);
        let mut out_corr = Map::new();
        for (patch, rect) in &ann.patch_corrections {
            let det = img.detected_rect(patch);
            out_corr.insert(patch.clone(), json!({
                "detected": det.map(|r| norm_xywh(r, w, h)),
                "corrected": norm_xywh(*rect, w, h),
            }));
        }
        let mut out_over = Map::new();
        for (name, val) in &ann.print_overrides {
            out_over.insert(name.clone(), json!({
                "applied": params_val.get(name).cloned().unwrap_or(Value::Null),
                "corrected": val,
            }));
        }
        let mut out_wb = Map::new();
        for (kind, wb) in &ann.wb_overrides {
            let key = if kind == "shadows" { "wb_low" } else { "wb_high" };
            out_wb.insert(kind.clone(), json!({
                "applied": params_val.get(key).cloned().unwrap_or(Value::Null),
                "corrected": wb,
            }));
        }
        let mut out = Map::new();
        out.insert("stem".into(), json!(img.stem));
        out.insert("patch_corrections".into(), Value::Object(out_corr));
        out.insert("print_overrides".into(), Value::Object(out_over));
        out.insert("wb_overrides".into(), Value::Object(out_wb));
        let notes: Map<String, Value> = ann.patch_notes.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        out.insert("patch_notes".into(), Value::Object(notes));
        if let Some(crop) = ann.crop_correction {
            out.insert("crop_correction".into(), json!({
                "auto_border": img.border.map(|b| norm_ltrb(b, w, h)),
                "corrected": norm_xywh(crop, w, h),
            }));
        }
        if let Some(gb) = &ann.global_base {
            out.insert("global_base".into(), json!({
                "winner_rgb": gb.winner_rgb,
                "winner_factor": gb.winner_factor,
            }));
        }
        if let Some(o) = ann.orientation {
            out.insert("orientation".into(), json!({
                "auto": self.auto_turn(img),
                "corrected": o,
            }));
        }
        if let Some(k) = ann.banding_strength {
            out.insert("banding_strength".into(), json!((k * 10000.0).round() / 10000.0));
        }
        if let Some(rec) = self.shown_record(img, lin_corrected) {
            out.insert("shown".into(), rec);
        }
        let _ = p;
        Value::Object(out)
    }

    pub fn save_annotations(&self, img: &ImageData, lin_corrected: Option<&LoadedFrame>) -> Result<()> {
        let path = self.dir.join(format!("{}{}", img.stem, ANNOTATION_SUFFIX));
        let v = self.annotation_json(img, lin_corrected);
        let text = serde_json::to_string_pretty(&v)?;
        std::fs::write(&path, text).map_err(|e| anyhow!("cannot write {}: {}", path.display(), e))
    }
}

pub fn global_base_dmin_for(img: &ImageData, active: Option<&GlobalBase>) -> Option<[f64; 3]> {
    let fb = &img.film_base;
    let baked = fb.get("base_override").filter(|x| !x.is_null()).and_then(|b| {
        Some(GlobalBase {
            winner_rgb: num_array::<3>(b.get("winner_rgb")?)?,
            winner_factor: b.get("winner_factor")?.as_f64()?,
        })
    });
    let target = active.cloned();
    if same_base(baked.as_ref(), target.as_ref()) {
        return None;
    }
    let target = match target {
        Some(t) => t,
        None => {
            let auto = fb.get("auto_base")?;
            let winner_rgb = num_array::<3>(auto.get("winner_rgb")?)?;
            let winner_factor = auto.get("winner_factor")?.as_f64()?;
            if winner_rgb.iter().all(|v| *v == 0.0) || winner_factor <= 0.0 { return None; }
            GlobalBase { winner_rgb, winner_factor }
        }
    };
    let factor = img.frame_factor()?;
    let scale = factor / target.winner_factor;
    let mut out = [0.0; 3];
    for c in 0..3 {
        out[c] = params::clamp(target.winner_rgb[c] * scale, params::DMIN_RANGE);
    }
    Some(out)
}

pub fn corrected_params_for(
    img: &ImageData,
    ann: &Annotation,
    lin: Option<&LoadedFrame>,
    active: Option<&GlobalBase>,
) -> Option<Params> {
    let p = img.params.clone()?;
    let gbase_dmin = global_base_dmin_for(img, active);
    let bw = img.bw;
    let has_wb = !bw && !ann.wb_overrides.is_empty();
    let crop = ann.crop_correction.is_some();
    if ann.patch_corrections.is_empty() && ann.print_overrides.is_empty()
        && !has_wb && !crop && gbase_dmin.is_none() {
        return None;
    }
    let mut out = p.clone();
    if let Some(d) = gbase_dmin {
        out.dmin = if bw { params::bw_level(p.dmin, d) } else { d };
    }
    if let Some(rect) = ann.patch_corrections.get("film_base") {
        if let Some(lin) = lin {
            if let Some(rgb) = neg_rgb_at(lin, *rect) {
                let v = if bw { params::bw_level(p.dmin, rgb) } else { rgb };
                out.dmin = [
                    params::clamp(v[0], params::DMIN_RANGE),
                    params::clamp(v[1], params::DMIN_RANGE),
                    params::clamp(v[2], params::DMIN_RANGE),
                ];
            }
        }
    }
    // The direct NN re-runs on a corrected crop / moved film base
    // (debug_ui.py's _nn_repredict): the frame's own inversion model with the
    // roll context saved in its `inversion_nn` record.
    let film_base_changed = !same_rgb(&out.dmin, &p.dmin);
    let crop_border: Option<[f64; 4]> = ann.crop_correction.map(|c| {
        let x = c[0] as i64;
        let y = c[1] as i64;
        let cw = c[2] as i64;
        let ch = c[3] as i64;
        let w = img.width as i64;
        let h = img.height as i64;
        [
            x.max(0) as f64,
            y.max(0) as f64,
            (w - x - cw).max(0) as f64,
            (h - y - ch).max(0) as f64,
        ]
    });
    let needs_repredict = crop_border.is_some() || film_base_changed;
    if needs_repredict {
        if let (Some(lin), Some(inv)) = (lin, img.raw.get("inversion_nn")) {
            let skipped = inv.get("skipped").and_then(|v| v.as_bool()).unwrap_or(false)
                || inv.get("error").map(|v| !v.is_null()).unwrap_or(false);
            let model_ref = inv.get("model_ref").and_then(|v| v.as_str());
            if !skipped && model_ref.is_some() && inv.get("roll_ctx").map(|v| !v.is_null()).unwrap_or(false) {
                let model_ref = model_ref.unwrap_or("");
                let roll_ctx: Vec<f64> = inv
                    .get("roll_ctx")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                    .unwrap_or_default();
                let exp = inv
                    .get("exposure_ratio")
                    .and_then(|v| v.as_f64())
                    .filter(|v| *v != 0.0)
                    .unwrap_or(1.0);
                let border = crop_border.unwrap_or_else(|| img.border_or_zero());
                match crate::nn_direct::get_model(model_ref, None) {
                    Ok(model) => {
                        let bw_wb = if bw {
                            Some((out.wb_low, out.wb_high))
                        } else {
                            None
                        };
                        match model.predict_frame(
                            &lin.lin,
                            lin.width,
                            lin.height,
                            border,
                            out.dmin,
                            &roll_ctx,
                            exp,
                            bw,
                            out.film_stock,
                            bw_wb,
                        ) {
                            Ok(q) => {
                                out.wb_low = q.wb_low;
                                out.wb_high = q.wb_high;
                                out.d_max = q.d_max;
                                out.offset = q.offset;
                                out.black = q.black;
                                out.gamma = q.gamma;
                                out.soft_clip = q.soft_clip;
                                out.exposure = q.exposure;
                            }
                            Err(e) => {
                                eprintln!("Warning: NN repredict failed for {}: {}", img.stem, e);
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "Warning: inversion model '{}' for {} unavailable: {}",
                            model_ref, img.stem, e
                        );
                    }
                }
            }
        }
    }
    if !bw {
        if let Some(wb) = ann.wb_overrides.get("shadows") {
            out.wb_low = *wb;
        }
        if let Some(wb) = ann.wb_overrides.get("highlights") {
            out.wb_high = *wb;
        }
    }
    for (name, val) in &ann.print_overrides {
        let v = params::clamp(*val, params::print_range(name));
        match name.as_str() {
            "D_max" => out.d_max = v,
            "offset" => out.offset = v,
            "black" => out.black = v,
            "gamma" => out.gamma = v,
            "soft_clip" => out.soft_clip = v,
            "exposure" => out.exposure = v,
            _ => {}
        }
    }
    Some(out)
}

fn same_rgb(a: &[f64; 3], b: &[f64; 3]) -> bool {
    for i in 0..3 {
        let (x, y) = (a[i], b[i]);
        if (x - y).abs() > 1e-6 * x.abs().max(y.abs()).max(1e-12) { return false; }
    }
    true
}
fn same_base(a: Option<&GlobalBase>, b: Option<&GlobalBase>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => same_rgb(&x.winner_rgb, &y.winner_rgb)
            && (x.winner_factor - y.winner_factor).abs() <= 1e-6 * x.winner_factor.max(y.winner_factor),
        _ => false,
    }
}

pub fn neg_rgb_at(lin: &LoadedFrame, rect: [f64; 4]) -> Option<[f64; 3]> {
    let x = rect[0] as i64;
    let y = rect[1] as i64;
    let w = rect[2] as i64;
    let h = rect[3] as i64;
    let iw = lin.width as i64;
    let ih = lin.height as i64;
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + w).min(iw);
    let y1 = (y + h).min(ih);
    if x1 <= x0 || y1 <= y0 { return None; }
    // numpy's axis-0 mean over a float32 (N,3) array accumulates each channel
    // sequentially in float32 and divides in float32 (debug_ui.py's
    // `_neg_rgb_at`): match it exactly.
    let mut sum = [0.0f32; 3];
    let mut n = 0u32;
    for yy in y0..y1 {
        for xx in x0..x1 {
            let i = ((yy as usize) * lin.width + xx as usize) * 3;
            sum[0] += lin.lin[i];
            sum[1] += lin.lin[i + 1];
            sum[2] += lin.lin[i + 2];
            n += 1;
        }
    }
    let nf = n as f32;
    Some([
        (sum[0] / nf) as f64,
        (sum[1] / nf) as f64,
        (sum[2] / nf) as f64,
    ])
}

fn annotation_from_json(img: &ImageData, v: &Value) -> Annotation {
    let mut ann = Annotation::default();
    let w = img.width as f64;
    let h = img.height as f64;
    if let Some(map) = v.get("patch_corrections").and_then(|x| x.as_object()) {
        for (patch, entry) in map {
            if !PATCHES.contains(&patch.as_str()) { continue; }
            if let Some(c) = entry.get("corrected").and_then(|r| num_array::<4>(r)) {
                ann.patch_corrections.insert(patch.clone(), denorm_xywh(c, w, h));
            }
        }
    }
    if let Some(map) = v.get("print_overrides").and_then(|x| x.as_object()) {
        for (name, entry) in map {
            if !PRINT_PARAMS.contains(&name.as_str()) { continue; }
            if let Some(val) = entry.get("corrected").and_then(|x| x.as_f64()) {
                ann.print_overrides.insert(name.clone(), val);
            }
        }
    }
    if let Some(map) = v.get("wb_overrides").and_then(|x| x.as_object()) {
        for (kind, entry) in map {
            if !WB_OVR_KEYS.contains(&kind.as_str()) { continue; }
            if let Some(wb) = entry.get("corrected").and_then(|x| num_array::<3>(x)) {
                if wb.iter().all(|x| x.is_finite()) {
                    ann.wb_overrides.insert(kind.clone(), wb);
                }
            }
        }
    }
    if let Some(crop) = v.get("crop_correction") {
        if let Some(c) = crop.get("corrected").and_then(|r| num_array::<4>(r)) {
            ann.crop_correction = Some(denorm_xywh(c, w, h));
        }
    }
    if let Some(map) = v.get("patch_notes").and_then(|x| x.as_object()) {
        for (p, n) in map {
            let ok = PATCHES.contains(&p.as_str()) || PRINT_PARAMS.contains(&p.as_str())
                || p == "wb_shadows" || p == "wb_highlights" || p == "crop";
            if ok {
                if let Some(s) = n.as_str() {
                    if !s.is_empty() { ann.patch_notes.insert(p.clone(), s.to_string()); }
                }
            }
        }
    }
    if let Some(gb) = v.get("global_base") {
        if let (Some(rgb), Some(fac)) = (gb.get("winner_rgb").and_then(|x| num_array::<3>(x)), gb.get("winner_factor").and_then(|x| x.as_f64())) {
            if rgb.iter().all(|x| x.is_finite()) && fac > 0.0 {
                ann.global_base = Some(GlobalBase { winner_rgb: rgb, winner_factor: fac });
            }
        }
    }
    if let Some(o) = v.get("orientation") {
        if let Some(code) = o.get("corrected").and_then(|x| x.as_i64()) {
            if (0..8).contains(&code) { ann.orientation = Some(code as i32); }
        }
    }
    if let Some(k) = v.get("banding_strength").and_then(|x| x.as_f64()) {
        if k.is_finite() {
            ann.banding_strength = Some(k.clamp(0.0, PATTERN_STRENGTH_MAX));
        }
    }
    ann
}

// ---------------------------------------------------------------------------
// Hand-off outputs
// ---------------------------------------------------------------------------

pub fn write_close_choices(dir: &Path, apply: bool, delete_temp: bool) -> Result<()> {
    let path = dir.join(CLOSE_CHOICES_FILENAME);
    std::fs::write(&path, format!("apply={}\ndelete_temp={}\n", apply as i32, delete_temp as i32))
        .map_err(|e| anyhow!("cannot write {}: {}", path.display(), e))
}

/// Derive final params per frame (parallel), then write applied_results.txt and
/// banding_results.txt into the session directory.
pub fn write_apply_results(session: &Session) -> Result<()> {
    use rayon::prelude::*;
    let todo: Vec<&ImageData> = session.images.iter().filter(|i| i.params.is_some()).collect();
    let finals: Vec<Params> = todo.par_iter().map(|img| {
        let ann = session.annotations.get(&img.stem).cloned().unwrap_or_default();
        let lin = if session.needs_lin_for(img) {
            session.load_lin(img, true, true)
        } else {
            None
        };
        if let Some(p) = session.corrected_params(img, &ann, lin.as_ref()) {
            return p;
        }
        img.params.clone().unwrap()
    }).collect();

    let mut lines = Vec::new();
    for (img, final_params) in todo.iter().zip(finals.iter()) {
        let params_hex = final_params.encode_hex();
        let mut crop = session.crop_positions(img);
        let (flip, turn) = session.apply_flip(img);
        if let Some(c) = crop {
            if turn != 0 {
                crop = Some(orientation::map_positions(turn, c));
            }
        }
        let crop_str = match crop {
            None => "none".to_string(),
            Some(c) => format!("{:.6},{:.6},{:.6},{:.6}", c[0], c[1], c[2], c[3]),
        };
        let mut line = format!("OK|{}|params={}|crop={}", img.stem, params_hex, crop_str);
        if let Some((f, fb)) = flip {
            line += &format!("|flip={}|flip_base={}", f, fb);
        }
        lines.push(line);
    }
    let path = session.handoff_dir.join(APPLIED_RESULTS_FILENAME);
    let mut text = lines.join("\n");
    if !lines.is_empty() { text.push('\n'); }
    std::fs::write(&path, text).map_err(|e| anyhow!("cannot write {}: {}", path.display(), e))?;
    write_banding_results(session)?;
    Ok(())
}

pub fn write_banding_results(session: &Session) -> Result<()> {
    let path = session.handoff_dir.join(BANDING_RESULTS_FILENAME);
    let is_scanner = session.images.iter().any(|i| i.banding_roll.is_some());
    if !is_scanner {
        let _ = std::fs::remove_file(&path);
        return Ok(());
    }
    let mut lines = Vec::new();
    for img in &session.images {
        let mut des = None;
        if !img.banding.is_empty() {
            if let Some(src) = session.sources.get(&img.stem) {
                let sp = Path::new(src);
                if sp.is_file() {
                    let k = session.pattern_strength(img);
                    if let Some(d) = banding::design(&img.banding, sp, Some(k)) {
                        let _ = banding::write_pfm(&d);
                        des = Some(d);
                    }
                }
            }
        }
        lines.extend(banding::results_lines(&img.stem, des.as_ref()));
    }
    let mut text = lines.join("\n");
    if !lines.is_empty() { text.push('\n'); }
    std::fs::write(&path, text).map_err(|e| anyhow!("cannot write {}: {}", path.display(), e))?;
    Ok(())
}

fn fmt_dmin_pct(rgb: &[f64; 3]) -> String {
    rgb.iter().map(|v| format!("{:.2}%", params::clamp(*v, params::DMIN_RANGE) * 100.0)).collect::<Vec<_>>().join(", ")
}
pub fn fmt_print(name: &str, val: f64) -> String {
    match name {
        "D_max" => format!("{:.2}", val),
        "offset" => format!("{:+.2}%", val * 100.0),
        "black" => format!("{:+.2}%", val * 100.0),
        "gamma" => format!("{:.2}", val),
        "soft_clip" => format!("{:.2}%", val * 100.0),
        "exposure" => format!("{:+.2} EV", if val > 0.0 { val.log2() } else { 0.0 }),
        _ => format!("{:.3}", val),
    }
}

/// Python `repr` of a JSON value (how the Python report prints the constants).
fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => {
            let s = n.to_string();
            if let Some((mant, exp)) = s.split_once(['e', 'E']) {
                let (sign, digits) = if let Some(d) = exp.strip_prefix('-') {
                    ("-", d)
                } else if let Some(d) = exp.strip_prefix('+') {
                    ("+", d)
                } else {
                    ("+", exp)
                };
                if digits.len() == 1 {
                    format!("{}e{}0{}", mant, sign, digits)
                } else {
                    format!("{}e{}{}", mant, sign, digits)
                }
            } else {
                s
            }
        }
        Value::String(s) => {
            if s.contains('\'') && !s.contains('"') {
                format!("\"{}\"", s.replace('\\', "\\\\"))
            } else {
                format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
            }
        }
        Value::Array(a) => {
            let parts: Vec<String> = a.iter().map(py_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(o) => {
            let parts: Vec<String> = o
                .iter()
                .map(|(k, v)| format!("{}: {}", py_repr(&Value::String(k.clone())), py_repr(v)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}
fn print_label(name: &str) -> &'static str {
    match name {
        "D_max" => "D max (dynamic range)",
        "offset" => "scan exposure bias",
        "black" => "paper black (density correction)",
        "gamma" => "paper grade (gamma)",
        "soft_clip" => "paper gloss (specular highlights)",
        "exposure" => "print exposure adjustment",
        _ => "",
    }
}
fn fmt_rect(rect: Option<[f64; 4]>, img: &ImageData) -> String {
    match rect {
        None => "none".into(),
        Some([x, y, w, h]) => format!(
            "{:.3},{:.3},{:.3},{:.3}",
            x / img.width as f64, y / img.height as f64,
            w / img.width as f64, h / img.height as f64
        ),
    }
}

pub fn write_debug_report(session: &Session) -> Result<()> {
    let now = chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
    let mut lines: Vec<String> = vec![
        "AUTO NEGADOCTOR DEBUG REPORT".into(),
        format!("Generated: {}", now),
        format!("Export dir: {}", session.dir.display()),
        format!("Images processed: {}", session.images.len()),
    ];
    if let Some(w) = session
        .images
        .first()
        .and_then(|i| i.raw.get("run_wall_time_s"))
        .and_then(|v| v.as_f64())
    {
        lines.push(format!("Run wall time: {:.1}s", w));
    }
    lines.extend([
        String::new(),
        "Detection constants at time of run:".into(),
    ]);
    if let Some(obj) = session.constants.as_object() {
        let mut keys: Vec<&String> = obj.keys().collect();
        keys.sort();
        for k in keys {
            let v = &obj[k];
            let vs = match v {
                Value::String(s) => s.clone(),
                _ => py_repr(v),
            };
            lines.push(format!("  {} = {}", k, vs));
        }
    }
    lines.push(String::new());

    let mut corrected_by_patch: BTreeMap<String, usize> = BTreeMap::new();
    for p in PATCHES { corrected_by_patch.insert(p.into(), 0); }
    let mut overridden_by_param: BTreeMap<String, usize> = BTreeMap::new();
    for p in PRINT_PARAMS { overridden_by_param.insert(p.into(), 0); }
    let mut wb_count: BTreeMap<String, usize> = BTreeMap::new();
    wb_count.insert("shadows".into(), 0);
    wb_count.insert("highlights".into(), 0);
    let mut crop_count = 0usize;
    let mut with_corr = 0usize;

    for img in &session.images {
        let ann = session.annotations.get(&img.stem).cloned().unwrap_or_default();
        let p = img.params.as_ref();
        let fb = &img.film_base;
        lines.push("=".repeat(48));
        let mut head = format!("IMAGE: {}  ({} x {} px)", img.stem, img.width, img.height);
        if fb.get("is_global_winner").and_then(|b| b.as_bool()).unwrap_or(false) {
            if fb.get("base_override").map(|x| !x.is_null()).unwrap_or(false) {
                head += "  [GLOBAL BASE SOURCE \u{2014} user override]";
            } else {
                head += "  [GLOBAL BASE WINNER]";
            }
        }
        lines.push(head);
        if let Some(p) = p {
            lines.push(format!("  D min={}  D_max={:.3}  offset={:.3}", fmt_dmin_pct(&p.dmin), p.d_max, p.offset));
            lines.push(format!(
                "  wb_low=({:.4},{:.4},{:.4})  wb_high=({:.4},{:.4},{:.4})",
                p.wb_low[0], p.wb_low[1], p.wb_low[2], p.wb_high[0], p.wb_high[1], p.wb_high[2]
            ));
            lines.push(format!(
                "  paper black={}  paper grade(gamma)={}  paper gloss={}  print exposure={}",
                fmt_print("black", p.black), fmt_print("gamma", p.gamma),
                fmt_print("soft_clip", p.soft_clip), fmt_print("exposure", p.exposure)
            ));
        }
        if ann.patch_corrections.is_empty() && ann.print_overrides.is_empty() && ann.wb_overrides.is_empty()
            && ann.crop_correction.is_none() && ann.patch_notes.is_empty() {
            lines.push("  No corrections \u{2014} accepted.".into());
            lines.push(String::new());
            continue;
        }
        if !ann.patch_corrections.is_empty() || !ann.print_overrides.is_empty() || !ann.wb_overrides.is_empty() || ann.crop_correction.is_some() {
            with_corr += 1;
        }
        if let Some(crop) = ann.crop_correction {
            crop_count += 1;
            let [l, t, r, b] = img.border_or_zero();
            let auto_rect = [l, t, img.width as f64 - l - r, img.height as f64 - t - b];
            lines.push(String::new());
            lines.push(format!("  CROP CORRECTION (true content area, x,y,w,h as frac of frame): {}", fmt_rect(Some(crop), img)));
            lines.push(format!("    auto border-trim rect was: {}", fmt_rect(Some(auto_rect), img)));
        }
        if !ann.patch_corrections.is_empty() {
            lines.push(String::new());
            lines.push("  CORRECTED PATCHES (detected was wrong):".into());
            for patch in PATCHES {
                let Some(&corr) = ann.patch_corrections.get(patch) else { continue; };
                *corrected_by_patch.get_mut(patch).unwrap() += 1;
                let det = img.detected_rect(patch);
                let mut line = format!(
                    "    {:<10} detected={}  ->  corrected={} (x,y,w,h frac)",
                    patch, fmt_rect(det, img), fmt_rect(Some(corr), img)
                );
                let _ = &mut line;
                lines.push(line);
                if let Some(d) = det {
                    if (corr[2], corr[3]) != (d[2], d[3]) {
                        lines.push(format!(
                            "      size changed {:.3}x{:.3} -> {:.3}x{:.3} (frac)",
                            d[2] / img.width as f64, d[3] / img.height as f64,
                            corr[2] / img.width as f64, corr[3] / img.height as f64
                        ));
                    }
                }
            }
        }
        if !ann.print_overrides.is_empty() {
            lines.push(String::new());
            lines.push("  PRINT PARAM OVERRIDES (applied -> corrected):".into());
            for name in PRINT_PARAMS {
                let Some(&val) = ann.print_overrides.get(name) else { continue; };
                *overridden_by_param.get_mut(name).unwrap() += 1;
                if let Some(p) = p {
                    let applied = match name {
                        "D_max" => Some(p.d_max), "offset" => Some(p.offset), "black" => Some(p.black),
                        "gamma" => Some(p.gamma), "soft_clip" => Some(p.soft_clip), "exposure" => Some(p.exposure),
                        _ => None,
                    };
                    if let Some(a) = applied {
                        lines.push(format!("    {:<38} {} -> {}", print_label(name), fmt_print(name, a), fmt_print(name, val)));
                    } else {
                        lines.push(format!("    {:<38} -> {}", print_label(name), fmt_print(name, val)));
                    }
                } else {
                    lines.push(format!("    {:<38} -> {}", print_label(name), fmt_print(name, val)));
                }
            }
        }
        if !ann.wb_overrides.is_empty() {
            lines.push(String::new());
            lines.push("  WB WHEEL OVERRIDES (auto -> chosen) \u{2014} tuning ground truth:".into());
            for (key, param_name) in [("shadows", "wb_shadows"), ("highlights", "wb_highlights")] {
                let Some(chosen) = ann.wb_overrides.get(key) else { continue; };
                *wb_count.get_mut(key).unwrap() += 1;
                let mut line = format!("    {:<10} chosen ({:.3}, {:.3}, {:.3})", key, chosen[0], chosen[1], chosen[2]);
                if let Some(p) = p {
                    let applied = if key == "shadows" { p.wb_low } else { p.wb_high };
                    line += &format!("  vs auto ({:.3}, {:.3}, {:.3})", applied[0], applied[1], applied[2]);
                }
                lines.push(line);
                let _ = param_name;
            }
        }
        if !ann.patch_notes.is_empty() {
            lines.push(String::new());
            lines.push("  USER NOTES:".into());
            for key in PATCHES.iter().copied().chain(PRINT_PARAMS).chain(["wb_shadows", "wb_highlights", "crop"]) {
                if let Some(n) = ann.patch_notes.get(key) {
                    lines.push(format!("    {:<10} {}", key, n));
                }
            }
        }
        lines.push(String::new());
    }
    lines.push("=".repeat(48));
    lines.push("SUMMARY".into());
    lines.push(format!("  Total corrected patches: {}", corrected_by_patch.values().sum::<usize>()));
    for p in PATCHES { lines.push(format!("    {:<10} {}", p, corrected_by_patch[p])); }
    lines.push(format!("  Total print overrides: {}", overridden_by_param.values().sum::<usize>()));
    for p in PRINT_PARAMS { lines.push(format!("    {:<10} {}", p, overridden_by_param[p])); }
    lines.push(format!("  Total wb wheel overrides: {}", wb_count.values().sum::<usize>()));
    for k in ["shadows", "highlights"] { lines.push(format!("    {:<10} {}", k, wb_count[k])); }
    lines.push(format!("  Crop corrections: {}", crop_count));
    lines.push(format!("  Images with corrections: {} / {}", with_corr, session.images.len()));
    lines.push(String::new());

    let path = session.dir.join(REPORT_FILENAME);
    std::fs::write(&path, lines.join("\n")).map_err(|e| anyhow!("cannot write {}: {}", path.display(), e))
}

pub fn write_shown_records(session: &Session) -> Result<()> {
    for img in &session.images {
        let lin = if session.needs_lin_for(img) {
            session.load_lin(img, true, true)
        } else { None };
        session.save_annotations(img, lin.as_ref())?;
    }
    Ok(())
}

pub fn render_to_rgb8(
    lin: &LoadedFrame,
    params: &Params,
) -> Vec<u8> {
    params::render_srgb8(&lin.lin, lin.width, lin.height, params)
}

pub fn render_preview_data(
    lin: &LoadedFrame,
    params: &Params,
) -> (Vec<u8>, usize, usize) {
    let rgb = render_to_rgb8(lin, params);
    (rgb, lin.width, lin.height)
}
