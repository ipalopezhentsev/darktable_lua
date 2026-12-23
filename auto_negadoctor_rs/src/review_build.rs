//! Calibration-review roll builder (port of `run_calibration.build_roll_review`):
//! runs the Rust pipeline twice for one roll of a finished calibration session
//! (fitted preset/model vs the base/live preset), builds the FITTED / live / GT
//! review payloads and writes the review debug sessions + `review_meta.json`.

use crate::params::Params;
use crate::pipeline::{self, AnalyzeOptions};
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct RunOut {
    frames: HashMap<String, Value>,
    order: Vec<String>,
}

fn read_debug_values(dir: &Path) -> Result<RunOut> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| anyhow!("cannot read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|s| s.to_str()).map(|n| n.ends_with("_debug_nega.json")).unwrap_or(false))
        .collect();
    files.sort();
    let mut frames = HashMap::new();
    let mut order = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(&f)?;
        let v: Value = serde_json::from_str(&text)?;
        let Some(stem) = v.get("stem").and_then(|s| s.as_str()).map(|s| s.to_string()) else { continue; };
        order.push(stem.clone());
        frames.insert(stem, v);
    }
    Ok(RunOut { frames, order })
}

fn run_review_pass(
    images: &[PathBuf],
    exif_files: &[PathBuf],
    preset: &str,
    overrides: Option<Value>,
    progress: Option<pipeline::ProgressCb>,
) -> Result<RunOut> {
    let root = std::env::temp_dir().join("negadoctor_rs_review_build");
    std::fs::create_dir_all(&root)?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let out_dir = root.join(format!("{}_{}", std::process::id(), stamp));
    std::fs::create_dir_all(&out_dir)?;
    let cleanup = |d: &Path| { let _ = std::fs::remove_dir_all(d); };
    if let Some(ex) = exif_files.first() {
        if ex.is_file() {
            let _ = std::fs::copy(ex, out_dir.join("exif_params.txt"));
        }
    }
    let opts = AnalyzeOptions {
        preset: Some(preset.to_string()),
        bw_mode: "auto".to_string(),
        base_override: None,
        wall_time_s: None,
        tuning_overrides: overrides,
        progress,
    };
    let res = pipeline::run_analyze(images, &out_dir, &opts);
    let loaded = match res {
        Ok(o) if o.frames_ok > 0 => read_debug_values(&out_dir),
        Ok(_) => Err(anyhow!("no frames could be analyzed for the review roll")),
        Err(e) => Err(e),
    };
    cleanup(&out_dir);
    loaded
}

fn review_payload(kind: &str, frame: &Value) -> Option<Value> {
    match kind {
        "crop" => frame.get("border").map(|b| json!({"border": b})),
        "vignette" => Some(json!({"vignette": frame.get("vignette").cloned().unwrap_or(Value::Null)})),
        _ => {
            let p = frame.get("params").filter(|v| !v.is_null())?;
            let hex = frame.get("params_hex").cloned().unwrap_or(Value::Null);
            Some(json!({"params": p, "params_hex": hex}))
        }
    }
}

fn rect_to_px(rect: &[f64; 4], w: f64, h: f64) -> [i64; 4] {
    let is_norm = rect.iter().all(|v| v.abs() <= 1.5);
    if !is_norm {
        return [
            rect[0].round_ties_even() as i64,
            rect[1].round_ties_even() as i64,
            rect[2].round_ties_even() as i64,
            rect[3].round_ties_even() as i64,
        ];
    }
    [
        (rect[0] * w).round_ties_even() as i64,
        (rect[1] * h).round_ties_even() as i64,
        (rect[2] * w).round_ties_even() as i64,
        (rect[3] * h).round_ties_even() as i64,
    ]
}

fn newest_gt_session(roll_dir: &Path) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(roll_dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir() && p.join("gt_session.json").is_file())
        .collect();
    dirs.sort();
    dirs.pop()
}

fn gt_payloads(kind: &str, roll_dir: &Path, fitted: &RunOut) -> HashMap<String, Value> {
    let mut out = HashMap::new();
    let Some(gt_dir) = newest_gt_session(roll_dir) else { return out; };
    let Ok(rd) = std::fs::read_dir(&gt_dir) else { return out; };
    for f in rd.filter_map(|e| e.ok().map(|e| e.path())) {
        let Some(name) = f.file_name().and_then(|s| s.to_str()).map(|s| s.to_string()) else { continue; };
        if !name.ends_with("_annotations.json") { continue; }
        let Ok(text) = std::fs::read_to_string(&f) else { continue; };
        let Ok(v) = serde_json::from_str::<Value>(&text) else { continue; };
        let stem = v.get("stem").and_then(|s| s.as_str()).map(|s| s.to_string())
            .unwrap_or_else(|| name.trim_end_matches("_annotations.json").to_string());
        let Some(fr) = fitted.frames.get(&stem) else { continue; };
        match kind {
            "inversion" => {
                if let Some(pv) = v.get("shown").and_then(|s| s.get("params")).filter(|p| p.is_object()) {
                    if let Ok(p) = serde_json::from_value::<Params>(pv.clone()) {
                        out.insert(stem, json!({"params": pv, "params_hex": p.encode_hex()}));
                    }
                }
            }
            "crop" => {
                let rect_val = v.get("shown").and_then(|s| s.get("crop"))
                    .or_else(|| v.get("crop_correction").and_then(|c| c.get("corrected")));
                let Some(arr) = rect_val.and_then(|r| r.as_array()) else { continue; };
                let vals: Vec<f64> = arr.iter().filter_map(|x| x.as_f64()).collect();
                if vals.len() < 4 { continue; }
                let rect = [vals[0], vals[1], vals[2], vals[3]];
                let w = fr.get("width").and_then(|x| x.as_f64()).unwrap_or(0.0);
                let h = fr.get("height").and_then(|x| x.as_f64()).unwrap_or(0.0);
                if w <= 0.0 || h <= 0.0 { continue; }
                let [x, y, cw, ch] = rect_to_px(&rect, w, h);
                out.insert(stem, json!({"border": [x, y, w as i64 - x - cw, h as i64 - y - ch]}));
            }
            _ => {}
        }
    }
    out
}

/// Build `roll_id`'s review into `review_dir`. Returns `Ok(None)` when the roll
/// has no local source images. `progress` (optional) receives 0..100 as the two
/// pipeline passes run (Python's `build_roll_review(..., progress)`).
pub fn build_roll_review(
    session_dir: &Path,
    roll_id: &str,
    review_dir: &Path,
    progress: Option<Arc<dyn Fn(f64) + Send + Sync>>,
) -> Result<Option<String>> {
    let phase_cb = |lo: f64, hi: f64| -> Option<pipeline::ProgressCb> {
        let p = progress.clone()?;
        Some(Arc::new(move |done, total| {
            if total > 0 {
                p(lo + (hi - lo) * (done as f64 / total as f64));
            }
        }))
    };
    let cfg_text = std::fs::read_to_string(session_dir.join("config.json"))
        .map_err(|e| anyhow!("cannot read {}/config.json: {e}", session_dir.display()))?;
    let config: Value = serde_json::from_str(&cfg_text)?;
    let kind = config.get("kind").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let ui_kind = match kind.as_str() {
        "inversion_nn_direct" | "film_base_nn" | "inversion" => "inversion",
        "crop_nn" | "crop" => "crop",
        "vignette" => "vignette",
        "orientation_nn" => bail!("an orientation_nn session can't be reviewed in the debug UI: pick a preset whose orientation stage uses it"),
        other => bail!("a {other} session can't be reviewed in the debug UI (retired / unsupported kind)"),
    };
    let rolls_root = pipeline::find_repo_path_pub("auto_negadoctor/tests/fixtures/rolls")
        .ok_or_else(|| anyhow!("cannot find auto_negadoctor/tests/fixtures/rolls"))?;
    let roll_dir = rolls_root.join(roll_id);
    let mut images: Vec<PathBuf> = std::fs::read_dir(&roll_dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()).map(|s| s == "tif").unwrap_or(false))
                .collect()
        })
        .unwrap_or_default();
    images.sort();
    if images.is_empty() {
        return Ok(None);
    }
    let exif_file = roll_dir.join("exif_params.txt");
    let exif_files: Vec<PathBuf> = if exif_file.is_file() { vec![exif_file] } else { Vec::new() };
    let base_preset = config
        .get("base_preset")
        .and_then(|v| v.as_str())
        .or_else(|| config.get("fit").and_then(|f| f.get("base_preset")).and_then(|v| v.as_str()))
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string();

    // live run = base preset; fitted run = base + model override (trainer kinds)
    // or the fitted tuning overrides (vignette / legacy kinds)
    let mut fitted_over = Map::new();
    let model_field = match kind.as_str() {
        "inversion_nn_direct" => Some("INVERSION_NN_MODEL"),
        "film_base_nn" => Some("FILM_BASE_NN_MODEL"),
        "crop_nn" => Some("CROP_NN_MODEL"),
        _ => None,
    };
    if let Some(field) = model_field {
        let model_dir = session_dir.join("model");
        if model_dir.join("model.json").is_file() {
            fitted_over.insert(field.into(), json!(model_dir.to_string_lossy().to_string()));
        }
    } else if let Ok(txt) = std::fs::read_to_string(session_dir.join("results.json")) {
        if let Ok(res) = serde_json::from_str::<Value>(&txt) {
            if let Some(fit) = res.get("fitted").and_then(|f| f.as_object()) {
                for (k, v) in fit {
                    fitted_over.insert(k.clone(), v.clone());
                }
            }
        }
    }
    let fitted_overrides = if fitted_over.is_empty() { None } else { Some(Value::Object(fitted_over)) };

    let live_run = run_review_pass(&images, &exif_files, &base_preset, None, phase_cb(0.0, 48.0))?;
    let fitted_run = run_review_pass(&images, &exif_files, &base_preset, fitted_overrides, phase_cb(50.0, 98.0))?;
    let gt = gt_payloads(ui_kind, &roll_dir, &fitted_run);

    // live payloads (fall back to fitted where live failed a frame)
    let mut live_payloads: HashMap<String, Value> = HashMap::new();
    for stem in &fitted_run.order {
        let lp = live_run.frames.get(stem).and_then(|fr| review_payload(ui_kind, fr));
        if let Some(p) = lp {
            live_payloads.insert(stem.clone(), p);
        }
    }

    // clear previous roll's frame files from the review dir
    if let Ok(rd) = std::fs::read_dir(review_dir) {
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path();
            if p.file_name().and_then(|s| s.to_str()).map(|n| n.ends_with("_debug_nega.json")).unwrap_or(false) {
                let _ = std::fs::remove_file(p);
            }
        }
    }
    // write the fitted run's frames with the review payloads attached
    for stem in &fitted_run.order {
        let Some(fr) = fitted_run.frames.get(stem) else { continue; };
        let Some(fit_payload) = review_payload(ui_kind, fr) else { continue; };
        let mut v = fr.clone();
        let live_payload = live_payloads.get(stem).cloned().unwrap_or_else(|| fit_payload.clone());
        let mut review = Map::new();
        review.insert("fitted".into(), fit_payload);
        review.insert("live".into(), live_payload);
        if let Some(g) = gt.get(stem) {
            review.insert("gt".into(), g.clone());
        }
        if let Some(obj) = v.as_object_mut() {
            obj.insert("review_kind".into(), json!(ui_kind));
            obj.insert("review".into(), Value::Object(review));
        }
        let path = review_dir.join(format!("{stem}_debug_nega.json"));
        std::fs::write(&path, format!("{}\n", serde_json::to_string_pretty(&v)?))?;
    }
    let rolls: Vec<String> = config
        .get("rolls")
        .and_then(|r| r.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    let meta = json!({
        "session_dir": session_dir.to_string_lossy().to_string(),
        "kind": kind,
        "rolls": rolls,
        "current_roll": roll_id,
    });
    std::fs::write(review_dir.join("review_meta.json"), format!("{}\n", serde_json::to_string_pretty(&meta)?))?;
    if let Some(p) = &progress {
        p(100.0);
    }
    Ok(Some(roll_id.to_string()))
}
