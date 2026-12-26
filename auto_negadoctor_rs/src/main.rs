//! `nega-debug`: Rust reimplementation of the auto_negadoctor debug UI.
//!
//! Usage:
//!   nega-debug <session_dir> [--apply]
//!   nega-debug --choose-dir [--apply]
//!   nega-debug --render <session_dir> <stem> <out.png> [--compare-default] [--negative]
//!   nega-debug --headless-apply <session_dir>
//!   nega-debug --check <session_dir>

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use nega_rs::imageio;
use nega_rs::params;
use nega_rs::session::{self, ImageData, Session};
use nega_rs::ui;
use std::io::Write;
use std::path::{Path, PathBuf};

fn usage() {
    println!(
        "Usage: nega-debug <session_dir> [--apply]\n\
         \x20      nega-debug --choose-dir [--apply]\n\
         \x20      nega-debug --render <session_dir> <stem> <out.png> [--compare-default] [--negative]\n\
         \x20      nega-debug --headless-apply <session_dir>\n\
         \x20      nega-debug --check <session_dir>\n\
         \x20      nega-debug --nn-check <session_dir>\n\
         \x20      nega-debug --nn-predict <session_dir> <stem> [--border l,t,r,b] [--dmin r,g,b]\n\
         \x20      nega-debug --film-base-check <session_dir>\n\
         \x20      nega-debug --film-base-predict <session_dir> [--model NAME] [--bw 0|1]\n\
         \x20      nega-debug --crop-check <session_dir> [--model NAME]\n\
         \x20      nega-debug --crop-predict <session_dir> [--model NAME]\n\
         \x20      nega-debug --orientation-check <session_dir> [--model NAME]\n\
         \x20      nega-debug --banding-analyse <out.json> <image>...\n\
         \x20      nega-debug --review <calibration_session_dir> [roll_id]\n\
         \x20      nega-debug --analyze [--preset NAME] [--bw-mode auto|on|off] <image>..."
    );
}

fn pick_folder(title: &str) -> Option<String> {
    #[cfg(target_os = "windows")]
    {
        let script = format!(
            "Add-Type -AssemblyName System.Windows.Forms; \
             $d = New-Object System.Windows.Forms.FolderBrowserDialog; \
             $d.Description = '{}'; \
             if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ [Console]::Out.Write($d.SelectedPath) }}",
            title.replace('\'', "''")
        );
        let out = std::process::Command::new("powershell")
            .args(["-NoProfile", "-STA", "-Command", &script])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("osascript")
            .args([
                "-e",
                &format!("POSIX path of (choose folder with prompt \"{}\")", title),
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let out = std::process::Command::new("zenity")
            .args(["--file-selection", "--directory", "--title", title])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() { None } else { Some(s) }
    }
}

fn fmt_rect(rect: Option<[f64; 4]>, img: &ImageData) -> String {
    match rect {
        None => "none".into(),
        Some([x, y, w, h]) => format!(
            "{:.4},{:.4},{:.4},{:.4}",
            x / img.width as f64,
            y / img.height as f64,
            w / img.width as f64,
            h / img.height as f64
        ),
    }
}

fn headless_apply(dir: &Path) -> anyhow::Result<()> {
    let session = Session::load_plain(dir, true)?;
    for img in &session.images {
        let lin = if session.needs_lin_for(img) {
            session.load_lin(img, true, true)
        } else {
            None
        };
        session.save_annotations(img, lin.as_ref())?;
    }
    session::write_apply_results(&session)?;
    session::write_debug_report(&session)?;
    println!("Annotation files written to: {}", dir.display());
    println!("Applied results written to: {}", dir.join(session::APPLIED_RESULTS_FILENAME).display());
    if session.images.iter().any(|i| i.banding_roll.is_some()) {
        println!("Banding results written to: {}", dir.join(session::BANDING_RESULTS_FILENAME).display());
    }
    println!("Debug report written to: {}", dir.join(session::REPORT_FILENAME).display());
    Ok(())
}

fn check_session(dir: &Path) -> anyhow::Result<()> {
    let session = Session::load_plain(dir, false)?;
    println!("session: {}", dir.display());
    println!("images: {}", session.images.len());
    for (i, img) in session.images.iter().enumerate() {
        let ann = session.annotations.get(&img.stem).cloned().unwrap_or_default();
        let bef = img.params.as_ref().map(|p| p.encode_hex()).unwrap_or_default();
        let p = session.corrected_params(img, &ann, None);
        let aft = p.as_ref().map(|p| p.encode_hex()).unwrap_or_else(|| bef.clone());
        println!(
            " #{i} stem={} {}x{} bw={} params={} corrected={} shown_params={} turn={} film_base={} patch={} crop={} winner={}",
            img.stem,
            img.width,
            img.height,
            img.bw,
            if img.params.is_some() { "yes" } else { "no" },
            p.is_some(),
            if p.is_some() { aft } else { bef },
            session.turn_of(img),
            img.film_base.get("applied_dmin").map(|v| v.to_string()).unwrap_or_default(),
            fmt_rect(ann.patch_corrections.get("film_base").copied(), img),
            fmt_rect(ann.crop_correction, img),
            img.film_base.get("is_global_winner").and_then(|b| b.as_bool()).unwrap_or(false),
        );
    }
    if let Some(fb) = session.shown_film_base() {
        println!("shown_film_base: {}", fb);
    }
    Ok(())
}

fn render_frame(dir: &Path, stem: &str, out_png: &Path, compare_default: bool, negative: bool) -> anyhow::Result<()> {
    let session = Session::load_plain(dir, false)?;
    let img = session
        .images
        .iter()
        .find(|i| i.stem == stem)
        .ok_or_else(|| anyhow::anyhow!("frame not found: {stem}"))?;
    let ann = session.annotations.get(&img.stem).cloned().unwrap_or_default();
    let path = img
        .negative_path
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("frame {stem} has no negative_path"))?;
    let path = Path::new(path);
    let path = if path.is_file() {
        path.to_path_buf()
    } else if let Ok(rel) = path.strip_prefix("") {
        // Relative path in a moved session: try next to the session dir / parent.
        let cands = [dir.join(rel), dir.parent().map(|p| p.join(rel)).unwrap_or_else(|| dir.join(rel))];
        cands
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| anyhow::anyhow!("negative not found: {}", path.display()))?
    } else {
        path.to_path_buf()
    };
    let vig = img.vignette.as_ref();
    let bands = session.frame_bands(img, true);
    let loaded = imageio::load_frame(&path, vig, if bands.is_empty() { None } else { Some(&bands) })?;
    let params = if compare_default || negative {
        img.params.clone()
    } else {
        session
            .corrected_params(img, &ann, Some(&loaded))
            .or_else(|| img.params.clone())
    };
    let (rgb, w, h) = if negative {
        let mut rgb = vec![0u8; loaded.width * loaded.height * 3];
        for (i, px) in loaded.lin.chunks_exact(3).enumerate() {
            for c in 0..3 {
                let v = params::linear_to_srgb_one(px[c] as f64);
                rgb[i * 3 + c] = (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
        (rgb, loaded.width, loaded.height)
    } else {
        let p = params.ok_or_else(|| anyhow::anyhow!("frame {stem} has no params"))?;
        let rgb = params::render_srgb8(&loaded.lin, loaded.width, loaded.height, &p);
        (rgb, loaded.width, loaded.height)
    };
    let img_buf = image::RgbImage::from_raw(w as u32, h as u32, rgb)
        .ok_or_else(|| anyhow::anyhow!("bad render buffer"))?;
    if let Some(p) = out_png.parent() {
        std::fs::create_dir_all(p).ok();
    }
    img_buf.save(out_png).map_err(|e| anyhow::anyhow!("cannot write {}: {e}", out_png.display()))?;
    println!("rendered {} {}x{} -> {}", stem, w, h, out_png.display());
    Ok(())
}

fn parse_csv(s: &str) -> Option<Vec<f64>> {
    s.split(',')
        .map(|t| t.trim().parse::<f64>().ok())
        .collect::<Option<Vec<f64>>>()
}

fn nn_predict(
    dir: &Path,
    stem: &str,
    border_ov: Option<[f64; 4]>,
    dmin_ov: Option<[f64; 3]>,
) -> anyhow::Result<()> {
    let session = Session::load_plain(dir, false)?;
    let img = session
        .images
        .iter()
        .find(|i| i.stem == stem)
        .ok_or_else(|| anyhow::anyhow!("no frame {stem} in {}", dir.display()))?;
    let inv = img
        .raw
        .get("inversion_nn")
        .ok_or_else(|| anyhow::anyhow!("frame {stem} has no inversion_nn record"))?;
    let model_ref = inv
        .get("model_ref")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("inversion_nn has no model_ref"))?;
    let roll_ctx: Vec<f64> = inv
        .get("roll_ctx")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
        .unwrap_or_default();
    let exp = inv.get("exposure_ratio").and_then(|v| v.as_f64()).unwrap_or(1.0);
    let model = nega_rs::nn_direct::get_model(model_ref, Some(dir))?;
    let lin = session
        .load_lin(img, true, true)
        .ok_or_else(|| anyhow::anyhow!("cannot load the negative for {stem}"))?;
    let border = border_ov
        .or(img.border)
        .ok_or_else(|| anyhow::anyhow!("frame {stem} has no border"))?;
    let p = img.params.clone().ok_or_else(|| anyhow::anyhow!("frame {stem} has no params"))?;
    let dmin = dmin_ov.unwrap_or(p.dmin);
    let predicted = model.predict_frame(
        &lin.lin,
        lin.width,
        lin.height,
        border,
        dmin,
        &roll_ctx,
        exp,
        img.bw,
        p.film_stock,
        if img.bw { Some((p.wb_low, p.wb_high)) } else { None },
    )?;
    println!("{}", serde_json::to_string(&predicted)?);
    Ok(())
}

fn nn_check(dir: &Path) -> anyhow::Result<()> {
    let session = Session::load_plain(dir, false)?;
    let mut checked = 0usize;
    let mut failed = 0usize;
    let mut worst = 0.0f64;
    for img in &session.images {
        let Some(inv) = img.raw.get("inversion_nn") else { continue };
        let Some(model_ref) = inv.get("model_ref").and_then(|v| v.as_str()) else { continue };
        if inv.get("skipped").and_then(|v| v.as_bool()).unwrap_or(false)
            || inv.get("error").is_some()
        {
            continue;
        }
        let Some(p) = img.params.clone() else { continue };
        let Some(border) = img.border else { continue };
        let roll_ctx: Vec<f64> = inv
            .get("roll_ctx")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
            .unwrap_or_default();
        let exp = inv.get("exposure_ratio").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let Some(lin) = session.load_lin(img, true, true) else {
            println!("{}: no negative (cannot check)", img.stem);
            continue;
        };
        let model = match nega_rs::nn_direct::get_model(model_ref, Some(dir)) {
            Ok(m) => m,
            Err(e) => {
                println!("{}: model {model_ref} unavailable: {e}", img.stem);
                failed += 1;
                continue;
            }
        };
        match model.predict_frame(
            &lin.lin,
            lin.width,
            lin.height,
            border,
            p.dmin,
            &roll_ctx,
            exp,
            img.bw,
            p.film_stock,
            if img.bw { Some((p.wb_low, p.wb_high)) } else { None },
        ) {
            Ok(q) => {
                checked += 1;
                let mut md = 0.0f64;
                for c in 0..3 {
                    md = md.max((q.wb_low[c] - p.wb_low[c]).abs());
                    md = md.max((q.wb_high[c] - p.wb_high[c]).abs());
                }
                md = md
                    .max((q.d_max - p.d_max).abs())
                    .max((q.offset - p.offset).abs())
                    .max((q.black - p.black).abs())
                    .max((q.gamma - p.gamma).abs())
                    .max((q.soft_clip - p.soft_clip).abs())
                    .max((q.exposure - p.exposure).abs());
                worst = worst.max(md);
                println!("{}: maxdiff {:.3e}", img.stem, md);
            }
            Err(e) => {
                println!("{}: predict failed: {e}", img.stem);
                failed += 1;
            }
        }
    }
    println!(
        "checked {checked} frame(s), {failed} failed, worst maxdiff {worst:.3e}"
    );
    if failed > 0 {
        anyhow::bail!("{failed} frame(s) failed");
    }
    Ok(())
}

fn film_base_compute(
    session: &Session,
    dir: &Path,
    model_override: Option<&str>,
    bw_override: Option<bool>,
) -> anyhow::Result<(serde_json::Value, serde_json::Value)> {
    use nega_rs::film_base as fb;
    let mut fps = Vec::new();
    let mut stems = Vec::new();
    let mut factors = Vec::new();
    let mut dims = Vec::new();
    let mut model_name = model_override.map(|s| s.to_string());
    let mut bw = bw_override;
    for img in &session.images {
        let nn = img.raw.get("film_base").and_then(|v| v.get("nn"));
        if model_name.is_none() {
            model_name = nn
                .and_then(|n| n.get("model"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
        }
        if bw.is_none() {
            bw = nn.and_then(|n| n.get("bw")).and_then(|v| v.as_bool());
        }
        // stage A: vignette-corrected negative, before scanner banding
        let Some(lin) = session.load_lin(img, true, false) else { continue };
        let Some(factor) = img.frame_factor() else { continue };
        let fp = fb::frame_pixels(&lin.lin, lin.width, lin.height, factor);
        fps.push(fp);
        stems.push(img.stem.clone());
        factors.push(factor);
        dims.push((lin.width, lin.height));
    }
    if fps.is_empty() {
        anyhow::bail!("no frame pixels for the NN film base");
    }
    let model_name = model_name.ok_or_else(|| anyhow::anyhow!("no film-base model named in the session"))?;
    let bw = bw.unwrap_or(false);
    let model = fb::get_model(&model_name, Some(dir))?;
    let mut cells = fb::roll_cells(&fps)?;
    let (ft_bw, ft_med) = fb::film_type(&cells);
    let mut ignored_frames: Vec<String> = Vec::new();
    if !bw {
        let skip = fb::non_film_frame_mask(&fps, false);
        if skip.iter().any(|&b| b) {
            let old_fps = std::mem::take(&mut fps);
            let old_stems = std::mem::take(&mut stems);
            let old_factors = std::mem::take(&mut factors);
            let old_dims = std::mem::take(&mut dims);
            for ((((fp, stem), factor), dim), &b) in old_fps
                .into_iter()
                .zip(old_stems)
                .zip(old_factors)
                .zip(old_dims)
                .zip(skip.iter())
            {
                if b {
                    ignored_frames.push(stem);
                } else {
                    fps.push(fp);
                    stems.push(stem);
                    factors.push(factor);
                    dims.push(dim);
                }
            }
            cells = fb::roll_cells(&fps)?;
        }
    }
    let pred = model.predict_roll(&fps, &stems, &factors, bw, Some(&cells))?;
    let wi = pred.winner_index;
    let (ww, wh) = dims[wi];
    let fp = &fps[wi];
    let mask = fb::base_mask(fp, pred.rgb_norm, 0.02);
    let rect = if mask.iter().any(|&b| b) {
        fb::largest_mask_rect(&mask, fp.canon_w, fp.canon_h).map(|((cx, cy, cw, ch), _a)| {
            let sx = ww as f64 / fp.canon_w as f64;
            let sy = wh as f64 / fp.canon_h as f64;
            [
                (cx as f64 * sx).round_ties_even() as i64,
                (cy as f64 * sy).round_ties_even() as i64,
                ((cw as f64 * sx).round_ties_even() as i64).max(1),
                ((ch as f64 * sy).round_ties_even() as i64).max(1),
            ]
        })
    } else {
        None
    };
    let mut rec = serde_json::json!({
        "rgb_norm": pred.rgb_norm,
        "winner_stem": pred.winner_stem,
        "winner_factor": pred.winner_factor,
        "winner_rgb": pred.winner_rgb,
        "mass": pred.mass,
        "cells": pred.cells_count,
        "model": pred.model,
        "rect": rect,
        "bw": bw,
    });
    if !ignored_frames.is_empty() {
        rec["ignored_frames"] = serde_json::json!(ignored_frames);
    }
    // Python film_base_nn.film_type records round(med, 4)
    let ft_med = format!("{:.4}", ft_med).parse::<f64>().unwrap_or(ft_med);
    let ft = serde_json::json!({
        "median_rg": ft_med,
        "threshold": nega_rs::film_base::BW_RG_MAX,
        "bw": ft_bw,
    });
    Ok((rec, ft))
}

fn film_base_predict(dir: &Path, model: Option<&str>, bw: Option<bool>) -> anyhow::Result<()> {
    let session = Session::load_plain(dir, false)?;
    let (rec, ft) = film_base_compute(&session, dir, model, bw)?;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({"film_base": rec, "film_type": ft}))?
    );
    Ok(())
}

fn json_num_diff(a: &serde_json::Value, b: &serde_json::Value) -> Option<f64> {
    let a = a.as_f64()?;
    let b = b.as_f64()?;
    Some((a - b).abs())
}

fn film_base_check(dir: &Path) -> anyhow::Result<()> {
    let session = Session::load_plain(dir, false)?;
    let (pred, ft) = film_base_compute(&session, dir, None, None)?;
    let stored = session
        .images
        .iter()
        .find_map(|img| img.raw.get("film_base").and_then(|v| v.get("nn")).cloned())
        .ok_or_else(|| anyhow::anyhow!("no film_base.nn record in {}", dir.display()))?;
    let mut worst = 0.0f64;
    for k in ["rgb_norm", "winner_rgb"] {
        let mut md = 0.0f64;
        if let (Some(a), Some(b)) = (pred[k].as_array(), stored[k].as_array()) {
            for (x, y) in a.iter().zip(b.iter()) {
                md = md.max(json_num_diff(x, y).unwrap_or(f64::INFINITY));
            }
        }
        worst = worst.max(md);
        println!("{k}: maxdiff {md:.3e}");
    }
    for k in ["winner_factor", "mass"] {
        let md = match (pred[k].as_f64(), stored[k].as_f64()) {
            (Some(a), Some(b)) => (a - b).abs(),
            _ => f64::INFINITY,
        };
        worst = worst.max(md);
        println!("{k}: maxdiff {md:.3e}");
    }
    let mut ok = true;
    for k in ["winner_stem", "model"] {
        let same = pred[k] == stored[k];
        ok &= same;
        println!("{k}: {} (stored {}) {}", pred[k], stored[k], if same { "OK" } else { "DIFF" });
    }
    for k in ["cells", "bw", "rect"] {
        let same = pred[k] == stored[k];
        ok &= same;
        println!("{k}: {} (stored {}) {}", pred[k], stored[k], if same { "OK" } else { "DIFF" });
    }
    let mut ft_worst = 0.0f64;
    for img in &session.images {
        let st = img.raw.get("film_type");
        if let Some(st) = st {
            let md = json_num_diff(&ft["median_rg"], &st["median_rg"]).unwrap_or(f64::INFINITY);
            ft_worst = ft_worst.max(md);
            if ft["bw"] != st["bw"] {
                ok = false;
                println!("film_type bw: {} (stored {}) DIFF", ft["bw"], st["bw"]);
            }
            break;
        }
    }
    worst = worst.max(ft_worst);
    println!("film_type median_rg: maxdiff {ft_worst:.3e}");
    let num_ok = worst <= 1e-4;
    ok &= num_ok;
    println!("film-base check: worst maxdiff {worst:.3e} {}", if ok { "OK" } else { "FAIL" });
    if !ok {
        anyhow::bail!("film-base check failed");
    }
    Ok(())
}

fn dmin_from_img(img: &ImageData) -> Option<[f32; 3]> {
    if let Some(a) = img.raw.get("film_base").and_then(|v| v.get("applied_dmin")).and_then(|v| v.as_array()) {
        if a.len() >= 3 {
            let v: Vec<f32> = a.iter().take(3).filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
            if v.len() == 3 {
                return Some([v[0], v[1], v[2]]);
            }
        }
    }
    img.params.as_ref().map(|p| {
        let p64 = p.dmin;
        [p64[0] as f32, p64[1] as f32, p64[2] as f32]
    })
}

fn crop_compute(
    session: &Session,
    dir: &Path,
    model_override: Option<&str>,
) -> anyhow::Result<(String, Vec<(String, [i64; 4], serde_json::Value)>)> {
    use nega_rs::crop_nn as cn;
    let mut model_name = model_override.map(|s| s.to_string());
    if model_name.is_none() {
        for img in &session.images {
            if let Some(m) = img.raw.get("crop_nn").and_then(|v| v.get("model")).and_then(|v| v.as_str()) {
                model_name = Some(m.to_string());
                if !m.is_empty() {
                    break;
                }
            }
        }
    }
    let model_name = model_name.ok_or_else(|| anyhow::anyhow!("no crop model named in the session"))?;
    let model = cn::get_model(&model_name, Some(dir))?;
    let mut items = Vec::new();
    let mut stems = Vec::new();
    let mut use_idx = Vec::new();
    for (i, img) in session.images.iter().enumerate() {
        if img.raw.get("crop_nn").is_none() {
            continue;
        }
        let Some(dmin) = dmin_from_img(img) else { continue };
        let Some(lin) = session.load_lin(img, true, true) else { continue };
        let item = model.prepare(&lin.lin, lin.width, lin.height, dmin)?;
        items.push(item);
        stems.push(img.stem.clone());
        use_idx.push(i);
    }
    let _ = use_idx;
    if items.is_empty() {
        anyhow::bail!("no frames to crop in {}", dir.display());
    }
    let dec = model.decide_roll(&items, None);
    let mut out = Vec::new();
    for (stem, d) in stems.into_iter().zip(dec.into_iter()) {
        if let Some(b) = d.border {
            out.push((stem, b, d.info));
        } else {
            let stem2 = stem.clone();
            out.push((stem2, [0i64; 4], d.info));
        }
    }
    Ok((model.name.clone(), out))
}

fn crop_predict(dir: &Path, model: Option<&str>) -> anyhow::Result<()> {
    let session = Session::load_plain(dir, false)?;
    let (model_name, preds) = crop_compute(&session, dir, model)?;
    let mut frames = Vec::new();
    for (stem, b, info) in preds {
        let border = if info.get("error").is_some() { serde_json::Value::Null } else { serde_json::json!(b) };
        frames.push(serde_json::json!({"stem": stem, "border": border, "crop_nn": info}));
    }
    println!("{}", serde_json::to_string(&serde_json::json!({"model": model_name, "frames": frames}))?);
    Ok(())
}

fn crop_check(dir: &Path, model: Option<&str>) -> anyhow::Result<()> {
    let session = Session::load_plain(dir, false)?;
    let (model_name, preds) = crop_compute(&session, dir, model)?;
    let mut ok = true;
    let mut worst_margin = 0.0f64;
    let mut worst_spread = 0.0f64;
    let mut checked = 0usize;
    println!("model: {model_name}");
    for (stem, border, info) in &preds {
        let Some(img) = session.images.iter().find(|i| i.stem == *stem) else { continue };
        let stored = img.raw.get("crop_nn").cloned().unwrap_or(serde_json::Value::Null);
        let stored_border = img.border.map(|b| b.iter().map(|v| *v as i64).collect::<Vec<i64>>());
        let pred_border = if info.get("error").is_some() { None } else { Some(border.to_vec()) };
        let bsame = stored_border == pred_border;
        ok &= bsame;
        let mut f_ok = bsame;
        if !bsame {
            f_ok = false;
            println!("  {stem}: border DIFF pred {:?} stored {:?}", pred_border, stored_border);
        }
        for k in ["margins", "spread_p10_p90"] {
            let (pa, sa) = (info.get(k).and_then(|v| v.as_array()), stored.get(k).and_then(|v| v.as_array()));
            if let (Some(pa), Some(sa)) = (pa, sa) {
                for (p, s) in pa.iter().zip(sa.iter()) {
                    let (pv, sv) = (p.as_f64(), s.as_f64());
                    if let (Some(pv), Some(sv)) = (pv, sv) {
                        let md = (pv - sv).abs();
                        if k == "margins" { worst_margin = worst_margin.max(md); } else { worst_spread = worst_spread.max(md); }
                        if md > 1e-9 {
                            f_ok = false;
                            println!("  {stem}: {k} DIFF pred {pv} stored {sv} (diff {md:.3e})");
                        }
                    } else if p != s {
                        f_ok = false;
                        println!("  {stem}: {k} value DIFF pred {p} stored {s}");
                    }
                }
            } else {
                f_ok = false;
                println!("  {stem}: {k} missing pred={} stored={}", info.get(k).is_some(), stored.get(k).is_some());
            }
        }
        for k in ["source"] {
            let same = info.get(k) == stored.get(k);
            if !same {
                f_ok = false;
                println!("  {stem}: {k} DIFF pred {} stored {}", info.get(k).map(|v| v.to_string()).unwrap_or_default(), stored.get(k).map(|v| v.to_string()).unwrap_or_default());
            }
        }
        for k in ["error", "fallback"] {
            let same = info.get(k) == stored.get(k);
            if !same {
                f_ok = false;
                println!("  {stem}: {k} DIFF pred {} stored {}", info.get(k).map(|v| v.to_string()).unwrap_or_default(), stored.get(k).map(|v| v.to_string()).unwrap_or_default());
            }
        }
        ok &= f_ok;
        checked += 1;
        println!("  {stem}: {} border {:?} source {}", if f_ok { "OK" } else { "DIFF" }, border, info.get("source").map(|v| v.to_string()).unwrap_or_default());
    }
    println!("checked {checked} frame(s), margin maxdiff {worst_margin:.3e}, spread maxdiff {worst_spread:.3e}");
    println!("crop check: {}", if ok { "OK" } else { "FAIL" });
    if !ok {
        anyhow::bail!("crop check failed");
    }
    Ok(())
}

fn banding_analyse(out_path: &Path, images: &[String]) -> anyhow::Result<()> {
    use nega_rs::banding_analysis;
    use std::collections::{BTreeSet, HashMap};
    let mut profiles: Vec<(String, Option<banding_analysis::FrameProfile>)> = Vec::new();
    let mut dir_set: BTreeSet<String> = BTreeSet::new();
    for img in images {
        let p = Path::new(img);
        let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        if let Some(par) = p.parent() {
            dir_set.insert(par.to_string_lossy().to_string());
        }
        match imageio::load_frame(p, None, None) {
            Ok(lf) => {
                let prof = banding_analysis::frame_profile(&lf.lin, lf.width, lf.height);
                profiles.push((stem, prof));
            }
            Err(_) => {
                profiles.push((stem, None));
            }
        }
    }
    let dir_strs: Vec<String> = dir_set.into_iter().collect();
    let dirs: Vec<PathBuf> = dir_strs.iter().map(PathBuf::from).collect();
    let mut stem_to_src: HashMap<String, String> = HashMap::new();
    for d in &dir_strs {
        let parsed = session::parse_source_paths(&Path::new(d).join("source_paths.txt"));
        for (k, v) in parsed {
            stem_to_src.insert(k, v);
        }
    }
    let res = banding_analysis::scanner_banding(&profiles, &stem_to_src, &dirs, None);
    let mut per_map = serde_json::Map::new();
    let mut summary = serde_json::Value::Null;
    if let Some(r) = res {
        let mut keys: Vec<String> = r.per_stem.keys().cloned().collect();
        keys.sort();
        for k in keys {
            if let Some(b) = r.per_stem.get(&k) {
                per_map.insert(k, serde_json::to_value(b)?);
            }
        }
        summary = r.summary;
    }
    let out = serde_json::json!({
        "per_stem": serde_json::Value::Object(per_map),
        "summary": summary,
    });
    std::fs::write(out_path, serde_json::to_string_pretty(&out)?)?;
    Ok(())
}

fn orientation_check(dir: &Path, model_override: Option<&str>) -> anyhow::Result<()> {
    use nega_rs::orientation_nn as on;
    let session = Session::load_plain(dir, false)?;
    let mut ok = true;
    let mut checked = 0usize;
    let mut worst_p = 0.0f64;
    let mut worst_conf = 0.0f64;
    let mut model_name: Option<String> = model_override.map(|s| s.to_string());
    if model_name.is_none() {
        for img in &session.images {
            if let Some(r) = img.raw.get("orientation_nn") {
                if let Some(m) = r.get("model_ref").and_then(|v| v.as_str()) {
                    model_name = Some(m.to_string());
                    break;
                }
            }
        }
    }
    let model_name = model_name.ok_or_else(|| anyhow::anyhow!("no orientation model named in the session"))?;
    let model = on::get_model(&model_name, Some(dir))?;
    println!("model: {}", model.name);
    for img in &session.images {
        let Some(stored) = img.raw.get("orientation_nn") else { continue };
        if stored.get("error").is_some() {
            println!("{}: stored error {:?} (skipped)", img.stem, stored.get("error"));
            continue;
        }
        let (Some(params), Some(border)) = (img.params.as_ref(), img.border) else {
            println!("{}: missing params/border", img.stem);
            continue;
        };
        let Some(lin) = session.load_lin(img, true, true) else {
            println!("{}: cannot load negative", img.stem);
            continue;
        };
        let b4 = [
            border[0].round_ties_even() as i64,
            border[1].round_ties_even() as i64,
            border[2].round_ties_even() as i64,
            border[3].round_ties_even() as i64,
        ];
        let pred = match model.predict_frame(&lin.lin, lin.width, lin.height, params, b4, Some(dir)) {
            Ok(v) => v,
            Err(e) => {
                println!("{}: predict failed: {e}", img.stem);
                ok = false;
                continue;
            }
        };
        let mut same = true;
        for k in ["quarters", "turn", "flag"] {
            let eq = pred.get(k) == stored.get(k);
            if !eq {
                same = false;
                println!("  {}: {k} DIFF pred {:?} stored {:?}", img.stem, pred.get(k), stored.get(k));
            }
        }
        if pred.get("model_ref") != stored.get("model_ref") {
            // our predict_frame does not add model_ref; parity is only about the suggestion
        }
        let pa = pred["p"].as_array().cloned().unwrap_or_default();
        let sa = stored["p"].as_array().cloned().unwrap_or_default();
        let mut pmd = 0.0f64;
        if pa.len() == sa.len() {
            for (x, y) in pa.iter().zip(sa.iter()) {
                if let (Some(a), Some(b)) = (x.as_f64(), y.as_f64()) {
                    pmd = pmd.max((a - b).abs());
                }
            }
        } else {
            same = false;
        }
        let cmd = (pred["conf"].as_f64().unwrap_or(f64::NAN) - stored["conf"].as_f64().unwrap_or(f64::NAN)).abs();
        worst_p = worst_p.max(pmd);
        worst_conf = worst_conf.max(cmd);
        if pmd > 1e-4 || cmd > 1e-4 || !cmd.is_finite() {
            same = false;
        }
        ok &= same;
        checked += 1;
        println!(
            "  {}: {} quarters={} p={:?} p_maxdiff={:.2e} conf_maxdiff={:.2e}",
            img.stem,
            if same { "OK" } else { "DIFF" },
            pred["quarters"],
            pred["p"],
            pmd,
            cmd
        );
    }
    println!(
        "checked {checked} frame(s), p maxdiff {worst_p:.3e}, conf maxdiff {worst_conf:.3e}"
    );
    println!("orientation check: {}", if ok { "OK" } else { "FAIL" });
    if !ok {
        anyhow::bail!("orientation check failed");
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
        std::process::exit(1);
    }
    let code = run(args);
    let _ = std::io::stdout().flush();
    if let Err(e) = code {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn run(args: Vec<String>) -> anyhow::Result<()> {
    let mut apply = false;
    let mut choose_dir = false;
    let mut positional: Vec<String> = Vec::new();
    let mut mode = String::new();
    for a in &args {
        match a.as_str() {
            "--apply" => apply = true,
            "--choose-dir" => choose_dir = true,
            "--compare-default" | "--negative" | "--border" | "--dmin" | "--model" | "--bw" | "--preset" | "--bw-mode"
            | "--annotate-apply" | "--ui" | "--debug-ui" | "--rust-ui" => {}
            "--render" | "--headless-apply" | "--check" | "--nn-predict" | "--nn-check"
            | "--film-base-predict" | "--film-base-check" | "--fp-dump"
            | "--crop-predict" | "--crop-check" | "--orientation-check" | "--banding-analyse"
            | "--review" | "--analyze" => {
                mode = a.clone();
            }
            "--help" | "-h" => {
                usage();
                std::process::exit(0);
            }
            _ if a.starts_with("--") => {
                return Err(anyhow::anyhow!("unknown option: {a}"));
            }
            _ => positional.push(a.clone()),
        }
    }

    if mode == "--render" {
        if positional.len() < 3 {
            usage();
            anyhow::bail!("--render needs <session_dir> <stem> <out.png>");
        }
        return render_frame(
            Path::new(&positional[0]),
            &positional[1],
            Path::new(&positional[2]),
            args.iter().any(|a| a == "--compare-default"),
            args.iter().any(|a| a == "--negative"),
        );
    }
    if mode == "--headless-apply" {
        let dir = positional.first().ok_or_else(|| anyhow::anyhow!("missing session dir"))?;
        return headless_apply(Path::new(dir));
    }
    if mode == "--check" {
        let dir = positional.first().ok_or_else(|| anyhow::anyhow!("missing session dir"))?;
        return check_session(Path::new(dir));
    }
    if mode == "--nn-check" {
        let dir = positional.first().ok_or_else(|| anyhow::anyhow!("missing session dir"))?;
        return nn_check(Path::new(dir));
    }
    if mode == "--film-base-check" {
        let dir = positional.first().ok_or_else(|| anyhow::anyhow!("missing session dir"))?;
        return film_base_check(Path::new(dir));
    }
    if mode == "--crop-check" {
        let dir = positional.first().ok_or_else(|| anyhow::anyhow!("missing session dir"))?;
        let mut model = None;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--model" {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--model needs a value"))?;
                model = Some(v.as_str());
            }
            i += 1;
        }
        return crop_check(Path::new(dir), model);
    }
    if mode == "--crop-predict" {
        let dir = positional.first().ok_or_else(|| anyhow::anyhow!("missing session dir"))?;
        let mut model = None;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--model" {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--model needs a value"))?;
                model = Some(v.as_str());
            }
            i += 1;
        }
        return crop_predict(Path::new(dir), model);
    }
    if mode == "--analyze" {
        let mut preset: Option<String> = None;
        let mut bw_mode = "auto".to_string();
        let mut images: Vec<PathBuf> = Vec::new();
        let mut annotate_apply = false;
        let mut show_ui = false;
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--analyze" => {}
                "--preset" => {
                    preset = args.get(i + 1).cloned();
                    i += 1;
                }
                "--bw-mode" => {
                    bw_mode = args.get(i + 1).cloned().unwrap_or_else(|| "auto".into());
                    i += 1;
                }
                "--apply" | "--annotate-apply" => {
                    annotate_apply = true;
                    show_ui = true;
                }
                "--ui" | "--debug-ui" | "--rust-ui" => {
                    show_ui = true;
                }
                s if s.starts_with("--") => anyhow::bail!("unknown analyze option: {s}"),
                s => images.push(PathBuf::from(s)),
            }
            i += 1;
        }
        if images.len() == 1 && images[0].is_dir() {
            let dir = images[0].clone();
            let mut list: Vec<PathBuf> = std::fs::read_dir(&dir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    matches!(
                        p.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                        Some("tif") | Some("tiff") | Some("jpg") | Some("jpeg")
                    )
                })
                .collect();
            list.sort();
            images = list;
        }
        if images.is_empty() {
            anyhow::bail!("--analyze needs at least one image");
        }
        let output_dir = images[0]
            .parent()
            .map(|p| p.to_path_buf())
            .ok_or_else(|| anyhow::anyhow!("cannot get output dir"))?;
        println!("Auto Negadoctor - roll analysis");
        println!("{}", "=".repeat(60));
        println!("Processing {} frame(s)", images.len());
        let bw_mode_for_ui = bw_mode.clone();
        let opts = nega_rs::pipeline::AnalyzeOptions {
            preset,
            bw_mode,
            base_override: None,
            wall_time_s: None,
            tuning_overrides: None,
            progress: Some(std::sync::Arc::new(|done, total| {
                println!("PROGRESS|{done}|{total}");
                let _ = std::io::stdout().flush();
            })),
        };
        let stem_to_src = nega_rs::durable::parse_source_paths(&output_dir.join("source_paths.txt"));
        let applied_state = nega_rs::durable::parse_applied_state(&output_dir.join("applied_state.txt"));
        if annotate_apply {
            nega_rs::durable::seed_session_annotations(&stem_to_src, &applied_state, &output_dir);
        }
        let res = nega_rs::pipeline::run_analyze(&images, &output_dir, &opts)?;
        if let Some(rej) = res.base_override_rejected.as_ref() {
            let n = nega_rs::durable::clear_global_base_override(&stem_to_src, &output_dir);
            println!(
                "Ignored the saved global film-base override (source {}, {:.0}% of the roll's pixels brighter than it) and removed it from {} annotation file(s)",
                rej.get("source_stem").and_then(|v| v.as_str()).unwrap_or("?"),
                100.0 * rej.get("brighter_frac").and_then(|v| v.as_f64()).unwrap_or(0.0),
                n
            );
        }
        println!(
            "Processing complete: {} succeeded, {} failed; wall time {:.1}s",
            res.frames_ok, res.frames_err, res.wall_time_s
        );
        if res.frames_ok == 0 {
            anyhow::bail!("no frames could be analyzed for the Rust debug UI");
        }
        println!("Results written to: {}", output_dir.join("negadoctor_results.txt").display());
        println!("Debug sessions written to: {}", output_dir.display());
        if show_ui {
            if annotate_apply {
                println!("Launching Rust debug UI (apply mode), waiting for it to close...");
                let _ = std::io::stdout().flush();
                let mut session = Session::load(&output_dir, true)?;
                session.bw_mode = bw_mode_for_ui;
                ui::run_ui(session, true, false)?;
                nega_rs::durable::persist_durable_annotations(&stem_to_src, &output_dir, &applied_state)?;
                println!("APPLIED_RESULTS_READY");
                let _ = std::io::stdout().flush();
            } else {
                let mut session = Session::load(&output_dir, false)?;
                session.bw_mode = bw_mode_for_ui;
                ui::run_ui(session, false, false)?;
            }
        }
        return Ok(());
    }

    if mode == "--review" {
        let dir = positional
            .first()
            .ok_or_else(|| anyhow::anyhow!("--review needs <calibration_session_dir> [roll_id]"))?;
        let session = Path::new(dir);
        let cfg_text = std::fs::read_to_string(session.join("config.json"))
            .map_err(|e| anyhow::anyhow!("cannot read {}/config.json: {e}", session.display()))?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_text)?;
        let kind = cfg.get("kind").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if kind == "orientation_nn" {
            anyhow::bail!("an orientation_nn session can't be reviewed in the debug UI: pick a preset whose orientation stage uses it");
        }
        if !["vignette", "crop_nn", "inversion_nn_direct", "film_base_nn", "crop", "inversion"].contains(&kind.as_str()) {
            anyhow::bail!("a {kind} session can't be reviewed in the debug UI (retired / unsupported kind)");
        }
        let rolls: Vec<String> = cfg
            .get("rolls")
            .and_then(|r| r.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        if rolls.is_empty() {
            anyhow::bail!("this session has no rolls to review");
        }
        let current = positional.get(1).cloned().unwrap_or_else(|| rolls[0].clone());
        let session_abs = std::fs::canonicalize(session).unwrap_or_else(|_| session.to_path_buf());
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let review_dir = std::env::temp_dir().join(format!("nega_rs_review_{}_{}", std::process::id(), stamp));
        std::fs::create_dir_all(&review_dir)?;
        let meta = serde_json::json!({
            "session_dir": session_abs.to_string_lossy().to_string(),
            "kind": kind,
            "rolls": rolls,
            "current_roll": current,
        });
        std::fs::write(review_dir.join("review_meta.json"), serde_json::to_string_pretty(&meta)?)?;
        println!("Opening Rust debug UI for {} - building roll {} in-window", session.display(), current);
        println!("  R: FITTED -> GT -> live   N: vignette on/off   P: display color management");
        let session_obj = Session::load(&review_dir, false)?;
        let r = ui::run_ui(session_obj, false, false);
        let _ = std::fs::remove_dir_all(&review_dir);
        return r;
    }

    if mode == "--banding-analyse" {
        if positional.len() < 2 {
            anyhow::bail!("--banding-analyse needs <out.json> <image>...");
        }
        return banding_analyse(Path::new(&positional[0]), &positional[1..]);
    }

    if mode == "--orientation-check" {
        let dir = positional.first().ok_or_else(|| anyhow::anyhow!("missing session dir"))?;
        let mut model = None;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--model" {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--model needs a value"))?;
                model = Some(v.as_str());
            }
            i += 1;
        }
        return orientation_check(Path::new(dir), model);
    }
    if mode == "--film-base-predict" {
        let dir = positional.first().ok_or_else(|| anyhow::anyhow!("missing session dir"))?;
        let mut model = None;
        let mut bw = None;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--model" {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--model needs a value"))?;
                model = Some(v.as_str());
            } else if args[i] == "--bw" {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--bw needs a value"))?;
                bw = Some(match v.as_str() {
                    "1" | "true" | "yes" | "on" => true,
                    "0" | "false" | "no" | "off" => false,
                    _ => anyhow::bail!("bad --bw value {v}"),
                });
            }
            i += 1;
        }
        return film_base_predict(Path::new(dir), model, bw);
    }
    if mode == "--nn-predict" {
        if positional.len() < 2 {
            anyhow::bail!("--nn-predict needs <session_dir> <stem>");
        }
        let dir = Path::new(&positional[0]);
        let stem = &positional[1];
        let mut border_ov = None;
        let mut dmin_ov = None;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--border" {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--border needs a value"))?;
                let c = parse_csv(v).ok_or_else(|| anyhow::anyhow!("bad --border value {v}"))?;
                if c.len() != 4 {
                    anyhow::bail!("--border needs 4 comma-separated numbers");
                }
                border_ov = Some([c[0], c[1], c[2], c[3]]);
            } else if args[i] == "--dmin" {
                let v = args.get(i + 1).ok_or_else(|| anyhow::anyhow!("--dmin needs a value"))?;
                let c = parse_csv(v).ok_or_else(|| anyhow::anyhow!("bad --dmin value {v}"))?;
                if c.len() != 3 {
                    anyhow::bail!("--dmin needs 3 comma-separated numbers");
                }
                dmin_ov = Some([c[0], c[1], c[2]]);
            }
            i += 1;
        }
        return nn_predict(dir, stem, border_ov, dmin_ov);
    }

    if mode == "--fp-dump" {
        if positional.len() < 3 {
            anyhow::bail!("--fp-dump needs <session_dir> <stem> <out.bin>");
        }
        let dir = Path::new(&positional[0]);
        let stem = &positional[1];
        let out = Path::new(&positional[2]);
        let session = Session::load_plain(dir, false)?;
        let img = session
            .images
            .iter()
            .find(|i| i.stem == *stem)
            .ok_or_else(|| anyhow::anyhow!("no frame {stem}"))?;
        let lin = session
            .load_lin(img, true, false)
            .ok_or_else(|| anyhow::anyhow!("cannot load negative"))?;
        let factor = img.frame_factor().ok_or_else(|| anyhow::anyhow!("no factor"))?;
        let fp = nega_rs::film_base::frame_pixels(&lin.lin, lin.width, lin.height, factor);
        let mut buf = Vec::new();
        buf.extend_from_slice(&(fp.l.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(fp.canon_h as u32).to_le_bytes());
        buf.extend_from_slice(&(fp.canon_w as u32).to_le_bytes());
        for v in &fp.l {
            for x in v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
        for x in &fp.rs {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in &fp.x {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in &fp.y {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        let ch = ((lin.height as f64 * nega_rs::film_base::CANON_W as f64 / lin.width as f64)
            .round_ties_even() as i64)
            .max(1) as usize;
        let s = nega_rs::film_base::area_resize(
            &lin.lin,
            lin.width,
            lin.height,
            3,
            nega_rs::film_base::CANON_W,
            ch,
        );
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        for x in &s {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(out, buf)?;
        println!("wrote {} pixels -> {}", fp.l.len(), out.display());
        return Ok(());
    }

    let session_dir = if choose_dir {
        let chosen = pick_folder("Pick ground-truth annotation folder");
        println!("CHOSEN_DIR|{}", chosen.as_deref().unwrap_or(""));
        let _ = std::io::stdout().flush();
        match chosen {
            Some(p) => PathBuf::from(p),
            None => return Ok(()),
        }
    } else {
        let Some(d) = positional.first() else {
            usage();
            anyhow::bail!("missing session dir");
        };
        PathBuf::from(d)
    };

    if !session_dir.is_dir() {
        anyhow::bail!("Error: directory not found: {}", session_dir.display());
    }
    let session = Session::load(&session_dir, apply)?;
    let _ = write_choose_placeholder(&session);
    ui::run_ui(session, apply, choose_dir)
}

fn write_choose_placeholder(session: &Session) -> anyhow::Result<()> {
    // Nothing to write here; kept as a hook point for future startup diagnostics.
    let _ = &session.apply_mode;
    Ok(())
}
