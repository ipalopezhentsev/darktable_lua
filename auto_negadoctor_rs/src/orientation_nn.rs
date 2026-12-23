//! NN orientation runtime (port of Python's `auto_negadoctor/orientation_nn.py`):
//! render the frame's positive small, turn it 0/90/180/270, run the frozen
//! MobileNet-v3 ONNX backbone (`src/onnx.rs`), adaptive 2x2 pool its feature
//! map, logistic classifier per view, vote + roll prior.

use crate::film_base::area_resize;
use crate::onnx::{OnnxNet, Tensor};
use crate::orientation::QUARTERS;
use crate::params::{self, Params};
use anyhow::{anyhow, bail, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

pub const FEATURE_VERSION: i64 = 1;
pub const MODEL_KIND: &str = "orientation_nn";

pub const LONG_SIDE: usize = 384;
pub const INPUT_SHORT: usize = 224;
pub const INPUT_LONG: usize = 320;
pub const POOL_GRID: usize = 2;
pub const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const STD: [f32; 3] = [0.229, 0.224, 0.225];

pub struct OrientationModel {
    pub dir: PathBuf,
    pub name: String,
    pub backbone_file: String,
    pub backbone_sha256: String,
    pub flag_below: f64,
    pub prior: [f64; 4],
    pub prior_weight: f64,
    mean: Vec<f64>,
    scale: Vec<f64>,
    coef: Vec<f64>, // 4 * dim
    intercept: [f64; 4],
    dim: usize,
}

fn resolve_root_join(rel: &str, session_dir: Option<&Path>) -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut d = exe.parent().map(|x| x.to_path_buf());
        while let Some(cur) = d {
            roots.push(cur.clone());
            d = cur.parent().map(|x| x.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut d = Some(cwd);
        while let Some(cur) = d {
            roots.push(cur.clone());
            d = cur.parent().map(|x| x.to_path_buf());
        }
    }
    if let Some(sd) = session_dir {
        let mut d = Some(sd.to_path_buf());
        while let Some(cur) = d {
            roots.push(cur.clone());
            d = cur.parent().map(|x| x.to_path_buf());
        }
    }
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        if let Some(repo) = Path::new(manifest).parent() {
            roots.push(repo.to_path_buf());
        }
    }
    for root in roots {
        let cand = root.join(rel);
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

fn has_model(dir: &Path) -> bool {
    dir.join("model.json").is_file() && dir.join("weights.npz").is_file()
}

pub fn resolve_model_dir(name_or_path: &str, session_dir: Option<&Path>) -> Option<PathBuf> {
    let p = Path::new(name_or_path);
    for cand in [p.to_path_buf(), p.join("model")] {
        if has_model(&cand) {
            return Some(cand);
        }
    }
    let rel = format!("auto_negadoctor/presets/stages/orientation/{name_or_path}");
    if !p.is_absolute() {
        if let Some(c) = resolve_root_join(&rel, session_dir) {
            if has_model(&c) {
                return Some(c);
            }
        }
        let crel = format!("auto_negadoctor/tests/calibrations/{name_or_path}/model");
        if let Some(c) = resolve_root_join(&crel, session_dir) {
            if has_model(&c) {
                return Some(c);
            }
        }
    }
    None
}

pub fn backbone_path(file: &str, session_dir: Option<&Path>) -> Option<PathBuf> {
    let p = Path::new(file);
    if p.is_absolute() {
        return if p.is_file() { Some(p.to_path_buf()) } else { None };
    }
    let rel = format!("auto_negadoctor/presets/backbones/{file}");
    resolve_root_join(&rel, session_dir).filter(|c| c.is_file())
}

impl OrientationModel {
    pub fn load(dir: &Path, session_dir: Option<&Path>) -> Result<Self> {
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("model.json"))
                .map_err(|e| anyhow!("cannot read model.json in {}: {e}", dir.display()))?,
        )?;
        if meta.get("kind").and_then(|v| v.as_str()) != Some(MODEL_KIND) {
            bail!(
                "not an NN orientation model (kind {:?})",
                meta.get("kind").and_then(|v| v.as_str())
            );
        }
        let fv = meta.get("feature_version").and_then(|v| v.as_i64()).unwrap_or(-1);
        if fv != FEATURE_VERSION {
            bail!(
                "NN orientation model {} was trained with feature version {fv}, this code has {FEATURE_VERSION} - retrain it",
                dir.display()
            );
        }
        let bb = meta
            .get("backbone")
            .ok_or_else(|| anyhow!("orientation model.json has no backbone"))?;
        let backbone_file = bb
            .get("file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("backbone.file missing"))?
            .to_string();
        let backbone_sha256 = bb
            .get("sha256")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        // Fail on load if the backbone file is missing.
        if backbone_path(&backbone_file, session_dir).is_none() {
            bail!(
                "orientation backbone {} is missing - it is part of the repo (presets/backbones/)",
                backbone_file
            );
        }
        let prior_logp: Vec<f64> = meta
            .get("prior_logp")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
            .unwrap_or_else(|| vec![0.0; 4]);
        let mut prior = [0.0f64; 4];
        for i in 0..4.min(prior_logp.len()) {
            prior[i] = prior_logp[i];
        }
        let prior_weight = meta.get("prior_weight").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let flag_below = meta.get("flag_below").and_then(|v| v.as_f64()).unwrap_or(0.0);

        let npz = crate::npz::load_npz(&dir.join("weights.npz"))?;
        let mean = npz
            .get("mean")
            .ok_or_else(|| anyhow!("orientation weights missing mean"))?
            .data
            .clone();
        let scale = npz
            .get("scale")
            .ok_or_else(|| anyhow!("orientation weights missing scale"))?
            .data
            .clone();
        let coef = npz
            .get("coef")
            .ok_or_else(|| anyhow!("orientation weights missing coef"))?
            .data
            .clone();
        let intercept_v = npz
            .get("intercept")
            .ok_or_else(|| anyhow!("orientation weights missing intercept"))?
            .data
            .clone();
        if mean.len() != scale.len() || mean.len() % (POOL_GRID * POOL_GRID) != 0 {
            bail!("orientation weights shape mismatch");
        }
        let dim = mean.len();
        if coef.len() != 4 * dim || intercept_v.len() != 4 {
            bail!("orientation weights shape mismatch (dim {dim})");
        }
        let mut intercept = [0.0f64; 4];
        for i in 0..4 {
            intercept[i] = intercept_v[i];
        }
        let name = dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        Ok(OrientationModel {
            dir: dir.to_path_buf(),
            name,
            backbone_file,
            backbone_sha256,
            flag_below,
            prior,
            prior_weight,
            mean,
            scale,
            coef,
            intercept,
            dim,
        })
    }

    pub fn view_logp(&self, features: &[Vec<f64>]) -> Result<[[f64; 4]; 4]> {
        if features.len() != 4 {
            bail!("orientation needs 4 views");
        }
        let mut out = [[0.0f64; 4]; 4];
        for (r, f) in features.iter().enumerate() {
            if f.len() != self.dim {
                bail!("feature dim {} != {}", f.len(), self.dim);
            }
            let mut logits = [0.0f64; 4];
            for a in 0..4 {
                let mut acc = self.intercept[a];
                let crow = &self.coef[a * self.dim..(a + 1) * self.dim];
                for d in 0..self.dim {
                    let x = (f[d] - self.mean[d]) / self.scale[d];
                    acc += x * crow[d];
                }
                logits[a] = acc;
            }
            out[r] = log_softmax4(logits);
        }
        Ok(out)
    }

    pub fn export_logp(&self, p: &[[f64; 4]; 4]) -> [f64; 4] {
        let mut lp = [0.0f64; 4];
        for h in 0..4 {
            let mut s = 0.0f64;
            for r in 0..4 {
                let a = (h + 4 - r) % 4;
                s += p[r][a];
            }
            lp[h] = s / 4.0;
        }
        log_softmax4(lp)
    }

    pub fn decide(&self, lp: &[f64; 4], prior_weight: Option<f64>) -> (usize, [f64; 4]) {
        let wgt = prior_weight.unwrap_or(self.prior_weight);
        let mut z = [0.0f64; 4];
        for h in 0..4 {
            z[h] = lp[h] + wgt * self.prior[h];
        }
        let lse = logsumexp4(z);
        let mut p = [0.0f64; 4];
        let mut best = 0usize;
        for h in 0..4 {
            p[h] = (z[h] - lse).exp();
            if p[h] > p[best] {
                best = h;
            }
        }
        (best, p)
    }

    pub fn predict_features(&self, features: &[Vec<f64>]) -> Result<Value> {
        let p = self.view_logp(features)?;
        let lp = self.export_logp(&p);
        let (h, p) = self.decide(&lp, None);
        let conf = p[h];
        let p_round: Vec<f64> = p
            .iter()
            .map(|&v| round_n(v, 4))
            .collect();
        Ok(serde_json::json!({
            "quarters": h,
            "turn": QUARTERS[h],
            "p": p_round,
            "conf": round_n(conf, 4),
            "flag": conf < self.flag_below,
        }))
    }

    pub fn predict_frame(
        &self,
        lin: &[f32],
        w: usize,
        h: usize,
        params: &Params,
        border: [i64; 4],
        session_dir: Option<&Path>,
    ) -> Result<Value> {
        let (img, iw, ih) = render_small(lin, w, h, params, border, LONG_SIDE)?;
        let bb = get_backbone(&self.backbone_file, session_dir)?;
        let features = bb.view_features(&img, iw, ih)?;
        let _ = &self.backbone_sha256;
        self.predict_features(&features)
    }
}

fn round_n(v: f64, digits: usize) -> f64 {
    let s = format!("{:.*}", digits, v);
    s.parse::<f64>().unwrap_or(v)
}

fn logsumexp4(z: [f64; 4]) -> f64 {
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut s = 0.0f64;
    for v in z {
        s += (v - m).exp();
    }
    m + s.ln()
}

fn log_softmax4(z: [f64; 4]) -> [f64; 4] {
    let lse = logsumexp4(z);
    let mut out = [0.0f64; 4];
    for i in 0..4 {
        out[i] = z[i] - lse;
    }
    out
}

pub struct Backbone {
    net: OnnxNet,
    sha256: String,
}

impl Backbone {
    pub fn load(path: &Path) -> Result<Self> {
        let net = OnnxNet::load(path)?;
        let sha256 = sha256_hex(&std::fs::read(path)?);
        Ok(Backbone { net, sha256 })
    }

    pub fn feature_maps(&self, x: &[f32], c: usize, h: usize, w: usize) -> Result<Tensor> {
        let input = Tensor {
            shape: vec![c, h, w],
            data: x.to_vec(),
        };
        self.net.forward(input)
    }

    /// uint8 RGB views -> features [4, C*4].
    pub fn view_features(&self, img: &[u8], w: usize, h: usize) -> Result<Vec<Vec<f64>>> {
        use rayon::prelude::*;
        let out: Vec<Result<Vec<f64>>> = (0..4usize)
            .into_par_iter()
            .map(|q| -> Result<Vec<f64>> {
                let (v, vw, vh) = crate::orientation::turn_rgb8(img, w, h, QUARTERS[q]);
                let (x, xw, xh) = to_input(&v, vw, vh);
                let fm = self.feature_maps(&x, 3, xh, xw)?;
                Ok(adaptive_avg_pool(&fm, POOL_GRID))
            })
            .collect();
        out.into_iter().collect()
    }
}

static BB_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Backbone>>>> = OnceLock::new();
static MODEL_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<OrientationModel>>>> = OnceLock::new();

pub fn get_backbone(file: &str, session_dir: Option<&Path>) -> Result<Arc<Backbone>> {
    let p = backbone_path(file, session_dir)
        .ok_or_else(|| anyhow!("orientation backbone {} is missing", file))?;
    let key = p.canonicalize().unwrap_or_else(|_| p.clone());
    let cache = BB_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = cache.lock() {
        if let Some(bb) = map.get(&key) {
            return Ok(bb.clone());
        }
    }
    let bb = Arc::new(Backbone::load(&p)?);
    if let Ok(mut map) = cache.lock() {
        map.insert(key, bb.clone());
    }
    Ok(bb)
}

pub fn get_model(name_or_path: &str, session_dir: Option<&Path>) -> Result<Arc<OrientationModel>> {
    let dir = resolve_model_dir(name_or_path, session_dir)
        .ok_or_else(|| anyhow!("no NN orientation model at {:?}", name_or_path))?;
    let key = dir.canonicalize().unwrap_or_else(|_| dir.clone());
    let cache = MODEL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = cache.lock() {
        if let Some(m) = map.get(&key) {
            return Ok(m.clone());
        }
    }
    let model = Arc::new(OrientationModel::load(&dir, session_dir)?);
    // fail on load, not later: verify the saved model expects this backbone file
    let bb = get_backbone(&model.backbone_file, session_dir)?;
    if !model.backbone_sha256.is_empty() && bb.sha256 != model.backbone_sha256 {
        bail!(
            "orientation backbone {} is not the file this model was trained on (SHA-256 {}... vs {}...) - retrain the model (calibration kind orientation_nn)",
            model.backbone_file,
            &bb.sha256[..bb.sha256.len().min(12)],
            &model.backbone_sha256[..model.backbone_sha256.len().min(12)]
        );
    }
    if let Ok(mut map) = cache.lock() {
        map.insert(key, model.clone());
    }
    Ok(model)
}

// ---------------------------------------------------------------------------
// Picture rendering / network input
// ---------------------------------------------------------------------------

pub fn render_small(
    lin: &[f32],
    w: usize,
    h: usize,
    params: &Params,
    border: [i64; 4],
    long_side: usize,
) -> Result<(Vec<u8>, usize, usize)> {
    let l = border[0] as f64;
    let t = border[1] as f64;
    let r = border[2] as f64;
    let b = border[3] as f64;
    let crop_xywh = [l / w as f64, t / h as f64, (w as f64 - l - r) / w as f64, (h as f64 - t - b) / h as f64];
    render_small_xywh(lin, w, h, params, crop_xywh, long_side)
}

pub fn render_small_xywh(
    lin: &[f32],
    w: usize,
    h: usize,
    params: &Params,
    crop_xywh: [f64; 4],
    long_side: usize,
) -> Result<(Vec<u8>, usize, usize)> {
    let [x, y, cw, ch] = crop_xywh;
    let mut x0 = (x * w as f64).round_ties_even() as i64;
    let mut y0 = (y * h as f64).round_ties_even() as i64;
    let mut x1 = ((x + cw) * w as f64).round_ties_even() as i64;
    let mut y1 = ((y + ch) * h as f64).round_ties_even() as i64;
    x0 = x0.clamp(0, (w as i64 - 2).max(0));
    y0 = y0.clamp(0, (h as i64 - 2).max(0));
    x1 = x1.max(x0 + 2).min(w as i64);
    y1 = y1.max(y0 + 2).min(h as i64);
    let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
    let cwid = x1 - x0;
    let chei = y1 - y0;
    let mut crop = Vec::with_capacity(cwid * chei * 3);
    for yy in y0..y1 {
        let start = (yy * w + x0) * 3;
        crop.extend_from_slice(&lin[start..start + cwid * 3]);
    }
    let s = long_side as f64 / cwid.max(chei) as f64;
    let dw = ((cwid as f64 * s).round_ties_even() as i64).max(2) as usize;
    let dh = ((chei as f64 * s).round_ties_even() as i64).max(2) as usize;
    let small = area_resize(&crop, cwid, chei, 3, dw, dh);
    let rgb = params::render_srgb8(&small, dw, dh, params);
    Ok((rgb, dw, dh))
}

/// uint8 RGB -> CHW f32 ImageNet-normalized (Python `to_input`).
pub fn to_input(img: &[u8], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (dw, dh) = if w >= h {
        (INPUT_LONG, INPUT_SHORT)
    } else {
        (INPUT_SHORT, INPUT_LONG)
    };
    let src: Vec<f32> = img.iter().map(|&v| v as f32).collect();
    let res = area_resize(&src, w, h, 3, dw, dh);
    let hw = dw * dh;
    let mut out = vec![0.0f32; 3 * hw];
    for i in 0..hw {
        for c in 0..3 {
            // OpenCV writes a uint8 image: round the area average.
            let q = res[i * 3 + c].round_ties_even().clamp(0.0, 255.0);
            let v = q / 255.0f32;
            out[c * hw + i] = (v - MEAN[c]) / STD[c];
        }
    }
    (out, dw, dh)
}

/// numpy `adaptive_avg_pool2d(fm, g).flatten(1)` for a single [C,H,W] map.
pub fn adaptive_avg_pool(fm: &Tensor, g: usize) -> Vec<f64> {
    if fm.shape.len() != 3 {
        return Vec::new();
    }
    let (c, hh, ww) = (fm.shape[0], fm.shape[1], fm.shape[2]);
    let mut out = Vec::with_capacity(c * g * g);
    let edges = |length: usize| -> Vec<(usize, usize)> {
        (0..g)
            .map(|i| {
                let a = i * length / g;
                let b = ((i + 1) * length + g - 1) / g;
                (a, b)
            })
            .collect()
    };
    let eh = edges(hh);
    let ew = edges(ww);
    for ch in 0..c {
        let base = ch * hh * ww;
        for &(h0, h1) in &eh {
            for &(w0, w1) in &ew {
                let mut s = 0.0f64;
                let mut n = 0usize;
                for yy in h0..h1 {
                    for xx in w0..w1 {
                        s += fm.data[base + yy * ww + xx] as f64;
                        n += 1;
                    }
                }
                let mean = if n > 0 { (s / n as f64) as f32 } else { 0.0 };
                out.push(mean as f64);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// SHA-256 (backbone verification, mirrors Python orientation_nn.file_sha256)
// ---------------------------------------------------------------------------

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut s = String::with_capacity(64);
    for v in h {
        s.push_str(&format!("{:08x}", v));
    }
    s
}
