//! Direct-NN inversion runtime (Phase 2): the Rust port of Python's
//! `auto_negadoctor/nn_direct.py` — feature extraction, numpy forward pass
//! over the exported `weights.npz`, ensemble/shape decode and negadoctor
//! params.  Used by the UI to re-predict a frame's params when its crop / film
//! base is corrected (`debug_ui.py`'s `_nn_repredict`), with no Python at
//! run time.
//!
//! Supported: linear (no hidden layers) models, no spatial inputs, tone modes
//! anchored / quantile / free, colour + B&W (`prior_bw` + neutralizing wb).

use crate::npz::{load_npz, NpyArray};
use crate::params::{self, Params};
use anyhow::{anyhow, bail, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

const FEATURE_STRIDE_FRAC: f64 = 0.003;
const DENS_PCTS: [f64; 7] = [1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0];
const CAST_PCTS: [f64; 3] = [10.0, 50.0, 90.0];
const BAND_EDGES: [f64; 6] = [0.0, 10.0, 30.0, 70.0, 90.0, 100.0];
const SUMMARY_PCTS: [f64; 3] = [10.0, 50.0, 90.0];
const ANCHOR_LO_PCT: f64 = 1.0;
const ANCHOR_HI_PCT: f64 = 99.5;
const SHADOW_BAND: (f64, f64) = (5.0, 30.0);
const HIGHLIGHT_BAND: (f64, f64) = (90.0, 99.5);
const D_FLOOR: f64 = 0.02;
const LUMA_W: [f64; 3] = [0.299, 0.587, 0.114];
const N_SAMPLES: usize = 4096;
const Q_THIN: f64 = 99.0;
const Q_DENSE: f64 = 0.5;
const N_FEATURES: usize = 69;
const N_OUT: usize = 14;
/// nn_direct's own soft-clip clip range (the decode space, not darktable's).
const NN_SOFT_CLIP_RANGE: (f64, f64) = (0.05, 1.0);

// ---------------------------------------------------------------------------
// Numeric helpers (numpy semantics)
// ---------------------------------------------------------------------------

/// numpy.percentile(..., method="linear") on an already-sorted slice.
fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    // numpy: quantile = q / 100; virtual_index = quantile * (n - 1)
    let quantile = q / 100.0;
    let vi = quantile * (n as f64 - 1.0);
    let lo = vi.floor() as usize;
    let hi = vi.ceil() as usize;
    let t = vi - lo as f64;
    if lo == hi {
        sorted[lo.min(n - 1)]
    } else {
        let a = sorted[lo.min(n - 1)];
        let b = sorted[hi.min(n - 1)];
        a + (b - a) * t
    }
}

fn sorted_copy(v: &[f64]) -> Vec<f64> {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s
}

fn percentile(v: &[f64], q: f64) -> f64 {
    percentile_sorted(&sorted_copy(v), q)
}

fn band_mean(d: &[[f64; 3]], sorted_m: &[f64], m: &[f64], lo_pct: f64, hi_pct: f64) -> [f64; 3] {
    let lo = percentile_sorted(sorted_m, lo_pct);
    let hi = percentile_sorted(sorted_m, hi_pct);
    let mut sum = [0.0f64; 3];
    let mut cnt = 0usize;
    for (i, mi) in m.iter().enumerate() {
        if *mi >= lo && *mi <= hi {
            for c in 0..3 {
                sum[c] += d[i][c];
            }
            cnt += 1;
        }
    }
    if cnt > 0 {
        [sum[0] / cnt as f64, sum[1] / cnt as f64, sum[2] / cnt as f64]
    } else {
        let n = m.len().max(1) as f64;
        let mut all = [0.0f64; 3];
        for row in d {
            for c in 0..3 {
                all[c] += row[c];
            }
        }
        [all[0] / n, all[1] / n, all[2] / n]
    }
}

fn zero_sum(x: [f64; 3]) -> [f64; 3] {
    let mu = (x[0] + x[1] + x[2]) / 3.0;
    [x[0] - mu, x[1] - mu, x[2] - mu]
}

fn transmission(d: [f64; 3], wb_high: [f64; 3], wb_low: [f64; 3], d_max: f64, offset: f64, t: &mut [f64; 3]) {
    for c in 0..3 {
        t[c] = 10.0f64.powf(wb_high[c] * (-d[c] / d_max + offset * wb_low[c]));
    }
}

fn luma(t: [f64; 3]) -> f64 {
    t[0] * LUMA_W[0] + t[1] * LUMA_W[1] + t[2] * LUMA_W[2]
}

/// Strided crop rows of the linear frame inside the (l,t,r,b) border, f64 RGB.
fn crop_rows(lin: &[f32], width: usize, height: usize, border: [f64; 4]) -> Vec<[f64; 3]> {
    let l = border[0] as i64;
    let t = border[1] as i64;
    let r = border[2] as i64;
    let b = border[3] as i64;
    let w = width as i64;
    let h = height as i64;
    let s = std::cmp::max(1, (width as f64 * FEATURE_STRIDE_FRAC).round_ties_even() as i64);
    let y_end = (h - b).min(h);
    let x_end = (w - r).min(w);
    let mut rows = Vec::new();
    if y_end <= 0 || x_end <= 0 {
        return rows;
    }
    let start_y = t.max(0);
    let start_x = l.max(0);
    let mut y = start_y;
    while y < y_end {
        let mut x = start_x;
        while x < x_end {
            let i = ((y as usize) * width + x as usize) * 3;
            rows.push([lin[i] as f64, lin[i + 1] as f64, lin[i + 2] as f64]);
            x += s;
        }
        y += s;
    }
    rows
}

fn densities(rows: &[[f64; 3]], dmin: [f64; 3]) -> Vec<[f64; 3]> {
    rows.iter()
        .map(|r| {
            [
                (dmin[0] / r[0].max(params::THR)).log10(),
                (dmin[1] / r[1].max(params::THR)).log10(),
                (dmin[2] / r[2].max(params::THR)).log10(),
            ]
        })
        .collect()
}

struct FrameFeatures {
    feats: Vec<f64>,
    anchors: [[f64; 3]; 4],
    samples: Vec<[f64; 3]>,
}

fn pixel_sample(d: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let n = d.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(N_SAMPLES);
    if n <= N_SAMPLES {
        for i in 0..N_SAMPLES {
            out.push(d[i % n]);
        }
    } else {
        let step = (n as f64 - 1.0) / (N_SAMPLES as f64 - 1.0);
        for i in 0..N_SAMPLES {
            let v = (i as f64 * step).round_ties_even() as usize;
            out.push(d[v.min(n - 1)]);
        }
    }
    out
}

fn frame_inputs(
    lin: &[f32],
    width: usize,
    height: usize,
    border: [f64; 4],
    dmin: [f64; 3],
    roll_ctx: &[f64],
    exposure_ratio: f64,
) -> Result<FrameFeatures> {
    let rows = crop_rows(lin, width, height, border);
    let d = densities(&rows, dmin);
    if d.len() < 16 {
        bail!("content crop too small for the NN inversion");
    }
    let n = d.len();
    let mut cols: [Vec<f64>; 3] = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
    let mut m = Vec::with_capacity(n);
    for row in &d {
        cols[0].push(row[0]);
        cols[1].push(row[1]);
        cols[2].push(row[2]);
        m.push((row[0] + row[1] + row[2]) / 3.0);
    }
    let sorted_cols = [sorted_copy(&cols[0]), sorted_copy(&cols[1]), sorted_copy(&cols[2])];
    let sorted_m = sorted_copy(&m);

    let mut feats: Vec<f64> = Vec::with_capacity(N_FEATURES);
    for c in 0..3 {
        for p in DENS_PCTS {
            feats.push(percentile_sorted(&sorted_cols[c], p));
        }
    }
    for (a, b) in [(0usize, 1usize), (1usize, 2usize)] {
        let diff: Vec<f64> = (0..n).map(|i| cols[a][i] - cols[b][i]).collect();
        let sd_ = sorted_copy(&diff);
        for p in CAST_PCTS {
            feats.push(percentile_sorted(&sd_, p));
        }
    }
    for k in 0..5 {
        let bm = band_mean(&d, &sorted_m, &m, BAND_EDGES[k], BAND_EDGES[k + 1]);
        let mean = (bm[0] + bm[1] + bm[2]) / 3.0;
        feats.push(mean);
        feats.push(bm[0] - mean);
        feats.push(bm[1] - mean);
        feats.push(bm[2] - mean);
    }
    for c in 0..3 {
        feats.push(dmin[c].max(params::THR).ln());
    }
    let ctx: Vec<f64> = if roll_ctx.len() >= 9 {
        roll_ctx[..9].to_vec()
    } else {
        let mut v = roll_ctx.to_vec();
        v.resize(9, 0.0);
        v
    };
    // summary percentiles: np.percentile(d, SUMMARY_PCTS, axis=0).T.reshape(-1)
    // -> channel-major: pct10_r, pct50_r, pct90_r, pct10_g, ...
    let mut summ = Vec::with_capacity(9);
    for c in 0..3 {
        for p in SUMMARY_PCTS {
            summ.push(percentile_sorted(&sorted_cols[c], p));
        }
    }
    feats.extend_from_slice(&ctx);
    for i in 0..9 {
        feats.push(summ[i] - ctx[i]);
    }
    let er = if exposure_ratio == 0.0 { 1.0 } else { exposure_ratio };
    feats.push(er.max(1e-6).ln());

    let anchors = [
        [
            percentile_sorted(&sorted_cols[0], ANCHOR_LO_PCT),
            percentile_sorted(&sorted_cols[1], ANCHOR_LO_PCT),
            percentile_sorted(&sorted_cols[2], ANCHOR_LO_PCT),
        ],
        [
            percentile_sorted(&sorted_cols[0], ANCHOR_HI_PCT),
            percentile_sorted(&sorted_cols[1], ANCHOR_HI_PCT),
            percentile_sorted(&sorted_cols[2], ANCHOR_HI_PCT),
        ],
        band_mean(&d, &sorted_m, &m, SHADOW_BAND.0, SHADOW_BAND.1),
        band_mean(&d, &sorted_m, &m, HIGHLIGHT_BAND.0, HIGHLIGHT_BAND.1),
    ];
    let samples = pixel_sample(&d);
    Ok(FrameFeatures { feats, anchors, samples })
}

/// Python `density_summary`: per-channel density percentiles of the frame's
/// content over the border (the per-frame source of the roll context).
pub fn density_summary(lin: &[f32], width: usize, height: usize, border: [f64; 4], dmin: [f64; 3]) -> Vec<f64> {
    let rows = crop_rows(lin, width, height, border);
    let d = densities(&rows, dmin);
    let mut out = vec![0.0f64; 9];
    if d.is_empty() {
        return out;
    }
    let n = d.len();
    for c in 0..3 {
        let mut col: Vec<f64> = (0..n).map(|i| d[i][c]).collect();
        col.sort_by(|a, b| a.total_cmp(b));
        for (k, p) in SUMMARY_PCTS.iter().enumerate() {
            out[c * 3 + k] = percentile_sorted(&col, *p);
        }
    }
    out
}

/// Python `roll_context`: per-column median of the roll's frame summaries.
pub fn roll_context(summaries: &[Vec<f64>]) -> Vec<f64> {
    let n = 9usize;
    if summaries.is_empty() {
        return vec![0.0; n];
    }
    let mut out = vec![0.0f64; n];
    for k in 0..n {
        let mut vals: Vec<f64> = summaries.iter().map(|s| s.get(k).copied().unwrap_or(0.0)).collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        out[k] = if vals.len() % 2 == 1 {
            vals[vals.len() / 2]
        } else {
            0.5 * (vals[vals.len() / 2 - 1] + vals[vals.len() / 2])
        };
    }
    out
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Prior {
    d_max_ln: f64,
    offset: f64,
    gamma_ln: f64,
    soft_clip: f64,
    wb_low: [f64; 3],
    wb_low_gray: f64,
    wb_high: [f64; 3],
    wb_high_gray: f64,
    tone_lo: f64,
    tone_hi: f64,
}

fn vf(v: &Value, k: &str) -> Result<f64> {
    v.get(k)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| anyhow!("model prior missing {}", k))
}
fn v3(v: &Value, k: &str) -> Result<[f64; 3]> {
    let a = v
        .get(k)
        .and_then(|x| x.as_array())
        .ok_or_else(|| anyhow!("model prior missing {}", k))?;
    if a.len() < 3 {
        bail!("model prior {} has {} values", k, a.len());
    }
    Ok([
        a[0].as_f64().unwrap_or(0.0),
        a[1].as_f64().unwrap_or(0.0),
        a[2].as_f64().unwrap_or(0.0),
    ])
}
fn parse_prior(v: &Value) -> Result<Prior> {
    Ok(Prior {
        d_max_ln: vf(v, "D_max")?,
        offset: vf(v, "offset")?,
        gamma_ln: vf(v, "gamma")?,
        soft_clip: vf(v, "soft_clip")?,
        wb_low: v3(v, "wb_low")?,
        wb_low_gray: vf(v, "wb_low_gray")?,
        wb_high: v3(v, "wb_high")?,
        wb_high_gray: vf(v, "wb_high_gray")?,
        tone_lo: vf(v, "tone_lo")?,
        tone_hi: vf(v, "tone_hi")?,
    })
}

pub struct Model {
    pub path: PathBuf,
    members: usize,
    kappa: f64,
    tone_mode: String,
    wb_gray: bool,
    spatial: bool,
    prior: Prior,
    prior_bw: Option<Prior>,
    mu: Vec<f64>,
    sd: Vec<f64>,
    n_in: usize,
    heads: Vec<(Vec<f64>, Vec<f64>)>,
}

fn mat(name: &str, w: &HashMap<String, NpyArray>) -> Result<(Vec<usize>, Vec<f64>)> {
    let a = w
        .get(name)
        .ok_or_else(|| anyhow!("weights.npz missing {}", name))?;
    Ok((a.shape.clone(), a.data.clone()))
}

impl Model {
    pub fn load(dir: &Path) -> Result<Self> {
        let meta_text = std::fs::read_to_string(dir.join("model.json"))
            .map_err(|e| anyhow!("cannot read {}/model.json: {}", dir.display(), e))?;
        let meta: Value = serde_json::from_str(&meta_text).map_err(|e| anyhow!("bad model.json: {}", e))?;
        if meta.get("kind").and_then(|v| v.as_str()) != Some("inversion_nn_direct") {
            bail!(
                "not a direct NN inversion model (kind {:?})",
                meta.get("kind").and_then(|v| v.as_str())
            );
        }
        if meta.get("feature_version").and_then(|v| v.as_i64()) != Some(1) {
            bail!("unsupported direct NN feature_version");
        }
        let hidden = meta.get("hidden").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
        if hidden > 0 {
            bail!("direct NN models with hidden layers are not supported yet");
        }
        let spatial = meta.get("spatial").and_then(|v| v.as_bool()).unwrap_or(false);
        if spatial {
            bail!("direct NN models with spatial inputs are not supported yet");
        }
        let members = meta.get("members").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        let kappa = meta.get("agree_kappa").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let tone_mode = meta
            .get("tone_mode")
            .and_then(|v| v.as_str())
            .unwrap_or("anchored")
            .to_string();
        let wb_gray = meta.get("wb_gray").and_then(|v| v.as_bool()).unwrap_or(true);
        let prior = parse_prior(meta.get("prior").ok_or_else(|| anyhow!("model.json missing prior"))?)?;
        let prior_bw = match meta.get("prior_bw") {
            Some(v) if !v.is_null() => Some(parse_prior(v)?),
            _ => None,
        };
        let weights = load_npz(&dir.join("weights.npz"))?;
        let mu = weights.get("mu").ok_or_else(|| anyhow!("no mu"))?.data.clone();
        let sd = weights.get("sd").ok_or_else(|| anyhow!("no sd"))?.data.clone();
        if mu.len() != N_FEATURES || sd.len() != N_FEATURES {
            bail!(
                "model input count {} (expected {}): spatial/other models not supported",
                mu.len(),
                N_FEATURES
            );
        }
        let mut heads = Vec::with_capacity(members);
        for k in 0..members {
            let (shape, w) = mat(&format!("m{}.head.w", k), &weights)?;
            let (_, b) = mat(&format!("m{}.head.b", k), &weights)?;
            if shape.len() != 2 || shape[0] != N_OUT || shape[1] != N_FEATURES {
                bail!("unexpected head.w shape {:?}", shape);
            }
            heads.push((w, b));
        }
        Ok(Model {
            path: dir.to_path_buf(),
            members,
            kappa,
            tone_mode,
            wb_gray,
            spatial,
            prior,
            prior_bw,
            mu,
            sd,
            n_in: N_FEATURES,
            heads,
        })
    }

    fn forward(&self, feats: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0f64; self.n_in];
        for i in 0..self.n_in {
            let v = (feats[i] - self.mu[i]) / self.sd[i];
            x[i] = v.clamp(-5.0, 5.0);
        }
        let mut raws: Vec<Vec<f64>> = Vec::with_capacity(self.members);
        for (w, b) in &self.heads {
            let mut out = vec![0.0f64; N_OUT];
            for j in 0..N_OUT {
                let row = &w[j * self.n_in..(j + 1) * self.n_in];
                let mut acc = 0.0f64;
                for i in 0..self.n_in {
                    acc += x[i] * row[i];
                }
                out[j] = acc + b[j];
            }
            raws.push(out);
        }
        // ensemble_g: mean of tanh, shrunk toward 0 where they disagree
        let mut s_sum = vec![0.0f64; N_OUT];
        let mut s_vals: Vec<Vec<f64>> = Vec::with_capacity(raws.len());
        for r in &raws {
            let t: Vec<f64> = r.iter().map(|v| v.tanh()).collect();
            for j in 0..N_OUT {
                s_sum[j] += t[j];
            }
            s_vals.push(t);
        }
        let m: Vec<f64> = s_sum.iter().map(|v| v / raws.len() as f64).collect();
        if raws.len() < 2 || self.kappa <= 0.0 {
            return m;
        }
        let mut g = vec![0.0f64; N_OUT];
        for j in 0..N_OUT {
            let mut vsum = 0.0f64;
            for t in &s_vals {
                let d = t[j] - m[j];
                vsum += d * d;
            }
            let var = vsum / (raws.len() as f64 - 1.0);
            g[j] = m[j] * (m[j] * m[j]) / (m[j] * m[j] + self.kappa * var + 1e-12);
        }
        g
    }

    fn decode(
        &self,
        g: &[f64],
        anchors: &[[f64; 3]; 4],
        prior: &Prior,
        samples: &[[f64; 3]],
        bw: bool,
        bw_wb: Option<([f64; 3], [f64; 3])>,
    ) -> Predicted {
        let range = |name: &str| -> f64 {
            match name {
                "wb_low" => 0.6,
                "wb_low_gray" => 0.5,
                "wb_high" => 0.6,
                "wb_high_gray" => 0.5,
                "D_max" => 0.3,
                "offset" => 0.1,
                "gamma" => 0.6,
                "soft_clip" => 0.35,
                "tone_lo" => {
                    if self.tone_mode == "free" {
                        0.4
                    } else {
                        0.4
                    }
                }
                "tone_hi" => {
                    if self.tone_mode == "free" {
                        0.6
                    } else {
                        0.1
                    }
                }
                _ => 0.0,
            }
        };
        let d_max = (prior.d_max_ln + range("D_max") * g[8]).exp().clamp(params::DMAX_RANGE.0, params::DMAX_RANGE.1);
        let offset = (prior.offset + range("offset") * g[9]).clamp(params::OFFSET_RANGE.0, params::OFFSET_RANGE.1);
        let gamma = (prior.gamma_ln + range("gamma") * g[10]).exp().clamp(params::GAMMA_RANGE.0, params::GAMMA_RANGE.1);
        let soft_clip = (prior.soft_clip + range("soft_clip") * g[11])
            .clamp(NN_SOFT_CLIP_RANGE.0, NN_SOFT_CLIP_RANGE.1);

        let a_l = if self.wb_gray {
            (prior.wb_low_gray + range("wb_low_gray") * g[3]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let g_l = zero_sum([
            -(anchors[2][0].max(D_FLOOR)).ln(),
            -(anchors[2][1].max(D_FLOOR)).ln(),
            -(anchors[2][2].max(D_FLOOR)).ln(),
        ]);
        let mut wl = [0.0f64; 3];
        let raw_l = zero_sum([
            range("wb_low") * g[0],
            range("wb_low") * g[1],
            range("wb_low") * g[2],
        ]);
        for c in 0..3 {
            wl[c] = (prior.wb_low[c] + raw_l[c] + a_l * g_l[c]).exp();
        }
        let wl_max = wl[0].max(wl[1]).max(wl[2]);
        let mut wb_low = [0.0f64; 3];
        for c in 0..3 {
            wb_low[c] = (wl[c] / wl_max).clamp(params::WB_RANGE.0, params::WB_RANGE.1);
        }

        let a_h = if self.wb_gray {
            (prior.wb_high_gray + range("wb_high_gray") * g[7]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut r = [0.0f64; 3];
        for c in 0..3 {
            r[c] = anchors[3][c] / d_max - offset * wb_low[c];
        }
        let g_h = zero_sum([
            -(r[0].max(D_FLOOR)).ln(),
            -(r[1].max(D_FLOOR)).ln(),
            -(r[2].max(D_FLOOR)).ln(),
        ]);
        let raw_h = zero_sum([
            range("wb_high") * g[4],
            range("wb_high") * g[5],
            range("wb_high") * g[6],
        ]);
        let mut wh = [0.0f64; 3];
        for c in 0..3 {
            wh[c] = (prior.wb_high[c] + raw_h[c] + a_h * g_h[c]).exp();
        }
        let wh_min = wh[0].min(wh[1]).min(wh[2]);
        let mut wb_high = [0.0f64; 3];
        for c in 0..3 {
            wb_high[c] = (wh[c] / wh_min).clamp(params::WB_RANGE.0, params::WB_RANGE.1);
        }
        if bw {
            match bw_wb {
                None => {
                    wb_low = [1.0; 3];
                    wb_high = [1.0; 3];
                }
                Some((wl_, wh_)) => {
                    wb_low = wl_;
                    wb_high = wh_;
                }
            }
        }

        let (black, exposure) = if self.tone_mode == "anchored" || self.tone_mode == "quantile" {
            let p_lo = prior.tone_lo + range("tone_lo") * g[12];
            let p_hi = prior.tone_hi + range("tone_hi") * g[13];
            let (t_lo, t_hi) = if self.tone_mode == "quantile" {
                let mut ts = Vec::with_capacity(samples.len());
                for s in samples {
                    let mut a = [0.0f64; 3];
                    for c in 0..3 {
                        a[c] = 10.0f64.powf(
                            wb_high[c] * (-s[c] / d_max + offset * wb_low[c]),
                        );
                    }
                    ts.push(luma(a));
                }
                (percentile(&ts, Q_THIN), percentile(&ts, Q_DENSE))
            } else {
                let mut a = [0.0f64; 3];
                transmission(anchors[0], wb_high, wb_low, d_max, offset, &mut a);
                let t_lo = luma(a);
                let mut b = [0.0f64; 3];
                transmission(anchors[1], wb_high, wb_low, d_max, offset, &mut b);
                (t_lo, luma(b))
            };
            let exposure = ((p_hi - p_lo).max(0.02) / (t_lo - t_hi).max(1e-3))
                .clamp(params::EXPOSURE_RANGE.0, params::EXPOSURE_RANGE.1);
            let black = (p_hi / exposure + t_hi - 1.0)
                .clamp(params::BLACK_RANGE.0, params::BLACK_RANGE.1);
            (black, exposure)
        } else {
            let black = (prior.tone_lo + range("tone_lo") * g[12])
                .clamp(params::BLACK_RANGE.0, params::BLACK_RANGE.1);
            let exposure = (prior.tone_hi + range("tone_hi") * g[13])
                .exp()
                .clamp(params::EXPOSURE_RANGE.0, params::EXPOSURE_RANGE.1);
            (black, exposure)
        };
        Predicted {
            wb_low,
            wb_high,
            d_max,
            offset,
            black,
            exposure,
            gamma,
            soft_clip,
        }
    }

    /// Python `predict_frame`: returns negadoctor params for one frame.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_frame(
        &self,
        lin: &[f32],
        width: usize,
        height: usize,
        border: [f64; 4],
        dmin: [f64; 3],
        roll_ctx: &[f64],
        exposure_ratio: f64,
        bw: bool,
        film_stock: i32,
        bw_wb: Option<([f64; 3], [f64; 3])>,
    ) -> Result<Params> {
        let ff = frame_inputs(lin, width, height, border, dmin, roll_ctx, exposure_ratio)?;
        let g = if bw {
            vec![0.0f64; N_OUT]
        } else {
            self.forward(&ff.feats)
        };
        let prior = if bw {
            self.prior_bw.as_ref().unwrap_or(&self.prior)
        } else {
            &self.prior
        };
        let dec = self.decode(&g, &ff.anchors, prior, &ff.samples, bw, bw_wb);
        Ok(Params {
            film_stock: if bw { film_stock } else { 1 },
            dmin,
            wb_high: dec.wb_high,
            wb_low: dec.wb_low,
            d_max: dec.d_max,
            offset: dec.offset,
            black: dec.black,
            gamma: dec.gamma,
            soft_clip: dec.soft_clip,
            exposure: dec.exposure,
        })
    }

    pub fn tone_mode(&self) -> &str {
        &self.tone_mode
    }
    pub fn spatial(&self) -> bool {
        self.spatial
    }
    pub fn has_bw_prior(&self) -> bool {
        self.prior_bw.is_some()
    }
    pub fn name(&self) -> String {
        self.path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default()
    }
}

struct Predicted {
    wb_low: [f64; 3],
    wb_high: [f64; 3],
    d_max: f64,
    offset: f64,
    black: f64,
    exposure: f64,
    gamma: f64,
    soft_clip: f64,
}

// ---------------------------------------------------------------------------
// Model resolution + cache
// ---------------------------------------------------------------------------

fn has_model(dir: &Path) -> bool {
    dir.join("model.json").is_file() && dir.join("weights.npz").is_file()
}

/// `nn_direct.resolve_model_dir`: a model NAME (folder under
/// `auto_negadoctor/presets/stages/inversion/`), a model folder, or a
/// calibration session folder (its `model/` subfolder).
pub fn resolve_model_dir(name_or_path: &str, session_dir: Option<&Path>) -> Option<PathBuf> {
    let p = Path::new(name_or_path);
    for cand in [p.to_path_buf(), p.join("model")] {
        if has_model(&cand) {
            return Some(cand);
        }
    }
    let rel = format!("auto_negadoctor/presets/stages/inversion/{}", name_or_path);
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
    // compile-time repo location (dev builds)
    if let Some(manifest) = option_env!("CARGO_MANIFEST_DIR") {
        if let Some(repo) = Path::new(manifest).parent() {
            roots.push(repo.to_path_buf());
        }
    }
    for root in roots {
        let cand = root.join(&rel);
        if has_model(&cand) {
            return Some(cand);
        }
    }
    None
}

static MODEL_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Model>>>> = OnceLock::new();

pub fn get_model(name_or_path: &str, session_dir: Option<&Path>) -> Result<Arc<Model>> {
    let dir = resolve_model_dir(name_or_path, session_dir)
        .ok_or_else(|| anyhow!("no direct NN inversion model at {:?}", name_or_path))?;
    let key = dir.canonicalize().unwrap_or_else(|_| dir.clone());
    let cache = MODEL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = cache.lock() {
        if let Some(m) = map.get(&key) {
            return Ok(m.clone());
        }
    }
    let model = Arc::new(Model::load(&dir)?);
    if let Ok(mut map) = cache.lock() {
        map.insert(key, model.clone());
    }
    Ok(model)
}
