//! NN crop runtime (Phase 2): the Rust port of Python's
//! `auto_negadoctor/crop_nn.py` - canonical area resample, per-edge 1-D line
//! profiles, the dilated 1-D residual CNN ensemble, the wide-rebate check,
//! the roll-median deep-trim guard and the degenerate fallback.

use crate::film_base::area_resize;
use crate::npz::load_npz;
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

pub const FEATURE_VERSION: i64 = 1;
pub const MODEL_KIND: &str = "crop_nn";

pub const CANON_SHORT: usize = 1000;
const DEPTH_FRAC: f64 = 0.6;
const MAX_BINS: usize = 900;
const _THR: f32 = 1e-6;

const DMAX_T: [f64; 13] = [-0.1, -0.03, 0.0, 0.03, 0.06, 0.1, 0.15, 0.22, 0.3, 0.45, 0.7, 1.0, 1.5];
const DMINP_T: [f64; 3] = [-0.1, -0.05, -0.02];
const LREL_T: [f64; 5] = [0.6, 0.9, 1.2, 1.5, 2.0];
const HUE_T: [f64; 6] = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12];
const LREL_Q: [f64; 3] = [10.0, 50.0, 90.0];

pub const N_LINE: usize = 36;
pub const N_PROFILE: usize = 79;
pub const N_INPUT: usize = 83;
const N_EDGES: usize = 4;

const I_LREL_MEAN: usize = 31;
const I_HUE03: usize = 23;
const I_DMAX01: usize = 5;
const I_LREL12: usize = 18;
const I_REBATE: usize = 27;
const I_BAND_HUE: usize = 73;
const I_SHADOW: usize = 72;
const I_CUM: [usize; 3] = [I_HUE03, I_DMAX01, I_LREL12];

pub const WIDE_LINE_FRAC: f32 = 0.8;
pub const WIDE_BAND_HUE_TOL: f32 = 0.0094;
pub const WIDE_MIN_FRAC: f64 = 0.08;
pub const WIDE_MAX_FRAC: f64 = 0.55;
pub const WIDE_PENUMBRA_FRAC: f64 = 0.04;
pub const WIDE_PAD_FRAC: f64 = 0.005;
pub const WIDE_SUPPORT_TOL: f64 = 0.01;
pub const DEEP_TRIM_GUARD: f64 = 0.10;

#[derive(Clone, Debug)]
pub struct Arch {
    pub channels: usize,
    pub dilations: Vec<usize>,
    pub groups: usize,
    pub inputs: usize,
}

#[derive(Clone)]
struct Block {
    n1g: Vec<f64>,
    n1b: Vec<f64>,
    c1w: Vec<f64>,
    c1b: Vec<f64>,
    n2g: Vec<f64>,
    n2b: Vec<f64>,
    c2w: Vec<f64>,
    c2b: Vec<f64>,
    dil: usize,
}

#[derive(Clone)]
struct Member {
    inp_w: Vec<f64>,
    inp_b: Vec<f64>,
    blocks: Vec<Block>,
    out_w: Vec<f64>,
    out_b: f64,
}

#[derive(Clone)]
pub struct CropModel {
    pub dir: PathBuf,
    pub name: String,
    pub arch: Arch,
    pub members: usize,
    pub mono: bool,
    pub quantile: f64,
    pub wide_guard: bool,
    pub wide_guard_min_p: f64,
    mu_f32: Vec<f32>,
    sd_f32: Vec<f32>,
    nets: Vec<Member>,
}

fn w_get(w: &HashMap<String, Vec<f64>>, key: &str) -> Result<Vec<f64>> {
    w.get(key)
        .cloned()
        .ok_or_else(|| anyhow!("crop model weights missing {key}"))
}

fn expect_len(name: &str, v: &[f64], want: usize) -> Result<()> {
    if v.len() != want {
        bail!("crop model weight {name}: len {} != {want}", v.len());
    }
    Ok(())
}

impl CropModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("model.json"))
                .map_err(|e| anyhow!("cannot read model.json in {}: {e}", dir.display()))?,
        )?;
        if meta.get("kind").and_then(|v| v.as_str()) != Some(MODEL_KIND) {
            bail!(
                "not an NN crop model (kind {:?})",
                meta.get("kind").and_then(|v| v.as_str())
            );
        }
        let fv = meta.get("feature_version").and_then(|v| v.as_i64()).unwrap_or(-1);
        if fv != FEATURE_VERSION {
            bail!(
                "NN crop model {} was trained with feature version {fv}, this code has {FEATURE_VERSION} - retrain it",
                dir.display()
            );
        }
        let arch_v = meta.get("arch").ok_or_else(|| anyhow!("crop model.json has no arch"))?;
        let channels = arch_v
            .get("channels")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow!("arch.channels"))? as usize;
        let groups = arch_v
            .get("groups")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow!("arch.groups"))? as usize;
        let inputs = arch_v
            .get("inputs")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow!("arch.inputs"))? as usize;
        let dilations: Vec<usize> = arch_v
            .get("dilations")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("arch.dilations"))?
            .iter()
            .filter_map(|x| x.as_u64().map(|u| u as usize))
            .collect();
        if inputs != N_INPUT {
            bail!("crop model inputs {inputs} != {N_INPUT}");
        }
        if channels % groups != 0 {
            bail!("crop model channels {channels} not divisible by groups {groups}");
        }
        let arch = Arch { channels, dilations, groups, inputs };
        let members = meta
            .get("members")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow!("crop model.json has no members"))? as usize;
        let mono = meta.get("mono").and_then(|v| v.as_bool()).unwrap_or(false);
        let quantile = meta
            .get("quantile")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| anyhow!("crop model.json has no quantile"))?;
        let wide_guard = meta.get("wide_guard").and_then(|v| v.as_bool()).unwrap_or(true);
        let wide_guard_min_p = meta
            .get("wide_guard_min_p")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.05);

        let npz = load_npz(&dir.join("weights.npz"))?;
        let mut w: HashMap<String, Vec<f64>> = HashMap::new();
        for (k, a) in npz {
            w.insert(k, a.data);
        }
        let mu = w_get(&w, "mu")?;
        let sd = w_get(&w, "sd")?;
        expect_len("mu", &mu, arch.inputs)?;
        expect_len("sd", &sd, arch.inputs)?;
        let mu_f32: Vec<f32> = mu.iter().map(|&v| v as f32).collect();
        let sd_f32: Vec<f32> = sd.iter().map(|&v| v as f32).collect();

        let c = arch.channels;
        let mut nets = Vec::with_capacity(members);
        for m in 0..members {
            let p = format!("m{m}.");
            let inp_w = w_get(&w, &format!("{p}inp.w"))?;
            let inp_b = w_get(&w, &format!("{p}inp.b"))?;
            expect_len("inp.w", &inp_w, c * arch.inputs)?;
            expect_len("inp.b", &inp_b, c)?;
            let mut blocks = Vec::with_capacity(arch.dilations.len());
            for (i, &d) in arch.dilations.iter().enumerate() {
                let bp = format!("{p}b{i}.");
                let n1g = w_get(&w, &format!("{bp}n1.g"))?;
                let n1b = w_get(&w, &format!("{bp}n1.b"))?;
                let c1w = w_get(&w, &format!("{bp}c1.w"))?;
                let c1b = w_get(&w, &format!("{bp}c1.b"))?;
                let n2g = w_get(&w, &format!("{bp}n2.g"))?;
                let n2b = w_get(&w, &format!("{bp}n2.b"))?;
                let c2w = w_get(&w, &format!("{bp}c2.w"))?;
                let c2b = w_get(&w, &format!("{bp}c2.b"))?;
                expect_len("n1.g", &n1g, c)?;
                expect_len("n1.b", &n1b, c)?;
                expect_len("c1.w", &c1w, c * c * 3)?;
                expect_len("c1.b", &c1b, c)?;
                expect_len("n2.g", &n2g, c)?;
                expect_len("n2.b", &n2b, c)?;
                expect_len("c2.w", &c2w, c * c)?;
                expect_len("c2.b", &c2b, c)?;
                blocks.push(Block { n1g, n1b, c1w, c1b, n2g, n2b, c2w, c2b, dil: d });
            }
            let out_w = w_get(&w, &format!("{p}out.w"))?;
            let out_b = w_get(&w, &format!("{p}out.b"))?;
            expect_len("out.w", &out_w, c)?;
            expect_len("out.b", &out_b, 1)?;
            nets.push(Member { inp_w, inp_b, blocks, out_w, out_b: out_b[0] });
        }
        let name = dir
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        Ok(CropModel {
            dir: dir.to_path_buf(),
            name,
            arch,
            members,
            mono,
            quantile,
            wide_guard,
            wide_guard_min_p,
            mu_f32,
            sd_f32,
            nets,
        })
    }

    pub fn distributions(&self, profiles: &[Vec<Vec<f32>>]) -> Vec<Vec<f64>> {
        use rayon::prelude::*;
        let c = self.arch.channels;
        let n_edges = profiles.len();
        let xs: Vec<(usize, Vec<f64>)> = profiles
            .iter()
            .enumerate()
            .map(|(e, prof)| {
                let l = prof[0].len();
                (l, self.standardize(prof, e, l))
            })
            .collect();
        let jobs: Vec<(usize, usize)> = (0..n_edges)
            .flat_map(|e| (0..self.members).map(move |m| (e, m)))
            .collect();
        // each ensemble member is independent; results are collected in job
        // order (edge, member) and averaged in member order below so the sum
        // stays bit-identical to Python's
        let probs: Vec<Vec<f64>> = jobs
            .into_par_iter()
            .map(|(e, m)| {
                let (l, x) = &xs[e];
                let logits = self.forward(&self.nets[m], x, *l, c);
                softmax(&logits)
            })
            .collect();
        let mut out = Vec::with_capacity(n_edges);
        for e in 0..n_edges {
            let l = xs[e].0;
            let mut mean = vec![0.0f64; l];
            for m in 0..self.members {
                let p = &probs[e * self.members + m];
                for t in 0..l {
                    mean[t] += p[t];
                }
            }
            let inv = 1.0 / self.members as f64;
            for v in &mut mean {
                *v *= inv;
            }
            out.push(mean);
        }
        out
    }

    fn standardize(&self, prof: &[Vec<f32>], e: usize, l: usize) -> Vec<f64> {
        let inputs = self.arch.inputs;
        let mut x = vec![0.0f64; inputs * l];
        for row in 0..inputs {
            let (v, is_onehot) = if row < N_PROFILE {
                (0.0, false)
            } else {
                ((row - N_PROFILE == e) as u8 as f32, true)
            };
            let mu = self.mu_f32[row];
            let sd = self.sd_f32[row];
            for t in 0..l {
                let raw = if is_onehot { v } else { prof[row][t] };
                let s = (raw - mu) / sd;
                x[row * l + t] = s as f64;
            }
        }
        x
    }

    fn forward(&self, net: &Member, x: &[f64], l: usize, c: usize) -> Vec<f64> {
        let inputs = self.arch.inputs;
        // h = inp.w @ x + inp.b ; layout (c, l), contiguous along L
        let mut h = vec![0.0f64; c * l];
        for o in 0..c {
            let wr = &net.inp_w[o * inputs..(o + 1) * inputs];
            let hrow = &mut h[o * l..(o + 1) * l];
            hrow.fill(net.inp_b[o]);
            for i in 0..inputs {
                let wv = wr[i];
                if wv == 0.0 {
                    continue;
                }
                let xrow = &x[i * l..(i + 1) * l];
                for (h, &xv) in hrow.iter_mut().zip(xrow.iter()) {
                    *h += wv * xv;
                }
            }
        }
        let g = self.arch.groups;
        let eps = 1e-5f64;
        let mut z = vec![0.0f64; c * l];
        let mut c1 = vec![0.0f64; c * l];
        for blk in &net.blocks {
            group_norm_gelu(&h, &blk.n1g, &blk.n1b, g, c, l, eps, &mut z);
            conv3_into(&z, &blk.c1w, &blk.c1b, blk.dil, c, l, &mut c1);
            group_norm_gelu(&c1, &blk.n2g, &blk.n2b, g, c, l, eps, &mut z);
            // h += c2.w @ z + c2.b
            for o in 0..c {
                let wr = &blk.c2w[o * c..(o + 1) * c];
                let hrow = &mut h[o * l..(o + 1) * l];
                let bv = blk.c2b[o];
                if bv != 0.0 {
                    for t in 0..l {
                        hrow[t] += bv;
                    }
                }
                for i in 0..c {
                    let wv = wr[i];
                    if wv == 0.0 {
                        continue;
                    }
                    let src = &z[i * l..(i + 1) * l];
                    for (h, &sv) in hrow.iter_mut().zip(src.iter()) {
                        *h += wv * sv;
                    }
                }
            }
        }
        // out.w @ h + out.b -> (l,)
        let mut out = vec![net.out_b; l];
        for o in 0..c {
            let wv = net.out_w[o];
            if wv == 0.0 {
                continue;
            }
            let hrow = &h[o * l..(o + 1) * l];
            for (ov, &hv) in out.iter_mut().zip(hrow.iter()) {
                *ov += wv * hv;
            }
        }
        out
    }

    pub fn prepare(&self, lin: &[f32], w: usize, h: usize, dmin: [f32; 3]) -> Result<CropItem> {
        let (profiles, canon) = edge_profiles(lin, w, h, dmin, self.mono);
        let dists = self.distributions(&profiles);
        Ok(CropItem { dists, profiles, canon, dims_hw: (h, w) })
    }

    pub fn decide_roll(&self, items: &[CropItem], quantile: Option<f64>) -> Vec<CropDecision> {
        let q = quantile.unwrap_or(self.quantile);
        let use_wide = self.wide_guard && !self.mono;
        let mut out = decide_roll(items, q, self.wide_guard_min_p, use_wide);
        for d in &mut out {
            if let Some(info) = d.info.as_object_mut() {
                info.insert("model".to_string(), Value::String(self.name.clone()));
            }
        }
        out
    }

    pub fn predict(
        &self,
        lin: &[f32],
        w: usize,
        h: usize,
        dmin: [f32; 3],
        quantile: Option<f64>,
    ) -> Result<([i64; 4], Value)> {
        let item = self.prepare(lin, w, h, dmin)?;
        let mut out = self.decide_roll(std::slice::from_ref(&item), quantile);
        let d = out.pop().unwrap();
        match d.border {
            Some(b) => Ok((b, d.info)),
            None => bail!(
                "{}",
                d.info
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("no NN crop")
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Features
// ---------------------------------------------------------------------------

pub fn canonical(lin: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let short = w.min(h) as f64;
    let s = CANON_SHORT as f64 / short;
    let cw = ((w as f64 * s).round_ties_even() as i64).max(1) as usize;
    let ch = ((h as f64 * s).round_ties_even() as i64).max(1) as usize;
    let out = area_resize(lin, w, h, 3, cw, ch);
    (out, cw, ch)
}

pub struct PixelMaps {
    pub dens: Vec<f32>,
    pub lrel: Vec<f32>,
    pub hue: Vec<f32>,
    pub base_hue: [f32; 3],
}

pub fn pixel_maps(can: &[f32], wc: usize, hc: usize, dmin: [f32; 3]) -> PixelMaps {
    let n = wc * hc;
    let mut dens = vec![0.0f32; n * 3];
    let mut lrel = vec![0.0f32; n];
    let mut hue = vec![0.0f32; n];
    let d0 = dmin[0].max(_THR);
    let d1 = dmin[1].max(_THR);
    let d2 = dmin[2].max(_THR);
    let dm_sum = dmin[0] + dmin[1] + dmin[2];
    let base_hue = [dmin[0] / dm_sum, dmin[1] / dm_sum, dmin[2] / dm_sum];
    let dm_mean = ((dmin[0] as f64 + dmin[1] as f64 + dmin[2] as f64) / 3.0) as f32;
    for i in 0..n {
        let r = can[i * 3].max(_THR);
        let g = can[i * 3 + 1].max(_THR);
        let b = can[i * 3 + 2].max(_THR);
        dens[i * 3] = ((d0 / r) as f64).log10() as f32;
        dens[i * 3 + 1] = ((d1 / g) as f64).log10() as f32;
        dens[i * 3 + 2] = ((d2 / b) as f64).log10() as f32;
        let sum = r + g + b;
        let mean = sum / 3.0f32;
        lrel[i] = ((dm_mean / mean) as f64).log10() as f32;
        let hr = r / sum;
        let hg = g / sum;
        let hb = b / sum;
        hue[i] = (hr - base_hue[0]).abs() + (hg - base_hue[1]).abs() + (hb - base_hue[2]).abs();
    }
    PixelMaps { dens, lrel, hue, base_hue }
}

fn median_f32(vals: &mut [f32]) -> f32 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        ((vals[n / 2 - 1] as f64 + vals[n / 2] as f64) * 0.5) as f32
    }
}

/// Collect the values at the requested sorted, unique order-statistic indices
/// with quickselect (O(n) per partition level, not a full sort).
#[inline]
fn f32_sort_key(v: f32) -> u32 {
    let b = v.to_bits();
    let mask = ((b as i32) >> 31) as u32;
    b ^ (mask | 0x8000_0000)
}

#[inline]
fn sort_key_to_f32(k: u32) -> f32 {
    let b = if k & 0x8000_0000 != 0 { k ^ 0x8000_0000 } else { !k };
    f32::from_bits(b)
}

/// Order-statistic selection over u32 sort keys (ascending).  Integer
/// comparisons and select_nth_unstable are much faster than f32 total_cmp
/// over the same slice; the mapping is order-preserving for every f32 bit
/// pattern (including total_cmp's NaN ordering).
fn nth_values(vals: &mut [u32], base: usize, idxs: &[usize], out: &mut [(usize, u32); 6]) {
    if idxs.is_empty() {
        return;
    }
    let piv_idx = idxs[idxs.len() / 2];
    let piv_pos = piv_idx - base;
    vals.select_nth_unstable(piv_pos);
    let piv_val = vals[piv_pos];
    let mut left = [0usize; 6];
    let mut nl = 0usize;
    let mut right = [0usize; 6];
    let mut nr = 0usize;
    for &i in idxs {
        if i == piv_idx {
            for slot in out.iter_mut() {
                if slot.0 == usize::MAX {
                    *slot = (i, piv_val);
                    break;
                }
            }
        } else if i < piv_idx {
            left[nl] = i;
            nl += 1;
        } else {
            right[nr] = i;
            nr += 1;
        }
    }
    let (lslice, rslice) = vals.split_at_mut(piv_pos);
    nth_values(lslice, base, &left[..nl], out);
    nth_values(&mut rslice[1..], piv_idx + 1, &right[..nr], out);
}

/// Linear-interpolated percentiles at LREL_Q (10, 50, 90) on an UNSORTED
/// slice, using one shared quickselect tree over the six needed order stats.
fn lrel_percentiles(vals: &[f32], keys: &mut Vec<u32>) -> [f64; 3] {
    let n = vals.len();
    if keys.len() < n {
        keys.resize(n, 0);
    }
    for (k, &v) in keys[..n].iter_mut().zip(vals.iter()) {
        *k = f32_sort_key(v);
    }
    let keys = &mut keys[..n];
    if n == 0 {
        return [0.0; 3];
    }
    if n == 1 {
        let v = vals[0] as f64;
        return [v; 3];
    }
    let mut specs = [(0usize, 0usize, 0.0f64); 3];
    let mut wanted = [0usize; 6];
    let mut nw = 0usize;
    for (qi, &q) in LREL_Q.iter().enumerate() {
        let rank = q / 100.0 * (n - 1) as f64;
        let lo = rank.floor() as usize;
        let hi = rank.ceil() as usize;
        specs[qi] = (lo, hi, rank - lo as f64);
        for idx in [lo, hi] {
            if !wanted[..nw].contains(&idx) {
                wanted[nw] = idx;
                nw += 1;
            }
        }
    }
    let ws = &mut wanted[..nw];
    ws.sort_unstable();
    let mut got = [(usize::MAX, 0u32); 6];
    nth_values(keys, 0, ws, &mut got);
    let find = |i: usize| -> f64 {
        got.iter()
            .find(|(k, _)| *k == i)
            .map(|(_, v)| sort_key_to_f32(*v) as f64)
            .unwrap_or(0.0)
    };
    let mut out = [0.0f64; 3];
    for qi in 0..3 {
        let (lo, hi, frac) = specs[qi];
        let a = find(lo);
        out[qi] = if lo == hi {
            a
        } else {
            let b = find(hi);
            a + (b - a) * frac
        };
    }
    out
}

/// Statistics of each scan line (axis along the line) -> N_LINE x depth.
fn line_feats(
    dens: &[f32],
    lrel: &[f32],
    hue: &[f32],
    depth: usize,
    line_len: usize,
    p0: usize,
    p1: usize,
) -> Vec<Vec<f32>> {
    let n = p1 - p0;
    let nf = n as f64;
    let dmax_t: [f32; 13] = DMAX_T.map(|t| t as f32);
    let dminp_t: [f32; 3] = DMINP_T.map(|t| t as f32);
    let lrel_t: [f32; 5] = LREL_T.map(|t| t as f32);
    let hue_t: [f32; 6] = HUE_T.map(|t| t as f32);
    let mut out = vec![vec![0.0f32; depth]; N_LINE];
    let mut vals = Vec::with_capacity(n);
    let mut keys: Vec<u32> = Vec::with_capacity(n);
    let mut f = vec![0.0f64; N_LINE];
    let mut hist_dmax = [0u32; 14];
    let mut hist_dminp = [0u32; 4];
    let mut hist_lrel = [0u32; 6];
    let mut hist_hue = [0u32; 7];
    for d in 0..depth {
        let base = d * line_len;
        f.fill(0.0);
        hist_dmax.fill(0);
        hist_dminp.fill(0);
        hist_lrel.fill(0);
        hist_hue.fill(0);
        let mut lsum = 0.0f64;
        let mut dr_mean = 0.0f64;
        let mut dg_mean = 0.0f64;
        let mut db_mean = 0.0f64;
        vals.clear();
        for p in p0..p1 {
            let idx = base + p;
            let dr = dens[idx * 3];
            let dg = dens[idx * 3 + 1];
            let db = dens[idx * 3 + 2];
            let dmax = dr.max(dg).max(db);
            let dminp = dr.min(dg).min(db);
            let lv = lrel[idx];
            let hv = hue[idx];
            // branchless interval index: count how many thresholds are <= the
            // value, then one histogram bump
            let mut c = 0usize;
            for &t in &dmax_t {
                c += (dmax >= t) as usize;
            }
            hist_dmax[c] += 1;
            let mut c = 0usize;
            for &t in &dminp_t {
                c += (dminp >= t) as usize;
            }
            hist_dminp[c] += 1;
            let mut c = 0usize;
            for &t in &lrel_t {
                c += (lv > t) as usize;
            }
            hist_lrel[c] += 1;
            let mut c = 0usize;
            for &t in &hue_t {
                c += (hv >= t) as usize;
            }
            hist_hue[c] += 1;
            if hv < 0.03f32 && dmax < 0.35f32 && lv < 1.2f32 {
                f[27] += 1.0;
            }
            dr_mean += dr as f64;
            dg_mean += dg as f64;
            db_mean += db as f64;
            lsum += lv as f64;
            vals.push(lv);
        }
        let mut cum = 0u32;
        for k in 0..13 {
            cum += hist_dmax[k];
            f[k] = cum as f64;
        }
        cum = 0;
        for k in 0..3 {
            cum += hist_dminp[k];
            f[13 + k] = cum as f64;
        }
        let mut suf = 0u32;
        for k in (0..5).rev() {
            suf += hist_lrel[k + 1];
            f[16 + k] = suf as f64;
        }
        cum = 0;
        for k in 0..6 {
            cum += hist_hue[k];
            f[21 + k] = cum as f64;
        }
        for k in 0..28 {
            f[k] /= nf;
        }
        let lmean = lsum / nf;
        let mut var = 0.0f64;
        for &v in &vals {
            let dv = v as f64 - lmean;
            var += dv * dv;
        }
        let lstd = (var / nf).sqrt();
        f[28] = dr_mean / nf;
        f[29] = dg_mean / nf;
        f[30] = db_mean / nf;
        f[31] = lmean;
        f[32] = lstd;
        let ps = lrel_percentiles(&vals, &mut keys);
        f[33] = ps[0];
        f[34] = ps[1];
        f[35] = ps[2];
        for k in 0..N_LINE {
            out[k][d] = f[k] as f32;
        }
    }
    out
}

pub fn edge_depths(hc: usize, wc: usize) -> [usize; 4] {
    let dl = MAX_BINS.min((wc as f64 * DEPTH_FRAC) as usize);
    let dt = MAX_BINS.min((hc as f64 * DEPTH_FRAC) as usize);
    [dl, dt, dl, dt]
}

pub static CROP_PROF_NS: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

#[inline]
fn crop_prof_add(slot: usize, t: std::time::Instant) {
    CROP_PROF_NS[slot].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

pub fn edge_profiles(
    lin: &[f32],
    w: usize,
    h: usize,
    dmin: [f32; 3],
    mono: bool,
) -> (Vec<Vec<Vec<f32>>>, (usize, usize)) {
    let t_canon = std::time::Instant::now();
    let (mut can, wc, hc) = canonical(lin, w, h);
    crop_prof_add(0, t_canon);
    let dmin_used = if mono {
        let mut grey = vec![0.0f32; wc * hc];
        for i in 0..wc * hc {
            let r = can[i * 3];
            let g = can[i * 3 + 1];
            let b = can[i * 3 + 2];
            let m = (r + g + b) / 3.0f32;
            grey[i] = m;
            can[i * 3] = m;
            can[i * 3 + 1] = m;
            can[i * 3 + 2] = m;
        }
        let _ = grey;
        let mean = ((dmin[0] as f64 + dmin[1] as f64 + dmin[2] as f64) / 3.0) as f32;
        [mean, mean, mean]
    } else {
        dmin
    };
    let _ = &mut can;
    let t_pm = std::time::Instant::now();
    let pm = pixel_maps(&can, wc, hc, dmin_used);
    crop_prof_add(1, t_pm);

    // col_ref / row_ref: median of the central half of the mean lrel profiles
    let t_ref = std::time::Instant::now();
    let c0 = wc / 4;
    let c1 = 3 * wc / 4;
    let mut col_means = Vec::with_capacity(c1 - c0);
    for x in c0..c1 {
        let mut s = 0.0f64;
        for y in 0..hc {
            s += pm.lrel[y * wc + x] as f64;
        }
        col_means.push((s / hc as f64) as f32);
    }
    let col_ref = median_f32(&mut col_means);
    let r0 = hc / 4;
    let r1 = 3 * hc / 4;
    let mut row_means = Vec::with_capacity(r1 - r0);
    for y in r0..r1 {
        let mut s = 0.0f64;
        for x in 0..wc {
            s += pm.lrel[y * wc + x] as f64;
        }
        row_means.push((s / wc as f64) as f32);
    }
    let row_ref = median_f32(&mut row_means);
    crop_prof_add(2, t_ref);

    let t_edges = std::time::Instant::now();
    let depths = edge_depths(hc, wc);
    let mut profiles = Vec::with_capacity(N_EDGES);
    for e in 0..N_EDGES {
        let depth = depths[e];
        let line_len = if e == 0 || e == 2 { hc } else { wc };
        let mut dens_s = vec![0.0f32; depth * line_len * 3];
        let mut lrel_s = vec![0.0f32; depth * line_len];
        let mut hue_s = vec![0.0f32; depth * line_len];
        let mut cs = vec![[0.0f64; 3]; depth];
        let mut acc = [0.0f64; 3];
        for d in 0..depth {
            let dst_base = d * line_len;
            if e == 1 || e == 3 {
                let y = if e == 1 { d } else { hc - 1 - d };
                let s0 = y * wc;
                dens_s[dst_base * 3..(dst_base + wc) * 3]
                    .copy_from_slice(&pm.dens[s0 * 3..(s0 + wc) * 3]);
                lrel_s[dst_base..dst_base + wc].copy_from_slice(&pm.lrel[s0..s0 + wc]);
                hue_s[dst_base..dst_base + wc].copy_from_slice(&pm.hue[s0..s0 + wc]);
                for p in 0..line_len {
                    let si = (s0 + p) * 3;
                    acc[0] += can[si] as f64;
                    acc[1] += can[si + 1] as f64;
                    acc[2] += can[si + 2] as f64;
                }
                cs[d] = acc;
            } else {
                // Column edges: fill the whole (depth x line_len) transposed
                // buffers with cache-blocked 16x16 transposes instead of a
                // column-strided per-depth loop.
            }
        }
        if e == 0 || e == 2 {
            // transposed copies for the left/right column edges
            const T: usize = 16;
            let mut td = [0.0f32; T * T * 3];
            let mut tc = [0.0f32; T * T * 3];
            let mut tl = [0.0f32; T * T];
            let mut th = [0.0f32; T * T];
            let mut can_s = vec![0.0f32; depth * line_len * 3];
            for d0 in (0..depth).step_by(T) {
                let d1 = (d0 + T).min(depth);
                for p0 in (0..line_len).step_by(T) {
                    let p1 = (p0 + T).min(line_len);
                    for (pl, p) in (p0..p1).enumerate() {
                        let row = p * wc;
                        for (dl, d) in (d0..d1).enumerate() {
                            let x = if e == 0 { d } else { wc - 1 - d };
                            let src = row + x;
                            let ti = pl * T + dl;
                            td[ti * 3] = pm.dens[src * 3];
                            td[ti * 3 + 1] = pm.dens[src * 3 + 1];
                            td[ti * 3 + 2] = pm.dens[src * 3 + 2];
                            tc[ti * 3] = can[src * 3];
                            tc[ti * 3 + 1] = can[src * 3 + 1];
                            tc[ti * 3 + 2] = can[src * 3 + 2];
                            tl[ti] = pm.lrel[src];
                            th[ti] = pm.hue[src];
                        }
                    }
                    for (dl, d) in (d0..d1).enumerate() {
                        let dst_base = d * line_len;
                        for (pl, p) in (p0..p1).enumerate() {
                            let ti = pl * T + dl;
                            let dst = dst_base + p;
                            dens_s[dst * 3] = td[ti * 3];
                            dens_s[dst * 3 + 1] = td[ti * 3 + 1];
                            dens_s[dst * 3 + 2] = td[ti * 3 + 2];
                            can_s[dst * 3] = tc[ti * 3];
                            can_s[dst * 3 + 1] = tc[ti * 3 + 1];
                            can_s[dst * 3 + 2] = tc[ti * 3 + 2];
                            lrel_s[dst] = tl[ti];
                            hue_s[dst] = th[ti];
                        }
                    }
                }
            }
            // cumulative channel sums in depth order (same order as before)
            let mut acc = [0.0f64; 3];
            for d in 0..depth {
                let s0 = d * line_len;
                for p in 0..line_len {
                    let si = (s0 + p) * 3;
                    acc[0] += can_s[si] as f64;
                    acc[1] += can_s[si + 1] as f64;
                    acc[2] += can_s[si + 2] as f64;
                }
                cs[d] = acc;
            }
        }
        let a = line_len / 4;
        let b = 3 * line_len / 4;
        let full = line_feats(&dens_s, &lrel_s, &hue_s, depth, line_len, 0, line_len);
        let cen = line_feats(&dens_s, &lrel_s, &hue_s, depth, line_len, a, b);
        let refv = if e == 0 || e == 2 { col_ref } else { row_ref };
        // shadow = full[I_LREL_MEAN] - ref
        let shadow: Vec<f32> = (0..depth).map(|d| full[I_LREL_MEAN][d] - refv).collect();
        let mut band_hue = vec![0.0f32; depth];
        for d in 0..depth {
            let tot = (cs[d][0] + cs[d][1] + cs[d][2]).max(_THR as f64);
            let hue_d = (cs[d][0] / tot - pm.base_hue[0] as f64).abs()
                + (cs[d][1] / tot - pm.base_hue[1] as f64).abs()
                + (cs[d][2] / tot - pm.base_hue[2] as f64).abs();
            band_hue[d] = hue_d as f32;
        }
        // cum: cumsum along depth of 3 full rows / idx (float32)
        let mut cum = vec![[0.0f32; 3]; depth];
        let mut acc32 = [0.0f32; 3];
        for d in 0..depth {
            let denom = (d + 1) as f32;
            for k in 0..3 {
                acc32[k] += full[I_CUM[k]][d];
                cum[d][k] = acc32[k] / denom;
            }
        }
        let mut prof = vec![vec![0.0f32; depth]; N_PROFILE];
        for k in 0..N_LINE {
            prof[k].copy_from_slice(&full[k]);
            prof[N_LINE + k].copy_from_slice(&cen[k]);
        }
        prof[I_SHADOW].copy_from_slice(&shadow);
        prof[I_BAND_HUE].copy_from_slice(&band_hue);
        for (k, &_row) in I_CUM.iter().enumerate() {
            for d in 0..depth {
                prof[N_LINE * 2 + 2 + k][d] = cum[d][k];
            }
        }
        for d in 0..depth {
            let idx = (d + 1) as f32;
            prof[N_PROFILE - 2][d] = idx / CANON_SHORT as f32;
            prof[N_PROFILE - 1][d] = ((1.0 + idx as f64).ln() / 7.0) as f32;
        }
        profiles.push(prof);
    }
    crop_prof_add(3, t_edges);
    (profiles, (hc, wc))
}

// ---------------------------------------------------------------------------
// Network primitives
// ---------------------------------------------------------------------------

/// Fast exp (range reduction by ln2 + degree-12 Taylor); relative error
/// < 1e-14 for the range used by the GELU erf approximation.
#[inline]
fn fast_exp(x: f64) -> f64 {
    if x < -745.0 {
        return 0.0;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    const LN2: f64 = std::f64::consts::LN_2;
    const INV_LN2: f64 = 1.4426950408889634;
    let k = (x * INV_LN2).round_ties_even();
    let r = x - k * LN2;
    let mut p = 1.0 / 479001600.0;
    p = 1.0 / 39916800.0 + r * p;
    p = 1.0 / 3628800.0 + r * p;
    p = 1.0 / 362880.0 + r * p;
    p = 1.0 / 40320.0 + r * p;
    p = 1.0 / 5040.0 + r * p;
    p = 1.0 / 720.0 + r * p;
    p = 1.0 / 120.0 + r * p;
    p = 1.0 / 24.0 + r * p;
    p = 1.0 / 6.0 + r * p;
    p = 0.5 + r * p;
    p = 1.0 + r * p;
    p = 1.0 + r * p;
    let bits = ((k as i64 + 1023) << 52) as u64;
    p * f64::from_bits(bits)
}

/// Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7) - fast enough for GELU.
fn erf(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * fast_exp(-ax * ax))
}

const ERF_TABLE_N: usize = 16384;
const ERF_TABLE_MAX: f64 = 8.0;
static ERF_TABLE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();

fn erf_table() -> &'static [f64] {
    ERF_TABLE.get_or_init(|| {
        let inv_sqrt2 = 1.0 / 2.0f64.sqrt();
        let scale = ERF_TABLE_N as f64 / ERF_TABLE_MAX;
        let mut t = vec![0.0f64; ERF_TABLE_N + 1];
        for i in 0..=ERF_TABLE_N {
            let ax = i as f64 / scale;
            t[i] = erf(ax * inv_sqrt2);
        }
        t
    })
}

#[inline]
fn gelu_scalar(z: f64, _inv_sqrt2: f64) -> f64 {
    let ax = z.abs();
    if ax >= ERF_TABLE_MAX {
        return if z > 0.0 { z } else { 0.0 };
    }
    let table = erf_table();
    let u = ax * (ERF_TABLE_N as f64 / ERF_TABLE_MAX);
    let i = u as usize;
    let f = u - i as f64;
    let e = table[i] + f * (table[i + 1] - table[i]);
    let es = if z < 0.0 { -e } else { e };
    0.5 * z * (1.0 + es)
}

fn conv3_into(z: &[f64], w: &[f64], b: &[f64], d: usize, c: usize, l: usize, out: &mut [f64]) {
    for o in 0..c {
        let outrow = &mut out[o * l..(o + 1) * l];
        outrow.fill(b[o]);
        for i in 0..c {
            let base = (o * c + i) * 3;
            let zrow = &z[i * l..(i + 1) * l];
            let w0 = w[base];
            let w1 = w[base + 1];
            let w2 = w[base + 2];
            if d >= l {
                for (o, &zv) in outrow.iter_mut().zip(zrow.iter()) {
                    *o += w1 * zv;
                }
                continue;
            }
            for t in 0..d {
                let t1 = t + d;
                outrow[t] += w1 * zrow[t] + if t1 < l { w2 * zrow[t1] } else { 0.0 };
            }
            let hi = l - d;
            if hi > d {
                let len = hi - d;
                let (op, zp, zc, zn) = (
                    &mut outrow[d..hi],
                    &zrow[0..len],
                    &zrow[d..hi],
                    &zrow[2 * d..hi + d],
                );
                for (((o, &a), &b), &c) in op.iter_mut().zip(zp.iter()).zip(zc.iter()).zip(zn.iter()) {
                    *o += w0 * a + w1 * b + w2 * c;
                }
            }
            let lo = hi.max(d);
            if lo < l {
                let (op, zp, zc) = (&mut outrow[lo..l], &zrow[lo - d..l - d], &zrow[lo..l]);
                for ((o, &a), &b) in op.iter_mut().zip(zp.iter()).zip(zc.iter()) {
                    *o += w0 * a + w1 * b;
                }
            }
        }
    }
}

/// GroupNorm followed by GELU in one pass (same operation order as the
/// separate passes, fewer allocations/passes over the activation buffer).
fn group_norm_gelu(
    h: &[f64],
    gamma: &[f64],
    beta: &[f64],
    groups: usize,
    c: usize,
    l: usize,
    eps: f64,
    out: &mut [f64],
) {
    let cpg = c / groups;
    let glen = cpg * l;
    let inv_sqrt2 = 1.0 / 2.0f64.sqrt();
    for g in 0..groups {
        let start = g * cpg;
        let mut mean = 0.0f64;
        for ch in start..start + cpg {
            let row = &h[ch * l..(ch + 1) * l];
            for &v in row {
                mean += v;
            }
        }
        mean /= glen as f64;
        let mut var = 0.0f64;
        for ch in start..start + cpg {
            let row = &h[ch * l..(ch + 1) * l];
            for &v in row {
                let d = v - mean;
                var += d * d;
            }
        }
        var /= glen as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for ch in start..start + cpg {
            let ga = gamma[ch];
            let be = beta[ch];
            for t in 0..l {
                let v = h[ch * l + t];
                let z = (v - mean) * inv * ga + be;
                out[ch * l + t] = gelu_scalar(z, inv_sqrt2);
            }
        }
    }
}

fn softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|&v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.into_iter().map(|v| v / s).collect()
}

// ---------------------------------------------------------------------------
// Decision
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct CropItem {
    pub dists: Vec<Vec<f64>>,
    pub profiles: Vec<Vec<Vec<f32>>>,
    pub canon: (usize, usize),
    pub dims_hw: (usize, usize),
}

#[derive(Clone, Debug)]
pub struct CropDecision {
    pub border: Option<[i64; 4]>,
    pub info: Value,
}

pub fn quantile_bin(p: &[f64], q: f64) -> f64 {
    let mut c = Vec::with_capacity(p.len());
    let mut acc = 0.0f64;
    for &v in p {
        acc += v;
        c.push(acc);
    }
    let mut i = c.partition_point(|&x| x < q);
    if i >= p.len() {
        i = p.len() - 1;
    }
    let lo = if i > 0 { c[i - 1] } else { 0.0 };
    let frac = (q - lo) / (c[i] - lo).max(1e-12);
    (i as f64 - 0.5 + frac).clamp(0.0, p.len() as f64)
}

pub fn wide_rebate(profile: &[Vec<f32>], dim_c: usize) -> Option<f64> {
    let rebate = &profile[I_REBATE];
    let hold = &profile[I_LREL12];
    let band = &profile[I_BAND_HUE];
    let n = rebate.len();
    let mut i = 0usize;
    while i < n && hold[i] >= 0.5f32 {
        i += 1;
    }
    let mut k = i;
    let pen = WIDE_PENUMBRA_FRAC * dim_c as f64;
    while k < n && rebate[k] < WIDE_LINE_FRAC && (k - i) as f64 <= pen {
        k += 1;
    }
    if k >= n || rebate[k] < WIDE_LINE_FRAC {
        return None;
    }
    let mut j = k;
    while j < n && rebate[j] >= WIDE_LINE_FRAC {
        j += 1;
    }
    if j >= n {
        return None;
    }
    let d = j as f64 / dim_c as f64 + WIDE_PAD_FRAC;
    if !(d > WIDE_MIN_FRAC && d < WIDE_MAX_FRAC) || band[j - 1] > WIDE_BAND_HUE_TOL {
        return None;
    }
    Some(d)
}

fn numpy_median(vals: &mut [f64]) -> Option<f64> {
    let n = vals.len();
    if n == 0 {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    if n % 2 == 1 {
        Some(vals[n / 2])
    } else {
        Some((vals[n / 2 - 1] + vals[n / 2]) * 0.5)
    }
}

fn round5(v: f64) -> f64 {
    format!("{:.5}", v).parse::<f64>().unwrap_or(v)
}

fn fmt_border(b: &[i64; 4]) -> String {
    format!("[{}, {}, {}, {}]", b[0], b[1], b[2], b[3])
}

pub fn decide_roll(
    items: &[CropItem],
    quantile: f64,
    wide_min_p: f64,
    use_wide: bool,
) -> Vec<CropDecision> {
    let q = quantile;
    struct Row {
        fracs: [f64; 4],
        spread: [f64; 4],
        source: [String; 4],
        wide: [bool; 4],
    }
    let mut rows: Vec<Row> = Vec::with_capacity(items.len());
    for it in items {
        let (hc, wc) = it.canon;
        let dims_c = [wc, hc, wc, hc];
        let mut fr = [0.0f64; 4];
        let mut spread = [0.0f64; 4];
        let mut src: [String; 4] = std::array::from_fn(|_| "nn".to_string());
        let mut wide = [false; 4];
        for e in 0..4 {
            let p = &it.dists[e];
            let dim = dims_c[e];
            let sf = dim as f64;
            let mut frac = quantile_bin(p, q) / sf;
            spread[e] = quantile_bin(p, 0.9) / sf - quantile_bin(p, 0.1) / sf;
            let mut w0 = false;
            let mut source = "nn".to_string();
            if use_wide {
                if let Some(d) = wide_rebate(&it.profiles[e], dim) {
                    if d > frac {
                        let start = (((d - WIDE_PAD_FRAC - WIDE_SUPPORT_TOL) * sf).trunc() as i64)
                            .max(0) as usize;
                        let support: f64 = if start < p.len() {
                            p[start..].iter().sum()
                        } else {
                            0.0
                        };
                        if support >= wide_min_p {
                            frac = d;
                            source = "wide rebate".to_string();
                            w0 = true;
                        } else {
                            source = format!(
                                "nn (wide rebate {:.3} unsupported, p={:.4})",
                                d, support
                            );
                        }
                    } else if frac <= d + DEEP_TRIM_GUARD {
                        source = "nn (wide rebate)".to_string();
                        w0 = true;
                    }
                }
            }
            fr[e] = frac;
            src[e] = source;
            wide[e] = w0;
        }
        rows.push(Row { fracs: fr, spread, source: src, wide });
    }
    // roll median per edge (wide-rebate edges left out)
    let mut med: [Option<f64>; 4] = [None; 4];
    for e in 0..4 {
        let mut vals: Vec<f64> = rows.iter().filter(|r| !r.wide[e]).map(|r| r.fracs[e]).collect();
        med[e] = numpy_median(&mut vals);
    }
    let mut out = Vec::with_capacity(items.len());
    for (it, r) in items.iter().zip(rows.iter_mut()) {
        let (h, w) = it.dims_hw;
        let dims = [w, h, w, h];
        for e in 0..4 {
            if let Some(m) = med[e] {
                if !r.wide[e] && r.fracs[e] > m + DEEP_TRIM_GUARD {
                    r.source[e] = format!(
                        "guard: roll median (NN cut {:.3} deeper)",
                        r.fracs[e] - m
                    );
                    r.fracs[e] = m;
                }
            }
        }
        let mut border = [0i64; 4];
        for e in 0..4 {
            border[e] = (r.fracs[e] * dims[e] as f64).round_ties_even() as i64;
        }
        let mut info = json!({
            "quantile": q,
            "margins": [round5(r.fracs[0]), round5(r.fracs[1]), round5(r.fracs[2]), round5(r.fracs[3])],
            "spread_p10_p90": [round5(r.spread[0]), round5(r.spread[1]), round5(r.spread[2]), round5(r.spread[3])],
            "source": r.source.clone(),
        });
        if (border[0] + border[2]) as f64 > 0.8 * w as f64 || (border[1] + border[3]) as f64 > 0.8 * h as f64 {
            let mb = if med.iter().all(|m| m.is_some()) {
                let mut b = [0i64; 4];
                for e in 0..4 {
                    b[e] = (med[e].unwrap() * dims[e] as f64).round_ties_even() as i64;
                }
                Some(b)
            } else {
                None
            };
            let bad_mb = match &mb {
                None => true,
                Some(b) => {
                    (b[0] + b[2]) as f64 > 0.8 * w as f64 || (b[1] + b[3]) as f64 > 0.8 * h as f64
                }
            };
            if bad_mb {
                info["error"] = Value::String(format!(
                    "degenerate NN crop {} (no roll median to use)",
                    fmt_border(&border)
                ));
                out.push(CropDecision { border: None, info });
                continue;
            }
            info["fallback"] = Value::String(format!(
                "degenerate NN crop {}; the roll's median crop",
                fmt_border(&border)
            ));
            border = mb.unwrap();
        }
        out.push(CropDecision { border: Some(border), info });
    }
    out
}

// ---------------------------------------------------------------------------
// Model resolution + cache
// ---------------------------------------------------------------------------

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
    let rel = format!("auto_negadoctor/presets/stages/crop/{}", name_or_path);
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
        let cand = root.join(&rel);
        if has_model(&cand) {
            return Some(cand);
        }
        if !Path::new(name_or_path).is_absolute() {
            let calib = root.join(format!(
                "auto_negadoctor/tests/calibrations/{}/model",
                name_or_path
            ));
            if has_model(&calib) {
                return Some(calib);
            }
        }
    }
    None
}

static CROP_MODEL_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<CropModel>>>> = OnceLock::new();

pub fn get_model(name_or_path: &str, session_dir: Option<&Path>) -> Result<Arc<CropModel>> {
    let dir = resolve_model_dir(name_or_path, session_dir)
        .ok_or_else(|| anyhow!("no NN crop model at {:?}", name_or_path))?;
    let key = dir.canonicalize().unwrap_or_else(|_| dir.clone());
    let cache = CROP_MODEL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = cache.lock() {
        if let Some(m) = map.get(&key) {
            return Ok(m.clone());
        }
    }
    let model = Arc::new(CropModel::load(&dir)?);
    if let Ok(mut map) = cache.lock() {
        map.insert(key, model.clone());
    }
    Ok(model)
}
