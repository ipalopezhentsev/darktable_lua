//! Minimal ONNX runtime for the frozen MobileNet-v3 orientation backbone.
//!
//! The repo's backbone ONNX file contains only a small, fixed op set:
//! `Conv`, `HardSwish`, `Relu`, `Add`, `GlobalAveragePool`, `HardSigmoid`,
//! `Mul`; float32 initializers carry raw little-endian data.  This module
//! parses the protobuf wire format by hand (no external crate) and runs the
//! graph in NCHW layout.

use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        Self { shape, data }
    }
}

#[derive(Clone, Debug)]
enum AttrVal {
    F32(f32),
    I64(i64),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
}

#[derive(Clone, Debug)]
struct OnnxNode {
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: HashMap<String, AttrVal>,
}

impl OnnxNode {
    fn attr_i(&self, name: &str, default: i64) -> i64 {
        match self.attrs.get(name) {
            Some(AttrVal::I64(v)) => *v,
            Some(AttrVal::Ints(v)) => v.first().copied().unwrap_or(default),
            _ => default,
        }
    }
    fn attr_ints(&self, name: &str, default: &[i64]) -> Vec<i64> {
        match self.attrs.get(name) {
            Some(AttrVal::Ints(v)) => v.clone(),
            Some(AttrVal::I64(v)) => vec![*v],
            _ => default.to_vec(),
        }
    }
    fn attr_f(&self, name: &str, default: f32) -> f32 {
        match self.attrs.get(name) {
            Some(AttrVal::F32(v)) => *v,
            Some(AttrVal::Floats(v)) => v.first().copied().unwrap_or(default),
            _ => default,
        }
    }
}

pub struct OnnxNet {
    nodes: Vec<OnnxNode>,
    initializers: HashMap<String, Tensor>,
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64> {
    let mut r = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        if *pos >= data.len() {
            bail!("protobuf varint truncated");
        }
        let b = data[*pos];
        *pos += 1;
        r |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(r);
        }
        shift += 7;
    }
    bail!("protobuf varint too long")
}

struct Field<'a> {
    num: u32,
    wire: u8,
    bytes: &'a [u8],
    varint: u64,
    fixed32: [u8; 4],
}

fn fields(data: &[u8]) -> Result<Vec<Field<'_>>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        let tag = read_varint(data, &mut pos)?;
        let num = (tag >> 3) as u32;
        let wire = (tag & 7) as u8;
        let mut f = Field {
            num,
            wire,
            bytes: &[],
            varint: 0,
            fixed32: [0; 4],
        };
        match wire {
            0 => {
                f.varint = read_varint(data, &mut pos)?;
            }
            1 => {
                if pos + 8 > data.len() {
                    bail!("protobuf fixed64 truncated");
                }
                pos += 8;
            }
            2 => {
                let len = read_varint(data, &mut pos)? as usize;
                if pos + len > data.len() {
                    bail!("protobuf length-delimited field truncated");
                }
                f.bytes = &data[pos..pos + len];
                pos += len;
            }
            5 => {
                if pos + 4 > data.len() {
                    bail!("protobuf fixed32 truncated");
                }
                f.fixed32.copy_from_slice(&data[pos..pos + 4]);
                pos += 4;
            }
            other => bail!("protobuf wire type {other} unsupported"),
        }
        out.push(f);
    }
    Ok(out)
}

fn f32_from_le(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn parse_tensor(data: &[u8]) -> Result<(String, Tensor)> {
    let fs = fields(data)?;
    let mut dims: Vec<usize> = Vec::new();
    let mut dtype = 0i64;
    let mut name = String::new();
    let mut raw: &[u8] = &[];
    let mut float_data: Vec<f32> = Vec::new();
    for f in &fs {
        match f.num {
            1 => match f.wire {
                0 => dims.push(f.varint as usize),
                2 => {
                    let mut p = 0usize;
                    while p < f.bytes.len() {
                        let v = read_varint(f.bytes, &mut p)?;
                        dims.push(v as usize);
                    }
                }
                _ => {}
            },
            2 => dtype = f.varint as i64,
            4 => {
                if f.wire == 5 {
                    float_data.push(f32_from_le(&f.fixed32));
                } else if f.wire == 2 {
                    for c in f.bytes.chunks_exact(4) {
                        float_data.push(f32_from_le(c));
                    }
                }
            }
            8 => name = String::from_utf8_lossy(f.bytes).to_string(),
            9 => raw = f.bytes,
            _ => {}
        }
    }
    if dtype != 1 {
        bail!("ONNX initializer {name}: only float32 tensors supported (dtype {dtype})");
    }
    let count: usize = dims.iter().product::<usize>().max(1);
    let mut vals = Vec::with_capacity(count);
    if !raw.is_empty() {
        if raw.len() < count * 4 {
            bail!("ONNX initializer {name}: raw data too short");
        }
        for i in 0..count {
            vals.push(f32_from_le(&raw[i * 4..i * 4 + 4]));
        }
    } else if float_data.len() == count {
        vals = float_data;
    } else {
        bail!(
            "ONNX initializer {name}: no data (shape {:?}, float_data {})",
            dims,
            float_data.len()
        );
    }
    Ok((name, Tensor::new(dims, vals)))
}

fn parse_node(data: &[u8]) -> Result<OnnxNode> {
    let fs = fields(data)?;
    let mut op = String::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut attrs = HashMap::new();
    for f in &fs {
        match f.num {
            1 => inputs.push(String::from_utf8_lossy(f.bytes).to_string()),
            2 => outputs.push(String::from_utf8_lossy(f.bytes).to_string()),
            4 => op = String::from_utf8_lossy(f.bytes).to_string(),
            5 => {
                let afs = fields(f.bytes)?;
                let mut name = String::new();
                let mut kind = 0i64;
                let mut fv: Option<f32> = None;
                let mut iv: Option<i64> = None;
                let mut ints = Vec::new();
                let mut floats = Vec::new();
                for a in &afs {
                    match a.num {
                        1 => name = String::from_utf8_lossy(a.bytes).to_string(),
                        2 => {
                            if a.wire == 5 {
                                fv = Some(f32_from_le(&a.fixed32));
                            }
                        }
                        3 => iv = Some(a.varint as i64),
                        7 => {
                            if a.wire == 5 {
                                floats.push(f32_from_le(&a.fixed32));
                            }
                        }
                        8 => ints.push(a.varint as i64),
                        20 => kind = a.varint as i64,
                        _ => {}
                    }
                }
                let val = match kind {
                    1 => AttrVal::F32(fv.unwrap_or(0.0)),
                    2 => AttrVal::I64(iv.unwrap_or(0)),
                    6 => AttrVal::Floats(floats),
                    7 => AttrVal::Ints(ints),
                    _ => {
                        // Fall back on whichever field was populated.
                        if let Some(v) = iv {
                            AttrVal::I64(v)
                        } else if let Some(v) = fv {
                            AttrVal::F32(v)
                        } else if !ints.is_empty() {
                            AttrVal::Ints(ints)
                        } else {
                            AttrVal::Floats(floats)
                        }
                    }
                };
                if !name.is_empty() {
                    attrs.insert(name, val);
                }
            }
            _ => {}
        }
    }
    Ok(OnnxNode { op, inputs, outputs, attrs })
}

fn broadcast_bin(a: &Tensor, b: &Tensor, add: bool) -> Result<Tensor> {
    let nd = a.shape.len().max(b.shape.len());
    let mut out_shape = vec![0usize; nd];
    for k in 0..nd {
        let da = if k < nd - a.shape.len() { 1 } else { a.shape[k - (nd - a.shape.len())] };
        let db = if k < nd - b.shape.len() { 1 } else { b.shape[k - (nd - b.shape.len())] };
        if da != db && da != 1 && db != 1 {
            bail!("broadcast: shapes {:?} vs {:?}", a.shape, b.shape);
        }
        out_shape[k] = da.max(db);
    }
    let total: usize = out_shape.iter().product();
    let mut out = Vec::with_capacity(total);
    let stride_of = |shape: &[usize]| -> Vec<usize> {
        let mut st = vec![1usize; nd];
        let off = nd - shape.len();
        let mut acc = 1usize;
        for k in (0..shape.len()).rev() {
            st[off + k] = acc;
            acc *= shape[k];
        }
        for k in 0..off {
            st[k] = 0;
        }
        st
    };
    let sa = stride_of(&a.shape);
    let sb = stride_of(&b.shape);
    let mut coord = vec![0usize; nd];
    for _ in 0..total {
        let mut ia = 0usize;
        let mut ib = 0usize;
        for k in 0..nd {
            let da = if k < nd - a.shape.len() { 1 } else { a.shape[k - (nd - a.shape.len())] };
            let db = if k < nd - b.shape.len() { 1 } else { b.shape[k - (nd - b.shape.len())] };
            if da != 1 {
                ia += coord[k] * sa[k];
            }
            if db != 1 {
                ib += coord[k] * sb[k];
            }
        }
        let va = a.data[ia];
        let vb = b.data[ib];
        out.push(if add { va + vb } else { va * vb });
        for k in (0..nd).rev() {
            coord[k] += 1;
            if coord[k] < out_shape[k] {
                break;
            }
            coord[k] = 0;
        }
    }
    Ok(Tensor::new(out_shape, out))
}

impl OnnxNet {
    pub fn load(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)
            .map_err(|e| anyhow!("cannot read ONNX backbone {}: {e}", path.display()))?;
        let top = fields(&data)?;
        let graph = top
            .iter()
            .find(|f| f.num == 7 && f.wire == 2)
            .ok_or_else(|| anyhow!("ONNX has no graph"))?;
        let gfs = fields(graph.bytes)?;
        let mut nodes = Vec::new();
        let mut initializers = HashMap::new();
        for f in &gfs {
            match f.num {
                1 if f.wire == 2 => nodes.push(parse_node(f.bytes)?),
                5 if f.wire == 2 => {
                    let (name, t) = parse_tensor(f.bytes)?;
                    initializers.insert(name, t);
                }
                _ => {}
            }
        }
        if nodes.is_empty() {
            bail!("ONNX graph has no nodes");
        }
        Ok(OnnxNet { nodes, initializers })
    }

    fn conv(&self, node: &OnnxNode, input: &Tensor) -> Result<Tensor> {
        let w = node
            .inputs
            .get(1)
            .and_then(|name| self.initializers.get(name))
            .ok_or_else(|| anyhow!("Conv {}: weight not found", node.op))?;
        let bias = match node.inputs.get(2) {
            Some(name) if !name.is_empty() => self
                .initializers
                .get(name)
                .map(|t| t.data.as_slice()),
            _ => None,
        };
        if input.shape.len() != 3 {
            bail!("Conv: expected CHW input, got {:?}", input.shape);
        }
        let (ic, h, w_in) = (input.shape[0], input.shape[1], input.shape[2]);
        if w.shape.len() != 4 {
            bail!("Conv: weight shape {:?}", w.shape);
        }
        let (oc, icg, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
        let group = node.attr_i("group", 1).max(1) as usize;
        if icg * group != ic || oc % group != 0 {
            bail!(
                "Conv: incompatible shapes input {:?} weight {:?} group {group}",
                input.shape,
                w.shape
            );
        }
        let mut strides = node.attr_ints("strides", &[1, 1]);
        let mut dilations = node.attr_ints("dilations", &[1, 1]);
        let mut pads = node.attr_ints("pads", &[0, 0, 0, 0]);
        while strides.len() < 2 {
            strides.push(1);
        }
        while dilations.len() < 2 {
            dilations.push(1);
        }
        while pads.len() < 4 {
            pads.push(0);
        }
        let (sh, sw) = (strides[0] as usize, strides[1] as usize);
        let (dh, dw) = (dilations[0] as usize, dilations[1] as usize);
        let (pt, pl, pb, pr) = (
            pads[0] as isize,
            pads[1] as isize,
            pads[2] as isize,
            pads[3] as isize,
        );
        let eff_kh = dh * (kh - 1) + 1;
        let eff_kw = dw * (kw - 1) + 1;
        let (pt_u, pl_u, pb_u, pr_u) = (pt as usize, pl as usize, pb as usize, pr as usize);
        if (h + pt_u + pb_u) < eff_kh || (w_in + pl_u + pr_u) < eff_kw {
            bail!("Conv: input too small");
        }
        let ho = (h + pt_u + pb_u - eff_kh) / sh + 1;
        let wo = (w_in + pl_u + pr_u - eff_kw) / sw + 1;
        let out_len = oc * ho * wo;
        let mut out = vec![0.0f32; out_len];
        let ocg = oc / group;

        // Fast path: 1x1, stride 1, no padding (the majority of MobileNet-v3).
        // Process four output channels per block: the input plane is read once
        // per input channel for four outputs while keeping each output pixel's
        // accumulation order (lic ascending) unchanged.
        if kh == 1 && kw == 1 && sh == 1 && sw == 1 && pt == 0 && pl == 0 && pb == 0 && pr == 0 {
            let hw = h * w_in;
            let mut o = 0usize;
            while o < oc {
                let g = o / ocg;
                let group_end = (g + 1) * ocg;
                if o + 4 <= oc && o + 4 <= group_end {
                    let dst = &mut out[o * hw..(o + 4) * hw];
                    let (d0, rest) = dst.split_at_mut(hw);
                    let (d1, rest) = rest.split_at_mut(hw);
                    let (d2, d3) = rest.split_at_mut(hw);
                    for lic in 0..icg {
                        let w0 = w.data[o * icg + lic];
                        let w1 = w.data[(o + 1) * icg + lic];
                        let w2 = w.data[(o + 2) * icg + lic];
                        let w3 = w.data[(o + 3) * icg + lic];
                        let src = &input.data[(g * icg + lic) * hw..(g * icg + lic + 1) * hw];
                        // one pass over the source plane updates all four
                        // outputs (per-output accumulation order unchanged)
                        for p in 0..hw {
                            let s = src[p];
                            d0[p] += w0 * s;
                            d1[p] += w1 * s;
                            d2[p] += w2 * s;
                            d3[p] += w3 * s;
                        }
                    }
                    if let Some(b) = bias {
                        let bv0 = b[o];
                        if bv0 != 0.0 {
                            for v in d0.iter_mut() {
                                *v += bv0;
                            }
                        }
                        let bv1 = b[o + 1];
                        if bv1 != 0.0 {
                            for v in d1.iter_mut() {
                                *v += bv1;
                            }
                        }
                        let bv2 = b[o + 2];
                        if bv2 != 0.0 {
                            for v in d2.iter_mut() {
                                *v += bv2;
                            }
                        }
                        let bv3 = b[o + 3];
                        if bv3 != 0.0 {
                            for v in d3.iter_mut() {
                                *v += bv3;
                            }
                        }
                    }
                    o += 4;
                    continue;
                }
                let dst = &mut out[o * hw..(o + 1) * hw];
                for lic in 0..icg {
                    let wv = w.data[o * icg + lic];
                    if wv == 0.0 {
                        continue;
                    }
                    let src = &input.data[(g * icg + lic) * hw..(g * icg + lic + 1) * hw];
                    for p in 0..hw {
                        dst[p] += wv * src[p];
                    }
                }
                if let Some(b) = bias {
                    let bv = b[o];
                    if bv != 0.0 {
                        for p in 0..hw {
                            dst[p] += bv;
                        }
                    }
                }
                o += 1;
            }
            return Ok(Tensor::new(vec![oc, ho, wo], out));
        }

        // Generic path (depthwise 3x3/5x5 and the stem 3x3 stride 2). Bounds
        // are folded into the valid output ranges so the inner loops are
        // branch-free row/slice updates (accumulation order unchanged).
        let hw_in = h * w_in;
        let hw_out = ho * wo;
        for o in 0..oc {
            let g = o / ocg;
            let dst_base = o * hw_out;
            if let Some(b) = bias {
                out[dst_base..dst_base + hw_out].fill(b[o]);
            }
            for lic in 0..icg {
                let ic_idx = g * icg + lic;
                let w_off = (o * icg + lic) * kh * kw;
                let src_base = ic_idx * hw_in;
                for ky in 0..kh {
                    let iy_base = ky as isize * dh as isize - pt;
                    let oy_lo_i = (-iy_base).max(0);
                    let oy_lo = ((oy_lo_i + sh as isize - 1) / sh as isize) as usize;
                    let oy_hi_raw = (h as isize - 1 - iy_base) / sh as isize;
                    let oy_hi = if oy_hi_raw < 0 { 0 } else { ((oy_hi_raw + 1) as usize).min(ho) };
                    if oy_lo >= oy_hi {
                        continue;
                    }
                    for kx in 0..kw {
                        let wv = w.data[w_off + ky * kw + kx];
                        if wv == 0.0 {
                            continue;
                        }
                        let ix_base = kx as isize * dw as isize - pl;
                        let ox_lo_i = (-ix_base).max(0);
                        let ox_lo = ((ox_lo_i + sw as isize - 1) / sw as isize) as usize;
                        let ox_hi_raw = (w_in as isize - 1 - ix_base) / sw as isize;
                        let ox_hi = if ox_hi_raw < 0 { 0 } else { ((ox_hi_raw + 1) as usize).min(wo) };
                        if ox_lo >= ox_hi {
                            continue;
                        }
                        let n_out = ox_hi - ox_lo;
                        if sw == 1 {
                            let ix0 = (ox_lo as isize + ix_base) as usize;
                            for oy in oy_lo..oy_hi {
                                let iy = (oy as isize * sh as isize + iy_base) as usize;
                                let in_row = src_base + iy * w_in + ix0;
                                let out_row = dst_base + oy * wo + ox_lo;
                                let out_slice = &mut out[out_row..out_row + n_out];
                                let src_slice = &input.data[in_row..in_row + n_out];
                                for (d, s) in out_slice.iter_mut().zip(src_slice.iter()) {
                                    *d += wv * *s;
                                }
                            }
                        } else {
                            for oy in oy_lo..oy_hi {
                                let iy = (oy as isize * sh as isize + iy_base) as usize;
                                let in_row = src_base + iy * w_in;
                                let out_row = dst_base + oy * wo;
                                for ox in ox_lo..ox_hi {
                                    let ix = (ox as isize * sw as isize + ix_base) as usize;
                                    out[out_row + ox] += wv * input.data[in_row + ix];
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(Tensor::new(vec![oc, ho, wo], out))
    }

    fn run_node(&self, node: &OnnxNode, vals: &HashMap<String, Tensor>) -> Result<Tensor> {
        let get_in = |i: usize| -> Result<&Tensor> {
            let name = node
                .inputs
                .get(i)
                .ok_or_else(|| anyhow!("{}: missing input {i}", node.op))?;
            vals.get(name)
                .ok_or_else(|| anyhow!("{}: input {name} not computed", node.op))
        };
        match node.op.as_str() {
            "Conv" => self.conv(node, get_in(0)?),
            "Relu" => {
                let a = get_in(0)?;
                Ok(Tensor::new(
                    a.shape.clone(),
                    a.data.iter().map(|&v| v.max(0.0)).collect(),
                ))
            }
            "HardSwish" => {
                let a = get_in(0)?;
                let data = a
                    .data
                    .iter()
                    .map(|&v| v * (v + 3.0).clamp(0.0, 6.0) / 6.0)
                    .collect();
                Ok(Tensor::new(a.shape.clone(), data))
            }
            "HardSigmoid" => {
                let a = get_in(0)?;
                let alpha = node.attr_f("alpha", 0.2);
                let beta = node.attr_f("beta", 0.5);
                let data = a
                    .data
                    .iter()
                    .map(|&v| (alpha * v + beta).clamp(0.0, 1.0))
                    .collect();
                Ok(Tensor::new(a.shape.clone(), data))
            }
            "Add" | "Mul" => {
                let a = get_in(0)?;
                let b = get_in(1)?;
                broadcast_bin(a, b, node.op == "Add")
            }
            "GlobalAveragePool" => {
                let a = get_in(0)?;
                if a.shape.len() != 3 {
                    bail!("GlobalAveragePool: shape {:?}", a.shape);
                }
                let (c, h, w) = (a.shape[0], a.shape[1], a.shape[2]);
                let hw = h * w;
                let mut data = vec![0.0f32; c];
                for ch in 0..c {
                    let plane = &a.data[ch * hw..(ch + 1) * hw];
                    let s: f64 = plane.iter().map(|&v| v as f64).sum();
                    data[ch] = (s / hw as f64) as f32;
                }
                Ok(Tensor::new(vec![c, 1, 1], data))
            }
            other => bail!("ONNX op {other} not supported"),
        }
    }

    /// Run the graph on one CHW input tensor; returns the final output tensor.
    pub fn forward(&self, input: Tensor) -> Result<Tensor> {
        let mut vals: HashMap<String, Tensor> = HashMap::new();
        vals.insert("x".to_string(), input);
        for node in &self.nodes {
            let out = self.run_node(node, &vals)?;
            let name = node
                .outputs
                .first()
                .ok_or_else(|| anyhow!("ONNX node {} has no output", node.op))?
                .clone();
            vals.insert(name, out);
        }
        vals.remove("f")
            .ok_or_else(|| anyhow!("ONNX graph did not produce output 'f'"))
    }
}
