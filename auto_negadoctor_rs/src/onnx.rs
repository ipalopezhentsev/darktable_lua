//! Minimal ONNX runtime for the frozen MobileNet-v3 orientation backbone.
//!
//! The repo's backbone ONNX file contains only a small, fixed op set:
//! `Conv`, `HardSwish`, `Relu`, `Add`, `GlobalAveragePool`, `HardSigmoid`,
//! `Mul`; float32 initializers carry raw little-endian data.  This module
//! parses the protobuf wire format by hand (no external crate).
//!
//! Activations are kept in HWC layout internally (channels contiguous): the
//! 1x1 convolutions that dominate MobileNet become cache-friendly GEMMs and
//! the depthwise 3x3/5x5 convolutions become channel-vectorized loops.  The
//! public `Tensor` interface stays in CHW (its `shape` is `[C,H,W]`).

#![allow(unsafe_op_in_unsafe_fn)]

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

/// Preprocessed convolution: weights packed for the HWC kernels.
#[allow(dead_code)]
struct ConvPlan {
    ic: usize,
    oc: usize,
    /// input channels per group / output channels per group
    icg: usize,
    ocg: usize,
    group: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    pt: isize,
    pl: isize,
    pb: isize,
    pr: isize,
    kind: ConvKind,
}

enum ConvKind {
    /// 1x1, stride 1, no padding, one group.  `w_t` is `[ic][oc_padded]`.
    Pointwise { w_t: Vec<f32>, oc_pad: usize, bias: Vec<f32> },
    /// Depthwise (groups == channels == output channels).  `w_dw` is
    /// `[kh*kw][c_padded]`.
    Depthwise { w_dw: Vec<f32>, c_pad: usize, bias: Vec<f32> },
    /// General convolution (one group, e.g. the 3x3 stride-2 stem).  `w` is
    /// `[ic][kh*kw][oc_padded]`.
    General { w: Vec<f32>, oc_pad: usize, bias: Vec<f32> },
}

pub struct OnnxNet {
    nodes: Vec<OnnxNode>,
    #[allow(dead_code)]
    initializers: HashMap<String, Tensor>,
    convs: Vec<Option<ConvPlan>>,
    refcount: HashMap<String, usize>,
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

fn pad8(n: usize) -> usize {
    (n + 7) & !7
}

fn build_conv_plan(node: &OnnxNode, inits: &HashMap<String, Tensor>) -> Result<ConvPlan> {
    let w = node
        .inputs
        .get(1)
        .and_then(|name| inits.get(name))
        .ok_or_else(|| anyhow!("Conv: weight not found"))?;
    if w.shape.len() != 4 {
        bail!("Conv: weight shape {:?}", w.shape);
    }
    let (oc, icg, kh, kw) = (w.shape[0], w.shape[1], w.shape[2], w.shape[3]);
    let group = node.attr_i("group", 1).max(1) as usize;
    let ocg = oc / group;
    let ic = icg * group;
    if ocg * group != oc {
        bail!("Conv: weight shape {:?} incompatible with group {group}", w.shape);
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
    let bias_raw: Option<&[f32]> = match node.inputs.get(2) {
        Some(name) if !name.is_empty() => inits.get(name).map(|t| t.data.as_slice()),
        _ => None,
    };
    let is_pointwise = kh == 1
        && kw == 1
        && sh == 1
        && sw == 1
        && dh == 1
        && dw == 1
        && pt == 0
        && pl == 0
        && pb == 0
        && pr == 0
        && group == 1;
    let is_depthwise = icg == 1 && oc == group;
    let kind = if is_pointwise {
        let oc_pad = pad8(oc);
        let mut w_t = vec![0.0f32; ic * oc_pad];
        for o in 0..oc {
            for i in 0..ic {
                w_t[i * oc_pad + o] = w.data[o * ic + i];
            }
        }
        let mut bias = vec![0.0f32; oc_pad];
        if let Some(b) = bias_raw {
            bias[..b.len().min(oc)].copy_from_slice(&b[..b.len().min(oc)]);
        }
        ConvKind::Pointwise { w_t, oc_pad, bias }
    } else if is_depthwise {
        let c = ic;
        let c_pad = pad8(c);
        let mut w_dw = vec![0.0f32; kh * kw * c_pad];
        for ch in 0..c {
            for ky in 0..kh {
                for kx in 0..kw {
                    w_dw[(ky * kw + kx) * c_pad + ch] = w.data[ch * kh * kw + ky * kw + kx];
                }
            }
        }
        let mut bias = vec![0.0f32; c_pad];
        if let Some(b) = bias_raw {
            bias[..b.len().min(c)].copy_from_slice(&b[..b.len().min(c)]);
        }
        ConvKind::Depthwise { w_dw, c_pad, bias }
    } else {
        if group != 1 {
            bail!("Conv: grouped non-depthwise conv unsupported (ic {ic}, oc {oc}, group {group})");
        }
        let oc_pad = pad8(oc);
        let mut w_packed = vec![0.0f32; ic * kh * kw * oc_pad];
        for i in 0..ic {
            for ky in 0..kh {
                for kx in 0..kw {
                    let base = ((i * kh + ky) * kw + kx) * oc_pad;
                    for o in 0..oc {
                        w_packed[base + o] = w.data[o * ic * kh * kw + (i * kh + ky) * kw + kx];
                    }
                }
            }
        }
        let mut bias = vec![0.0f32; oc_pad];
        if let Some(b) = bias_raw {
            bias[..b.len().min(oc)].copy_from_slice(&b[..b.len().min(oc)]);
        }
        ConvKind::General { w: w_packed, oc_pad, bias }
    };
    Ok(ConvPlan {
        ic,
        oc,
        icg,
        ocg,
        group,
        kh,
        kw,
        sh,
        sw,
        dh,
        dw,
        pt,
        pl,
        pb,
        pr,
        kind,
    })
}

fn chw_to_hwc(data: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; c * hw];
    for ch in 0..c {
        let src = &data[ch * hw..(ch + 1) * hw];
        for p in 0..hw {
            out[p * c + ch] = src[p];
        }
    }
    out
}

fn hwc_to_chw(data: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; c * hw];
    for ch in 0..c {
        let dst = &mut out[ch * hw..(ch + 1) * hw];
        for p in 0..hw {
            dst[p] = data[p * c + ch];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Conv kernels (HWC)
// ---------------------------------------------------------------------------

#[inline]
fn pointwise_conv(plan: &ConvPlan, input: &[f32], p: usize, out: &mut [f32], w_t: &[f32], oc_pad: usize, bias: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { pointwise_conv_avx2(plan.ic, plan.oc, w_t, bias, input, p, out, oc_pad) };
            return;
        }
    }
    pointwise_conv_scalar(plan.ic, plan.oc, w_t, bias, input, p, out, oc_pad);
}

fn pointwise_conv_scalar(ic: usize, oc: usize, w_t: &[f32], bias: &[f32], input: &[f32], p: usize, out: &mut [f32], oc_pad: usize) {
    for px in 0..p {
        let in_row = &input[px * ic..(px + 1) * ic];
        let out_row = &mut out[px * oc..(px + 1) * oc];
        for o in 0..oc {
            let mut acc = 0.0f32;
            for i in 0..ic {
                acc += in_row[i] * w_t[i * oc_pad + o];
            }
            out_row[o] = acc + bias[o];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pointwise_conv_avx2(
    ic: usize,
    oc: usize,
    w_t: &[f32],
    bias: &[f32],
    input: &[f32],
    p: usize,
    out: &mut [f32],
    oc_pad: usize,
) {
    use std::arch::x86_64::*;
    let oc8 = oc & !7;
    let w_ptr = w_t.as_ptr();
    let in_ptr = input.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let zero = _mm256_setzero_ps();
    for o in (0..oc8).step_by(8) {
        let bv = _mm256_loadu_ps(bias.as_ptr().add(o));
        let mut p0 = 0usize;
        // 6 output pixels per block: 6 accumulator registers + weight + temp
        // fits the 16 ymm registers with room to spare.
        while p0 + 6 <= p {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let mut a4 = zero;
            let mut a5 = zero;
            for i in 0..ic {
                let wv = _mm256_loadu_ps(w_ptr.add(i * oc_pad + o));
                let base = p0 * ic + i;
                let x0 = _mm256_set1_ps(*in_ptr.add(base));
                let x1 = _mm256_set1_ps(*in_ptr.add(base + ic));
                let x2 = _mm256_set1_ps(*in_ptr.add(base + 2 * ic));
                let x3 = _mm256_set1_ps(*in_ptr.add(base + 3 * ic));
                let x4 = _mm256_set1_ps(*in_ptr.add(base + 4 * ic));
                let x5 = _mm256_set1_ps(*in_ptr.add(base + 5 * ic));
                a0 = _mm256_fmadd_ps(x0, wv, a0);
                a1 = _mm256_fmadd_ps(x1, wv, a1);
                a2 = _mm256_fmadd_ps(x2, wv, a2);
                a3 = _mm256_fmadd_ps(x3, wv, a3);
                a4 = _mm256_fmadd_ps(x4, wv, a4);
                a5 = _mm256_fmadd_ps(x5, wv, a5);
            }
            _mm256_storeu_ps(out_ptr.add(p0 * oc + o), _mm256_add_ps(a0, bv));
            _mm256_storeu_ps(out_ptr.add((p0 + 1) * oc + o), _mm256_add_ps(a1, bv));
            _mm256_storeu_ps(out_ptr.add((p0 + 2) * oc + o), _mm256_add_ps(a2, bv));
            _mm256_storeu_ps(out_ptr.add((p0 + 3) * oc + o), _mm256_add_ps(a3, bv));
            _mm256_storeu_ps(out_ptr.add((p0 + 4) * oc + o), _mm256_add_ps(a4, bv));
            _mm256_storeu_ps(out_ptr.add((p0 + 5) * oc + o), _mm256_add_ps(a5, bv));
            p0 += 6;
        }
        while p0 < p {
            let mut a0 = zero;
            let base = p0 * ic;
            for i in 0..ic {
                let wv = _mm256_loadu_ps(w_ptr.add(i * oc_pad + o));
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(*in_ptr.add(base + i)), wv, a0);
            }
            _mm256_storeu_ps(out_ptr.add(p0 * oc + o), _mm256_add_ps(a0, bv));
            p0 += 1;
        }
    }
    if oc8 < oc {
        for px in 0..p {
            let in_row = std::slice::from_raw_parts(in_ptr.add(px * ic), ic);
            let out_row = std::slice::from_raw_parts_mut(out_ptr.add(px * oc + oc8), oc - oc8);
            for (k, o) in (oc8..oc).enumerate() {
                let mut acc = 0.0f32;
                for i in 0..ic {
                    acc += in_row[i] * w_t[i * oc_pad + o];
                }
                out_row[k] = acc + bias[o];
            }
        }
    }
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
        let mut convs = Vec::with_capacity(nodes.len());
        for node in &nodes {
            if node.op == "Conv" {
                convs.push(Some(build_conv_plan(node, &initializers)?));
            } else {
                convs.push(None);
            }
        }
        let mut refcount: HashMap<String, usize> = HashMap::new();
        for node in &nodes {
            for inp in &node.inputs {
                *refcount.entry(inp.clone()).or_insert(0) += 1;
            }
        }
        Ok(OnnxNet { nodes, initializers, convs, refcount })
    }

    fn unary_activate(op: &str, node: &OnnxNode, data: &mut [f32]) {
        match op {
            "Relu" => {
                for v in data.iter_mut() {
                    if !(*v > 0.0) {
                        *v = 0.0;
                    }
                }
            }
            "HardSwish" => {
                for v in data.iter_mut() {
                    let x = *v;
                    *v = x * (x + 3.0).clamp(0.0, 6.0) / 6.0;
                }
            }
            "HardSigmoid" => {
                let alpha = node.attr_f("alpha", 0.2);
                let beta = node.attr_f("beta", 0.5);
                for v in data.iter_mut() {
                    *v = (alpha * *v + beta).clamp(0.0, 1.0);
                }
            }
            _ => {}
        }
    }

    /// Run one node on HWC-layout activations (`shape` still `[C,H,W]`).
    fn run_node_hwc(&self, node: &OnnxNode, vals: &HashMap<String, Tensor>) -> Result<Tensor> {
        let get_in = |i: usize| -> Result<&Tensor> {
            let name = node
                .inputs
                .get(i)
                .ok_or_else(|| anyhow!("{}: missing input {i}", node.op))?;
            vals.get(name)
                .ok_or_else(|| anyhow!("{}: input {name} not computed", node.op))
        };
        match node.op.as_str() {
            "Relu" => {
                let a = get_in(0)?;
                let data = a.data.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect();
                Ok(Tensor::new(a.shape.clone(), data))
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
                broadcast_bin_hwc(a, b, node.op == "Add")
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
                    let mut s = 0.0f64;
                    for p in 0..hw {
                        s += a.data[p * c + ch] as f64;
                    }
                    data[ch] = (s / hw as f64) as f32;
                }
                Ok(Tensor::new(vec![c, 1, 1], data))
            }
            other => bail!("ONNX op {other} not supported"),
        }
    }

    /// Run the graph on one CHW input tensor; returns the final CHW output.
    pub fn forward(&self, input: Tensor) -> Result<Tensor> {
        if input.shape.len() != 3 {
            bail!("ONNX input: expected CHW, got {:?}", input.shape);
        }
        let (c0, h0, w0) = (input.shape[0], input.shape[1], input.shape[2]);
        let mut vals: HashMap<String, Tensor> = HashMap::new();
        vals.insert(
            "x".to_string(),
            Tensor::new(input.shape.clone(), chw_to_hwc(&input.data, c0, h0, w0)),
        );
        let mut idx = 0usize;
        while idx < self.nodes.len() {
            let node = &self.nodes[idx];
            let mut fuse_next = false;
            if node.op == "Conv" && idx + 1 < self.nodes.len() {
                let next = &self.nodes[idx + 1];
                let unary = matches!(next.op.as_str(), "Relu" | "HardSwish" | "HardSigmoid");
                if unary
                    && next.inputs.len() == 1
                    && node.outputs.len() == 1
                    && next.inputs[0] == node.outputs[0]
                    && self.refcount.get(&node.outputs[0]).copied().unwrap_or(0) == 1
                {
                    fuse_next = true;
                }
            }
            if node.op == "Conv" {
                let input = {
                    let name = node
                        .inputs
                        .first()
                        .ok_or_else(|| anyhow!("Conv: missing input 0"))?;
                    vals.get(name)
                        .ok_or_else(|| anyhow!("Conv: input {name} not computed"))?
                };
                let plan = self.convs[idx]
                    .as_ref()
                    .ok_or_else(|| anyhow!("Conv: missing plan"))?;
                let mut out = conv_hwc(plan, input)?;
                let name = if fuse_next {
                    let next = &self.nodes[idx + 1];
                    Self::unary_activate(&next.op, next, &mut out.data);
                    next.outputs
                        .first()
                        .ok_or_else(|| anyhow!("ONNX node {} has no output", next.op))?
                        .clone()
                } else {
                    node.outputs
                        .first()
                        .ok_or_else(|| anyhow!("ONNX node {} has no output", node.op))?
                        .clone()
                };
                vals.insert(name, out);
                idx += if fuse_next { 2 } else { 1 };
                continue;
            }
            let out = self.run_node_hwc(node, &vals)?;
            let name = node
                .outputs
                .first()
                .ok_or_else(|| anyhow!("ONNX node {} has no output", node.op))?
                .clone();
            vals.insert(name, out);
            idx += 1;
        }
        let f = vals
            .remove("f")
            .ok_or_else(|| anyhow!("ONNX graph did not produce output 'f'"))?;
        if f.shape.len() == 3 {
            let (c, h, w) = (f.shape[0], f.shape[1], f.shape[2]);
            Ok(Tensor::new(f.shape.clone(), hwc_to_chw(&f.data, c, h, w)))
        } else {
            Ok(f)
        }
    }
}

fn broadcast_bin_hwc(a: &Tensor, b: &Tensor, add: bool) -> Result<Tensor> {
    if a.shape == b.shape {
        let data = if add {
            a.data.iter().zip(b.data.iter()).map(|(&x, &y)| x + y).collect()
        } else {
            a.data.iter().zip(b.data.iter()).map(|(&x, &y)| x * y).collect()
        };
        return Ok(Tensor::new(a.shape.clone(), data));
    }
    let product = |s: &[usize]| -> usize { s.iter().product() };
    // per-channel [C,1,1] scaled/multiplied against [C,H,W]
    let is_channel = |t: &Tensor| t.shape.len() == 3 && t.shape[1] == 1 && t.shape[2] == 1;
    if a.shape.len() == 3 && b.shape.len() == 3 && a.shape[0] == b.shape[0] && is_channel(b) {
        let (c, h, w) = (a.shape[0], a.shape[1], a.shape[2]);
        let p = h * w;
        let mut out = vec![0.0f32; c * p];
        for px in 0..p {
            let arow = &a.data[px * c..(px + 1) * c];
            let orow = &mut out[px * c..(px + 1) * c];
            for ch in 0..c {
                orow[ch] = if add { arow[ch] + b.data[ch] } else { arow[ch] * b.data[ch] };
            }
        }
        return Ok(Tensor::new(a.shape.clone(), out));
    }
    if a.shape.len() == 3 && b.shape.len() == 3 && a.shape[0] == b.shape[0] && is_channel(a) {
        return broadcast_bin_hwc(b, a, add);
    }
    if product(&b.shape) == 1 && !b.data.is_empty() {
        let bv = b.data[0];
        let data = a
            .data
            .iter()
            .map(|&x| if add { x + bv } else { x * bv })
            .collect();
        return Ok(Tensor::new(a.shape.clone(), data));
    }
    if product(&a.shape) == 1 && !a.data.is_empty() {
        let av = a.data[0];
        let data = b
            .data
            .iter()
            .map(|&x| if add { av + x } else { av * x })
            .collect();
        return Ok(Tensor::new(b.shape.clone(), data));
    }
    bail!("broadcast: shapes {:?} vs {:?}", a.shape, b.shape)
}

fn conv_hwc(plan: &ConvPlan, input: &Tensor) -> Result<Tensor> {
    if input.shape.len() != 3 {
        bail!("Conv: expected CHW input, got {:?}", input.shape);
    }
    let (ic, h, w_in) = (input.shape[0], input.shape[1], input.shape[2]);
    if ic != plan.ic {
        bail!("Conv: input channels {ic} != plan {}", plan.ic);
    }
    let eff_kh = plan.dh * (plan.kh - 1) + 1;
    let eff_kw = plan.dw * (plan.kw - 1) + 1;
    let pad_h = (plan.pt + plan.pb) as usize;
    let pad_w = (plan.pl + plan.pr) as usize;
    if (h + pad_h) < eff_kh || (w_in + pad_w) < eff_kw {
        bail!("Conv: input too small");
    }
    let ho = (h + pad_h - eff_kh) / plan.sh + 1;
    let wo = (w_in + pad_w - eff_kw) / plan.sw + 1;
    let out_len = plan.oc * ho * wo;
    let mut out = vec![0.0f32; out_len];
    match &plan.kind {
        ConvKind::Pointwise { w_t, oc_pad, bias } => {
            pointwise_conv(plan, &input.data, h * w_in, &mut out, w_t, *oc_pad, bias);
        }
        ConvKind::Depthwise { w_dw, c_pad, bias } => {
            depthwise_conv_run(plan, h, w_in, ho, wo, &input.data, &mut out, w_dw, *c_pad, bias);
        }
        ConvKind::General { w: w_packed, oc_pad, bias } => {
            general_conv(plan, h, w_in, ho, wo, &input.data, &mut out, w_packed, *oc_pad, bias);
        }
    }
    Ok(Tensor::new(vec![plan.oc, ho, wo], out))
}

fn depthwise_conv_run(
    plan: &ConvPlan,
    h: usize,
    w: usize,
    ho: usize,
    wo: usize,
    input: &[f32],
    out: &mut [f32],
    w_dw: &[f32],
    c_pad: usize,
    bias: &[f32],
) {
    let c = plan.oc;
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe {
                depthwise_avx2(
                    h, w, ho, wo, plan.kh, plan.kw, plan.sh, plan.sw, plan.dh, plan.dw, plan.pt, plan.pl,
                    c, c_pad, input, out, w_dw, bias,
                )
            };
            return;
        }
    }
    depthwise_scalar(
        h, w, ho, wo, plan.kh, plan.kw, plan.sh, plan.sw, plan.dh, plan.dw, plan.pt, plan.pl,
        c, c_pad, input, out, w_dw, bias,
    );
}

#[allow(clippy::too_many_arguments)]
fn depthwise_scalar(
    h: usize,
    w: usize,
    ho: usize,
    wo: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    pt: isize,
    pl: isize,
    c: usize,
    c_pad: usize,
    input: &[f32],
    out: &mut [f32],
    w_dw: &[f32],
    bias: &[f32],
) {
    for oy in 0..ho {
        for ox in 0..wo {
            let dst = (oy * wo + ox) * c;
            for ch in 0..c {
                let mut acc = bias[ch];
                for ky in 0..kh {
                    let iy = (oy * sh) as isize + (ky * dh) as isize - pt;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    for kx in 0..kw {
                        let ix = (ox * sw) as isize + (kx * dw) as isize - pl;
                        if ix < 0 || ix >= w as isize {
                            continue;
                        }
                        let iv = input[((iy as usize) * w + ix as usize) * c + ch];
                        acc += iv * w_dw[(ky * kw + kx) * c_pad + ch];
                    }
                }
                out[dst + ch] = acc;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn depthwise_avx2(
    h: usize,
    w: usize,
    ho: usize,
    wo: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    pt: isize,
    pl: isize,
    c: usize,
    c_pad: usize,
    input: &[f32],
    out: &mut [f32],
    w_dw: &[f32],
    bias: &[f32],
) {
    use std::arch::x86_64::*;
    let c8 = c & !7;
    let in_ptr = input.as_ptr();
    let out_ptr = out.as_mut_ptr();
    let w_ptr = w_dw.as_ptr();
    let b_ptr = bias.as_ptr();
    for oy in 0..ho {
        let iy_base = (oy * sh) as isize - pt;
        for ox in 0..wo {
            let ix_base = (ox * sw) as isize - pl;
            let dst = out_ptr.add((oy * wo + ox) * c);
            // out row starts as the bias, then each valid tap streams the
            // input row and the tap's weight row contiguously across channels
            // (per-channel accumulation order stays ky, kx ascending)
            let mut c0 = 0usize;
            while c0 < c8 {
                _mm256_storeu_ps(dst.add(c0), _mm256_loadu_ps(b_ptr.add(c0)));
                c0 += 8;
            }
            while c0 < c {
                *dst.add(c0) = bias[c0];
                c0 += 1;
            }
            for ky in 0..kh {
                let iy = iy_base + (ky * dh) as isize;
                if iy < 0 || iy >= h as isize {
                    continue;
                }
                let row_base = (iy as usize) * w;
                for kx in 0..kw {
                    let ix = ix_base + (kx * dw) as isize;
                    if ix < 0 || ix >= w as isize {
                        continue;
                    }
                    let src = in_ptr.add((row_base + ix as usize) * c);
                    let wp = w_ptr.add((ky * kw + kx) * c_pad);
                    let mut c0 = 0usize;
                    while c0 < c8 {
                        let iv = _mm256_loadu_ps(src.add(c0));
                        let wv = _mm256_loadu_ps(wp.add(c0));
                        let acc = _mm256_loadu_ps(dst.add(c0));
                        _mm256_storeu_ps(dst.add(c0), _mm256_fmadd_ps(iv, wv, acc));
                        c0 += 8;
                    }
                    while c0 < c {
                        *dst.add(c0) += *src.add(c0) * *wp.add(c0);
                        c0 += 1;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn general_conv(
    plan: &ConvPlan,
    h: usize,
    w: usize,
    ho: usize,
    wo: usize,
    input: &[f32],
    out: &mut [f32],
    w_packed: &[f32],
    oc_pad: usize,
    bias: &[f32],
) {
    let (ic, oc, kh, kw) = (plan.ic, plan.oc, plan.kh, plan.kw);
    let (sh, sw, dh, dw, pt, pl) = (plan.sh, plan.sw, plan.dh, plan.dw, plan.pt, plan.pl);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && oc >= 8 {
            unsafe {
                general_conv_avx2(
                    ic, oc, kh, kw, sh, sw, dh, dw, pt, pl, h, w, ho, wo, input, out, w_packed, oc_pad, bias,
                )
            };
            return;
        }
    }
    for oy in 0..ho {
        for ox in 0..wo {
            let dst = (oy * wo + ox) * oc;
            for o in 0..oc {
                let mut acc = bias[o];
                for i in 0..ic {
                    for ky in 0..kh {
                        let iy = (oy * sh) as isize + (ky * dh) as isize - pt;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..kw {
                            let ix = (ox * sw) as isize + (kx * dw) as isize - pl;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let iv = input[((iy as usize) * w + ix as usize) * ic + i];
                            acc += iv * w_packed[((i * kh + ky) * kw + kx) * oc_pad + o];
                        }
                    }
                }
                out[dst + o] = acc;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn general_conv_avx2(
    ic: usize,
    oc: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    dh: usize,
    dw: usize,
    pt: isize,
    pl: isize,
    h: usize,
    w: usize,
    ho: usize,
    wo: usize,
    input: &[f32],
    out: &mut [f32],
    w_packed: &[f32],
    oc_pad: usize,
    bias: &[f32],
) {
    use std::arch::x86_64::*;
    let oc8 = oc & !7;
    // Explicit zero-padded HWC input removes all bounds tests from the inner
    // loop (the map is tiny for the stem conv).
    let top = pt.max(0) as usize;
    let left = pl.max(0) as usize;
    let max_y = (ho - 1) * sh + (kh - 1) * dh;
    let max_x = (wo - 1) * sw + (kw - 1) * dw;
    let bot = (max_y + 1).saturating_sub(top + h);
    let right = (max_x + 1).saturating_sub(left + w);
    let wp = w + left + right;
    let hp = h + top + bot;
    let mut padded = vec![0.0f32; hp * wp * ic];
    for y in 0..h {
        let src = &input[y * w * ic..(y + 1) * w * ic];
        let dst = &mut padded[((y + top) * wp + left) * ic..((y + top) * wp + left + w) * ic];
        dst.copy_from_slice(src);
    }
    let w_ptr = w_packed.as_ptr();
    let b_ptr = bias.as_ptr();
    let in_ptr = padded.as_ptr();
    let out_ptr = out.as_mut_ptr();
    for oy in 0..ho {
        for ox in 0..wo {
            let dst = out_ptr.add((oy * wo + ox) * oc);
            let mut o0 = 0usize;
            while o0 + 16 <= oc8 {
                let mut a0 = _mm256_loadu_ps(b_ptr.add(o0));
                let mut a1 = _mm256_loadu_ps(b_ptr.add(o0 + 8));
                for i in 0..ic {
                    for ky in 0..kh {
                        let row = (oy * sh + ky * dh) * wp;
                        for kx in 0..kw {
                            let iv = _mm256_set1_ps(*in_ptr.add((row + ox * sw + kx * dw) * ic + i));
                            let base = ((i * kh + ky) * kw + kx) * oc_pad + o0;
                            a0 = _mm256_fmadd_ps(iv, _mm256_loadu_ps(w_ptr.add(base)), a0);
                            a1 = _mm256_fmadd_ps(iv, _mm256_loadu_ps(w_ptr.add(base + 8)), a1);
                        }
                    }
                }
                _mm256_storeu_ps(dst.add(o0), a0);
                _mm256_storeu_ps(dst.add(o0 + 8), a1);
                o0 += 16;
            }
            while o0 < oc8 {
                let mut acc = _mm256_loadu_ps(b_ptr.add(o0));
                for i in 0..ic {
                    for ky in 0..kh {
                        let row = (oy * sh + ky * dh) * wp;
                        for kx in 0..kw {
                            let iv = _mm256_set1_ps(*in_ptr.add((row + ox * sw + kx * dw) * ic + i));
                            let wv = _mm256_loadu_ps(w_ptr.add(((i * kh + ky) * kw + kx) * oc_pad + o0));
                            acc = _mm256_fmadd_ps(iv, wv, acc);
                        }
                    }
                }
                _mm256_storeu_ps(dst.add(o0), acc);
                o0 += 8;
            }
            while o0 < oc {
                let mut acc = bias[o0];
                for i in 0..ic {
                    for ky in 0..kh {
                        let row = (oy * sh + ky * dh) * wp;
                        for kx in 0..kw {
                            let iv = padded[(row + ox * sw + kx * dw) * ic + i];
                            acc += iv * w_packed[((i * kh + ky) * kw + kx) * oc_pad + o0];
                        }
                    }
                }
                *dst.add(o0) = acc;
                o0 += 1;
            }
        }
    }
}

