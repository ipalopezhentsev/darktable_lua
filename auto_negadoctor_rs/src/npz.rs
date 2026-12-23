//! Minimal `.npz` / `.npy` reader (zip central directory + npy header) shared
//! by the NN runtimes (direct inversion, film base, crop).

use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;
use std::path::Path;

fn le_u16(b: &[u8], i: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*b.get(i)?, *b.get(i + 1)?]))
}
fn le_u32(b: &[u8], i: usize) -> Option<u32> {
    Some(u32::from_le_bytes([
        *b.get(i)?,
        *b.get(i + 1)?,
        *b.get(i + 2)?,
        *b.get(i + 3)?,
    ]))
}

pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

pub fn parse_npy(bytes: &[u8]) -> Result<NpyArray> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        bail!("bad npy magic");
    }
    let major = bytes[6];
    let (hstart, hlen) = if major == 1 {
        (10usize, le_u16(bytes, 8).ok_or_else(|| anyhow!("npy v1 header"))? as usize)
    } else {
        (12usize, le_u32(bytes, 8).ok_or_else(|| anyhow!("npy v2 header"))? as usize)
    };
    let header = std::str::from_utf8(&bytes[hstart..hstart + hlen])
        .map_err(|_| anyhow!("npy header not utf8"))?;
    let dpos = header.find("'descr'").or_else(|| header.find("\"descr\"")).ok_or_else(|| anyhow!("npy no descr"))?;
    let rest = &header[dpos..];
    let colon = rest.find(':').ok_or_else(|| anyhow!("npy descr colon"))?;
    let descr_part = rest[colon + 1..].trim_start();
    let quote = descr_part.chars().next().ok_or_else(|| anyhow!("npy descr"))?;
    let descr = &descr_part[1..descr_part[1..].find(quote).ok_or_else(|| anyhow!("npy descr end"))? + 1];
    let mut fortran = false;
    if let Some(fi) = header.find("fortran_order") {
        let after = &header[fi..];
        if let Some(c) = after.find(':') {
            let v = after[c + 1..].trim_start();
            if v.starts_with("True") {
                fortran = true;
            }
        }
    }
    let spos = header.find("'shape'").or_else(|| header.find("\"shape\"")).ok_or_else(|| anyhow!("npy no shape"))?;
    let srest = &header[spos..];
    let lp = srest.find('(').ok_or_else(|| anyhow!("npy shape paren"))?;
    let rp = srest[lp..].find(')').ok_or_else(|| anyhow!("npy shape paren"))? + lp;
    let inner = &srest[lp + 1..rp];
    let mut shape = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        shape.push(t.parse::<usize>().map_err(|_| anyhow!("npy shape dim {}", t))?);
    }
    let data_bytes = &bytes[hstart + hlen..];
    let count: usize = shape.iter().product::<usize>().max(1);
    let mut data = Vec::with_capacity(count);
    match descr {
        "<f4" | "|f4" => {
            if data_bytes.len() < count * 4 {
                bail!("npy data short");
            }
            for i in 0..count {
                let v = f32::from_le_bytes([
                    data_bytes[i * 4],
                    data_bytes[i * 4 + 1],
                    data_bytes[i * 4 + 2],
                    data_bytes[i * 4 + 3],
                ]);
                data.push(v as f64);
            }
        }
        "<f8" | "|f8" => {
            if data_bytes.len() < count * 8 {
                bail!("npy data short");
            }
            for i in 0..count {
                let mut a = [0u8; 8];
                a.copy_from_slice(&data_bytes[i * 8..i * 8 + 8]);
                data.push(f64::from_le_bytes(a));
            }
        }
        "<i8" | "|i8" => {
            if data_bytes.len() < count * 8 {
                bail!("npy data short");
            }
            for i in 0..count {
                let mut a = [0u8; 8];
                a.copy_from_slice(&data_bytes[i * 8..i * 8 + 8]);
                data.push(i64::from_le_bytes(a) as f64);
            }
        }
        "<i4" | "|i4" => {
            if data_bytes.len() < count * 4 {
                bail!("npy data short");
            }
            for i in 0..count {
                let mut a = [0u8; 4];
                a.copy_from_slice(&data_bytes[i * 4..i * 4 + 4]);
                data.push(i32::from_le_bytes(a) as f64);
            }
        }
        other => bail!("unsupported npy dtype {}", other),
    }
    if fortran && shape.len() > 1 {
        // The stored values are column-major; reorder into C (row-major) order.
        let nd = shape.len();
        let mut c_data = vec![0.0f64; count];
        let mut coord = vec![0usize; nd];
        for (c_idx, slot) in c_data.iter_mut().enumerate() {
            let mut rem = c_idx;
            for k in (0..nd).rev() {
                coord[k] = rem % shape[k];
                rem /= shape[k];
            }
            let mut f_idx = 0usize;
            let mut stride = 1usize;
            for k in 0..nd {
                f_idx += coord[k] * stride;
                stride *= shape[k];
            }
            *slot = data[f_idx];
        }
        data = c_data;
    }
    Ok(NpyArray { shape, data })
}

pub fn load_npz(path: &Path) -> Result<HashMap<String, NpyArray>> {
    let buf = std::fs::read(path).map_err(|e| anyhow!("cannot read {}: {}", path.display(), e))?;
    // End of central directory record
    let min = buf.len().saturating_sub(65557);
    let mut eocd = None;
    let mut i = buf.len().saturating_sub(22);
    loop {
        if i >= min && i + 4 <= buf.len() && buf[i] == 0x50 && buf[i + 1] == 0x4b && buf[i + 2] == 0x05 && buf[i + 3] == 0x06 {
            eocd = Some(i);
            break;
        }
        if i == 0 || i <= min {
            break;
        }
        i -= 1;
    }
    let eocd = eocd.ok_or_else(|| anyhow!("{}: no zip EOCD", path.display()))?;
    let count = le_u16(&buf, eocd + 10).ok_or_else(|| anyhow!("zip entries"))? as usize;
    let cd_off = le_u32(&buf, eocd + 16).ok_or_else(|| anyhow!("zip cd offset"))? as usize;
    let mut out = HashMap::new();
    let mut pos = cd_off;
    for _ in 0..count {
        if le_u32(&buf, pos) != Some(0x02014b50) {
            bail!("{}: bad central directory at {}", path.display(), pos);
        }
        let method = le_u16(&buf, pos + 10).ok_or_else(|| anyhow!("zip method"))?;
        let csize = le_u32(&buf, pos + 20).ok_or_else(|| anyhow!("zip csize"))? as usize;
        let nlen = le_u16(&buf, pos + 28).ok_or_else(|| anyhow!("zip nlen"))? as usize;
        let elen = le_u16(&buf, pos + 30).ok_or_else(|| anyhow!("zip elen"))? as usize;
        let clen = le_u16(&buf, pos + 32).ok_or_else(|| anyhow!("zip clen"))? as usize;
        let loff = le_u32(&buf, pos + 42).ok_or_else(|| anyhow!("zip loff"))? as usize;
        let name = String::from_utf8_lossy(&buf[pos + 46..pos + 46 + nlen]).to_string();
        pos += 46 + nlen + elen + clen;
        if le_u32(&buf, loff) != Some(0x04034b50) {
            bail!("{}: bad local header for {}", path.display(), name);
        }
        let lnlen = le_u16(&buf, loff + 26).ok_or_else(|| anyhow!("local nlen"))? as usize;
        let lelen = le_u16(&buf, loff + 28).ok_or_else(|| anyhow!("local elen"))? as usize;
        let dstart = loff + 30 + lnlen + lelen;
        let raw = buf.get(dstart..dstart + csize).ok_or_else(|| anyhow!("zip data range"))?;
        let bytes: Vec<u8> = match method {
            0 => raw.to_vec(),
            8 => {
                use std::io::Read;
                let mut d = flate2::read::DeflateDecoder::new(raw);
                let mut v = Vec::new();
                d.read_to_end(&mut v).map_err(|e| anyhow!("inflate {}: {}", name, e))?;
                v
            }
            m => bail!("zip method {} unsupported", m),
        };
        let stem = name.trim_end_matches(".npy").to_string();
        out.insert(stem, parse_npy(&bytes)?);
    }
    Ok(out)
}
