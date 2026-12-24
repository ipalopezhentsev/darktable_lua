//! Monitor ICC display color management (port of `common/debug_ui_base.py`'s
//! `detect_display_icc` + `build_srgb_to_display_transform`): transforms the
//! displayed sRGB bitmap to the monitor profile (matrix/TRC profiles, relative
//! colorimetric).  The analysis / histogram always stay on true sRGB bytes.

use std::path::{Path, PathBuf};

pub fn detect_display_icc() -> Option<PathBuf> {
    if let Ok(env) = std::env::var("NEGA_DISPLAY_ICC") {
        let e = env.trim();
        if !e.is_empty() {
            if e.eq_ignore_ascii_case("off") {
                return None;
            }
            let p = PathBuf::from(e);
            return if p.is_file() { Some(p) } else { None };
        }
    }
    #[cfg(windows)]
    {
        if let Some(p) = detect_windows_icc() {
            return Some(PathBuf::from(p));
        }
    }
    None
}

#[cfg(windows)]
fn detect_windows_icc() -> Option<String> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStringExt;
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetDC(hwnd: *mut c_void) -> *mut c_void;
        fn ReleaseDC(hwnd: *mut c_void, hdc: *mut c_void) -> i32;
    }
    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn GetICMProfileW(hdc: *mut c_void, p_buf_size: *mut u32, psz_filename: *mut u16) -> i32;
    }
    unsafe {
        let hdc = GetDC(std::ptr::null_mut());
        if hdc.is_null() {
            return None;
        }
        let mut size: u32 = 0;
        GetICMProfileW(hdc, &mut size, std::ptr::null_mut());
        let mut buf = vec![0u16; (size.max(260)) as usize];
        let ok = GetICMProfileW(hdc, &mut size, buf.as_mut_ptr());
        ReleaseDC(std::ptr::null_mut(), hdc);
        if ok == 0 {
            return None;
        }
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let s = std::ffi::OsString::from_wide(&buf[..end]).to_string_lossy().to_string();
        if s.is_empty() { None } else { Some(s) }
    }
}

fn be_u32(b: &[u8]) -> Option<u32> {
    if b.len() < 4 { return None; }
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}
fn be_i32(b: &[u8]) -> Option<i32> {
    if b.len() < 4 { return None; }
    Some(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}
fn s15f16(v: i32) -> f64 {
    v as f64 / 65536.0
}

fn icc_tags(icc: &[u8]) -> Option<std::collections::HashMap<String, Vec<u8>>> {
    if icc.len() < 132 { return None; }
    let n = be_u32(&icc[128..132])? as usize;
    let mut tags = std::collections::HashMap::new();
    for i in 0..n {
        let o = 132 + i * 12;
        if o + 12 > icc.len() { break; }
        let sig = String::from_utf8_lossy(&icc[o..o + 4]).to_string();
        let a = be_u32(&icc[o + 4..o + 8])? as usize;
        let sz = be_u32(&icc[o + 8..o + 12])? as usize;
        if a <= icc.len() && a + sz <= icc.len() {
            tags.insert(sig, icc[a..a + sz].to_vec());
        }
    }
    Some(tags)
}

fn xyz_tag(d: &[u8]) -> Option<[f64; 3]> {
    if d.len() < 20 || &d[0..4] != b"XYZ " { return None; }
    let mut out = [0.0f64; 3];
    for i in 0..3 {
        out[i] = s15f16(be_i32(&d[8 + i * 4..12 + i * 4])?);
    }
    Some(out)
}

/// Forward curve: device value [0,1] -> PCS value.
enum Curve {
    Gamma(f64),
    Table(Vec<f64>),
    Para(u16, Vec<f64>),
}

impl Curve {
    fn parse(d: &[u8]) -> Option<Curve> {
        if d.len() < 12 { return None; }
        match &d[0..4] {
            b"curv" => {
                let cnt = be_u32(&d[8..12])? as usize;
                if cnt == 0 {
                    Some(Curve::Gamma(1.0))
                } else if cnt == 1 {
                    let v = u16::from_be_bytes([d[12], d[13]]) as f64 / 256.0;
                    Some(Curve::Gamma(v))
                } else {
                    let mut t = Vec::with_capacity(cnt);
                    for i in 0..cnt {
                        let p = 12 + i * 2;
                        if p + 2 > d.len() { return None; }
                        t.push(u16::from_be_bytes([d[p], d[p + 1]]) as f64 / 65535.0);
                    }
                    Some(Curve::Table(t))
                }
            }
            b"para" => {
                let ftype = u16::from_be_bytes([d[8], d[9]]);
                let nparams = match ftype {
                    0 => 1,
                    1 => 3,
                    2 => 4,
                    3 => 5,
                    4 => 7,
                    _ => return None,
                };
                let mut p = Vec::with_capacity(nparams);
                for i in 0..nparams {
                    let pos = 12 + i * 4;
                    if pos + 4 > d.len() { return None; }
                    p.push(s15f16(be_i32(&d[pos..pos + 4])?));
                }
                Some(Curve::Para(ftype, p))
            }
            _ => None,
        }
    }

    fn eval(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        match self {
            Curve::Gamma(g) => {
                if x <= 0.0 { 0.0 } else { x.powf(*g) }
            }
            Curve::Table(t) => {
                if t.is_empty() { return x; }
                if t.len() == 1 { return t[0]; }
                let pos = x * (t.len() - 1) as f64;
                let i = (pos.floor() as usize).min(t.len() - 2);
                let f = pos - i as f64;
                t[i] + (t[i + 1] - t[i]) * f
            }
            Curve::Para(ftype, p) => {
                let get = |i: usize| p.get(i).copied().unwrap_or(0.0);
                match *ftype {
                    0 => x.powf(get(0)),
                    1 => {
                        let (g, a, b) = (get(0), get(1), get(2));
                        let t = if a != 0.0 { -b / a } else { 0.0 };
                        if x >= t { (a * x + b).max(0.0).powf(g) } else { 0.0 }
                    }
                    2 => {
                        let (g, a, b, c) = (get(0), get(1), get(2), get(3));
                        let t = if a != 0.0 { -b / a } else { 0.0 };
                        if x >= t { (a * x + b).max(0.0).powf(g) + c } else { c }
                    }
                    3 => {
                        let (g, a, b, c, d) = (get(0), get(1), get(2), get(3), get(4));
                        if x >= d { (a * x + b).max(0.0).powf(g) } else { c * x }
                    }
                    4 => {
                        let (g, a, b, c, d, e, f) =
                            (get(0), get(1), get(2), get(3), get(4), get(5), get(6));
                        if x >= d {
                            (a * x + b).max(0.0).powf(g) + e
                        } else {
                            c * x + f
                        }
                    }
                    _ => x,
                }
            }
        }
    }
}

struct InverseCurve {
    lut: Vec<f64>,
}

impl InverseCurve {
    fn build(c: &Curve, n: usize) -> Option<InverseCurve> {
        let f0 = c.eval(0.0);
        let f1 = c.eval(1.0);
        if !(f1 > f0 + 1e-9) {
            return None;
        }
        let mut lut = Vec::with_capacity(n);
        for i in 0..n {
            let y = i as f64 / (n - 1) as f64;
            // solve eval(v) = y by binary search on the monotone curve
            let mut lo = 0.0f64;
            let mut hi = 1.0f64;
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                if c.eval(mid) < y { lo = mid; } else { hi = mid; }
            }
            lut.push(0.5 * (lo + hi));
        }
        Some(InverseCurve { lut })
    }
    fn encode(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        let pos = x * (self.lut.len() - 1) as f64;
        let i = (pos.floor() as usize).min(self.lut.len() - 2);
        let f = pos - i as f64;
        self.lut[i] + (self.lut[i + 1] - self.lut[i]) * f
    }
}

fn invert3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let a = m[0][0]; let b = m[0][1]; let c = m[0][2];
    let d = m[1][0]; let e = m[1][1]; let f = m[1][2];
    let g = m[2][0]; let h = m[2][1]; let i = m[2][2];
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < 1e-15 { return None; }
    Some([
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ])
}

// sRGB (IEC 61966-2-1) D50-adapted RGB -> XYZ matrix (the built-in ICC source
// profile LittleCMS creates for "sRGB").
const SRGB_TO_XYZ_D50: [[f64; 3]; 3] = [
    [0.4360747, 0.3850649, 0.1430804],
    [0.2225045, 0.7168786, 0.0606169],
    [0.0139322, 0.0971045, 0.7141733],
];

struct MatrixTransform {
    m: [[f64; 3]; 3],
    src_lut: [f64; 256],
    inv: [InverseCurve; 3],
}

impl MatrixTransform {
    fn from_profile(path: &Path) -> Option<Self> {
        let icc = std::fs::read(path).ok()?;
        let tags = icc_tags(&icc)?;
        let rxyz = xyz_tag(tags.get("rXYZ")?)?;
        let gxyz = xyz_tag(tags.get("gXYZ")?)?;
        let bxyz = xyz_tag(tags.get("bXYZ")?)?;
        let m_target = [
            [rxyz[0], gxyz[0], bxyz[0]],
            [rxyz[1], gxyz[1], bxyz[1]],
            [rxyz[2], gxyz[2], bxyz[2]],
        ];
        let inv_m = invert3(&m_target)?;
        let mut m = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += inv_m[i][k] * SRGB_TO_XYZ_D50[k][j];
                }
                m[i][j] = s;
            }
        }
        let rtrc = Curve::parse(tags.get("rTRC")?)?;
        let gtrc = Curve::parse(tags.get("gTRC")?)?;
        let btrc = Curve::parse(tags.get("bTRC")?)?;
        let inv = [
            InverseCurve::build(&rtrc, 4096)?,
            InverseCurve::build(&gtrc, 4096)?,
            InverseCurve::build(&btrc, 4096)?,
        ];
        let mut src_lut = [0.0f64; 256];
        for i in 0..256 {
            let v = i as f64 / 255.0;
            src_lut[i] = if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        }
        Some(MatrixTransform { m, src_lut, inv })
    }

    fn apply_rgb(&self, rgb: &mut [u8]) {
        use rayon::prelude::*;
        let apply = |px: &mut [u8]| {
            let s = [
                self.src_lut[px[0] as usize],
                self.src_lut[px[1] as usize],
                self.src_lut[px[2] as usize],
            ];
            let mut out = [0u8; 3];
            for c in 0..3 {
                let lin = self.m[c][0] * s[0] + self.m[c][1] * s[1] + self.m[c][2] * s[2];
                let v = self.inv[c].encode(lin);
                out[c] = (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
            px.copy_from_slice(&out);
        };
        if rgb.len() >= 3 * 4096 {
            rgb.par_chunks_mut(3 * 4096).for_each(|chunk| {
                for px in chunk.chunks_exact_mut(3) {
                    apply(px);
                }
            });
        } else {
            for px in rgb.chunks_exact_mut(3) {
                apply(px);
            }
        }
    }
}

#[cfg(windows)]
mod os_icc {
    use super::*;
    use std::ffi::c_void;

    type Handle = *mut c_void;
    const PROFILE_MEMBUFFER: u32 = 2;
    const PROFILE_READ: u32 = 1;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    const INTENT_RELATIVE_COLORIMETRIC: u32 = 1;
    const FLAGS_BLACKPOINTCOMPENSATION: u32 = 0x2000;
    const COLOR_RGB: i32 = 2;

    #[repr(C)]
    struct Profile {
        dw_type: u32,
        p_profile_data: *mut c_void,
        cb_data_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RgbColor {
        red: u16,
        green: u16,
        blue: u16,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ColorPad {
        reserved1: u32,
        reserved2: *mut c_void,
    }
    /// Windows `COLOR` is a union with padding (16 bytes on x64).
    #[repr(C)]
    #[derive(Clone, Copy)]
    union Color {
        rgb: RgbColor,
        _pad: ColorPad,
    }

    #[link(name = "mscms")]
    unsafe extern "system" {
        fn OpenColorProfileW(profile: *const Profile, access: u32, share: u32, create: u32) -> Handle;
        fn CloseColorProfile(profile: Handle) -> i32;
        fn CreateMultiProfileTransform(
            profiles: *mut Handle,
            n_profiles: u32,
            intents: *mut u32,
            n_intents: u32,
            flags: u32,
            index_preferred_cmm: u32,
        ) -> Handle;
        fn DeleteColorTransform(transform: Handle) -> i32;
        fn TranslateColors(
            transform: Handle,
            input: *mut Color,
            n_colors: u32,
            input_type: i32,
            output: *mut Color,
            output_type: i32,
        ) -> i32;
    }

    pub struct OsTransform {
        transform: Handle,
        src_prof: Handle,
        dst_prof: Handle,
        _buffers: Vec<Vec<u8>>,
    }
    unsafe impl Send for OsTransform {}

    impl OsTransform {
        fn open(path: &Path, keep: &mut Vec<Vec<u8>>) -> Option<Handle> {
            let data = std::fs::read(path).ok()?;
            let mut buf = data;
            let p = Profile {
                dw_type: PROFILE_MEMBUFFER,
                p_profile_data: buf.as_mut_ptr() as *mut c_void,
                cb_data_size: buf.len() as u32,
            };
            let h = unsafe { OpenColorProfileW(&p, PROFILE_READ, FILE_SHARE_READ, OPEN_EXISTING) };
            buffered_keep(keep, buf);
            if h.is_null() { None } else { Some(h) }
        }

        pub fn new(dst: &Path) -> Option<Self> {
            let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
            let dir = PathBuf::from(root).join("System32").join("spool").join("drivers").join("color");
            let mut src_path: Option<PathBuf> = None;
            for name in ["sRGB Color Space Profile.icm", "sRGB.icc"] {
                let p = dir.join(name);
                if p.is_file() {
                    src_path = Some(p);
                    break;
                }
            }
            let mut bufs: Vec<Vec<u8>> = Vec::new();
            let src_prof = Self::open(&src_path?, &mut bufs)?;
            let dst_prof = match Self::open(dst, &mut bufs) {
                Some(h) => h,
                None => {
                    unsafe { CloseColorProfile(src_prof); }
                    return None;
                }
            };
            let mut arr = [src_prof, dst_prof];
            let mut intents = [INTENT_RELATIVE_COLORIMETRIC, INTENT_RELATIVE_COLORIMETRIC];
            let transform = unsafe {
                CreateMultiProfileTransform(
                    arr.as_mut_ptr(),
                    2,
                    intents.as_mut_ptr(),
                    1,
                    FLAGS_BLACKPOINTCOMPENSATION,
                    0,
                )
            };
            if transform.is_null() {
                unsafe {
                    CloseColorProfile(src_prof);
                    CloseColorProfile(dst_prof);
                }
                return None;
            }
            Some(OsTransform {
                transform,
                src_prof,
                dst_prof,
                _buffers: bufs,
            })
        }

        pub fn apply_rgb(&self, rgb: &mut [u8]) {
            const CHUNK: usize = 16384;
            let n_px = rgb.len() / 3;
            let zero = Color { rgb: RgbColor { red: 0, green: 0, blue: 0 } };
            let mut inp = vec![zero; CHUNK];
            let mut outp = vec![zero; CHUNK];
            let mut pos = 0usize;
            while pos < n_px {
                let cnt = (n_px - pos).min(CHUNK);
                for i in 0..cnt {
                    let p = (pos + i) * 3;
                    inp[i] = Color {
                        rgb: RgbColor {
                            red: (rgb[p] as u16) * 257,
                            green: (rgb[p + 1] as u16) * 257,
                            blue: (rgb[p + 2] as u16) * 257,
                        },
                    };
                }
                let ok = unsafe {
                    TranslateColors(self.transform, inp.as_mut_ptr(), cnt as u32, COLOR_RGB, outp.as_mut_ptr(), COLOR_RGB)
                };
                if ok != 0 {
                    for i in 0..cnt {
                        let p = (pos + i) * 3;
                        let c = unsafe { outp[i].rgb };
                        for (ch, v) in [c.red, c.green, c.blue].iter().enumerate() {
                            let v = *v as u32;
                            rgb[p + ch] = ((v * 255 + 32767) / 65535) as u8;
                        }
                    }
                }
                pos += cnt;
            }
        }
    }

    fn buffered_keep(keep: &mut Vec<Vec<u8>>, buf: Vec<u8>) {
        keep.push(buf);
    }

    impl Drop for OsTransform {
        fn drop(&mut self) {
            unsafe {
                if !self.transform.is_null() {
                    DeleteColorTransform(self.transform);
                }
                if !self.src_prof.is_null() {
                    CloseColorProfile(self.src_prof);
                }
                if !self.dst_prof.is_null() {
                    CloseColorProfile(self.dst_prof);
                }
            }
        }
    }
}

enum Inner {
    Matrix(MatrixTransform),
    #[cfg(windows)]
    Os(os_icc::OsTransform),
}

pub struct DisplayTransform {
    inner: Inner,
}

impl DisplayTransform {
    pub fn from_profile(path: &Path) -> Option<Self> {
        if let Some(m) = MatrixTransform::from_profile(path) {
            return Some(DisplayTransform { inner: Inner::Matrix(m) });
        }
        Self::from_profile_os(path)
    }

    /// Fallback to the Windows color-management engine (mscms): supports LUT
    /// profiles too (the matrix/TRC reader only handles rXYZ/rTRC profiles).
    pub fn from_profile_os(path: &Path) -> Option<Self> {
        #[cfg(windows)]
        {
            if let Some(t) = os_icc::OsTransform::new(path) {
                return Some(DisplayTransform { inner: Inner::Os(t) });
            }
        }
        let _ = path;
        None
    }

    /// Transform an sRGB8 RGB buffer in place to the display profile.
    pub fn apply_rgb(&self, rgb: &mut [u8]) {
        match &self.inner {
            Inner::Matrix(m) => m.apply_rgb(rgb),
            #[cfg(windows)]
            Inner::Os(o) => o.apply_rgb(rgb),
        }
    }
}

pub fn build_display_transform() -> Option<DisplayTransform> {
    let path = detect_display_icc()?;
    DisplayTransform::from_profile(&path)
}
