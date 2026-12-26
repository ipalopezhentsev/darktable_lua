//! The interactive egui viewer: thumbnails, zoom/pan canvas with overlays,
//! histogram/pipette, live edits and the Python-compatible close hand-off.

use crate::banding;
use crate::display_icc::{self, DisplayTransform};
use crate::front::FrontKeeper;
use crate::imageio::{self, LoadedFrame};
use crate::orientation;
use crate::params::{self, Params, RenderCoeffs};
use crate::pipeline;
use crate::reanalyze::{self, AS_EXPORTED, GtCapture};
use crate::review_build;
use crate::session::{self, Annotation, GlobalBase, ImageData, Session};
use eframe::egui;
use egui::{
    Align2, Color32, ColorImage, FontId, Id, Pos2, Rect, Sense, Stroke, StrokeKind,
    TextureHandle, TextureOptions, UiBuilder, Vec2, pos2, vec2,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tool {
    None,
    FilmBase,
    Crop,
}

struct CachedLin {
    stem: String,
    vignette_on: bool,
    banding_on: bool,
    strength_bits: u64,
    full: Arc<LoadedFrame>,
    preview: Arc<Vec<f32>>,
    pw: usize,
    ph: usize,
}

struct RenderResult {
    generation: u64,
    stem: String,
    rgb: Arc<Vec<u8>>,
    w: usize,
    h: usize,
    params: Option<Params>,
    corrected: bool,
    error: Option<String>,
}

#[derive(Clone)]
struct ThumbSrc {
    w: usize,
    h: usize,
    rgb: Arc<Vec<u8>>,
}

struct ThumbResult {
    generation: u64,
    stem: String,
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

struct ThumbJob {
    stem: String,
    path: String,
    vignette: Option<params::Vignette>,
    bands: Vec<banding::Band>,
    params: Params,
}

#[derive(Default, Clone)]
struct ClipLook {
    print: BTreeMap<String, f64>,
    wb: Option<([f64; 3], [f64; 3])>,
}

#[derive(Clone, Default)]
struct Snapshot {
    fields: Annotation,
    params: Option<Params>,
}

struct ReanalysisOutcome {
    label: String,
    actual_preset: Option<String>,
    bw_mode: String,
    result: Result<(Vec<ImageData>, serde_json::Value), String>,
    capture: Option<GtCapture>,
    frozen: HashSet<String>,
    intent_banding: bool,
    /// In-memory preset-result cache key for this run (None for cache hits).
    cache_key: Option<String>,
}

fn base_rf(v: &serde_json::Value) -> Option<([f64; 3], f64)> {
    let rgb = v.get("winner_rgb")?.as_array()?;
    if rgb.len() < 3 {
        return None;
    }
    let mut out = [0.0f64; 3];
    for i in 0..3 {
        out[i] = rgb[i].as_f64()?;
    }
    let fac = v.get("winner_factor")?.as_f64()?;
    Some((out, fac))
}

fn norm_base(v: Option<&serde_json::Value>) -> Option<([f64; 3], f64)> {
    v.filter(|x| x.is_object()).and_then(base_rf)
}

/// Python's `_same_base`: two film-base overrides equal within relative 1e-6.
fn same_base_val(a: Option<&serde_json::Value>, b: Option<&serde_json::Value>) -> bool {
    let a = norm_base(a);
    let b = norm_base(b);
    match (a, b) {
        (None, None) => true,
        (Some((ra, fa)), Some((rb, fb))) => {
            let close = |x: f64, y: f64| {
                (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1e-12)
            };
            (0..3).all(|i| close(ra[i], rb[i])) && close(fa, fb)
        }
        _ => false,
    }
}

/// The film-base override a list of frames was ANALYZED with (None = auto).
fn images_base(images: &[ImageData]) -> Option<serde_json::Value> {
    let img = images.first()?;
    let fb = img.film_base.get("base_override").filter(|v| !v.is_null() && v.is_object())?;
    Some(fb.clone())
}

fn round9(v: f64) -> f64 {
    if v.is_finite() { (v * 1e9).round_ties_even() / 1e9 } else { v }
}

/// Python's `_analysis_cache_key`: the dropdown label for the auto film base,
/// else (label, source, rounded rgb, rounded factor).
fn analysis_cache_key(label: &str, base: Option<&serde_json::Value>) -> String {
    let Some((rgb, fac)) = norm_base(base) else { return label.to_string(); };
    let src = base
        .and_then(|b| b.get("source_stem"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    format!(
        "{}\u{1f}{}\u{1f}{:.9},{:.9},{:.9}\u{1f}{:.9}",
        label,
        src,
        round9(rgb[0]),
        round9(rgb[1]),
        round9(rgb[2]),
        round9(fac)
    )
}

struct ReviewBuildMsg {
    roll_id: String,
    result: Result<Option<(Vec<ImageData>, serde_json::Value)>, String>,
}

#[derive(Clone)]
struct GtDialog {
    name: String,
    reviewed: HashMap<String, bool>,
    error: Option<String>,
}

#[derive(Clone)]
struct GtRollDialog {
    roll_id: String,
    name: String,
    reviewed: HashMap<String, bool>,
    error: Option<String>,
}

enum MenuCmd {
    ToggleNegative,
    ToggleDefault,
    ToggleVignette,
    ToggleBanding,
    SetMaskView(u8),
    SetReviewSource(String),
    ToggleHistogram,
    ToggleClipping,
    Fit,
    Zoom(f32),
    ToggleMarkers,
    ToggleColorManage,
    SelectPatch(String),
    ClearCorrection,
    ClearSelection,
    Brighten(f64),
    Turn(i32),
    ResetTurn,
    SetGlobalBase,
    ClearGlobalBase,
    ReanalyzeBase,
    SetBwMode(String),
    CopyLook,
    PasteLook,
    ResetLookThis,
    ResetLookAll,
    TakeSnapshot,
    RestoreSnapshot,
    CompareSnapshot,
    SetPatternStrength(f64),
    StepPatternStrength(i32),
    SaveGtRoll,
    SaveGtNew,
    UpdateBandingFix,
    NextImage,
    PrevImage,
    FilmBase,
    NextOrientation,
    ShowLegend,
    ShowShortcuts,
}

fn menu_item(ui: &mut egui::Ui, label: &str, shortcut: &str, enabled: bool) -> bool {
    let b = egui::Button::new(label).shortcut_text(shortcut);
    ui.add_enabled(enabled, b).clicked()
}

fn menu_check_item(ui: &mut egui::Ui, label: &str, checked: bool, shortcut: &str) -> bool {
        let text = format!("{} {}", if checked { "✓" } else { "  " }, label);
    ui.add(egui::Button::new(text).shortcut_text(shortcut)).clicked()
}

fn menu_radio_item(ui: &mut egui::Ui, label: &str, selected: bool, shortcut: &str) -> bool {
    let text = format!("{} {}", if selected { "●" } else { "○" }, label);
    ui.add(egui::Button::new(text).shortcut_text(shortcut)).clicked()
}

#[derive(Clone, Copy, Default)]
struct SliderOutcome {
    changed: bool,
    reset: bool,
    activate: bool,
}

fn is_slider_param(name: &str) -> bool {
    matches!(
        name,
        "D_max" | "offset" | "black" | "gamma" | "soft_clip" | "exposure" | "banding_strength"
    )
}

/// A two-line parameter control: label on the left, editable numeric value
/// (and optional reset button) on the right, with the slider rail underneath
/// taking the full width of the panel.
///
/// Wheel editing is opt-in (armed row): plain wheel over an unarmed row falls
/// through to the panel's ScrollArea and scrolls it. Clicking the label, the
/// numeric field, or the slider arms the row; wheeling over an armed row then
/// changes the value (one notch = `step`, Shift = 5x) and consumes the scroll.
fn full_width_slider(
    ui: &mut egui::Ui,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    label: &str,
    step: f64,
    show_reset: bool,
    armed: bool,
) -> SliderOutcome {
    // egui derives auto widget IDs from the number of widgets created before
    // them in the parent Ui. This panel's layout changes while you drag (the
    // "Showing your corrections" / override lines appear, text wraps), which
    // made an in-flight drag's ID move to the neighbouring control. Give this
    // row (and its DragValue, whose position shifts when ↺ appears) explicit,
    // content-independent IDs so a drag always stays on the row it started on.
    let row_id = Id::unique(("negadoctor_param_row", label));
    let value_id = Id::unique(("negadoctor_param_value", label));
    ui.scope_builder(UiBuilder::new().scope_id(row_id), |ui| {
        let mut changed = false;
        let mut reset = false;
        let mut activate = false;
        let top = ui.horizontal(|ui| {
            let label_resp = ui.add(egui::Label::new(label).sense(Sense::click()));
            if label_resp.clicked() {
                activate = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(8.0);
                if show_reset && ui.small_button("↺").clicked() {
                    reset = true;
                }
                ui.scope_builder(UiBuilder::new().scope_id(value_id), |ui| {
                    let resp = ui.add(
                        egui::DragValue::new(value)
                            .speed(step)
                            .range(range.clone())
                            .max_decimals(4),
                    );
                    if resp.clicked() {
                        activate = true;
                    }
                    if resp.changed() {
                        changed = true;
                    }
                });
            });
        });
        let avail = ui.available_width();
        let old_value = *value;
        let rail_h = ui
            .text_style_height(&egui::TextStyle::Body)
            .max(ui.spacing().interact_size.y);
        let (rect, resp) = ui.allocate_exact_size(vec2(avail, rail_h), Sense::click_and_drag());
        if resp.clicked() || resp.is_pointer_button_down_on() {
            activate = true;
        }
        let handle_radius = rail_h / 2.5;
        let x0 = rect.left() + handle_radius;
        let x1 = rect.right() - handle_radius;
        // Only an actual drag changes the value; a plain press/click just arms the
        // row (egui's stock Slider jumps to the click position on press).
        if resp.dragged() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - x0) / (x1 - x0).max(1.0)).clamp(0.0, 1.0) as f64;
                let lo = *range.start();
                let hi = *range.end();
                *value = (lo + t * (hi - lo)).clamp(lo.min(hi), lo.max(hi));
            }
        }
        // Paint the rail + fill + handle in the current egui widget style.
        let painter = ui.painter();
        let rail_radius = ui.spacing().slider_rail_height * 0.5;
        let rail = Rect::from_min_max(
            pos2(rect.left(), rect.center().y - rail_radius),
            pos2(rect.right(), rect.center().y + rail_radius),
        );
        let corner = ui.visuals().widgets.inactive.corner_radius;
        painter.rect_filled(rail, corner, ui.visuals().widgets.inactive.bg_fill);
        let lo = *range.start();
        let hi = *range.end();
        let norm = if (hi - lo).abs() > 1e-12 {
            ((*value - lo) / (hi - lo)).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let cx = x0 + norm * (x1 - x0);
        if cx > rail.left() {
            let fill = Rect::from_min_max(rail.min, pos2(cx, rail.max.y));
            painter.rect_filled(fill, corner, ui.visuals().selection.bg_fill);
        }
        let vis = ui.style().interact(&resp);
        let center = pos2(cx, rect.center().y);
        let hr = handle_radius + vis.expansion;
        painter.circle_filled(center, hr, vis.bg_fill);
        painter.circle_stroke(center, hr, vis.fg_stroke);
        if *value != old_value {
            changed = true;
        }
        if armed && (top.response.hovered() || resp.hovered()) {
            let (scroll, shift) = ui.input(|i| (i.smooth_scroll_delta.y, i.modifiers.shift));
            if scroll.abs() > 0.0 {
                // A Windows wheel notch arrives as ~40 smoothed scroll points.
                let mult = if shift { 5.0 } else { 1.0 };
                let delta = (scroll as f64 / 40.0) * step * mult;
                let new = (*value + delta).clamp(*range.start(), *range.end());
                if new != *value {
                    *value = new;
                    changed = true;
                }
                ui.input_mut(|i| i.smooth_scroll_delta = Vec2::ZERO);
            }
        }
        SliderOutcome { changed, reset, activate }
    })
    .inner
}

const LEGEND_ENTRIES: &[(&str, (u8, u8, u8), &str)] = &[
    ("■", (255, 153, 0), "Film-base box (selected, key 1)"),
    ("★", (255, 215, 0), "GLOBAL film base (its frame: ★: in the strip, G)"),
    ("✓", (0, 255, 136), "Corrected position"),
    ("✕", (255, 96, 96), "Rejected outside crop (M)"),
    ("■", (68, 238, 68), "User crop (true content)"),
    ("□", (153, 153, 153), "Auto crop (crop selected)"),
    ("■", (255, 48, 48), "Clipped highlights (L)"),
    ("■", (64, 128, 255), "Clipped shadows (L)"),
];

const SHORTCUTS_TEXT: &str = "\
MOUSE
  Scroll                zoom in / out
  Drag (normal tool)    pan
  Drag with a tool      draw a crop / film-base rectangle
  Click                 place a film-base box (tool 1)

KEYS
  Space / B   next / previous image
  G           go to the film-base frame (★: in the strip)
  O           next frame whose suggested orientation the model is unsure of
  1           film base patch (drag a rectangle around the unexposed strip;
              C clears it)
  4 / 5 / 6 / 7 / 9 / 0   paper black / gamma / gloss / print exposure /
              scan exposure bias / D max (select the slider; C clears)
  8           crop: drag a rect around the true content (C clears)
  ] / [       brighter / darker (raises/lowers paper black, then re-solves
              exposure to hold the highlights)
  Ctrl+] / Ctrl+[  turn the frame 90° clockwise / counter-clockwise
  Ctrl+C / Ctrl+V  copy this frame's look (print + wb) / paste it onto
              another frame (no crop, no film base)
  C           clear the selected correction
  Adjust → Reset look on this frame / ALL frames: clear every print + wheel
              edit; crop, film base and notes stay; Z brings the look back
  S / Z       snapshot current settings / restore to snapshot
  D           compare snapshot render with the current one
  V           inverted preview / raw negative
  X           corrected render / algorithm default
  N           vignette correction on / off
  K           scanner banding fix on / off in the view
  R           review source: fitted / GT / live (review sessions)
  M           cycle analysis-crop view (tint / hide rejected)
  T           histogram on / off
  L           on-image clip overlay (red=blown, blue=crushed)
  P           display color management on / off (sRGB→monitor)
  H           hide / show markers
  F           fit to window;  + / -  zoom;  arrows pan

Corrections re-render the inversion live.
";

fn annotation_edit_state(ann: &Annotation) -> String {
    let v = serde_json::json!({
        "patch_corrections": ann.patch_corrections,
        "print_overrides": ann.print_overrides,
        "wb_overrides": ann.wb_overrides,
        "crop_correction": ann.crop_correction,
    });
    serde_json::to_string(&v).unwrap_or_default()
}

#[derive(Default)]
struct Actions {
    dirty: bool,
    reset_frame: bool,
    copy_look: bool,
    paste_look: bool,
    set_global: bool,
    clear_global: bool,
    brighten: Option<f64>,
    save_now: bool,
}

pub struct NegadoctorApp {
    session: Session,
    current: usize,
    apply_mode: bool,
    delete_enabled: bool,
    tool: Tool,
    zoom: f32,
    pan: Vec2,
    vignette_on: bool,
    banding_on: bool,
    compare_default: bool,
    view_negative: bool,
    show_markers: bool,
    lin_cache: Arc<Mutex<Option<CachedLin>>>,
    tx: Sender<RenderResult>,
    rx: Receiver<RenderResult>,
    generation: u64,
    dirty: bool,
    in_flight: bool,
    tex: Option<TextureHandle>,
    tex_turn: i32,
    tex_dims: (usize, usize),
    preview_rgb: Option<Arc<Vec<u8>>>,
    preview_dims: (usize, usize),
    hist: [[u32; 256]; 3],
    shown_params: Option<Params>,
    shown_corrected: bool,
    thumbs: HashMap<String, TextureHandle>,
    thumb_src: HashMap<String, ThumbSrc>,
    thumb_tx: Sender<ThumbResult>,
    thumb_rx: Receiver<ThumbResult>,
    thumb_generation: u64,
    thumb_gen_shared: Arc<AtomicU64>,
    show_histogram: bool,
    selected_patch: Option<String>,
    param_row_rect: Option<Rect>,
    scroll_to_param: Option<String>,
    legend_open: bool,
    shortcuts_open: bool,
    reset_look_all_confirm: Option<usize>,
    clipboard: Option<ClipLook>,
    close_dialog: bool,
    close_apply: bool,
    close_delete: bool,
    finalized: bool,
    /// Test-only hook: `NEGA_UI_AUTOCLOSE=<mode>` closes the window by itself
    /// once the first frame has rendered (mirrors Python's
    /// `CLOSE_DIALOG_AUTOCONFIRM`): "discard"/"0"/"no" = close without apply,
    /// "delete" = apply + delete temp (when allowed), anything else = apply.
    autoclose: Option<String>,
    autoclose_done: bool,
    status: String,
    pipette: Option<(u8, u8, u8)>,
    drag_start: Option<Pos2>,
    drag_now: Option<Pos2>,
    latest_error: Option<String>,
    mask_view: u8,
    show_clipping: bool,
    clip_hi_pct: f64,
    clip_lo_pct: f64,
    snapshots: HashMap<String, Snapshot>,
    compare_snapshot: bool,
    // preset / film-type re-analysis
    preset_names: Vec<String>,
    current_preset_label: String,
    exported_preset_name: Option<String>,
    /// Per-(preset label, film base) analysis cache: switching A -> B -> A
    /// serves the previous result instead of re-running the whole pipeline.
    preset_cache: HashMap<String, (Vec<ImageData>, serde_json::Value)>,
    orig_images: Vec<ImageData>,
    orig_constants: serde_json::Value,
    run_mode: bool,
    bw_mode: String,
    reanalyzing: Option<String>,
    rtx: Sender<ReanalysisOutcome>,
    rrx: Receiver<ReanalysisOutcome>,
    rprog_tx: Sender<f64>,
    rprog_rx: Receiver<f64>,
    review_prog_tx: Sender<f64>,
    review_prog_rx: Receiver<f64>,
    prog_target: f64,
    prog_display: f64,
    /// Test hook: `NEGA_UI_AUTOSWITCH_PRESET=<label>` selects that preset once
    /// the first frame has rendered (exercise the re-analysis path in tests).
    /// `NEGA_UI_TEST_REVIEW_SOURCE=<src>` switches the review source once.
    autoswitch: Option<String>,
    autoswitch_triggered: bool,
    gt_dialog: Option<GtDialog>,
    gt_roll_dialog: Option<GtRollDialog>,
    gt_roll_info: Option<String>,
    gt_edits_at_open: HashMap<String, String>,
    autosave_gt: Option<String>,
    autosave_gt_done: bool,
    autoupdate_banding: bool,
    autoupdate_done: bool,
    // monitor ICC display color management (View toggle P)
    display_cm: Option<DisplayTransform>,
    color_manage: bool,
    // calibration review mode (pre-built sessions carrying review payloads)
    review_mode: bool,
    review_source: String,
    review_default_preset: String,
    review_autosrc: Option<String>,
    review_autosrc_done: bool,
    review_session_dir: Option<PathBuf>,
    review_rolls: Vec<String>,
    review_current_roll: String,
    review_building: bool,
    review_wait_roll: Option<String>,
    review_cache: HashMap<String, (Vec<ImageData>, serde_json::Value)>,
    review_build_tx: Sender<ReviewBuildMsg>,
    review_build_rx: Receiver<ReviewBuildMsg>,
    // keep the window in front of / owned by darktable (port of Python keep_in_front)
    front: FrontKeeper,
}

/// Register system symbol fonts as fallbacks after egui's default fonts.
/// egui's built-in fonts cover Latin/Cyrillic + a few icons but not common
/// symbols (✓ ● ○ ◀ ▶ ★ ↺ ↻ ⚠ ⟳ ■ □ ✕ → ← − ° — … × ·), which used to render
/// as empty boxes. Windows' Segoe UI Symbol covers all of them; DejaVu Sans
/// and Apple Symbols cover the same ranges on Linux/macOS.
fn install_symbol_fonts(ctx: &egui::Context) {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("NEGA_UI_FONT") {
        let p = PathBuf::from(p.trim());
        if p.is_file() {
            candidates.push(p);
        }
    }
    #[cfg(target_os = "windows")]
    {
        let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".to_string());
        let dir = PathBuf::from(root).join("Fonts");
        for name in ["seguisym.ttf", "DejaVuSans.ttf", "seguiemj.ttf"] {
            let p = dir.join(name);
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        for p in [
            "/System/Library/Fonts/Apple Symbols.ttf",
            "/System/Library/Fonts/Supplemental/Apple Symbols.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
        ] {
            let p = PathBuf::from(p);
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        for p in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansSymbols2-Regular.otf",
        ] {
            let p = PathBuf::from(p);
            if p.is_file() {
                candidates.push(p);
            }
        }
    }
    let mut fonts = egui::FontDefinitions::default();
    let mut added = false;
    let mut idx = 0usize;
    for path in candidates {
        let Ok(bytes) = std::fs::read(&path) else { continue; };
        if bytes.len() < 12 {
            continue;
        }
        let magic_ok = bytes.starts_with(&[0, 1, 0, 0])
            || bytes.starts_with(b"OTTO")
            || bytes.starts_with(b"true")
            || bytes.starts_with(b"ttcf");
        if !magic_ok {
            continue;
        }
        let name = format!("nega-symbol-{idx}");
        idx += 1;
        fonts
            .font_data
            .insert(name.clone(), Arc::new(egui::FontData::from_owned(bytes)));
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            if let Some(list) = fonts.families.get_mut(&family) {
                list.push(name.clone());
            }
        }
        added = true;
    }
    if added {
        ctx.set_fonts(fonts);
    }
}

fn wheel_color(kind: &str, angle: f64, rr: f64) -> Color32 {
    let wb = params::wheel_to_wb(angle, rr, kind);
    let mx = wb[0].max(wb[1]).max(wb[2]).max(1e-9);
    let conv = |v: f64| {
        (params::linear_to_srgb_one(v / mx * 0.85) * 255.0).round().clamp(0.0, 255.0) as u8
    };
    Color32::from_rgb(conv(wb[0]), conv(wb[1]), conv(wb[2]))
}

struct WheelUnitVert {
    cos: f32,
    sin: f32,
    rr: f32,
    color: Color32,
}

struct WheelUnit {
    verts: Vec<WheelUnitVert>,
    center_color: Color32,
}

static WHEEL_UNIT_CACHE: std::sync::OnceLock<Mutex<HashMap<(String, usize, usize), Arc<WheelUnit>>>> =
    std::sync::OnceLock::new();

fn wheel_unit(kind: &str, segments: usize, rings: usize) -> Arc<WheelUnit> {
    let cache = WHEEL_UNIT_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (kind.to_string(), segments, rings);
    if let Ok(map) = cache.lock() {
        if let Some(u) = map.get(&key) {
            return u.clone();
        }
    }
    let center_color = wheel_color(kind, 0.0, 0.0);
    let mut verts = Vec::with_capacity(segments * rings);
    for i in 1..=rings {
        let rr = i as f64 / rings as f64;
        for j in 0..segments {
            let ang = j as f64 / segments as f64 * std::f64::consts::TAU;
            verts.push(WheelUnitVert {
                cos: ang.cos() as f32,
                sin: ang.sin() as f32,
                rr: rr as f32,
                color: wheel_color(kind, ang, rr),
            });
        }
    }
    let unit = Arc::new(WheelUnit { verts, center_color });
    if let Ok(mut map) = cache.lock() {
        map.insert(key, unit.clone());
    }
    unit
}

/// Paint the hue/chroma disk as a resolution-independent per-vertex-coloured
/// mesh (no fixed-resolution bitmap), so resizing the panel stays smooth.
/// The expensive per-vertex colours are computed once per (kind, segments,
/// rings) and cached: dragging a wheel no longer recomputes thousands of
/// exp/pow calls every frame.
fn paint_wheel_disk(painter: &egui::Painter, rect: Rect, kind: &str) {
    let c = rect.center();
    let radius = rect.width().min(rect.height()) * 0.5;
    let segments = ((radius * 1.5) as usize).clamp(96, 256);
    let rings = 32usize;
    let unit = wheel_unit(kind, segments, rings);
    let mut mesh = egui::Mesh::default();
    mesh.reserve_vertices(1 + segments * rings);
    mesh.reserve_triangles(segments * (1 + 2 * (rings - 1)));
    mesh.colored_vertex(c, unit.center_color);
    for v in &unit.verts {
        let rad = v.rr * radius;
        mesh.colored_vertex(pos2(c.x + v.cos * rad, c.y - v.sin * rad), v.color);
    }
    let ring_base = |i: usize, j: usize| -> u32 {
        (1 + (i - 1) * segments + (j % segments)) as u32
    };
    for j in 0..segments {
        mesh.add_triangle(0, ring_base(1, j), ring_base(1, j + 1));
    }
    for i in 1..rings {
        for j in 0..segments {
            let a = ring_base(i, j);
            let b = ring_base(i + 1, j);
            let c2 = ring_base(i, j + 1);
            let d = ring_base(i + 1, j + 1);
            mesh.add_triangle(a, b, c2);
            mesh.add_triangle(b, d, c2);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
}

impl NegadoctorApp {
    pub fn new(cc: &eframe::CreationContext<'_>, session: Session, apply_mode: bool, choose_dir: bool) -> Self {
        install_symbol_fonts(&cc.egui_ctx);
        let (tx, rx) = channel();
        let (thumb_tx, thumb_rx) = channel();
        let (rtx, rrx) = channel();
        let (rprog_tx, rprog_rx) = channel();
        let (review_prog_tx, review_prog_rx) = channel();
        let initial = session
            .global_base_override()
            .and_then(|(src, _)| session.images.iter().position(|i| i.stem == src))
            .or_else(|| {
                session.images.iter().find_map(|i| {
                    i.film_base
                        .get("global_winner_stem")
                        .and_then(|v| v.as_str())
                        .and_then(|stem| session.images.iter().position(|x| x.stem == stem))
                })
            })
            .or_else(|| {
                session.images.iter().position(|im| {
                    im.film_base
                        .get("is_global_winner")
                        .and_then(|b| b.as_bool())
                        .unwrap_or(false)
                })
            })
            .unwrap_or(0);
        let delete_enabled = apply_mode && !choose_dir;
        let n_images = session.images.len();
        let dir_display = session.dir.display().to_string();
        let (review_build_tx, review_build_rx) = channel();
        let mut session = session;
        let review_meta: Option<serde_json::Value> = std::fs::read_to_string(session.dir.join("review_meta.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok());
        let review_session_dir = review_meta
            .as_ref()
            .and_then(|m| m.get("session_dir"))
            .and_then(|v| v.as_str())
            .map(PathBuf::from);
        let review_rolls: Vec<String> = review_meta
            .as_ref()
            .and_then(|m| m.get("rolls"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        let review_current_roll = review_meta
            .as_ref()
            .and_then(|m| m.get("current_roll"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| review_rolls.first().cloned())
            .unwrap_or_default();
        let review_mode = review_meta.is_some() || session.images.iter().any(|im| {
            im.raw.get("review").map(|r| r.is_object()).unwrap_or(false)
        });
        let review_default_preset = std::env::var("NEGA_PRESET")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "default".to_string());
        if review_mode {
            for img in session.images.iter_mut() {
                if let Some(rev) = img.raw.get_mut("review").and_then(|r| r.as_object_mut()) {
                    if let Some(live) = rev.get("live").cloned() {
                        if !live.is_null() && !rev.contains_key("live_default") {
                            rev.insert("live_default".into(), live);
                        }
                    }
                }
            }
        }
        let exported_preset_name = session.images.first().and_then(|im| im.preset_label());
        let current_preset_label = if review_mode {
            review_default_preset.clone()
        } else {
            exported_preset_name.clone().unwrap_or_else(|| AS_EXPORTED.to_string())
        };
        let orig_images = session.images.clone();
        let orig_constants = session.constants.clone();
        let run_mode = !choose_dir && !session.read_only;
        let bw_mode = session.bw_mode.clone();
        let preset_names = pipeline::list_preset_names();
        let display_cm = display_icc::build_display_transform();
        let color_manage = display_cm.is_some();
        let front = FrontKeeper::new(cc);
        let gt_edits_at_open: HashMap<String, String> = if session.gt_source.is_some() {
            session.annotations.iter().map(|(s, a)| (s.clone(), annotation_edit_state(a))).collect()
        } else {
            HashMap::new()
        };
        let mut app = Self {
            session,
            current: initial,
            apply_mode,
            delete_enabled,
            tool: Tool::None,
            zoom: 1.0,
            pan: Vec2::ZERO,
            vignette_on: true,
            banding_on: true,
            compare_default: false,
            view_negative: false,
            show_markers: true,
            lin_cache: Arc::new(Mutex::new(None)),
            tx,
            rx,
            generation: 0,
            dirty: true,
            in_flight: false,
            tex: None,
            tex_turn: -99,
            tex_dims: (0, 0),
            preview_rgb: None,
            preview_dims: (0, 0),
            hist: [[0; 256]; 3],
            shown_params: None,
            shown_corrected: false,
            thumbs: HashMap::new(),
            thumb_src: HashMap::new(),
            thumb_tx,
            thumb_rx,
            thumb_generation: 0,
            thumb_gen_shared: Arc::new(AtomicU64::new(0)),
            show_histogram: true,
            selected_patch: None,
            param_row_rect: None,
            scroll_to_param: None,
            legend_open: false,
            shortcuts_open: false,
            reset_look_all_confirm: None,
            clipboard: None,
            close_dialog: false,
            close_apply: apply_mode,
            close_delete: false,
            finalized: false,
            autoclose: std::env::var("NEGA_UI_AUTOCLOSE")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty()),
            autoclose_done: false,
            status: String::new(),
            pipette: None,
            drag_start: None,
            drag_now: None,
            latest_error: None,
            mask_view: 0,
            show_clipping: false,
            clip_hi_pct: 0.0,
            clip_lo_pct: 0.0,
            snapshots: HashMap::new(),
            compare_snapshot: false,
            preset_names,
            current_preset_label,
            exported_preset_name,
            preset_cache: HashMap::new(),
            orig_images,
            orig_constants,
            run_mode,
            bw_mode,
            reanalyzing: None,
            rtx,
            rrx,
            rprog_tx,
            rprog_rx,
            review_prog_tx,
            review_prog_rx,
            prog_target: 0.0,
            prog_display: 0.0,
            autoswitch: std::env::var("NEGA_UI_AUTOSWITCH_PRESET")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty() && s != "-"),
            autoswitch_triggered: false,
            gt_dialog: None,
            gt_roll_dialog: None,
            gt_roll_info: None,
            gt_edits_at_open,
            autosave_gt: std::env::var("NEGA_UI_TEST_SAVE_GT")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            autosave_gt_done: false,
            autoupdate_banding: std::env::var("NEGA_UI_TEST_UPDATE_BANDING")
                .map(|v| !v.trim().is_empty() && v.trim() != "0")
                .unwrap_or(false),
            autoupdate_done: false,
            display_cm,
            color_manage,
            review_mode,
            review_source: "fitted".to_string(),
            review_default_preset,
            review_autosrc: std::env::var("NEGA_UI_TEST_REVIEW_SOURCE")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty() && s != "-"),
            review_autosrc_done: false,
            review_session_dir,
            review_rolls,
            review_current_roll,
            review_building: false,
            review_wait_roll: None,
            review_cache: HashMap::new(),
            review_build_tx,
            review_build_rx,
            front,
        };
        if app.review_mode && !app.session.images.is_empty() {
            app.apply_review_source(None);
        } else if app.review_mode && !app.review_current_roll.is_empty() {
            let rid = app.review_current_roll.clone();
            app.start_review_roll_build(rid);
        }
        if n_images == 0 {
            app.status = "No frames in session".into();
        } else {
            app.status = format!("Opened {} ({} frame(s))", dir_display, n_images);
        }
        if apply_mode {
            app.status.push_str(" - annotate, then Close to apply");
        }
        if app.session.read_only {
            app.status.push_str(" - saved GT session: edits stay in a temp working copy");
        }
        // Seed the preset cache under the preset that produced the loaded
        // images (Python's `_seed_preset_cache`), so selecting that preset by
        // name is an instant hit. Review sessions start with an empty cache
        // (their dropdown drives the 'live' payload, not the fitted export).
        if !app.review_mode && !app.session.images.is_empty() {
            let effective = app
                .exported_preset_name
                .clone()
                .unwrap_or_else(|| pipeline::active_preset_name());
            if effective != AS_EXPORTED {
                let base = images_base(&app.session.images);
                let key = analysis_cache_key(&effective, base.as_ref());
                app.preset_cache.insert(
                    key,
                    (app.session.images.clone(), app.session.constants.clone()),
                );
            }
        }
        if !app.session.images.is_empty() {
            app.start_thumbnails(&cc.egui_ctx);
        }
        app
    }

    /// Start background thumbnail renders for every frame (Python's
    /// `load_thumbnails_batched`): sequential decode/invert on one worker so
    /// the strip fills in without waiting for each frame to be visited.
    fn start_thumbnails(&mut self, ctx: &egui::Context) {
        self.cancel_thumbnails();
        let mut jobs: Vec<ThumbJob> = Vec::new();
        for img in &self.session.images {
            let Some(path) = img.negative_path.clone() else { continue; };
            let Some(params) = img.params.clone() else { continue; };
            let bands = if img.banding.is_empty() {
                Vec::new()
            } else {
                banding::frame_bands(&img.banding, self.session.pattern_strength(img))
            };
            jobs.push(ThumbJob {
                stem: img.stem.clone(),
                path,
                vignette: img.vignette.clone(),
                bands,
                params,
            });
        }
        if jobs.is_empty() {
            return;
        }
        let generation = self.thumb_generation;
        let tx = self.thumb_tx.clone();
        let worker_ctx = ctx.clone();
        let gen_shared = self.thumb_gen_shared.clone();
        std::thread::spawn(move || {
            for job in jobs {
                if gen_shared.load(Ordering::SeqCst) != generation {
                    break;
                }
                if let Some(res) = render_thumb_job(generation, job) {
                    let _ = tx.send(res);
                    worker_ctx.request_repaint();
                }
            }
        });
    }

    fn cancel_thumbnails(&mut self) {
        self.thumb_generation += 1;
        self.thumb_gen_shared.store(self.thumb_generation, Ordering::SeqCst);
        self.thumbs.clear();
        self.thumb_src.clear();
    }

    fn set_thumb_source(&mut self, ctx: &egui::Context, stem: &str, w: usize, h: usize, rgb: Vec<u8>) {
        self.thumb_src.insert(
            stem.to_string(),
            ThumbSrc { w, h, rgb: Arc::new(rgb) },
        );
        self.refresh_thumb_texture(ctx, stem);
    }

    fn refresh_thumb_texture(&mut self, ctx: &egui::Context, stem: &str) {
        let Some(src) = self.thumb_src.get(stem).cloned() else { return; };
        let turn = self
            .session
            .images
            .iter()
            .find(|i| i.stem == stem)
            .map(|i| self.session.turn_of(i))
            .unwrap_or(0);
        let (sturned, stw, sth) = orientation::turn_rgb8(&src.rgb, src.w, src.h, turn);
        let scm = self.display_bytes(&sturned);
        let simg = ColorImage::from_rgb([stw, sth], &scm);
        let name = format!("thumb_{}", stem);
        match self.thumbs.get_mut(stem) {
            Some(t) => t.set(simg, TextureOptions::LINEAR),
            None => {
                let tex = ctx.load_texture(name, simg, TextureOptions::LINEAR);
                self.thumbs.insert(stem.to_string(), tex);
            }
        }
    }

    fn refresh_all_thumb_textures(&mut self, ctx: &egui::Context) {
        let stems: Vec<String> = self.thumb_src.keys().cloned().collect();
        for stem in stems {
            self.refresh_thumb_texture(ctx, &stem);
        }
    }

    fn poll_thumbs(&mut self, ctx: &egui::Context) {
        while let Ok(res) = self.thumb_rx.try_recv() {
            if res.generation != self.thumb_generation {
                continue;
            }
            // A frame's own render (which may carry corrections) wins over the
            // plain auto thumbnail from the batch loader.
            if self.thumb_src.contains_key(&res.stem) {
                continue;
            }
            self.set_thumb_source(ctx, &res.stem, res.w, res.h, res.rgb);
        }
    }

    fn display_bytes(&self, rgb: &[u8]) -> Vec<u8> {
        let mut v = rgb.to_vec();
        if self.color_manage {
            if let Some(t) = self.display_cm.as_ref() {
                t.apply_rgb(&mut v);
            }
        }
        v
    }

    fn cur_img(&self) -> &ImageData {
        &self.session.images[self.current]
    }
    fn cur_ann(&self) -> Annotation {
        self.session
            .annotations
            .get(&self.cur_img().stem)
            .cloned()
            .unwrap_or_default()
    }
    fn cur_turn(&self) -> i32 {
        if self.session.images.is_empty() { return 0; }
        self.session.turn_of(self.cur_img())
    }

    fn recompute_hist(&mut self) {
        let mut hist = [[0u32; 256]; 3];
        self.clip_hi_pct = 0.0;
        self.clip_lo_pct = 0.0;
        let Some(rgb) = self.preview_rgb.clone() else { self.hist = hist; return; };
        let (pw, ph) = self.preview_dims;
        if pw == 0 || ph == 0 || self.session.images.is_empty() {
            self.hist = hist;
            return;
        }
        let img = self.cur_img().clone();
        let ann = self.cur_ann();
        let (iw, ih) = (img.width.max(1) as f64, img.height.max(1) as f64);
        let border = img.border.map(|[l, t, r, b]| {
            [l / iw, t / ih, (img.width as f64 - l - r) / iw, (img.height as f64 - t - b) / ih]
        });
        let crop = ann.crop_correction.map(|[x, y, w, h]| [x / iw, y / ih, w / iw, h / ih]);
        let restrict = self.mask_view == 2;
        let mut total: u64 = 0;
        let mut hi: u64 = 0;
        let mut lo: u64 = 0;
        for y in 0..ph {
            let fy = (y as f64 + 0.5) / ph as f64;
            for x in 0..pw {
                if restrict {
                    let fx = (x as f64 + 0.5) / pw as f64;
                    let keep = match crop {
                        Some([cx, cy, cw, ch]) => fx >= cx && fx < cx + cw && fy >= cy && fy < cy + ch,
                        None => match border {
                            Some([bx, by, bw, bh]) => fx >= bx && fx < bx + bw && fy >= by && fy < by + bh,
                            None => true,
                        },
                    };
                    if !keep {
                        continue;
                    }
                }
                let i = (y * pw + x) * 3;
                let r = rgb[i];
                let g = rgb[i + 1];
                let b = rgb[i + 2];
                hist[0][r as usize] += 1;
                hist[1][g as usize] += 1;
                hist[2][b as usize] += 1;
                total += 1;
                if r == 255 || g == 255 || b == 255 {
                    hi += 1;
                }
                if r == 0 && g == 0 && b == 0 {
                    lo += 1;
                }
            }
        }
        self.hist = hist;
        if total > 0 {
            self.clip_hi_pct = hi as f64 / total as f64 * 100.0;
            self.clip_lo_pct = lo as f64 / total as f64 * 100.0;
        }
    }

    fn take_snapshot(&mut self) {
        if self.session.images.is_empty() { return; }
        let img = self.cur_img().clone();
        let ann = self.cur_ann();
        let mut fields = Annotation::default();
        fields.patch_corrections = ann.patch_corrections.clone();
        fields.print_overrides = ann.print_overrides.clone();
        fields.wb_overrides = ann.wb_overrides.clone();
        fields.crop_correction = ann.crop_correction;
        fields.patch_notes = ann.patch_notes.clone();
        let params = if self.compare_snapshot {
            let full = self.cached_full_for_current();
            session::corrected_params_for(&img, &ann, full.as_deref(), None)
                .or_else(|| img.params.clone())
        } else {
            self.shown_params.clone().or_else(|| img.params.clone())
        };
        self.snapshots.insert(img.stem.clone(), Snapshot { fields, params });
        self.compare_snapshot = false;
        self.status = format!("Snapshot saved for {}", img.stem);
    }

    fn restore_snapshot(&mut self, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        let stem = self.cur_img().stem.clone();
        let Some(snap) = self.snapshots.get(&stem).cloned() else {
            self.status = "No snapshot for this frame yet - press S first".into();
            return;
        };
        let mut ann = self.cur_ann();
        ann.patch_corrections = snap.fields.patch_corrections;
        ann.print_overrides = snap.fields.print_overrides;
        ann.wb_overrides = snap.fields.wb_overrides;
        ann.crop_correction = snap.fields.crop_correction;
        ann.patch_notes = snap.fields.patch_notes;
        self.session.annotations.insert(stem.clone(), ann);
        self.save_current_annotations();
        self.compare_snapshot = false;
        self.trigger_render();
        self.rebuild_turn_texture(ctx);
        self.status = format!("Restored {stem} to its snapshot");
    }

    fn toggle_snapshot_compare(&mut self) {
        if self.session.images.is_empty() { return; }
        let stem = self.cur_img().stem.clone();
        let Some(snap) = self.snapshots.get(&stem) else {
            self.status = "No snapshot for this frame yet - press S first".into();
            return;
        };
        if snap.params.is_none() {
            self.status = "This frame's snapshot has no render".into();
            return;
        }
        self.compare_default = false;
        self.compare_snapshot = !self.compare_snapshot;
        self.trigger_render();
        self.status = if self.compare_snapshot {
            format!("{stem}: showing the snapshot")
        } else {
            format!("{stem}: showing live")
        };
    }

    fn trigger_render(&mut self) {
        self.dirty = true;
        self.generation += 1;
    }

    fn spawn_render(&mut self) {
        if self.session.images.is_empty() { return; }
        let img = self.cur_img().clone();
        let ann = self.cur_ann();
        let generation = self.generation;
        let vignette_on = self.vignette_on;
        let banding_on = self.banding_on;
        let compare_default = self.compare_default;
        let view_negative = self.view_negative;
        let cache = self.lin_cache.clone();
        let tx = self.tx.clone();
        let active_base = self.session.global_base_override().map(|(_, gb)| gb);
        let snapshot_params = if self.compare_snapshot {
            self.snapshots.get(&self.cur_img().stem).and_then(|s| s.params.clone())
        } else {
            None
        };
        self.dirty = false;
        self.in_flight = true;
        std::thread::spawn(move || {
            let result = render_job(
                generation, img, ann, vignette_on, banding_on, compare_default, view_negative, cache,
                active_base, snapshot_params,
            );
            let _ = tx.send(result);
        });
    }

    fn poll_results(&mut self, ctx: &egui::Context) {
        let mut got = false;
        while let Ok(res) = self.rx.try_recv() {
            got = true;
            self.in_flight = false;
            if res.generation != self.generation || self.session.images.is_empty() || res.stem != self.cur_img().stem {
                continue;
            }
            if let Some(e) = &res.error {
                self.latest_error = Some(e.clone());
                self.status = format!("Render failed: {}", e);
            } else {
                self.latest_error = None;
            }
            // main texture (turned), decorated for the analysis-crop view / clip overlay
            let turn = self.cur_turn();
            let img = self.cur_img().clone();
            let ann = self.cur_ann();
            let decorated: Option<Vec<u8>> = if self.mask_view != 0 || self.show_clipping {
                let mut arr = (*res.rgb).clone();
                let (pw, ph) = (res.w, res.h);
                let (iw, ih) = (img.width.max(1) as f64, img.height.max(1) as f64);
                let auto_border = img.border.map(|[l, t, r, b]| {
                    [l / iw, t / ih, (img.width as f64 - l - r) / iw, (img.height as f64 - t - b) / ih]
                });
                let crop = ann.crop_correction.map(|[x, y, w, h]| {
                    [x / iw, y / ih, w / iw, h / ih]
                });
                for y in 0..ph {
                    let fy = (y as f64 + 0.5) / ph as f64;
                    for x in 0..pw {
                        let fx = (x as f64 + 0.5) / pw as f64;
                        let i = (y * pw + x) * 3;
                        let orig = [arr[i], arr[i + 1], arr[i + 2]];
                        let inside_auto = match auto_border {
                            Some([bx, by, bw, bh]) => fx >= bx && fx < bx + bw && fy >= by && fy < by + bh,
                            None => true,
                        };
                        let keep = if self.mask_view == 2 {
                            match crop {
                                Some([cx, cy, cw, ch]) => fx >= cx && fx < cx + cw && fy >= cy && fy < cy + ch,
                                None => inside_auto,
                            }
                        } else {
                            true
                        };
                        let mut hi = self.show_clipping
                            && (orig[0] == 255 || orig[1] == 255 || orig[2] == 255);
                        let mut lo = self.show_clipping
                            && (orig[0] == 0 && orig[1] == 0 && orig[2] == 0);
                        if self.mask_view == 1 && !inside_auto {
                            let f = 110.0f32 / 255.0;
                            let tint = [255.0f32, 60.0, 60.0];
                            for c in 0..3 {
                                arr[i + c] = (orig[c] as f32 * (1.0 - f) + tint[c] * f).max(0.0).min(255.0) as u8;
                            }
                        } else if self.mask_view == 2 && !keep {
                            arr[i] = 0;
                            arr[i + 1] = 0;
                            arr[i + 2] = 0;
                            hi = false;
                            lo = false;
                        }
                        if hi {
                            arr[i] = 255;
                            arr[i + 1] = 0;
                            arr[i + 2] = 0;
                        } else if lo {
                            arr[i] = 40;
                            arr[i + 1] = 90;
                            arr[i + 2] = 255;
                        }
                    }
                }
                Some(arr)
            } else {
                None
            };
            let display: &[u8] = decorated.as_deref().unwrap_or(&res.rgb);
            let (tdata, tw, th) = orientation::turn_rgb8(display, res.w, res.h, turn);
            let cmdata = self.display_bytes(&tdata);
            let img = ColorImage::from_rgb([tw, th], &cmdata);
            match &mut self.tex {
                Some(t) if self.tex_dims == (tw, th) => {
                    t.set(img, TextureOptions::LINEAR);
                }
                _ => {
                    self.tex = Some(ctx.load_texture("main_image", img, TextureOptions::LINEAR));
                }
            }
            self.tex_dims = (tw, th);
            self.tex_turn = turn;
            self.preview_rgb = Some(res.rgb.clone());
            self.preview_dims = (res.w, res.h);
            self.shown_params = res.params.clone();
            self.shown_corrected = res.corrected;
            // histogram + clip stats (content-only in hide-rejected mode)
            self.recompute_hist();
            // thumbnail for this frame
            let twt = 160usize;
            let tht = ((res.h.max(1) as f64) * twt as f64 / res.w.max(1) as f64).round().max(1.0) as usize;
            let small = imageio::downscale_rgb8(&res.rgb, res.w, res.h, twt, tht);
            self.set_thumb_source(ctx, &res.stem, twt, tht, small);
        }
        if got && self.dirty && !self.in_flight {
            self.spawn_render();
        }
        if self.in_flight {
            ctx.request_repaint_after(std::time::Duration::from_millis(30));
        }
    }

    fn rebuild_turn_texture(&mut self, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        let turn = self.cur_turn();
        if self.tex_turn == turn { return; }
        if let Some(rgb) = self.preview_rgb.clone() {
            let (pw, ph) = self.preview_dims;
            let (tdata, tw, th) = orientation::turn_rgb8(&rgb, pw, ph, turn);
            let cmdata = self.display_bytes(&tdata);
            let img = ColorImage::from_rgb([tw, th], &cmdata);
            self.tex = Some(ctx.load_texture("main_image", img, TextureOptions::LINEAR));
            self.tex_dims = (tw, th);
            self.tex_turn = turn;
        }
        // refresh thumbnail too (from its stored source, re-turned)
        let stem = self.cur_img().stem.clone();
        self.refresh_thumb_texture(ctx, &stem);
    }

    fn cached_full_for_current(&self) -> Option<Arc<LoadedFrame>> {
        if self.session.images.is_empty() { return None; }
        let img = self.cur_img();
        let strength = self.session.pattern_strength(img);
        let bits = strength.to_bits();
        let guard = self.lin_cache.lock().ok()?;
        let c = guard.as_ref()?;
        if c.stem == img.stem && c.vignette_on == self.vignette_on && c.banding_on == self.banding_on && c.strength_bits == bits {
            Some(c.full.clone())
        } else {
            None
        }
    }

    fn cached_preview_for_current(&self) -> Option<(Arc<Vec<f32>>, usize, usize)> {
        if self.session.images.is_empty() { return None; }
        let img = self.cur_img();
        let strength = self.session.pattern_strength(img);
        let bits = strength.to_bits();
        let guard = self.lin_cache.lock().ok()?;
        let c = guard.as_ref()?;
        if c.stem == img.stem && c.vignette_on == self.vignette_on && c.banding_on == self.banding_on && c.strength_bits == bits {
            Some((c.preview.clone(), c.pw, c.ph))
        } else {
            None
        }
    }

    fn save_current_annotations(&mut self) {
        if self.session.images.is_empty() { return; }
        let img = self.cur_img().clone();
        let needs_lin = self.session.needs_lin_for(&img);
        let lin = if needs_lin { self.cached_full_for_current() } else { None };
        if needs_lin && lin.is_none() {
            // load synchronously so the record is exact
            if let Some(l) = self.session.load_lin(&img, true, true) {
                let _ = self.session.save_annotations(&img, Some(&l));
                return;
            }
        }
        if let Err(e) = self.session.save_annotations(&img, lin.as_deref()) {
            self.status = format!("Save failed: {}", e);
        }
    }

    fn select_frame(&mut self, ctx: &egui::Context, idx: usize) {
        if idx >= self.session.images.len() || idx == self.current { return; }
        self.save_current_annotations();
        self.current = idx;
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
        self.tool = Tool::None;
        self.drag_start = None;
        self.drag_now = None;
        self.tex = None;
        self.tex_turn = -99;
        self.preview_rgb = None;
        self.preview_dims = (0, 0);
        self.shown_params = None;
        self.shown_corrected = false;
        self.hist = [[0; 256]; 3];
        if !self.session.images.is_empty() && !self.snapshots.contains_key(&self.cur_img().stem) {
            self.compare_snapshot = false;
        }
        self.generation += 1;
        self.dirty = true;
        ctx.request_repaint();
    }

    fn invalidate_render(&mut self) {
        self.tex = None;
        self.tex_turn = -99;
        self.preview_rgb = None;
        self.preview_dims = (0, 0);
        self.shown_params = None;
        self.shown_corrected = false;
        self.hist = [[0; 256]; 3];
        self.cancel_thumbnails();
        if let Ok(mut g) = self.lin_cache.lock() {
            *g = None;
        }
        self.generation += 1;
        self.in_flight = false;
        self.dirty = true;
    }

    fn apply_review_source(&mut self, ctx: Option<&egui::Context>) {
        if !self.review_mode {
            return;
        }
        let src_name = self.review_source.clone();
        for img in self.session.images.iter_mut() {
            let (kind, payload) = {
                let Some(rev) = img.raw.get("review").and_then(|r| r.as_object()) else { continue; };
                let src = rev
                    .get(&src_name)
                    .filter(|v| !v.is_null())
                    .or_else(|| rev.get("fitted").filter(|v| !v.is_null()));
                let Some(src) = src else { continue; };
                let kind = img
                    .raw
                    .get("review_kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                (kind, src.clone())
            };
            match kind.as_str() {
                "inversion" => {
                    if let Some(pv) = payload.get("params").filter(|v| v.is_object()) {
                        if let Ok(p) = serde_json::from_value::<Params>(pv.clone()) {
                            img.set_params(&p);
                        }
                    }
                    if let Some(hex) = payload.get("params_hex").and_then(|v| v.as_str()) {
                        if let Some(obj) = img.raw.as_object_mut() {
                            obj.insert("params_hex".into(), serde_json::json!(hex));
                        }
                    }
                }
                "crop" => {
                    if let Some(arr) = payload.get("border").and_then(|v| v.as_array()) {
                        let vals: Vec<f64> = arr.iter().filter_map(|x| x.as_f64()).collect();
                        if vals.len() >= 4 {
                            let b = [vals[0], vals[1], vals[2], vals[3]];
                            img.border = Some(b);
                            if let Some(obj) = img.raw.as_object_mut() {
                                obj.insert("border".into(), serde_json::json!(b));
                            }
                        }
                    }
                }
                "vignette" => {
                    let v = payload.get("vignette").cloned().unwrap_or(serde_json::Value::Null);
                    img.vignette = if v.is_null() {
                        None
                    } else {
                        serde_json::from_value::<params::Vignette>(v.clone()).ok()
                    };
                    if let Some(obj) = img.raw.as_object_mut() {
                        obj.insert("vignette".into(), v);
                    }
                }
                _ => {}
            }
        }
        if let Some(ctx) = ctx {
            self.invalidate_render();
            self.start_thumbnails(ctx);
            ctx.request_repaint();
        }
    }

    fn review_sources_for_current(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        if let Some(img) = self.session.images.get(self.current) {
            if let Some(rev) = img.raw.get("review").and_then(|r| r.as_object()) {
                for s in ["fitted", "gt", "live"] {
                    if rev.get(s).map(|v| !v.is_null()).unwrap_or(false) {
                        out.push(s);
                    }
                }
            }
        }
        if out.is_empty() {
            out = vec!["fitted", "gt", "live"];
        }
        out
    }

    fn set_review_source(&mut self, src: &str, ctx: &egui::Context) {
        if !self.review_mode {
            self.status = "Not reviewing a calibration session (open one via run_calibration.py --review).".into();
            return;
        }
        self.review_source = src.to_string();
        self.apply_review_source(Some(ctx));
        self.status = format!("Review source: {}", src.to_uppercase());
    }

    fn toggle_review_source(&mut self, ctx: &egui::Context) {
        if !self.review_mode {
            self.status = "Not reviewing a calibration session (open one via run_calibration.py --review).".into();
            return;
        }
        let order = self.review_sources_for_current();
        let cur = order
            .iter()
            .position(|s| *s == self.review_source.as_str())
            .unwrap_or(0);
        let next = order[(cur + 1) % order.len()];
        self.set_review_source(next, ctx);
    }

    fn select_review_preset(&mut self, name: String, ctx: &egui::Context) {
        if name == self.review_default_preset || name == AS_EXPORTED {
            let mut any = false;
            for img in self.session.images.iter_mut() {
                if let Some(rev) = img.raw.get_mut("review").and_then(|r| r.as_object_mut()) {
                    if let Some(ld) = rev.get("live_default").cloned() {
                        if !ld.is_null() {
                            rev.insert("live".into(), ld);
                            any = true;
                        }
                    }
                }
            }
            self.current_preset_label = name;

            if self.review_source == "live" && any {
                self.apply_review_source(Some(ctx));
            } else {
                ctx.request_repaint();
            }
            self.status = format!("Live source preset: {}", self.review_default_preset);
            return;
        }
        self.start_reanalysis(ctx, name, false, self.bw_mode.clone(), false);
    }

    fn start_review_roll_build(&mut self, roll_id: String) {
        if self.review_building {
            self.review_wait_roll = Some(roll_id);
            return;
        }
        let Some(session_dir) = self.review_session_dir.clone() else {
            self.status = "Can't build a review roll: no calibration session dir recorded.".into();
            return;
        };
        let review_dir = self.session.dir.clone();
        let tx = self.review_build_tx.clone();
        let rid = roll_id.clone();
        while self.review_prog_rx.try_recv().is_ok() {}
        if self.reanalyzing.is_none() {
            self.prog_target = 0.0;
            self.prog_display = 0.0;
        }
        self.review_building = true;
        self.review_wait_roll = Some(rid.clone());
        self.status = format!("Analyzing roll {rid}...");
        let ptx = self.review_prog_tx.clone();
        std::thread::spawn(move || {
            let cb = Arc::new(move |pct: f64| {
                let _ = ptx.send(pct);
            });
            let result = review_build::build_roll_review(&session_dir, &rid, &review_dir, Some(cb))
                .map_err(|e| format!("{e:#}"))
                .and_then(|opt| match opt {
                    None => Ok(None),
                    Some(_) => session::load_debug_dir(&review_dir)
                        .map(|(imgs, consts)| Some((imgs, consts)))
                        .map_err(|e| format!("{e:#}")),
                });
            let _ = tx.send(ReviewBuildMsg { roll_id: rid, result });
        });
    }

    fn install_review_roll(
        &mut self,
        roll_id: &str,
        mut images: Vec<ImageData>,
        consts: serde_json::Value,
        ctx: &egui::Context,
    ) {
        for img in images.iter_mut() {
            if let Some(rev) = img.raw.get_mut("review").and_then(|r| r.as_object_mut()) {
                if let Some(live) = rev.get("live").cloned() {
                    if !live.is_null() && !rev.contains_key("live_default") {
                        rev.insert("live_default".into(), live);
                    }
                }
            }
        }
        self.session.images = images;
        self.session.constants = consts;
        self.session.annotations.clear();
        self.current = 0;
        self.snapshots.clear();
        self.preset_cache.clear();
        self.review_source = "fitted".to_string();
        self.review_current_roll = roll_id.to_string();
        self.current_preset_label = self.review_default_preset.clone();
        self.exported_preset_name = self.session.images.first().and_then(|im| im.preset_label());
        self.orig_images = self.session.images.clone();
        self.orig_constants = self.session.constants.clone();
        self.gt_edits_at_open.clear();
        self.apply_review_source(None);
        self.invalidate_render();
        self.start_thumbnails(ctx);
        self.status = format!(
            "Reviewing roll {} ({} frame(s))",
            roll_id,
            self.session.images.len()
        );
        ctx.request_repaint();
    }

    fn poll_review_build(&mut self, ctx: &egui::Context) {
        let mut msgs: Vec<ReviewBuildMsg> = Vec::new();
        while let Ok(m) = self.review_build_rx.try_recv() {
            msgs.push(m);
        }
        for m in msgs {
            self.review_building = false;
            let was_wait = self.review_wait_roll.as_deref() == Some(m.roll_id.as_str());
            if was_wait {
                self.review_wait_roll = None;
            }
            match m.result {
                Err(e) => {
                    self.status = format!("Roll '{}' build failed: {e}", m.roll_id);
                }
                Ok(None) => {
                    self.status = format!("Roll '{}' has no local source images.", m.roll_id);
                }
                Ok(Some((imgs, consts))) => {
                    self.review_cache.insert(m.roll_id.clone(), (imgs.clone(), consts.clone()));
                    if was_wait || self.review_current_roll == m.roll_id {
                        self.install_review_roll(&m.roll_id, imgs, consts, ctx);
                    }
                }
            }
            if let Some(next) = self.review_wait_roll.clone() {
                if next != m.roll_id {
                    self.start_review_roll_build(next);
                }
            }
        }
    }

    fn select_review_roll(&mut self, roll_id: String, ctx: &egui::Context) {
        if roll_id == self.review_current_roll && !self.session.images.is_empty() {
            return;
        }
        if let Some((imgs, consts)) = self.review_cache.get(&roll_id).cloned() {
            self.install_review_roll(&roll_id, imgs, consts, ctx);
            return;
        }
        self.start_review_roll_build(roll_id);
    }

    fn start_reanalysis(
        &mut self,
        ctx: &egui::Context,
        label: String,
        force_run: bool,
        bw_mode: String,
        intent_banding: bool,
    ) {
        if self.reanalyzing.is_some() || self.session.images.is_empty() { return; }
        let is_exported = label == AS_EXPORTED;
        let frozen = reanalyze::frozen_kinds(&self.session);
        let looks_frozen = frozen.contains("film_base") || frozen.contains("look");
        let base_override = if looks_frozen {
            reanalyze::approved_base_override(&self.session)
        } else {
            reanalyze::override_for_analysis(&self.session)
        };
        if looks_frozen && base_override.is_none() {
            self.status = "Can't switch the preset here: this ground-truth session's stored settings don't say which film base you approved, so the new analysis couldn't keep it.".into();
            return;
        }
        let actual_preset = if is_exported {
            if force_run {
                Some(self.exported_preset_name.clone().unwrap_or_else(|| "default".to_string()))
            } else {
                self.exported_preset_name.clone()
            }
        } else {
            Some(label.clone())
        };
        let pin = if looks_frozen && self.session.global_base_override().is_none() {
            reanalyze::approved_base_override(&self.session)
        } else {
            None
        };
        let cache_key = analysis_cache_key(&label, base_override.as_ref());
        if !intent_banding {
            // "(as exported)" with the base it was exported under: pristine export.
            if is_exported && !force_run {
                let orig_base = images_base(&self.orig_images);
                if same_base_val(orig_base.as_ref(), base_override.as_ref()) {
                    let capture = if frozen.is_empty() {
                        None
                    } else {
                        Some(reanalyze::capture_gt(&self.session, &frozen, pin, None))
                    };
                    let o = ReanalysisOutcome {
                        label,
                        actual_preset,
                        bw_mode,
                        result: Ok((self.orig_images.clone(), self.orig_constants.clone())),
                        capture,
                        frozen,
                        intent_banding,
                        cache_key: None,
                    };
                    self.apply_reanalysis_result(ctx, o);
                    return;
                }
            }
            // Already analyzed this (preset, film base) in this window: instant.
            if let Some((imgs, consts)) = self.preset_cache.get(&cache_key).cloned() {
                let capture = if frozen.is_empty() {
                    None
                } else {
                    Some(reanalyze::capture_gt(&self.session, &frozen, pin, None))
                };
                let o = ReanalysisOutcome {
                    label,
                    actual_preset,
                    bw_mode,
                    result: Ok((imgs, consts)),
                    capture,
                    frozen,
                    intent_banding,
                    cache_key: None,
                };
                self.apply_reanalysis_result(ctx, o);
                return;
            }
        }
        // Update scanner banding fix: a preset switch whose look comes from the
        // SAVED session's `shown` record on frames not edited in this window.
        let saved_look: Option<HashMap<String, Params>> = if intent_banding
            && frozen.contains("look")
            && self.session.gt_source.is_some()
        {
            let mut m: HashMap<String, Params> = HashMap::new();
            if let Some(src) = self.session.gt_source.as_ref() {
                for img in &self.session.images {
                    let unchanged = self
                        .session
                        .annotations
                        .get(&img.stem)
                        .map(|a| {
                            self.gt_edits_at_open
                                .get(&img.stem)
                                .map(|b| *b == annotation_edit_state(a))
                                .unwrap_or(false)
                        })
                        .unwrap_or(false);
                    if unchanged {
                        let apath = src.join(format!("{}{}", img.stem, session::ANNOTATION_SUFFIX));
                        if let Ok(text) = std::fs::read_to_string(&apath) {
                            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                                if let Some(pv) = v.get("shown").and_then(|s| s.get("params")) {
                                    if let Ok(p) = serde_json::from_value::<Params>(pv.clone()) {
                                        m.insert(img.stem.clone(), p);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if m.is_empty() { None } else { Some(m) }
        } else {
            None
        };
        let session_clone = self.session.clone();
        let image_paths = reanalyze::source_image_paths(&session_clone, self.run_mode);
        let exif = reanalyze::find_exif_params(&session_clone, &image_paths);
        let tx = self.rtx.clone();
        while self.rprog_rx.try_recv().is_ok() {}
        self.prog_target = 0.0;
        self.prog_display = 0.0;
        self.reanalyzing = Some(format!("Re-analyzing ({label})..."));
        let persist_actual = actual_preset.clone();
        let ptx = self.rprog_tx.clone();
        std::thread::spawn(move || {
            let capture = if frozen.is_empty() {
                None
            } else {
                Some(reanalyze::capture_gt(&session_clone, &frozen, pin, saved_look.as_ref()))
            };
            let pname = actual_preset.clone().unwrap_or_else(|| "default".to_string());
            let cb: pipeline::ProgressCb = Arc::new(move |done, total| {
                if total > 0 {
                    let _ = ptx.send(100.0 * done as f64 / total as f64);
                }
            });
            let result = reanalyze::run_reanalysis(
                &pname,
                &bw_mode,
                base_override,
                &image_paths,
                exif.as_deref(),
                Some(cb),
            )
            .map_err(|e| format!("{e:#}"));
            let _ = tx.send(ReanalysisOutcome {
                label,
                actual_preset: persist_actual,
                bw_mode,
                result,
                capture,
                frozen,
                intent_banding,
                cache_key: Some(cache_key),
            });
        });
    }

    fn apply_reanalysis_result(&mut self, ctx: &egui::Context, o: ReanalysisOutcome) {
        self.reanalyzing = None;
        match o.result {
            Err(e) => {
                self.status = format!("Re-analysis failed: {e}");
            }
            Ok((new_images, new_consts)) => {
                let rejected_base = new_images.iter().find_map(|im| {
                    im.film_base
                        .get("base_override_rejected")
                        .filter(|v| !v.is_null())
                        .cloned()
                });
                if let Some(key) = o.cache_key.as_ref() {
                    self.preset_cache
                        .insert(key.clone(), (new_images.clone(), new_consts.clone()));
                }
                if self.review_mode {
                    let mut new_by: HashMap<String, ImageData> =
                        new_images.into_iter().map(|d| (d.stem.clone(), d)).collect();
                    for img in self.session.images.iter_mut() {
                        let Some(ni) = new_by.remove(&img.stem) else { continue; };
                        let kind = img
                            .raw
                            .get("review_kind")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();
                        let payload = match kind.as_str() {
                            "inversion" => ni.params.as_ref().map(|p| {
                                let hex = ni
                                    .raw
                                    .get("params_hex")
                                    .cloned()
                                    .unwrap_or_else(|| serde_json::json!(p.encode_hex()));
                                serde_json::json!({
                                    "params": serde_json::to_value(p).unwrap_or(serde_json::Value::Null),
                                    "params_hex": hex,
                                })
                            }),
                            "crop" => ni.border.map(|b| serde_json::json!({"border": [b[0], b[1], b[2], b[3]]})),
                            "vignette" => Some(serde_json::json!({
                                "vignette": ni.raw.get("vignette").cloned().unwrap_or(serde_json::Value::Null)
                            })),
                            _ => None,
                        };
                        if let Some(payload) = payload {
                            if let Some(rev) = img.raw.get_mut("review").and_then(|r| r.as_object_mut()) {
                                rev.insert("live".into(), payload);
                            }
                        }
                    }
                    self.reanalyzing = None;
                    self.current_preset_label = o.label.clone();
                    if self.review_source == "live" {
                        self.apply_review_source(Some(ctx));
                    } else {
                        ctx.request_repaint();
                    }
                    self.status = format!("Live source preset: {}", o.label);
                    return;
                }
                let merged: Vec<ImageData> = if self.run_mode {
                    let mut by: HashMap<String, ImageData> =
                        new_images.into_iter().map(|d| (d.stem.clone(), d)).collect();
                    for d in &self.session.images {
                        by.entry(d.stem.clone()).or_insert_with(|| d.clone());
                    }
                    let paths = reanalyze::source_image_paths(&self.session, true);
                    let rank: HashMap<String, usize> = paths
                        .iter()
                        .enumerate()
                        .filter_map(|(i, p)| p.file_stem().map(|s| (s.to_string_lossy().to_string(), i)))
                        .collect();
                    let mut v: Vec<ImageData> = by.into_values().collect();
                    v.sort_by_key(|d| (rank.get(&d.stem).copied().unwrap_or(usize::MAX), d.stem.clone()));
                    v
                } else {
                    let by: HashMap<String, ImageData> =
                        new_images.into_iter().map(|d| (d.stem.clone(), d)).collect();
                    self.session
                        .images
                        .iter()
                        .map(|old| by.get(&old.stem).cloned().unwrap_or_else(|| old.clone()))
                        .collect()
                };
                self.session.images = merged;
                self.session.constants = new_consts;
                let mut note = String::new();
                if let Some(rej) = rejected_base.as_ref() {
                    for a in self.session.annotations.values_mut() {
                        a.global_base = None;
                    }
                    let src = rej.get("source_stem").and_then(|v| v.as_str()).unwrap_or("an earlier session");
                    let frac = rej.get("brighter_frac").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    note = format!(
                        "Saved global film-base override from {src} was ignored: {:.0}% of the roll's pixels are brighter than it (impossible for a film base). The roll was analyzed with the automatic film base and the stale override was removed.",
                        frac * 100.0
                    );
                }
                if let Some(cap) = o.capture.as_ref() {
                    let gt_note = reanalyze::materialize_gt(&mut self.session, cap, &o.frozen);
                    note = if note.is_empty() { gt_note } else if gt_note.is_empty() { note } else { format!("{note}\n{gt_note}") };
                }
                self.current_preset_label = o.label.clone();
                self.bw_mode = o.bw_mode.clone();
                self.session.bw_mode = o.bw_mode.clone();
                if let Err(e) = session::persist_debug_session(&self.session, o.actual_preset.as_deref()) {
                    note = if note.is_empty() {
                        format!("Persist failed: {e}")
                    } else {
                        format!("{note} (persist failed: {e})")
                    };
                }
                self.current = self.current.min(self.session.images.len().saturating_sub(1));
                self.tex = None;
                self.tex_turn = -99;
                self.preview_rgb = None;
                self.preview_dims = (0, 0);
                self.shown_params = None;
                self.shown_corrected = false;
                self.hist = [[0; 256]; 3];
                self.start_thumbnails(ctx);
                if let Ok(mut g) = self.lin_cache.lock() {
                    *g = None;
                }
                self.generation += 1;
                self.in_flight = false;
                self.dirty = true;
                if o.intent_banding {
                    let bnote = "Scanner-banding fix updated to today's analysis (the main stripe, the faint bands and the offset columns). Save as new to keep it.";
                    note = if note.is_empty() { bnote.to_string() } else { format!("{bnote}\n{note}") };
                }
                self.status = if note.is_empty() {
                    format!("Applied preset '{}'", o.label)
                } else {
                    note.replace('\n', " - ")
                };
                ctx.request_repaint();
            }
        }
    }

    fn open_gt_roll_dialog(&mut self) {
        if self.reanalyzing.is_some() {
            self.status = "Wait for the re-analysis to finish first.".into();
            return;
        }
        let mut map = HashMap::new();
        for k in ["film_base", "crop", "look", "orientation"] {
            map.insert(k.to_string(), k != "orientation");
        }
        self.gt_roll_dialog = Some(GtRollDialog {
            roll_id: reanalyze::guess_roll_id(&self.session.dir).unwrap_or_default(),
            name: reanalyze::default_gt_session_name(),
            reviewed: map,
            error: None,
        });
    }

    fn ui_gt_roll_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut dlg) = self.gt_roll_dialog.take() else { return; };
        let mut save = false;
        let mut cancel = false;
        egui::Window::new("Save as ground-truth roll")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(
                    "Copies this session's markings (+ the settings shown) and hard-links its \
                     TIFF exports + EXIF into the calibration fixtures. Then run the calibration \
                     manager's config retrain_chain.\n\n\
                     Tick what you REVIEWED in this session: for those, a frame you didn't touch \
                     counts as correct exactly as shown.",
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label("roll id");
                    ui.text_edit_singleline(&mut dlg.roll_id);
                });
                ui.horizontal(|ui| {
                    ui.label("session folder");
                    ui.text_edit_singleline(&mut dlg.name);
                });
                for (kind, text) in [
                    ("film_base", "film base"),
                    ("crop", "crops"),
                    ("look", "look (wb + print)"),
                    ("orientation", "orientation (every frame upright)"),
                ] {
                    let mut c = *dlg.reviewed.get(kind).unwrap_or(&false);
                    if ui.checkbox(&mut c, format!("I reviewed the {text}")).changed() {
                        dlg.reviewed.insert(kind.to_string(), c);
                    }
                }
                if let Some(e) = dlg.error.as_ref() {
                    ui.colored_label(Color32::from_rgb(220, 80, 80), e);
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Save").clicked() { save = true; }
                    if ui.button("Cancel").clicked() { cancel = true; }
                });
            });
        if cancel {
            return;
        }
        if save {
            let roll_id = dlg.roll_id.trim().to_string();
            let name = dlg.name.trim().to_string();
            let reviewed: Vec<String> = ["film_base", "crop", "look", "orientation"]
                .iter()
                .filter(|k| *dlg.reviewed.get(**k).unwrap_or(&false))
                .map(|k| k.to_string())
                .collect();
            match reanalyze::save_gt_roll(&mut self.session, &roll_id, &name, &reviewed) {
                Ok(res) => {
                    let roll_name = res.roll.file_name().and_then(|s| s.to_str()).unwrap_or(&roll_id).to_string();
                    let sess_name = res.session.file_name().and_then(|s| s.to_str()).unwrap_or(&name).to_string();
                    let info = format!(
                        "Saved {roll_name}: {} frame(s) ({} TIFF(s) hard-linked, {} copied, {} already there); session {sess_name}: {} edited, {} untouched = approved for {}.\n\nNext: calibration manager -> Configs -> retrain_chain -> Enqueue.",
                        res.frames,
                        res.linked,
                        res.copied,
                        res.present,
                        res.edited,
                        res.shown.saturating_sub(res.edited),
                        res.reviewed.join(", ")
                    );
                    self.status = format!("Saved ground-truth roll {roll_name}/{sess_name}");
                    self.gt_roll_info = Some(info);
                }
                Err(e) => {
                    dlg.error = Some(format!("{e:#}"));
                    self.gt_roll_dialog = Some(dlg);
                }
            }
        } else {
            self.gt_roll_dialog = Some(dlg);
        }
    }

    fn ui_gt_roll_info(&mut self, ctx: &egui::Context) {
        let Some(text) = self.gt_roll_info.clone() else { return; };
        let mut close = false;
        egui::Window::new("Save as ground-truth roll")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(text);
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Close").clicked() { close = true; }
                });
            });
        if close {
            self.gt_roll_info = None;
        }
    }

    fn open_gt_dialog(&mut self) {
        let reviewed = reanalyze::source_reviewed(&self.session);
        let mut map = HashMap::new();
        for k in ["film_base", "crop", "look", "orientation"] {
            map.insert(k.to_string(), reviewed.iter().any(|x| x == k));
        }
        self.gt_dialog = Some(GtDialog {
            name: reanalyze::default_gt_session_name(),
            reviewed: map,
            error: None,
        });
    }

    fn repoint_gt(&mut self, ctx: &egui::Context, new_path: &PathBuf) {
        let old_handoff = self.session.handoff_dir.clone();
        let old_apply = self.session.apply_mode;
        let old_bw = self.session.bw_mode.clone();
        let cur_stem = self.session.images.get(self.current).map(|i| i.stem.clone());
        match Session::load(new_path, old_apply) {
            Ok(mut ns) => {
                ns.handoff_dir = old_handoff;
                ns.apply_mode = old_apply;
                ns.bw_mode = old_bw.clone();
                let mut prev = std::mem::replace(&mut self.session, ns);
                prev.cleanup();
                self.current = cur_stem
                    .and_then(|s| self.session.images.iter().position(|i| i.stem == s))
                    .unwrap_or(0);
                self.bw_mode = old_bw;
                self.gt_edits_at_open = self
                    .session
                    .annotations
                    .iter()
                    .map(|(s, a)| (s.clone(), annotation_edit_state(a)))
                    .collect();
                self.orig_images = self.session.images.clone();
                self.orig_constants = self.session.constants.clone();
                self.exported_preset_name = self.session.images.first().and_then(|im| im.preset_label());
                self.current_preset_label = self
                    .exported_preset_name
                    .clone()
                    .unwrap_or_else(|| AS_EXPORTED.to_string());
                self.tex = None;
                self.tex_turn = -99;
                self.preview_rgb = None;
                self.preview_dims = (0, 0);
                self.shown_params = None;
                self.shown_corrected = false;
                self.hist = [[0; 256]; 3];
                self.start_thumbnails(ctx);
                if let Ok(mut g) = self.lin_cache.lock() {
                    *g = None;
                }
                self.generation += 1;
                self.in_flight = false;
                self.dirty = true;
                self.status = format!(
                    "Saved {}; this window now shows it (further edits need another Save as new)",
                    new_path.file_name().and_then(|s| s.to_str()).unwrap_or("session")
                );
                ctx.request_repaint();
            }
            Err(e) => {
                self.status = format!("Save as new GT failed: {e:#}");
            }
        }
    }

    fn ui_gt_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut dlg) = self.gt_dialog.take() else { return; };
        let mut save = false;
        let mut cancel = false;
        egui::Window::new("Save as new ground-truth session")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(
                    "Saves what this window shows as a NEW session of the same roll. \
                     The opened session stays as it is; this window then shows the new one.\n\
                     Tick what you REVIEWED: for those, a frame you didn't touch counts \
                     as correct exactly as shown.",
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label("session folder");
                    ui.text_edit_singleline(&mut dlg.name);
                });
                for (kind, text) in [
                    ("film_base", "film base"),
                    ("crop", "crops"),
                    ("look", "look (wb + print)"),
                    ("orientation", "orientation (every frame upright)"),
                ] {
                    let mut c = *dlg.reviewed.get(kind).unwrap_or(&false);
                    if ui.checkbox(&mut c, format!("I reviewed the {text}")).changed() {
                        dlg.reviewed.insert(kind.to_string(), c);
                    }
                }
                if let Some(e) = dlg.error.as_ref() {
                    ui.colored_label(Color32::from_rgb(220, 80, 80), e);
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Save").clicked() { save = true; }
                    if ui.button("Cancel").clicked() { cancel = true; }
                });
            });
        if cancel {
            return;
        }
        if save {
            let name = dlg.name.trim().to_string();
            let reviewed: Vec<String> = ["film_base", "crop", "look", "orientation"]
                .iter()
                .filter(|k| *dlg.reviewed.get(**k).unwrap_or(&false))
                .map(|k| k.to_string())
                .collect();
            match reanalyze::save_gt_session_as(&mut self.session, &name, &reviewed) {
                Ok(new_path) => {
                    self.repoint_gt(ctx, &new_path);
                }
                Err(e) => {
                    dlg.error = Some(format!("{e:#}"));
                    self.gt_dialog = Some(dlg);
                }
            }
        } else {
            self.gt_dialog = Some(dlg);
        }
    }

    fn poll_reanalysis(&mut self, ctx: &egui::Context) {
        let mut msgs: Vec<ReanalysisOutcome> = Vec::new();
        while let Ok(o) = self.rrx.try_recv() {
            msgs.push(o);
        }
        for o in msgs {
            self.apply_reanalysis_result(ctx, o);
        }
    }

    fn apply_actions(&mut self, stem: &str, mut ann: Annotation, act: Actions, ctx: &egui::Context) {
        let need_base_reanalyze = act.set_global || act.clear_global;
        if act.reset_frame {
            ann.clear_corrections();
            self.status = format!("{}: corrections reset", stem);
        }
        if act.copy_look {
            let p = self.shown_params.clone().or_else(|| self.cur_img().params.clone());
            if let Some(p) = p {
                let mut print = BTreeMap::new();
                print.insert("D_max".into(), p.d_max);
                print.insert("offset".into(), p.offset);
                print.insert("black".into(), p.black);
                print.insert("gamma".into(), p.gamma);
                print.insert("soft_clip".into(), p.soft_clip);
                print.insert("exposure".into(), p.exposure);
                // Keep some text on the OS clipboard: egui-winit only delivers
                // Ctrl+V as Event::Paste when the clipboard holds non-empty text,
                // so a later paste in this app needs our copy to leave text there.
                let mut text = String::from("nega-look");
                for (k, v) in &print {
                    text.push_str(&format!(" {}={:.6}", k, v));
                }
                text.push_str(&format!(
                    " wb_low={:.6},{:.6},{:.6} wb_high={:.6},{:.6},{:.6}",
                    p.wb_low[0], p.wb_low[1], p.wb_low[2], p.wb_high[0], p.wb_high[1], p.wb_high[2]
                ));
                ctx.copy_text(text);
                self.clipboard = Some(ClipLook { print, wb: Some((p.wb_low, p.wb_high)) });
                self.status = "Look copied".into();
            }
        }
        if act.paste_look {
            if let Some(clip) = self.clipboard.clone() {
                for (k, v) in &clip.print {
                    ann.print_overrides.insert(k.clone(), *v);
                }
                if !self.cur_img().bw {
                    if let Some((lo, hi)) = clip.wb {
                        ann.wb_overrides.insert("shadows".into(), lo);
                        ann.wb_overrides.insert("highlights".into(), hi);
                    }
                }
                self.status = "Look pasted as overrides".into();
                act.dirty_mut(&mut self.dirty);
            } else {
                self.status = "Clipboard empty - copy a look first".into();
            }
        }
        if act.set_global || act.clear_global {
            if act.clear_global {
                for im in &self.session.images {
                    if let Some(a) = self.session.annotations.get_mut(&im.stem) {
                        a.global_base = None;
                    }
                }
                self.status = "Global film-base override cleared".into();
                self.trigger_render();
            } else if act.set_global {
                let img = self.cur_img().clone();
                let rect = img.effective_rect(&ann, "film_base");
                let full = self.cached_full_for_current().or_else(|| {
                    let path = img.negative_path.as_deref()?;
                    let vig = if self.vignette_on { img.vignette.as_ref() } else { None };
                    let bands = self.session.frame_bands(&img, self.banding_on);
                    imageio::load_frame(
                        std::path::Path::new(path),
                        vig,
                        if bands.is_empty() { None } else { Some(&bands) },
                    )
                    .ok()
                    .map(Arc::new)
                });
                let rgb = rect.and_then(|r| full.as_ref().and_then(|l| session::neg_rgb_at(l, r)));
                let factor = img.frame_factor();
                match (rgb, factor) {
                    (Some(rgb), Some(factor)) => {
                        for im in &self.session.images {
                            if im.stem != img.stem {
                                if let Some(a) = self.session.annotations.get_mut(&im.stem) {
                                    if a.global_base.is_some() { a.global_base = None; }
                                }
                            }
                        }
                        ann.global_base = Some(GlobalBase { winner_rgb: rgb, winner_factor: factor });
                        self.status = format!("Global film base set from {} (load frame to sample if needed)", img.stem);
                        self.trigger_render();
                    }
                    (None, _) => self.status = "No film base on this frame to use as global base".into(),
                    (Some(_), None) => self.status = "This frame has no exposure factor (EXIF missing)".into(),
                }
            }
        }
        if let Some(delta) = act.brighten {
            let img = self.cur_img().clone();
            let base = self.shown_params.clone().or_else(|| img.params.clone());
            if let (Some(mut p), Some((prev, pw, ph))) = (base, self.cached_preview_for_current()) {
                let old_level = highlight_level(&prev, pw, ph, &p);
                let new_black = params::clamp(p.black + delta, params::BLACK_RANGE);
                let mut lo = params::EXPOSURE_RANGE.0;
                let mut hi = params::EXPOSURE_RANGE.1;
                for _ in 0..16 {
                    let mid = 0.5 * (lo + hi);
                    p.black = new_black;
                    p.exposure = mid;
                    let lv = highlight_level(&prev, pw, ph, &p);
                    if lv < old_level { lo = mid; } else { hi = mid; }
                }
                let new_exposure = params::clamp(0.5 * (lo + hi), params::EXPOSURE_RANGE);
                ann.print_overrides.insert("black".into(), new_black);
                ann.print_overrides.insert("exposure".into(), new_exposure);
                self.status = format!("Brighter/darker: black {:.3}, exposure {:.3}", new_black, new_exposure);
                self.dirty = true;
            } else {
                self.status = "Wait for the frame to finish loading before brighter/darker".into();
            }
        }
        if act.dirty {
            self.dirty = true;
        }
        if act.save_now {
            self.save_current_annotations();
            self.status = "Annotations saved".into();
        }
        self.session.annotations.insert(stem.to_string(), ann);
        // orientation changes need only the texture turn refreshed
        self.rebuild_turn_texture(ctx);
        // A changed film base re-runs the whole roll against it, like Python's
        // `_after_global_base_change(reanalyze=True)` (the preview shows at once).
        if need_base_reanalyze && !self.review_mode {
            self.reanalyze_for_base(ctx);
        }
    }

    fn finalize(&mut self, apply: bool) {
        if self.finalized { return; }
        // save annotations for every frame (loading negatives only where a
        // film-base rect correction needs a sample)
        self.save_current_annotations();
        for i in 0..self.session.images.len() {
            if i == self.current { continue; }
            let img = self.session.images[i].clone();
            let needs = self.session.needs_lin_for(&img);
            let lin = if needs { self.session.load_lin(&img, true, true) } else { None };
            if let Err(e) = self.session.save_annotations(&img, lin.as_ref()) {
                self.status = format!("Save failed: {}", e);
            }
        }
        if apply {
            if let Err(e) = session::write_apply_results(&self.session) {
                self.status = format!("Apply results failed: {}", e);
            }
        }
        if let Err(e) = session::write_debug_report(&self.session) {
            self.status = format!("Report failed: {}", e);
        }
        self.finalized = true;
    }

    fn open_close(&mut self, ctx: &egui::Context) {
        if self.session.images.is_empty() {
            self.finalized = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if self.apply_mode {
            self.close_dialog = true;
        } else {
            // debug-only standalone window: record the "not applied" hand-off
            // choice, finalize (annotations + report) and close the viewport
            if let Err(e) = session::write_close_choices(&self.session.handoff_dir, false, false) {
                self.status = format!("Close choices failed: {}", e);
            }
            self.finalize(false);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    // ------------------------------------------------------------------
    // Shared actions (toolbar, menu, keyboard)
    // ------------------------------------------------------------------

    fn film_base_index(&self) -> Option<usize> {
        if let Some((src, _)) = self.session.global_base_override() {
            if let Some(i) = self.session.images.iter().position(|i| i.stem == src) {
                return Some(i);
            }
        }
        for img in &self.session.images {
            if let Some(stem) = img.film_base.get("global_winner_stem").and_then(|v| v.as_str()) {
                if let Some(i) = self.session.images.iter().position(|i| i.stem == stem) {
                    return Some(i);
                }
            }
        }
        self.session.images.iter().position(|im| {
            im.film_base
                .get("is_global_winner")
                .and_then(|b| b.as_bool())
                .unwrap_or(false)
        })
    }

    fn orientation_unsure(&self, img: &ImageData) -> bool {
        if self.session.annotations.get(&img.stem).and_then(|a| a.orientation).is_some() {
            return false;
        }
        if self.session.dt_turn(img) != orientation::NONE {
            return false;
        }
        let Some(sug) = img.model_suggestion() else { return false; };
        sug.get("flag").and_then(|v| v.as_bool()).unwrap_or(false)
    }

    fn go_to_film_base(&mut self, ctx: &egui::Context) {
        match self.film_base_index() {
            Some(i) => {
                if i != self.current {
                    self.select_frame(ctx, i);
                }
                self.selected_patch = Some("film_base".into());
                self.status = format!("{}: film-base frame selected (G)", self.cur_img().stem);
            }
            None => {
                let stem = self
                    .session
                    .images
                    .iter()
                    .find_map(|img| img.film_base.get("global_winner_stem").and_then(|v| v.as_str()).map(|s| s.to_string()));
                self.status = match stem {
                    Some(stem) => format!(
                        "The film base comes from {stem}, which failed the analysis and is not shown."
                    ),
                    None => "No film-base frame: the roll has no film base yet.".into(),
                };
            }
        }
    }

    fn next_orientation_to_check(&mut self, ctx: &egui::Context) {
        let n = self.session.images.len();
        if n == 0 { return; }
        for k in 1..=n {
            let i = (self.current + k) % n;
            if self.orientation_unsure(&self.session.images[i]) {
                if i != self.current {
                    self.select_frame(ctx, i);
                }
                let img = self.cur_img();
                let sug = img.model_suggestion().unwrap_or(serde_json::Value::Null);
                let turn = sug.get("turn").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                let p: Vec<f64> = sug
                    .get("p")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
                    .unwrap_or_default();
                let mut alts: Vec<(f64, usize)> = p.iter().copied().enumerate().map(|(q, v)| (v, q)).collect();
                alts.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                let alt = alts
                    .iter()
                    .filter(|(v, _)| *v >= 0.02)
                    .map(|(v, q)| format!("{} {:.0}%", orientation::describe(orientation::QUARTERS[*q]), v * 100.0))
                    .collect::<Vec<_>>()
                    .join(", ");
                self.status = format!(
                    "{}: the orientation model suggests {} but is unsure ({}). Ctrl+] / Ctrl+[ turns it; leave it if it is upright.",
                    img.stem,
                    orientation::describe(turn),
                    alt
                );
                return;
            }
        }
        self.status = "No orientation to check: the model is sure of every suggestion it shows (or there is no orientation model in this preset).".into();
    }

    fn toggle_color_manage(&mut self, ctx: &egui::Context) {
        if self.display_cm.is_some() {
            self.color_manage = !self.color_manage;
            self.refresh_all_thumb_textures(ctx);
            self.trigger_render();
        } else {
            self.status = "No monitor ICC profile detected - display is already raw sRGB. Set NEGA_DISPLAY_ICC=<path> to force one.".into();
        }
    }

    fn set_mask_view(&mut self, val: u8, ctx: &egui::Context) {
        let val = val % 3;
        if self.mask_view != val {
            self.mask_view = val;
            self.trigger_render();
            self.recompute_hist();
            ctx.request_repaint();
        }
    }

    fn fit_view(&mut self) {
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
    }

    fn zoom_step(&mut self, factor: f32) {
        let old = self.zoom;
        let new = (old * factor).clamp(0.05, 20.0);
        if (new - old).abs() > 1e-6 {
            self.pan *= new / old;
            self.zoom = new;
        }
    }

    fn turn_current(&mut self, quarters: i32, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        let img = self.cur_img().clone();
        let cur = self.cur_turn();
        let new_turn = orientation::turned(cur, quarters);
        let auto = self.session.auto_turn(&img);
        let code = if new_turn == auto { None } else { Some(new_turn) };
        let mut ann = self.cur_ann();
        if ann.orientation == code { return; }
        ann.orientation = code;
        self.session.annotations.insert(img.stem.clone(), ann);
        self.rebuild_turn_texture(ctx);
        self.status = format!("{}: orientation {}", img.stem, orientation::describe(new_turn));
    }

    fn reset_turn_current(&mut self, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        let img = self.cur_img().clone();
        let mut ann = self.cur_ann();
        if ann.orientation.is_none() { return; }
        ann.orientation = None;
        self.session.annotations.insert(img.stem.clone(), ann);
        self.rebuild_turn_texture(ctx);
        self.status = format!(
            "{}: back to the automatic orientation ({})",
            img.stem,
            orientation::describe(self.session.auto_turn(&img))
        );
    }

    fn select_patch(&mut self, name: &str) {
        self.selected_patch = Some(name.to_string());
        match name {
            "film_base" => {
                self.tool = Tool::FilmBase;
                self.status = "Film-base patch selected - drag a box around the true unexposed strip (C clears).".into();
            }
            "crop" => {
                self.tool = Tool::Crop;
                self.status = "Crop selected - drag a rect around the true content (C clears).".into();
            }
            other => {
                self.scroll_to_param = Some(other.to_string());
                self.status = format!("Selected {} - wheel over its row adjusts it; click elsewhere to disarm, C clears.", other);
            }
        }
    }

    fn clear_selection(&mut self) {
        self.selected_patch = None;
        self.scroll_to_param = None;
        self.status = "Selection cleared".into();
    }

    fn clear_selected_correction(&mut self, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        let Some(name) = self.selected_patch.clone() else {
            self.status = "Nothing selected - select a patch / param first.".into();
            return;
        };
        let img = self.cur_img().clone();
        let mut ann = self.cur_ann();
        let changed = match name.as_str() {
            "crop" => ann.crop_correction.take().is_some(),
            "film_base" => ann.patch_corrections.remove("film_base").is_some(),
            "banding_strength" => ann.banding_strength.take().is_some(),
            "shadows" | "wb_shadows" | "highlights" | "wb_highlights" => {
                let key = if name.contains("shadows") { "shadows" } else { "highlights" };
                ann.wb_overrides.remove(key).is_some()
            }
            other => ann.print_overrides.remove(other).is_some(),
        };
        if changed {
            self.session.annotations.insert(img.stem.clone(), ann);
            self.trigger_render();
            self.status = format!("{}: cleared correction for {}", img.stem, name);
            let _ = ctx;
        } else {
            self.status = format!("{}: no correction to clear for {}", img.stem, name);
        }
    }

    fn current_has_pattern(&self) -> bool {
        !self.session.images.is_empty()
            && self
                .cur_img()
                .banding
                .first()
                .and_then(|b| b.pattern.as_ref())
                .is_some()
    }

    fn set_pattern_strength(&mut self, k: f64, _ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        if !self.current_has_pattern() {
            let on_roll = self.session.images.iter().any(|i| i.banding_roll.is_some());
            self.status = format!(
                "No faint scanner bands on this frame{}.",
                if on_roll { "" } else { " (not a film-scanner roll)" }
            );
            return;
        }
        let mut k = k.clamp(0.0, session::PATTERN_STRENGTH_MAX);
        k = ((k / 0.05).round() * 0.05 * 10000.0).round() / 10000.0;
        let img = self.cur_img().clone();
        let mut ann = self.cur_ann();
        let new = if (k - 1.0).abs() < 1e-9 { None } else { Some(k) };
        if ann.banding_strength == new {
            return;
        }
        ann.banding_strength = new;
        self.session.annotations.insert(img.stem.clone(), ann);
        self.trigger_render();
        self.status = format!("{}: faint scanner bands strength {:.0}%", img.stem, k * 100.0);
    }

    fn step_pattern_strength(&mut self, direction: i32, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        if !self.current_has_pattern() {
            self.set_pattern_strength(1.0, ctx);
            return;
        }
        let k = self.session.pattern_strength(self.cur_img());
        self.set_pattern_strength(k + direction as f64 * 0.05, ctx);
    }

    fn run_actions_current(&mut self, act: Actions, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        let stem = self.cur_img().stem.clone();
        let ann = self.cur_ann();
        self.apply_actions(&stem, ann, act, ctx);
    }

    fn look_edit_indices(&self) -> Vec<usize> {
        self.session
            .images
            .iter()
            .enumerate()
            .filter_map(|(i, img)| {
                let ann = self.session.annotations.get(&img.stem);
                let has = ann
                    .map(|a| !a.print_overrides.is_empty() || !a.wb_overrides.is_empty())
                    .unwrap_or(false);
                if has { Some(i) } else { None }
            })
            .collect()
    }

    fn reset_look(&mut self, all_frames: bool, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        let targets: Vec<usize> = self
            .look_edit_indices()
            .into_iter()
            .filter(|i| all_frames || *i == self.current)
            .collect();
        if targets.is_empty() {
            self.status = format!(
                "No look edits to reset {}.",
                if all_frames { "on any frame" } else { "on this frame" }
            );
            return;
        }
        let active_base = self.session.global_base_override().map(|(_, gb)| gb);
        for i in &targets {
            let img = self.session.images[*i].clone();
            let mut ann = self.session.annotations.get(&img.stem).cloned().unwrap_or_default();
            let params = if *i == self.current {
                self.shown_params.clone().or_else(|| img.params.clone())
            } else {
                let lin = if self.session.needs_lin_for(&img) {
                    self.session.load_lin(&img, true, true)
                } else {
                    None
                };
                session::corrected_params_for(&img, &ann, lin.as_ref(), active_base.as_ref())
                    .or_else(|| img.params.clone())
            };
            let mut fields = Annotation::default();
            fields.patch_corrections = ann.patch_corrections.clone();
            fields.print_overrides = ann.print_overrides.clone();
            fields.wb_overrides = ann.wb_overrides.clone();
            fields.crop_correction = ann.crop_correction;
            fields.patch_notes = ann.patch_notes.clone();
            self.snapshots.insert(img.stem.clone(), Snapshot { fields, params });
            ann.print_overrides.clear();
            ann.wb_overrides.clear();
            self.session.annotations.insert(img.stem.clone(), ann);
        }
        self.compare_snapshot = false;
        self.save_current_annotations();
        self.trigger_render();
        self.start_thumbnails(ctx);
        self.status = format!(
            "Reset the look of {}: print-param and wheel edits removed; crop, film base and notes kept. Z brings it back (its snapshot).",
            if all_frames {
                format!("{} frame(s)", targets.len())
            } else {
                self.cur_img().stem.clone()
            }
        );
    }

    fn change_film_type(&mut self, mode: &str, ctx: &egui::Context) {
        if mode == self.bw_mode || self.reanalyzing.is_some() { return; }
        let frozen = reanalyze::frozen_kinds(&self.session);
        if frozen.contains("film_base") || frozen.contains("look") {
            self.status = "This ground-truth session approved its film base / look for the film type it shows; switching colour <-> B&W would re-derive them.".into();
            return;
        }
        // Results are per film type: drop the by-preset cache (Python's
        // `_set_bw_mode`).
        self.preset_cache.clear();
        self.start_reanalysis(
            ctx,
            self.current_preset_label.clone(),
            true,
            mode.to_string(),
            false,
        );
    }

    fn base_preview_active(&self) -> bool {
        self.session
            .images
            .iter()
            .any(|img| self.session.global_base_dmin(img).is_some())
    }

    fn reanalyze_for_base(&mut self, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        if !self.base_preview_active() {
            self.status = "The roll is already analyzed with the current film base - nothing to re-analyze.".into();
            return;
        }
        if self.review_mode {
            self.status = "Film-base re-analysis is not available in a calibration review session - showing the Dmin preview only.".into();
            return;
        }
        if self.reanalyzing.is_some() {
            return;
        }
        let image_paths = reanalyze::source_image_paths(&self.session, self.run_mode);
        if image_paths.is_empty() {
            self.status = "Can't re-analyze: the source negatives of this session were not found - showing the Dmin preview only.".into();
            return;
        }
        self.start_reanalysis(
            ctx,
            self.current_preset_label.clone(),
            false,
            self.bw_mode.clone(),
            false,
        );
    }

    // ------------------------------------------------------------------
    // Panels
    // ------------------------------------------------------------------

    fn ui_top(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut switch: Option<usize> = None;
        let mut save_clicked = false;
        let mut close_clicked = false;
        let mut fit_clicked = false;
        let mut toggle_vig = false;
        let mut toggle_band = false;
        let mut toggle_default = false;
        let mut toggle_neg = false;
        let mut toggle_mask = false;
        let mut toggle_clip = false;
        let mut toggle_hist = false;
        let mut go_fb_clicked = false;
        let mut take_snap = false;
        let mut restore_snap = false;
        let mut cmp_snap = false;
        let mut preset_choice: Option<String> = None;
        let mut film_choice: Option<String> = None;
        let mut save_gt_clicked = false;
        let mut update_banding_clicked = false;
        let mut toggle_cm = false;
        let mut review_toggle_clicked = false;
        let mut roll_choice: Option<String> = None;
        let mut preset_labels = vec![AS_EXPORTED.to_string()];
        preset_labels.extend(self.preset_names.iter().cloned());
        if !preset_labels.contains(&self.current_preset_label) {
            preset_labels.push(self.current_preset_label.clone());
        }
        let reanalyzing = self.reanalyzing.is_some();
        ui.horizontal_wrapped(|ui| {
            if ui.button("◀ Prev").clicked() && self.current > 0 {
                switch = Some(self.current - 1);
            }
            if ui.button("Next ▶").clicked() && self.current + 1 < self.session.images.len() {
                switch = Some(self.current + 1);
            }
            if !self.session.images.is_empty() {
                let fb_label = match self.film_base_index() {
                    Some(i) if i == self.current => format!("★ Film base: {} (this frame)", self.session.images[i].stem),
                    Some(i) => format!("★ Film base: {} →", self.session.images[i].stem),
                    None => "★ Film base".to_string(),
                };
                if ui.button(fb_label).clicked() {
                    go_fb_clicked = true;
                }
            }
            let (stem, w, h, bw) = if self.session.images.is_empty() {
                ("-".to_string(), 0, 0, false)
            } else {
                let im = self.cur_img();
                (im.stem.clone(), im.width, im.height, im.bw)
            };
            ui.separator();
            ui.label(format!("{}/{}  {}  {}x{}{}", self.current + 1, self.session.images.len(), stem, w, h, if bw { "  [B&W]" } else { "" }));
            ui.separator();
            let preset_enabled = !reanalyzing
                && (!self.review_mode || self.review_source == "live");
            ui.add_enabled_ui(preset_enabled, |ui| {
                egui::ComboBox::from_id_salt("preset_combo")
                    .selected_text(self.current_preset_label.clone())
                    .show_ui(ui, |ui| {
                        for name in &preset_labels {
                            if ui.selectable_label(*name == self.current_preset_label, name).clicked() {
                                if *name != self.current_preset_label {
                                    preset_choice = Some(name.clone());
                                }
                            }
                        }
                    });
            });
            if self.run_mode && !self.session.read_only && !self.review_mode {
                ui.separator();
                ui.add_enabled_ui(!reanalyzing, |ui| {
                    let cur_label = match self.bw_mode.as_str() {
                        "on" => "Film: B&W",
                        "off" => "Film: Colour",
                        _ => "Film: Auto",
                    };
                    egui::ComboBox::from_id_salt("film_combo")
                        .selected_text(cur_label)
                        .show_ui(ui, |ui| {
                            for (mode, text) in [("auto", "Auto (detect)"), ("on", "Black & white"), ("off", "Colour")] {
                                if ui.selectable_label(self.bw_mode == mode, text).clicked() && self.bw_mode != mode {
                                    film_choice = Some(mode.to_string());
                                }
                            }
                        });
                });
            }
            if self.review_mode {
                ui.separator();
                let label = match self.review_source.as_str() {
                    "gt" => "Source: GT [R]",
                    "live" => "Source: live [R]",
                    _ => "Source: FITTED [R]",
                };
                if ui.button(label).clicked() { review_toggle_clicked = true; }
                if self.review_rolls.len() > 1 {
                    let roll_labels = self.review_rolls.clone();
                    ui.separator();
                    ui.add_enabled_ui(!reanalyzing && !self.review_building, |ui| {
                        egui::ComboBox::from_id_salt("review_roll_combo")
                            .selected_text(self.review_current_roll.clone())
                            .show_ui(ui, |ui| {
                                for r in &roll_labels {
                                    if ui.selectable_label(*r == self.review_current_roll, r).clicked()
                                        && *r != self.review_current_roll
                                    {
                                        roll_choice = Some(r.clone());
                                    }
                                }
                            });
                    });
                }
            }
            ui.separator();
            if ui.button("Fit").clicked() { fit_clicked = true; }
            ui.label(format!("{:.0}%", self.zoom * 100.0));
            ui.separator();
            if ui.selectable_label(self.vignette_on, "Vignette [N]").clicked() { toggle_vig = true; }
            if ui.selectable_label(self.banding_on, "Banding [K]").clicked() { toggle_band = true; }
            if ui.selectable_label(self.compare_default, "Compare default [X]").clicked() { toggle_default = true; }
            if ui.selectable_label(self.view_negative, "Negative [V]").clicked() { toggle_neg = true; }
            if ui.selectable_label(self.show_markers, "Markers").clicked() { self.show_markers = !self.show_markers; }
            ui.add_enabled_ui(self.display_cm.is_some(), |ui| {
                if ui.selectable_label(self.color_manage, "Display CM [P]").clicked() { toggle_cm = true; }
            });
            let mask_label = match self.mask_view {
                1 => "Analysis crop [M]",
                2 => "Hide rejected [M]",
                _ => "Normal view [M]",
            };
            if ui.selectable_label(self.mask_view != 0, mask_label).clicked() { toggle_mask = true; }
            if ui.selectable_label(self.show_clipping, format!("Clip [L] {:.2}%/{:.2}%", self.clip_hi_pct, self.clip_lo_pct)).clicked() { toggle_clip = true; }
            if ui.selectable_label(self.show_histogram, "Histogram [T]").clicked() { toggle_hist = true; }
            ui.separator();
            if ui.button("Snapshot [S]").clicked() { take_snap = true; }
            if ui.button("Restore [Z]").clicked() { restore_snap = true; }
            let has_snap = !self.session.images.is_empty() && self.snapshots.contains_key(&self.cur_img().stem);
            ui.add_enabled_ui(has_snap, |ui| {
                if ui.selectable_label(self.compare_snapshot, "Snap compare [D]").clicked() { cmp_snap = true; }
            });
            if self.session.gt_source.is_some() {
                ui.separator();
                ui.add_enabled_ui(!reanalyzing, |ui| {
                    if ui.button("Save GT as new…").clicked() { save_gt_clicked = true; }
                    if self.session.images.iter().any(|im| im.banding_roll.is_some())
                        && ui.button("Update banding fix").clicked()
                    {
                        update_banding_clicked = true;
                    }
                });
            }
            ui.separator();
            if ui.button("Save annotations").clicked() { save_clicked = true; }
            if ui.button("Close").clicked() { close_clicked = true; }
        });
        if let Some(i) = switch { self.select_frame(ctx, i); }
        if go_fb_clicked { self.go_to_film_base(ctx); }
        if fit_clicked { self.fit_view(); }
        if toggle_vig {
            self.vignette_on = !self.vignette_on;
            self.trigger_render();
        }
        if toggle_band {
            self.banding_on = !self.banding_on;
            self.trigger_render();
        }
        if toggle_default {
            self.compare_default = !self.compare_default;
            if self.compare_default { self.compare_snapshot = false; }
            self.trigger_render();
        }
        if toggle_neg {
            self.view_negative = !self.view_negative;
            self.trigger_render();
        }
        if toggle_mask {
            self.set_mask_view((self.mask_view + 1) % 3, ctx);
        }
        if toggle_clip {
            self.show_clipping = !self.show_clipping;
            self.trigger_render();
        }
        if toggle_hist {
            self.show_histogram = !self.show_histogram;
        }
        if toggle_cm {
            self.toggle_color_manage(ctx);
        }
        if take_snap { self.take_snapshot(); }
        if restore_snap { self.restore_snapshot(ctx); }
        if cmp_snap { self.toggle_snapshot_compare(); }
        if review_toggle_clicked { self.toggle_review_source(ctx); }
        if let Some(r) = roll_choice { self.select_review_roll(r, ctx); }
        if let Some(name) = preset_choice {
            if self.review_mode {
                self.select_review_preset(name, ctx);
            } else {
                self.start_reanalysis(ctx, name, false, self.bw_mode.clone(), false);
            }
        }
        if let Some(mode) = film_choice {
            self.change_film_type(&mode, ctx);
        }
        if save_gt_clicked {
            self.open_gt_dialog();
        }
        if update_banding_clicked {
            self.update_banding_fix(ctx);
        }
        if save_clicked {
            self.save_current_annotations();
            self.status = "Annotations saved".into();
        }
        if close_clicked {
            self.open_close(ctx);
        }
    }

    fn ui_left(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Frames");
        let mut selected: Option<usize> = None;
        let fb_idx = self.film_base_index();
        let unsure_flags: Vec<bool> = self.session.images.iter().map(|im| self.orientation_unsure(im)).collect();
        // Fit the cards to their widest text (at least the thumbnail width) so
        // there is no large empty margin left and right of the thumbnails,
        // while every card still shares the same right edge.
        let body_font = egui::TextStyle::Body.resolve(ui.style());
        let small_font = egui::TextStyle::Small.resolve(ui.style());
        let mut card_w: f32 = 64.0;
        for (i, img) in self.session.images.iter().enumerate() {
            let ann = self.session.annotations.get(&img.stem);
            let edited = ann.map(|a| a.has_any_edit()).unwrap_or(false);
            let turn = if self.session.images.is_empty() { 0 } else { self.session.turn_of(img) };
            let unsure = unsure_flags.get(i).copied().unwrap_or(false);
            let mut label = img.stem.clone();
            if fb_idx == Some(i) { label = format!("★ {}", label); }
            let lw = ui.painter().layout_no_wrap(label, body_font.clone(), Color32::WHITE).size().x;
            card_w = card_w.max(lw);
            let mut marks = Vec::new();
            if turn != 0 { marks.push(orientation::describe(turn)); }
            if unsure && ann.and_then(|a| a.orientation).is_none() { marks.push("⟳?".into()); }
            if edited { marks.push("edited".into()); }
            if !marks.is_empty() {
                let mw = ui.painter().layout_no_wrap(marks.join(" · "), small_font.clone(), Color32::WHITE).size().x;
                card_w = card_w.max(mw);
            }
        }
        let card_w = card_w.ceil() + 4.0;
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (i, img) in self.session.images.iter().enumerate() {
                let is_cur = i == self.current;
                let ann = self.session.annotations.get(&img.stem);
                let edited = ann.map(|a| a.has_any_edit()).unwrap_or(false);
                let is_winner = fb_idx == Some(i);
                let turn = if self.session.images.is_empty() { 0 } else { self.session.turn_of(img) };
                let unsure = unsure_flags.get(i).copied().unwrap_or(false);
                let frame = egui::Frame::group(ui.style()).fill(if is_cur {
                    ui.visuals().selection.bg_fill.gamma_multiply(0.35)
                } else {
                    Color32::TRANSPARENT
                });
                frame.show(ui, |ui| {
                    let resp = ui.allocate_ui_with_layout(vec2(card_w, 0.0), egui::Layout::top_down(egui::Align::Center), |ui| {
                        // Fixed card width so every frame's bounding box ends
                        // at the same right edge (portrait thumbs are narrower).
                        ui.set_min_width(card_w);
                        ui.set_max_width(card_w);
                        let (cell, _) = ui.allocate_exact_size(vec2(64.0, 64.0), Sense::hover());
                        if let Some(tex) = self.thumbs.get(&img.stem) {
                            let (tw, th) = (tex.resolution()[0] as f32, tex.resolution()[1] as f32);
                            let scale: f32 = (64.0 / tw.max(1.0)).min(64.0 / th.max(1.0));
                            let sz = vec2((tw * scale).max(1.0), (th * scale).max(1.0));
                            let img_rect = egui::Rect::from_min_size(
                                (cell.center() - sz * 0.5).round(),
                                sz,
                            );
                            ui.painter().image(
                                tex.id(),
                                img_rect,
                                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        } else {
                            ui.painter().rect_filled(cell, 2.0, Color32::from_gray(45));
                            ui.painter().text(cell.center(), Align2::CENTER_CENTER, format!("{}", i + 1), FontId::proportional(14.0), Color32::from_gray(170));
                        }
                        let mut label = img.stem.clone();
                        if is_winner { label = format!("★ {}", label); }
                        ui.label(label);
                        let mut marks = Vec::new();
                        if turn != 0 { marks.push(orientation::describe(turn)); }
                        if unsure && ann.and_then(|a| a.orientation).is_none() { marks.push("⟳?".into()); }
                        if edited { marks.push("edited".into()); }
                        if !marks.is_empty() { ui.small(marks.join(" · ")); }
                    });
                    let r = resp.response.interact(Sense::click());
                    if r.clicked() { selected = Some(i); }
                });
            }
        });
        if let Some(i) = selected { self.select_frame(ctx, i); }
    }

    fn ui_right(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        if self.session.images.is_empty() { return; }
        let img = self.cur_img().clone();
        let stem = img.stem.clone();
        let mut ann = self.cur_ann();
        let mut act = Actions::default();
        let global_override = self.session.global_base_override();
        let shown = self.shown_params.clone().or_else(|| img.params.clone());
        let mut scrolled_to: Option<String> = None;
        let mut select_after: Option<String> = None;
        let mut activated_name: Option<String> = None;
        let mut activated_rect: Option<Rect> = None;
        let mut selected_rect: Option<Rect> = None;

        // A solid scroll bar reserves its own width; the default floating one
        // draws on top of the controls and covers the panel's right padding.
        let prev_scroll_style = ui.spacing().scroll;
        ui.spacing_mut().scroll = egui::style::ScrollStyle::solid();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading(format!("{}", stem));
            ui.small(format!("{} x {} px  {}", img.width, img.height, if img.bw { "[B&W]" } else { "" }));
            if let Some(p) = &shown {
                ui.small(format!(
                    "D min {}   D_max {:.3}  off {:.3}",
                    p.dmin.iter().map(|v| format!("{:.2}%", params::clamp(*v, params::DMIN_RANGE) * 100.0)).collect::<Vec<_>>().join(", "),
                    p.d_max, p.offset
                ));
                ui.small(format!(
                    "wb_low ({:.3},{:.3},{:.3})  wb_high ({:.3},{:.3},{:.3})",
                    p.wb_low[0], p.wb_low[1], p.wb_low[2], p.wb_high[0], p.wb_high[1], p.wb_high[2]
                ));
            }
            if self.shown_corrected { ui.small("Showing your corrections"); }
            if let Some(e) = &self.latest_error { ui.colored_label(Color32::from_rgb(220, 80, 80), format!("⚠ {}", e)); }
            if img.inversion_nn.as_ref().and_then(|v| v.get("model_ref")).is_some() {
                ui.small("Phase 1 note: crop / film-base corrections keep stored NN params (no repredict).");
            }
            ui.separator();

            // ---------------- Film base ----------------
            ui.strong("Film base");
            let det = img.detected_rect("film_base");
            let eff = ann.patch_corrections.get("film_base").copied().or(det);
            let fmt_rect = |r: Option<[f64; 4]>| match r {
                None => "none".to_string(),
                Some([x, y, w, h]) => format!(
                    "{:.3},{:.3},{:.3},{:.3}",
                    x / img.width as f64, y / img.height as f64,
                    w / img.width as f64, h / img.height as f64
                ),
            };
            ui.label(format!("detected: {}", fmt_rect(det)));
            ui.label(format!("effective: {}", fmt_rect(eff)));
            ui.horizontal_wrapped(|ui| {
                if ui.selectable_label(self.tool == Tool::FilmBase, "Pick film base [1]").clicked() {
                    self.tool = if self.tool == Tool::FilmBase { Tool::None } else { Tool::FilmBase };
                }
                if ui.button("Reset film base").clicked() {
                    if ann.patch_corrections.remove("film_base").is_some() {
                        act.dirty = true;
                    }
                }
                if ui.button("Set global base").clicked() { act.set_global = true; }
                if ui.button("Clear global base").clicked() { act.clear_global = true; }
            });
            if let Some((src, gb)) = &global_override {
                ui.small(format!(
                    "Global base active from {}: D min ({:.4},{:.4},{:.4}), factor {:.5}",
                    src, gb.winner_rgb[0], gb.winner_rgb[1], gb.winner_rgb[2], gb.winner_factor
                ));
            } else {
                ui.small("Global base: auto winner");
            }
            ui.separator();

            // ---------------- Print params ----------------
            ui.strong("Print parameters");
            // The AUTO look is what the frame would show with the print + wb
            // overrides cleared, but with the structural corrections (crop /
            // film-base patch / global base -> NN repredict) still applied.
            // `shown` already has the overrides applied, so using it (or the
            // stored img.params when a crop/base correction repredicted the
            // look) showed the override as its own "auto" value.
            let active_base = self.session.global_base_override().map(|(_, gb)| gb);
            let auto_ann = {
                let mut a = ann.clone();
                a.print_overrides.clear();
                a.wb_overrides.clear();
                a
            };
            let lin_full = if self.session.needs_lin_for(&img) {
                self.cached_full_for_current()
            } else {
                None
            };
            let auto_params = session::corrected_params_for(
                &img, &auto_ann, lin_full.as_deref(), active_base.as_ref(),
            )
            .or_else(|| img.params.clone())
            .or_else(|| shown.clone());
            if let Some(p) = &auto_params {
                let mut rows: Vec<(&str, f64, (f64, f64))> = vec![
                    ("D_max", p.d_max, params::DMAX_RANGE),
                    ("offset", p.offset, params::OFFSET_RANGE),
                    ("black", p.black, params::BLACK_RANGE),
                    ("gamma", p.gamma, params::GAMMA_RANGE),
                    ("soft_clip", p.soft_clip, params::SOFT_CLIP_RANGE),
                    ("exposure", p.exposure, params::EXPOSURE_RANGE),
                ];
                let print_label = |name: &str| -> &'static str {
                    match name {
                        "D_max" => "D max",
                        "offset" => "scan bias",
                        "black" => "paper black",
                        "gamma" => "gamma",
                        "soft_clip" => "gloss",
                        "exposure" => "exposure",
                        _ => "",
                    }
                };
                for (name, applied, range) in rows.iter_mut() {
                    let overridden = ann.print_overrides.get(*name).copied();
                    let mut val = overridden.unwrap_or(*applied);
                    let label = print_label(name);
                    let step = match *name {
                        "D_max" => 0.01,
                        "offset" => 0.005,
                        "black" => 0.005,
                        "gamma" => 0.05,
                        "soft_clip" => 0.01,
                        "exposure" => 0.01,
                        _ => 0.01,
                    };
                    let has_override = overridden.is_some();
                    let selected = self.selected_patch.as_deref() == Some(*name);
                    let mut activated = false;
                    let row = ui.vertical(|ui| {
                        // only an actual interaction stores an override: the
                        // slider's displayed rounding must not turn every
                        // untouched frame into an edited one
                        let out = full_width_slider(
                            ui, &mut val, range.0..=range.1, label, step, has_override, selected,
                        );
                        if out.changed {
                            ann.print_overrides.insert((*name).to_string(), val);
                            act.dirty = true;
                            select_after = Some((*name).to_string());
                        }
                        if out.reset {
                            ann.print_overrides.remove(*name);
                            act.dirty = true;
                        }
                        if out.activate {
                            activated = true;
                            select_after = Some((*name).to_string());
                        }
                    });
                    if selected {
                        selected_rect = Some(row.response.rect);
                        ui.painter().rect_stroke(
                            row.response.rect.expand(3.0),
                            2.0,
                            Stroke::new(1.0, ui.visuals().selection.stroke.color),
                            StrokeKind::Outside,
                        );
                    }
                    if activated {
                        activated_rect = Some(row.response.rect);
                        activated_name = Some((*name).to_string());
                    }
                    if self.scroll_to_param.as_deref() == Some(*name) {
                        ui.scroll_to_rect(row.response.rect, Some(egui::Align::Center));
                        scrolled_to = Some((*name).to_string());
                    }
                    if let Some(v) = ann.print_overrides.get(*name) {
                        ui.small(format!("  override {:.4} (auto {:.4})", v, applied));
                    }
                }
            } else {
                ui.small("No stored params for this frame.");
            }
            ui.horizontal_wrapped(|ui| {
                if ui.button("Brighter ]").clicked() { act.brighten = Some(0.05); }
                if ui.button("Darker [").clicked() { act.brighten = Some(-0.05); }
                if ui.button("Copy look").clicked() { act.copy_look = true; }
                if ui.button("Paste look").clicked() { act.paste_look = true; }
            });
            ui.separator();

            // ---------------- WB wheels ----------------
            if !img.bw {
                ui.strong("White balance wheels");
                // wb_low only acts through offset_c = wb_high * offset * wb_low,
                // so a POSITIVE effective scan bias flips the shadows wheel's
                // output cast (dragging toward magenta would green the shadows).
                // Rotate the shadows wheel mapping 180° in that case, exactly like
                // Python's ColorWheel.invert. The stored wb stays the true
                // negadoctor vector; wb_high also drives the main gain term and
                // never flips.
                let effective_offset = ann
                    .print_overrides
                    .get("offset")
                    .copied()
                    .or_else(|| auto_params.as_ref().map(|p| p.offset))
                    .or_else(|| shown.as_ref().map(|p| p.offset))
                    .or_else(|| img.params.as_ref().map(|p| p.offset))
                    .unwrap_or(0.0);
                for (key, kind, param_name) in [("shadows", "low", "wb_low"), ("highlights", "high", "wb_high")] {
                    // The algorithm's auto wb (the same corrected-without-wb-
                    // overrides params as the print rows' auto) is the fixed
                    // gold pin; the ring is the current override (or the same
                    // auto value when not overridden).
                    let auto_wb = auto_params
                        .as_ref()
                        .map(|p| if key == "shadows" { p.wb_low } else { p.wb_high })
                        .or_else(|| img.params.as_ref().map(|p| if key == "shadows" { p.wb_low } else { p.wb_high }))
                        .or_else(|| shown.as_ref().map(|p| if key == "shadows" { p.wb_low } else { p.wb_high }))
                        .unwrap_or([1.0, 1.0, 1.0]);
                    let mut wb = ann.wb_overrides.get(key).copied().unwrap_or(auto_wb);
                    let invert = kind == "low" && effective_offset > 0.0;
                    let turn = if invert { std::f64::consts::PI } else { 0.0 };
                    // Explicit scope ID: the override line below the other wheel
                    // (or the "Showing your corrections" line above) changes the
                    // panel's auto-ID counter while a wheel / DragValue is being
                    // dragged; keep this wheel's widget IDs fixed.
                    ui.scope_builder(UiBuilder::new().scope_id(Id::unique(("negadoctor_wb_wheel", key))), |ui| {
                        ui.label(format!("{} ({})", key, param_name));
                        let (angle, radius) = params::wb_to_wheel(wb);
                        let (auto_angle, auto_radius) = params::wb_to_wheel(auto_wb);
                        let angle = angle + turn;
                        let auto_angle = auto_angle + turn;
                        let size = ui.available_width().max(64.0);
                        let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::click_and_drag());
                        let painter = ui.painter_at(rect.expand(2.0));
                        paint_wheel_disk(&painter, rect, kind);
                        painter.circle_stroke(rect.center(), size * 0.5, Stroke::new(1.0, Color32::from_gray(140)));
                        let c = rect.center();
                        let half = size * 0.5 - 2.0;
                        // auto pin (fits inside the marker ring when they coincide)
                        let apos = pos2(
                            c.x + auto_angle.cos() as f32 * auto_radius as f32 * half,
                            c.y - auto_angle.sin() as f32 * auto_radius as f32 * half,
                        );
                        painter.circle_filled(apos, 3.0, Color32::from_rgb(255, 215, 0));
                        painter.circle_stroke(apos, 3.0, Stroke::new(1.0, Color32::BLACK));
                        // marker
                        let mpos = pos2(c.x + angle.cos() as f32 * radius as f32 * half, c.y - angle.sin() as f32 * radius as f32 * half);
                        painter.circle_stroke(mpos, 6.0, Stroke::new(2.0, Color32::WHITE));
                        painter.circle_stroke(mpos, 7.5, Stroke::new(1.0, Color32::BLACK));
                        let changed = if resp.dragged() || resp.clicked() {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                let px = (pos.x - c.x) / half;
                                let py = -(pos.y - c.y) / half;
                                let r = ((px * px + py * py).sqrt() as f64).min(1.0);
                                let a = (py as f64).atan2(px as f64) + turn;
                                let new_wb = params::wheel_to_wb(a, r, kind);
                                ann.wb_overrides.insert(key.to_string(), new_wb);
                                true
                            } else { false }
                        } else { false };
                        if changed { act.dirty = true; }
                        ui.horizontal(|ui| {
                            for ch in 0..3 {
                                let mut v = wb[ch];
                                let resp = ui.add(
                                    egui::DragValue::new(&mut v)
                                        .speed(0.002)
                                        .range(params::WB_RANGE.0..=params::WB_RANGE.1)
                                        .prefix(["R ", "G ", "B "][ch]),
                                );
                                if resp.changed() {
                                    wb[ch] = params::clamp(v, params::WB_RANGE);
                                    ann.wb_overrides.insert(key.to_string(), wb);
                                    act.dirty = true;
                                }
                            }
                        });
                        if ann.wb_overrides.contains_key(key) {
                            ui.horizontal(|ui| {
                                ui.small(format!(
                                    "override ({:.3}, {:.3}, {:.3}) (auto {:.3}, {:.3}, {:.3})",
                                    wb[0], wb[1], wb[2], auto_wb[0], auto_wb[1], auto_wb[2]
                                ));
                                if ui.small_button("↺ auto").clicked() {
                                    ann.wb_overrides.remove(key);
                                    act.dirty = true;
                                }
                            });
                        }
                    });
                }
                ui.separator();
            }

            // ---------------- Crop ----------------
            ui.strong("Crop");
            let auto_rect = {
                let [l, t, r, b] = img.border_or_zero();
                Some([l, t, img.width as f64 - l - r, img.height as f64 - t - b])
            };
            ui.label(format!("auto border rect: {}", fmt_rect(auto_rect)));
            ui.label(format!("effective crop: {}", fmt_rect(ann.crop_correction)));
            ui.horizontal_wrapped(|ui| {
                if ui.selectable_label(self.tool == Tool::Crop, "Draw crop [8]").clicked() {
                    self.tool = if self.tool == Tool::Crop { Tool::None } else { Tool::Crop };
                }
                if ui.button("Reset crop").clicked() {
                    if ann.crop_correction.take().is_some() { act.dirty = true; }
                }
            });
            ui.separator();

            // ---------------- Banding ----------------
            if img.banding_roll.is_some() || !img.banding.is_empty() {
                ui.strong("Scanner banding");
                let has_pattern = img.banding.first().and_then(|b| b.pattern.as_ref()).is_some();
                if has_pattern {
                    let mut k = ann.banding_strength.unwrap_or(1.0);
                    let selected = self.selected_patch.as_deref() == Some("banding_strength");
                    let mut activated = false;
                    let row = ui.vertical(|ui| {
                        let out = full_width_slider(
                            ui, &mut k, 0.0..=session::PATTERN_STRENGTH_MAX,
                            "faint pattern strength", 0.05, false, selected,
                        );
                        if out.changed {
                            let kk = (k / 0.05).round() * 0.05;
                            ann.banding_strength = Some(kk.clamp(0.0, session::PATTERN_STRENGTH_MAX));
                            act.dirty = true;
                        }
                        if out.activate {
                            activated = true;
                            select_after = Some("banding_strength".to_string());
                        }
                    });
                    if selected {
                        selected_rect = Some(row.response.rect);
                        ui.painter().rect_stroke(
                            row.response.rect.expand(3.0),
                            2.0,
                            Stroke::new(1.0, ui.visuals().selection.stroke.color),
                            StrokeKind::Outside,
                        );
                    }
                    if activated {
                        activated_rect = Some(row.response.rect);
                        activated_name = Some("banding_strength".to_string());
                    }
                    if ui.small_button("↺ strength 100%").clicked() {
                        if ann.banding_strength.take().is_some() { act.dirty = true; }
                    }
                } else {
                    ui.small("Main stripe only (no faint-band pattern in this session).");
                }
                ui.separator();
            }

            // ---------------- Orientation ----------------
            ui.strong("Orientation");
            let turn = match ann.orientation { Some(o) => o, None => self.session.auto_turn(&img) };
            ui.label(format!("shown: {}", orientation::describe(turn)));
            let dt = self.session.dt_turn(&img);
            ui.small(format!("darktable turn: {} ({})", dt, orientation::describe(dt)));
            if let Some(sug) = img.model_suggestion() {
                let s = format!("model suggestion: {}", orientation::describe(sug.get("turn").and_then(|v| v.as_i64()).unwrap_or(0) as i32));
                ui.small(s);
            }
            ui.horizontal_wrapped(|ui| {
                if ui.button("↻ 90° CW").clicked() {
                    ann.orientation = Some(orientation::turned(turn, 1));
                    act.dirty = true;
                }
                if ui.button("↺ 90° CCW").clicked() {
                    ann.orientation = Some(orientation::turned(turn, -1));
                    act.dirty = true;
                }
                if ui.button("Auto").clicked() {
                    ann.orientation = None;
                    act.dirty = true;
                }
            });
            ui.separator();

            // ---------------- Notes ----------------
            ui.strong("Notes");
            for key in ["film_base", "crop"] {
                let mut text = ann.patch_notes.get(key).cloned().unwrap_or_default();
                ui.label(format!("{} note", key));
                let resp = ui.add(egui::TextEdit::multiline(&mut text).desired_rows(2).desired_width(f32::INFINITY));
                if resp.changed() {
                    if text.is_empty() { ann.patch_notes.remove(key); } else { ann.patch_notes.insert(key.into(), text); }
                    act.dirty = true;
                }
            }
            ui.separator();
            if ui.button("Reset all corrections on this frame").clicked() {
                act.reset_frame = true;
            }
            if ui.button("Save annotations now").clicked() {
                act.save_now = true;
            }
        });
        ui.spacing_mut().scroll = prev_scroll_style;

        if let Some(name) = scrolled_to {
            if self.scroll_to_param.as_deref() == Some(name.as_str()) {
                self.scroll_to_param = None;
            }
        }
        if let Some(name) = select_after {
            self.selected_patch = Some(name);
            self.scroll_to_param = None;
        }
        if let Some(name) = activated_name {
            self.status = format!(
                "Selected {} - wheel over this row adjusts it; click elsewhere to disarm.",
                name
            );
        }
        self.param_row_rect = activated_rect.or(selected_rect);
        let changed = act.dirty || act.reset_frame || act.paste_look || act.copy_look || act.set_global || act.clear_global || act.brighten.is_some() || act.save_now;
        if act.reset_frame { self.tool = Tool::None; }
        self.apply_actions(&stem, ann, act, ctx);
        let _ = changed;
    }

    fn progress_label(&self) -> Option<String> {
        if let Some(m) = &self.reanalyzing {
            return Some(m.clone());
        }
        if self.review_building {
            return Some(match &self.review_wait_roll {
                Some(r) if !r.is_empty() => format!("Analyzing roll {r}…"),
                _ => "Analyzing roll…".to_string(),
            });
        }
        None
    }

    fn paint_progress_overlay(&self, painter: &egui::Painter, canvas: Rect) {
        let Some(label) = self.progress_label() else { return; };
        painter.rect_filled(canvas, 0.0, Color32::from_rgba_unmultiplied(0, 0, 0, 175));
        let cx = canvas.center().x;
        let cy = canvas.center().y;
        painter.text(
            pos2(cx, cy - 24.0),
            Align2::CENTER_CENTER,
            label,
            FontId::proportional(16.0),
            Color32::from_gray(235),
        );
        let bar_w = (canvas.width() * 0.6).min(420.0).max(120.0);
        let bar_h = 22.0;
        let x0 = cx - bar_w / 2.0;
        let y0 = cy + 8.0;
        let bar = Rect::from_min_size(pos2(x0, y0), vec2(bar_w, bar_h));
        painter.rect_filled(bar, 0.0, Color32::from_gray(51));
        painter.rect_stroke(bar, 0.0, Stroke::new(1.0, Color32::from_gray(85)), StrokeKind::Inside);
        let pct = self.prog_display.clamp(0.0, 100.0);
        if pct > 0.0 {
            let fill = Rect::from_min_size(
                pos2(x0, y0),
                vec2(bar_w * (pct as f32 / 100.0), bar_h),
            );
            painter.rect_filled(fill, 0.0, Color32::from_rgb(74, 144, 217));
        }
        painter.text(
            bar.center(),
            Align2::CENTER_CENTER,
            format!("{:.0}%", pct),
            FontId::proportional(13.0),
            Color32::WHITE,
        );
    }

    fn poll_analysis_progress(&mut self, ctx: &egui::Context) {
        while let Ok(pct) = self.rprog_rx.try_recv() {
            if self.reanalyzing.is_some() {
                self.prog_target = self.prog_target.max(pct.clamp(0.0, 100.0));
            }
        }
        while let Ok(pct) = self.review_prog_rx.try_recv() {
            if self.review_building {
                self.prog_target = self.prog_target.max(pct.clamp(0.0, 100.0));
            }
        }
        if self.reanalyzing.is_none() && !self.review_building {
            self.prog_target = 0.0;
            self.prog_display = 0.0;
            return;
        }
        // Python's `_animate_progress`: ease toward the real target, then
        // trickle slowly (within a small margin, < 99%) so opaque stages move.
        let tgt = self.prog_target.clamp(0.0, 100.0);
        let mut disp = self.prog_display;
        disp = disp.max(disp + (tgt - disp) * 0.25);
        let cap = (tgt + 12.0).min(99.0);
        if disp < cap {
            disp = (disp + (cap - disp) * 0.04).min(cap);
        }
        self.prog_display = disp.clamp(0.0, 100.0);
        ctx.request_repaint_after(std::time::Duration::from_millis(60));
    }

    fn ui_canvas(&mut self, ui: &mut egui::Ui, _ctx: &egui::Context) {
        let avail = ui.available_size();
        let (response, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let canvas = response.rect;
        painter.rect_filled(canvas, 0.0, Color32::from_gray(24));
        if self.session.images.is_empty() {
            let msg = if self.review_building {
                "Analyzing review roll…"
            } else {
                "No frames in session"
            };
            painter.text(canvas.center(), Align2::CENTER_CENTER, msg, FontId::proportional(18.0), Color32::from_gray(200));
            self.paint_progress_overlay(&painter, canvas);
            return;
        }

        let img = self.cur_img().clone();
        let turn = self.cur_turn();
        let (vw, vh) = orientation::out_size(turn, img.width, img.height);
        if vw == 0 || vh == 0 { return; }
        let fit = (canvas.width() / vw as f32).min(canvas.height() / vh as f32).max(1e-4);
        // wheel zoom anchored at the cursor
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if response.hovered() && scroll.abs() > 0.01 {
            let old_zoom = self.zoom;
            let new_zoom = (self.zoom * (1.0 + scroll * 0.0015)).clamp(0.1, 40.0);
            if (new_zoom - old_zoom).abs() > 1e-6 {
                if let Some(cursor) = response.hover_pos() {
                    let old_scale = fit * old_zoom;
                    let new_scale = fit * new_zoom;
                    let old_center = canvas.center() + self.pan;
                    let rel = (cursor - old_center) / old_scale;
                    let new_center = cursor - rel * new_scale;
                    self.pan = new_center - canvas.center();
                }
                self.zoom = new_zoom;
            }
        }
        let scale = fit * self.zoom;
        let size = vec2(vw as f32 * scale, vh as f32 * scale);
        let center = canvas.center() + self.pan;
        let img_rect = Rect::from_center_size(center, size);
        let clip_painter = painter.with_clip_rect(canvas);

        // pan / rubber band interaction
        if self.tool == Tool::None {
            if response.dragged_by(egui::PointerButton::Primary) {
                self.pan += response.drag_delta();
            }
        } else if response.drag_started_by(egui::PointerButton::Primary) {
            self.drag_start = ui.input(|i| i.pointer.press_origin()).or(response.interact_pointer_pos());
            self.drag_now = self.drag_start;
        } else if response.dragged_by(egui::PointerButton::Primary) {
            self.drag_now = response.interact_pointer_pos();
        } else if response.drag_stopped_by(egui::PointerButton::Primary) {
            if let (Some(a), Some(b)) = (self.drag_start, self.drag_now.or(response.interact_pointer_pos())) {
                let min = pos2(a.x.min(b.x), a.y.min(b.y));
                let max = pos2(a.x.max(b.x), a.y.max(b.y));
                if (max.x - min.x) >= 3.0 || (max.y - min.y) >= 3.0 {
                    let to_img = |p: Pos2| -> (f64, f64) {
                        let vx = (p.x - img_rect.min.x) / scale;
                        let vy = (p.y - img_rect.min.y) / scale;
                        orientation::unmap_point(turn, vx as f64, vy as f64, img.width as f64, img.height as f64)
                    };
                    let (x0, y0) = to_img(min);
                    let (x1, y1) = to_img(max);
                    let rx0 = x0.min(x1).clamp(0.0, img.width as f64);
                    let ry0 = y0.min(y1).clamp(0.0, img.height as f64);
                    let rx1 = x0.max(x1).clamp(0.0, img.width as f64);
                    let ry1 = y0.max(y1).clamp(0.0, img.height as f64);
                    let rect = [rx0, ry0, (rx1 - rx0).max(1.0), (ry1 - ry0).max(1.0)];
                    let mut ann = self.cur_ann();
                    match self.tool {
                        Tool::Crop => {
                            ann.crop_correction = Some(rect);
                            self.tool = Tool::None;
                            self.status = format!("{}: crop set", img.stem);
                        }
                        Tool::FilmBase => {
                            ann.patch_corrections.insert("film_base".into(), rect);
                            self.status = format!("{}: film-base rect set", img.stem);
                        }
                        Tool::None => {}
                    }
                    self.session.annotations.insert(img.stem.clone(), ann);
                    self.dirty = true;
                } else if self.tool == Tool::FilmBase {
                    // click: place a default small square around the click
                    if let Some(p) = self.drag_start {
                        let vx = (p.x - img_rect.min.x) / scale;
                        let vy = (p.y - img_rect.min.y) / scale;
                        let (ex, ey) = orientation::unmap_point(turn, vx as f64, vy as f64, img.width as f64, img.height as f64);
                        let w = (img.width as f64 * session::FILM_BASE_PICK_WIN_FRAC).max(16.0);
                        let h = w;
                        let rect = [(ex - w / 2.0).max(0.0), (ey - h / 2.0).max(0.0), w, h];
                        let mut ann = self.cur_ann();
                        ann.patch_corrections.insert("film_base".into(), rect);
                        self.session.annotations.insert(img.stem.clone(), ann);
                        self.dirty = true;
                        self.status = format!("{}: film-base box placed", img.stem);
                    }
                }
            }
            self.drag_start = None;
            self.drag_now = None;
        }
        // recompute geometry after possibly changing pan
        let center = canvas.center() + self.pan;
        let img_rect = Rect::from_center_size(center, size);

        if let Some(tex) = &self.tex {
            clip_painter.image(tex.id(), img_rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        } else {
            clip_painter.text(canvas.center(), Align2::CENTER_CENTER, "Rendering…", FontId::proportional(18.0), Color32::from_gray(200));
        }

        // overlays in export coordinates mapped through the shown turn
        let to_screen = |ex: f64, ey: f64| -> Pos2 {
            let (vx, vy) = orientation::map_point(turn, ex, ey, img.width as f64, img.height as f64);
            pos2(img_rect.min.x + vx as f32 * scale, img_rect.min.y + vy as f32 * scale)
        };
        let draw_export_rect = |rect: [f64; 4], stroke: Stroke, label: &str, p: &egui::Painter| {
            let [x, y, w, h] = orientation::map_rect(turn, rect, img.width as f64, img.height as f64);
            let a = pos2(img_rect.min.x + x as f32 * scale, img_rect.min.y + y as f32 * scale);
            let b = pos2(img_rect.min.x + (x + w) as f32 * scale, img_rect.min.y + (y + h) as f32 * scale);
            let r = Rect::from_two_pos(a, b);
            p.rect_stroke(r, 0.0, stroke, StrokeKind::Inside);
            if !label.is_empty() {
                p.text(pos2(r.min.x + 3.0, r.min.y + 2.0), Align2::LEFT_TOP, label, FontId::proportional(13.0), stroke.color);
            }
        };
        if self.show_markers {
            let ann = self.cur_ann();
            if let Some(r) = ann.crop_correction {
                draw_export_rect(r, Stroke::new(2.0, Color32::from_rgb(0, 230, 120)), "crop", &clip_painter);
            } else if let Some([l, t, rr, b]) = img.border {
                let auto = [l, t, img.width as f64 - l - rr, img.height as f64 - t - b];
                if auto[2] > 0.0 && auto[3] > 0.0 {
                    draw_export_rect(auto, Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 120)), "", &clip_painter);
                }
            }
            if let Some(r) = img.effective_rect(&ann, "film_base") {
                let corrected = ann.patch_corrections.contains_key("film_base");
                let color = if corrected { Color32::from_rgb(255, 220, 0) } else { Color32::from_rgb(255, 153, 0) };
                draw_export_rect(r, Stroke::new(2.0, color), "base", &clip_painter);
            }
        }
        // rubber band
        if let (Some(a), Some(b)) = (self.drag_start, self.drag_now) {
            if self.tool != Tool::None {
                let r = Rect::from_two_pos(a, b);
                clip_painter.rect_stroke(r, 0.0, Stroke::new(1.5, Color32::from_rgb(80, 170, 255)), StrokeKind::Inside);
            }
        }
        // centered progress overlay (during preset/film re-analysis or review build)
        self.paint_progress_overlay(&clip_painter, canvas);
        if self.show_histogram && self.preview_rgb.is_some() {
            let hrect = Rect::from_min_size(canvas.min + vec2(8.0, 8.0), vec2(256.0, 96.0));
            clip_painter.rect_filled(hrect, 4.0, Color32::from_rgba_unmultiplied(0, 0, 0, 160));
            let max_bin = self
                .hist
                .iter()
                .flat_map(|c| c.iter())
                .copied()
                .max()
                .unwrap_or(1)
                .max(1) as f32;
            let colors = [
                Color32::from_rgb(255, 90, 90),
                Color32::from_rgb(90, 255, 90),
                Color32::from_rgb(90, 150, 255),
            ];
            for ch in 0..3 {
                let mut pts: Vec<Pos2> = Vec::with_capacity(256);
                for i in 0..256 {
                    let v = (self.hist[ch][i] as f32 / max_bin).sqrt();
                    let x = hrect.min.x + (i as f32 / 255.0) * hrect.width();
                    let y = hrect.max.y - v * (hrect.height() - 4.0) - 2.0;
                    pts.push(pos2(x, y));
                }
                clip_painter.add(egui::Shape::line(pts, Stroke::new(1.0, colors[ch])));
            }

            // Clipping meter below the histogram, styled like the Python UI's
            // recording-level bars: H = blown highlights (red), S = crushed
            // shadows (blue), filled to CLIP_METER_FULL_PCT with a budget tick.
            const CLIP_METER_FULL_PCT: f64 = 2.0;
            const CLIP_BUDGET_PCT: f64 = 0.3;
            let mrect = Rect::from_min_size(
                pos2(hrect.min.x, hrect.max.y + 4.0),
                vec2(hrect.width(), 50.0),
            );
            clip_painter.rect_filled(mrect, 4.0, Color32::from_rgba_unmultiplied(0, 0, 0, 160));
            let title_color = if self.show_clipping {
                Color32::from_rgb(255, 136, 136)
            } else {
                Color32::from_gray(230)
            };
            clip_painter.text(
                pos2(mrect.min.x + 6.0, mrect.min.y + 4.0),
                Align2::LEFT_TOP,
                if self.show_clipping { "Clipping  (L: ON)" } else { "Clipping  (L)" },
                FontId::proportional(12.0),
                title_color,
            );
            let pad = 4.0;
            let row_h = 12.0;
            let label_w = 16.0;
            let pct_w = 48.0;
            let bx0 = mrect.min.x + pad + label_w;
            let bx1 = mrect.max.x - pad - pct_w;
            let rows = [
                ("H", Color32::from_rgb(255, 48, 48), self.clip_hi_pct, true),
                ("S", Color32::from_rgb(64, 128, 255), self.clip_lo_pct, false),
            ];
            for (ri, (lab, color, val, is_hi)) in rows.iter().enumerate() {
                let ry = mrect.min.y + 22.0 + ri as f32 * (row_h + 4.0);
                let cy = ry + row_h * 0.5;
                let mono = FontId::monospace(11.0);
                clip_painter.text(
                    pos2(mrect.min.x + pad, cy),
                    Align2::LEFT_CENTER,
                    *lab,
                    mono.clone(),
                    Color32::from_gray(204),
                );
                let bar = Rect::from_min_max(pos2(bx0, ry), pos2(bx1, ry + row_h));
                clip_painter.rect_filled(bar, 0.0, Color32::BLACK);
                let frac = (*val / CLIP_METER_FULL_PCT).clamp(0.0, 1.0) as f32;
                if frac > 0.0 {
                    let fill = Rect::from_min_size(bar.min, vec2(bar.width() * frac, bar.height()));
                    clip_painter.rect_filled(fill, 0.0, *color);
                }
                clip_painter.rect_stroke(
                    bar,
                    0.0,
                    Stroke::new(1.0, Color32::from_gray(85)),
                    StrokeKind::Inside,
                );
                if *is_hi {
                    let tx = bx0 + (bx1 - bx0) * (CLIP_BUDGET_PCT / CLIP_METER_FULL_PCT) as f32;
                    clip_painter.line_segment(
                        [pos2(tx, ry - 1.0), pos2(tx, ry + row_h + 1.0)],
                        Stroke::new(1.0, Color32::from_rgb(255, 215, 0)),
                    );
                }
                let over = *is_hi && *val > CLIP_BUDGET_PCT;
                clip_painter.text(
                    pos2(bx1 + 3.0, cy),
                    Align2::LEFT_CENTER,
                    format!("{:.2}%", val),
                    mono,
                    if over { Color32::from_rgb(255, 96, 96) } else { Color32::from_gray(204) },
                );
            }
        }
        // pipette readout
        if let (Some(pos), Some(rgb)) = (response.hover_pos(), &self.preview_rgb) {
            if img_rect.contains(pos) {
                let vx = (pos.x - img_rect.min.x) / scale;
                let vy = (pos.y - img_rect.min.y) / scale;
                let (ex, ey) = orientation::unmap_point(turn, vx as f64, vy as f64, img.width as f64, img.height as f64);
                let (pw, ph) = self.preview_dims;
                if pw > 0 && ph > 0 && ex >= 0.0 && ey >= 0.0 && ex < img.width as f64 && ey < img.height as f64 {
                    let px = ((ex / img.width as f64) * pw as f64).floor() as usize;
                    let py = ((ey / img.height as f64) * ph as f64).floor() as usize;
                    let px = px.min(pw - 1);
                    let py = py.min(ph - 1);
                    let i = (py * pw + px) * 3;
                    self.pipette = Some((rgb[i], rgb[i + 1], rgb[i + 2]));
                }
            } else {
                self.pipette = None;
            }
        } else {
            self.pipette = None;
        }
        let _ = to_screen;
    }

    fn ui_status(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(format!("Tool: {}", match self.tool {
                Tool::None => "pan/zoom (1 film base, 8 crop)",
                Tool::FilmBase => "film base - click or drag a box",
                Tool::Crop => "crop - drag a box",
            }));
            if let Some((r, g, b)) = self.pipette {
                ui.separator();
                ui.colored_label(Color32::from_rgb(r, g, b), format!("RGB {}, {}, {}", r, g, b));
            }
            ui.separator();
            ui.label(&self.status);
        });
    }

    fn update_banding_fix(&mut self, ctx: &egui::Context) {
        let frozen = reanalyze::frozen_kinds(&self.session);
        let looks_frozen = frozen.contains("film_base") || frozen.contains("look");
        if looks_frozen && reanalyze::approved_base_override(&self.session).is_none() {
            self.status = "Can't update the scanner-banding fix here: this ground-truth session's stored settings don't say which film base you approved, so the new analysis couldn't keep it.".into();
            return;
        }
        let sources = &self.session.sources;
        let missing: Vec<String> = self
            .session
            .images
            .iter()
            .filter(|im| {
                !sources
                    .get(&im.stem)
                    .map(|p| std::path::Path::new(p).is_file())
                    .unwrap_or(false)
            })
            .map(|im| im.stem.clone())
            .collect();
        if !missing.is_empty() {
            self.status = format!(
                "Can't update the scanner-banding fix: {} frame(s) have no scanner file ({}; source_paths.txt next to the roll's TIFFs names them). Their fix would be lost, so nothing ran.",
                missing.len(),
                missing.iter().take(4).cloned().collect::<Vec<_>>().join(", ")
            );
        } else {
            self.start_reanalysis(
                ctx,
                self.current_preset_label.clone(),
                true,
                self.bw_mode.clone(),
                true,
            );
        }
    }

    fn ui_menu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut cmds: Vec<MenuCmd> = Vec::new();
        let review_mode = self.review_mode;
        let run_mode = self.run_mode;
        let gt_source = self.session.gt_source.is_some();
        let bw_mode = self.bw_mode.clone();
        let review_source = self.review_source.clone();
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("View", |ui| {
                if menu_check_item(ui, "Negative (raw, uninverted) view", self.view_negative, "V") {
                    cmds.push(MenuCmd::ToggleNegative);
                }
                if menu_check_item(ui, "Algorithm default render (vs corrected)", self.compare_default, "X") {
                    cmds.push(MenuCmd::ToggleDefault);
                }
                ui.separator();
                if menu_check_item(ui, "Vignette correction", self.vignette_on, "N") {
                    cmds.push(MenuCmd::ToggleVignette);
                }
                if menu_check_item(ui, "Scanner banding fix (film-scanner rolls)", self.banding_on, "K") {
                    cmds.push(MenuCmd::ToggleBanding);
                }
                ui.separator();
                ui.menu_button("Analysis-crop view  (M cycles)", |ui| {
                    for (val, lbl) in [(0u8, "Normal view"), (1, "Analysis crop"), (2, "Hide rejected")] {
                        if menu_radio_item(ui, lbl, self.mask_view == val, "") {
                            cmds.push(MenuCmd::SetMaskView(val));
                        }
                    }
                });
                if review_mode {
                    ui.menu_button("Calibration review source  (R cycles)", |ui| {
                        for (src, lbl) in [
                            ("fitted", "Fitted (this session)"),
                            ("gt", "Ground truth (annotation)"),
                            ("live", "Live (preset)"),
                        ] {
                            if menu_radio_item(ui, lbl, review_source == src, "") {
                                cmds.push(MenuCmd::SetReviewSource(src.to_string()));
                            }
                        }
                    });
                }
                ui.separator();
                if menu_check_item(ui, "RGB histogram", self.show_histogram, "T") {
                    cmds.push(MenuCmd::ToggleHistogram);
                }
                if menu_check_item(ui, "Clip overlay", self.show_clipping, "L") {
                    cmds.push(MenuCmd::ToggleClipping);
                }
                ui.separator();
                if menu_item(ui, "Fit to window", "F", true) {
                    cmds.push(MenuCmd::Fit);
                }
                if menu_item(ui, "Zoom in", "+", true) {
                    cmds.push(MenuCmd::Zoom(2.0));
                }
                if menu_item(ui, "Zoom out", "-", true) {
                    cmds.push(MenuCmd::Zoom(0.5));
                }
                ui.separator();
                if menu_check_item(ui, "Markers", self.show_markers, "H") {
                    cmds.push(MenuCmd::ToggleMarkers);
                }
                if menu_check_item(ui, "Display color management", self.color_manage, "P") {
                    cmds.push(MenuCmd::ToggleColorManage);
                }
            });
            ui.menu_button("Select", |ui| {
                if menu_item(ui, "Film base patch", "1", true) {
                    cmds.push(MenuCmd::SelectPatch("film_base".into()));
                }
                ui.separator();
                for (name, label, key) in [
                    ("D_max", "D max (dynamic range)", "0"),
                    ("offset", "Scan exposure bias", "9"),
                    ("black", "Paper black", "4"),
                    ("gamma", "Paper grade (gamma)", "5"),
                    ("soft_clip", "Paper gloss (soft clip)", "6"),
                    ("exposure", "Print exposure", "7"),
                ] {
                    if menu_item(ui, label, key, true) {
                        cmds.push(MenuCmd::SelectPatch(name.into()));
                    }
                }
                ui.separator();
                if menu_item(ui, "Crop (true content)", "8", true) {
                    cmds.push(MenuCmd::SelectPatch("crop".into()));
                }
                ui.separator();
                if menu_item(ui, "Clear correction for selection", "C", true) {
                    cmds.push(MenuCmd::ClearCorrection);
                }
                if menu_item(ui, "Clear selection", "", true) {
                    cmds.push(MenuCmd::ClearSelection);
                }
            });
            ui.menu_button("Adjust", |ui| {
                if menu_item(ui, "Brighter (black →, hold highlights)", "]", true) {
                    cmds.push(MenuCmd::Brighten(0.05));
                }
                if menu_item(ui, "Darker (black ←, hold highlights)", "[", true) {
                    cmds.push(MenuCmd::Brighten(-0.05));
                }
                ui.separator();
                ui.menu_button("Orientation", |ui| {
                    if menu_item(ui, "Turn 90° clockwise", "Ctrl+]", true) {
                        cmds.push(MenuCmd::Turn(1));
                    }
                    if menu_item(ui, "Turn 90° counter-clockwise", "Ctrl+[", true) {
                        cmds.push(MenuCmd::Turn(-1));
                    }
                    if menu_item(ui, "Turn 180°", "", true) {
                        cmds.push(MenuCmd::Turn(2));
                    }
                    if menu_item(ui, "Back to the automatic orientation (darktable's, else the model's suggestion)", "", true) {
                        cmds.push(MenuCmd::ResetTurn);
                    }
                });
                ui.separator();
                if menu_item(ui, "Set global film base from this frame", "", true) {
                    cmds.push(MenuCmd::SetGlobalBase);
                }
                if menu_item(ui, "Clear global film-base override", "", true) {
                    cmds.push(MenuCmd::ClearGlobalBase);
                }
                if menu_item(ui, "Re-analyze roll with current film base", "", true) {
                    cmds.push(MenuCmd::ReanalyzeBase);
                }
                ui.separator();
                if run_mode {
                    ui.menu_button("Film type  (re-analyzes)", |ui| {
                        for (mode, text) in [("auto", "Auto (detect)"), ("on", "Black & white"), ("off", "Colour")] {
                            if menu_radio_item(ui, text, bw_mode == mode, "") {
                                cmds.push(MenuCmd::SetBwMode(mode.to_string()));
                            }
                        }
                    });
                    ui.separator();
                }
                if menu_item(ui, "Copy look from this frame (print + wb - no crop)", "Ctrl+C", true) {
                    cmds.push(MenuCmd::CopyLook);
                }
                if menu_item(ui, "Paste look onto this frame (keeps its crop)", "Ctrl+V", true) {
                    cmds.push(MenuCmd::PasteLook);
                }
                if menu_item(ui, "Reset look on this frame (print + wheels, as C on each - keeps crop + film base)", "", true) {
                    cmds.push(MenuCmd::ResetLookThis);
                }
                if menu_item(ui, "Reset look on ALL frames…", "", true) {
                    cmds.push(MenuCmd::ResetLookAll);
                }
                ui.separator();
                if menu_item(ui, "Snapshot current settings", "S", true) {
                    cmds.push(MenuCmd::TakeSnapshot);
                }
                if menu_item(ui, "Restore to snapshot", "Z", true) {
                    cmds.push(MenuCmd::RestoreSnapshot);
                }
                if menu_item(ui, "Compare with snapshot", "D", true) {
                    cmds.push(MenuCmd::CompareSnapshot);
                }
                ui.separator();
                ui.menu_button("Faint scanner bands (film-scanner rolls)", |ui| {
                    if menu_item(ui, "Stronger (+5%)", "", true) {
                        cmds.push(MenuCmd::StepPatternStrength(1));
                    }
                    if menu_item(ui, "Weaker (−5%)", "", true) {
                        cmds.push(MenuCmd::StepPatternStrength(-1));
                    }
                    if menu_item(ui, "Back to 100% (the analysis' own)", "", true) {
                        cmds.push(MenuCmd::SetPatternStrength(1.0));
                    }
                });
            });
            if gt_source {
                ui.menu_button("Ground truth", |ui| {
                    if menu_item(ui, "Save as new ground-truth session…", "", true) {
                        cmds.push(MenuCmd::SaveGtNew);
                    }
                    if menu_item(ui, "Update scanner banding fix (film-scanner rolls)…", "", true) {
                        cmds.push(MenuCmd::UpdateBandingFix);
                    }
                });
            } else if run_mode {
                ui.menu_button("Ground truth", |ui| {
                    if menu_item(ui, "Save as ground-truth roll…", "", true) {
                        cmds.push(MenuCmd::SaveGtRoll);
                    }
                });
            }
            ui.menu_button("Navigate", |ui| {
                if menu_item(ui, "Next image", "Space", true) {
                    cmds.push(MenuCmd::NextImage);
                }
                if menu_item(ui, "Previous image", "B", true) {
                    cmds.push(MenuCmd::PrevImage);
                }
                ui.separator();
                if menu_item(ui, "Film-base frame", "G", true) {
                    cmds.push(MenuCmd::FilmBase);
                }
                if menu_item(ui, "Next orientation to check (model unsure)", "O", true) {
                    cmds.push(MenuCmd::NextOrientation);
                }
            });
            ui.menu_button("Help", |ui| {
                if menu_item(ui, "Marker legend…", "", true) {
                    cmds.push(MenuCmd::ShowLegend);
                }
                if menu_item(ui, "Mouse & keyboard shortcuts…", "", true) {
                    cmds.push(MenuCmd::ShowShortcuts);
                }
            });
        });
        for cmd in cmds {
            match cmd {
                MenuCmd::ToggleNegative => {
                    self.view_negative = !self.view_negative;
                    self.trigger_render();
                }
                MenuCmd::ToggleDefault => {
                    self.compare_default = !self.compare_default;
                    if self.compare_default { self.compare_snapshot = false; }
                    self.trigger_render();
                }
                MenuCmd::ToggleVignette => {
                    self.vignette_on = !self.vignette_on;
                    self.trigger_render();
                }
                MenuCmd::ToggleBanding => {
                    self.banding_on = !self.banding_on;
                    self.trigger_render();
                }
                MenuCmd::SetMaskView(v) => self.set_mask_view(v, ctx),
                MenuCmd::SetReviewSource(s) => self.set_review_source(&s, ctx),
                MenuCmd::ToggleHistogram => self.show_histogram = !self.show_histogram,
                MenuCmd::ToggleClipping => {
                    self.show_clipping = !self.show_clipping;
                    self.trigger_render();
                }
                MenuCmd::Fit => self.fit_view(),
                MenuCmd::Zoom(f) => self.zoom_step(f),
                MenuCmd::ToggleMarkers => self.show_markers = !self.show_markers,
                MenuCmd::ToggleColorManage => self.toggle_color_manage(ctx),
                MenuCmd::SelectPatch(name) => self.select_patch(&name),
                MenuCmd::ClearCorrection => self.clear_selected_correction(ctx),
                MenuCmd::ClearSelection => self.clear_selection(),
                MenuCmd::Brighten(d) => {
                    let mut act = Actions::default();
                    act.brighten = Some(d);
                    self.run_actions_current(act, ctx);
                }
                MenuCmd::Turn(q) => self.turn_current(q, ctx),
                MenuCmd::ResetTurn => self.reset_turn_current(ctx),
                MenuCmd::SetGlobalBase => {
                    let mut act = Actions::default();
                    act.set_global = true;
                    self.run_actions_current(act, ctx);
                }
                MenuCmd::ClearGlobalBase => {
                    let mut act = Actions::default();
                    act.clear_global = true;
                    self.run_actions_current(act, ctx);
                }
                MenuCmd::ReanalyzeBase => self.reanalyze_for_base(ctx),
                MenuCmd::SetBwMode(mode) => self.change_film_type(&mode, ctx),
                MenuCmd::CopyLook => {
                    let mut act = Actions::default();
                    act.copy_look = true;
                    self.run_actions_current(act, ctx);
                }
                MenuCmd::PasteLook => {
                    let mut act = Actions::default();
                    act.paste_look = true;
                    self.run_actions_current(act, ctx);
                }
                MenuCmd::ResetLookThis => self.reset_look(false, ctx),
                MenuCmd::ResetLookAll => {
                    let n = self.look_edit_indices().len();
                    if n == 0 {
                        self.status = "No look edits to reset on any frame.".into();
                    } else {
                        self.reset_look_all_confirm = Some(n);
                    }
                }
                MenuCmd::TakeSnapshot => self.take_snapshot(),
                MenuCmd::RestoreSnapshot => self.restore_snapshot(ctx),
                MenuCmd::CompareSnapshot => self.toggle_snapshot_compare(),
                MenuCmd::SetPatternStrength(k) => self.set_pattern_strength(k, ctx),
                MenuCmd::StepPatternStrength(d) => self.step_pattern_strength(d, ctx),
                MenuCmd::SaveGtRoll => self.open_gt_roll_dialog(),
                MenuCmd::SaveGtNew => self.open_gt_dialog(),
                MenuCmd::UpdateBandingFix => self.update_banding_fix(ctx),
                MenuCmd::NextImage => {
                    if self.current + 1 < self.session.images.len() {
                        let i = self.current + 1;
                        self.select_frame(ctx, i);
                    }
                }
                MenuCmd::PrevImage => {
                    if self.current > 0 {
                        let i = self.current - 1;
                        self.select_frame(ctx, i);
                    }
                }
                MenuCmd::FilmBase => self.go_to_film_base(ctx),
                MenuCmd::NextOrientation => self.next_orientation_to_check(ctx),
                MenuCmd::ShowLegend => self.legend_open = true,
                MenuCmd::ShowShortcuts => self.shortcuts_open = true,
            }
        }
    }

    fn ui_help_popups(&mut self, ctx: &egui::Context) {
        if self.legend_open {
            let mut open = self.legend_open;
            egui::Window::new("Marker legend")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    for (symbol, rgb, label) in LEGEND_ENTRIES {
                        ui.horizontal(|ui| {
                            ui.colored_label(Color32::from_rgb(rgb.0, rgb.1, rgb.2), *symbol);
                            ui.label(*label);
                        });
                    }
                });
            self.legend_open = open;
        }
        if self.shortcuts_open {
            let mut open = self.shortcuts_open;
            egui::Window::new("Mouse & keyboard shortcuts")
                .open(&mut open)
                .collapsible(false)
                .resizable(true)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().max_height(560.0).show(ui, |ui| {
                        ui.monospace(SHORTCUTS_TEXT);
                    });
                });
            self.shortcuts_open = open;
        }
    }

    fn ui_reset_look_confirm(&mut self, ctx: &egui::Context) {
        let Some(n) = self.reset_look_all_confirm else { return; };
        let mut reset = false;
        let mut cancel = false;
        egui::Window::new("Reset look on all frames")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label(format!(
                    "Remove your print-param and wheel edits on {n} frame(s)? Each then shows the preset's values.\n\nCrops, the film base and notes stay. Every reset frame is snapshotted first: Z on it brings its look back (this window only)."
                ));
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Reset look").clicked() { reset = true; }
                    if ui.button("Cancel").clicked() { cancel = true; }
                });
            });
        if reset {
            self.reset_look_all_confirm = None;
            self.reset_look(true, ctx);
        } else if cancel {
            self.reset_look_all_confirm = None;
        }
    }

    fn ui_close_dialog(&mut self, ctx: &egui::Context) {
        if !self.close_dialog { return; }
        let mut finish = false;
        let mut cancel = false;
        egui::Window::new("Finish editing")
            .collapsible(false)
            .resizable(false)
            .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label("What should happen when this window closes?");
                ui.add_space(6.0);
                ui.checkbox(&mut self.close_apply, "Apply annotations back to darktable");
                ui.add_enabled_ui(self.delete_enabled, |ui| {
                    ui.checkbox(&mut self.close_delete, "Delete the temporary export folder");
                });
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui.button("Finish").clicked() { finish = true; }
                    if ui.button("Cancel").clicked() { cancel = true; }
                });
            });
        if cancel {
            self.close_dialog = false;
        }
        if finish {
            let apply = self.close_apply;
            let del = self.close_delete && self.delete_enabled;
            let dir = self.session.handoff_dir.clone();
            if let Err(e) = session::write_close_choices(&dir, apply, del) {
                self.status = format!("Close choices failed: {}", e);
            }
            self.finalize(apply);
            self.close_dialog = false;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        // Only a focused text edit should swallow the single-key shortcuts; other
        // widgets (sliders, etc.) are not typing text.
        let wants_kb = ctx.text_edit_focused();
        let mut next_frame = false;
        let mut prev_frame = false;
        let mut turn: Option<i32> = None;
        let mut toggle_vig = false;
        let mut toggle_band = false;
        let mut toggle_def = false;
        let mut toggle_neg = false;
        let mut toggle_mask = false;
        let mut toggle_clip = false;
        let mut toggle_hist = false;
        let mut toggle_markers = false;
        let mut toggle_cm = false;
        let mut toggle_review = false;
        let mut take_snap = false;
        let mut restore_snap = false;
        let mut cmp_snap = false;
        let mut bright: Option<f64> = None;
        let mut go_fb = false;
        let mut next_orient = false;
        let mut fit = false;
        let mut zoom: Option<f32> = None;
        let mut pan: Vec2 = Vec2::ZERO;
        let mut clear_sel = false;
        let mut copy_look = false;
        let mut paste_look = false;
        let mut select_name: Option<String> = None;
        let mut set_tool: Option<Tool> = None;
        ctx.input(|i| {
            if i.key_pressed(egui::Key::Escape) { set_tool = Some(Tool::None); }
            if wants_kb { return; }
            if i.key_pressed(egui::Key::Space) { next_frame = true; }
            if i.key_pressed(egui::Key::B) { prev_frame = true; }
            if i.key_pressed(egui::Key::ArrowLeft) { pan.x += 40.0; }
            if i.key_pressed(egui::Key::ArrowRight) { pan.x -= 40.0; }
            if i.key_pressed(egui::Key::ArrowUp) { pan.y += 40.0; }
            if i.key_pressed(egui::Key::ArrowDown) { pan.y -= 40.0; }
            if i.key_pressed(egui::Key::F) { fit = true; }
            if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) { zoom = Some(2.0); }
            if i.key_pressed(egui::Key::Minus) { zoom = Some(0.5); }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::CloseBracket) { turn = Some(1); }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::OpenBracket) { turn = Some(-1); }
            // egui-winit turns Ctrl+C / Ctrl+V into Event::Copy / Event::Paste
            // (they never arrive as Event::Key(C/V)), so listen for those.
            for ev in &i.events {
                match ev {
                    egui::Event::Copy => copy_look = true,
                    egui::Event::Paste(_) => paste_look = true,
                    _ => {}
                }
            }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::C) { copy_look = true; }
            if i.modifiers.ctrl && i.key_pressed(egui::Key::V) { paste_look = true; }
            if i.modifiers.ctrl { return; }
            if i.key_pressed(egui::Key::N) { toggle_vig = true; }
            if i.key_pressed(egui::Key::K) { toggle_band = true; }
            if i.key_pressed(egui::Key::X) { toggle_def = true; }
            if i.key_pressed(egui::Key::V) { toggle_neg = true; }
            if i.key_pressed(egui::Key::M) { toggle_mask = true; }
            if i.key_pressed(egui::Key::L) { toggle_clip = true; }
            if i.key_pressed(egui::Key::T) { toggle_hist = true; }
            if i.key_pressed(egui::Key::H) { toggle_markers = true; }
            if i.key_pressed(egui::Key::P) { toggle_cm = true; }
            if i.key_pressed(egui::Key::R) { toggle_review = true; }
            if i.key_pressed(egui::Key::S) { take_snap = true; }
            if i.key_pressed(egui::Key::Z) { restore_snap = true; }
            if i.key_pressed(egui::Key::D) { cmp_snap = true; }
            if i.key_pressed(egui::Key::CloseBracket) { bright = Some(0.05); }
            if i.key_pressed(egui::Key::OpenBracket) { bright = Some(-0.05); }
            if i.key_pressed(egui::Key::Num1) { set_tool = Some(Tool::FilmBase); select_name = Some("film_base".into()); }
            if i.key_pressed(egui::Key::Num8) { set_tool = Some(Tool::Crop); select_name = Some("crop".into()); }
            if i.key_pressed(egui::Key::Num0) { select_name = Some("D_max".into()); }
            if i.key_pressed(egui::Key::Num9) { select_name = Some("offset".into()); }
            if i.key_pressed(egui::Key::Num4) { select_name = Some("black".into()); }
            if i.key_pressed(egui::Key::Num5) { select_name = Some("gamma".into()); }
            if i.key_pressed(egui::Key::Num6) { select_name = Some("soft_clip".into()); }
            if i.key_pressed(egui::Key::Num7) { select_name = Some("exposure".into()); }
            if i.key_pressed(egui::Key::C) { clear_sel = true; }
            if i.key_pressed(egui::Key::G) { go_fb = true; }
            if i.key_pressed(egui::Key::O) { next_orient = true; }
        });
        let n = self.session.images.len();
        if next_frame && self.current + 1 < n {
            self.select_frame(ctx, self.current + 1);
        }
        if prev_frame && self.current > 0 {
            self.select_frame(ctx, self.current - 1);
        }
        if let Some(t) = set_tool {
            self.tool = t;
        }
        if let Some(name) = select_name {
            self.select_patch(&name);
            if let Some(t) = set_tool {
                self.tool = t;
            }
        }
        if let Some(q) = turn { self.turn_current(q, ctx); }
        if go_fb { self.go_to_film_base(ctx); }
        if next_orient { self.next_orientation_to_check(ctx); }
        if fit { self.fit_view(); }
        if let Some(f) = zoom { self.zoom_step(f); }
        if pan != Vec2::ZERO { self.pan += pan; }
        if clear_sel { self.clear_selected_correction(ctx); }
        if copy_look || paste_look {
            let mut act = Actions::default();
            act.copy_look = copy_look;
            act.paste_look = paste_look;
            self.run_actions_current(act, ctx);
        }
        if toggle_vig { self.vignette_on = !self.vignette_on; self.trigger_render(); }
        if toggle_band { self.banding_on = !self.banding_on; self.trigger_render(); }
        if toggle_def { self.compare_default = !self.compare_default; if self.compare_default { self.compare_snapshot = false; } self.trigger_render(); }
        if toggle_neg { self.view_negative = !self.view_negative; self.trigger_render(); }
        if toggle_mask {
            self.set_mask_view((self.mask_view + 1) % 3, ctx);
        }
        if toggle_clip { self.show_clipping = !self.show_clipping; self.trigger_render(); }
        if toggle_hist { self.show_histogram = !self.show_histogram; }
        if toggle_markers { self.show_markers = !self.show_markers; }
        if toggle_cm { self.toggle_color_manage(ctx); }
        if toggle_review { self.toggle_review_source(ctx); }
        if take_snap { self.take_snapshot(); }
        if restore_snap { self.restore_snapshot(ctx); }
        if cmp_snap { self.toggle_snapshot_compare(); }
        if let Some(d) = bright {
            let mut act = Actions::default();
            act.brighten = Some(d);
            self.run_actions_current(act, ctx);
        }
    }
}

impl eframe::App for NegadoctorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.front.tick(&ctx);
        // Window close interception (apply mode asks first)
        if ctx.input(|i| i.viewport().close_requested()) && !self.finalized {
            if self.apply_mode && !self.close_dialog && !self.session.images.is_empty() {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.close_dialog = true;
            }
        }
        self.handle_shortcuts(&ctx);
        self.poll_thumbs(&ctx);
        self.poll_review_build(&ctx);
        self.poll_reanalysis(&ctx);
        self.poll_results(&ctx);
        self.poll_analysis_progress(&ctx);
        if self.dirty && !self.in_flight {
            self.spawn_render();
        }
        if !self.autoswitch_triggered {
            if let Some(label) = self.autoswitch.clone() {
                if self.tex.is_some() && self.reanalyzing.is_none() {
                    self.autoswitch_triggered = true;
                    self.start_reanalysis(&ctx, label, false, self.bw_mode.clone(), false);
                }
            }
        }
        if let Some(src) = self.review_autosrc.clone() {
            if !self.review_autosrc_done
                && self.tex.is_some()
                && self.reanalyzing.is_none()
            {
                self.review_autosrc_done = true;
                self.set_review_source(&src, &ctx);
            }
        }
        if self.autoupdate_banding && !self.autoupdate_done
            && self.tex.is_some() && self.reanalyzing.is_none()
        {
            self.autoupdate_done = true;
            self.start_reanalysis(
                &ctx,
                self.current_preset_label.clone(),
                true,
                self.bw_mode.clone(),
                true,
            );
        }
        if let Some(name) = self.autosave_gt.clone() {
            if !self.autosave_gt_done
                && self.tex.is_some()
                && self.reanalyzing.is_none()
                && (!self.autoupdate_banding || self.autoupdate_done)
            {
                self.autosave_gt_done = true;
                let mut reviewed = reanalyze::source_reviewed(&self.session);
                if reviewed.is_empty() {
                    reviewed = ["film_base", "crop", "look", "orientation"]
                        .iter()
                        .map(|s| s.to_string())
                        .collect();
                }
                match reanalyze::save_gt_session_as(&mut self.session, &name, &reviewed) {
                    Ok(p) => self.repoint_gt(&ctx, &p),
                    Err(e) => self.status = format!("Save as new GT failed: {e:#}"),
                }
            }
        }
        // test-only auto-close hook (NEGA_UI_AUTOCLOSE): after the first frame
        // has rendered (or failed), finish exactly like the close dialog would
        if !self.autoclose_done {
            if let Some(mode) = self.autoclose.clone() {
                let hooks_ok = (self.autoswitch.is_none()
                    || (self.autoswitch_triggered && self.reanalyzing.is_none()))
                    && (!self.autoupdate_banding
                        || (self.autoupdate_done && self.reanalyzing.is_none()))
                    && (self.autosave_gt.is_none() || self.autosave_gt_done)
                    && (self.review_autosrc.is_none() || self.review_autosrc_done)
                    && !self.review_building
                    && self.review_wait_roll.is_none();
                let ready = self.tex.is_some()
                    || self.latest_error.is_some()
                    || (self.session.images.is_empty() && !self.review_mode);
                if hooks_ok && ready {
                    self.autoclose_done = true;
                    let apply = !matches!(mode.as_str(), "0" | "no" | "discard" | "false");
                    let del = mode == "delete" && self.delete_enabled;
                    if let Err(e) = session::write_close_choices(&self.session.handoff_dir, apply, del) {
                        self.status = format!("Close choices failed: {}", e);
                    }
                    self.finalize(apply);
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
        // keep the displayed texture's turn in sync with the frame's orientation
        if !self.session.images.is_empty() && self.preview_rgb.is_some() && self.tex_turn != self.cur_turn() {
            self.rebuild_turn_texture(&ctx);
        }

        egui::Panel::top("menubar").show(ui, |ui| {
            self.ui_menu(ui, &ctx);
        });
        egui::Panel::top("toolbar").show(ui, |ui| {
            self.ui_top(ui, &ctx);
        });
        egui::Panel::bottom("status").show(ui, |ui| {
            self.ui_status(ui);
        });
        egui::Panel::left("frames").resizable(true).default_size(150.0).min_size(90.0).show(ui, |ui| {
            self.ui_left(ui, &ctx);
        });
        egui::Panel::right("controls").resizable(true).default_size(360.0).min_size(300.0).show(ui, |ui| {
            self.ui_right(ui, &ctx);
        });
        egui::CentralPanel::no_frame().show(ui, |ui| {
            self.ui_canvas(ui, &ctx);
        });
        // A click anywhere outside the armed slider row disarms wheel editing
        // on that parameter (clicking a label / number / rail arms it again).
        if self.selected_patch.as_deref().map(is_slider_param).unwrap_or(false) {
            if let Some(rect) = self.param_row_rect {
                let clicked_outside = ctx.input(|i| {
                    i.pointer.any_click()
                        && i.pointer
                            .interact_pos()
                            .map_or(false, |p| !rect.contains(p))
                });
                if clicked_outside {
                    self.selected_patch = None;
                }
            }
        }
        self.ui_close_dialog(&ctx);
        self.ui_gt_dialog(&ctx);
        self.ui_gt_roll_dialog(&ctx);
        self.ui_gt_roll_info(&ctx);
        self.ui_help_popups(&ctx);
        self.ui_reset_look_confirm(&ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if !self.finalized {
            if !self.session.images.is_empty() {
                let _ = session::write_close_choices(&self.session.handoff_dir, false, false);
                self.finalize(false);
            } else {
                let _ = session::write_debug_report(&self.session);
            }
        }
        self.session.cleanup();
    }
}

fn render_thumb_job(generation: u64, job: ThumbJob) -> Option<ThumbResult> {
    let path = std::path::Path::new(&job.path);
    if !path.is_file() {
        return None;
    }
    let bands = if job.bands.is_empty() { None } else { Some(job.bands.as_slice()) };
    let loaded = imageio::load_frame(path, job.vignette.as_ref(), bands).ok()?;
    let (w, h) = (loaded.width, loaded.height);
    if w == 0 || h == 0 {
        return None;
    }
    // Render at <= 320 px (Python's _THUMB_RENDER_MAX), then downscale to the
    // strip's 160 px width like the current frame's own thumbnail.
    let max_side = 320usize;
    let long = w.max(h);
    let (lw, lh) = if long > max_side {
        let s = max_side as f64 / long as f64;
        (
            ((w as f64 * s).round() as usize).max(1),
            ((h as f64 * s).round() as usize).max(1),
        )
    } else {
        (w, h)
    };
    let lin = if (lw, lh) == (w, h) {
        loaded.lin.clone()
    } else {
        imageio::downscale_lin(&loaded.lin, w, h, lw, lh)
    };
    let rgb = params::render_srgb8(&lin, lw, lh, &job.params);
    let twt = 160usize;
    let tht = ((lh.max(1) as f64) * twt as f64 / lw.max(1) as f64).round().max(1.0) as usize;
    let small = imageio::downscale_rgb8(&rgb, lw, lh, twt, tht);
    Some(ThumbResult {
        generation,
        stem: job.stem,
        w: twt,
        h: tht,
        rgb: small,
    })
}

fn render_job(
    generation: u64,
    img: ImageData,
    ann: Annotation,
    vignette_on: bool,
    banding_on: bool,
    compare_default: bool,
    view_negative: bool,
    cache: Arc<Mutex<Option<CachedLin>>>,
    active_base: Option<GlobalBase>,
    snapshot_params: Option<Params>,
) -> RenderResult {
    let stem = img.stem.clone();
    let strength = ann.banding_strength.unwrap_or(1.0).clamp(0.0, session::PATTERN_STRENGTH_MAX);
    let bits = strength.to_bits();
    let mut cached: Option<(Arc<LoadedFrame>, Arc<Vec<f32>>, usize, usize)> = None;
    if let Ok(g) = cache.lock() {
        if let Some(c) = g.as_ref() {
            if c.stem == stem && c.vignette_on == vignette_on && c.banding_on == banding_on && c.strength_bits == bits {
                cached = Some((c.full.clone(), c.preview.clone(), c.pw, c.ph));
            }
        }
    }
    let (full, preview, pw, ph) = match cached {
        Some(v) => v,
        None => {
            let path = match img.negative_path.as_deref() {
                Some(p) => PathBuf::from(p),
                None => {
                    return RenderResult {
                        generation, stem, rgb: Arc::new(Vec::new()), w: 0, h: 0, params: None, corrected: false,
                        error: Some("frame has no negative_path".into()),
                    };
                }
            };
            let vig = if vignette_on { img.vignette.as_ref() } else { None };
            let bands = if banding_on && !img.banding.is_empty() {
                banding::frame_bands(&img.banding, strength)
            } else {
                Vec::new()
            };
            let full = match imageio::load_frame(&path, vig, if bands.is_empty() { None } else { Some(&bands) }) {
                Ok(f) => Arc::new(f),
                Err(e) => {
                    return RenderResult {
                        generation, stem, rgb: Arc::new(Vec::new()), w: 0, h: 0, params: None, corrected: false,
                        error: Some(format!("{e}")),
                    };
                }
            };
            let max_side = 1800usize;
            let long = full.width.max(full.height);
            let (pw, ph) = if long > max_side {
                let s = max_side as f64 / long as f64;
                (((full.width as f64 * s).round() as usize).max(1), ((full.height as f64 * s).round() as usize).max(1))
            } else {
                (full.width, full.height)
            };
            let preview = if (pw, ph) == (full.width, full.height) {
                Arc::new(full.lin.clone())
            } else {
                Arc::new(imageio::downscale_lin(&full.lin, full.width, full.height, pw, ph))
            };
            if let Ok(mut g) = cache.lock() {
                *g = Some(CachedLin {
                    stem: stem.clone(),
                    vignette_on,
                    banding_on,
                    strength_bits: bits,
                    full: full.clone(),
                    preview: preview.clone(),
                    pw,
                    ph,
                });
            }
            (full, preview, pw, ph)
        }
    };

    let corrected_params = if compare_default || snapshot_params.is_some() {
        None
    } else {
        session::corrected_params_for(&img, &ann, Some(&full), active_base.as_ref())
    };
    let corrected = snapshot_params.is_some() || (corrected_params.is_some() && !compare_default);
    let params = snapshot_params.or(corrected_params).or_else(|| img.params.clone());

    let rgb: Vec<u8> = if view_negative {
        let mut out = Vec::with_capacity(pw * ph * 3);
        for px in preview.chunks_exact(3) {
            out.push((params::linear_to_srgb_one(px[0] as f64) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
            out.push((params::linear_to_srgb_one(px[1] as f64) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
            out.push((params::linear_to_srgb_one(px[2] as f64) * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
        }
        out
    } else if let Some(p) = &params {
        params::render_srgb8_preview(&preview, pw, ph, p)
    } else {
        vec![0u8; pw * ph * 3]
    };

    RenderResult {
        generation,
        stem,
        rgb: Arc::new(rgb),
        w: pw,
        h: ph,
        params,
        corrected,
        error: None,
    }
}

fn highlight_level(lin: &[f32], pw: usize, ph: usize, params: &Params) -> f64 {
    let rc = RenderCoeffs::new(params);
    let total = pw * ph;
    let stride = (total / 60_000).max(1);
    let mut vals = Vec::with_capacity(total / stride + 1);
    let mut idx = 0;
    while idx < total {
        let i = idx * 3;
        let out = rc.apply_pixel([lin[i] as f64, lin[i + 1] as f64, lin[i + 2] as f64]);
        vals.push(out[0].max(out[1]).max(out[2]));
        idx += stride;
    }
    params::percentile(&mut vals, 99.9)
}

impl Actions {
    fn dirty_mut(&self, dirty: &mut bool) {
        *dirty = true;
    }
}

pub fn run_ui(session: Session, apply_mode: bool, choose_dir: bool) -> anyhow::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1500.0, 950.0])
            .with_min_inner_size([900.0, 600.0])
            .with_title("auto_negadoctor (Rust)"),
        ..Default::default()
    };
    eframe::run_native(
        "auto_negadoctor (Rust)",
        options,
        Box::new(move |cc| Ok(Box::new(NegadoctorApp::new(cc, session, apply_mode, choose_dir)))),
    )
    .map_err(|e| anyhow::anyhow!("eframe: {e}"))
}
