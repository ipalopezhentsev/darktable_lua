"""
Shared debug-UI viewer base for the detectors in this repo (PySide6 / Qt 6).

DebugUIBase provides the generic annotation-viewer machinery: window layout,
image display with zoom/pan, thumbnail navigation, a sortable item table,
selection plumbing, the annotation save/load lifecycle and report writing.
Feature UIs (dust, negadoctor, ...) subclass it and implement the hooks to define
what is drawn, what clicking means, the annotation schema and report content.

Usage from a feature debug_ui.py:

    sys.path.insert(0, str(Path(__file__).parent.parent))  # repo root
    from common.debug_ui_base import DebugUIBase

    class MyDebugUI(DebugUIBase):
        ...

    if __name__ == "__main__":
        MyDebugUI.run_main()

The session directory contract: load_session() returns (images, constants)
where each image dict has at least "stem", "image_path", "width", "height".
Annotations are auto-saved to {stem}_annotations.json on every edit and on
image switch/close; a human-readable report is written on window close.

Qt building blocks exported here for the feature UIs:

- ``OverlayCanvas`` — a QWidget holding a retained display list of tagged
  items (``create_line`` / ``create_oval`` / ``create_rectangle`` /
  ``create_polygon`` / ``create_text`` / ``create_image``, ``delete(tag)``,
  ``tag_raise`` / ``tag_lower``, ``find_withtag``, ``coords``, ``itemconfig``)
  painted with QPainter. The main image view, the histogram / pipette strips
  and feature mini-canvases (colour wheels, clip meter) all use it, so overlay
  code is written as "draw these tagged shapes" and redrawn by tag.
- ``CanvasEvent`` — the mouse event handed to the canvas hooks
  (``x``, ``y``, ``shift``, ``ctrl``, ``alt``, ``delta`` …).
- ``Var`` — a tiny observable value (get / set / trace) used to keep a
  checkable menu action, a toolbar button and the real state in sync.
- ``ToolbarRow`` — a horizontal strip with ``add_left`` / ``add_right``.
- ``ItemTable`` — the sortable right-panel item table (QTreeWidget).

Hi-DPI is handled by Qt itself (all sizes are device-independent pixels); the
image bitmap is rendered at the screen's physical resolution so it stays crisp.
"""

import datetime
import json
import math
import os
import sys
import threading
import time

import numpy as np
from PIL import Image

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt


def _json_default(o):
    """json `default=` for numpy values: scalars as plain numbers, arrays as
    lists (annotations may carry detection features copied from a spot dict)."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


# ---------------------------------------------------------------------------
# Display color management (match darktable's color-managed darkroom view)
#
# All preview pixels here are sRGB (the analysis space). darktable renders its
# darkroom/export THROUGH the monitor's ICC profile; on a wide-gamut panel
# (e.g. Display P3) un-managed sRGB bytes look OVER-saturated (reds/oranges most
# of all), so the debug UI must do the same sRGB -> monitor-profile transform on
# what it blits — otherwise the user tunes WB/exposure against colors darktable
# will never show. The transform is applied to the DISPLAYED bitmap only; the
# histogram / clip analysis stay on the true sRGB values (which match the
# darktable EXPORT). Override the detected profile with NEGA_DISPLAY_ICC=<path>;
# set NEGA_DISPLAY_ICC=off to disable color management entirely.
# ---------------------------------------------------------------------------

def detect_display_icc():
    """Path to the active monitor's ICC profile, or None. Honors the
    NEGA_DISPLAY_ICC override ('off' disables); Windows-native detection via
    GetICMProfile, otherwise None (un-managed, same as before)."""
    env = os.environ.get("NEGA_DISPLAY_ICC")
    if env:
        if env.lower() == "off":
            return None
        return env if os.path.exists(env) else None
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
            hdc = user32.GetDC(0)
            try:
                size = wintypes.DWORD(0)
                gdi32.GetICMProfileW(hdc, ctypes.byref(size), None)
                buf = ctypes.create_unicode_buffer(size.value or 260)
                if gdi32.GetICMProfileW(hdc, ctypes.byref(size), buf):
                    return buf.value
            finally:
                user32.ReleaseDC(0, hdc)
        except Exception:
            return None
    return None


def build_srgb_to_display_transform():
    """A PIL ImageCms transform sRGB -> the monitor profile (relative
    colorimetric, BPC), or None when no profile / not applicable / PIL lacks
    littleCMS. Relative-colorimetric is darktable's default display intent and
    is what matters here (sRGB sits inside wide-gamut panels, so it's a faithful
    primaries remap with no perceptual gamut compression to disagree about)."""
    path = detect_display_icc()
    if not path:
        return None
    try:
        from PIL import ImageCms
        dst = ImageCms.getOpenProfile(path)
        src = ImageCms.createProfile("sRGB")
        return ImageCms.buildTransform(
            src, dst, "RGB", "RGB",
            renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
            flags=ImageCms.Flags.BLACKPOINTCOMPENSATION)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Coordinate helpers (shared by base and feature subclasses)
# ---------------------------------------------------------------------------

def canvas_to_image(cx, cy, offset_x, offset_y, zoom):
    return (cx - offset_x) / zoom, (cy - offset_y) / zoom


def image_to_canvas(ix, iy, offset_x, offset_y, zoom):
    return ix * zoom + offset_x, iy * zoom + offset_y


def _seg_dist(px, py, ax, ay, bx, by):
    """Distance from point (px,py) to segment (ax,ay)-(bx,by)."""
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _point_to_path_dist(px, py, path):
    """Minimum distance from point (px,py) to a polyline (list of [x,y])."""
    if not path:
        return float("inf")
    if len(path) == 1:
        return math.hypot(px - path[0][0], py - path[0][1])
    return min(_seg_dist(px, py, path[i][0], path[i][1], path[i + 1][0], path[i + 1][1])
              for i in range(len(path) - 1))


# ---------------------------------------------------------------------------
# Qt helpers (application, theme, colours, fonts, images)
# ---------------------------------------------------------------------------

# The dark palette every UI here uses (was hand-set per tk widget).
BG_PANEL = "#484848"
BG_DARK = "#363636"
BG_TOOLBAR = "#3f3f3f"
BG_BUTTON = "#585858"
FG_TEXT = "#ffffff"
FG_DIM = "#c0c0c0"
SEL_BG = "#3a5a8f"


def ensure_app():
    """Return the QApplication, creating it (Fusion style + the dark palette)
    on first use. Safe to call repeatedly / from tests."""
    app = QtWidgets.QApplication.instance()
    if app is not None:
        return app
    # Crisp rendering at fractional scale factors (125 / 150 %).
    QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    c = QtGui.QColor
    pal.setColor(QtGui.QPalette.Window, c(BG_PANEL))
    pal.setColor(QtGui.QPalette.WindowText, c(FG_TEXT))
    pal.setColor(QtGui.QPalette.Base, c(BG_DARK))
    pal.setColor(QtGui.QPalette.AlternateBase, c("#414141"))
    pal.setColor(QtGui.QPalette.Text, c("#dddddd"))
    pal.setColor(QtGui.QPalette.Button, c(BG_BUTTON))
    pal.setColor(QtGui.QPalette.ButtonText, c(FG_TEXT))
    pal.setColor(QtGui.QPalette.Highlight, c(SEL_BG))
    pal.setColor(QtGui.QPalette.HighlightedText, c(FG_TEXT))
    pal.setColor(QtGui.QPalette.ToolTipBase, c("#ffffe0"))
    pal.setColor(QtGui.QPalette.ToolTipText, c("#000000"))
    pal.setColor(QtGui.QPalette.PlaceholderText, c("#808080"))
    for role in (QtGui.QPalette.WindowText, QtGui.QPalette.Text,
                 QtGui.QPalette.ButtonText):
        pal.setColor(QtGui.QPalette.Disabled, role, c("#808080"))
    app.setPalette(pal)
    app.setStyleSheet(
        "QToolTip { color: #000000; background-color: #ffffe0;"
        " border: 1px solid #000000; padding: 2px; }")
    return app


def qcolor(spec, alpha=None):
    """tk-style colour spec ('#rrggbb', 'white', …) -> QColor. ''/None -> invalid."""
    if spec is None or spec == "":
        return QtGui.QColor()
    col = spec if isinstance(spec, QtGui.QColor) else QtGui.QColor(spec)
    if alpha is not None:
        col = QtGui.QColor(col)
        col.setAlpha(alpha)
    return col


_FONT_CACHE = {}


def qfont(spec=None):
    """Font spec -> QFont. Accepts a QFont, None (app default) or a tuple
    ``(family, size, *styles)`` where family '' = the UI default and
    'Courier' / 'TkFixedFont' = the system monospace; positive size = points,
    negative = pixels; styles are 'bold' / 'italic' / 'underline'."""
    if isinstance(spec, QtGui.QFont):
        return spec
    key = spec if not isinstance(spec, list) else tuple(spec)
    f = _FONT_CACHE.get(key)
    if f is not None:
        return f
    if spec is None or spec == "" or spec == "TkDefaultFont":
        f = QtGui.QFont(QtWidgets.QApplication.font())
    elif isinstance(spec, str):
        if spec in ("TkFixedFont", "Courier"):
            f = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        else:
            f = QtGui.QFont(spec)
    else:
        family = spec[0] if len(spec) > 0 else ""
        size = spec[1] if len(spec) > 1 else 0
        styles = spec[2:]
        if family in ("Courier", "TkFixedFont", "monospace", "Consolas"):
            f = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        elif family in ("", "TkDefaultFont", None):
            f = QtGui.QFont(QtWidgets.QApplication.font())
        else:
            f = QtGui.QFont(family)
        if size:
            if size > 0:
                f.setPointSizeF(float(size))
            else:
                f.setPixelSize(int(-size))
        for st in styles:
            for s in str(st).split():
                if s == "bold":
                    f.setBold(True)
                elif s == "italic":
                    f.setItalic(True)
                elif s == "underline":
                    f.setUnderline(True)
    _FONT_CACHE[key] = f
    return f


# ---------------------------------------------------------------------------
# Window foreground (launched from darktable)
#
# Our windows are started by darktable (a different process). Windows only lets
# the process that owns the foreground take it, and darktable is re-activated
# when the console that launched us closes — a race, so the window sometimes
# flashes up and then sinks behind darktable. bring_to_front() forces it to the
# foreground (AttachThreadInput to the foreground thread + a topmost toggle);
# keep_in_front() re-asserts that for a short grace period and stops as soon as
# the user interacts with our app (a deliberate switch away is never fought).
# ---------------------------------------------------------------------------

def bring_to_front(win):
    """Show `win` and make it the foreground window (Windows-safe)."""
    if win.isMinimized():
        win.showNormal()
    win.show()
    win.raise_()
    win.activateWindow()
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes
        user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.c_void_p]
        user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_uint]
        for fn in (user32.BringWindowToTop, user32.SetForegroundWindow):
            fn.argtypes = [wintypes.HWND]
        hwnd = int(win.winId())
        fg = user32.GetForegroundWindow()
        if fg and int(fg) == hwnd:
            return
        me = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        attached = bool(fg_tid and fg_tid != me
                        and user32.AttachThreadInput(me, fg_tid, True))
        try:
            flags = 0x0001 | 0x0002 | 0x0040        # NOSIZE | NOMOVE | SHOWWINDOW
            user32.SetWindowPos(hwnd, wintypes.HWND(-1), 0, 0, 0, 0, flags)  # TOPMOST
            user32.SetWindowPos(hwnd, wintypes.HWND(-2), 0, 0, 0, 0, flags)  # NOTOPMOST
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(me, fg_tid, False)
    except Exception:
        pass


def _is_foreground(win):
    if sys.platform != "win32":
        return win.isActiveWindow()
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = wintypes.HWND
        fg = user32.GetForegroundWindow()
        return bool(fg) and int(fg) == int(win.winId())
    except Exception:
        return True


def _process_exe_of_hwnd(hwnd):
    """Lower-case executable name owning a window, or ''."""
    try:
        import ctypes
        from ctypes import wintypes
        user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        h = kernel32.OpenProcess(0x1000, False, pid.value)  # QUERY_LIMITED_INFORMATION
        if not h:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(1024)
            size = wintypes.DWORD(1024)
            if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return os.path.basename(buf.value).lower()
        finally:
            kernel32.CloseHandle(h)
    except Exception:
        pass
    return ""


def find_darktable_window():
    """HWND of darktable's main window (the largest visible top-level window of
    a darktable.exe process), or None. Windows only."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        found = []
        proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def cb(hwnd, _lp):
            if user32.IsWindowVisible(hwnd) and not user32.GetWindow(hwnd, 4):  # no owner
                if _process_exe_of_hwnd(hwnd).startswith("darktable"):
                    r = wintypes.RECT()
                    user32.GetWindowRect(hwnd, ctypes.byref(r))
                    found.append(((r.right - r.left) * (r.bottom - r.top), hwnd))
            return True
        user32.EnumWindows(proto(cb), 0)
        return max(found)[1] if found else None
    except Exception:
        return None


def own_by_darktable(win):
    """Make `win` an OWNED window of darktable's main window (Windows): an owned
    window is always kept ABOVE its owner, so darktable activating itself (it
    grabs activation on mere mouse-over, even while waiting for our UI) can no
    longer cover our window — while other apps still go over both normally.
    WS_EX_APPWINDOW keeps our own taskbar button. Returns True when attached."""
    dt_hwnd = find_darktable_window()
    if not dt_hwnd:
        return False
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetWindowLongPtrW.restype = ctypes.c_void_p
        hwnd = int(win.winId())
        user32.SetWindowLongPtrW(hwnd, -8, dt_hwnd)                       # GWLP_HWNDPARENT
        ex = user32.GetWindowLongPtrW(hwnd, -20) or 0                     # GWL_EXSTYLE
        user32.SetWindowLongPtrW(hwnd, -20, int(ex) | 0x00040000)          # WS_EX_APPWINDOW
        return True
    except Exception:
        return False


class _ReactivateOnHover(QtCore.QObject):
    """darktable takes activation when the mouse merely passes over it; mirror
    that for our window: when the pointer comes back over it while it is not
    active, activate it again (we just received the mouse input, so Windows
    allows it)."""

    def __init__(self, win):
        super().__init__(win)
        self._win = win
        win.installEventFilter(self)

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Enter and obj is self._win \
                and not self._win.isActiveWindow() \
                and QtWidgets.QApplication.activeModalWidget() is None \
                and QtWidgets.QApplication.activePopupWidget() is None:
            bring_to_front(self._win)
        return False


class _UserInputSeen(QtCore.QObject):
    def __init__(self):
        super().__init__()
        self.seen = False

    def eventFilter(self, obj, ev):
        if ev.type() in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.KeyPress):
            self.seen = True
        return False


def keep_in_front(win, grace_ms=3000, every_ms=200, own=True):
    """Bring `win` to the foreground for a window launched from darktable.
    own=True (debug UIs — darktable waits on them): make it an OWNED window of
    darktable's main window, so it always stays above darktable (darktable
    grabs activation on mere mouse-over and would otherwise cover it; verified
    that an owned window keeps the activation too), and re-activate it when the
    pointer comes back over it (_ReactivateOnHover). own=False (the long-lived
    calibration manager, which the user must be able to put BEHIND darktable):
    foreground at start only. Either way, for `grace_ms` re-assert the
    foreground if the launch race hands it back to darktable — only while the
    pointer is over our window (a mouse-over-darktable hand-off is never
    fought) and until the user clicks / types in this app."""
    app = QtWidgets.QApplication.instance()
    if own and own_by_darktable(win):
        win._hover_reactivator = _ReactivateOnHover(win)
    watcher = _UserInputSeen()
    app.installEventFilter(watcher)
    timer = QtCore.QTimer(win)
    t0 = time.monotonic()

    def tick():
        expired = (time.monotonic() - t0) * 1000 > grace_ms
        if expired or watcher.seen or not win.isVisible():
            timer.stop()
            app.removeEventFilter(watcher)
            return
        if not _is_foreground(win) and \
                win.frameGeometry().contains(QtGui.QCursor.pos()):
            bring_to_front(win)

    win._front_keeper = (timer, watcher)
    bring_to_front(win)
    timer.timeout.connect(tick)
    timer.start(every_ms)


def pil_to_qimage(pil):
    """PIL image -> detached QImage (RGB888 / RGBA8888)."""
    if pil.mode == "RGBA":
        data = pil.tobytes("raw", "RGBA")
        img = QtGui.QImage(data, pil.width, pil.height, 4 * pil.width,
                           QtGui.QImage.Format_RGBA8888)
    else:
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        data = pil.tobytes("raw", "RGB")
        img = QtGui.QImage(data, pil.width, pil.height, 3 * pil.width,
                           QtGui.QImage.Format_RGB888)
    return img.copy()      # detach from the Python bytes buffer


def pil_to_qpixmap(pil):
    return QtGui.QPixmap.fromImage(pil_to_qimage(pil))


def label(text="", fg=FG_TEXT, font=None, bg=None, wrap=False, parent=None):
    """A QLabel with a foreground colour + tk-style font tuple."""
    lab = QtWidgets.QLabel(text, parent)
    lab.setProperty("_base_style", f"background-color: {bg};" if bg else "")
    lab.setProperty("_fg", fg)
    _restyle(lab)
    if font is not None:
        lab.setFont(qfont(font))
    lab.setWordWrap(bool(wrap))
    return lab


def set_fg(widget, color):
    """Change a label / button's text colour (keeps the rest of its style)."""
    widget.setProperty("_fg", color)
    _restyle(widget)


def _restyle(widget):
    fg = widget.property("_fg")
    base = widget.property("_base_style") or ""
    if not fg:
        widget.setStyleSheet(base)
    elif "{" in base:          # selector-based base style -> scoped rule
        cls = type(widget).__mro__[0].__name__
        for k in type(widget).__mro__:
            if k.__module__.startswith("PySide6"):
                cls = k.__name__
                break
        widget.setStyleSheet(f"{base} {cls} {{ color: {fg}; }}")
    else:
        widget.setStyleSheet(f"{base} color: {fg};")


def widget_config(widget, text=None, fg=None, enabled=None):
    """Update a label / button in one call: text, text colour, enabled state."""
    if text is not None:
        widget.setText(text)
    if fg is not None:
        set_fg(widget, fg)
    if enabled is not None:
        widget.setEnabled(bool(enabled))


class _ResizeWatcher(QtCore.QObject):
    def __init__(self, widget, fn):
        super().__init__(widget)
        self._fn = fn
        widget.installEventFilter(self)

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Resize:
            s = ev.size()
            self._fn(CanvasEvent(width=s.width(), height=s.height()))
        return False


def watch_resize(widget, fn):
    """Call fn(CanvasEvent(width, height)) whenever `widget` is resized."""
    widget._resize_watcher = _ResizeWatcher(widget, fn)


class FloatSlider(QtWidgets.QSlider):
    """Horizontal slider in float units (lo..hi in `resolution` steps).
    ``command(value)`` fires on USER moves only — a programmatic ``set`` never
    echoes into it (tk.Scale echoed asynchronously; that whole bug class is
    gone). ``on_wheel(CanvasEvent)`` (optional) replaces the default wheel
    behaviour; return value ignored."""

    def __init__(self, lo, hi, resolution, command=None, on_wheel=None, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self._command = command
        self._on_wheel = on_wheel
        self.configure_range(lo, hi, resolution)
        self.valueChanged.connect(self._changed)
        self.setFocusPolicy(Qt.NoFocus)

    def configure_range(self, lo, hi, resolution):
        self._lo, self._hi = float(lo), float(hi)
        self._res = float(resolution) or 1e-3
        self.blockSignals(True)
        self.setRange(0, max(1, int(round((self._hi - self._lo) / self._res))))
        self.blockSignals(False)

    def get(self):
        return round(self._lo + self.value() * self._res, 9)

    def set(self, v):
        self.blockSignals(True)
        self.setValue(int(round((float(v) - self._lo) / self._res)))
        self.blockSignals(False)

    def _changed(self, _i):
        if self._command is not None:
            self._command(self.get())

    def mousePressEvent(self, e):
        """Left click on the groove JUMPS the handle to the click (Qt's default
        only pages one step toward it); the press then continues as a drag of
        the handle that is now under the pointer."""
        if e.button() == Qt.LeftButton:
            opt = QtWidgets.QStyleOptionSlider()
            self.initStyleOption(opt)
            st = self.style()
            handle = st.subControlRect(QtWidgets.QStyle.CC_Slider, opt,
                                       QtWidgets.QStyle.SC_SliderHandle, self)
            pos = e.position().toPoint()
            if not handle.contains(pos):
                groove = st.subControlRect(QtWidgets.QStyle.CC_Slider, opt,
                                           QtWidgets.QStyle.SC_SliderGroove, self)
                if self.orientation() == Qt.Horizontal:
                    span = groove.width() - handle.width()
                    p = pos.x() - groove.x() - handle.width() // 2
                else:
                    span = groove.height() - handle.height()
                    p = pos.y() - groove.y() - handle.height() // 2
                self.setValue(QtWidgets.QStyle.sliderValueFromPosition(
                    self.minimum(), self.maximum(), max(0, min(p, span)),
                    max(1, span), opt.upsideDown))
        super().mousePressEvent(e)

    def wheelEvent(self, e):
        if self._on_wheel is None:
            return super().wheelEvent(e)
        m = e.modifiers()
        d = e.angleDelta().y() or e.angleDelta().x()
        self._on_wheel(CanvasEvent(shift=bool(m & Qt.ShiftModifier),
                                   ctrl=bool(m & Qt.ControlModifier), delta=d))
        e.accept()


def vbox(widget=None, margins=(0, 0, 0, 0), spacing=2):
    lay = QtWidgets.QVBoxLayout(widget) if widget is not None else QtWidgets.QVBoxLayout()
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return lay


def hbox(widget=None, margins=(0, 0, 0, 0), spacing=2):
    lay = QtWidgets.QHBoxLayout(widget) if widget is not None else QtWidgets.QHBoxLayout()
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    return lay


def panel(bg=BG_PANEL, layout="v", margins=(0, 0, 0, 0), spacing=2, parent=None):
    """A plain QWidget with a solid background and a V/H box layout."""
    w = QtWidgets.QWidget(parent)
    w.setAutoFillBackground(True)
    pal = w.palette()
    pal.setColor(QtGui.QPalette.Window, qcolor(bg))
    w.setPalette(pal)
    (vbox if layout == "v" else hbox)(w, margins, spacing)
    return w


# ---------------------------------------------------------------------------
# Observable value (menu checkmarks / toolbar buttons / real state in sync)
# ---------------------------------------------------------------------------

class Var:
    """A minimal observable value. ``set`` notifies every ``trace`` callback
    (with the new value) when the value actually changes."""

    def __init__(self, value=None):
        self._value = value
        self._callbacks = []

    def get(self):
        return self._value

    def set(self, value):
        if value == self._value:
            return
        self._value = value
        for cb in list(self._callbacks):
            cb(value)

    def trace(self, callback):
        self._callbacks.append(callback)
        return callback


# ---------------------------------------------------------------------------
# Retained-mode overlay canvas
# ---------------------------------------------------------------------------

class CanvasEvent:
    """Mouse event handed to the canvas hooks. Coordinates are canvas-local,
    device-independent pixels; ``delta`` is the wheel step (+120 per notch up,
    -120 down; 0 for non-wheel events); ``button`` 1/2/3 = left/middle/right."""

    __slots__ = ("x", "y", "shift", "ctrl", "alt", "delta", "button",
                 "x_root", "y_root", "width", "height")

    def __init__(self, x=0.0, y=0.0, shift=False, ctrl=False, alt=False,
                 delta=0, button=0, x_root=0.0, y_root=0.0, width=0, height=0):
        self.x, self.y = x, y
        self.shift, self.ctrl, self.alt = shift, ctrl, alt
        self.delta, self.button = delta, button
        self.x_root, self.y_root = x_root, y_root
        self.width, self.height = width, height


_STIPPLE_ALPHA = {"gray12": 32, "gray25": 64, "gray50": 128, "gray75": 192}
_CAP = {"butt": Qt.FlatCap, "round": Qt.RoundCap, "projecting": Qt.SquareCap}
_JOIN = {"round": Qt.RoundJoin, "miter": Qt.MiterJoin, "bevel": Qt.BevelJoin}
_IGNORED_OPTS = {"smooth", "splinesteps", "activefill", "activeoutline"}
_KNOWN_OPTS = {
    "line": {"fill", "width", "dash", "tags", "capstyle", "joinstyle", "state",
             "stipple"},
    "oval": {"fill", "outline", "width", "dash", "tags", "state", "stipple"},
    "rectangle": {"fill", "outline", "width", "dash", "tags", "state", "stipple"},
    "polygon": {"fill", "outline", "width", "dash", "tags", "state", "stipple"},
    "text": {"text", "fill", "font", "anchor", "justify", "width", "tags",
             "state"},
    "image": {"image", "anchor", "tags", "state"},
}
_DEFAULTS = {
    "line": {"fill": "black", "width": 1},
    "oval": {"fill": "", "outline": "black", "width": 1},
    "rectangle": {"fill": "", "outline": "black", "width": 1},
    "polygon": {"fill": "black", "outline": "", "width": 1},
    "text": {"fill": "black", "anchor": "center", "justify": "left"},
    "image": {"anchor": "nw"},
}


def _flatten_coords(args):
    out = []
    for a in args:
        if isinstance(a, (list, tuple)):
            out.extend(_flatten_coords(a))
        else:
            out.append(float(a))
    return out


class OverlayCanvas(QtWidgets.QWidget):
    """A QWidget painting a z-ordered list of tagged shape items.

    Items are created with ``create_*`` (returning an int id) and removed with
    ``delete(tag_or_id, …)`` / ``delete("all")``. Every mutation schedules one
    coalesced repaint. Mouse/resize input is routed to ``handlers``:
    ``press{1,2,3}`` / ``drag{1,2,3}`` / ``release{1,2,3}`` / ``double{1,2,3}``
    / ``motion`` (no button held) / ``leave`` / ``wheel`` / ``resize``, each
    called with a CanvasEvent."""

    def __init__(self, parent=None, bg=BG_DARK, height=None):
        super().__init__(parent)
        self._bg = qcolor(bg)
        self._items = {}            # id -> [kind, coords, opts, tags]
        self._order = []            # ids, bottom -> top
        self._next_id = 1
        self._held = set()
        self.handlers = {}
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.setMinimumSize(1, 1)
        if height is not None:
            self.setFixedHeight(int(height))

    # --- configuration ---
    def set_background(self, bg):
        self._bg = qcolor(bg)
        self.update()

    def set_cursor(self, name):
        shapes = {"crosshair": Qt.CrossCursor, "": Qt.ArrowCursor,
                  "arrow": Qt.ArrowCursor, "hand2": Qt.PointingHandCursor,
                  "fleur": Qt.SizeAllCursor, "watch": Qt.WaitCursor,
                  "tcross": Qt.CrossCursor, "pencil": Qt.CrossCursor}
        self.setCursor(QtGui.QCursor(shapes.get(name, Qt.ArrowCursor)))

    # --- item creation ---
    def _add(self, kind, coords, opts):
        for k in opts:
            if k not in _KNOWN_OPTS[kind] and k not in _IGNORED_OPTS:
                raise TypeError(f"OverlayCanvas.create_{kind}: unknown option {k!r}")
        o = dict(_DEFAULTS[kind])
        o.update(opts)
        tags = o.pop("tags", ())
        if isinstance(tags, str):
            tags = (tags,)
        iid = self._next_id
        self._next_id += 1
        if kind == "image":
            img = o.get("image")
            if isinstance(img, Image.Image):
                o["image"] = pil_to_qimage(img)
        self._items[iid] = [kind, coords, o, tuple(tags)]
        self._order.append(iid)
        self.update()
        return iid

    def create_line(self, *coords, **opts):
        return self._add("line", _flatten_coords(coords), opts)

    def create_oval(self, *coords, **opts):
        return self._add("oval", _flatten_coords(coords), opts)

    def create_rectangle(self, *coords, **opts):
        return self._add("rectangle", _flatten_coords(coords), opts)

    def create_polygon(self, *coords, **opts):
        return self._add("polygon", _flatten_coords(coords), opts)

    def create_text(self, x, y, **opts):
        return self._add("text", [float(x), float(y)], opts)

    def create_image(self, x, y, **opts):
        return self._add("image", [float(x), float(y)], opts)

    # --- queries / mutation ---
    def _match(self, spec):
        if spec == "all":
            return list(self._order)
        if isinstance(spec, int):
            return [spec] if spec in self._items else []
        return [i for i in self._order if spec in self._items[i][3]]

    def find_withtag(self, spec):
        return tuple(self._match(spec))

    def find_all(self):
        return tuple(self._order)

    def type(self, iid):
        it = self._items.get(iid)
        return it[0] if it else None

    def gettags(self, iid):
        it = self._items.get(iid)
        return it[3] if it else ()

    def coords(self, spec, *new):
        ids = self._match(spec)
        if not ids:
            return []
        if new:
            self._items[ids[0]][1] = _flatten_coords(new)
            self.update()
        return list(self._items[ids[0]][1])

    def itemcget(self, spec, option):
        ids = self._match(spec)
        return self._items[ids[0]][2].get(option) if ids else None

    def itemconfig(self, spec, **opts):
        for iid in self._match(spec):
            o = self._items[iid][2]
            if "tags" in opts:
                t = opts.pop("tags")
                self._items[iid][3] = (t,) if isinstance(t, str) else tuple(t)
            if "image" in opts and isinstance(opts["image"], Image.Image):
                opts["image"] = pil_to_qimage(opts["image"])
            o.update(opts)
        self.update()

    itemconfigure = itemconfig

    def delete(self, *specs):
        gone = set()
        for spec in specs:
            gone.update(self._match(spec))
        if not gone:
            return
        for iid in gone:
            self._items.pop(iid, None)
        self._order = [i for i in self._order if i not in gone]
        self.update()

    def tag_raise(self, spec, above=None):
        ids = self._match(spec)
        if not ids:
            return
        rest = [i for i in self._order if i not in ids]
        if above is None:
            self._order = rest + ids
        else:
            anchor = self._match(above)
            pos = max((rest.index(a) for a in anchor if a in rest), default=len(rest) - 1)
            self._order = rest[:pos + 1] + ids + rest[pos + 1:]
        self.update()

    def tag_lower(self, spec, below=None):
        ids = self._match(spec)
        if not ids:
            return
        rest = [i for i in self._order if i not in ids]
        if below is None:
            self._order = ids + rest
        else:
            anchor = self._match(below)
            pos = min((rest.index(a) for a in anchor if a in rest), default=0)
            self._order = rest[:pos] + ids + rest[pos:]
        self.update()

    def focus_set(self):
        self.setFocus(Qt.OtherFocusReason)

    # --- painting ---
    @staticmethod
    def _pen(color, width, dash=None, cap=None, join=None, alpha=None):
        col = qcolor(color, alpha)
        if not col.isValid():
            return QtGui.QPen(Qt.NoPen)
        w = float(width or 1)
        pen = QtGui.QPen(col, w)
        if dash:
            seq = list(dash) if isinstance(dash, (list, tuple)) else [4, 4]
            if len(seq) % 2:
                seq = seq * 2
            pen.setDashPattern([max(0.1, float(d) / max(w, 1.0)) for d in seq])
        pen.setCapStyle(_CAP.get(cap, Qt.FlatCap))
        pen.setJoinStyle(_JOIN.get(join, Qt.RoundJoin))
        return pen

    @staticmethod
    def _brush(color, stipple=None):
        col = qcolor(color, _STIPPLE_ALPHA.get(stipple) if stipple else None)
        return QtGui.QBrush(col) if col.isValid() else QtGui.QBrush(Qt.NoBrush)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), self._bg)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        for iid in self._order:
            kind, c, o, _tags = self._items[iid]
            if o.get("state") == "hidden":
                continue
            try:
                getattr(self, "_paint_" + kind)(p, c, o)
            except Exception:
                pass
        p.end()

    def _paint_line(self, p, c, o):
        if len(c) < 4:
            return
        alpha = _STIPPLE_ALPHA.get(o.get("stipple")) if o.get("stipple") else None
        p.setPen(self._pen(o.get("fill"), o.get("width"), o.get("dash"),
                           o.get("capstyle"), o.get("joinstyle"), alpha))
        p.setBrush(Qt.NoBrush)
        pts = [QtCore.QPointF(c[i], c[i + 1]) for i in range(0, len(c) - 1, 2)]
        p.drawPolyline(pts)

    def _rect_of(self, c):
        x0, y0, x1, y1 = c[:4]
        return QtCore.QRectF(min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))

    def _shape_pen_brush(self, p, o):
        outline = o.get("outline")
        p.setPen(self._pen(outline, o.get("width"), o.get("dash"))
                 if outline else QtGui.QPen(Qt.NoPen))
        p.setBrush(self._brush(o.get("fill"), o.get("stipple")))

    def _paint_oval(self, p, c, o):
        if len(c) < 4:
            return
        self._shape_pen_brush(p, o)
        p.drawEllipse(self._rect_of(c))

    def _paint_rectangle(self, p, c, o):
        if len(c) < 4:
            return
        self._shape_pen_brush(p, o)
        if o.get("fill") and not o.get("outline"):
            p.setRenderHint(QtGui.QPainter.Antialiasing, False)
            p.drawRect(self._rect_of(c))
            p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        else:
            p.drawRect(self._rect_of(c))

    def _paint_polygon(self, p, c, o):
        if len(c) < 6:
            return
        self._shape_pen_brush(p, o)
        p.drawPolygon([QtCore.QPointF(c[i], c[i + 1]) for i in range(0, len(c) - 1, 2)])

    _ALIGN = {"left": Qt.AlignLeft, "center": Qt.AlignHCenter, "right": Qt.AlignRight}

    def _paint_text(self, p, c, o):
        text = str(o.get("text", ""))
        if not text:
            return
        font = qfont(o.get("font"))
        p.setFont(font)
        p.setPen(self._pen(o.get("fill"), 1))
        flags = self._ALIGN.get(o.get("justify", "left"), Qt.AlignLeft) | Qt.AlignTop
        wrap = o.get("width")
        if wrap:
            flags |= Qt.TextWordWrap
        fm = QtGui.QFontMetricsF(font)
        br = fm.boundingRect(QtCore.QRectF(0, 0, float(wrap or 1e6), 1e6), int(flags), text)
        w, h = br.width(), br.height()
        x, y = c[0], c[1]
        anchor = o.get("anchor", "center")
        if anchor in ("center", "n", "s"):
            x -= w / 2
        elif "e" in anchor:
            x -= w
        if anchor in ("center", "e", "w"):
            y -= h / 2
        elif "s" in anchor:
            y -= h
        p.drawText(QtCore.QRectF(x, y, w + 1, h + 1), int(flags), text)

    def _paint_image(self, p, c, o):
        img = o.get("image")
        if img is None:
            return
        dpr = img.devicePixelRatio() or 1.0
        w, h = img.width() / dpr, img.height() / dpr
        x, y = c[0], c[1]
        anchor = o.get("anchor", "nw")
        if anchor in ("center", "n", "s"):
            x -= w / 2
        elif "e" in anchor:
            x -= w
        if anchor in ("center", "e", "w"):
            y -= h / 2
        elif "s" in anchor:
            y -= h
        if isinstance(img, QtGui.QPixmap):
            p.drawPixmap(QtCore.QPointF(x, y), img)
        else:
            p.drawImage(QtCore.QPointF(x, y), img)

    # --- input ---
    def _ev(self, qev, delta=0, button=0):
        pos = qev.position()
        gp = qev.globalPosition()
        m = qev.modifiers()
        return CanvasEvent(pos.x(), pos.y(),
                           bool(m & Qt.ShiftModifier), bool(m & Qt.ControlModifier),
                           bool(m & Qt.AltModifier), delta, button,
                           gp.x(), gp.y(), self.width(), self.height())

    _BUTTONS = {Qt.LeftButton: 1, Qt.MiddleButton: 2, Qt.RightButton: 3}

    def _call(self, name, ev):
        fn = self.handlers.get(name)
        if fn is not None:
            fn(ev)

    def mousePressEvent(self, e):
        b = self._BUTTONS.get(e.button())
        if not b:
            return
        self._held.add(b)
        self._call(f"press{b}", self._ev(e, button=b))

    def mouseDoubleClickEvent(self, e):
        b = self._BUTTONS.get(e.button())
        if not b:
            return
        self._held.add(b)
        ev = self._ev(e, button=b)
        self._call(f"press{b}", ev)        # the 2nd click is also a press
        self._call(f"double{b}", ev)

    def mouseMoveEvent(self, e):
        for b in (1, 2, 3):
            if b in self._held:
                self._call(f"drag{b}", self._ev(e, button=b))
                return
        self._call("motion", self._ev(e))

    def mouseReleaseEvent(self, e):
        b = self._BUTTONS.get(e.button())
        if not b:
            return
        self._held.discard(b)
        self._call(f"release{b}", self._ev(e, button=b))

    def wheelEvent(self, e):
        d = e.angleDelta().y() or e.angleDelta().x()
        if d:
            self._call("wheel", self._ev(e, delta=d))
        e.accept()

    def leaveEvent(self, e):
        self._call("leave", CanvasEvent(width=self.width(), height=self.height()))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._call("resize", CanvasEvent(width=self.width(), height=self.height()))


# ---------------------------------------------------------------------------
# Toolbar row / item table / small widgets
# ---------------------------------------------------------------------------

class _ToolbarFlowLayout(QtWidgets.QLayout):
    """Flow layout for a toolbar: LEFT items run left-to-right and WRAP onto the
    next line when the row is too narrow; the RIGHT group (in visual order) sits
    right-aligned at the end of the last line when it fits there, else wraps
    onto its own right-aligned line(s). Each item keeps its natural width (no
    squeezing / text eliding). Separators that would start or end a line are
    hidden. Height follows the width (heightForWidth)."""

    def __init__(self, parent=None, margins=(2, 1, 2, 1), spacing=2, vspacing=2):
        super().__init__(parent)
        self._left = []          # QLayoutItems, visual order
        self._right = []         # QLayoutItems, visual order (left -> right)
        self._pending_right = False
        self.setContentsMargins(*margins)
        self._hs, self._vs = spacing, vspacing

    # QLayout interface (addItem is used by addWidget)
    def addItem(self, item):
        if self._pending_right:
            self._right.insert(0, item)     # tk side=right: first added = right-most
        else:
            self._left.append(item)

    def add_widget(self, w, right=False):
        self._pending_right = right
        self.addWidget(w)
        self._pending_right = False

    def _items(self):
        return self._left + self._right

    def count(self):
        return len(self._left) + len(self._right)

    def itemAt(self, i):
        items = self._items()
        return items[i] if 0 <= i < len(items) else None

    def takeAt(self, i):
        items = self._items()
        if not 0 <= i < len(items):
            return None
        it = items[i]
        (self._left if it in self._left else self._right).remove(it)
        return it

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QtCore.QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, apply=True)

    def sizeHint(self):
        m = self.contentsMargins()
        w = sum(it.sizeHint().width() for it in self._visible(self._items()))
        w += self._hs * max(0, len(self._items()) - 1) + m.left() + m.right()
        h = max((it.sizeHint().height() for it in self._items()), default=0)
        return QtCore.QSize(w, h + m.top() + m.bottom())

    def minimumSize(self):
        m = self.contentsMargins()
        w = max((it.minimumSize().width() for it in self._visible(self._items())),
                default=0)
        return QtCore.QSize(w + m.left() + m.right(),
                            self.heightForWidth(w + m.left() + m.right()))

    @staticmethod
    def _visible(items):
        """Items to lay out: all but EXPLICITLY hidden widgets (a child not yet
        shown also reports isHidden(), so test the explicit show/hide flag)."""
        out = []
        for it in items:
            w = it.widget()
            if w is not None and w.isHidden() and \
                    w.testAttribute(Qt.WA_WState_ExplicitShowHide):
                continue
            out.append(it)
        return out

    @staticmethod
    def _is_sep(it):
        w = it.widget()
        return w is not None and bool(w.property("_tb_sep"))

    def _lines(self, items, width):
        """Greedy line breaking -> list of lists of items (separators that land
        at a line edge dropped)."""
        lines, cur, cur_w = [], [], 0
        for it in items:
            w = it.sizeHint().width()
            add = w if not cur else cur_w + self._hs + w
            if cur and add > width:
                lines.append(cur)
                cur, cur_w = [it], w
            else:
                cur.append(it)
                cur_w = add
        if cur:
            lines.append(cur)
        out = []
        for ln in lines:
            while ln and self._is_sep(ln[0]):
                ln = ln[1:]
            while ln and self._is_sep(ln[-1]):
                ln = ln[:-1]
            if ln:
                out.append(ln)
        return out

    def _line_w(self, ln):
        return sum(it.sizeHint().width() for it in ln) + self._hs * max(0, len(ln) - 1)

    def _do_layout(self, rect, apply):
        m = self.contentsMargins()
        x0, y = rect.x() + m.left(), rect.y() + m.top()
        width = max(1, rect.width() - m.left() - m.right())
        left = self._visible(self._left)
        right = self._visible(self._right)
        placed = set()
        rows = []                       # [(items, align_right)]
        left_lines = self._lines(left, width)
        right_w = self._line_w(right) if right else 0
        if left_lines and right and \
                self._line_w(left_lines[-1]) + self._hs + right_w <= width:
            # the right group fits at the end of the last left line
            rows = [(ln, None) for ln in left_lines[:-1]]
            rows.append((left_lines[-1], right))
        else:
            rows = [(ln, None) for ln in left_lines]
            for ln in self._lines(right, width):
                rows.append(([], ln))
        for lft, rgt in rows:
            row_items = list(lft) + list(rgt or [])
            h = max((it.sizeHint().height() for it in row_items), default=0)
            if apply:
                x = x0
                for it in lft:
                    s = it.sizeHint()
                    it.setGeometry(QtCore.QRect(x, y + (h - s.height()) // 2,
                                                s.width(), s.height()))
                    placed.add(id(it))
                    x += s.width() + self._hs
                if rgt:
                    x = x0 + width - self._line_w(rgt)
                    for it in rgt:
                        s = it.sizeHint()
                        it.setGeometry(QtCore.QRect(x, y + (h - s.height()) // 2,
                                                    s.width(), s.height()))
                        placed.add(id(it))
                        x += s.width() + self._hs
            y += h + self._vs
        if apply:
            for it in self._items():     # dropped edge separators: park them
                if id(it) not in placed:
                    it.setGeometry(QtCore.QRect(0, 0, 0, 0))
        total = y - self._vs - rect.y() + m.bottom() if rows else m.top() + m.bottom()
        return max(total, 0)


class ToolbarRow(QtWidgets.QWidget):
    """A toolbar strip that WRAPS onto more lines when the window is too narrow.
    ``add_left`` appends after the previous left widget; ``add_right`` packs
    against the right edge with tk ``side=right`` semantics (the FIRST
    right-added widget ends up right-most)."""

    def __init__(self, parent=None, bg=BG_TOOLBAR):
        super().__init__(parent)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(QtGui.QPalette.Window, qcolor(bg))
        self.setPalette(pal)
        self._lay = _ToolbarFlowLayout(self)
        sp = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred,
                                   QtWidgets.QSizePolicy.Preferred)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)

    def add_left(self, w, pad=0):
        if pad:
            self._lay.add_widget(self._spacer(pad))
        self._lay.add_widget(w)
        return w

    def add_right(self, w, pad=0):
        if pad:
            self._lay.add_widget(self._spacer(pad), right=True)
        self._lay.add_widget(w, right=True)
        return w

    @staticmethod
    def _spacer(px):
        s = QtWidgets.QWidget()
        s.setFixedSize(px, 1)
        return s

    def children_widgets(self):
        return [self._lay.itemAt(i).widget() for i in range(self._lay.count())
                if self._lay.itemAt(i).widget() is not None]


class _SortItem(QtWidgets.QTreeWidgetItem):
    """Tree row that sorts by the per-column key stored in row['sort']."""

    def __lt__(self, other):
        tree = self.treeWidget()
        col = tree.sortColumn() if tree is not None else 0
        keys = getattr(tree, "_col_ids", ())
        cid = keys[col] if col < len(keys) else None
        a = (getattr(self, "sort_keys", None) or {}).get(cid)
        b = (getattr(other, "sort_keys", None) or {}).get(cid)
        try:
            return a < b
        except TypeError:
            return str(a) < str(b)


class _GapWheelFilter(QtCore.QObject):
    """ItemTable helper: routes a wheel over the open row gap's widget to the
    row it expands (ItemTable.on_row_wheel)."""

    def __init__(self, table):
        super().__init__(table)
        self._table = table

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Wheel:
            t = self._table
            gap = t._gap
            if gap is None or gap[0].parent() is None:
                return False
            if t._row_wheel(getattr(gap[0].parent(), "iid", None), ev):
                ev.accept()
                return True
        return False


class ItemTable(QtWidgets.QTreeWidget):
    """The right-panel item table: flat rows keyed by an iid string, per-tag
    foreground colours (``tag_configure``), header-click sort by each row's
    ``sort`` keys (first click = descending, then toggles)."""

    _ALIGN = {"e": Qt.AlignRight, "w": Qt.AlignLeft, "center": Qt.AlignHCenter}

    def __init__(self, cols, headers, widths, anchors=None, stretch=(),
                 font=("Courier", 8), parent=None):
        super().__init__(parent)
        self._col_ids = tuple(cols)
        self._anchors = anchors or {}
        self._rows = {}               # iid -> item
        self._tag_fg = {}
        self._tag_bg = {}
        self._sort_desc = {}
        self.setColumnCount(len(cols))
        self.setHeaderLabels([headers[c] for c in cols])
        self.setRootIsDecorated(False)
        self.setIndentation(0)          # flat table; a row gap is a child row
        # not uniform: an expanded row gap (open_row_gap) is taller than a row
        self.setUniformRowHeights(False)
        self._gap = None                # (spacer item, widget) of the open gap
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.setAllColumnsShowFocus(True)
        self.setFont(qfont(font))
        hdr = self.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionsClickable(True)
        hdr.setFont(qfont(("", 8, "bold")))
        hdr.setMinimumSectionSize(18)
        for i, c in enumerate(cols):
            hdr.setSectionResizeMode(
                i, QtWidgets.QHeaderView.Stretch if c in stretch
                else QtWidgets.QHeaderView.Interactive)
            self.setColumnWidth(i, int(widths.get(c, 60)))
            item = self.headerItem()
            item.setTextAlignment(i, int(self._ALIGN.get(self._anchors.get(c, "e"),
                                                         Qt.AlignRight) | Qt.AlignVCenter))
        hdr.sectionClicked.connect(self._on_header_clicked)
        self.setStyleSheet(
            "QTreeWidget { background-color: #363636; alternate-background-color:"
            " #414141; color: #cccccc; }"
            "QTreeWidget::item:selected { background-color: #3a5a8f; color: white; }"
            "QHeaderView::section { background-color: #484848; color: #c0c0c0;"
            " border: 1px solid #5a5a5a; padding: 1px 3px; }")

    def tag_configure(self, tag, foreground=None, background=None):
        if foreground is not None:
            self._tag_fg[tag] = foreground
        if background is not None:
            self._tag_bg[tag] = background

    def clear_rows(self):
        # the gap widget is NOT an item widget, so clear() leaves it alive (and
        # visible — hiding it would drop a mouse grab mid-drag); the caller
        # re-opens the gap on the rebuilt row or closes it.
        self._gap = None
        self.clear()
        self._rows = {}
        self._sort_desc = {}
        self.header().setSortIndicatorShown(False)

    def add_row(self, iid, values, tag=""):
        item = _SortItem([str(v) for v in values])
        item.iid = iid
        item.tag = tag
        for i, c in enumerate(self._col_ids):
            item.setTextAlignment(i, int(self._ALIGN.get(self._anchors.get(c, "e"),
                                                         Qt.AlignRight) | Qt.AlignVCenter))
        self._apply_tag(item)
        self.addTopLevelItem(item)
        self._rows[iid] = item
        return item

    def _apply_tag(self, item):
        fg = self._tag_fg.get(item.tag)
        bg = self._tag_bg.get(item.tag)
        for i in range(self.columnCount()):
            if fg:
                item.setForeground(i, QtGui.QBrush(qcolor(fg)))
            if bg:
                item.setBackground(i, QtGui.QBrush(qcolor(bg)))

    def exists(self, iid):
        return iid in self._rows

    def set_cell(self, iid, col, text):
        item = self._rows.get(iid)
        if item is not None:
            item.setText(self._col_ids.index(col), str(text))

    def iids(self):
        return [self.topLevelItem(i).iid for i in range(self.topLevelItemCount())]

    def selected_iid(self):
        sel = self.selectedItems()
        return sel[0].iid if sel else None

    def select_iid(self, iid, scroll=True):
        """Select row `iid`. Making it current scrolls it into view (Qt's
        autoScroll); `scroll`=False keeps the table where it is (re-selecting
        the same row after a rebuild must not move the table)."""
        item = self._rows.get(iid)
        if item is None:
            return
        if not item.isSelected():
            self.clearSelection()
            item.setSelected(True)
            auto = self.hasAutoScroll()
            self.setAutoScroll(auto and scroll)
            try:
                self.setCurrentItem(item)
            finally:
                self.setAutoScroll(auto)

    def see(self, iid):
        item = self._rows.get(iid)
        if item is not None:
            self.scrollToItem(item)

    def restore_scroll(self, value):
        """Scroll back to `value` after a rebuild. clear() reset the view to the
        top and the scroll range is updated lazily, so lay the rows out first
        (else the value is clamped to the emptied table's range)."""
        self.doItemsLayout()
        self.verticalScrollBar().setValue(int(value))
        self._place_gap()

    def bbox(self, iid):
        """(x, y, w, h) of the row in THIS widget's coordinates (header
        included), or None when the row is scrolled out of view."""
        item = self._rows.get(iid)
        if item is None:
            return None
        r = self.visualItemRect(item)
        if not r.isValid() or r.bottom() < 0 or r.top() > self.viewport().height():
            return None
        off = self.viewport().geometry().topLeft()
        return (r.x() + off.x(), r.y() + off.y(), r.width(), r.height())

    def clear_selected(self):
        self.clearSelection()

    # --- row gap: an inline editor that EXPANDS a row (pushes the rows below
    # down) instead of floating over them. An empty, non-selectable child row
    # of the widget's height is added under `iid` and the widget (a child of
    # the viewport, never an item widget — so row rebuilds don't destroy it) is
    # kept on top of that spacer through scrolling / sorting / resizing.

    def open_row_gap(self, iid, widget, ensure_visible=False):
        """Expand row `iid` with `widget` under it (moves an open gap)."""
        self.close_row_gap(hide=False)
        item = self._rows.get(iid)
        if item is None:
            widget.hide()
            return False
        if widget.parent() is not self.viewport():
            widget.setParent(self.viewport())
        gap = QtWidgets.QTreeWidgetItem()
        gap.setFlags(Qt.NoItemFlags)
        h = max(widget.sizeHint().height(), widget.minimumHeight(), 1)
        for c in range(self.columnCount()):   # row height = max over columns
            gap.setSizeHint(c, QtCore.QSize(1, h))
        item.addChild(gap)
        gap.setFirstColumnSpanned(True)
        item.setExpanded(True)
        self._gap = (gap, widget)
        self._watch_gap_wheel(widget)
        if ensure_visible:
            self.scrollToItem(gap)
        self._place_gap()
        QtCore.QTimer.singleShot(0, self._place_gap)   # after the relayout
        return True

    def close_row_gap(self, hide=True):
        if self._gap is not None:
            gap, widget = self._gap
            self._gap = None
            parent = gap.parent()
            if parent is not None:
                parent.removeChild(gap)
            if hide:
                widget.hide()

    def _place_gap(self):
        if self._gap is None:
            return
        gap, widget = self._gap
        r = self.visualItemRect(gap)
        if not r.isValid() or r.height() <= 0:
            widget.hide()
            return
        widget.setGeometry(0, r.y(), max(self.viewport().width(), 1), r.height())
        widget.show()
        widget.raise_()

    def updateGeometries(self):
        super().updateGeometries()
        self._place_gap()

    def wheelEvent(self, e):
        """``on_row_wheel(iid, CanvasEvent)`` (optional attribute) gets a wheel
        turned over a row first — or over the editor of that row's open row
        gap (except its sliders, which take the wheel themselves) — ; a truthy
        return consumes it (e.g. negadoctor steps the selected print param),
        else the table scrolls as usual."""
        item = self.itemAt(e.position().toPoint())
        if self._gap is not None and item is self._gap[0]:
            item = item.parent()        # the gap's empty spacer row
        if self._row_wheel(getattr(item, "iid", None), e):
            e.accept()
            return
        super().wheelEvent(e)

    def _row_wheel(self, iid, e):
        """Offer wheel event `e` over row `iid` to on_row_wheel; True = used."""
        hook = getattr(self, "on_row_wheel", None)
        if hook is None or iid is None or not e.angleDelta().y():
            return False
        m = e.modifiers()
        pos = e.position()
        ev = CanvasEvent(x=pos.x(), y=pos.y(),
                         shift=bool(m & Qt.ShiftModifier),
                         ctrl=bool(m & Qt.ControlModifier),
                         alt=bool(m & Qt.AltModifier),
                         delta=e.angleDelta().y())
        return bool(hook(iid, ev))

    def _watch_gap_wheel(self, widget):
        """A wheel over the open gap's widget — its labels / value / buttons —
        counts as one over the row it expands (Qt doesn't propagate it up to
        the table). Sliders keep their own wheel handling."""
        if getattr(self, "_gap_wheel_filter", None) is None:
            self._gap_wheel_filter = _GapWheelFilter(self)
        for w in [widget, *widget.findChildren(QtWidgets.QWidget)]:
            if isinstance(w, QtWidgets.QAbstractSlider):
                continue
            if not w.property("_gap_wheel_watched"):
                w.setProperty("_gap_wheel_watched", True)
                w.installEventFilter(self._gap_wheel_filter)

    def scrollContentsBy(self, dx, dy):
        super().scrollContentsBy(dx, dy)
        self._place_gap()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_gap()

    def _on_header_clicked(self, col):
        cid = self._col_ids[col]
        desc = not self._sort_desc.get(cid, False)
        self._sort_desc = {cid: desc}
        order = Qt.DescendingOrder if desc else Qt.AscendingOrder
        self.sortItems(col, order)
        hdr = self.header()
        hdr.setSortIndicatorShown(True)
        hdr.setSortIndicator(col, order)


class _DynamicTooltip(QtCore.QObject):
    """Event filter showing a tooltip whose text comes from a callable."""

    def __init__(self, widget, text_fn):
        super().__init__(widget)
        self._fn = text_fn
        widget.installEventFilter(self)

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.ToolTip:
            s = self._fn()
            if s:
                QtWidgets.QToolTip.showText(ev.globalPos(), str(s), obj)
            else:
                QtWidgets.QToolTip.hideText()
            return True
        return False


class _NoteEdit(QtWidgets.QLineEdit):
    """Note entry: Enter / Esc hand focus back to the canvas."""

    def __init__(self, on_done, parent=None):
        super().__init__(parent)
        self._on_done = on_done

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape):
            self._on_done()
            return
        super().keyPressEvent(e)


THUMB_ROLE = Qt.UserRole + 1
THUMB_MARK_ROLE = Qt.UserRole + 2   # a colour: frame + caption of a marked row


class _ThumbDelegate(QtWidgets.QStyledItemDelegate):
    """Paints one thumbnail row: the bitmap fitted (aspect kept) and centred in
    a box as wide as the list, the caption underneath, selection highlighted. A
    row with a THUMB_MARK_ROLE colour gets a frame + caption in that colour."""

    def __init__(self, view, max_size):
        super().__init__(view)
        self._view = view
        self._max = max_size

    def _box(self):
        mw, mh = self._max
        w = max(60, min(mw, self._view.viewport().width() - 8))
        return w, int(round(w * mh / mw))

    def sizeHint(self, option, index):
        w, h = self._box()
        fm = QtGui.QFontMetrics(option.font)
        return QtCore.QSize(w + 8, h + fm.height() + 10)

    def paint(self, p, option, index):
        p.save()
        r = option.rect
        sel = bool(option.state & QtWidgets.QStyle.State_Selected)
        p.fillRect(r, qcolor(SEL_BG if sel else BG_DARK))
        bw, bh = self._box()
        box = QtCore.QRect(r.x() + (r.width() - bw) // 2, r.y() + 3, bw, bh)
        pm = index.data(THUMB_ROLE)
        if isinstance(pm, QtGui.QPixmap) and not pm.isNull():
            s = pm.size().scaled(box.size(), Qt.KeepAspectRatio)
            tgt = QtCore.QRect(box.x() + (bw - s.width()) // 2,
                               box.y() + (bh - s.height()) // 2,
                               s.width(), s.height())
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
            p.drawPixmap(tgt, pm)
        else:
            p.setPen(qcolor("#808080"))
            p.drawText(box, int(Qt.AlignCenter), "…")
        mark = index.data(THUMB_MARK_ROLE)
        if mark:
            p.setPen(QtGui.QPen(qcolor(mark), 2))
            p.drawRect(box.adjusted(1, 1, -1, -1))
        p.setPen(qcolor(mark or ("white" if sel else "#cccccc")))
        p.setFont(option.font)
        txt = QtCore.QRect(r.x() + 2, box.bottom() + 2, r.width() - 4,
                           r.bottom() - box.bottom() - 2)
        p.drawText(txt, int(Qt.AlignHCenter | Qt.AlignTop), str(index.data()))
        p.restore()


class _ThumbList(QtWidgets.QListWidget):
    """Single-column thumbnail strip whose rows follow the viewport width, so a
    narrow left panel shrinks the thumbnails instead of clipping them."""

    def __init__(self, max_size, parent=None):
        super().__init__(parent)
        self.setItemDelegate(_ThumbDelegate(self, max_size))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.setSpacing(1)
        self._wheel_accum = 0

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.doItemsLayout()        # row heights depend on the width

    def wheelEvent(self, e):
        """One mouse-wheel notch = one thumbnail row (Qt's default scrolls
        wheelScrollLines=3 steps per notch, i.e. 3 thumbnails). Touchpad
        pixel-precise scrolling keeps Qt's default handling."""
        if not e.pixelDelta().isNull() or self.count() == 0:
            super().wheelEvent(e)
            return
        self._wheel_accum += e.angleDelta().y()
        notches = int(self._wheel_accum / 120)    # truncates toward zero
        if notches:
            self._wheel_accum -= notches * 120
            # Row pitch as laid out (row height + spacing), measured from the
            # view itself — the delegate's height follows the viewport width.
            r0 = self.visualRect(self.model().index(0, 0))
            if self.count() > 1:
                pitch = self.visualRect(self.model().index(1, 0)).y() - r0.y()
            else:
                pitch = r0.height()
            bar = self.verticalScrollBar()
            bar.setValue(bar.value() - notches * pitch)
        e.accept()


class _ThumbBridge(QtCore.QObject):
    """Carries rendered thumbnails from worker threads to the GUI thread."""
    thumb = QtCore.Signal(int, int, object)     # generation, index, PIL|None


class _KeyFilter(QtCore.QObject):
    """App-wide key filter: routes key presses aimed at the owner's main
    window to its shortcut dispatcher before any focused widget sees them
    (the same precedence tk's root.bind had)."""

    def __init__(self, owner):
        super().__init__()
        self._owner = owner

    def eventFilter(self, obj, ev):
        if ev.type() != QtCore.QEvent.KeyPress:
            return False
        owner = self._owner
        if not owner.alive or not isinstance(obj, QtWidgets.QWidget):
            return False
        if obj.window() is not owner.root:
            return False
        try:
            return bool(owner._dispatch_key(ev))
        except Exception:
            import traceback
            traceback.print_exc()
            return True


class _MainWindow(QtWidgets.QMainWindow):
    def __init__(self, owner):
        super().__init__()
        self._owner = owner
        self._close_allowed = False

    def closeEvent(self, ev):
        if not self._close_allowed:
            # _on_close may pop the finish dialog; it calls _destroy() (setting
            # _close_allowed) when the window should really go. Qt ignores a
            # nested close() issued from inside closeEvent, so the decision is
            # applied to THIS event instead.
            self._owner._on_close()
        if self._close_allowed:
            ev.accept()
        else:
            ev.ignore()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._owner._on_root_resize()


# Qt key names for tk-style keysyms (bind_key sequences).
_KEYSYM = {
    "space": Qt.Key_Space, "Return": Qt.Key_Return, "KP_Enter": Qt.Key_Enter,
    "Escape": Qt.Key_Escape, "Delete": Qt.Key_Delete, "BackSpace": Qt.Key_Backspace,
    "Tab": Qt.Key_Tab, "Left": Qt.Key_Left, "Right": Qt.Key_Right, "Up": Qt.Key_Up,
    "Down": Qt.Key_Down, "Home": Qt.Key_Home, "End": Qt.Key_End,
    "Prior": Qt.Key_PageUp, "Next": Qt.Key_PageDown, "Insert": Qt.Key_Insert,
    "equal": Qt.Key_Equal, "plus": Qt.Key_Plus, "minus": Qt.Key_Minus,
    "KP_Add": Qt.Key_Plus, "KP_Subtract": Qt.Key_Minus,
    "bracketleft": Qt.Key_BracketLeft, "bracketright": Qt.Key_BracketRight,
    "comma": Qt.Key_Comma, "period": Qt.Key_Period, "slash": Qt.Key_Slash,
    "backslash": Qt.Key_Backslash, "semicolon": Qt.Key_Semicolon,
    "apostrophe": Qt.Key_Apostrophe, "grave": Qt.Key_QuoteLeft,
    "question": Qt.Key_Question, "asterisk": Qt.Key_Asterisk,
}
for _i in range(1, 13):
    _KEYSYM[f"F{_i}"] = getattr(Qt, f"Key_F{_i}")


# ---------------------------------------------------------------------------
# Base viewer class
# ---------------------------------------------------------------------------

class DebugUIBase:
    # --- Class-level configuration (override in subclasses) ---
    WINDOW_TITLE = "Debug UI"
    WINDOW_GEOMETRY = "1400x900"
    EMPTY_SESSION_MESSAGE = "No debug session files found in:"
    ANNOTATION_SUFFIX = "_annotations.json"
    REPORT_FILENAME = "debug_report.txt"
    # Item table (right panel) columns
    ITEM_COLS = ()            # tuple of column ids
    ITEM_HEADERS = {}         # col -> header text
    ITEM_WIDTHS = {}          # col -> px width
    ITEM_ANCHORS = {}         # col -> anchor (default "e")
    ITEM_STRETCH = ()         # cols that absorb the panel's extra width
    ITEM_PANEL_TITLE = "Items:"
    CENTER_BUTTON_TEXT = "Center on item"
    # When True, the right panel splits vertically (draggable splitter): the
    # item table on top, a feature footer (build_item_panel_footer) below it.
    HAS_ITEM_PANEL_FOOTER = False
    # Initial width (px) of the right-side item panel.
    ITEM_PANEL_WIDTH = 230
    # When True, on window resize the center (image) pane is shrunk to the width
    # the height-fitted image actually needs, and the freed horizontal space is
    # handed to the item panel (no wasted pillarbox black bars). Off by default;
    # UIs with a rich right panel (color wheels) opt in.
    REFLOW_TO_IMAGE = False
    # Upper bound on the item panel's share of the window width when reflowing.
    REFLOW_ITEM_MAX_FRAC = 0.45
    # When False, the bottom-left button column (feature buttons + Clear
    # Selection / Fit / Hide Markers) is omitted — for UIs whose actions all
    # live on the menu bar + toolbar.
    SHOW_BOTTOM_BUTTONS = True
    # When True the UI may start with ZERO images (no empty-session error, no
    # auto-load of image 0) and have them appended later via add_image().
    ALLOW_EMPTY_SESSION = False
    # When True, closing the window first pops the "finish editing" dialog (two
    # checkboxes: apply annotations back to darktable / delete the temp folder),
    # writes close_choices.txt for the Lua caller, and calls write_apply_results()
    # only when "apply" was chosen. Set by every continuous-edit / apply flow.
    CLOSE_DIALOG = False
    CLOSE_APPLY_DEFAULT = True          # initial state of the "apply" checkbox
    CLOSE_DELETE_TEMP_DEFAULT = False   # initial state of the "delete temp" checkbox
    CLOSE_DELETE_TEMP_ENABLED = True    # False => checkbox greyed out (e.g. a saved
                                        # ground-truth folder must never be deleted)
    # Set by the smoke tests to skip the modal and use the CLOSE_* defaults, so
    # the close path can be driven programmatically.
    CLOSE_DIALOG_AUTOCONFIRM = False
    CLOSE_CHOICES_FILENAME = "close_choices.txt"

    THUMB_SIZE = (210, 140)

    def __init__(self, session_dir):
        ensure_app()
        self.session_dir = session_dir
        self.export_dir = session_dir   # legacy alias used by feature code
        self.alive = True
        self.root = _MainWindow(self)
        self._update_title()
        # Qt scales device-independent pixels itself; kept so feature code can
        # keep writing self.scaled(px) for layout literals.
        self.ui_scale = 1.0
        w, _, h = self.WINDOW_GEOMETRY.partition("+")[0].partition("x")
        try:
            self.root.resize(int(w), int(h))
        except ValueError:
            self.root.resize(1400, 900)

        images, constants = self.load_session(session_dir)
        if not images and not self.ALLOW_EMPTY_SESSION:
            QtWidgets.QMessageBox.critical(
                None, "Error", f"{self.EMPTY_SESSION_MESSAGE}\n{session_dir}")
            self._destroy()
            return

        self.data = {"images": images, "constants": constants}
        self.images = images
        self.constants = constants
        # Total wall-clock time of the detection run that produced this
        # session (session-level; duplicated into every per-image file)
        self.run_wall_time_s = images[0].get("run_wall_time_s") if images else None

        # Per-image annotation state (schema defined by the subclass)
        self.annotations = {}
        for img in self.images:
            self.annotations[img["stem"]] = self.new_annotation_state(img)

        # Load any previously saved annotations
        self._load_existing_annotations()

        # Bumped whenever the whole image set is torn down + repopulated
        # (reset_images, used by the calibration-review roll switcher), so a
        # thumbnail render that was queued for the PREVIOUS set is discarded by
        # index when it lands instead of painting the wrong frame's row.
        self._img_generation = 0

        # View state
        self.current_idx = 0
        self.zoom = 1.0
        self.fit_zoom = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.pil_image = None
        self.photo_image = None

        # Feature-specific selection state
        self.init_selection_state()
        # Mode flags (review_mode / apply_mode / …) are settled now, so stamp
        # the window title with the current-mode prefix (e.g. "[Calib. review]").
        self._update_title()

        # Visibility
        self.hide_markers = False

        # Display color management (sRGB -> monitor profile, like darktable).
        # On by default; the transform itself is built lazily/cached on first use.
        self.color_manage = True

        # Histogram + pipette (shared; rendered in the left panel, above the
        # thumbnails — NOT on the canvas). _clip_stats is optional (a feature may
        # set it from _histogram_pixels to draw clip spikes); _disp_arr caches the
        # ndarray of the displayed image for the per-pixel hover readout.
        self.show_histogram = True
        self._hist_data = None
        self._clip_stats = None
        self._pointer_xy = None
        self._disp_arr = None
        self._disp_arr_id = None

        # Rubber-band drag
        self.drag_start: "tuple | None" = None
        self.is_dragging = False
        self.ctrl_drag_mode = False

        # Pan state
        self.pan_start = None
        self.pan_offset_at_start = None

        # Track whether we're at fit zoom so resize can re-fit automatically
        self.at_fit_zoom = True

        self.item_list_data = {}      # iid -> row dict from item_rows()
        self._syncing_selection = False
        self._reflow_after_id = None
        self._fit_after_id = None

        # Keyboard shortcuts (see bind_key). Letter / bracket shortcuts are
        # dispatched by PHYSICAL key position on Windows (virtual-key code) so
        # they work under any input language; everything else by Qt key.
        self._phys_keymap = {}
        self._phys_ctrl_keymap = {}     # Ctrl+<letter> shortcuts, by keycode
        self._keymap = {}               # (qt_key, ctrl, shift, alt) -> fn

        self._thumb_bridge = _ThumbBridge()
        self._thumb_bridge.thumb.connect(self._on_thumb_ready)

        self._build_ui()
        self._key_filter = _KeyFilter(self)
        QtWidgets.QApplication.instance().installEventFilter(self._key_filter)

        # Defer all post-UI work so the window skeleton appears immediately.
        self.after(0, self._populate_thumb_list)
        if self.images:
            self.after(150, lambda: self._load_image_by_idx(
                self.initial_image_index()))

    # ------------------------------------------------------------------
    # Timers / lifecycle helpers
    # ------------------------------------------------------------------

    def after(self, ms, fn, *args):
        """Run fn(*args) once after `ms` milliseconds on the GUI thread.
        Returns a handle for after_cancel. Never fires once the window is gone."""
        t = QtCore.QTimer(self.root)
        t.setSingleShot(True)

        def fire():
            t.deleteLater()
            if self.alive:
                fn(*args)
        t.timeout.connect(fire)
        t.start(max(0, int(ms)))
        return t

    def after_idle(self, fn, *args):
        return self.after(0, fn, *args)

    def after_cancel(self, handle):
        if handle is None:
            return
        try:
            handle.stop()
            handle.deleteLater()
        except RuntimeError:
            pass

    def winfo_exists(self):
        return self.alive

    def show(self):
        """Show the main window in the foreground (run_main and the smoke tests
        call this) — see keep_in_front: launched from darktable it would
        otherwise often sink behind darktable's window."""
        if self.alive:
            self.root.show()
            keep_in_front(self.root)

    def _destroy(self):
        """Close the main window for good (no close dialog)."""
        self.alive = False
        try:
            app = QtWidgets.QApplication.instance()
            if getattr(self, "_key_filter", None) is not None and app is not None:
                app.removeEventFilter(self._key_filter)
        except Exception:
            pass
        self.root._close_allowed = True
        self.root.close()
        # Like tk's root.destroy(): take any open popup (legend / shortcuts) down
        # too, so the event loop ends and a blocking Lua caller gets control back.
        app = QtWidgets.QApplication.instance()
        if app is not None:
            for w in app.topLevelWidgets():
                if w is not self.root and w.parentWidget() is self.root \
                        and w.isVisible():
                    w.close()

    def scaled(self, px):
        """Layout-size literal in device-independent pixels (Qt handles DPI)."""
        return int(round(px))

    # ------------------------------------------------------------------
    # Hooks: session / annotations  (subclass MUST implement)
    # ------------------------------------------------------------------

    def load_session(self, session_dir):
        """Return (images, constants). Each image dict needs stem,
        image_path, width, height."""
        raise NotImplementedError

    def new_annotation_state(self, img_dict):
        """Return a fresh in-memory annotation dict for one image."""
        raise NotImplementedError

    def serialize_annotations(self, stem):
        """Return the JSON-serializable dict written to {stem}_annotations.json."""
        raise NotImplementedError

    def deserialize_annotations(self, img_dict, data):
        """Restore in-memory annotation state from a loaded annotations dict."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Hooks: rendering  (subclass MUST implement)
    # ------------------------------------------------------------------

    def draw_overlays(self):
        """Draw all feature markers for the current image on self.canvas."""
        raise NotImplementedError

    def overlay_tags(self):
        """Canvas tags deleted before each marker redraw."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Hooks: layout / text  (optional)
    #
    # Every `parent` handed to a layout hook is a QWidget with a QVBoxLayout
    # (parent.layout()); add widgets with parent.layout().addWidget(…).
    # ------------------------------------------------------------------

    def build_left_controls(self, parent):
        """Feature widgets between the thumbnail list and the status label."""

    def build_left_info(self, parent):
        """Feature widgets below the status label (legend, key hints)."""

    def build_feature_buttons(self, btn_frame, btn_cfg):
        """Feature buttons/labels above the common bottom buttons. Use
        self.panel_button(btn_frame, text, command) to add one."""

    def build_item_panel_footer(self, parent):
        """Feature widgets in the bottom pane of the right panel, below the
        item table's splitter (only used when HAS_ITEM_PANEL_FOOTER)."""

    # --- menus ---

    def build_menus(self, menubar):
        """Build the window menu bar: a generic View / Navigate / Help skeleton
        shared by every feature UI. Feature UIs normally override the HOOKS
        (extend_view_menu / build_feature_menus / extend_help_menu) rather than
        this method, so they inherit the common items (fit/zoom/hide/colour-
        management, next/previous image) for free."""
        view = QtWidgets.QMenu("View", menubar)
        self.extend_view_menu(view)              # feature view toggles first
        if view.actions():
            view.addSeparator()
        self.menu_command(view, "Fit to window", self._fit_to_window, "F")
        self.menu_command(view, "Zoom in", lambda: self._zoom_step(2.0), "+")
        self.menu_command(view, "Zoom out", lambda: self._zoom_step(0.5), "-")
        view.addSeparator()
        # Toggle settings are CHECKABLE items named for the thing itself (not
        # "Show X" / "X on / off") — the checkmark IS the current state. The H/P
        # keys and any toolbar buttons drive the same state; the _toggle_*
        # handlers keep these menu vars in sync so the checkmark stays correct.
        self._mv_markers = Var(not self.hide_markers)
        self.menu_check(view, "Markers", self._mv_markers,
                        self._toggle_hide_markers, "H")
        self._mv_color_manage = Var(self.color_manage)
        self.menu_check(view, "Display color management", self._mv_color_manage,
                        self._toggle_color_manage, "P")
        menubar.addMenu(view)

        self.build_feature_menus(menubar)        # feature cascades (Select/Adjust/…)

        nav = QtWidgets.QMenu("Navigate", menubar)
        self.menu_command(nav, "Next image", lambda: self._nav_image(+1), "Space")
        self.menu_command(nav, "Previous image", lambda: self._nav_image(-1), "B")
        self.extend_navigate_menu(nav)
        menubar.addMenu(nav)

        helpm = QtWidgets.QMenu("Help", menubar)
        self.extend_help_menu(helpm)
        if helpm.actions():
            menubar.addMenu(helpm)

    def extend_view_menu(self, view):
        """Feature-specific items prepended to the shared View menu (optional)."""

    def extend_navigate_menu(self, nav):
        """Feature-specific items appended to the shared Navigate menu (optional)."""

    def initial_image_index(self):
        """Index of the image a loaded session opens on (default: the first)."""
        return 0

    def thumb_row_text(self, img_dict):
        """Caption of an image's thumbnail-strip row (default: its stem). A
        feature whose caption depends on state calls refresh_thumb_captions()
        after that state changes."""
        return img_dict["stem"]

    def thumb_row_mark(self, img_dict):
        """A colour that frames an image's thumbnail + tints its caption (e.g.
        the frame a roll-wide value comes from), or None (default)."""
        return None

    def refresh_thumb_captions(self):
        """Re-apply thumb_row_text() / thumb_row_mark() to every thumbnail row."""
        for item, img_dict in zip(self.lb_rows, self.images):
            text = self.thumb_row_text(img_dict)
            if item.text() != text:
                item.setText(text)
            mark = self.thumb_row_mark(img_dict)
            if item.data(THUMB_MARK_ROLE) != mark:
                item.setData(THUMB_MARK_ROLE, mark)

    def build_feature_menus(self, menubar):
        """Feature-specific menu cascades, inserted after View (optional).
        Create one with self.menu_cascade(menubar, "Name")."""

    def extend_help_menu(self, helpm):
        """Feature-specific Help-menu items; the Help cascade is only shown when
        this adds at least one (optional)."""

    @staticmethod
    def _menu_label(label, accelerator):
        # The text after a TAB is drawn in the menu's shortcut column WITHOUT
        # registering a QShortcut — keys are dispatched by bind_key, so a real
        # shortcut here would double-fire.
        return f"{label}\t{accelerator}" if accelerator else label

    def menu_cascade(self, parent_menu, label):
        """Add (and return) a sub-menu to a QMenuBar / QMenu."""
        m = QtWidgets.QMenu(label, parent_menu)
        parent_menu.addMenu(m)
        return m

    def menu_command(self, menu, label, command, accelerator=None, enabled=True):
        act = QtGui.QAction(self._menu_label(label, accelerator), menu)
        act.triggered.connect(lambda checked=False: command())
        act.setEnabled(enabled)
        menu.addAction(act)
        return act

    def menu_check(self, menu, label, var, command=None, accelerator=None):
        """A checkable item bound to a Var: clicking flips the var THEN calls
        command(); a programmatic var.set() moves the checkmark (no command)."""
        act = QtGui.QAction(self._menu_label(label, accelerator), menu)
        act.setCheckable(True)
        act.setChecked(bool(var.get()))

        def on_trig(checked):
            var.set(bool(checked))
            if command is not None:
                command()
            act.blockSignals(True)
            act.setChecked(bool(var.get()))
            act.blockSignals(False)
        act.triggered.connect(on_trig)

        def on_var(v):
            act.blockSignals(True)
            act.setChecked(bool(v))
            act.blockSignals(False)
        var.trace(on_var)
        menu.addAction(act)
        return act

    def menu_radio(self, menu, label, var, value, command=None, accelerator=None):
        """A radio item: checked while var.get() == value; clicking sets the var
        to value then calls command()."""
        group = getattr(var, "_qt_group", None)
        if group is None:
            group = QtGui.QActionGroup(menu)
            group.setExclusive(True)
            var._qt_group = group
        act = QtGui.QAction(self._menu_label(label, accelerator), menu)
        act.setCheckable(True)
        act.setChecked(var.get() == value)
        group.addAction(act)

        def on_trig(checked):
            var.set(value)
            if command is not None:
                command()
            act.blockSignals(True)
            act.setChecked(var.get() == value)
            act.blockSignals(False)
        act.triggered.connect(on_trig)

        def on_var(v):
            act.blockSignals(True)
            act.setChecked(v == value)
            act.blockSignals(False)
        var.trace(on_var)
        menu.addAction(act)
        return act

    def _set_menu_var(self, name, value):
        """Sync a View-menu checkable/radio var to the real state, so the
        checkmark stays correct no matter what drove the change (a key, a
        toolbar button, or a toggle that no-op'd). No-op if the var doesn't
        exist (e.g. a review-only var outside a review session)."""
        var = getattr(self, name, None)
        if var is not None:
            var.set(value)

    # --- toolbar ---

    TOOLBAR_BTN_STYLE = ("QToolButton { background-color: #585858; border: none;"
                         " padding: 3px 6px; }"
                         "QToolButton:hover { background-color: #686868; }"
                         "QToolButton:pressed { background-color: #4a4a4a; }"
                         "QToolButton:disabled { color: #808080; }")

    def build_toolbar(self, parent):
        """Top toolbar across the center panel: the COMMON navigation + zoom
        buttons (◀ ▶ | － ＋ Fit) every UI shares, then the feature's own widgets
        via the build_feature_toolbar hook. `parent` is the toolbar container
        (QWidget + QVBoxLayout); a feature may add extra rows to it."""
        row = ToolbarRow()
        parent.layout().addWidget(row)
        self._toolbar_row = row
        self.toolbar_button(row, "◀", lambda: self._nav_image(-1))
        self.toolbar_button(row, "▶", lambda: self._nav_image(+1))
        self.toolbar_separator(row)
        self.toolbar_button(row, "－", lambda: self._zoom_step(0.5))
        self.toolbar_button(row, "＋", lambda: self._zoom_step(2.0))
        self.toolbar_button(row, "Fit", self._fit_to_window)
        self.build_feature_toolbar(parent, row)

    def toolbar_button(self, row, text, command, side="left", fg=None):
        """Add a flat toolbar button to `row` and return it. side='right' packs
        it against the right edge."""
        b = QtWidgets.QToolButton()
        b.setText(text)
        b.setAutoRaise(False)
        b.setProperty("_base_style", self.TOOLBAR_BTN_STYLE)
        b.setProperty("_fg", fg or "white")
        _restyle(b)
        b.clicked.connect(lambda checked=False: command())
        (row.add_right if side == "right" else row.add_left)(b)
        return b

    def toolbar_separator(self, row, side="left"):
        """Add a thin vertical separator to the toolbar `row`."""
        sep = QtWidgets.QFrame()
        sep.setFixedWidth(1)
        sep.setStyleSheet("background-color: #6a6a6a;")
        holder = QtWidgets.QWidget()
        holder.setProperty("_tb_sep", True)   # dropped at a toolbar line break
        hbox(holder, margins=(5, 3, 5, 3)).addWidget(sep)
        holder.setFixedHeight(24)
        (row.add_right if side == "right" else row.add_left)(holder)
        return holder

    def toolbar_label(self, row, text, side="left", fg=FG_DIM):
        lab = label(text, fg=fg)
        (row.add_right if side == "right" else row.add_left)(lab)
        return lab

    def panel_button(self, parent, text, command):
        """A flat full-width button for the bottom button column."""
        b = QtWidgets.QPushButton(text)
        b.setStyleSheet("QPushButton { background-color: #585858; color: white;"
                        " border: none; padding: 4px 8px; }"
                        "QPushButton:hover { background-color: #686868; }"
                        "QPushButton:disabled { color: #808080; }")
        b.clicked.connect(lambda checked=False: command())
        parent.layout().addWidget(b)
        return b

    def make_readonly_combobox(self, parent, var, values, max_width=22,
                               min_width=14, on_select=None, display=None,
                               item_tips=None, disabled=()):
        """A readonly QComboBox bound to a Var that stays readable when an entry
        (e.g. a preset name) is LONGER than the box: the box is sized to the
        longest entry but capped at max_width characters so it stays COMPACT in
        a crowded toolbar, the drop-down LIST is widened to fit the longest entry
        in full regardless of that cap, and the tooltip shows the full selected
        entry. on_select() runs after a USER selection (the var is already set).
        `parent` is unused (kept for call-site symmetry) — add the returned
        combo to a layout / toolbar row yourself.

        Optional, per VALUE: `display` {value: shown text} lets an entry show
        more than the value it stands for (the var always holds the VALUE —
        callers keep matching on it); `item_tips` {value: text} is the entry's
        hover tooltip in the list and the box's tooltip while selected; values
        in `disabled` are listed greyed out and can't be picked."""
        display = display or {}
        item_tips = item_tips or {}
        combo = QtWidgets.QComboBox()
        for v in values:
            combo.addItem(str(display.get(v, v)), str(v))
        for i, v in enumerate(values):
            if v in item_tips:
                combo.setItemData(i, item_tips[v], Qt.ToolTipRole)
            if v in disabled:
                item = combo.model().item(i)
                if item is not None:
                    item.setEnabled(False)
        longest = max((len(combo.itemText(i)) for i in range(combo.count())),
                      default=min_width)
        combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(min(max(longest, min_width), max_width))
        self._widen_combobox_popdown(combo)

        def tip_for(v):
            return str(item_tips.get(v) or display.get(v, v))

        def show(v):
            i = combo.findData(str(v))
            if i >= 0:
                combo.setCurrentIndex(i)
            combo.setToolTip(tip_for(v))
        show(var.get())

        def on_user(idx):
            v = combo.itemData(idx)
            var.set(v)
            combo.setToolTip(tip_for(v))
            if on_select is not None:
                on_select()
        combo.activated.connect(on_user)

        def on_var(v):
            combo.blockSignals(True)
            show(v)
            combo.blockSignals(False)
        var.trace(on_var)
        return combo

    @staticmethod
    def _widen_combobox_popdown(combo):
        """Make the drop-down LIST wide enough to show the longest value."""
        fm = combo.fontMetrics()
        text_px = max((fm.horizontalAdvance(combo.itemText(i))
                       for i in range(combo.count())), default=0)
        combo.view().setMinimumWidth(text_px + 40)

    @staticmethod
    def set_combobox_values(combo, values):
        """Replace a combo's entries (keeps the popup widened)."""
        cur = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        for v in values:   # item data = the value (make_readonly_combobox's contract)
            combo.addItem(str(v), str(v))
        combo.setCurrentText(cur)
        combo.blockSignals(False)
        DebugUIBase._widen_combobox_popdown(combo)

    @staticmethod
    def attach_tooltip(widget, text, delay_ms=450):
        """Attach a hover tooltip to `widget`. `text` is a plain string OR a
        no-arg callable returning the current string (dynamic content); a blank
        result shows nothing. Returns a `hide()` callable."""
        if callable(text):
            widget._dyn_tip = _DynamicTooltip(widget, text)
        else:
            widget.setToolTip(text)
        return QtWidgets.QToolTip.hideText

    def build_feature_toolbar(self, toolbar, row):
        """Feature toolbar widgets: add to `row` (a ToolbarRow — use
        toolbar_button / toolbar_separator / row.add_left / row.add_right), or
        add another ToolbarRow to `toolbar.layout()`. Optional."""

    def bind_feature_keys(self):
        """Feature keyboard shortcuts (self.bind_key)."""

    def build_item_panel_top(self, parent):
        """Optional feature section ABOVE the item-table title (e.g. a
        detection-params table). No-op by default."""

    def configure_item_tags(self, tree):
        """Configure semantic foreground tags on the item table
        (tree.tag_configure(tag, foreground=…))."""

    def image_status_text(self, img_dict) -> str:
        return f"{img_dict['width']} × {img_dict['height']} px"

    def default_info_text(self) -> str:
        return "No marker selected."

    def update_counts(self):
        """Refresh feature count labels after image switch."""

    # ------------------------------------------------------------------
    # Window title / mode prefix
    # ------------------------------------------------------------------

    def _window_base_title(self):
        """The un-prefixed window title. Override to vary by sub-mode."""
        return self.WINDOW_TITLE

    def _mode_prefix(self):
        """Short label for the current UI mode, shown as a bracketed prefix in
        the window title (e.g. "Calib. review", "Correction"). None = no prefix."""
        if getattr(self, "review_mode", False):
            return "Calib. review"
        if getattr(self, "apply_mode", False):
            return "Correction"
        return None

    def _update_title(self):
        """Re-stamp the window title with the current-mode prefix."""
        prefix = self._mode_prefix()
        base = self._window_base_title()
        self.root.setWindowTitle("[{}] {}".format(prefix, base) if prefix else base)

    def init_selection_state(self):
        """Create feature selection-state attributes (no widgets exist yet)."""

    def reset_selection(self):
        """Clear feature selection state and dependent widget states."""

    def reset_for_new_image(self):
        """Reset feature state when switching images (default: selection only)."""
        self.reset_selection()

    # ------------------------------------------------------------------
    # Hooks: interaction  (optional) — `event` is a CanvasEvent
    # ------------------------------------------------------------------

    def handle_press_override(self, event) -> bool:
        """Return True to consume a left-button press (modal tools)."""
        return False

    def handle_drag_override(self, event) -> bool:
        """Return True to consume a left-button drag (modal tools)."""
        return False

    def handle_release_override(self, event) -> bool:
        """Return True to consume a left-button release (modal tools)."""
        return False

    def on_scroll_override(self, event) -> bool:
        """Return True to consume a mousewheel event (else base zooms)."""
        return False

    def on_click(self, canvas_x, canvas_y):
        """Plain left click."""

    def on_shift_click(self, canvas_x, canvas_y):
        """Shift + left click."""

    def on_ctrl_click(self, canvas_x, canvas_y):
        """Ctrl + left click (no drag)."""

    def on_rubber_band(self, ix1, iy1, ix2, iy2, additive):
        """Rubber-band selection released; coords are image-space, ix1<=ix2,
        iy1<=iy2. additive=True when Shift was held."""

    # ------------------------------------------------------------------
    # Hooks: item table  (subclass MUST implement when ITEM_COLS is set)
    # ------------------------------------------------------------------

    def item_rows(self) -> list:
        """Return list of row dicts for the current image:
        {"iid": str, "values": tuple, "tag": semantic-tag str,
         "sort": {col: sortable value}, ...feature keys...}"""
        return []

    def item_panel_header_text(self) -> str:
        return ""

    def on_item_row_selected(self, row):
        """A table row was selected by the user; sync canvas selection."""

    def is_row_currently_selected(self, row) -> bool:
        """True when the row's item is already in the canvas selection (a
        selection echo is then ignored so a multi-selection isn't collapsed)."""
        return False

    def selected_row_iid(self) -> "str | None":
        """iid of the table row matching the canvas selection, or None."""
        return None

    def selection_center(self) -> "tuple | None":
        """(ix, iy) image coords of the selected item, or None."""
        return None

    # ------------------------------------------------------------------
    # Hooks: report  (subclass MUST implement)
    # ------------------------------------------------------------------

    def report_title(self) -> str:
        return "DEBUG REPORT"

    def report_constants_lines(self) -> list:
        """Lines describing detection constants in effect."""
        return []

    def report_body_lines(self) -> list:
        """Per-image sections + summary."""
        return []

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = self.root
        # Window menu bar (feature cascades; only attached if populated)
        menubar = QtWidgets.QMenuBar(root)
        self.build_menus(menubar)
        if menubar.actions():
            root.setMenuBar(menubar)
        self.menubar = menubar

        # Splitter: left panel | center (canvas) | right item panel
        paned = QtWidgets.QSplitter(Qt.Horizontal)
        paned.setHandleWidth(6)
        paned.setChildrenCollapsible(False)
        root.setCentralWidget(paned)
        self.paned = paned

        # ---- LEFT PANEL ----
        left = panel(BG_PANEL, margins=(4, 4, 4, 4), spacing=3)
        left.setMinimumWidth(160)
        paned.addWidget(left)
        self.left_pane = left
        llay = left.layout()

        # Histogram + pipette section at the very top of the left panel (above
        # the thumbnails), shared by every UI.
        self._build_histogram_panel(left)

        llay.addWidget(label("Images:", font=("", 10, "bold")))
        lb = _ThumbList(self.THUMB_SIZE)
        lb.setStyleSheet("QListWidget { background-color: #363636; color: #cccccc;"
                         " border: none; }"
                         "QListWidget::item:selected { background-color: #3a5a8f;"
                         " color: white; }")
        lb.setFont(qfont(("", 8)))
        lb.setFocusPolicy(Qt.NoFocus)
        lb.itemClicked.connect(lambda item: self._on_thumb_row_click(lb.row(item)))
        llay.addWidget(lb, 1)
        self.lb_list = lb
        self.lb_rows = []        # QListWidgetItem per image
        self.lb_photos = []      # QPixmap per row (None until rendered)
        self.lb_thumb_src = {}   # row -> source PIL thumbnail (present_thumb)

        self.build_left_controls(left)

        self.status_label = label("", fg=FG_DIM, font=("", 9), wrap=True)
        llay.addWidget(self.status_label)

        self.build_left_info(left)

        # ---- CENTER PANEL (toolbar + canvas + bottom panel) ----
        center = panel(BG_DARK, spacing=0)
        paned.addWidget(center)
        self.center_pane = center
        clay = center.layout()

        toolbar = panel(BG_TOOLBAR, spacing=0)
        self.build_toolbar(toolbar)
        if toolbar.layout().count():
            # Rows are ToolbarRows (flow layouts): when the window is too narrow
            # their buttons wrap onto more lines instead of being squeezed or
            # clipped, so the toolbar never forces the center pane wide.
            clay.addWidget(toolbar)
        self.toolbar = toolbar

        self.canvas = OverlayCanvas(bg=BG_DARK)
        self.canvas.set_cursor("crosshair")
        clay.addWidget(self.canvas, 1)
        h = self.canvas.handlers
        h["press1"] = self._on_left_press
        h["drag1"] = self._on_left_drag
        h["release1"] = self._on_left_release
        h["press2"] = self._on_pan_start
        h["drag2"] = self._on_pan_move
        h["release2"] = self._on_pan_end
        h["motion"] = self._on_canvas_motion        # pipette
        h["leave"] = self._on_canvas_leave
        h["wheel"] = self._on_mousewheel
        h["resize"] = self._on_canvas_configure

        self.bind_key("<f>", lambda e: self._fit_to_window())
        self.bind_key("<F>", lambda e: self._fit_to_window())
        self.bind_key("<h>", lambda e: self._toggle_hide_markers())
        self.bind_key("<H>", lambda e: self._toggle_hide_markers())
        self.bind_key("<equal>", lambda e: self._zoom_step(2.0))    # + key (no shift)
        self.bind_key("<plus>", lambda e: self._zoom_step(2.0))     # + key (with shift)
        self.bind_key("<minus>", lambda e: self._zoom_step(0.5))
        pan_step = 80
        pan_big = 300
        self.bind_key("<Left>",        lambda e: self._pan_by(pan_step, 0))
        self.bind_key("<Right>",       lambda e: self._pan_by(-pan_step, 0))
        self.bind_key("<Up>",          lambda e: self._pan_by(0, pan_step))
        self.bind_key("<Down>",        lambda e: self._pan_by(0, -pan_step))
        self.bind_key("<Shift-Left>",  lambda e: self._pan_by(pan_big, 0))
        self.bind_key("<Shift-Right>", lambda e: self._pan_by(-pan_big, 0))
        self.bind_key("<Shift-Up>",    lambda e: self._pan_by(0, pan_big))
        self.bind_key("<Shift-Down>",  lambda e: self._pan_by(0, -pan_big))
        self.bind_key("<space>",       lambda e: self._nav_image(+1))
        self.bind_key("<b>",           lambda e: self._nav_image(-1))
        self.bind_key("<B>",           lambda e: self._nav_image(-1))
        self.bind_key("<p>",           lambda e: self._toggle_color_manage())
        self.bind_key("<P>",           lambda e: self._toggle_color_manage())
        self.bind_feature_keys()

        # Bottom panel
        bottom = panel(BG_PANEL, layout="h", margins=(8, 6, 8, 6), spacing=8)
        bottom.setFixedHeight(190)
        clay.addWidget(bottom)

        info = QtWidgets.QWidget()
        ilay = vbox(info, spacing=2)
        bottom.layout().addWidget(info, 1)
        ilay.addWidget(label("Selected:", fg=FG_DIM, font=("", 9, "bold")))
        self.info_text = QtWidgets.QPlainTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setFont(qfont(("Courier", 9)))
        self.info_text.setFocusPolicy(Qt.NoFocus)
        self.info_text.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.info_text.setStyleSheet("QPlainTextEdit { background-color: #363636;"
                                     " color: white; padding: 2px; }")
        ilay.addWidget(self.info_text, 1)
        self._set_info_text(self.default_info_text())

        # Note entry: free-text user annotation for the selected object.
        # Saved live on every keystroke into the per-image annotations JSON
        # (and the debug report) so the annotation session can be handed over
        # for algorithm tuning. Enter/Esc just return focus to the canvas.
        note_row = QtWidgets.QWidget()
        nlay = hbox(note_row, spacing=6)
        nlay.addWidget(label("Note:", fg=FG_DIM, font=("", 9, "bold")))
        self._note_refreshing = False
        self.note_entry = _NoteEdit(self._on_note_done)
        self.note_entry.setStyleSheet(
            "QLineEdit { background-color: #363636; color: white; border: none;"
            " padding: 2px; } QLineEdit:disabled { background-color: #404040; }")
        self.note_entry.setEnabled(False)
        self.note_entry.textEdited.connect(lambda _t: self._on_note_changed())
        nlay.addWidget(self.note_entry, 1)
        ilay.addWidget(note_row)

        # Buttons (optional: UIs with a full menu bar + toolbar omit them)
        self.hide_btn = None
        if self.SHOW_BOTTOM_BUTTONS:
            btn_frame = QtWidgets.QWidget()
            btn_frame.setFixedWidth(200)
            bl = vbox(btn_frame, spacing=2)
            bottom.layout().addWidget(btn_frame)
            self.build_feature_buttons(btn_frame, None)
            self.panel_button(btn_frame, "Clear Selection", self._clear_selection)
            bl.addSpacing(5)
            self.panel_button(btn_frame, "Fit to Window  (F)", self._fit_to_window)
            self.hide_btn = self.panel_button(btn_frame, "Hide Markers  (H)",
                                              self._toggle_hide_markers)
            bl.addStretch(1)

        # ---- ITEM LIST PANEL ----
        item_pane = panel(BG_PANEL, margins=(4, 4, 4, 4), spacing=2)
        item_pane.setMinimumWidth(140)
        paned.addWidget(item_pane)
        self.item_pane = item_pane
        self._build_item_list_panel(item_pane)

        paned.setStretchFactor(0, 0)
        paned.setStretchFactor(1, 1)
        paned.setStretchFactor(2, 0)
        self._initial_sizes_done = False
        self.after(0, self._apply_initial_pane_sizes)

    def _apply_initial_pane_sizes(self):
        """Give the left / item panels their configured widths once the window
        is laid out (a splitter re-proportions sizes set before it is shown)."""
        if self._initial_sizes_done:
            return
        if not self.root.isVisible():
            self.after(30, self._apply_initial_pane_sizes)
            return
        self._initial_sizes_done = True
        total = sum(self.paned.sizes()) or self.paned.width()
        iw = self.ITEM_PANEL_WIDTH
        self.paned.setSizes([220, max(200, total - 220 - iw), iw])

    # ------------------------------------------------------------------
    # Key binding helper (focus-aware, layout-independent letters)
    # ------------------------------------------------------------------

    def _is_text_focus(self):
        w = QtWidgets.QApplication.focusWidget()
        if isinstance(w, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox)):
            return not getattr(w, "isReadOnly", lambda: False)()
        if isinstance(w, (QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)):
            return not w.isReadOnly()
        if isinstance(w, QtWidgets.QComboBox) and w.isEditable():
            return True
        return False

    # Windows virtual-key codes for punctuation whose *keysym* changes under a
    # non-Latin layout (the physical key emits e.g. Cyrillic 'х' instead of
    # '['). The VK code is positional, so dispatching on it keeps the key
    # working on every layout.
    _PUNCT_VK = {
        "bracketleft": 0xDB,   # VK_OEM_4  '['
        "bracketright": 0xDD,  # VK_OEM_6  ']'
    }

    @staticmethod
    def _parse_sequence(sequence):
        """'<Control-Shift-Left>' -> (keysym, ctrl, shift, alt)."""
        body = sequence.strip("<>")
        ctrl = shift = alt = False
        while True:
            for pref in ("Control-", "Shift-", "Alt-", "Key-", "KeyPress-"):
                if body.startswith(pref) and len(body) > len(pref):
                    if pref == "Control-":
                        ctrl = True
                    elif pref == "Shift-":
                        shift = True
                    elif pref == "Alt-":
                        alt = True
                    body = body[len(pref):]
                    break
            else:
                break
        return body, ctrl, shift, alt

    @classmethod
    def _phys_keycode_of_sequence(cls, sequence):
        """Return (virtual-key code, ctrl) for a layout-dependent shortcut
        (``<f>`` / ``<Key-a>`` / ``<bracketleft>`` / ``<Control-c>`` ...), else
        ``(None, False)``. Digits and layout-stable named keys (``<Left>``,
        ``<space>``, ...) return ``(None, False)`` and use the Qt-key path."""
        if not (sequence.startswith("<") and sequence.endswith(">")):
            return None, False
        body, ctrl, _shift, alt = cls._parse_sequence(sequence)
        if alt:
            return None, False
        if len(body) == 1 and body.isascii() and body.isalpha():
            # The Windows virtual-key code for a letter equals its uppercase
            # ASCII code on every layout.
            return ord(body.upper()), ctrl
        return cls._PUNCT_VK.get(body), ctrl

    def bind_key(self, sequence, fn):
        """Bind a keyboard shortcut (tk-style sequence: ``<f>``, ``<F>``,
        ``<Key-1>``, ``<Shift-Left>``, ``<Control-c>``, ``<bracketleft>``,
        ``<Escape>`` …). `fn` receives the QKeyEvent. Ignored while a text-input
        widget has focus, so typing in the note entry doesn't trigger shortcuts.

        Letter and ``[`` / ``]`` shortcuts are dispatched by PHYSICAL key on
        Windows (virtual-key code) so they fire on the key's position regardless
        of the active input language (a Cyrillic 'ф' on the F key still means F);
        as before, Shift does not distinguish them there. ``Control-<letter>``
        uses its own physical map so Ctrl+C never falls through to plain C."""
        keycode, ctrl = self._phys_keycode_of_sequence(sequence)
        if keycode is not None and sys.platform == "win32":
            (self._phys_ctrl_keymap if ctrl else self._phys_keymap)[keycode] = fn
            return
        body, ctrl, shift, alt = self._parse_sequence(sequence)
        if len(body) == 1:
            ch = body
            if ch.isalpha():
                if ch.isupper():
                    shift = True
                key = ord(ch.upper())
            else:
                key = ord(ch)
        else:
            key = _KEYSYM.get(body)
            if key is None:
                raise ValueError(f"bind_key: unsupported key sequence {sequence!r}")
        self._keymap[(int(key), ctrl, shift, alt)] = fn

    def _dispatch_key(self, ev):
        """Dispatch one key press to the bound shortcut; True when consumed."""
        if self._is_text_focus():
            return False
        mods = ev.modifiers()
        ctrl = bool(mods & Qt.ControlModifier)
        shift = bool(mods & Qt.ShiftModifier)
        alt = bool(mods & Qt.AltModifier)
        if sys.platform == "win32" and not alt:
            vk = ev.nativeVirtualKey()
            if not vk:
                # Synthetic events (QTest) carry no native code; for Latin
                # letters / brackets the Qt key equals the virtual-key code.
                k = int(ev.key())
                vk = (k if Qt.Key_A <= k <= Qt.Key_Z else
                      {int(Qt.Key_BracketLeft): 0xDB,
                       int(Qt.Key_BracketRight): 0xDD}.get(k, 0))
            if ctrl:
                fn = self._phys_ctrl_keymap.get(vk)
                if fn is not None:
                    fn(ev)
                    return True
            else:
                fn = self._phys_keymap.get(vk)
                if fn is not None:
                    fn(ev)
                    return True
        key = int(ev.key())
        # Most specific binding first; a binding with fewer modifiers also
        # matches a press with extra ones (tk semantics: <Left> fires on
        # Shift+Left unless <Shift-Left> is bound) — except that Ctrl is never
        # dropped, so Ctrl+<key> doesn't trigger the plain <key> shortcut.
        for c in (ctrl,):
            for s in ((shift, False) if shift else (False,)):
                for a in ((alt, False) if alt else (False,)):
                    fn = self._keymap.get((key, c, s, a))
                    if fn is not None:
                        fn(ev)
                        return True
        return False

    # ------------------------------------------------------------------
    # Note entry (per-object user annotation)
    # ------------------------------------------------------------------

    def get_selected_note(self) -> "str | None":
        """Note text of the currently selected object ("" when none stored),
        or None when no single annotatable object is selected.
        Subclasses override."""
        return None

    def set_selected_note(self, text):
        """Store the note text on the selected object (empty text removes it).
        Subclasses override."""

    NOTE_COLUMN = None   # item-table column id for the note marker (e.g. "nt")

    def _refresh_note_entry(self):
        self._note_refreshing = True
        try:
            note = self.get_selected_note()
            if note is None:
                self.note_entry.setText("")
                self.note_entry.setEnabled(False)
            else:
                self.note_entry.setEnabled(True)
                if self.note_entry.text() != note:
                    self.note_entry.setText(note)
        finally:
            self._note_refreshing = False

    def _on_note_changed(self):
        """Live-save the note on every keystroke."""
        if self._note_refreshing:
            return
        if self.get_selected_note() is None:
            return
        self.set_selected_note(self.note_entry.text().strip())
        self._auto_save(self.images[self.current_idx]["stem"])
        self._update_note_marker()

    def _update_note_marker(self):
        """Refresh the selected row's note-marker cell in place (no full
        repopulate, so the user's column sort survives typing)."""
        col = self.NOTE_COLUMN
        if not col:
            return
        iid = self.selected_row_iid()
        if not iid or not self.item_tree.exists(iid):
            return
        marker = "✎" if self.get_selected_note() else ""
        self.item_tree.set_cell(iid, col, marker)
        row = self.item_list_data.get(iid)
        if row is not None:
            row["sort"][col] = 1 if marker else 0

    def _on_note_done(self, event=None):
        """Enter/Esc in the note entry: hand focus back to the canvas so
        keyboard shortcuts work again (the note is already saved live)."""
        self.canvas.focus_set()

    # ------------------------------------------------------------------
    # Left-panel helpers for subclasses
    # ------------------------------------------------------------------

    def add_legend(self, parent, entries):
        """Add a legend block to parent's layout: entries = [(symbol, color, label)]."""
        lay = parent.layout()
        lay.addWidget(label("Legend:", fg=FG_DIM, font=("", 8, "bold")))
        for symbol, color, text in entries:
            row = QtWidgets.QWidget()
            rl = hbox(row, spacing=4)
            rl.addWidget(label(symbol, fg=color, font=("", 11)))
            rl.addWidget(label(text, fg="#cccccc", font=("", 8)))
            rl.addStretch(1)
            lay.addWidget(row)

    def add_hints(self, parent, text):
        """Add a monospace key/mouse hints block to parent's layout."""
        parent.layout().addWidget(label(text, font=("Courier", 8)))

    # ------------------------------------------------------------------
    # Help popups (shared) — the marker legend and the mouse/key reference,
    # both NON-MODAL dialogs. A feature supplies the content via the
    # _LEGEND_ENTRIES / _SHORTCUTS_TEXT class attributes and wires the two
    # items in its extend_help_menu hook.
    # ------------------------------------------------------------------

    _LEGEND_ENTRIES = []     # [(symbol, color, label), …]
    _SHORTCUTS_TEXT = ""     # monospace mouse/keyboard reference

    def _show_popup(self, key, title, build_body):
        """Open (or re-focus) a single non-modal dialog per `key`, with a Close
        button. `build_body(win)` adds the window's content to win.layout()."""
        cache = getattr(self, "_popups", None)
        if cache is None:
            cache = self._popups = {}
        win = cache.get(key)
        if win is not None:
            try:
                if win.isVisible():
                    win.raise_()
                    win.activateWindow()
                    return
            except RuntimeError:
                pass
        win = QtWidgets.QDialog(self.root)
        win.setWindowTitle(title)
        win.setModal(False)
        win.setAttribute(Qt.WA_DeleteOnClose, True)
        vbox(win, margins=(12, 10, 12, 8), spacing=2)
        cache[key] = win
        build_body(win)
        btn = QtWidgets.QPushButton("Close")
        btn.clicked.connect(win.close)
        win.layout().addWidget(btn, 0, Qt.AlignHCenter)
        win.show()

    def _show_legend(self):
        """Marker-legend popup (non-modal), rendered from _LEGEND_ENTRIES."""
        self._show_popup("legend", "Marker legend",
                         lambda win: self.add_legend(win, self._LEGEND_ENTRIES))

    def _show_shortcuts(self):
        """Mouse/keyboard reference popup (non-modal), from _SHORTCUTS_TEXT."""
        self._show_popup(
            "shortcuts", "Mouse & keyboard shortcuts",
            lambda win: win.layout().addWidget(
                label(self._SHORTCUTS_TEXT, font=("Courier", 9))))

    # ------------------------------------------------------------------
    # Histogram + pipette (shared; live in the top-left panel, not the canvas)
    #
    # A feature can override two hooks:
    #   _display_rgb_array() -> HxWx3 uint8 of the displayed image (the pixels
    #       the histogram + pipette read). Default: the on-canvas pil_image.
    #   _histogram_pixels()  -> Nx3 uint8 subset to histogram (and the place to
    #       set self._clip_stats for the optional clip spikes). Default: every
    #       pixel of _display_rgb_array().
    #   _histogram_mono()    -> True for a MONOCHROME frame (e.g. negadoctor's
    #       black & white rolls): one grey LUMA curve instead of R/G/B, and the
    #       pipette reads one luma value. Default False.
    # ------------------------------------------------------------------

    HIST_BINS = 128
    HIST_PANEL_H = 78

    def _build_histogram_panel(self, parent):
        sec = QtWidgets.QWidget()
        lay = vbox(sec, spacing=2)
        parent.layout().addWidget(sec)
        self._hist_section = sec
        lay.addWidget(label("Histogram:", font=("", 9, "bold")))
        self.hist_canvas = OverlayCanvas(bg="#1c1c1c", height=self.HIST_PANEL_H)
        self.hist_canvas.setStyleSheet("border: 1px solid #666666;")
        self.hist_canvas.handlers["resize"] = lambda e: self._draw_histogram()
        lay.addWidget(self.hist_canvas)
        self.pipette_canvas = OverlayCanvas(bg="#1c1c1c", height=20)
        self.pipette_canvas.handlers["resize"] = lambda e: self._draw_pipette()
        lay.addWidget(self.pipette_canvas)
        self._set_pipette(None)

    def _display_rgb_array(self):
        """HxWx3 uint8 ndarray of the displayed image, cached by PIL identity.
        Default = the on-canvas pil_image; a feature whose canvas image is
        DECORATED (overlays/masks) overrides this to return the honest pixels."""
        pil = self.pil_image
        if pil is None:
            return None
        if self._disp_arr_id != id(pil):
            try:
                self._disp_arr = np.asarray(pil.convert("RGB"))
            except Exception:
                self._disp_arr = None
            self._disp_arr_id = id(pil)
        return self._disp_arr

    def _histogram_pixels(self):
        """Nx3 uint8 pixels to histogram. Default = all of _display_rgb_array()."""
        arr = self._display_rgb_array()
        return None if arr is None else arr.reshape(-1, 3)

    def _histogram_mono(self):
        """Hook: True when the displayed frame is monochrome (one luma curve +
        a luma pipette instead of R/G/B)."""
        return False

    # Rec.601 luma of the displayed (sRGB-encoded) pixels — the mono readouts
    _MONO_W = (0.299, 0.587, 0.114)

    def _refresh_histogram(self):
        """Recompute the per-channel histogram from _histogram_pixels() and
        redraw it (one luma curve when _histogram_mono()). Safe to call before the
        panel exists (it just skips drawing)."""
        self._hist_data = None
        px = self._histogram_pixels()
        if px is not None and len(px):
            hists = []
            chans = ([px[:, :3].astype(np.float64) @ np.asarray(self._MONO_W)]
                     if self._histogram_mono() else [px[:, c] for c in range(3)])
            for v in chans:
                h, _e = np.histogram(v, bins=self.HIST_BINS, range=(0, 255))
                hists.append(h.astype(np.float64))
            peak = max(float(h.max()) for h in hists)
            if peak > 0:
                self._hist_data = [h / peak for h in hists]
        self._draw_histogram()
        self._draw_pipette()        # keep the readout consistent with the image
        self._draw_histogram_extras()

    def _draw_histogram_extras(self):
        """Hook: feature-specific widgets in the left histogram section (drawn
        whenever the histogram refreshes — e.g. negadoctor's clip meter)."""
        pass

    def _draw_histogram(self):
        c = getattr(self, "hist_canvas", None)
        if c is None:
            return
        c.delete("all")
        w = max(c.width(), 1)
        h = max(c.height(), 1)
        data = self._hist_data if self.show_histogram else None
        if not data:
            c.create_text(w / 2, h / 2,
                          text=("—" if self.show_histogram else "(hidden)"),
                          fill="#666666", font=("Courier", 8))
            return
        colors = (("#d8d8d8",) if len(data) == 1
                  else ("#ff6666", "#66dd66", "#7799ff"))
        n = self.HIST_BINS
        for ch in range(len(data)):
            pts = []
            for i in range(n):
                px = 2 + (w - 4) * i / (n - 1)
                py = h - 2 - (h - 6) * min(data[ch][i], 1.0)
                pts.extend((px, py))
            c.create_line(*pts, fill=colors[ch], width=1)
        # Optional clip spikes (red = blown highlights at the right edge, blue =
        # crushed shadows at the left) when a feature supplies _clip_stats +
        # CLIP_METER_FULL_PCT.
        stats = getattr(self, "_clip_stats", None)
        full = getattr(self, "CLIP_METER_FULL_PCT", None)
        if stats and full:
            track = h - 6
            for pct, color, ex in ((stats.get("hi", 0), "#ff3030", w - 2),
                                   (stats.get("lo", 0), "#4080ff", 2)):
                if pct and pct > 0:
                    bh = track * min(1.0, pct / full)
                    c.create_line(ex, h - 2, ex, h - 2 - bh, fill=color, width=3)

    def _toggle_histogram(self):
        self.show_histogram = not self.show_histogram
        self._draw_histogram()
        if hasattr(self, "_update_hist_btn"):
            self._update_hist_btn()

    # --- pipette (per-pixel RGB readout of the displayed image) ---

    def _on_canvas_motion(self, event):
        self._pointer_xy = (event.x, event.y)
        self._draw_pipette(event.x, event.y)

    def _on_canvas_leave(self, event):
        self._pointer_xy = None
        self._set_pipette(None)

    def _draw_pipette(self, cx=None, cy=None):
        """Update the pipette readout for the pointer position (or the last one)."""
        if getattr(self, "pipette_canvas", None) is None:
            return
        if cx is None:
            if self._pointer_xy is None:
                self._set_pipette(None)
                return
            cx, cy = self._pointer_xy
        if self.pil_image is None:
            self._set_pipette(None)
            return
        arr = self._display_rgb_array()
        if arr is None:
            self._set_pipette(None)
            return
        ix, iy = canvas_to_image(cx, cy, self.offset_x, self.offset_y, self.zoom)
        ix, iy = int(math.floor(ix)), int(math.floor(iy))
        ih, iw = arr.shape[:2]
        if 0 <= ix < iw and 0 <= iy < ih:
            self._set_pipette(tuple(int(v) for v in arr[iy, ix][:3]))
        else:
            self._set_pipette(None)

    def _set_pipette(self, rgb):
        """Draw the RGB readout (coloured R/G/B columns) into the pipette canvas."""
        c = getattr(self, "pipette_canvas", None)
        if c is None:
            return
        c.delete("all")
        w = max(c.width(), 1)
        h = max(c.height(), 1)
        if rgb is None:
            c.create_text(6, h / 2, anchor="w", text="pixel  —", fill="#888888",
                          font=("Courier", 8))
            return
        if self._histogram_mono():
            lum = int(round(sum(wt * v for wt, v in zip(self._MONO_W, rgb))))
            c.create_text(6, h / 2, anchor="w", text=f"L {lum:>3}", fill="#d8d8d8",
                          font=("Courier", 8, "bold"))
            return
        r, g, b = rgb
        seg = (w - 8) / 3.0
        for i, (lab, val, color) in enumerate((("R", r, "#ff6666"),
                                               ("G", g, "#66dd66"),
                                               ("B", b, "#7799ff"))):
            c.create_text(6 + i * seg, h / 2, anchor="w", text=f"{lab} {val:>3}",
                          fill=color, font=("Courier", 8, "bold"))

    # ------------------------------------------------------------------
    # Info text helper
    # ------------------------------------------------------------------

    def _set_info_text(self, text):
        self.info_text.setPlainText(text)

    def _get_info_text(self):
        return self.info_text.toPlainText()

    # ------------------------------------------------------------------
    # Image loading
    # ------------------------------------------------------------------

    def _load_display_pil(self, img_dict) -> Image.Image:
        """Full-resolution PIL image for the main canvas.

        Default: open the on-disk ``image_path``. Subclasses that render
        their display live (no baked file) override this."""
        return Image.open(img_dict["image_path"])

    def _load_thumb_pil(self, img_dict) -> Image.Image:
        """PIL image for the sidebar thumbnail (resized by the caller).

        Runs on a BACKGROUND thread, so an override must not touch state the
        main thread mutates. Default: open the on-disk ``image_path``."""
        return Image.open(img_dict["image_path"])

    # --- the displayed view of an image (hooks; identity by default) ---
    # A feature that shows a frame TURNED (negadoctor: the frame's orientation)
    # keeps self.pil_image and all its own coordinates in the image's frame; the
    # canvas bitmap, zoom/pan, fit, the base's rubber band and the thumbnails
    # work in the VIEW frame these hooks describe.

    def view_size(self, img_dict):
        """(width, height) of the image as displayed."""
        return img_dict["width"], img_dict["height"]

    def view_image(self, pil):
        """self.pil_image as displayed (the current image). Called per redraw;
        _view_pil caches the result per bitmap."""
        return pil

    def present_thumb(self, i, pil):
        """Thumbnail of image `i` as displayed (the strip keeps the source in
        lb_thumb_src, so refresh_thumb_views() can re-present it)."""
        return pil

    def _view_pil(self):
        pil = self.pil_image
        key = self._view_key()
        cache = getattr(self, "_view_cache", None)
        if cache is not None and cache[0] is pil and cache[1] == key:
            return cache[2]
        out = self.view_image(pil)
        self._view_cache = (pil, key, out)
        return out

    def _view_key(self):
        """What view_image depends on besides the bitmap (cache key)."""
        return None

    def refresh_thumb_views(self, indices=None):
        """Re-present the stored thumbnails (e.g. after a turn)."""
        src = getattr(self, "lb_thumb_src", {})
        for i in (range(len(self.lb_rows)) if indices is None else indices):
            if src.get(i) is not None:
                self._set_thumb(i, src[i])

    def _load_image_by_idx(self, idx):
        self.current_idx = idx
        img_dict = self.images[idx]

        try:
            self.pil_image = self._load_display_pil(img_dict)
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self.root, "Error",
                f"Cannot load image for {img_dict.get('stem', '?')}:\n{e}")
            return

        # Fit-to-window zoom
        cw = self.canvas.width()
        ch = self.canvas.height()
        iw, ih = self.view_size(img_dict)
        if iw > 0 and ih > 0 and cw > 1 and ch > 1:
            self.fit_zoom = min(cw / iw, ch / ih)
        else:
            self.fit_zoom = 0.2
        self.zoom = self.fit_zoom
        self.offset_x = (cw - iw * self.zoom) / 2
        self.offset_y = (ch - ih * self.zoom) / 2
        self.at_fit_zoom = True

        # Reset feature selection/tool state
        self.reset_for_new_image()
        self._set_info_text(self.default_info_text())

        # Update status
        self.status_label.setText(self.image_status_text(img_dict))

        self._redraw()
        self.update_counts()
        self._populate_items_list()
        self._refresh_note_entry()
        self._refresh_histogram()

        # Highlight selected row and scroll to it
        self._highlight_lb_row(idx)

        # Different frames have different aspect ratios; reclaim pillarbox width.
        if self.REFLOW_TO_IMAGE:
            self.after(60, self._reflow_panes)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _redraw(self):
        self.canvas.delete("all")
        if self.pil_image is None:
            return

        img_dict = self.images[self.current_idx]
        iw, iw_h = self.view_size(img_dict)
        cw = self.canvas.width()
        ch = self.canvas.height()

        # Draw visible crop of image
        vis_x1 = max(0, int(-self.offset_x / self.zoom))
        vis_y1 = max(0, int(-self.offset_y / self.zoom))
        vis_x2 = min(iw, int((cw - self.offset_x) / self.zoom) + 1)
        vis_y2 = min(iw_h, int((ch - self.offset_y) / self.zoom) + 1)

        if vis_x2 > vis_x1 and vis_y2 > vis_y1:
            # Render at the screen's PHYSICAL resolution (devicePixelRatio) so
            # the bitmap is crisp on a hi-DPI display; Qt draws it at logical size.
            dpr = self.canvas.devicePixelRatioF() or 1.0
            z = self.zoom * dpr
            resample = Image.LANCZOS if z >= 0.2 else Image.NEAREST
            crop = self._view_pil().crop((vis_x1, vis_y1, vis_x2, vis_y2))
            dw = max(1, int((vis_x2 - vis_x1) * z))
            dh = max(1, int((vis_y2 - vis_y1) * z))
            resized = crop.resize((dw, dh), resample)
            resized = self._color_manage(resized)
            qimg = pil_to_qimage(resized)
            qimg.setDevicePixelRatio(dpr)
            self.photo_image = qimg
            draw_x = self.offset_x + vis_x1 * self.zoom
            draw_y = self.offset_y + vis_y1 * self.zoom
            self.canvas.create_image(draw_x, draw_y, anchor="nw",
                                     image=self.photo_image, tags="bg")

        self._redraw_markers()

    def _color_manage(self, pil):
        """sRGB preview bitmap -> monitor profile (matches darktable's
        color-managed view). No-op when color management is off or unavailable.
        The transform is built once and cached (None caches the unavailable
        case so detection runs at most once)."""
        if not getattr(self, "color_manage", True):
            return pil
        if not hasattr(self, "_cms_xform"):
            self._cms_xform = build_srgb_to_display_transform()
        if self._cms_xform is None:
            return pil
        try:
            from PIL import ImageCms
            return ImageCms.applyTransform(pil.convert("RGB"), self._cms_xform)
        except Exception:
            return pil

    def color_management_available(self):
        """True when a monitor ICC transform is in effect (drives the toggle UI)."""
        if not hasattr(self, "_cms_xform"):
            self._cms_xform = build_srgb_to_display_transform()
        return self._cms_xform is not None

    def _toggle_color_manage(self):
        """P: toggle sRGB->monitor-profile display color management. ON matches
        darktable's color-managed view; OFF shows raw sRGB bytes (over-saturated
        on a wide-gamut panel). No effect if no monitor profile was detected."""
        if not self.color_management_available():
            # A menu click already flipped the var — snap it back to reality.
            if hasattr(self, "_mv_color_manage"):
                self._mv_color_manage.set(self.color_manage)
            QtWidgets.QMessageBox.information(
                self.root, "Display color management",
                "No monitor ICC profile detected — display is already raw sRGB.\n"
                "Set NEGA_DISPLAY_ICC=<path> to force one.")
            return
        self.color_manage = not self.color_manage
        if hasattr(self, "_mv_color_manage"):
            self._mv_color_manage.set(self.color_manage)
        self._redraw()

    def _redraw_markers(self):
        self.canvas.delete(*self.overlay_tags(), "rubberband")
        if self.pil_image is None or self.hide_markers:
            return
        self.draw_overlays()

    # ------------------------------------------------------------------
    # Mouse events / zoom / pan
    # ------------------------------------------------------------------

    def _zoom_step(self, factor):
        """Zoom in or out by factor, centered on the canvas centre."""
        new_zoom = max(0.05, min(20.0, self.zoom * factor))
        cw = self.canvas.width()
        ch = self.canvas.height()
        mx, my = cw / 2, ch / 2
        self.offset_x = mx - (mx - self.offset_x) * (new_zoom / self.zoom)
        self.offset_y = my - (my - self.offset_y) * (new_zoom / self.zoom)
        self.zoom = new_zoom
        self.at_fit_zoom = False
        self._redraw()

    def _pan_by(self, dx, dy):
        """Shift the image by dx/dy canvas pixels."""
        self.offset_x += dx
        self.offset_y += dy
        self.at_fit_zoom = False
        self._redraw()

    def _on_mousewheel(self, event):
        if self.on_scroll_override(event):
            return

        # Normal zoom centered on mouse position
        factor = 1.15 if event.delta > 0 else (1 / 1.15)
        new_zoom = max(0.05, min(20.0, self.zoom * factor))

        mx, my = event.x, event.y
        self.offset_x = mx - (mx - self.offset_x) * (new_zoom / self.zoom)
        self.offset_y = my - (my - self.offset_y) * (new_zoom / self.zoom)
        self.zoom = new_zoom
        self.at_fit_zoom = False
        self._redraw()

    def _on_pan_start(self, event):
        self.pan_start = (event.x, event.y)
        self.pan_offset_at_start = (self.offset_x, self.offset_y)

    def _on_pan_move(self, event):
        if self.pan_start is None:
            return
        dx = event.x - self.pan_start[0]
        dy = event.y - self.pan_start[1]
        self.offset_x = self.pan_offset_at_start[0] + dx
        self.offset_y = self.pan_offset_at_start[1] + dy
        self.at_fit_zoom = False
        self._redraw()

    def _on_pan_end(self, event):
        self.pan_start = None
        self.pan_offset_at_start = None

    def _on_left_press(self, event):
        # Reclaim keyboard focus from the note entry so shortcuts work again
        self.canvas.focus_set()
        if self.handle_press_override(event):
            return
        self.drag_start = (event.x, event.y)
        self.is_dragging = False
        self.ctrl_drag_mode = bool(event.ctrl)

    def _on_left_drag(self, event):
        if self.drag_start is None:
            return

        if self.handle_drag_override(event):
            return

        dx = event.x - self.drag_start[0]
        dy = event.y - self.drag_start[1]
        if not self.is_dragging and (abs(dx) > 5 or abs(dy) > 5):
            self.is_dragging = True

        if self.is_dragging:
            self.canvas.delete("rubberband")
            x0, y0 = self.drag_start
            color = "#4488ff" if self.ctrl_drag_mode else "white"
            self.canvas.create_rectangle(x0, y0, event.x, event.y,
                                         outline=color, width=2, dash=(4, 2),
                                         tags="rubberband")

    def _on_left_release(self, event):
        if self.handle_release_override(event):
            return

        if self.drag_start is None:
            return

        if self.ctrl_drag_mode:
            self.canvas.delete("rubberband")
            if self.is_dragging:
                self._zoom_to_rect(self.drag_start, (event.x, event.y))
            else:
                self.on_ctrl_click(event.x, event.y)
            self.drag_start = None
            self.is_dragging = False
            self.ctrl_drag_mode = False
            return

        shift_held = bool(event.shift)

        if self.is_dragging:
            # Rubber-band select
            x0, y0 = self.drag_start
            x1, y1 = event.x, event.y
            rx1, rx2 = min(x0, x1), max(x0, x1)
            ry1, ry2 = min(y0, y1), max(y0, y1)
            # Convert to image coords
            ix1, iy1 = canvas_to_image(rx1, ry1, self.offset_x, self.offset_y, self.zoom)
            ix2, iy2 = canvas_to_image(rx2, ry2, self.offset_x, self.offset_y, self.zoom)
            self.canvas.delete("rubberband")
            self.on_rubber_band(ix1, iy1, ix2, iy2, shift_held)
        else:
            if shift_held:
                self.on_shift_click(event.x, event.y)
            else:
                self.on_click(event.x, event.y)

        self.drag_start = None
        self.is_dragging = False

    def _zoom_to_rect(self, start, end):
        """Zoom and pan so the rubber-band rectangle fills the canvas."""
        x0, y0 = start
        x1, y1 = end
        rx1, rx2 = min(x0, x1), max(x0, x1)
        ry1, ry2 = min(y0, y1), max(y0, y1)
        if rx2 - rx1 < 5 or ry2 - ry1 < 5:
            return
        # Convert rubber-band corners to image coordinates
        ix1, iy1 = canvas_to_image(rx1, ry1, self.offset_x, self.offset_y, self.zoom)
        ix2, iy2 = canvas_to_image(rx2, ry2, self.offset_x, self.offset_y, self.zoom)
        rect_w = ix2 - ix1
        rect_h = iy2 - iy1
        if rect_w <= 0 or rect_h <= 0:
            return
        cw = self.canvas.width()
        ch = self.canvas.height()
        new_zoom = max(0.05, min(20.0, min(cw / rect_w, ch / rect_h)))
        cx_img = (ix1 + ix2) / 2
        cy_img = (iy1 + iy2) / 2
        self.offset_x = cw / 2 - cx_img * new_zoom
        self.offset_y = ch / 2 - cy_img * new_zoom
        self.zoom = new_zoom
        self.at_fit_zoom = False
        self._redraw()

    def _toggle_hide_markers(self):
        """Toggle visibility of all markers (H key)."""
        self.hide_markers = not self.hide_markers
        if self.hide_btn is not None:
            self.hide_btn.setText("Show Markers  (H)" if self.hide_markers
                                  else "Hide Markers  (H)")
        if hasattr(self, "_mv_markers"):     # checked = markers visible
            self._mv_markers.set(not self.hide_markers)
        self._redraw_markers()

    def _fit_to_window(self):
        """Zoom image to fit the canvas, centered."""
        if self.pil_image is None:
            return
        img_dict = self.images[self.current_idx]
        iw, ih = self.view_size(img_dict)
        cw = self.canvas.width()
        ch = self.canvas.height()
        if iw > 0 and ih > 0 and cw > 1 and ch > 1:
            self.fit_zoom = min(cw / iw, ch / ih)
        self.zoom = self.fit_zoom
        self.offset_x = (cw - iw * self.zoom) / 2
        self.offset_y = (ch - ih * self.zoom) / 2
        self.at_fit_zoom = True
        self._redraw()

    def _on_canvas_configure(self, event):
        """Canvas resized: re-fit image if we were at fit zoom."""
        if getattr(self, "_analyzing", False):
            # While a progress overlay is up the canvas may have no image; keep
            # the overlay centered on resize (the re-fit path needs an image).
            self._draw_analyzing_overlay()
            return
        if self.at_fit_zoom and self.pil_image is not None:
            # Debounce: let the resize settle before measuring
            self.after_cancel(self._fit_after_id)
            self._fit_after_id = self.after(50, self._fit_to_window)

    # ------------------------------------------------------------------
    # Canvas progress overlay (SHARED — used while a subclass runs a slow
    # analysis: a centered message + a progress bar drawn ON the canvas, so it
    # stays visible at any window size and re-centers on resize. The bar EASES
    # toward the real target + gently trickles, so staged/bursty real updates
    # read as smooth motion.)
    # ------------------------------------------------------------------

    def _show_canvas_message(self, text):
        """Start the centered analyzing overlay (label + animated progress bar)."""
        self._analyzing = True
        self._analyzing_text = text
        self._analyzing_pct = 0.0       # displayed (animated)
        self._prog_target = 0.0         # latest REAL progress
        self._draw_analyzing_overlay()
        self._start_progress_anim()

    def _set_analyzing_pct(self, pct):
        # record the real target; the animator eases the displayed value to it
        self._prog_target = max(getattr(self, "_prog_target", 0.0),
                                max(0.0, min(100.0, pct)))

    def _start_progress_anim(self):
        if getattr(self, "_prog_anim_job", None) is None:
            self._prog_anim_job = self.after(60, self._animate_progress)

    def _animate_progress(self):
        self._prog_anim_job = None
        if not getattr(self, "_analyzing", False):
            return
        disp, tgt = self._analyzing_pct, self._prog_target
        # ease up toward the real target (a jump becomes a ~0.5s glide); never back
        disp = max(disp, disp + (tgt - disp) * 0.25)
        # once caught up, trickle slowly so a long opaque stage never looks frozen
        # — but stay within a small margin of real progress (and < 99)
        cap = min(99.0, tgt + 12.0)
        if disp < cap:
            disp = min(cap, disp + (cap - disp) * 0.04)
        self._analyzing_pct = disp
        self._draw_analyzing_overlay()
        self._prog_anim_job = self.after(60, self._animate_progress)

    def _clear_canvas_message(self):
        self._analyzing = False
        if getattr(self, "_prog_anim_job", None) is not None:
            self.after_cancel(self._prog_anim_job)
            self._prog_anim_job = None
        self.canvas.delete("analyzing_msg")

    def _draw_analyzing_overlay(self):
        """(Re)draw the centered analyzing label + progress bar on the canvas."""
        c = self.canvas
        c.delete("analyzing_msg")
        if not getattr(self, "_analyzing", False):
            return
        cw, ch = max(c.width(), 1), max(c.height(), 1)
        cx, cy = cw / 2, ch / 2
        pct = getattr(self, "_analyzing_pct", 0.0)
        # dim whatever is behind (a frame during a preset/detect switch) so the
        # label + bar stay readable. First item -> behind the rest.
        c.create_rectangle(0, 0, cw, ch, fill="#000000", stipple="gray50",
                           outline="", tags="analyzing_msg")
        c.create_text(cx, cy - 24,
                      text=getattr(self, "_analyzing_text", "Working…"),
                      fill="#ffffff", font=("", 14), justify="center",
                      tags="analyzing_msg")
        bar_w = min(cw * 0.6, 420)
        bar_h = 22
        x0, y0 = cx - bar_w / 2, cy + 8
        c.create_rectangle(x0, y0, x0 + bar_w, y0 + bar_h, fill="#333333",
                           outline="#555555", tags="analyzing_msg")
        if pct > 0:
            c.create_rectangle(x0, y0, x0 + bar_w * pct / 100.0, y0 + bar_h,
                               fill="#4a90d9", outline="", tags="analyzing_msg")
        c.create_text(cx, y0 + bar_h / 2, text=f"{pct:.0f}%", fill="#ffffff",
                      font=("", 10, "bold"), tags="analyzing_msg")

    def _on_root_resize(self):
        """Window resized/maximized: debounce, then reflow panes + re-fit."""
        if not self.REFLOW_TO_IMAGE or not getattr(self, "alive", False):
            return
        if not hasattr(self, "paned"):
            return
        self.after_cancel(self._reflow_after_id)
        self._reflow_after_id = self.after(120, self._reflow_panes)

    def _reflow_panes(self):
        """Hand the right panel the horizontal space the image can't use.

        The image is fit to the canvas HEIGHT, so a frame whose aspect is
        taller than the center pane would otherwise sit in a too-wide canvas
        with pillarbox bars on its sides. Instead shrink the center pane to the
        width the image actually needs and give the slack to the item / colour-
        wheel panel. Only acts at fit zoom."""
        self._reflow_after_id = None
        if not (self.REFLOW_TO_IMAGE and self.at_fit_zoom
                and self.pil_image is not None):
            return
        img = self.images[self.current_idx]
        iw, ih = self.view_size(img)
        if iw <= 0 or ih <= 0:
            return
        sizes = self.paned.sizes()
        if len(sizes) != 3:
            return
        total = sum(sizes)
        ch = self.canvas.height()
        left_w = sizes[0]
        if total <= 1 or ch <= 1:
            return
        item_min = self.ITEM_PANEL_WIDTH
        item_max = max(item_min, int(total * self.REFLOW_ITEM_MAX_FRAC))
        avail = total - left_w
        if avail <= item_min:
            return
        # width the image occupies fit to the available height (+ a little pad)
        fit_w = iw * (ch / ih) + 16
        item_w = avail - fit_w
        item_w = int(max(item_min, min(item_max, item_w)))
        if abs(item_w - sizes[2]) < 8:
            return                       # already about right; avoid churn
        self.paned.setSizes([left_w, avail - item_w, item_w])
        # the center pane changed size -> canvas resize re-fits the image

    def _center_canvas_on(self, ix, iy):
        """Pan canvas so image coordinates (ix, iy) appear at the canvas center."""
        cw = self.canvas.width()
        ch = self.canvas.height()
        self.offset_x = cw / 2 - ix * self.zoom
        self.offset_y = ch / 2 - iy * self.zoom
        self.at_fit_zoom = False
        self._redraw()

    def _clear_selection(self):
        self.reset_selection()
        self._set_info_text(self.default_info_text())
        self._refresh_note_entry()
        self._redraw_markers()

    # ------------------------------------------------------------------
    # Thumbnail list
    # ------------------------------------------------------------------

    def _populate_thumb_list(self):
        for i, img_dict in enumerate(self.images):
            self._make_thumb_row(i, img_dict)
        self.load_thumbnails_batched()

    def _make_thumb_row(self, i, img_dict):
        """Add the thumbnail-strip row for image index i (placeholder thumb;
        the bitmap is filled in later by the batch loader or _stream_thumb)."""
        item = QtWidgets.QListWidgetItem(self.thumb_row_text(img_dict))
        mark = self.thumb_row_mark(img_dict)
        if mark:
            item.setData(THUMB_MARK_ROLE, mark)
        self.lb_list.addItem(item)
        self.lb_rows.append(item)
        self.lb_photos.append(None)   # placeholder; filled in lazily

    # ------------------------------------------------------------------
    # Progressive population (ALLOW_EMPTY_SESSION subclasses)
    # ------------------------------------------------------------------

    def reset_images(self):
        """Tear the loaded image set + its thumbnail rows + annotation state down
        so the session can be repopulated from scratch via add_image() — used by
        the calibration-review roll switcher to load a different roll WITHOUT
        closing the window. Bumps _img_generation so any in-flight thumbnail
        render for the old set is discarded when it lands."""
        self._img_generation += 1
        self.lb_list.clear()
        self.lb_rows = []
        self.lb_photos = []
        self.lb_thumb_src = {}
        self.images = []
        self.data["images"] = self.images
        self.annotations = {}
        self.item_list_data = {}
        self.current_idx = 0

    def load_thumbnails_batched(self):
        """(Re)render the current images' thumbnails on a SINGLE background thread
        (sequential). Use after a BULK repopulation: spawning one decode thread
        per frame would launch dozens of concurrent full-res decodes that
        saturate every core and freeze the main-thread render for seconds."""
        if not self.lb_rows:
            return
        gen = self._img_generation
        imgs = list(self.images)
        bridge = self._thumb_bridge

        def work():
            for i, img_dict in enumerate(imgs):
                bridge.thumb.emit(gen, i, self._render_thumb(img_dict))
        self._thumb_thread = threading.Thread(target=work, daemon=True)
        self._thumb_thread.start()

    def _render_thumb(self, img_dict):
        """Background: open + resize one thumbnail (PIL) or None."""
        try:
            pil = self._load_thumb_pil(img_dict)
            pil.thumbnail(self.THUMB_SIZE, Image.LANCZOS)
            return pil
        except Exception:
            return None

    def add_image(self, img_dict, render_thumb=True):
        """Append ONE image after construction: register its annotation state,
        build its thumbnail-strip row, and (optionally) render its thumbnail in
        the background. Returns the new image's index."""
        self.images.append(img_dict)
        if img_dict["stem"] not in self.annotations:
            self.annotations[img_dict["stem"]] = self.new_annotation_state(img_dict)
            self._load_existing_annotations_for(img_dict)
        i = len(self.images) - 1
        self._make_thumb_row(i, img_dict)
        if render_thumb:
            self._stream_thumb(i, img_dict)
        return i

    def _set_thumb(self, i, pil):
        """Main thread: put a rendered PIL thumbnail on row i (as displayed:
        present_thumb; the source is kept in lb_thumb_src)."""
        if pil is None or i >= len(self.lb_rows):
            return
        self.lb_thumb_src[i] = pil
        pm = pil_to_qpixmap(self._color_manage(self.present_thumb(i, pil)))
        self.lb_photos[i] = pm
        self.lb_rows[i].setData(THUMB_ROLE, pm)

    def _apply_stream_thumb(self, i, pil):
        """Apply an ALREADY-rendered thumbnail PIL to row i (main thread). Lets a
        subclass that rendered the bitmap itself skip the background re-decode."""
        if i >= len(self.lb_rows):
            return
        pil = pil.copy()
        pil.thumbnail(self.THUMB_SIZE, Image.LANCZOS)
        self._set_thumb(i, pil)

    def _stream_thumb(self, i, img_dict):
        """Render one thumbnail off-thread and apply it on the main thread."""
        gen = self._img_generation
        bridge = self._thumb_bridge
        threading.Thread(
            target=lambda: bridge.thumb.emit(gen, i, self._render_thumb(img_dict)),
            daemon=True).start()

    def _on_thumb_ready(self, gen, i, pil):
        if not self.alive or gen != self._img_generation:
            return                        # thumb for a torn-down image set
        self._set_thumb(i, pil)

    def _on_leave_image(self, idx):
        """Hook: called with the index of the image being navigated AWAY from,
        after its annotations are saved and before the next image loads."""

    def _nav_image(self, delta):
        """Go to next (+1) or previous (-1) image."""
        new_idx = self.current_idx + delta
        if new_idx < 0 or new_idx >= len(self.images):
            return
        leaving = self.current_idx
        stem = self.images[leaving]["stem"]
        self._auto_save(stem)
        self._on_leave_image(leaving)
        self._load_image_by_idx(new_idx)

    def _on_thumb_row_click(self, idx):
        if idx < 0 or idx >= len(self.images):
            return
        if idx == self.current_idx and self.pil_image is not None:
            return
        leaving = self.current_idx
        stem = self.images[leaving]["stem"]
        self._auto_save(stem)
        self._on_leave_image(leaving)
        self._load_image_by_idx(idx)

    def _highlight_lb_row(self, idx):
        if 0 <= idx < len(self.lb_rows):
            self.lb_list.blockSignals(True)
            self.lb_list.setCurrentRow(idx)
            self.lb_list.blockSignals(False)
            self.lb_list.scrollToItem(self.lb_rows[idx],
                                      QtWidgets.QAbstractItemView.PositionAtCenter)

    # ------------------------------------------------------------------
    # Item list panel  (sortable table)
    # ------------------------------------------------------------------

    def _build_item_list_panel(self, parent):
        """Build the right-side item table panel."""
        # Optional vertical split: item table on top, feature footer below a
        # draggable splitter. The footer takes the remaining space, so the
        # feature footer (e.g. the color wheels) expands rather than leaving a
        # big empty gap under a short table.
        if self.HAS_ITEM_PANEL_FOOTER:
            vpaned = QtWidgets.QSplitter(Qt.Vertical)
            vpaned.setHandleWidth(6)
            vpaned.setChildrenCollapsible(False)
            parent.layout().addWidget(vpaned, 1)
            table_host = panel(BG_PANEL, spacing=2)
            table_host.setMinimumHeight(90)
            footer_host = panel(BG_PANEL, spacing=2)
            footer_host.setMinimumHeight(self.ITEM_FOOTER_MIN_H)
            vpaned.addWidget(table_host)
            vpaned.addWidget(footer_host)
            vpaned.setStretchFactor(0, 0)
            vpaned.setStretchFactor(1, 1)
            self.item_vpaned = vpaned
            table_parent = table_host
        else:
            table_parent = parent
            footer_host = None
        self.item_table_parent = table_parent
        self.item_footer_host = footer_host
        tlay = table_parent.layout()

        # Optional feature section ABOVE the item table (no-op by default).
        self.build_item_panel_top(table_parent)

        tlay.addWidget(label(self.ITEM_PANEL_TITLE, font=("", 10, "bold")))
        self.item_list_header = label("", fg=FG_DIM, font=("", 9))
        tlay.addWidget(self.item_list_header)

        self.item_tree = ItemTable(
            self.ITEM_COLS, self.ITEM_HEADERS,
            {c: self.ITEM_WIDTHS.get(c, 60) for c in self.ITEM_COLS},
            self.ITEM_ANCHORS, self.ITEM_STRETCH)
        self.configure_item_tags(self.item_tree)
        tlay.addWidget(self.item_tree, 1)
        self.item_tree.itemSelectionChanged.connect(self._on_item_tree_select)

        self.center_btn = QtWidgets.QPushButton(self.CENTER_BUTTON_TEXT)
        self.center_btn.setStyleSheet(
            "QPushButton { background-color: #585858; color: white; border: none;"
            " padding: 3px 6px; } QPushButton:disabled { color: #808080; }")
        self.center_btn.setEnabled(False)
        self.center_btn.clicked.connect(lambda: self._center_on_selected_item())
        tlay.addWidget(self.center_btn)

        if footer_host is not None:
            self.build_item_panel_footer(footer_host)

    def _populate_items_list(self):
        """Rebuild the item table for the current image. A rebuild of the SAME
        image keeps the table's scroll position: an edit re-populates the table,
        and the row being edited (e.g. an expanded slider row near the end) must
        not jump out of view. A different image starts at the top."""
        tree = self.item_tree
        same = getattr(self, "_items_list_idx", None) == self.current_idx
        keep = tree.verticalScrollBar().value() if same else 0
        # the row selected before a same-image rebuild: re-selecting it next
        # (_sync_item_list_selection) must not scroll it back into view
        self._rebuilt_selected = self.selected_row_iid() if same else None
        self._items_list_idx = self.current_idx
        self._syncing_selection = True
        try:
            tree.clear_rows()
            self.item_list_data = {}
            self.item_list_header.setText(self.item_panel_header_text())
            n_rows = 0
            for row in self.item_rows():
                item = tree.add_row(row["iid"], row["values"], row["tag"])
                item.sort_keys = row.get("sort", {})
                self.item_list_data[row["iid"]] = row
                n_rows += 1
        finally:
            self._syncing_selection = False
        self.on_item_rows_rebuilt()
        # Keep the table just tall enough for its rows when a feature footer
        # shares the panel, so the footer claims the remaining vertical space.
        if self.HAS_ITEM_PANEL_FOOTER and n_rows:
            self._fit_item_table_height(n_rows)
        tree.restore_scroll(keep)

    def on_item_rows_rebuilt(self):
        """Hook: the item table's rows were just rebuilt (before the table is
        re-fitted and its scroll position restored) — e.g. re-open an inline
        editor row (ItemTable.open_row_gap) on the rebuilt row."""

    def _refit_item_table(self):
        """Re-fit the table / footer split now (e.g. the footer's content was
        shown or hidden) without rebuilding the rows."""
        n = self.item_tree.topLevelItemCount()
        if self.HAS_ITEM_PANEL_FOOTER and n:
            self._fit_item_table_height(n)

    def _sort_column(self, col):
        """Sort the item table by column id `col` (as a header click would:
        first click descending, then toggles)."""
        if col in self.ITEM_COLS:
            self.item_tree._on_header_clicked(self.ITEM_COLS.index(col))

    def _fit_item_table_height(self, n_rows):
        vp = getattr(self, "item_vpaned", None)
        if vp is None:
            return
        rh = self.item_tree.sizeHintForRow(0) if n_rows else 18
        want = (self.item_tree.header().height() + rh * n_rows + 8
                + self.item_tree_extra_height())
        sizes = vp.sizes()
        total = sum(sizes)
        if total <= 0:
            return
        foot = self.item_footer_height()
        host = getattr(self, "item_footer_host", None)
        if foot is None:
            # the footer takes everything the table leaves (and window growth)
            if host is not None:
                host.setMinimumHeight(self.ITEM_FOOTER_MIN_H)
            vp.setStretchFactor(0, 0)
            vp.setStretchFactor(1, 1)
            top = max(90, min(total - self.ITEM_FOOTER_MIN_H, want))
        else:
            # a footer with little to show: the TABLE takes the rest (and window
            # growth), so its rows don't scroll beside an empty footer
            foot = max(1, int(foot))
            if host is not None:
                host.setMinimumHeight(foot)
            vp.setStretchFactor(0, 1)
            vp.setStretchFactor(1, 0)
            top = max(90, total - foot)
        vp.setSizes([top, total - top])

    ITEM_FOOTER_MIN_H = 160     # the footer pane's minimum height (px)

    def item_footer_height(self):
        """Hook: the height (px) the item-panel footer needs when it has little
        to show (its content hidden) — the table then gets all the rest. None
        (default) = the footer takes whatever the table leaves."""
        return None

    def item_tree_extra_height(self):
        """Pixels the table pane needs ABOVE/BELOW the tree (labels, button)."""
        return (self.item_list_header.sizeHint().height()
                + self.center_btn.sizeHint().height() + 30)

    def _on_item_tree_select(self):
        """Table row selected: sync canvas selection."""
        if self._syncing_selection:
            return
        iid = self.item_tree.selected_iid()
        if iid is None:
            return
        row = self.item_list_data.get(iid)
        if row is None:
            return
        # If the row's item is already in the canvas selection, this is an echo
        # of our own sync — ignore it so a multi-selection isn't collapsed.
        if self.is_row_currently_selected(row):
            return
        self.on_item_row_selected(row)

    def _center_on_selected_item(self):
        """Button action: pan canvas to center on the selected item."""
        center = self.selection_center()
        if center is not None:
            self._center_canvas_on(center[0], center[1])

    def _sync_item_list_selection(self):
        """Sync table selection to match current canvas selection state."""
        target_iid = self.selected_row_iid()
        self.center_btn.setEnabled(bool(target_iid))

        # the same row again right after a same-image rebuild (an edit): the
        # rebuild kept the scroll position, so leave the table where it is
        quiet = (target_iid is not None
                 and getattr(self, "_rebuilt_selected", None) == target_iid)
        self._rebuilt_selected = None
        self._syncing_selection = True
        try:
            current = self.item_tree.selected_iid()
            if target_iid and self.item_tree.exists(target_iid):
                if current != target_iid:
                    self.item_tree.select_iid(target_iid, scroll=not quiet)
                if not quiet:
                    self.item_tree.see(target_iid)
            elif current:
                self.item_tree.clear_selected()
        finally:
            self._syncing_selection = False

        self._refresh_note_entry()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _auto_save(self, stem):
        """Write a frame's annotations. Text first, then the file: a value json
        can't write must not leave a truncated file behind. Numpy scalars /
        arrays (detection features copied into an annotation, e.g. a false
        positive's spot dict) are written as plain numbers — a TypeError here
        used to abort every frame change from that frame (each one saves the
        frame it leaves first), so a thumbnail click did nothing."""
        data = self.serialize_annotations(stem)
        text = json.dumps(data, indent=2, default=_json_default)
        ann_path = os.path.join(self.session_dir, f"{stem}{self.ANNOTATION_SUFFIX}")
        with open(ann_path, "w") as f:
            f.write(text)

    def _load_existing_annotations(self):
        """Load any previously saved annotation files."""
        for img in self.images:
            self._load_existing_annotations_for(img)

    def _load_existing_annotations_for(self, img):
        """Load one image's saved annotation file, if present."""
        stem = img["stem"]
        ann_path = os.path.join(self.session_dir, f"{stem}{self.ANNOTATION_SUFFIX}")
        if not os.path.exists(ann_path):
            return
        try:
            with open(ann_path, "r") as f:
                data = json.load(f)
        except Exception:
            return
        self.deserialize_annotations(img, data)

    # ------------------------------------------------------------------
    # Report generation & close
    # ------------------------------------------------------------------

    def write_apply_results(self):
        """Hook: write the feature's apply-back results file (applied_results.txt /
        dust_results.txt). Called from _on_close ONLY when the
        close dialog's "apply" checkbox was chosen. No-op by default."""
        pass

    def _prompt_close_choices(self):
        """Modal 'finish editing' dialog with two checkboxes. Returns
        (action, apply, delete) where action is "finish" or "cancel". In
        CLOSE_DIALOG_AUTOCONFIRM mode the modal is skipped and the CLOSE_* defaults
        are returned (for programmatic/test-driven close)."""
        if self.CLOSE_DIALOG_AUTOCONFIRM:
            return ("finish", bool(self.CLOSE_APPLY_DEFAULT),
                    bool(self.CLOSE_DELETE_TEMP_DEFAULT and self.CLOSE_DELETE_TEMP_ENABLED))

        dlg = QtWidgets.QDialog(self.root)
        dlg.setWindowTitle("Finish editing")
        lay = vbox(dlg, margins=(16, 16, 16, 16), spacing=4)
        lay.addWidget(QtWidgets.QLabel("What should happen when this window closes?"))
        lay.addSpacing(6)
        apply_cb = QtWidgets.QCheckBox("Apply annotations back to darktable")
        apply_cb.setChecked(bool(self.CLOSE_APPLY_DEFAULT))
        lay.addWidget(apply_cb)
        del_cb = QtWidgets.QCheckBox("Delete the temporary export folder")
        del_cb.setChecked(bool(self.CLOSE_DELETE_TEMP_DEFAULT
                               and self.CLOSE_DELETE_TEMP_ENABLED))
        del_cb.setEnabled(bool(self.CLOSE_DELETE_TEMP_ENABLED))
        lay.addWidget(del_cb)
        lay.addSpacing(12)
        btns = QtWidgets.QDialogButtonBox()
        finish = btns.addButton("Finish", QtWidgets.QDialogButtonBox.AcceptRole)
        btns.addButton("Cancel", QtWidgets.QDialogButtonBox.RejectRole)
        finish.setDefault(True)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        lay.addWidget(btns)
        dlg.setFixedSize(dlg.sizeHint())
        ok = dlg.exec() == QtWidgets.QDialog.Accepted
        return ("finish" if ok else "cancel", apply_cb.isChecked(),
                bool(del_cb.isChecked() and self.CLOSE_DELETE_TEMP_ENABLED))

    def handoff_dir(self):
        """Hook: the folder the Lua caller reads the hand-off files from
        (close_choices.txt, the apply results). Default the session dir; a
        feature that edits a working copy of the folder Lua knows returns that
        folder."""
        return self.session_dir

    def _write_close_choices(self, apply_back, delete_temp):
        """Persist the dialog decision for the Lua caller to read after the UI
        exits: `apply=0|1` + `delete_temp=0|1`."""
        path = os.path.join(self.handoff_dir(), self.CLOSE_CHOICES_FILENAME)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"apply={1 if apply_back else 0}\n")
            f.write(f"delete_temp={1 if delete_temp else 0}\n")
        print(f"Close choices written to: {path} "
              f"(apply={int(bool(apply_back))} delete_temp={int(bool(delete_temp))})")

    def close_work_context(self):
        """Hook: a context manager entered on the close WORKER thread around
        write_apply_results + the report (e.g. negadoctor routes its negative
        loads away from the GUI-thread cache). Default: no-op."""
        import contextlib
        return contextlib.nullcontext()

    def close_progress(self, done, total, text=None):
        """Report close-work progress (callable from the worker thread): moves
        the canvas overlay's bar and optionally its label."""
        if text is not None:
            self._analyzing_text = text
        if total:
            self._set_analyzing_pct(100.0 * done / total)

    def _run_with_progress(self, text, fn):
        """Run fn() on a worker thread while the canvas shows `text` + a progress
        bar. The window keeps repainting (a nested event loop) but takes no user
        input; returns fn's result (re-raising its exception) only once it has
        finished, so callers stay synchronous."""
        result, error = [None], [None]
        finished = threading.Event()

        def work():
            try:
                result[0] = fn()
            except BaseException as e:     # noqa: BLE001 — re-raised below
                error[0] = e
            finally:
                finished.set()

        self._show_canvas_message(text)
        threading.Thread(target=work, daemon=True).start()
        loop = QtCore.QEventLoop()
        poll = QtCore.QTimer()
        poll.timeout.connect(lambda: finished.is_set() and loop.quit())
        poll.start(40)
        loop.exec(QtCore.QEventLoop.ExcludeUserInputEvents)
        poll.stop()
        # QCoreApplication.quit() ends EVERY running event loop, this nested one
        # too: never hand back a result the worker hasn't produced yet
        finished.wait()
        self._clear_canvas_message()
        if error[0] is not None:
            raise error[0]
        return result[0]

    def _on_close(self):
        # Save current image annotations (none yet if the session is still empty)
        if self.images:
            stem = self.images[self.current_idx]["stem"]
            self._auto_save(stem)

        # Continuous-edit / apply flows: pop the finish dialog and honor its
        # choices. Cancel returns to the UI without closing.
        apply_back = False
        if self.CLOSE_DIALOG and self.images:
            action, apply_back, delete_temp = self._prompt_close_choices()
            if action != "finish":
                return
            self._write_close_choices(apply_back, delete_temp)

        if self.images:
            # The apply results + report can take a while (negadoctor re-derives
            # every corrected frame) — do it OFF the GUI thread behind the canvas
            # progress overlay so the window never looks hung.
            def close_work():
                with self.close_work_context():
                    if apply_back:
                        self.close_progress(0, 1, "Applying your edits…")
                        try:
                            self.write_apply_results()
                        except Exception as e:   # pragma: no cover - defensive
                            print(f"Failed to write apply results: {e}")
                    self.close_progress(0, 1, "Writing the debug report…")
                    self._write_debug_report()
            self._run_with_progress(
                "Applying your edits…" if apply_back else "Saving…", close_work)
        self._destroy()

    def _write_debug_report(self):
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        lines = [
            self.report_title(),
            f"Generated: {now}",
            f"Export dir: {self.session_dir}",
            f"Images processed: {len(self.images)}",
        ]
        if self.run_wall_time_s is not None:
            lines.append(f"Run wall time: {self.run_wall_time_s:.1f}s")
        lines.append("")
        lines.extend(self.report_constants_lines())
        lines.append("")
        lines.extend(self.report_body_lines())

        report_path = os.path.join(self.session_dir, self.REPORT_FILENAME)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"Debug report written to: {report_path}")

    # ------------------------------------------------------------------
    # Entry point helper
    # ------------------------------------------------------------------

    @staticmethod
    def _prompt_session_dir(title="Pick ground-truth annotation folder"):
        """Pop a native folder picker (used by --choose-dir). Returns the chosen
        absolute path, or None if the user cancelled."""
        ensure_app()
        # A native dialog without an owner opens BEHIND darktable (the launching
        # process keeps the foreground) — give it a tiny foreground owner.
        owner = QtWidgets.QWidget(None, Qt.Tool | Qt.FramelessWindowHint)
        owner.resize(1, 1)
        keep_in_front(owner)
        try:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(owner, title)
        finally:
            owner.close()
        return os.path.abspath(chosen) if chosen else None

    @classmethod
    def run_main(cls, usage="Usage: debug_ui.py <session_dir>"):
        session_dir = sys.argv[1] if len(sys.argv) >= 2 else None
        app = ensure_app()

        # --choose-dir: pop a native folder picker instead of taking the dir on
        # the command line, and echo the choice to stdout (CHOSEN_DIR|<path>) so
        # the Lua caller learns where to read applied_results.txt. Empty = cancel.
        if getattr(cls, "choose_dir", False):
            chosen = cls._prompt_session_dir()
            print(f"CHOSEN_DIR|{chosen or ''}", flush=True)
            if not chosen:
                sys.exit(0)
            session_dir = chosen

        if not session_dir:
            print(usage)
            sys.exit(1)
        if not os.path.isdir(session_dir):
            print(f"Error: directory not found: {session_dir}")
            sys.exit(1)

        ui = cls(session_dir)
        if not ui.alive:
            return
        ui.show()
        app.exec()
