"""Feature-agnostic calibration MANAGER UI (PySide6 / Qt 6).

This DRIVES the existing console runner — it never runs a calibration in-process.
Every real run is a subprocess of the feature's `run_calibration.py --config <file>`
(the same command the user types by hand), so the console runner stays the single
source of truth for the actual fitting. This module only adds a GUI on top:

  - browse / create / edit / duplicate / delete config JSONs in `configs/`
    (params shown WITH their schema docs + registry ranges/grid-steps),
  - a QUEUE of runs executed in separate processes with a user-set parallelism cap
    (when one finishes the next pending job starts automatically),
  - each running job's raw stdout streamed live into its own text pane
    (no parsing, no progress bar — just the runner's own ticking output),
  - a results view: list finished sessions, read their report.md (rendered as
    HTML: headings / tables / code), and open the review debug UI
    (`run_calibration.py --review <session_dir>`).

Launched per feature by a thin script (e.g. `auto_negadoctor/tests/calibration_ui.py`)
that hands `run(adapter, script_path, configs_dir)` this feature's
`runner.CalibrationAdapter` + the path to its `run_calibration.py`. Everything the UI
needs (kinds, param ranges, param docs, rolls, calib dir, review) comes off that
adapter — the same surface the runner already uses.
"""
import json
import math
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import markdown
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

# The fit methods the runner understands + which per-method hyperparameters (stored
# flat under `fit`) each exposes: (name, type, runner-default-for-the-tooltip). Grid's
# only knob is per-param grid_step (edited in the params table), so it has none here.
METHODS = ["none", "grid", "coordinate_descent", "random_search", "cmaes", "spsa"]
METHOD_PARAMS = {
    "none": [],
    "grid": [],
    "coordinate_descent": [("epsilon", float, 1e-4), ("max_iters", int, 20),
                           ("init_step", float, None), ("step_min", float, None),
                           ("step_shrink", float, 0.5)],
    "random_search": [("n_trials", int, 50), ("seed", int, 0)],
    "cmaes": [("sigma", float, 0.3), ("popsize", int, 0), ("max_iters", int, 30),
              ("seed", int, 0)],
    "spsa": [("a", float, 0.05), ("c", float, 0.1), ("alpha", float, 0.602),
             ("gamma", float, 0.101), ("A", float, None), ("max_iters", int, 100),
             ("seed", int, 0)],
}

# Per-kind free-form tolerance knobs the evaluators read (blank = omit → runner
# default). vignette has none.
TOLERANCE_FIELDS = {
    "inversion": [("clip_max_frac", float)],
    "crop": [("containment_weight", float)],
    "dust": [("w_fp", float), ("w_miss", float)],
    "stroke": [("w_fp", float), ("w_miss", float)],
}

# Built-in help for the GENERIC optimizer methods / their knobs / the advanced
# toggles. A kind can add or override any of it via CalibrationAdapter.docs
# (a trainer kind brings its own methods' text there).
METHOD_DOCS = {
    "none": "No fitting: scores the current values once — the baseline of this "
            "kind on the chosen rolls.",
    "grid": "Exhaustive grid over every selected param's [lo, hi] in grid_step "
            "steps. Explodes combinatorially — fine for 1–3 params.",
    "coordinate_descent": "One param at a time: a ± line search with a shrinking "
                          "step; repeats full cycles until a cycle improves by "
                          "less than epsilon (or max_iters cycles). A good default "
                          "for a few params.",
    "random_search": "n_trials points sampled uniformly inside the ranges; keeps "
                     "the best. Trials run in parallel (num workers). A robust "
                     "first look at many params.",
    "cmaes": "CMA-ES: a derivative-free evolutionary optimizer that adapts a full "
             "covariance, so it copes with correlated params. Searches in "
             "range-normalized coordinates; each generation runs in parallel.",
    "spsa": "SPSA: stochastic gradient descent from 2 evaluations per step, "
            "however many params (all perturbed at once). Cheap for many params; "
            "noisy, and the gains a / c need tuning to the objective's scale.",
}
KNOB_DOCS = {
    "epsilon": "coordinate_descent: stop when a full cycle improves the objective "
               "by less than this.",
    "max_iters": "Iteration cap — coordinate_descent: full cycles; cmaes: "
                 "generations; spsa: steps.",
    "init_step": "coordinate_descent: starting step (empty = range/8; a param's "
                 "own init_step wins).",
    "step_min": "coordinate_descent: smallest step before moving to the next "
                "param (empty = range/256).",
    "step_shrink": "coordinate_descent: step multiplier after a failed ± probe "
                   "(0.5 = halve).",
    "n_trials": "random_search: number of random points to evaluate.",
    "seed": "Random seed — the same seed reproduces the run.",
    "sigma": "cmaes: initial search spread, as a fraction of each param's range.",
    "popsize": "cmaes: candidates per generation (0 = auto: 4 + 3·ln N).",
    "a": "spsa: step-size gain, a_k = a / (k+1+A)^alpha (range-normalized units).",
    "c": "spsa: perturbation size, c_k = c / (k+1)^gamma (range-normalized).",
    "alpha": "spsa: step-size decay exponent (Spall's 0.602).",
    "gamma": "spsa: perturbation decay exponent (Spall's 0.101).",
    "A": "spsa: stability constant of the step-size schedule (empty = 10% of "
         "max_iters).",
}
TOGGLE_DOCS = {
    "pca": "After the fit, compute the principal components of the metric's "
           "curvature at the optimum (which param combinations matter). O(N²) "
           "extra evaluations.",
    "cross_validate": "Leave-one-roll-out: fit on all rolls but one, score the "
                      "fitted constants on the held-out roll vs the current preset "
                      "→ the ADOPT / skip verdict + each constant's stability "
                      "across folds. Needs ≥2 rolls and a search method.",
    "cv_final_fit": "Cross-validation: also fit once on ALL rolls and write the "
                    "adoptable fitted_preset.json (adopt it only if the verdict is "
                    "ADOPT). Off = verdict + stability only.",
    "downsample": "INVERSION only: re-derive params per trial on an N× "
                  "downsampled buffer for ~N× faster trials (the score is still "
                  "measured full-res; small param drift — validate full-res). "
                  "Empty/1 = off.",
}

FILTER_HINT = "header: sort (asc/desc/off) · funnel ⧩ or right-click: filter"


def _conv(s, typ):
    """A trimmed entry string -> `typ` (int rounds a float literal; str kept as
    text), or None if blank."""
    s = s.strip()
    if s == "":
        return None
    if typ is str:
        return s
    return int(round(float(s))) if typ is int else float(s)


def _hint(text):
    lab = QtWidgets.QLabel(text)
    lab.setStyleSheet("color: #666666;")
    return lab


def _bold(text, pt=10):
    lab = QtWidgets.QLabel(text)
    f = lab.font()
    f.setBold(True)
    f.setPointSize(pt)
    lab.setFont(f)
    return lab


def _ensure_app():
    app = QtWidgets.QApplication.instance()
    if app is None:
        QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        app = QtWidgets.QApplication(sys.argv[:1])
        app.setStyle("Fusion")
        pal = app.palette()
        pal.setColor(QtGui.QPalette.AlternateBase, QtGui.QColor("#eef1f6"))
        app.setPalette(pal)
    return app


# ---------------------------------------------------------------------------
# Sortable + filterable table
# ---------------------------------------------------------------------------

def _funnel_path(r):
    """Funnel outline inside rect r (QRectF)."""
    path = QtGui.QPainterPath()
    x, y, w, h = r.x(), r.y(), r.width(), r.height()
    path.moveTo(x, y)
    path.lineTo(x + w, y)
    path.lineTo(x + w * 0.6, y + h * 0.5)
    path.lineTo(x + w * 0.6, y + h)
    path.lineTo(x + w * 0.4, y + h)
    path.lineTo(x + w * 0.4, y + h * 0.5)
    path.closeSubpath()
    return path


class _FilterHeader(QtWidgets.QHeaderView):
    """Header that paints a clickable funnel at each section's right edge (grey
    = filterable, blue = a filter is active). A press on the funnel opens the
    filter instead of sorting; right-click anywhere on a section also filters."""

    filter_requested = QtCore.Signal(int)
    FUNNEL_W = 22

    def __init__(self, table):
        super().__init__(Qt.Horizontal, table)
        self._table = table
        self.setSectionsClickable(True)
        self.setHighlightSections(False)

    def _funnel_rect(self, logical):
        x = self.sectionViewportPosition(logical)
        w = self.sectionSize(logical)
        h = self.height()
        return QtCore.QRect(x + w - self.FUNNEL_W, 0, self.FUNNEL_W, h)

    def paintSection(self, painter, rect, logical):
        painter.save()
        super().paintSection(painter, rect, logical)
        painter.restore()
        fr = QtCore.QRectF(rect.right() - self.FUNNEL_W + 6, rect.center().y() - 5, 11, 10)
        active = self._table.filter_active(logical)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QtGui.QColor("#2d6cdf" if active else "#9aa0aa"))
        painter.drawPath(_funnel_path(fr))
        painter.restore()

    def sectionSizeFromContents(self, logical):
        s = super().sectionSizeFromContents(logical)
        return QtCore.QSize(s.width() + self.FUNNEL_W, s.height())

    def mousePressEvent(self, e):
        logical = self.logicalIndexAt(e.position().toPoint())
        if logical >= 0:
            if e.button() == Qt.RightButton or (
                    e.button() == Qt.LeftButton
                    and self._funnel_rect(logical).contains(e.position().toPoint())):
                self.filter_requested.emit(logical)
                return
        super().mousePressEvent(e)


class FilterTable(QtWidgets.QTreeWidget):
    """Data-driven table: `set_rows([(iid, text, values), …])` holds the master
    rows (first column = text, then values); left-click a header to SORT
    (unsorted → asc → desc → unsorted), the header funnel / right-click opens a
    live distinct-value FILTER. Selection survives repopulation by iid."""

    selection_changed = QtCore.Signal()

    def __init__(self, headers, widths, multi=False, tooltip_cols=(), parent=None):
        super().__init__(parent)
        self._headers = list(headers)
        self._tooltip_cols = set(tooltip_cols)
        self._natural = []
        self._rows = []
        self._filters = {}        # col index -> set(allowed str) ; absent = all
        self._sort = None         # (col, descending) or None
        self._items = {}
        self.setColumnCount(len(headers))
        self.setHeader(_FilterHeader(self))
        self.setHeaderLabels(self._headers)
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setSortingEnabled(False)
        self.setAllColumnsShowFocus(True)
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection if multi
                              else QtWidgets.QAbstractItemView.SingleSelection)
        for i, w in enumerate(widths):
            self.setColumnWidth(i, w)
        self.header().setStretchLastSection(True)
        self.header().sectionClicked.connect(self._sort_by)
        self.header().filter_requested.connect(self._open_filter)
        self.setStyleSheet(
            "QTreeView::item { padding: 4px 3px; border-right: 1px solid #b4b8c2; }"
            "QTreeView::item:selected { background-color: #3d7bd9; color: white; }")
        self.itemSelectionChanged.connect(self.selection_changed)

    # --- data ---
    def filter_active(self, col):
        return self._filters.get(col) is not None

    @staticmethod
    def _cells(text, values):
        return [text] + list(values)

    def set_rows(self, rows):
        self._natural = list(rows)
        self._apply_sort()
        self._render()

    @staticmethod
    def _sort_key(val):
        s = str(val)
        try:
            return (0, float(s))     # numbers sort numerically, before text
        except ValueError:
            return (1, s.lower())

    def _apply_sort(self):
        rows = list(self._natural)
        if self._sort:
            col, desc = self._sort
            rows.sort(key=lambda r: self._sort_key(self._cells(r[1], r[2])[col]),
                      reverse=desc)
        self._rows = rows

    def _sort_by(self, col):
        # Three-state cycle: unsorted -> ascending -> descending -> unsorted.
        if not self._sort or self._sort[0] != col:
            self._sort = (col, False)
        elif self._sort[1] is False:
            self._sort = (col, True)
        else:
            self._sort = None
        self._apply_sort()
        self._render()

    def _passes(self, text, values):
        cells = self._cells(text, values)
        for col, allowed in self._filters.items():
            if allowed is not None and str(cells[col]) not in allowed:
                return False
        return True

    def _render(self):
        sel = set(self.selected_iids())
        self.blockSignals(True)
        try:
            self.clear()
            self._items = {}
            for iid, text, values in self._rows:
                if not self._passes(text, values):
                    continue
                cells = [str(c) for c in self._cells(text, values)]
                item = QtWidgets.QTreeWidgetItem(cells)
                item.setData(0, Qt.UserRole, iid)
                for c in self._tooltip_cols:
                    if cells[c]:
                        item.setToolTip(c, cells[c])
                self.addTopLevelItem(item)
                self._items[iid] = item
            for iid in sel:
                if iid in self._items:
                    self._items[iid].setSelected(True)
        finally:
            self.blockSignals(False)
        hdr = self.header()
        if self._sort:
            hdr.setSortIndicatorShown(True)
            hdr.setSortIndicator(self._sort[0],
                                 Qt.DescendingOrder if self._sort[1] else Qt.AscendingOrder)
        else:
            hdr.setSortIndicatorShown(False)
        hdr.viewport().update()

    def selected_iids(self):
        return [it.data(0, Qt.UserRole) for it in self.selectedItems()]

    def selected_iid(self):
        s = self.selected_iids()
        return s[0] if s else None

    def exists(self, iid):
        return iid in self._items

    def select(self, iid):
        it = self._items.get(iid)
        if it is None:
            return
        self.clearSelection()
        it.setSelected(True)
        self.setCurrentItem(it)
        self.scrollToItem(it)

    # --- filter popup ---
    def _open_filter(self, col):
        vals, seen = [], set()
        for _iid, text, values in self._rows:
            s = str(self._cells(text, values)[col])
            if s not in seen:
                seen.add(s)
                vals.append(s)
        vals.sort()
        current = self._filters.get(col)
        win = QtWidgets.QDialog(self)
        win.setWindowTitle(f"Filter: {self._headers[col]}")
        win.setAttribute(Qt.WA_DeleteOnClose, True)
        lay = QtWidgets.QVBoxLayout(win)
        lst = QtWidgets.QListWidget()
        for v in vals:
            it = QtWidgets.QListWidgetItem(v if v != "" else "(blank)")
            it.setData(Qt.UserRole, v)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if (current is None or v in current)
                             else Qt.Unchecked)
            lst.addItem(it)
        lay.addWidget(lst, 1)

        def apply_live(*_a):
            # Live: the table updates the instant a value is ticked/unticked.
            chosen = {lst.item(i).data(Qt.UserRole) for i in range(lst.count())
                      if lst.item(i).checkState() == Qt.Checked}
            if len(chosen) == len(vals):
                self._filters.pop(col, None)    # everything shown = no filter
            else:
                self._filters[col] = chosen
            self._render()

        def set_all(state):
            lst.blockSignals(True)
            for i in range(lst.count()):
                lst.item(i).setCheckState(Qt.Checked if state else Qt.Unchecked)
            lst.blockSignals(False)
            apply_live()

        lst.itemChanged.connect(apply_live)
        bar = QtWidgets.QHBoxLayout()
        for text, fn in (("All", lambda: set_all(True)), ("None", lambda: set_all(False))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addStretch(1)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(win.close)
        bar.addWidget(close)
        lay.addLayout(bar)
        win.resize(260, 340)
        win.move(QtGui.QCursor.pos())
        win.show()


# ---------------------------------------------------------------------------
# Markdown viewer — python-markdown -> HTML -> QTextBrowser
# ---------------------------------------------------------------------------

class _MarkdownView(QtWidgets.QTextBrowser):
    """Renders the calibration report.md as HTML (headings / tables / code
    blocks / links) on a white page."""

    CSS = """
        body { font-family:'Segoe UI',sans-serif; font-size:14px; color:#222; }
        h1 { color:#12325a; font-size:24px; }
        h2 { color:#1a3d6d; font-size:19px; margin-top:16px; }
        h3 { color:#26456e; font-size:16px; }
        code { background-color:#eef0f4; font-family:Consolas,monospace; font-size:13px; }
        pre { background-color:#f5f6f8; font-family:Consolas,monospace; font-size:13px; }
        table { border-collapse:collapse; margin-top:8px; margin-bottom:8px; }
        th, td { border:1px solid #c8ccd4; padding:3px 8px; }
        th { background-color:#eef2f8; color:#12325a; }
        a { color:#2158c6; }
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setOpenExternalLinks(True)
        self.setStyleSheet("QTextBrowser { background-color: white; color: #222222; }")
        self.document().setDefaultStyleSheet(self.CSS)
        self.document().setDocumentMargin(10)

    def render(self, md):
        body = markdown.markdown(md or "", extensions=["tables", "fenced_code",
                                                       "sane_lists"])
        # Qt's rich text ignores CSS `border` on table cells unless the table
        # carries the border attributes itself.
        body = body.replace("<table>", '<table border="1" cellspacing="0" '
                                       'cellpadding="4" style="border-color:#c8ccd4">')
        self.setHtml(f"<html><body>{body}</body></html>")
        self.verticalScrollBar().setValue(0)


# ---------------------------------------------------------------------------
# Job
# ---------------------------------------------------------------------------

class Job:
    """One queued run of a config file. Normally a SAVED config; a `temp` one-off
    points at a throwaway file (deleted when the job is cleared / the app closes).
    The text pane is the only output buffer — stdout is appended to it verbatim."""

    def __init__(self, job_id, config_path, kind, method, name=None, temp=False,
                 comment=""):
        self.id = job_id
        self.config_path = Path(config_path)
        self.name = name or self.config_path.stem
        self.kind = kind
        self.method = method
        self.comment = comment
        self.temp = temp           # throwaway one-off config -> delete when cleared
        self.state = "pending"     # pending|running|paused|stopping|done|failed|stopped
        self.popen = None
        self.q = queue.Queue()
        self.eof = False
        self.text = None           # QPlainTextEdit, created when the row is added
        self.session_dir = None
        self.start_time = None


# ---------------------------------------------------------------------------
# Manager window
# ---------------------------------------------------------------------------

class CalibManagerUI(QtWidgets.QMainWindow):
    def __init__(self, adapter, script_path, configs_dir):
        super().__init__()
        self.adapter = adapter
        self.script_path = Path(script_path).resolve()
        self.configs_dir = Path(configs_dir)
        self.calib_dir = Path(adapter.calib_dir)
        self.kinds = (adapter.kinds() if hasattr(adapter, "kinds")
                      else list(adapter.evaluators))
        self.trainer_methods = getattr(adapter, "trainer_methods", {}) or {}

        self.setWindowTitle(f"Calibration manager — {self.script_path.parent.parent.name}")
        avail = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1600, avail.width() - 40), min(1000, avail.height() - 60))

        # queue state
        self.jobs = {}             # id -> Job
        self._job_seq = 0
        self.pending = []          # [Job]
        self.running = set()       # {Job}
        self.paused = False

        # editor state
        self.current_config_path = None
        self.param_rows = {}       # name -> table row index
        self.param_defaults = {}   # name -> spec dict from the registry
        self.hyper_edits = {}
        self.tol_edits = {}

        self._roll_ids = self._discover_roll_ids()

        nb = QtWidgets.QTabWidget()
        self.nb = nb
        self.setCentralWidget(nb)
        self._build_config_tab(nb)
        self._build_queue_tab(nb)
        self._build_results_tab(nb)

        self._refresh_library()
        self._new_config()
        self._refresh_results()

        self._pump_timer = QtCore.QTimer(self)
        self._pump_timer.timeout.connect(self._pump)
        self._pump_timer.start(150)

    # -- discovery ---------------------------------------------------------
    def _discover_roll_ids(self):
        try:
            return [r["id"] for r in self.adapter.discover_rolls()]
        except Exception as ex:   # noqa: BLE001 — discovery is best-effort
            print(f"roll discovery failed: {ex}")
            return []

    def _doc_for(self, name):
        spec_doc = (self.param_defaults.get(name) or {}).get("doc")
        if spec_doc:
            return spec_doc
        base = name.split("[")[0]
        fields = getattr(self.adapter.schema, "FIELDS", {})
        f = fields.get(base)
        return getattr(f, "doc", "") if f else ""

    # -- trainer kinds (a kind that trains a model: own methods + params) ----
    def _is_trainer(self, kind=None):
        return (kind or self._kind()) in self.trainer_methods

    def _methods_for(self, kind):
        if kind in self.trainer_methods:
            return list(self.trainer_methods[kind])
        return list(METHODS)

    def _method_params_for(self, kind, method):
        if kind in self.trainer_methods:
            return self.trainer_methods[kind].get(method, [])
        return METHOD_PARAMS.get(method, [])

    def _tolerance_fields(self, kind):
        return (TOLERANCE_FIELDS.get(kind)
                or (getattr(self.adapter, "tolerance_fields", {}) or {}).get(kind)
                or [])

    # -- help text (CalibrationAdapter.docs, else the built-in generic text) --
    def _docs(self, section, kind=None):
        """{name: text} of one section ("methods" | "knobs" | "tolerances" |
        "toggles") for a kind: the adapter's text over the built-in generic one."""
        generic = {"methods": METHOD_DOCS, "knobs": KNOB_DOCS,
                   "toggles": TOGGLE_DOCS}.get(section, {})
        own = ((getattr(self.adapter, "docs", {}) or {}).get(kind or self._kind())
               or {}).get(section) or {}
        if self._is_trainer(kind) and section in ("methods", "knobs"):
            return dict(own)    # a trainer's methods/knobs are its own
        return {**generic, **own}

    def _guide(self, kind=None):
        return ((getattr(self.adapter, "docs", {}) or {}).get(kind or self._kind())
                or {}).get("guide") or ""

    def _show_guide(self):
        """The kind's guide (markdown) in a non-modal window; one per kind."""
        kind = self._kind()
        md = self._guide(kind)
        if not md:
            return
        wins = self.__dict__.setdefault("_guide_wins", {})
        win = wins.get(kind)
        if win is None:
            win = QtWidgets.QWidget(self, Qt.Window)
            win.setWindowTitle(f"Guide — {kind}")
            lay = QtWidgets.QVBoxLayout(win)
            lay.setContentsMargins(0, 0, 0, 0)
            view = _MarkdownView()
            lay.addWidget(view)
            win._view = view
            win.resize(900, 900)
            wins[kind] = win
        win._view.render(md)
        win.show()
        win.raise_()
        win.activateWindow()

    def _default_value(self, name):
        spec = self.param_defaults.get(name, {})
        if "default" in spec:
            return spec["default"]
        try:
            return self.adapter.registry.current(name)
        except Exception:         # noqa: BLE001
            spec = self.param_defaults.get(name, {})
            lo, hi = spec.get("range", [0.0, 1.0])
            return (lo + hi) / 2.0

    @staticmethod
    def _error(title, text):
        QtWidgets.QMessageBox.critical(None, title, str(text))

    # =====================================================================
    # Config tab
    # =====================================================================
    def _build_config_tab(self, nb):
        pw = QtWidgets.QSplitter(Qt.Horizontal)
        nb.addTab(pw, "Configs")

        # -- library --------------------------------------------------------
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.addWidget(_bold("Config library"))
        ll.addWidget(_hint(FILTER_HINT))
        # Selecting a config loads it into the editor (no Edit button needed); the
        # editor's single "Enqueue ▶" queues it (saved as-is, or a one-off if tweaked).
        self.lib_tree = FilterTable(["file", "kind", "method"], [220, 90, 130])
        self.lib_tree.selection_changed.connect(self._edit_selected_config)
        ll.addWidget(self.lib_tree, 1)
        libbtns = QtWidgets.QHBoxLayout()
        for text, fn in (("New", self._new_config),
                         ("Duplicate", self._duplicate_selected_config),
                         ("Delete", self._delete_selected_config)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            libbtns.addWidget(b)
        libbtns.addStretch(1)
        ll.addLayout(libbtns)
        pw.addWidget(left)

        # -- editor ---------------------------------------------------------
        right = QtWidgets.QWidget()
        body = QtWidgets.QVBoxLayout(right)
        pw.addWidget(right)
        pw.setStretchFactor(0, 1)
        pw.setStretchFactor(1, 3)
        pw.setSizes([480, 1120])

        top = QtWidgets.QGridLayout()
        top.addWidget(QtWidgets.QLabel("kind"), 0, 0)
        self.kind_cb = QtWidgets.QComboBox()
        self.kind_cb.addItems(self.kinds)
        self.kind_cb.activated.connect(lambda _i: self._on_kind_selected())
        top.addWidget(self.kind_cb, 0, 1)
        self.metric_lbl = _hint("")
        self.metric_lbl.setWordWrap(True)
        top.addWidget(self.metric_lbl, 0, 2)
        # the kind's guide page (CalibrationAdapter.docs[kind]["guide"])
        self.guide_btn = QtWidgets.QPushButton("Guide…")
        self.guide_btn.setToolTip("How this kind works: its methods, what the "
                                  "numbers mean, the workflow.")
        self.guide_btn.clicked.connect(self._show_guide)
        top.addWidget(self.guide_btn, 0, 3)
        top.addWidget(QtWidgets.QLabel("method"), 1, 0, Qt.AlignTop)
        self.method_cb = QtWidgets.QComboBox()
        self.method_cb.addItems(METHODS)
        self.method_cb.activated.connect(lambda _i: self._rebuild_hyper())
        top.addWidget(self.method_cb, 1, 1, Qt.AlignTop)
        # what the selected method does (updated with the method / kind)
        self.method_doc_lbl = _hint("")
        self.method_doc_lbl.setWordWrap(True)
        top.addWidget(self.method_doc_lbl, 1, 2, 1, 2)
        top.addWidget(QtWidgets.QLabel("comment"), 2, 0)
        self.comment_edit = QtWidgets.QLineEdit()
        top.addWidget(self.comment_edit, 2, 1, 1, 3)
        top.setColumnStretch(2, 1)
        body.addLayout(top)

        # method hyperparameters (rebuilt on method change)
        hy = QtWidgets.QGroupBox("method parameters")
        self.hyper_grid = QtWidgets.QGridLayout(hy)
        body.addWidget(hy)

        # advanced fit toggles
        adv = QtWidgets.QGroupBox("advanced")
        ag = QtWidgets.QGridLayout(adv)
        self.pca_cb = QtWidgets.QCheckBox("pca (curvature at optimum)")
        self.cv_cb = QtWidgets.QCheckBox("cross-validate (leave-one-roll-out)")
        self.cvfinal_cb = QtWidgets.QCheckBox("cv final fit (adoptable preset)")
        ag.addWidget(self.pca_cb, 0, 0)
        ag.addWidget(self.cv_cb, 0, 1)
        ag.addWidget(self.cvfinal_cb, 0, 2)
        ag.addWidget(QtWidgets.QLabel("downsample"), 1, 0)
        self.downsample_edit = QtWidgets.QLineEdit()
        self.downsample_edit.setFixedWidth(80)
        ag.addWidget(self.downsample_edit, 1, 1)
        ag.addWidget(QtWidgets.QLabel("num workers"), 1, 2, Qt.AlignRight)
        self.workers_edit = QtWidgets.QLineEdit()
        self.workers_edit.setFixedWidth(80)
        self.workers_edit.setToolTip(
            "Parallel trial threads for random_search / cmaes / spsa "
            "(blank/0 = auto; 1 = serial). No effect for coordinate_descent.")
        ag.addWidget(self.workers_edit, 1, 3)
        ag.setColumnStretch(4, 1)
        body.addWidget(adv)

        # tolerances (kind-specific, rebuilt on kind change)
        tolf = QtWidgets.QGroupBox("tolerances")
        self.tol_grid = QtWidgets.QGridLayout(tolf)
        body.addWidget(tolf)

        # rolls
        rollf = QtWidgets.QGroupBox("rolls (none selected = all)")
        rl = QtWidgets.QHBoxLayout(rollf)
        self.roll_list = QtWidgets.QListWidget()
        self.roll_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.roll_list.addItems(self._roll_ids)
        self.roll_list.setMaximumHeight(110)
        rl.addWidget(self.roll_list, 1)
        rr = QtWidgets.QVBoxLayout()
        rr.addWidget(QtWidgets.QLabel("extra ids\n(comma/space)"))
        self.roll_extra_edit = QtWidgets.QLineEdit()
        rr.addWidget(self.roll_extra_edit)
        rr.addStretch(1)
        rl.addLayout(rr)
        body.addWidget(rollf)

        # params
        pf = QtWidgets.QGroupBox("fittable params")
        pl = QtWidgets.QVBoxLayout(pf)
        head = QtWidgets.QHBoxLayout()
        self.all_params_cb = QtWidgets.QCheckBox("fit ALL params of this kind")
        self.all_params_cb.setChecked(True)
        self.all_params_cb.clicked.connect(lambda _c: self._on_all_toggle())
        head.addWidget(self.all_params_cb)
        head.addWidget(_hint("(else tick individual params below; edit lo/hi/step "
                             "to override the registry range)"))
        head.addStretch(1)
        pl.addLayout(head)
        self.params_table = QtWidgets.QTableWidget(0, 6)
        self.params_table.setHorizontalHeaderLabels(
            ["", "param", "default", "lo", "hi", "grid_step"])
        self.params_table.verticalHeader().setVisible(False)
        self.params_table.setAlternatingRowColors(True)
        self.params_table.horizontalHeader().setSectionResizeMode(
            1, QtWidgets.QHeaderView.Stretch)
        for c, w in ((0, 28), (2, 90), (3, 90), (4, 90), (5, 90)):
            self.params_table.setColumnWidth(c, w)
        pl.addWidget(self.params_table, 1)
        body.addWidget(pf, 1)

        # Action bar pinned to the bottom (the params table absorbs the slack).
        act = QtWidgets.QHBoxLayout()
        save = QtWidgets.QPushButton("Save")
        save.clicked.connect(self._save)
        save_as = QtWidgets.QPushButton("Save As…")
        save_as.clicked.connect(self._save_as)
        enq = QtWidgets.QPushButton("Enqueue ▶")
        enq.clicked.connect(self._enqueue_editor)
        enq.setToolTip("Unchanged saved config → queued as-is (reproducible). Unsaved "
                       "edits → a one-off run (NOT saved to the library).")
        self.editor_path_lbl = _hint("(unsaved)")
        for w in (save, save_as, enq):
            act.addWidget(w)
        act.addSpacing(8)
        act.addWidget(self.editor_path_lbl, 1)
        body.addLayout(act)

    # -- editor: kind/method/params rebuild --------------------------------
    def _kind(self):
        return self.kind_cb.currentText()

    def _method(self):
        return self.method_cb.currentText()

    def _on_kind_selected(self):
        # the method list depends on the kind (a trainer kind has its own)
        methods = self._methods_for(self._kind())
        cur = self.method_cb.currentText()
        if [self.method_cb.itemText(i) for i in range(self.method_cb.count())] \
                != methods:
            self.method_cb.clear()
            self.method_cb.addItems(methods)
            self.method_cb.setCurrentText(cur if cur in methods else methods[0])
            self._rebuild_hyper()
        trainer = self._is_trainer()
        # optimizer-only knobs mean nothing to a trainer kind
        for w in (self.pca_cb, self.downsample_edit, self.workers_edit):
            w.setEnabled(not trainer)
        self.cvfinal_cb.setText("cv final fit (adoptable model)" if trainer
                                else "cv final fit (adoptable preset)")
        toggles = self._docs("toggles")
        for w, key in ((self.pca_cb, "pca"), (self.cv_cb, "cross_validate"),
                       (self.cvfinal_cb, "cv_final_fit"),
                       (self.downsample_edit, "downsample")):
            w.setToolTip(toggles.get(key, ""))
        self.guide_btn.setVisible(bool(self._guide()))
        self._update_method_doc()
        self._rebuild_tolerances()
        self._rebuild_params()
        self.metric_lbl.setText(self.adapter.metric_name.get(self._kind(), ""))

    @staticmethod
    def _clear_grid(grid):
        while grid.count():
            item = grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _update_method_doc(self):
        self.method_doc_lbl.setText(self._docs("methods").get(self._method(), ""))

    def _rebuild_hyper(self):
        self._update_method_doc()
        self._clear_grid(self.hyper_grid)
        self.hyper_edits = {}
        params = self._method_params_for(self._kind(), self._method())
        if not params:
            self.hyper_grid.addWidget(_hint("(no method parameters)"), 0, 0)
            return
        knob_docs = self._docs("knobs")
        # long lists (a trainer's knobs) flow into up to 3 label/edit column pairs
        ncols = 1 if len(params) <= 8 else 3
        per_col = math.ceil(len(params) / ncols)
        for i, (pname, typ, default) in enumerate(params):
            row, col = i % per_col, 2 * (i // per_col)
            lab = QtWidgets.QLabel(pname)
            self.hyper_grid.addWidget(lab, row, col)
            e = QtWidgets.QLineEdit()
            e.setFixedWidth(150 if typ is str else 110)
            if default is not None:
                e.setPlaceholderText(str(default))
            dflt = (f"default: {default!r}" if default == ""
                    else f"default: {default}" if default is not None else "")
            tip = "\n\n".join(t for t in (knob_docs.get(pname, ""), dflt) if t)
            lab.setToolTip(tip)
            e.setToolTip(tip)
            self.hyper_grid.addWidget(e, row, col + 1)
            self.hyper_edits[pname] = e
        self.hyper_grid.setColumnStretch(2 * ncols, 1)

    def _rebuild_tolerances(self):
        self._clear_grid(self.tol_grid)
        self.tol_edits = {}
        fields = self._tolerance_fields(self._kind())
        if not fields:
            self.tol_grid.addWidget(_hint("(none for this kind)"), 0, 0)
            return
        tol_docs = self._docs("tolerances")
        for i, (tname, _typ) in enumerate(fields):
            lab = QtWidgets.QLabel(tname)
            self.tol_grid.addWidget(lab, i, 0)
            e = QtWidgets.QLineEdit()
            e.setFixedWidth(110)
            if tol_docs.get(tname):
                lab.setToolTip(tol_docs[tname])
                e.setToolTip(tol_docs[tname])
            self.tol_grid.addWidget(e, i, 1)
            self.tol_edits[tname] = e
        self.tol_grid.setColumnStretch(2, 1)

    def _rebuild_params(self):
        t = self.params_table
        self.param_defaults = (self.adapter.fittable(self._kind())
                               if hasattr(self.adapter, "fittable")
                               else self.adapter.registry.fittable(self._kind()))
        names = sorted(self.param_defaults)
        t.setRowCount(0)
        t.setRowCount(len(names))
        self.param_rows = {}
        ro = Qt.ItemIsSelectable | Qt.ItemIsEnabled
        for i, name in enumerate(names):
            spec = self.param_defaults[name]
            lo, hi = spec.get("range", [0.0, 1.0])
            step = spec.get("grid_step", "")
            sel = QtWidgets.QTableWidgetItem()
            sel.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            sel.setCheckState(Qt.Unchecked)
            t.setItem(i, 0, sel)
            nm = QtWidgets.QTableWidgetItem(name)
            nm.setFlags(ro)
            doc = self._doc_for(name)
            if doc:
                nm.setToolTip(doc)
            t.setItem(i, 1, nm)
            dv = QtWidgets.QTableWidgetItem(f"{self._default_value(name):g}")
            dv.setFlags(ro)
            dv.setForeground(QtGui.QBrush(QtGui.QColor("#335577")))
            t.setItem(i, 2, dv)
            for c, v in ((3, f"{lo:g}"), (4, f"{hi:g}"),
                         (5, f"{step:g}" if step != "" else "")):
                t.setItem(i, c, QtWidgets.QTableWidgetItem(v))
            self.param_rows[name] = i
        self._update_params_enabled()

    def _param_cell(self, name, col):
        it = self.params_table.item(self.param_rows[name], col)
        return it.text() if it is not None else ""

    def _param_selected(self, name):
        it = self.params_table.item(self.param_rows[name], 0)
        return it is not None and it.checkState() == Qt.Checked

    def _set_param_selected(self, name, on):
        self.params_table.item(self.param_rows[name], 0).setCheckState(
            Qt.Checked if on else Qt.Unchecked)

    def _set_param_cell(self, name, col, text):
        self.params_table.item(self.param_rows[name], col).setText(text)

    def _on_all_toggle(self):
        # USER click on the "fit ALL" checkbox. Switching it OFF pre-selects EVERY
        # param (so per-param mode starts equivalent to "all" — the user then just
        # deselects the few they don't want, instead of ticking dozens by hand).
        if not self.all_params_cb.isChecked():
            for name in self.param_rows:
                self._set_param_selected(name, True)
        self._update_params_enabled()

    def _update_params_enabled(self):
        # When "fit ALL" is on the individual rows are ignored (config uses "all").
        self.params_table.setEnabled(not self.all_params_cb.isChecked())

    # -- editor <-> config -------------------------------------------------
    def _editor_to_config(self):
        kind = self._kind()
        method = self._method()
        fit = {"method": method}
        if self.all_params_cb.isChecked():
            fit["params"] = "all"
        else:
            params = {}
            for name in self.param_rows:
                if not self._param_selected(name):
                    continue
                ov = {}
                d = self.param_defaults[name]
                lo, hi = _conv(self._param_cell(name, 3), float), \
                    _conv(self._param_cell(name, 4), float)
                step = _conv(self._param_cell(name, 5), float)
                dr = d.get("range")
                if lo is not None and hi is not None and (dr is None
                        or [lo, hi] != list(dr)):
                    ov["range"] = [lo, hi]
                if step is not None and step != d.get("grid_step"):
                    ov["grid_step"] = step
                params[name] = ov
            fit["params"] = params
        for pname, ptype, _d in self._method_params_for(kind, method):
            v = _conv(self.hyper_edits[pname].text(), ptype)
            if v is not None:
                fit[pname] = v
        if self.pca_cb.isChecked():
            fit["pca"] = True
        if self.cv_cb.isChecked():
            fit["cross_validate"] = True
        if self.cvfinal_cb.isChecked():
            fit["cv_final_fit"] = True
        ds = _conv(self.downsample_edit.text(), int)
        if ds is not None:
            fit["downsample"] = ds
        workers = _conv(self.workers_edit.text(), int)
        if workers is not None:
            fit["workers"] = workers
        tol = {}
        for tname, ttype in self._tolerance_fields(kind):
            v = _conv(self.tol_edits[tname].text(), ttype)
            if v is not None:
                tol[tname] = v
        if tol:
            fit["tolerances"] = tol
        return {"kind": kind, "rolls": self._selected_rolls(),
                "comment": self.comment_edit.text().strip(), "fit": fit}

    def _selected_rolls(self):
        ids = [self.roll_list.item(i).text() for i in range(self.roll_list.count())
               if self.roll_list.item(i).isSelected()]
        extra = self.roll_extra_edit.text().replace(",", " ").split()
        seen, out = set(), []
        for rid in ids + extra:
            if rid and rid not in seen:
                seen.add(rid)
                out.append(rid)
        return out

    def _load_config_into_editor(self, cfg, path=None):
        fit = cfg.get("fit", {}) or {}
        self.kind_cb.setCurrentText(cfg.get("kind", self.kinds[0]))
        self._on_kind_selected()
        self.method_cb.setCurrentText(
            fit.get("method", self._methods_for(self._kind())[0]))
        self._rebuild_hyper()
        self.comment_edit.setText(cfg.get("comment", ""))
        # params
        params = fit.get("params", "all")
        if params in ("all", "*"):
            self.all_params_cb.setChecked(True)
        else:
            self.all_params_cb.setChecked(False)
            for name, ov in (params or {}).items():
                if name not in self.param_rows:
                    continue
                self._set_param_selected(name, True)
                ov = ov or {}
                if "range" in ov:
                    self._set_param_cell(name, 3, f"{ov['range'][0]:g}")
                    self._set_param_cell(name, 4, f"{ov['range'][1]:g}")
                if "grid_step" in ov:
                    self._set_param_cell(name, 5, f"{ov['grid_step']:g}")
        self._update_params_enabled()
        # hyperparams
        for pname, e in self.hyper_edits.items():
            if pname in fit:
                e.setText(str(fit[pname]))
        # toggles
        self.pca_cb.setChecked(bool(fit.get("pca")))
        self.cv_cb.setChecked(bool(fit.get("cross_validate")))
        self.cvfinal_cb.setChecked(bool(fit.get("cv_final_fit")))
        self.downsample_edit.setText(str(fit["downsample"]) if fit.get("downsample")
                                     else "")
        self.workers_edit.setText(str(fit["workers"]) if fit.get("workers") is not None
                                  else "")
        # tolerances
        tol = fit.get("tolerances", {}) or {}
        for tname, e in self.tol_edits.items():
            e.setText(str(tol[tname]) if tname in tol else "")
        # rolls
        wanted = set(cfg.get("rolls") or [])
        for i in range(self.roll_list.count()):
            it = self.roll_list.item(i)
            it.setSelected(it.text() in wanted)
        extra = [r for r in (cfg.get("rolls") or []) if r not in self._roll_ids]
        self.roll_extra_edit.setText(" ".join(extra))
        # provenance
        self.current_config_path = Path(path) if path else None
        self.editor_path_lbl.setText(str(self.current_config_path) if path
                                     else "(unsaved)")

    # -- library actions ---------------------------------------------------
    def _refresh_library(self):
        rows = []
        if self.configs_dir.is_dir():
            for p in sorted(self.configs_dir.glob("*.json")):
                try:
                    cfg = json.loads(p.read_text())
                    kind = cfg.get("kind", "?")
                    method = (cfg.get("fit") or {}).get("method", "?")
                except Exception:     # noqa: BLE001
                    kind, method = "(bad json)", ""
                rows.append((str(p), p.name, (kind, method)))
        self.lib_tree.set_rows(rows)

    def _selected_config_path(self):
        iid = self.lib_tree.selected_iid()
        return Path(iid) if iid else None

    def _new_config(self):
        self.kind_cb.setCurrentText(self.kinds[0])
        self._on_kind_selected()
        self.method_cb.setCurrentText(self._methods_for(self._kind())[0])
        self._rebuild_hyper()
        self.comment_edit.setText("")
        self.all_params_cb.setChecked(True)
        self._update_params_enabled()
        self.pca_cb.setChecked(False)
        self.cv_cb.setChecked(False)
        self.cvfinal_cb.setChecked(False)
        self.downsample_edit.setText("")
        self.workers_edit.setText("")
        for e in self.tol_edits.values():
            e.setText("")
        self.roll_list.clearSelection()
        self.roll_extra_edit.setText("")
        self.current_config_path = None
        self.editor_path_lbl.setText("(unsaved)")

    def _edit_selected_config(self):
        p = self._selected_config_path()
        if not p:
            return
        try:
            cfg = json.loads(p.read_text())
        except Exception as ex:   # noqa: BLE001
            self._error("Load failed", ex)
            return
        self._load_config_into_editor(cfg, p)

    def _duplicate_selected_config(self):
        p = self._selected_config_path()
        if not p:
            return
        name, _f = QtWidgets.QFileDialog.getSaveFileName(
            self, "Duplicate config as", str(self.configs_dir / (p.stem + "_copy.json")),
            "config (*.json)")
        if not name:
            return
        Path(name).write_text(p.read_text())
        self._refresh_library()

    def _delete_selected_config(self):
        p = self._selected_config_path()
        if not p:
            return
        if QtWidgets.QMessageBox.question(self, "Delete", f"Delete {p.name}?") \
                == QtWidgets.QMessageBox.Yes:
            p.unlink(missing_ok=True)
            self._refresh_library()

    # -- save --------------------------------------------------------------
    def _write_config(self, path):
        try:
            cfg = self._editor_to_config()
        except ValueError as ex:
            self._error("Invalid value", ex)
            return False
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + "\n")
        self.current_config_path = path
        self.editor_path_lbl.setText(str(path))
        self._refresh_library()
        return True

    def _save(self):
        if self.current_config_path is None:
            return self._save_as()
        return self._write_config(self.current_config_path)

    def _save_as(self):
        name, _f = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save config as",
            str(self.configs_dir / f"{self._kind()}_{self._method()}.json"),
            "config (*.json)")
        if not name:
            return False
        if not name.lower().endswith(".json"):
            name += ".json"
        return self._write_config(name)

    def _is_editor_dirty(self):
        if self.current_config_path is None or not self.current_config_path.is_file():
            return True
        try:
            on_disk = json.loads(self.current_config_path.read_text())
            return self._editor_to_config() != on_disk
        except Exception:         # noqa: BLE001
            return True

    # =====================================================================
    # Queue tab
    # =====================================================================
    def _build_queue_tab(self, nb):
        tab = QtWidgets.QWidget()
        nb.addTab(tab, "Queue")
        tl = QtWidgets.QVBoxLayout(tab)
        ctl = QtWidgets.QHBoxLayout()
        ctl.addWidget(QtWidgets.QLabel("parallelism"))
        self.max_parallel = QtWidgets.QSpinBox()
        self.max_parallel.setRange(1, 16)
        self.max_parallel.setValue(2)
        ctl.addWidget(self.max_parallel)
        self.pause_btn = QtWidgets.QPushButton("Pause all")
        self.pause_btn.clicked.connect(self._toggle_pause)
        ctl.addWidget(self.pause_btn)
        for text, fn in (("Pause/Resume selected", self._pause_selected),
                         ("Stop selected", self._stop_selected),
                         ("Clear finished", self._clear_finished)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            ctl.addWidget(b)
        ctl.addStretch(1)
        tl.addLayout(ctl)

        pw = QtWidgets.QSplitter(Qt.Horizontal)
        tl.addWidget(pw, 1)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(_hint(FILTER_HINT))
        self.queue_tree = FilterTable(["config", "kind", "method", "status", "comment"],
                                      [200, 80, 120, 80, 260], multi=True,
                                      tooltip_cols=(4,))
        self.queue_tree.selection_changed.connect(self._on_job_select)
        self.queue_tree.itemDoubleClicked.connect(lambda *_a: self._on_queue_double())
        ll.addWidget(self.queue_tree, 1)
        pw.addWidget(left)

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(_bold("output (live stdout of the selected job)", 9))
        self.output_stack = QtWidgets.QStackedWidget()
        self.output_stack.addWidget(QtWidgets.QWidget())     # empty placeholder
        rl.addWidget(self.output_stack, 1)
        pw.addWidget(right)
        pw.setStretchFactor(0, 1)
        pw.setStretchFactor(1, 2)

    def _selected_jobs(self):
        out = []
        for iid in self.queue_tree.selected_iids():
            job = self.jobs.get(int(iid))
            if job is not None:
                out.append(job)
        return out

    def _pause_selected(self):
        """Toggle suspend on the SELECTED job(s) only: freeze a running one, thaw a
        paused one. (The 'Pause all' button does the whole queue.)"""
        for job in self._selected_jobs():
            if job.popen is None:
                continue
            if job.state == "running" and self._set_process_suspended(
                    job.popen.pid, True):
                job.state = "paused"
            elif job.state == "paused" and self._set_process_suspended(
                    job.popen.pid, False):
                job.state = "running"
        self._render_queue()

    def _toggle_pause(self):
        # Pause both HOLDS pending jobs AND suspends the running calibration
        # processes (so it visibly stops work, not just new starts); Resume continues.
        self.paused = not self.paused
        self.pause_btn.setText("Resume all" if self.paused else "Pause all")
        for job in list(self.running):
            if job.popen is None:
                continue
            if self.paused and job.state == "running":
                if self._set_process_suspended(job.popen.pid, True):
                    job.state = "paused"
            elif not self.paused and job.state == "paused":
                if self._set_process_suspended(job.popen.pid, False):
                    job.state = "running"
        self._render_queue()

    @staticmethod
    def _set_process_suspended(pid, suspend):
        """Freeze (suspend) or thaw (resume) a process. Windows has no SIGSTOP, so
        use ntdll NtSuspendProcess/NtResumeProcess; POSIX uses SIGSTOP/SIGCONT."""
        try:
            if os.name == "nt":
                import ctypes
                PROCESS_SUSPEND_RESUME = 0x0800
                h = ctypes.windll.kernel32.OpenProcess(
                    PROCESS_SUSPEND_RESUME, False, pid)
                if not h:
                    return False
                fn = (ctypes.windll.ntdll.NtSuspendProcess if suspend
                      else ctypes.windll.ntdll.NtResumeProcess)
                fn(h)
                ctypes.windll.kernel32.CloseHandle(h)
            else:
                os.kill(pid, signal.SIGSTOP if suspend else signal.SIGCONT)
            return True
        except Exception as ex:   # noqa: BLE001
            print(f"suspend/resume failed for pid {pid}: {ex}")
            return False

    def _add_job(self, config_path, name=None, temp=False):
        try:
            cfg = json.loads(Path(config_path).read_text())
        except Exception as ex:   # noqa: BLE001
            self._error("Bad config", ex)
            return
        self._job_seq += 1
        job = Job(self._job_seq, config_path, cfg.get("kind", "?"),
                  (cfg.get("fit") or {}).get("method", "none"),
                  name=name, temp=temp,
                  comment=(cfg.get("comment") or "").replace("\n", " "))
        t = QtWidgets.QPlainTextEdit()
        t.setReadOnly(True)
        t.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        t.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.output_stack.addWidget(t)
        job.text = t
        self.jobs[job.id] = job
        self.pending.append(job)
        self._render_queue()

    def _render_queue(self):
        rows = [(str(j.id), j.name, (j.kind, j.method, j.state, j.comment))
                for j in (self.jobs[jid] for jid in sorted(self.jobs))]
        self.queue_tree.set_rows(rows)

    def _refresh_job_row(self, job):
        self._render_queue()

    def _on_queue_double(self):
        """Double-clicking a FINISHED job jumps to Results and selects its session."""
        jobs = self._selected_jobs()
        if not jobs or not jobs[0].session_dir:
            return
        self._refresh_results()
        self.nb.setCurrentWidget(self._results_tab)
        iid = str(jobs[0].session_dir)
        if self.res_tree.exists(iid):
            self.res_tree.select(iid)
            self._show_report()

    def _on_job_select(self):
        jobs = self._selected_jobs()
        if not jobs or jobs[0].text is None:
            return
        self.output_stack.setCurrentWidget(jobs[0].text)

    # -- scheduler ---------------------------------------------------------
    def _pump(self):
        # drain each job's stdout queue into its text pane
        for job in list(self.jobs.values()):
            if job.text is None:
                continue
            try:
                while True:
                    line = job.q.get_nowait()
                    if line is None:
                        job.eof = True
                    else:
                        self._append_output(job, line)
            except queue.Empty:
                pass
        # reap finished
        for job in list(self.running):
            rc = job.popen.poll()
            if rc is not None and job.eof:
                self._finish_job(job, rc)
        # start pending up to the cap
        self._fill_slots()

    @staticmethod
    def _append_output(job, line):
        t = job.text
        cur = t.textCursor()
        cur.movePosition(QtGui.QTextCursor.End)
        cur.insertText(line)
        t.verticalScrollBar().setValue(t.verticalScrollBar().maximum())

    def _fill_slots(self):
        if self.paused:
            return
        while len(self.running) < max(1, self.max_parallel.value()) and self.pending:
            self._start_job(self.pending.pop(0))

    def _start_job(self, job):
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        job.start_time = time.time()
        # Snapshot this kind's existing sessions so we can attribute the NEW one to
        # this job even when several same-kind jobs run in parallel.
        job.pre_sessions = {str(p) for p in self._kind_sessions(job.kind)}
        try:
            job.popen = subprocess.Popen(
                [sys.executable, str(self.script_path), "--config",
                 str(job.config_path)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, cwd=str(self.script_path.parent),
                creationflags=flags,
                start_new_session=(os.name != "nt"))
        except Exception as ex:   # noqa: BLE001
            job.state = "failed"
            self._append_output(job, f"failed to launch: {ex}\n")
            self._refresh_job_row(job)
            return
        job.state = "running"
        self.running.add(job)
        self._refresh_job_row(job)
        threading.Thread(target=self._reader, args=(job,), daemon=True).start()

    @staticmethod
    def _reader(job):
        try:
            for line in job.popen.stdout:
                job.q.put(line)
        finally:
            try:
                job.popen.stdout.close()
            except Exception:     # noqa: BLE001
                pass
            job.q.put(None)

    def _finish_job(self, job, rc):
        self.running.discard(job)
        if job.state == "stopping":
            job.state = "stopped"
        elif rc == 0:
            job.state = "done"
            job.session_dir = self._resolve_session(job)
        else:
            job.state = "failed"
        self._refresh_job_row(job)
        self._refresh_results()

    def _kind_sessions(self, kind):
        """Session folders of exactly this kind (incl. its leave-one-roll-out
        `<kind>_cv` sessions). Compares the WHOLE tag — kind names share
        prefixes (inversion / inversion_nn), so a '*_<kind>*' glob would let an
        inversion job claim an inversion_nn session."""
        from common.calibration.runner import session_tag
        if not self.calib_dir.is_dir():
            return []
        return [d for d in self.calib_dir.iterdir()
                if session_tag(d.name) in (kind, f"{kind}_cv")]

    def _resolve_session(self, job):
        """The newest session dir for this kind that did NOT exist when the job
        started (so parallel same-kind jobs don't claim each other's sessions)."""
        pre = getattr(job, "pre_sessions", set())
        best = None
        for d in self._kind_sessions(job.kind):
            if str(d) in pre or not d.is_dir() or not (d / "config.json").is_file():
                continue
            if best is None or d.stat().st_mtime > best.stat().st_mtime:
                best = d
        return best

    # -- stop / clear ------------------------------------------------------
    def _stop_job(self, job):
        if job.state == "pending":
            if job in self.pending:
                self.pending.remove(job)
            job.state = "stopped"
            self._refresh_job_row(job)
            return
        if job.state not in ("running", "paused") or job.popen is None:
            return
        pid = job.popen.pid
        if job.state == "paused":               # thaw so it can be killed cleanly
            self._set_process_suspended(pid, False)
        job.state = "stopping"
        self._refresh_job_row(job)
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                               capture_output=True)
            else:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception as ex:   # noqa: BLE001
            print(f"stop failed for job {job.id}: {ex}")
            try:
                job.popen.terminate()
            except Exception:     # noqa: BLE001
                pass

    def _stop_selected(self):
        for job in self._selected_jobs():
            self._stop_job(job)

    def _clear_finished(self):
        for job in list(self.jobs.values()):
            if job.state in ("done", "failed", "stopped"):
                if job.text is not None:
                    self.output_stack.removeWidget(job.text)
                    job.text.deleteLater()
                    job.text = None
                self._cleanup_temp_config(job)
                del self.jobs[job.id]
        self._render_queue()

    @staticmethod
    def _cleanup_temp_config(job):
        if getattr(job, "temp", False):
            try:
                job.config_path.unlink(missing_ok=True)
            except Exception:     # noqa: BLE001
                pass

    # -- enqueue -----------------------------------------------------------
    def _enqueue_editor(self):
        # A clean, saved config is queued as-is (reproducible from a real file);
        # unsaved edits run as a one-off temp config (not added to the library).
        if self.current_config_path is not None and not self._is_editor_dirty():
            self._add_job(self.current_config_path)
        else:
            self._run_once_editor()

    def _run_once_editor(self):
        """Queue the CURRENT editor state (incl. unsaved changes) as a one-off:
        write it to a throwaway temp config and run that — nothing is saved to the
        library, and the temp file is deleted when the job is cleared / on close."""
        try:
            cfg = self._editor_to_config()
        except ValueError as ex:
            self._error("Invalid value", ex)
            return
        fd, path = tempfile.mkstemp(suffix=".json", prefix="calib_oneoff_")
        os.close(fd)
        Path(path).write_text(json.dumps(cfg, indent=2) + "\n")
        base = (self.current_config_path.stem if self.current_config_path
                else cfg["kind"])
        self._add_job(path, name=f"{base} (unsaved)", temp=True)

    # =====================================================================
    # Results tab
    # =====================================================================
    def _build_results_tab(self, nb):
        pw = QtWidgets.QSplitter(Qt.Horizontal)
        self._results_tab = pw
        nb.addTab(pw, "Results")
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        bar = QtWidgets.QHBoxLayout()
        for text, fn in (("Refresh", self._refresh_results),
                         ("Open folder", self._open_session_folder),
                         ("Review in debug UI", self._review_session)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addStretch(1)
        ll.addLayout(bar)
        ll.addWidget(_hint(FILTER_HINT))
        self.res_tree = FilterTable(["session", "kind", "objective", "wall_s", "comment"],
                                    [230, 80, 100, 80, 280], tooltip_cols=(4,))
        self.res_tree.selection_changed.connect(self._show_report)
        ll.addWidget(self.res_tree, 1)
        pw.addWidget(left)

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.addWidget(_bold("report.md", 9))
        self.report_view = _MarkdownView()
        rl.addWidget(self.report_view, 1)
        pw.addWidget(right)
        pw.setStretchFactor(0, 1)
        pw.setStretchFactor(1, 2)

    def _refresh_results(self):
        if not self.calib_dir.is_dir():
            self.res_tree.set_rows([])
            return
        rows = []
        for d in self.calib_dir.iterdir():
            cfgp = d / "config.json"
            resp = d / "results.json"
            if not (d.is_dir() and cfgp.is_file()):
                continue
            kind, obj, wall, comment = "?", "", "", ""
            try:
                cfg = json.loads(cfgp.read_text())
                kind = cfg.get("kind", "?")
                comment = (cfg.get("comment") or "").replace("\n", " ")
            except Exception:     # noqa: BLE001
                pass
            if resp.is_file():
                try:
                    res = json.loads(resp.read_text())
                    o = res.get("objective_final", res.get("mean_holdout_candidate"))
                    obj = f"{o:.4f}" if isinstance(o, (int, float)) else ""
                    wall = res.get("wall_seconds", "")
                except Exception:     # noqa: BLE001
                    pass
            rows.append((d.name, kind, obj, wall, comment, str(d)))
        table = [(path, name, (kind, obj, wall, comment))
                 for name, kind, obj, wall, comment, path in sorted(rows, reverse=True)]
        self.res_tree.set_rows(table)

    def _selected_session(self):
        iid = self.res_tree.selected_iid()
        return Path(iid) if iid else None

    def _show_report(self):
        d = self._selected_session()
        if not d:
            self.report_view.render("")
            return
        rp = d / "report.md"
        self.report_view.render(
            rp.read_text(encoding="utf-8") if rp.is_file() else "_(no report.md)_")

    def _open_session_folder(self):
        d = self._selected_session()
        if not d:
            return
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(d))):
            self._error("Open folder", f"Could not open {d}")

    def _review_session(self):
        d = self._selected_session()
        if not d:
            return
        try:
            subprocess.Popen([sys.executable, str(self.script_path),
                              "--review", str(d)], cwd=str(self.script_path.parent))
        except Exception as ex:   # noqa: BLE001
            self._error("Review", ex)

    # =====================================================================
    # Close
    # =====================================================================
    def closeEvent(self, ev):
        active = [j for j in self.jobs.values()
                  if j.state in ("running", "paused", "stopping")]
        if active and QtWidgets.QMessageBox.question(
                self, "Quit",
                f"{len(active)} calibration run(s) in progress. Stop them "
                "and quit? (no session is written for a stopped run)") \
                != QtWidgets.QMessageBox.Yes:
            ev.ignore()
            return
        for j in active:
            self._stop_job(j)
        for j in self.jobs.values():   # remove any one-off temp config files
            self._cleanup_temp_config(j)
        self._pump_timer.stop()
        ev.accept()
        # Close any open filter popups too, so the event loop can end.
        for w in QtWidgets.QApplication.topLevelWidgets():
            if w is not self and isinstance(w, QtWidgets.QDialog):
                w.close()


def run(adapter, script_path, configs_dir=None):
    """Launch the calibration manager for `adapter`, spawning `script_path`
    (the feature's run_calibration.py) per queued job."""
    if configs_dir is None:
        configs_dir = Path(adapter.calib_dir) / "configs"
    app = _ensure_app()
    win = CalibManagerUI(adapter, script_path, configs_dir)
    win.show()
    # Launched from darktable it would otherwise often sink behind darktable at
    # start. NOT owned by darktable: this long-lived window must be able to go
    # behind darktable when the user clicks darktable.
    from common.debug_ui_base import keep_in_front
    keep_in_front(win, own=False)
    app.exec()
