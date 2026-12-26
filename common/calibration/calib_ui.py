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
import re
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

from common.calibration import adopt
from common.calibration.runner import Choice
from common.calibration.schema import ref_label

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
    live distinct-value FILTER. Selection survives repopulation by iid.

    GROUPED mode: `set_rows([(iid, text, values, group_id), …], groups=[(group_id,
    label, tooltip), …])` shows each group as a bold, non-selectable header node
    (in the given order, with its row count — empty groups too, so e.g. every
    pipeline stage is visible) with its rows beneath; sort + filter apply inside
    the groups. Rows of an unlisted group go into extra groups at the end."""

    selection_changed = QtCore.Signal()

    def __init__(self, headers, widths, multi=False, tooltip_cols=(), parent=None):
        super().__init__(parent)
        self._headers = list(headers)
        self._tooltip_cols = set(tooltip_cols)
        self._natural = []
        self._rows = []
        self._groups = None       # [(gid, label, tooltip)] in grouped mode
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

    def set_rows(self, rows, groups=None):
        self._natural = [tuple(r) if len(r) == 4 else (r[0], r[1], r[2], None)
                         for r in rows]
        self._groups = list(groups) if groups is not None else None
        self.setRootIsDecorated(self._groups is not None)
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

    def _make_item(self, iid, text, values):
        cells = [str(c) for c in self._cells(text, values)]
        item = QtWidgets.QTreeWidgetItem(cells)
        item.setData(0, Qt.UserRole, iid)
        for c in self._tooltip_cols:
            if cells[c]:
                item.setToolTip(c, cells[c])
        self._items[iid] = item
        return item

    def _render(self):
        sel = set(self.selected_iids())
        self.blockSignals(True)
        try:
            self.clear()
            self._items = {}
            visible = [r for r in self._rows if self._passes(r[1], r[2])]
            if self._groups is None:
                for iid, text, values, _g in visible:
                    self.addTopLevelItem(self._make_item(iid, text, values))
            else:
                order = list(self._groups)
                known = {g[0] for g in order}
                for gid in sorted({r[3] for r in visible if r[3] not in known}, key=str):
                    order.append((gid, str(gid), ""))
                for gid, label, tip in order:
                    kids = [r for r in visible if r[3] == gid]
                    head = QtWidgets.QTreeWidgetItem([f"{label}   ({len(kids)})"])
                    head.setFlags(Qt.ItemIsEnabled)          # a header, not a row
                    font = head.font(0)
                    font.setBold(True)
                    head.setFont(0, font)
                    head.setBackground(0, QtGui.QBrush(QtGui.QColor("#dfe4ee")))
                    if tip:
                        head.setToolTip(0, tip)
                    self.addTopLevelItem(head)
                    head.setFirstColumnSpanned(True)
                    for iid, text, values, _g in kids:
                        head.addChild(self._make_item(iid, text, values))
                    head.setExpanded(True)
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
        return [it.data(0, Qt.UserRole) for it in self.selectedItems()
                if it.data(0, Qt.UserRole) is not None]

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
        for _iid, text, values, _g in self._rows:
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
    GT_POLL_S = 2.0      # Ground truth tab: folder-change check interval
    def __init__(self, adapter, script_path, configs_dir):
        super().__init__()
        self.adapter = adapter
        self.script_path = Path(script_path).resolve()
        self.configs_dir = Path(configs_dir)
        self.calib_dir = Path(adapter.calib_dir)
        self.kinds = (adapter.kinds() if hasattr(adapter, "kinds")
                      else list(adapter.evaluators))
        self.trainer_methods = getattr(adapter, "trainer_methods", {}) or {}
        # multi-session PIPELINE kinds (e.g. retrain_chain): own methods + params
        self.pipeline_methods = getattr(adapter, "pipeline_methods", {}) or {}
        self.stage_notes = getattr(adapter, "stage_notes", {}) or {}
        self.schema = getattr(adapter, "schema", None)
        # staged presets (presets/stages/<stage>/<name>.json) — schema support
        self._staged = hasattr(self.schema, "list_stage_presets")
        # can a session pick the preset it calibrates on (fit.base_preset)?
        try:
            self._base_default = adapter.base_preset()
        except Exception:     # noqa: BLE001
            self._base_default = None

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

        self._roll_ids_by_kind = {}
        self._roll_ids = self._discover_roll_ids()

        nb = QtWidgets.QTabWidget()
        self.nb = nb
        self.setCentralWidget(nb)
        self._build_config_tab(nb)
        self._build_queue_tab(nb)
        self._build_results_tab(nb)
        if self._staged:
            self._build_presets_tab(nb)
        # ground truth: only when the feature has an editor for it
        self._gt_editors = []          # [(Popen, roll id)] — refresh on exit
        try:
            self._gt_supported = self.adapter.gt_rolls() is not None \
                if hasattr(self.adapter, "gt_rolls") else False
        except Exception as ex:   # noqa: BLE001
            print(f"ground-truth rolls unavailable: {ex}")
            self._gt_supported = False
        if self._gt_supported:
            self._build_gt_tab(nb)
            self._refresh_gt()

        self._refresh_library()
        self._new_config()
        self._refresh_results()
        if self._staged:
            self._refresh_presets()

        self._pump_timer = QtCore.QTimer(self)
        self._pump_timer.timeout.connect(self._pump)
        self._pump_timer.start(150)

    # -- discovery ---------------------------------------------------------
    def _discover_roll_ids(self, kind=None):
        """Roll ids a kind calibrates on (cached per kind; kind None = the
        feature's default rolls)."""
        cache = self._roll_ids_by_kind
        if kind not in cache:
            try:
                rolls = (self.adapter.discover_rolls_for(kind) if kind
                         else self.adapter.discover_rolls())
                cache[kind] = [r["id"] for r in rolls]
            except Exception as ex:   # noqa: BLE001 — discovery is best-effort
                print(f"roll discovery failed: {ex}")
                cache[kind] = []
        return cache[kind]

    def _refresh_roll_list(self):
        """Show the current kind's rolls (some kinds have extra ground-truth
        rolls, e.g. film-base-only ones), keeping the selection."""
        ids = self._discover_roll_ids(self._kind())
        if ids == self._roll_ids:
            return
        keep = {it.text() for it in self.roll_list.selectedItems()}
        self._roll_ids = ids
        self.roll_list.clear()
        self.roll_list.addItems(ids)
        for i in range(self.roll_list.count()):
            it = self.roll_list.item(i)
            it.setSelected(it.text() in keep)

    # -- pipeline grouping ---------------------------------------------------
    def _stage_groups(self, kinds=None):
        """[(kind, header label, tooltip)] in pipeline order (= kinds() order):
        the group headers of the config library, the results and the stage
        presets, so each calibration sits under its place in the processing."""
        # numbered by PRESET STAGE: a trainer gets its `trainer_stage`'s number
        # (the stage's own kind, if any, keeps the plain number and the trainer a
        # letter: "4. inversion" / "4b. inversion_nn_direct"); a kind of no stage
        # (e.g. inversion_nn) gets the number of the kind before it plus a letter.
        # A RETIRED kind (`adapter.retired_kinds`) gets an unnumbered group at the
        # end so its old configs / sessions stay visible as history.
        all_groups = kinds is None
        kinds = list(kinds or self.kinds)
        # a PIPELINE kind (runs several stages' sessions) gets a group of its own,
        # unnumbered, above the stages
        pipes = [k for k in kinds if self._is_pipeline(k)]
        kinds = [k for k in kinds if k not in pipes]
        out = []
        for k in pipes:
            note = self.stage_notes.get(k, "")
            out.append((k, f"▶ {k}" + (f"  —  {note}" if note else ""), note))
        stages = getattr(self.schema, "GROUPS", {}) or {}
        if not any(k in stages for k in kinds):
            stages = kinds          # kinds aren't preset stages: plain 1, 2, 3…
        tstage = getattr(self.adapter, "trainer_stage", {}) or {}
        n, sub, cur = 0, 0, None
        for k in kinds:
            st = k if k in stages else tstage.get(k)
            if n == 0 or (st is not None and st != cur):
                n, sub, cur = n + 1, 0, st
                num = f"{n}"
            else:
                sub += 1
                num = f"{n}{chr(ord('a') + sub - 1)}"
            note = self.stage_notes.get(k, "")
            out.append((k, f"{num}. {k}" + (f"  —  {note}" if note else ""), note))
        if all_groups:
            for k, note in (getattr(self.adapter, "retired_kinds", {}) or {}).items():
                if k not in kinds:
                    out.append((k, f"✕ {k}  —  retired: {note}", note))
        return out

    def _preset_names(self):
        d = getattr(self.schema, "PRESETS_DIR", None)
        return sorted(p.stem for p in Path(d).glob("*.json")) if d and \
            Path(d).is_dir() else []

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

    def _is_pipeline(self, kind=None):
        return (kind or self._kind()) in self.pipeline_methods

    def _own_methods(self, kind):
        """A trainer's / pipeline's own {method: params}, else None."""
        return self.trainer_methods.get(kind) or self.pipeline_methods.get(kind)

    def _methods_for(self, kind):
        own = self._own_methods(kind)
        return list(own) if own else list(METHODS)

    def _method_params_for(self, kind, method):
        own = self._own_methods(kind)
        if own:
            return own.get(method, [])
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
        if (self._is_trainer(kind) or self._is_pipeline(kind)) \
                and section in ("methods", "knobs"):
            return dict(own)    # a trainer's / pipeline's methods/knobs are its own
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
        # the preset this run calibrates ON TOP OF (fit.base_preset): its values
        # for everything not being fitted — notably the UPSTREAM stages
        self.base_title = QtWidgets.QLabel("base preset")
        top.addWidget(self.base_title, 3, 0, Qt.AlignTop)
        self.base_cb = QtWidgets.QComboBox()
        self.base_cb.setToolTip(
            "The tuning preset this calibration runs on top of: every constant "
            "it doesn't fit comes from here — notably the stages BEFORE this one "
            "in the pipeline. Pick the preset with the upstream stages you've "
            "settled on, so the fitted stage is calibrated on them (its "
            "fitted_stage.json records which).")
        self.base_cb.currentIndexChanged.connect(lambda _i: self._update_base_hint())
        top.addWidget(self.base_cb, 3, 1, Qt.AlignTop)
        self.base_lbl = _hint("")
        self.base_lbl.setWordWrap(True)
        top.addWidget(self.base_lbl, 3, 2, 1, 2)
        for w in (self.base_title, self.base_cb, self.base_lbl):
            w.setVisible(self._base_default is not None)
        self._fill_base_presets()
        top.setColumnStretch(2, 1)
        body.addLayout(top)

        # method hyperparameters (rebuilt on method change)
        hy = QtWidgets.QGroupBox("method parameters")
        self.hyper_grid = QtWidgets.QGridLayout(hy)
        body.addWidget(hy)
        self._hyper_box = hy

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
        self._adv_box = adv

        # tolerances (kind-specific, rebuilt on kind change)
        tolf = QtWidgets.QGroupBox("tolerances")
        self.tol_grid = QtWidgets.QGridLayout(tolf)
        body.addWidget(tolf)
        self._tol_box = tolf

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
        self._roll_box = rollf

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
        self._params_box = pf
        # a pipeline kind (no fit of its own) shows only its method parameters:
        # keep the action bar at the bottom while the rest is hidden
        self._pipeline_spacer = QtWidgets.QWidget()
        body.addWidget(self._pipeline_spacer, 1)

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

    # -- editor: base preset ------------------------------------------------
    def _base_default_text(self):
        """The dropdown's first entry: what an empty fit.base_preset means for
        the current kind / method (adapter.default_base_label)."""
        fn = getattr(self.adapter, "default_base_label", None)
        try:
            label = fn(self._kind(), self._method()) if fn and hasattr(self, "method_cb") \
                else self._base_default
        except Exception:         # noqa: BLE001
            label = self._base_default
        return f"(default: {label})"

    def _update_base_default_label(self):
        if hasattr(self, "base_cb") and self.base_cb.count():
            self.base_cb.setItemText(0, self._base_default_text())

    def _fill_base_presets(self, keep=None):
        keep = self._base_value() if keep is None else keep
        self.base_cb.blockSignals(True)
        self.base_cb.clear()
        self.base_cb.addItem(self._base_default_text(), "")
        for n in self._preset_names():
            self.base_cb.addItem(n, n)
        if keep and self.base_cb.findData(keep) < 0:
            self.base_cb.addItem(keep, keep)        # e.g. a path from a config
        self.base_cb.setCurrentIndex(max(0, self.base_cb.findData(keep or "")))
        self.base_cb.blockSignals(False)
        self._update_base_hint()

    def _base_value(self):
        return (self.base_cb.currentData() or "") if hasattr(self, "base_cb") else ""

    def _update_base_hint(self):
        if not hasattr(self, "base_lbl") or self._base_default is None:
            return
        self._update_base_default_label()
        kind = self._kind()
        name = self._base_value()
        if not name:
            # an empty choice: the default the adapter names, when it is a preset
            try:
                fn = getattr(self.adapter, "default_base_label", None)
                label = fn(kind, self._method()) if fn else self._base_default
            except Exception:     # noqa: BLE001
                label = self._base_default
            # "darktable's active preset: X" -> X; any other wording -> the default
            name = (label.rsplit(": ", 1)[-1] if isinstance(label, str) and ": " in label
                    else self._base_default)
        try:
            _cfg, info = self.schema.load_with_info(name)
            stages = info["stages"]
            text = " · ".join(f"{s}: {ref_label(st)}" for s, st in stages.items())
            # the stage this run (re)fits: its own, or the one a trainer's model
            # belongs to (crop_nn -> crop)
            stage = kind if kind in stages else \
                (getattr(self.adapter, "trainer_stage", {}) or {}).get(kind)
            ups = self.schema.upstream_of(stage) if stage in stages else []
            if self._is_pipeline(kind):
                text += ("\nThe pipeline starts from this preset; each step then "
                         "trains on the preset the step before produced.")
            elif ups:
                text += (f"\nThis run {'trains' if self._is_trainer(kind) else 're-fits'} "
                         f"{stage}; it sees "
                         + ", ".join(f"{u} '{ref_label(stages[u])}'" for u in ups)
                         + " from this preset.")
            elif stage in getattr(self.schema, "INDEPENDENT", ()):
                text += (f"\nThis run {'trains' if self._is_trainer(kind) else 're-fits'} "
                         f"{stage}, which is independent of the stages before it: "
                         "it learns from the approved pictures, whatever made them.")
            for w in info["warnings"]:
                text += f"\n⚠ {w}"
        except Exception as ex:   # noqa: BLE001
            text = f"(can't read preset {name!r}: {ex})"
        self.base_lbl.setText(text)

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
        # a pipeline runs other configs: none of the fit's own panels apply
        pipe = self._is_pipeline()
        for w in (self._adv_box, self._tol_box, self._roll_box, self._params_box):
            w.setVisible(not pipe)
        self._pipeline_spacer.setVisible(pipe)
        self._hyper_box.setTitle("pipeline parameters" if pipe else "method parameters")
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
        self._update_base_hint()
        if hasattr(self, "roll_list"):
            self._refresh_roll_list()

    @staticmethod
    def _clear_grid(grid):
        while grid.count():
            item = grid.takeAt(0)
            w = item.widget()
            if w is not None:
                # hide NOW: deleteLater only runs once the event loop is back, and
                # until then the old panel would still paint under the new one
                w.hide()
                w.deleteLater()

    def _update_method_doc(self):
        self.method_doc_lbl.setText(self._docs("methods").get(self._method(), ""))

    def _hyper_params(self, kind=None, method=None):
        """The method parameters the panel shows: all but `base_preset`, which
        the base-preset dropdown above edits (fit.base_preset for every kind)."""
        params = self._method_params_for(kind or self._kind(), method or self._method())
        if self._base_default is None:
            return list(params)
        return [p for p in params if p[0] != "base_preset"]

    def _rebuild_hyper(self):
        self._update_method_doc()
        self._update_base_default_label()
        self._clear_grid(self.hyper_grid)
        self.hyper_edits = {}
        params = self._hyper_params()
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
            cell = None
            if isinstance(typ, Choice):
                e = QtWidgets.QComboBox()
                for value, label in typ.options():
                    e.addItem(str(label), value)
                if e.findData(default) >= 0:
                    e.setCurrentIndex(e.findData(default))
                e.setMinimumWidth(150)
                if getattr(typ, "link", None) == "config":
                    # the value names a config: a button to open it in the editor
                    cell = QtWidgets.QWidget()
                    hl = QtWidgets.QHBoxLayout(cell)
                    hl.setContentsMargins(0, 0, 0, 0)
                    hl.setSpacing(4)
                    hl.addWidget(e, 1)
                    go = QtWidgets.QPushButton("Open ▸")
                    go.setToolTip("Open the chosen config in the editor (and select "
                                  "it in the library)")
                    go.clicked.connect(
                        lambda _c=False, combo=e: self._jump_to_config(combo.currentData()))
                    hl.addWidget(go)
                    e.setObjectName(f"choice_{pname}")
                    go.setObjectName(f"open_{pname}")
            else:
                e = QtWidgets.QLineEdit()
                e.setFixedWidth(150 if typ is str else 110)
                if default is not None:
                    e.setPlaceholderText(str(default))
            dflt = (f"default: {default!r}" if default == ""
                    else f"default: {default}" if default is not None else "")
            tip = "\n\n".join(t for t in (knob_docs.get(pname, ""), dflt) if t)
            lab.setToolTip(tip)
            e.setToolTip(tip)
            self.hyper_grid.addWidget(cell or e, row, col + 1)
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
        if self._is_pipeline(kind):
            # a pipeline: its own parameters + the preset it starts from, nothing
            # of a single fit (params / toggles / tolerances / rolls)
            for pname, ptype, _d in self._hyper_params(kind, method):
                e = self.hyper_edits[pname]
                v = (e.currentData() if isinstance(ptype, Choice)
                     else _conv(e.text(), ptype))
                if v is not None and v != "":
                    fit[pname] = v
            if self._base_default is not None and self._base_value():
                fit["base_preset"] = self._base_value()
            return {"kind": kind, "rolls": [],
                    "comment": self.comment_edit.text().strip(), "fit": fit}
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
        for pname, ptype, _d in self._hyper_params(kind, method):
            e = self.hyper_edits[pname]
            v = (e.currentData() if isinstance(ptype, Choice)
                 else _conv(e.text(), ptype))
            if v is not None and v != "":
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
        if self._base_default is not None and self._base_value():
            fit["base_preset"] = self._base_value()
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
        kind = cfg.get("kind", self.kinds[0])
        if kind not in self.kinds:
            note = (getattr(self.adapter, "retired_kinds", {}) or {}).get(kind)
            QtWidgets.QMessageBox.information(
                None, "Config not editable",
                f"{Path(path).name if path else 'This config'}: kind '{kind}' "
                + (f"was retired — {note}. Its configs and sessions stay as "
                   "history; they can't be edited or run." if note
                   else "is unknown to this calibration."))
            return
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
            if pname not in fit:
                continue
            if isinstance(e, QtWidgets.QComboBox):
                i = e.findData(fit[pname])
                if i < 0:                 # a value the list doesn't offer (kept)
                    e.addItem(f"{fit[pname]} (not in the list)", fit[pname])
                    i = e.count() - 1
                e.setCurrentIndex(i)
            else:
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
        # base preset (every kind: fit.base_preset)
        if self._base_default is not None:
            self._fill_base_presets(keep=fit.get("base_preset") or "")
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
        self._mark_clean()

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
                rows.append((str(p), p.name, (kind, method), kind))
        self.lib_tree.set_rows(rows, groups=self._stage_groups())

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
        if self._base_default is not None:
            self._fill_base_presets(keep="")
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
        self._clean_state = cfg
        self._refresh_library()
        self.lib_tree.blockSignals(True)
        self.lib_tree.select(str(path))
        self.lib_tree.blockSignals(False)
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
        """Edited since the config was loaded / saved? Compared with the
        editor's own state at that moment (not the file: the editor writes some
        things differently — an empty value left out, params "all" — which would
        make every unchanged config look edited)."""
        if self.current_config_path is None or not self.current_config_path.is_file():
            return True
        try:
            return self._editor_to_config() != getattr(self, "_clean_state", None)
        except Exception:         # noqa: BLE001
            return True

    def _mark_clean(self):
        try:
            self._clean_state = self._editor_to_config()
        except Exception:         # noqa: BLE001
            self._clean_state = None

    def _jump_to_config(self, name):
        """Open config `name` (a file stem in configs/) in the editor and select it
        in the library — asking first when the editor holds unsaved edits."""
        if not name:
            return
        path = self.configs_dir / f"{name}.json"
        if not path.is_file():
            self._error("Open config", f"no config {path}")
            return
        if self._is_editor_dirty():
            what = (self.current_config_path.name if self.current_config_path
                    else "this new config")
            ans = QtWidgets.QMessageBox.question(
                self, "Unsaved changes",
                f"The editor has unsaved changes to {what}. Save them before opening "
                f"{path.name}?",
                QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard
                | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Save)
            if ans == QtWidgets.QMessageBox.Cancel:
                return
            if ans == QtWidgets.QMessageBox.Save and not self._save():
                return
        self.lib_tree.select(str(path))      # selecting it loads it
        if self.current_config_path != path:   # filtered out of the library view
            try:
                self._load_config_into_editor(json.loads(path.read_text()), path)
            except Exception as ex:   # noqa: BLE001
                self._error("Open config", ex)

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
        if cfg.get("kind") not in self.kinds:
            self._error("Can't run", f"kind '{cfg.get('kind')}' is not a "
                        "calibration kind (retired or unknown)")
            return
        self._job_seq += 1
        self._queue_job(Job(self._job_seq, config_path, cfg.get("kind", "?"),
                            (cfg.get("fit") or {}).get("method", "none"),
                            name=name, temp=temp,
                            comment=(cfg.get("comment") or "").replace("\n", " ")))

    def _queue_job(self, job):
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
        self._poll_gt_editors()
        self._poll_gt_folders()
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
            if self._is_pipeline(job.kind):   # a stopped chain still records itself
                job.session_dir = self._resolve_session(job)
        self._refresh_job_row(job)
        self._refresh_results()
        if self._is_pipeline(job.kind):   # a pipeline adopts / writes presets
            self._refresh_presets()
            if hasattr(self, "base_cb"):
                self._fill_base_presets()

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
    # Ground truth tab (adapter.gt_rolls / gt_edit_argv)
    # =====================================================================
    def _build_gt_tab(self, nb):
        pw = QtWidgets.QSplitter(Qt.Horizontal)
        self._gt_tab = pw
        nb.addTab(pw, "Ground truth")
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.addWidget(_bold("Ground-truth rolls"))
        ll.addWidget(_hint("Select a roll and Open in debug UI ▸ (or double-click it): "
                           "you edit its ground truth in place. " + FILTER_HINT))
        self.gt_tree = FilterTable(["roll", "ground truth for", "frames", "sessions"],
                                   [130, 190, 80, 70])
        self.gt_tree.selection_changed.connect(self._show_gt_roll)
        self.gt_tree.itemDoubleClicked.connect(lambda *_a: self._open_gt())
        ll.addWidget(self.gt_tree, 1)
        bar = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Refresh")
        b.setToolTip("Re-list the rolls + sessions. Also happens by itself while this "
                     "tab is shown, when a roll or session is saved meanwhile.")
        b.clicked.connect(self._refresh_gt)
        bar.addWidget(b)
        bar.addStretch(1)
        ll.addLayout(bar)
        pw.addWidget(left)

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        self.gt_title = _bold("", 11)
        rl.addWidget(self.gt_title)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("session"))
        self.gt_session_cb = QtWidgets.QComboBox()
        self.gt_session_cb.setToolTip(
            "Which session folder to open. The newest one is preselected: for what "
            "it reviewed it wins over the older ones. The text below describes the "
            "session picked here.")
        self.gt_session_cb.currentIndexChanged.connect(
            lambda _i: self._show_gt_detail())
        row.addWidget(self.gt_session_cb, 1)
        self.gt_open_btn = QtWidgets.QPushButton("Open in debug UI ▸")
        self.gt_open_btn.setToolTip(
            "Open this session in the debug UI. A saved session is read-only: the "
            "window edits a copy, and Ground truth → Save as new ground-truth "
            "session… keeps your changes as a new session (what you don't touch "
            "stays approved). Nothing is applied to darktable. This list refreshes "
            "when you close the debug UI.")
        self.gt_open_btn.clicked.connect(self._open_gt)
        row.addWidget(self.gt_open_btn)
        b = QtWidgets.QPushButton("Open folder")
        b.clicked.connect(self._open_gt_folder)
        row.addWidget(b)
        rl.addLayout(row)
        note = _hint("The opened session never changes. Closing with unsaved edits "
                     "asks: Save as new session / Discard / Cancel. A preset switch "
                     "keeps the approved picture (its values become your overrides).")
        note.setWordWrap(True)
        rl.addWidget(note)
        self.gt_detail = QtWidgets.QPlainTextEdit()
        self.gt_detail.setReadOnly(True)
        self.gt_detail.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.FixedFont))
        rl.addWidget(self.gt_detail, 1)
        pw.addWidget(right)
        pw.setSizes([520, 900])

    def _refresh_gt(self):
        if not getattr(self, "_gt_supported", False):
            return
        keep = self.gt_tree.selected_iid()
        keep_session = self.gt_session_cb.currentData()
        self._gt_sig = self._gt_signature()
        try:
            rolls = self.adapter.gt_rolls() or []
        except Exception as ex:   # noqa: BLE001
            self._error("Ground truth", ex)
            rolls = []
        self._gt_rolls = {r["dir"]: r for r in rolls}
        self.gt_tree.set_rows([(r["dir"], r["id"],
                                (r["gt"], r["frames"], len(r["sessions"])))
                               for r in rolls])
        if keep and self.gt_tree.exists(keep):
            self.gt_tree.select(keep)
        self._show_gt_roll(keep_session=keep_session)

    def _gt_signature(self):
        try:
            return (self.adapter.gt_signature()
                    if hasattr(self.adapter, "gt_signature") else None)
        except Exception:   # noqa: BLE001 — monitoring must never break the tab
            return None

    def _poll_gt_folders(self):
        """While the Ground truth tab is shown, re-list it when the folders
        changed (adapter.gt_signature) — e.g. a roll or session was saved from
        darktable's debug UI meanwhile. Checked at most every GT_POLL_S."""
        if not getattr(self, "_gt_supported", False):
            return
        if self.nb.currentWidget() is not self._gt_tab:
            return
        now = time.monotonic()
        if now - getattr(self, "_gt_polled", 0.0) < self.GT_POLL_S:
            return
        self._gt_polled = now
        sig = self._gt_signature()
        if sig is not None and sig != getattr(self, "_gt_sig", None):
            self._refresh_gt()

    def _selected_gt_roll(self):
        iid = self.gt_tree.selected_iid()
        return getattr(self, "_gt_rolls", {}).get(iid) if iid else None

    def _show_gt_roll(self, keep_session=None):
        r = self._selected_gt_roll()
        self.gt_session_cb.blockSignals(True)
        self.gt_session_cb.clear()
        self.gt_session_cb.blockSignals(False)
        if r is None:
            self.gt_title.setText("(select a roll)")
            self.gt_detail.setPlainText("")
            self.gt_open_btn.setEnabled(False)
            return
        self.gt_title.setText(f"Roll {r['id']}")
        self.gt_session_cb.blockSignals(True)
        for s in r["sessions"]:
            self.gt_session_cb.addItem(
                f"{s['name']}   [{s['reviewed']}]   {s['frames']} frames", s["dir"])
        idx = self.gt_session_cb.findData(keep_session) if keep_session else -1
        # the same session again after a refresh, else the newest
        self.gt_session_cb.setCurrentIndex(
            idx if idx >= 0 else self.gt_session_cb.count() - 1)
        self.gt_session_cb.blockSignals(False)
        self.gt_open_btn.setEnabled(bool(r["sessions"])
                                     and not r.get("no_tiffs"))
        self._show_gt_detail()

    def _show_gt_detail(self):
        """The picked session's own description (adapter.gt_session_info) above
        the roll's summary."""
        r = self._selected_gt_roll()
        if r is None:
            return
        info = None
        session = self.gt_session_cb.currentData()
        if session and hasattr(self.adapter, "gt_session_info"):
            try:
                info = self.adapter.gt_session_info(session)
            except Exception as ex:   # noqa: BLE001
                info = f"(could not read the session: {ex})"
        text = r["summary"] + (
            "" if r["sessions"] else "\n\n(no session to edit — save one from the "
            "debug UI: Ground truth → Save as ground-truth roll…)")
        if info:
            text = f"{info}\n\n── Roll {r['id']} " + "─" * 40 + "\n" + text
        self.gt_detail.setPlainText(text)

    def _open_gt(self):
        r = self._selected_gt_roll()
        session = self.gt_session_cb.currentData() if r else None
        if not session:
            return
        argv = self.adapter.gt_edit_argv(session)
        if not argv:
            return
        try:
            proc = subprocess.Popen([sys.executable, "-u", *argv],
                                    cwd=str(Path(argv[0]).parent))
        except Exception as ex:   # noqa: BLE001
            self._error("Open in debug UI", ex)
            return
        self._gt_editors.append((proc, r["id"]))

    def _open_gt_folder(self):
        r = self._selected_gt_roll()
        d = (self.gt_session_cb.currentData() if r else None) or (r or {}).get("dir")
        if d and not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(d))):
            self._error("Open folder", f"Could not open {d}")

    def _poll_gt_editors(self):
        """A debug UI opened from the Ground truth tab exited -> refresh the tab
        (its counts / film base may have changed)."""
        done = [e for e in getattr(self, "_gt_editors", []) if e[0].poll() is not None]
        if done:
            self._gt_editors = [e for e in self._gt_editors if e not in done]
            self._refresh_gt()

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
        buttons = [("Refresh", self._refresh_results, ""),
                   ("Open folder", self._open_session_folder, ""),
                   ("Review in debug UI", self._review_session, "")]
        if self._staged:
            buttons.append((
                "Adopt as stage preset…", self._adopt_stage,
                "Save this session's fitted STAGE (only its own constants) as "
                "presets/stages/<stage>/<name>.json, optionally with a preset that "
                "uses it on top of the session's base preset. A trainer session "
                "whose model a stage selects (e.g. crop_nn) also installs the "
                "model as presets/stages/<stage>/<name>/."))
        for text, fn, tip in buttons:
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            if tip:
                b.setToolTip(tip)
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
        table = [(path, name, (kind, obj, wall, comment), kind)
                 for name, kind, obj, wall, comment, path in sorted(rows, reverse=True)]
        self.res_tree.set_rows(table, groups=self._stage_groups())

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
            kind = json.loads((d / "config.json").read_text()).get("kind")
        except Exception:         # noqa: BLE001
            kind = None
        if self._is_pipeline(kind):
            QtWidgets.QMessageBox.information(
                self, "Review", f"A {kind} run has nothing of its own to review: its "
                "report lists the sessions it ran — select one of those and review "
                "it.")
            return
        try:
            subprocess.Popen([sys.executable, str(self.script_path),
                              "--review", str(d)], cwd=str(self.script_path.parent))
        except Exception as ex:   # noqa: BLE001
            self._error("Review", ex)

    # =====================================================================
    # Staged presets: adopt a session's stage, browse + compose presets
    # =====================================================================
    _NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

    def _ask_name(self, title, label, default):
        name, ok = QtWidgets.QInputDialog.getText(self, title, label, text=default)
        name = (name or "").strip()
        if not ok or not name:
            return None
        if not self._NAME_RE.fullmatch(name):
            self._error(title, f"{name!r}: use letters, digits, _ . - only")
            return None
        return name

    def _confirm_overwrite(self, path):
        return not Path(path).exists() or QtWidgets.QMessageBox.question(
            self, "Overwrite", f"{path} exists. Overwrite it?") \
            == QtWidgets.QMessageBox.Yes

    def _adopt_stage(self):
        """Selected session -> presets/stages/<stage>/<name>.json (+ optionally a
        preset = the session's base preset with this stage swapped in). A trainer
        session whose stage selects a MODEL (fitted_stage _meta.model_dir /
        model_field, e.g. crop_nn) also gets its model folder copied to
        presets/stages/<stage>/<name>/ and the stage pointed at it. The writing is
        common/calibration/adopt.py (shared with scripted pipelines)."""
        d = self._selected_session()
        if not d:
            return
        schema = self.schema
        try:
            kind, cfg = adopt.session_stage(schema, d, self.adapter)
        except Exception as ex:   # noqa: BLE001
            self._error("Adopt stage", ex)
            return
        name = self._ask_name("Adopt stage preset",
                              f"Name for the {kind} stage preset\n"
                              f"(presets/stages/{kind}/<name>.json):",
                              f"{kind}_{d.name[:10]}")
        if not name:
            return
        try:
            plan = adopt.plan_adopt(schema, d, name, self.adapter)
        except Exception as ex:   # noqa: BLE001
            self._error("Adopt stage", ex)
            return
        path = plan["path"]
        if not self._confirm_overwrite(path):
            return
        if plan["model_dst"] is not None and plan["model_dst"].exists() \
                and not self._confirm_overwrite(plan["model_dst"]):
            return
        try:
            adopt.apply_adopt(schema, plan)
        except Exception as ex:   # noqa: BLE001
            self._error("Adopt stage", ex)
            return
        self._refresh_presets()
        base = adopt.session_base_preset(cfg) or self._base_default
        if base and QtWidgets.QMessageBox.question(
                self, "Adopt stage",
                f"Saved {path.name} under presets/stages/{kind}/.\n\nAlso create a "
                f"preset that uses it — '{base}' with its {kind} stage replaced?") \
                == QtWidgets.QMessageBox.Yes:
            self._compose_from(base, {kind: name}, f"{base}__{name}")

    def _compose_from(self, base, swaps, default_name):
        """Write a new preset = `base`'s stages (references kept, inline stages
        copied inline) with `swaps` {stage: stage-preset name} applied."""
        schema = self.schema
        try:
            stages = adopt.composite_stages(schema, base, swaps)
        except Exception as ex:   # noqa: BLE001
            self._error("New preset", f"can't read base preset {base!r}: {ex}")
            return
        name = self._ask_name("New preset", "Name of the new preset "
                              "(presets/<name>.json):", default_name)
        if not name:
            return
        path = schema.preset_path(name)
        if not self._confirm_overwrite(path):
            return
        self._write_composite(stages, path)

    def _write_composite(self, stages, path):
        schema = self.schema
        try:
            info = adopt.write_composite(schema, stages, path)   # validates first
        except Exception as ex:   # noqa: BLE001
            self._error("New preset", ex)
            return
        self._refresh_presets()
        if hasattr(self, "base_cb"):
            self._fill_base_presets()
        msg = f"Wrote {path}.\n\n" + schema.describe(path)
        if info["warnings"]:
            msg += "\n\n⚠ " + "\n⚠ ".join(info["warnings"])
        QtWidgets.QMessageBox.information(self, "New preset", msg)

    # -- Presets tab ---------------------------------------------------------
    def _pipeline_stages(self):
        return list(getattr(self.schema, "PIPELINE", None) or self.schema.GROUPS)

    def _build_presets_tab(self, nb):
        pw = QtWidgets.QSplitter(Qt.Horizontal)
        nb.addTab(pw, "Presets")
        stages = self._pipeline_stages()

        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.addWidget(_bold("Stage presets — by place in the pipeline"))
        ll.addWidget(_hint(
            "presets/stages/<stage>/<name>.json: ONE stage's constants + where they "
            "came from. 'calibrated on' = the upstream stages the calibration "
            "saw; a preset that puts the stage on other upstream values gets a ⚠."))
        self.stage_tree = FilterTable(
            ["stage preset", "created", "from", "calibrated on", "used by"],
            [200, 90, 190, 200, 200], tooltip_cols=(2, 3, 4))
        self.stage_tree.selection_changed.connect(self._show_preset_detail)
        ll.addWidget(self.stage_tree, 1)
        pw.addWidget(left)

        right = QtWidgets.QSplitter(Qt.Vertical)
        top = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(top)
        tl.addWidget(_bold("Presets — one stage preset per stage"))
        tl.addWidget(_hint(
            "presets/<name>.json, what darktable / the debug-UI dropdown / a "
            "calibration's base preset select. A stage shown as 'inline' holds its "
            "values in the preset file itself."))
        self.preset_tree = FilterTable(["preset"] + stages + ["⚠"],
                                       [210] + [120] * len(stages) + [40])
        self.preset_tree.selection_changed.connect(self._show_preset_detail)
        tl.addWidget(self.preset_tree, 1)
        bar = QtWidgets.QHBoxLayout()
        for text, fn, tip in (
                ("Refresh", self._refresh_presets, ""),
                ("New preset…", self._new_composite,
                 "Pick a stage preset for every stage (starts from the selected "
                 "preset); upstream mismatches are flagged before you save."),
                ("Open presets folder", self._open_presets_folder, "")):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            if tip:
                b.setToolTip(tip)
            bar.addWidget(b)
        bar.addStretch(1)
        tl.addLayout(bar)
        right.addWidget(top)
        self.preset_detail = QtWidgets.QPlainTextEdit()
        self.preset_detail.setReadOnly(True)
        self.preset_detail.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.FixedFont))
        right.addWidget(self.preset_detail)
        right.setSizes([520, 380])
        pw.addWidget(right)
        pw.setSizes([760, 840])

    def _refresh_presets(self):
        if not self._staged or not hasattr(self, "preset_tree"):
            return
        schema = self.schema
        stages = self._pipeline_stages()
        presets, used_by = {}, {}
        for n in self._preset_names():
            try:
                presets[n] = schema.load_with_info(n)[1]
            except Exception as ex:   # noqa: BLE001
                presets[n] = {"error": str(ex)}
                continue
            for s, st in presets[n]["stages"].items():
                if st["ref"]:
                    used_by.setdefault((s, st["ref"]), []).append(n)
        rows = []
        for i, n in enumerate(sorted(presets)):
            inf = presets[n]
            if "error" in inf:
                rows.append((f"preset|{n}", n, ["?"] * len(stages) + ["error"]))
                continue
            refs = [ref_label(inf["stages"][s]) for s in stages]
            rows.append((f"preset|{n}", n,
                         refs + [str(len(inf["warnings"])) if inf["warnings"] else ""]))
        self.preset_tree.set_rows(rows)
        srows = []
        for s in stages:
            for name in schema.list_stage_presets(s):
                try:
                    _flat, meta = schema.read_stage(s, name)
                except Exception as ex:   # noqa: BLE001
                    srows.append((f"stage|{s}|{name}", name,
                                  ("", f"unreadable: {ex}", "", ""), s))
                    continue
                src = meta.get("session") or (
                    "split from " + ", ".join(Path(p).stem for p in meta["migrated_from"])
                    if meta.get("migrated_from") else "")
                ups = meta.get("upstream") or {}
                indep = s in getattr(schema, "INDEPENDENT", ())
                calibrated = (", ".join(f"{t}: {r.get('name')}" for t, r in ups.items())
                              if ups else ("— (independent of the stages before)"
                                           if indep and meta.get("session") else
                                           "— (first stage)" if not schema.upstream_of(s)
                                           and meta.get("session") else "not recorded"))
                srows.append((f"stage|{s}|{name}", name,
                              ((meta.get("adopted") or meta.get("created") or "")[:10],
                               src, calibrated,
                               ", ".join(used_by.get((s, name), [])) or "—"), s))
        groups = [g for g in self._stage_groups(stages)]
        self.stage_tree.set_rows(srows, groups=groups)
        self._presets_info = presets

    def _show_preset_detail(self):
        sender = self.sender()
        iid = sender.selected_iid() if isinstance(sender, FilterTable) else None
        if not iid:
            return
        schema = self.schema
        kind, *rest = iid.split("|")
        try:
            if kind == "preset":
                name = rest[0]
                _cfg, info = schema.load_with_info(name)
                lines = [f"preset {name}  ({info['path']})", ""]
                for s, st in info["stages"].items():
                    lines.append(f"  {s:12s} {ref_label(st):28s} "
                                 f"values {st['digest']}")
                lines.append("")
                lines += ([f"⚠ {w}" for w in info["warnings"]]
                          or ["no upstream mismatches"])
            else:
                s, name = rest
                flat, meta = schema.read_stage(s, name)
                lines = [f"{s} stage preset {name}  ({schema.stage_path(s, name)})", "",
                         "provenance:", json.dumps(meta, indent=2), "", "values:"]
                lines += [f"  {k} = {v}" for k, v in flat.items()]
        except Exception as ex:   # noqa: BLE001
            lines = [f"can't read: {ex}"]
        self.preset_detail.setPlainText("\n".join(lines))

    def _new_composite(self):
        schema = self.schema
        stages = self._pipeline_stages()
        sel = self.preset_tree.selected_iid()
        start = {}
        if sel and sel.startswith("preset|"):
            try:
                start = {s: st["ref"] for s, st in
                         schema.load_with_info(sel.split("|", 1)[1])[1]["stages"].items()}
            except Exception:     # noqa: BLE001
                start = {}
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("New preset")
        form = QtWidgets.QFormLayout(dlg)
        name_edit = QtWidgets.QLineEdit()
        form.addRow("name", name_edit)
        combos = {}
        not_set = "(not set)"
        may_omit = getattr(schema, "may_omit", lambda s: False)
        for s in stages:
            cb = QtWidgets.QComboBox()
            if may_omit(s):
                # an independent stage may be left out of the preset (no model)
                cb.addItem(not_set)
            cb.addItems(schema.list_stage_presets(s))
            if start.get(s):
                cb.setCurrentText(start[s])
            combos[s] = cb
            form.addRow(s, cb)
        warn = _hint("")
        warn.setWordWrap(True)
        form.addRow(warn)

        def refs():
            return {s: cb.currentText() for s, cb in combos.items()
                    if cb.currentText() != not_set}

        def check(*_a):
            if any(not v for v in refs().values()) or \
                    any(s not in refs() and not may_omit(s) for s in stages):
                warn.setText("every stage needs a stage preset")
                return
            try:
                _cfg, info = schema.resolve(refs())
                warn.setText("⚠ " + "\n⚠ ".join(info["warnings"]) if info["warnings"]
                             else "stages consistent with what they were calibrated on")
            except Exception as ex:   # noqa: BLE001
                warn.setText(f"invalid: {ex}")
        for cb in combos.values():
            cb.currentIndexChanged.connect(check)
        check()
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok
                                          | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        name = name_edit.text().strip()
        if not self._NAME_RE.fullmatch(name or ""):
            self._error("New preset", f"{name!r}: use letters, digits, _ . - only")
            return
        path = schema.preset_path(name)
        if self._confirm_overwrite(path):
            self._write_composite(refs(), path)

    def _open_presets_folder(self):
        d = getattr(self.schema, "PRESETS_DIR", None)
        if d and not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(d))):
            self._error("Open folder", f"Could not open {d}")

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
