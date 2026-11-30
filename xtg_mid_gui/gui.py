"""XTG analysis GUI for MID: two Jungfraus, pump/probe diamond diodes, one delay
per scan, upstream spectrometers, CRL pointing.  PyQt5 + pyqtgraph.

    python -m xtg_mid_gui --backend simulated --scans 101-149   # fake data for testing
    python -m xtg_mid_gui --proposal 11456 --scans 20-40       # real runs (default backend: extra_data)
"""
from __future__ import annotations

import csv
import os
import re
import sys
import time
import warnings

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from . import agipd
from . import delays as delay_file
from . import analysis as an
from . import compute, roidb, runtable, specfit, store, theme
from .backends import ScanData, load_many, make_backend, parse_scans
from .crop import OutsideCrop
from .config import PARAM_PRESETS, PRESET_DIR, PRESETS, Source, SourceConfig, config_for, mask_key_for
from .fitpage import FitPage
from .roicheck import RoiPositionWindow
from .rois import RoiPanel
from .widgets import ShrinkCombo, elastic, fit_to_screen

ALL_SCANS = "average of all used scans"


def json_dumps(x):
    import json
    return json.dumps(x, sort_keys=True)


# ---------------------------------------------------------------- small widgets
class Card(QtWidgets.QFrame):
    def __init__(self, title):
        super().__init__()
        self.setObjectName("card")
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 12)
        v.setSpacing(8)
        t = QtWidgets.QLabel(title.upper())
        t.setObjectName("cardTitle")
        v.addWidget(t)
        self.body = v

    def form(self):
        f = QtWidgets.QFormLayout()
        f.setHorizontalSpacing(10)
        f.setVerticalSpacing(6)
        self.body.addLayout(f)
        return f


def _label(text="", name=None, wrap=True):
    lab = QtWidgets.QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


def _spin(lo, hi, val, step, dec=2):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    return s


def _log_ticks(lo, hi, size, std_ticks):
    """Log-axis ticks (in log10 units) labelled at 1 x 10^n, plus 2 and 5 x 10^n when the
    axis spans few decades: pyqtgraph's default labels every 1..9 x 10^n, which overlap."""
    span = hi - lo
    mult = [1] if span > 4 else [1, 2, 5] if span > 0.7 else [1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9]
    vals = [v + np.log10(m) for v in range(int(np.floor(lo)), int(np.ceil(hi)) + 1) for m in mult]
    return [(None, [x for x in vals if lo <= x <= hi])]


def _scroll(page, vertical=True):
    """Page inside a frameless scroll area: its minimum size no longer sets the window's, so
    the window never grows past the screen; scroll bars appear only when it does not fit."""
    sa = QtWidgets.QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QtWidgets.QFrame.NoFrame)
    sa.setWidget(page)
    if not vertical:
        sa.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        sa.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        sa.setFixedHeight(page.sizeHint().height() + sa.horizontalScrollBar().sizeHint().height() // 2 + 2)
    return sa


def _glw():
    return theme.register_widget(pg.GraphicsLayoutWidget())


# ---------------------------------------------------------------- detector view
class ImagePane(QtWidgets.QWidget):
    """Title bar + image + colour bar, with colour map, log scale and full-page button."""

    def __init__(self, label, full_tip="Show only this detector, using the whole window (ROIs and settings are kept)"):
        super().__init__()
        v = self.vbox = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        top = self.top = QtWidgets.QHBoxLayout()
        t = _label(label, "appTitle", wrap=False)
        t.setStyleSheet("font-size: 14px;")
        top.addWidget(t)
        top.addStretch(1)
        top.addWidget(_label("image:", "muted", wrap=False))
        self.source = ShrinkCombo(220, 100)
        top.addWidget(self.source)
        self.b_home = QtWidgets.QPushButton("⌂")
        self.b_home.setToolTip("Home: whole image, and the colour scale back to the contrast-optimised\n"
                               "levels (background to just above the brightest features)")
        self.b_home.setFixedWidth(34)
        self.b_home.clicked.connect(self.home)
        top.addWidget(self.b_home)
        self.b_full = QtWidgets.QPushButton("⤢  Full page")
        self.b_full.setToolTip(full_tip)
        top.addWidget(self.b_full)
        v.addLayout(top)
        self.glw = _glw()
        self.plot = theme.style_plot(self.glw.addPlot(), x="column (px)", y="row (px)")
        self.plot.invertY(True)
        self.plot.setAspectLocked(True)
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        self.lut = pg.HistogramLUTItem(self.img)
        self.set_cmap(theme.DEFAULT_CMAP[theme.mode()])
        self.glw.addItem(self.lut)
        v.addWidget(self.glw, 3)
        self._first = True
        self._raw = None
        self._labels = []

    def set_cmap(self, name):
        self.lut.gradient.setColorMap(theme.colormap(name))   # also recolours the image

    log_scale = False

    def set_log(self, on):
        """Display only: log10 of the image (ROI sums always use linear counts)."""
        if bool(on) != self.log_scale:
            self.log_scale = bool(on)
            self._relevel = True
            if self._raw is not None:
                self.show_image(self._raw)

    @staticmethod
    def log_image(im):
        """log10(counts); values <= 0 are clipped to 1e-3 x the image maximum."""
        im = np.asarray(im, np.float32)
        top = np.nanmax(np.abs(im)) if np.isfinite(im).any() else 1.0
        return np.log10(np.clip(im, max(top, 1e-12) * 1e-3, None))

    def show_image(self, im):
        if im is None:
            self._raw = None
            self.img.clear()
            return
        self._raw = im
        shown = self.log_image(im) if self.log_scale else im
        relevel = self._first or getattr(self, "_relevel", False)
        self.img.setImage(shown, autoLevels=False)
        if relevel:
            self.auto_levels()
        if self._first:
            self.plot.autoRange()
        self._after_image(im)
        self._first = False

    @staticmethod
    def contrast_levels(im):
        """Colour levels for faint features: from the background (median - 2 noise widths) up to
        25 noise widths above it (at most the 99.5th percentile), so weak spots a few noise widths
        above the background are clearly visible and bright Bragg / hot pixels simply saturate."""
        v = np.asarray(im, float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return None
        med = np.median(v)
        noise = 1.4826 * np.median(np.abs(v - med))
        lo = max(float(np.percentile(v, 0.5)), med - 2 * noise)
        hi = float(np.percentile(v, 99.5))
        if noise > 0:
            hi = min(hi, med + 25 * noise)
        if hi <= lo:
            lo, hi = float(v.min()), float(v.max())
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    def auto_levels(self):
        im = self.img.image
        lv = None if im is None else self.contrast_levels(im)
        if lv is not None:
            self.img.setLevels(lv)
            self.lut.setLevels(*lv)
            self.lut.setHistogramRange(*lv, padding=0.1)
        self._relevel = False

    def home(self):
        """Back to the start: whole image in view, contrast-optimised colour levels."""
        self.auto_levels()
        self.plot.autoRange()

    def _after_image(self, im):
        pass

    def set_labels(self, items):
        """items = [(col, row, text)]: tile numbers drawn on the image."""
        for it in self._labels:
            self.plot.removeItem(it)
        self._labels = []
        for x, y, txt in items:
            it = pg.TextItem(txt, color=(255, 255, 255), anchor=(0, 0), fill=pg.mkBrush(0, 0, 0, 140))
            it.setPos(x + 2, y + 2)
            it.setZValue(20)
            self.plot.addItem(it)
            self._labels.append(it)


class DetectorView(ImagePane):
    """Scan-average image of one detector (Jungfrau, or the stacked AGIPD tiles) with
    its editable ROIs."""

    def __init__(self, det, label, on_change):
        super().__init__(label)
        self.det = det
        self.vbox.addWidget(_label("Drag a ROI to move it, drag its handles to resize / rotate. Double-click a "
                                   "name to rename it; click 'shape' to switch that ROI between ellipse and "
                                   "rectangle.", "muted"))
        self.panel = RoiPanel(det, label, self.plot.getViewBox())
        self.panel.changed.connect(on_change)
        self.vbox.addWidget(self.panel, 1)

    def _after_image(self, im):
        if self.panel.shape != im.shape or self._first:
            self.panel.shape = im.shape
            if not self.panel.rois:
                self.panel.defaults()


class MosaicView(ImagePane):
    """All AGIPD tiles (mean image per scan), laid out as on the detector and numbered.
    Click tiles to choose the ones analysed (with ROIs) in the second view."""
    tiles_applied = QtCore.Signal(list)

    def __init__(self, label, selected):
        super().__init__(label, "Show only the all-tiles view, using the whole window")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(_label("tiles to analyse:", "muted", wrap=False))
        self.ed_tiles = QtWidgets.QLineEdit(" ".join(map(str, selected)))
        self.ed_tiles.setToolTip("AGIPD tile numbers, e.g. '8 10 15' or '8-11'. Click a tile on the image to "
                                 "add / remove it, then Apply (re-reads the loaded scans).")
        self.ed_tiles.textChanged.connect(lambda *_: self._mark())
        row.addWidget(self.ed_tiles, 1)
        self.b_apply = QtWidgets.QPushButton("Apply")
        self.b_apply.clicked.connect(lambda: self.tiles_applied.emit(self.chosen()))
        row.addWidget(self.b_apply)
        self.vbox.addLayout(row)
        self.vbox.addWidget(_label("Mean of each tile per scan (no ROIs here). Click a tile to add or remove it from "
                                   "the analysed tiles, then Apply.", "muted"))
        self._rects = []
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        self.set_labels([(c0, r0, str(t)) for t, (r0, c0) in agipd.module_origins().items()])
        self._mark()

    def chosen(self):
        try:
            return agipd.parse_tiles(self.ed_tiles.text())
        except ValueError:
            return []

    def toggle_tile(self, t):
        cur = self.chosen()
        cur = [c for c in cur if c != t] if t in cur else cur + [t]      # keep the click order
        self.ed_tiles.setText(" ".join(map(str, cur)))

    def _clicked(self, ev):
        if ev.button() != QtCore.Qt.LeftButton:
            return
        p = self.plot.getViewBox().mapSceneToView(ev.scenePos())
        t = agipd.module_at(p.y(), p.x())
        if t is not None:
            self.toggle_tile(t)

    def _mark(self):
        for r in self._rects:
            self.plot.removeItem(r)
        self._rects = []
        mh, mw = agipd.module_size()
        for t in self.chosen():
            r0, c0 = agipd.module_origins()[t]
            rect = QtWidgets.QGraphicsRectItem(c0 - 1, r0 - 1, mw + 2, mh + 2)
            rect.setPen(pg.mkPen(theme.PUMP, width=2.5))
            rect.setZValue(15)
            self.plot.addItem(rect)
            self._rects.append(rect)


# ---------------------------------------------------------------- main window
class XTGMidWindow(QtWidgets.QMainWindow):
    last = None          # the window after a proposal switch (keeps it alive)

    def __init__(self, cfg: SourceConfig | None = None, backend="simulated", sim_kw=None):
        super().__init__()
        self.cfg = cfg or SourceConfig()
        self.backend_kind = backend
        self.sim_kw = sim_kw or {}
        self.backend = make_backend(backend, self.cfg, **(self.sim_kw if backend == "simulated" else {}))
        self.scans: dict[int, ScanData] = {}
        self._stale: set = set()
        self.use: dict[int, bool] = {}
        self.keep: dict[int, np.ndarray] = {}
        self._cache: dict = {}
        self.series: dict = {}
        self.setWindowTitle("XTG @ MID - scan analysis")
        fit_to_screen(self, 1560, 960)
        self._timer = QtCore.QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self.recompute)
        self._build()
        for cb in self.findChildren(QtWidgets.QComboBox):   # macOS: styled popups need a list view to show items
            cb.setView(QtWidgets.QListView())
        self._update_placeholder_pill()
        self._roi_timer = QtCore.QTimer(self, singleShot=True, interval=1500)
        self._roi_timer.timeout.connect(self.save_rois)
        for v in self.views.values():
            v.panel.changed.connect(self._roi_timer.start)
        self._restore_rois()

    # ============================================================ layout
    def _build(self):
        root = QtWidgets.QWidget(objectName="root")
        self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(10, 8, 10, 6)
        head = QtWidgets.QWidget()
        head.setLayout(self._build_header())
        outer.addWidget(_scroll(head, vertical=False))     # a narrow screen scrolls the header, never widens the window
        split = self.main_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.sidebar = self._build_sidebar()
        split.addWidget(self.sidebar)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(_scroll(self._build_detectors()), "Detectors && ROIs")
        self.tabs.addTab(_scroll(self._build_delay()), "Delay series")
        self.tabs.addTab(_scroll(self._build_corr()), "Correlations")
        self.tabs.addTab(_scroll(self._build_spec()), "Spectrometers && XGM" if self.spec_mode() == "monitors" else
                         ("Upstream spectrometer" if len(self.cfg.spectrometers) == 1 else "Upstream spectrometers"))
        self.spec_tab = 3
        self.tabs.addTab(_scroll(self._build_crl()), "CRL pointing")
        self.crl_tab = 4
        self.fit_page = FitPage(self)
        self.tabs.addTab(_scroll(self.fit_page), "Fitting")
        self.fit_tab = 5
        self.tabs.addTab(_scroll(self._build_param()), "Parameter scan")
        self.param_tab = 6
        self.tabs.addTab(_scroll(self._build_prof()), "ROI profiles")
        self.prof_tab = 7
        self.tabs.currentChanged.connect(lambda i: self._draw_prof() if i == self.prof_tab else None)
        split.addWidget(self.tabs)
        split.setStretchFactor(1, 1)
        split.setSizes([280, 1280])
        outer.addWidget(split, 1)
        self.setStatusBar(QtWidgets.QStatusBar())
        self.set_crl_visible(self.cfg.crl_enabled)
        self.set_spec_visible(self.cfg.spec_enabled)
        self.set_param_visible(self.cfg.param_enabled)

    def _build_header(self):
        h = QtWidgets.QHBoxLayout()
        h.addWidget(_label("XTG @ MID", "appTitle", wrap=False))
        if self.cfg.overview_detector()[1] is not None:
            what = f"p{self.cfg.proposal} · AGIPD tiles · HIREX / DES · XGM"
        else:
            nd, ns = len(self.cfg.image_detectors()), len(self.cfg.spectrometers)
            what = f"p{self.cfg.proposal or '?'} · {nd} detectors · diamond diodes · {ns} spectrometer{'s' * (ns != 1)}"
        h.addWidget(elastic(_label("  " + what, "muted", wrap=False)), 1)
        self.pills = {k: _label("", "pill", wrap=False) for k in ("scans", "delays", "shots", "memory", "backend")}
        for p in self.pills.values():
            h.addWidget(p)
        self.pill_ph = _label("", "tbc", wrap=False)
        h.addWidget(self.pill_ph)
        self.pill_cells = _label("", "tbc", wrap=False)          # Jungfrau not in single-cell mode
        self.pill_cells.setVisible(False)
        h.addWidget(self.pill_cells)
        self.b_crl = QtWidgets.QPushButton("CRL page")
        self.b_crl.setCheckable(True)
        self.b_crl.setToolTip("Show / hide the CRL beam-pointing page")
        self.b_crl.toggled.connect(self.set_crl_visible)
        self.b_spec = QtWidgets.QPushButton("Spectrometers")
        self.b_spec.setCheckable(True)
        self.b_spec.setToolTip("Show / hide the upstream spectrometer page")
        self.b_spec.toggled.connect(self.set_spec_visible)
        self.b_param = QtWidgets.QPushButton("Param scan")
        self.b_param.setCheckable(True)
        self.b_param.setToolTip("Show / hide the page that plots the ROI signal against a scanned parameter\n"
                                "(sample rotation, grating-sample distance, temperature ...), read from the\n"
                                "source you type there; works within one run and across several runs")
        self.b_param.toggled.connect(self.set_param_visible)
        h.addWidget(self.b_param)
        self.b_pos = QtWidgets.QPushButton("ROI position")
        self.b_pos.setCheckable(True)
        self.b_pos.setToolTip("Open / close a window that checks where the intensity sits inside a ROI:\n"
                              "centre of mass or brightest pixel (x and y), shot by shot or per run")
        self.b_pos.toggled.connect(self.set_pos_window)
        h.addWidget(self.b_pos)
        h.addWidget(self.b_spec)
        h.addWidget(self.b_crl)
        self.b_theme = QtWidgets.QPushButton()
        self.b_theme.clicked.connect(self.toggle_theme)
        h.addWidget(self.b_theme)
        self._theme_text()
        return h

    def _build_sidebar(self):
        side = QtWidgets.QWidget(objectName="sidebar")
        v = QtWidgets.QVBoxLayout(side)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(10)

        c = Card("Data")
        f = c.form()
        self.cmb_backend = ShrinkCombo(120, 70)
        self.cmb_backend.addItems(["simulated", "extra_data"])
        self.cmb_backend.setCurrentText(self.backend_kind)
        self.cmb_backend.currentTextChanged.connect(self._backend_changed)
        f.addRow("backend", self.cmb_backend)
        prow = QtWidgets.QHBoxLayout()
        self.cmb_preset = ShrinkCombo(140, 70)
        for k, txt in PRESETS.items():
            self.cmb_preset.addItem(txt, k)
        self.cmb_preset.setCurrentIndex(max(self.cmb_preset.findData(self.cfg.preset), 0))
        self.cmb_preset.setToolTip("7016: AGIPD tiles, HIREX / DES spectrometers, XGM (Sources_7016.yaml)\n"
                                   "11456: Jungfraus, diamond diodes, one upstream spectrometer (Sources_11456.yaml)\n"
                                   "custom: any proposal number, sources from a YAML file you choose")
        self.cmb_preset.activated.connect(self._preset_chosen)
        prow.addWidget(self.cmb_preset, 1)
        self.sp_prop = QtWidgets.QSpinBox()
        self.sp_prop.setRange(0, 999999)
        self.sp_prop.setValue(self.cfg.proposal)
        self.sp_prop.setEnabled(self.cfg.preset == "custom")
        self.sp_prop.setToolTip("proposal number (editable for 'custom')")
        prow.addWidget(self.sp_prop)
        f.addRow("proposal", prow)
        src = getattr(self.cfg, "_source_file", "") or "built-in defaults"
        self.lbl_cfgfile = elastic(_label(f"sources: {os.path.basename(str(src)) or src}", "muted", wrap=False))
        self.lbl_cfgfile.setToolTip(str(src))
        f.addRow(self.lbl_cfgfile)
        sims = getattr(self.backend, "scans", lambda: [])()
        self.ed_scans = QtWidgets.QLineEdit(f"{min(sims)}-{max(sims)}" if sims else "")
        self.ed_scans.setToolTip("run numbers in any order, with gaps and ranges, e.g. '92, 96, 94, 95' or '95 96 98-99'")
        f.addRow("scans", self.ed_scans)
        row = QtWidgets.QHBoxLayout()
        b_load = QtWidgets.QPushButton("Load", objectName="primary")
        b_load.setToolTip("replace the loaded scans")
        b_add = QtWidgets.QPushButton("Add")
        b_add.setToolTip("append these scans to the delay series")
        b_src = QtWidgets.QPushButton("Sources")
        b_load.clicked.connect(lambda: self.load(parse_scans(self.ed_scans.text()), append=False))
        b_add.clicked.connect(lambda: self.load(parse_scans(self.ed_scans.text()), append=True))
        b_src.clicked.connect(self._show_sources)
        for b in (b_load, b_add, b_src):
            row.addWidget(b)
        c.body.addLayout(row)
        self.cb_mask = QtWidgets.QCheckBox("bad-pixel masks")
        self.cb_mask.setChecked(bool(getattr(self.cfg, "apply_mask", True)))
        self.cb_mask.setToolTip("Set pixels flagged in the detector / spectrometer mask (e.g. AGIPD image.mask,\n"
                                "HIREX data.mask; mask > 0) to NaN so they are left out of every sum and mean.\n"
                                "Config: apply_mask, and mask_key per detector / spectrometer.\n"
                                "Changing it reads the loaded scans again.")
        self.cb_mask.toggled.connect(self._mask_toggled)
        c.body.addWidget(self.cb_mask)
        self.cb_mask_pt = QtWidgets.QCheckBox("mask every frame (slow)")
        self.cb_mask_pt.setChecked(bool(getattr(self.cfg, "mask_per_train", False)))
        self.cb_mask_pt.setToolTip("Off (fast): the mask is read once per run, from its first trains, and a pixel\n"
                                   "flagged in more than half of those frames is left out everywhere.\n"
                                   "On: the mask of every frame is read and applied (about twice the reading time).\n"
                                   "Changing it reads the loaded scans again.")
        self.cb_mask_pt.toggled.connect(self._mask_pt_toggled)
        c.body.addWidget(self.cb_mask_pt)
        b_mask = QtWidgets.QPushButton("Re-read masks")
        b_mask.setToolTip("The masks are read once for the experiment and kept in masks_<proposal>.npz in\n"
                          "the start folder. This deletes that file and reads the loaded scans again.")
        b_mask.clicked.connect(self._mask_reread)
        c.body.addWidget(b_mask)
        self.cb_phot = QtWidgets.QCheckBox("photonize Jungfraus")
        self.cb_phot.setChecked(bool(getattr(self.cfg, "photonize", False)))
        self.cb_phot.setToolTip("Per frame, before averaging: values < 0 -> NaN, the others -> round(value / photon energy),\n"
                                "so the Jungfrau images and ROI sums are in photons (corrected data must be in keV).\n"
                                "Photon energy: the undulator setting (config photon_energy, default\n"
                                "MID_XTD1_UND/DOOCS/ENERGY / actualPosition.value), or photon_energy_keV if > 0.\n"
                                "Changing it reads the loaded scans again.")
        self.cb_phot.toggled.connect(self._photonize_toggled)
        c.body.addWidget(self.cb_phot)
        self.cb_dets = {}
        if len(self.cfg.image_detectors()) > 1:
            drow = QtWidgets.QVBoxLayout()
            drow.addWidget(_label("detectors used", "muted", wrap=False))
            for det, d in self.cfg.image_detectors().items():
                cb = QtWidgets.QCheckBox(d.label)
                cb.setChecked(self.cfg.active(det))
                cb.setToolTip("Read, analyse and export this detector. Untick a detector that is not used\n"
                              "in these runs (it is then not read at all). Changing it reads the scans again\n"
                              "(from the cache where possible).")
                cb.toggled.connect(lambda on, det=det: self.set_detector_used(det, on))
                self.cb_dets[det] = cb
                drow.addWidget(cb)
            c.body.addLayout(drow)
        v.addWidget(c)

        c = Card("Scans")
        orow = QtWidgets.QHBoxLayout()
        orow.addWidget(_label("order by", "muted", wrap=False))
        self.cmb_order = ShrinkCombo(120, 70)
        self.cmb_order.addItems(["delay", "run number", "as typed"])
        self.cmb_order.setToolTip("order of the rows in this table (the delay series is always sorted by delay)")
        self.cmb_order.currentTextChanged.connect(lambda *_: self._fill_scan_table())
        orow.addWidget(self.cmb_order, 1)
        c.body.addLayout(orow)
        rrow = QtWidgets.QHBoxLayout()
        rrow.addWidget(_label("reference", "muted", wrap=False))
        self.cmb_ref = ShrinkCombo(120, 70)
        self.cmb_ref.setToolTip("The only run whose images are all kept in memory: place the ROIs on it.\n"
                                "The other runs are read in pieces and only their numbers are kept\n"
                                "(ROI signals, peak positions, run average image), a few MB per run.")
        self.cmb_ref.activated.connect(lambda *_: self.set_reference(self.cmb_ref.currentData()))
        rrow.addWidget(self.cmb_ref, 1)
        c.body.addLayout(rrow)
        self.b_recalc = QtWidgets.QPushButton("", objectName="primary")
        self.b_recalc.setToolTip("The ROIs changed: read the other runs again to get their numbers for the new ROIs")
        self.b_recalc.clicked.connect(self.recalc_stale)
        self.b_recalc.setVisible(False)
        c.body.addWidget(self.b_recalc)
        rrow = QtWidgets.QHBoxLayout()
        rrow.addWidget(_label("ROIs of run", "muted", wrap=False))
        self.cmb_roirun = ShrinkCombo(90, 60)
        self.cmb_roirun.setToolTip("ROIs are saved per run in rois_<proposal>.json (start folder) every time\n"
                                   "they change; the last ones come back when the GUI starts.\n"
                                   "Pick a run and press 'Use' to put back the ROIs that run was analysed with.")
        rrow.addWidget(self.cmb_roirun, 1)
        b_roiuse = QtWidgets.QPushButton("Use")
        b_roiuse.clicked.connect(lambda: self.use_rois_of_run(self.cmb_roirun.currentData()))
        rrow.addWidget(b_roiuse)
        c.body.addLayout(rrow)
        b_roifile = QtWidgets.QPushButton("ROIs from file…")
        b_roifile.setToolTip("Put back the ROIs (and AGIPD tiles) stored in an exported .h5 file or a ROI .json file")
        b_roifile.clicked.connect(lambda: self.rois_from_file())
        c.body.addWidget(b_roifile)
        self.tbl = QtWidgets.QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["", "run", "delay fs", "shots", "kept"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        self.tbl.setMinimumHeight(230)
        self.tbl.itemChanged.connect(self._scan_item_changed)
        c.body.addWidget(self.tbl)
        self.lbl_delays = _label("", "muted")
        c.body.addWidget(self.lbl_delays)
        self._update_delay_label()
        v.addWidget(c)

        c = Card("Shots & normalisation")
        f = c.form()
        self.sp_mad = _spin(0, 50, 5, 0.5, 1)
        self.sp_mad.setToolTip("per-scan median/MAD cut on both diodes (0 = off)")
        self.sp_min = _spin(0, 1, 0.1, 0.05, 2)
        self.sp_min.setToolTip("drop shots with a diode below this fraction of its median (X-rays off)")
        self.cmb_norm = ShrinkCombo(140, 80)
        self.cmb_norm.addItems(list(an.NORMALISERS))
        self.cmb_norm.setCurrentText("pump^2 x probe")
        self.cb_pos = QtWidgets.QCheckBox("drop diode ≤")
        self.cb_pos.setChecked(True)
        self.cb_pos.setToolTip("Drop shots where the pump or the probe diode is at or below this value.\n"
                               "Untick for monitors that can be negative (offset, negative-going signal,\n"
                               "spectrometer integral after baseline subtraction)")
        self.cb_pos.toggled.connect(self._schedule)
        self.sp_pos = _spin(-1e6, 1e6, 0, 0.1, 3)
        self.sp_pos.setMinimumWidth(60)
        self.sp_pos.setMaximumWidth(90)
        self.sp_pos.setToolTip("diode threshold, in the diode's own units (0 = drop non-positive shots)")
        self.sp_pos.valueChanged.connect(self._schedule)
        self.cb_pos.toggled.connect(self.sp_pos.setEnabled)
        pos_row = QtWidgets.QHBoxLayout()
        pos_row.setContentsMargins(0, 0, 0, 0)
        pos_row.addWidget(self.cb_pos)
        pos_row.addWidget(self.sp_pos)
        pos_row.addStretch(1)
        f.addRow("MAD cut σ", self.sp_mad)
        f.addRow("min / median", self.sp_min)
        f.addRow(pos_row)
        f.addRow("normalise", self.cmb_norm)
        self.cmb_normroi = ShrinkCombo(140, 80)
        self.cmb_normroi.addItem("none")
        self.cmb_normroi.setToolTip("Also divide, shot by shot, by this ROI (e.g. the Bragg peak: it is the probe\n"
                                    "diffracted by the lattice, so it carries probe x Bragg reflectivity).\n"
                                    "For TG ∝ pump² x probe x R_Bragg: ROI = Bragg and normalise = pump^2.")
        f.addRow("and by ROI", self.cmb_normroi)
        self.cmb_cutroi = ShrinkCombo(140, 80)
        self.cmb_cutroi.addItem("none")
        self.cmb_cutroi.setToolTip("Keep only the shots whose signal in this ROI is between min and max:\n"
                                   "per shot, background ROI subtracted, divided by the ROI's pixel count\n"
                                   "(mean per pixel, whatever 'ROI value' is). Cut shots are drawn as grey x\n"
                                   "on the correlation plots and are removed everywhere, like the diode cuts.\n"
                                   "Tick min, max, both or none: an unticked limit is not applied.")
        f.addRow("cut on ROI", self.cmb_cutroi)
        self.cb_cutmin, self.cb_cutmax = QtWidgets.QCheckBox("min ≥"), QtWidgets.QCheckBox("max ≤")
        self.sp_cutmin, self.sp_cutmax = _spin(-1e9, 1e9, 0, 10, 1), _spin(-1e9, 1e9, 1e4, 10, 1)
        for cb, sp in ((self.cb_cutmin, self.sp_cutmin), (self.cb_cutmax, self.sp_cutmax)):
            sp.setEnabled(False)
            sp.setMinimumWidth(60)
            sp.setMaximumWidth(110)
            cb.setToolTip(f"keep shots with ROI signal {'≥' if cb is self.cb_cutmin else '≤'} this value "
                          "(unticked: no limit)")
            cb.toggled.connect(sp.setEnabled)
            cb.toggled.connect(self._schedule)
            sp.valueChanged.connect(self._schedule)
            row_ = QtWidgets.QHBoxLayout()
            row_.setContentsMargins(0, 0, 0, 0)
            row_.addWidget(cb)
            row_.addWidget(sp)
            row_.addStretch(1)
            f.addRow(row_)
        self.cmb_cutroi.currentTextChanged.connect(self._schedule)
        self.lbl_cuts = _label("", "muted")
        self.lbl_cuts.setToolTip("A cut that would remove every shot of a scan is skipped for that scan")
        f.addRow(self.lbl_cuts)
        for w in (self.sp_mad, self.sp_min):
            w.valueChanged.connect(self._schedule)
        self.cmb_norm.currentTextChanged.connect(self._schedule)
        self.cmb_normroi.currentTextChanged.connect(self._schedule)
        v.addWidget(c)

        c = Card("Export (.h5)")
        frow = QtWidgets.QHBoxLayout()
        self.ed_export = QtWidgets.QLineEdit(f"xtg_{self.cfg.proposal or 'custom'}_reduced.h5")
        self.ed_export.setToolTip("File name for the reduced data (HDF5). A name without a folder goes into the\n"
                                  "start folder. Per run: [delay, intensity, error] for every ROI, the diode and\n"
                                  "spectrometer means with errors; per ROI: the delay trace. The Fitting page reads it.")
        self.ed_export.editingFinished.connect(lambda: setattr(self, "_overwrite_ok", None))
        frow.addWidget(self.ed_export, 1)
        b_browse = QtWidgets.QPushButton("…")
        b_browse.setToolTip("choose the file")
        b_browse.clicked.connect(self._browse_export)
        frow.addWidget(b_browse)
        c.body.addLayout(frow)
        erow = QtWidgets.QHBoxLayout()
        b_exp = QtWidgets.QPushButton("Export", objectName="primary")
        b_exp.clicked.connect(lambda: self.export_now(ask=True))
        erow.addWidget(b_exp)
        self.cb_autosave = QtWidgets.QCheckBox("auto-save")
        self.cb_autosave.setToolTip("Write the file again after every computation (loading runs, new ROIs, new cuts\n"
                                    "or normalisation), so it is never forgotten. The first time it would replace an\n"
                                    "existing file you are asked once; after that the same file is overwritten.")
        self.cb_autosave.toggled.connect(lambda on: on and self._autosave_timer.start())
        erow.addWidget(self.cb_autosave)
        erow.addStretch(1)
        c.body.addLayout(erow)
        self._autosave_timer = QtCore.QTimer(self, singleShot=True, interval=2000)
        self._autosave_timer.timeout.connect(lambda: self.export_now(ask=False, auto=True))
        v.addWidget(c)

        v.addStretch(1)
        sc = self.sidebar_scroll = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(side)
        sc.setMinimumWidth(262)
        sc.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        # the log sits above the scrolling cards, so it is always in view
        col = QtWidgets.QWidget(objectName="sidebar")
        cv = QtWidgets.QVBoxLayout(col)
        cv.setContentsMargins(6, 6, 6, 0)
        cv.setSpacing(4)
        c = Card("Log")
        self.log_box = QtWidgets.QPlainTextEdit(readOnly=True)
        self.log_box.setFixedHeight(84)
        self.log_box.setLineWrapMode(QtWidgets.QPlainTextEdit.WidgetWidth)
        self.log_box.setToolTip("Messages of this session, newest at the bottom")
        c.body.addWidget(self.log_box)
        cv.addWidget(c)
        cv.addWidget(sc, 1)
        return col

    def _build_detectors(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(4, 4, 4, 0)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(_label("colour map:", "muted", wrap=False))
        self.cmb_cmap = QtWidgets.QComboBox()
        self.cmb_cmap.addItems(list(theme.COLORMAPS))
        self.cmb_cmap.setCurrentText(theme.DEFAULT_CMAP[theme.mode()])
        self.cmb_cmap.setToolTip("'white …' maps put low counts at white, handy in light mode")
        self.cmb_cmap.currentTextChanged.connect(self.set_cmap)
        bar.addWidget(self.cmb_cmap)
        self.chk_log = QtWidgets.QCheckBox("log scale")
        self.chk_log.setToolTip("show log10(counts) on both detectors (display only: ROI sums stay linear)")
        self.chk_log.toggled.connect(self.set_log)
        bar.addSpacing(16)
        bar.addWidget(self.chk_log)
        bar.addStretch(1)
        v.addLayout(bar)
        w = self.det_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.views = {}
        self._full = None
        self.mosaic = None
        ov_name, ov = self.cfg.overview_detector()
        if ov is not None:                      # p7016: all AGIPD tiles + the analysed subset
            sub = next((d for d in self.cfg.detectors.values() if d.kind == "agipd_tiles"), None)
            self.mosaic = MosaicView(ov.label, sub.tiles if sub else [])
            self.mosaic.source.currentIndexChanged.connect(lambda *_: self._draw_mosaic())
            self.mosaic.b_full.clicked.connect(lambda *_: self.toggle_full(ov_name))
            self.mosaic.tiles_applied.connect(self.set_tiles)
            w.addWidget(self.mosaic)
        for det, d in self.cfg.image_detectors().items():
            view = DetectorView(det, d.label, self._schedule)
            view.source.currentIndexChanged.connect(lambda *_, det=det: self._draw_image(det))
            view.b_full.clicked.connect(lambda *_, det=det: self.toggle_full(det))
            self.views[det] = view
            view.setVisible(self.cfg.active(det))
            w.addWidget(view)
        v.addWidget(w, 1)
        return page

    def set_log(self, on):
        if self.chk_log.isChecked() != bool(on):
            self.chk_log.setChecked(bool(on))
            return
        for view in self.panes().values():
            view.set_log(on)

    def set_cmap(self, name):
        if self.cmb_cmap.currentText() != name:
            self.cmb_cmap.setCurrentText(name)
            return
        for view in self.panes().values():
            view.set_cmap(name)

    def panes(self) -> dict:
        """Every image pane on the Detectors page (the AGIPD all-tiles view included)."""
        out = {}
        if self.mosaic is not None:
            out[self.cfg.overview_detector()[0]] = self.mosaic
        out.update(self.views)
        return out

    def set_tiles(self, tiles):
        """New AGIPD tile subset: re-read the loaded scans with these tiles."""
        tiles = list(dict.fromkeys(tiles))           # stacked top to bottom in this order
        if not tiles:
            self.log("choose at least one AGIPD tile")
            return
        for name, d in self.cfg.detectors.items():
            if d.kind == "agipd_tiles":
                self._move_rois_with_tiles(name, d.tiles, tiles)
                d.tiles = list(tiles)
        self.log(f"AGIPD tiles to analyse: {' '.join(map(str, tiles))}")
        if self.scans:
            self._keep_overview = {s: d.overview for s, d in self.scans.items() if d.overview}
            try:
                self.reload_scans()
            finally:
                self._keep_overview = {}

    def _move_rois_with_tiles(self, det, old_tiles, new_tiles):
        """Keep each ROI on the same AGIPD tile when the stack of analysed tiles changes."""
        if det not in self.views:
            return
        old_o, new_o = agipd.stack_origins(old_tiles), agipd.stack_origins(new_tiles)
        mh = agipd.TILE_SHAPE[1]
        for roi in self.views[det].panel.rois:
            cy = roi.geometry()[1]
            t = next((t for t, (r0, _) in old_o.items() if r0 <= cy < r0 + mh), None)
            if t is not None and t in new_o:
                dy = new_o[t][0] - old_o[t][0]
                if dy:
                    roi.item.setPos(roi.item.pos() + QtCore.QPointF(0, dy), finish=False)

    def toggle_full(self, det):
        """Full page for one Jungfrau.  Going back restores the layout and the zoom of
        every detector; ROI edits, levels and colour map made meanwhile are kept."""
        if self._full is None:
            self._full = dict(det=det, main=self.main_split.sizes(), dets=self.det_split.sizes(),
                              ranges={d: v.plot.getViewBox().viewRange() for d, v in self.panes().items()})
            self.sidebar.hide()
            for d, view in self.panes().items():
                view.setVisible(d == det)
            self.panes()[det].b_full.setText("⤡  Back")
        else:
            st, self._full = self._full, None
            self.sidebar.show()
            for d, view in self.panes().items():
                view.show()
                view.b_full.setText("⤢  Full page")
            self.main_split.setSizes(st["main"])
            self.det_split.setSizes(st["dets"])
            for d, (xr, yr) in st["ranges"].items():
                self.panes()[d].plot.getViewBox().setRange(xRange=xr, yRange=yr, padding=0)

    @property
    def full_page(self):
        return None if self._full is None else self._full["det"]

    def _build_delay(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(_label("background:", "muted", wrap=False))
        self.cmb_bkg = ShrinkCombo(230, 120)
        self.cmb_bkg.setToolTip("background ROI: signal = ROI sum minus the ROI's pixels x the mean background-ROI pixel.\n"
                                "none: plain ROI sum.\n"
                                "run …: every shot's plain ROI sum minus the mean ROI sum (kept shots) of that run,\n"
                                "e.g. a run before time zero. Normalisation is applied after the subtraction.\n"
                                "Applies to every page (delay series, correlations, parameter scan, fit).")
        self.cmb_bkg.activated.connect(lambda *_: self._bkg_changed())
        row.addWidget(self.cmb_bkg)
        row.addWidget(_label("   ROI value:", "muted", wrap=False))
        self.cmb_value = QtWidgets.QComboBox()
        self.cmb_value.addItems(["sum", "mean per pixel"])
        self.cmb_value.setToolTip("sum: all ROI pixels added up (bigger ROI = bigger number).\n"
                                  "mean per pixel: that sum divided by the ROI's pixel count (masked pixels\n"
                                  "not counted), so ROIs of different size can be compared directly.\n"
                                  "Applies to every page.")
        self.cmb_value.activated.connect(lambda *_: (self.log(f"ROI value: {self.cmb_value.currentText()}"),
                                                     self.recompute()))
        row.addWidget(self.cmb_value)
        self.lbl_bkgwarn = _label("", wrap=False)
        self.lbl_bkgwarn.setStyleSheet("color:#e0a030; font-weight:600")
        row.addWidget(self.lbl_bkgwarn)
        row.addWidget(_label("     x axis:", "muted", wrap=False))
        self.cmb_xaxis = QtWidgets.QComboBox()
        self.cmb_xaxis.addItems(["delay (one per run)", "another variable…"])
        self.cmb_xaxis.setToolTip("another variable: plot the ROI signal against any recorded value\n"
                                  "(a motor such as z, a temperature …), within one run or over several runs.\n"
                                  "Opens the 'Parameter scan' page, where you paste its source and key.")
        self.cmb_xaxis.activated.connect(self._xaxis_chosen)
        row.addWidget(self.cmb_xaxis)
        self.cb_dlog = self._log_box(lambda: (self.p_raw, self.p_norm, self.p_diode),
                                    lambda: self._draw_delay(self.sorted_scans()) if self.scans else None)
        row.addWidget(self.cb_dlog)
        row.addStretch(1)
        v.addLayout(row)
        g = _glw()
        self.p_raw = theme.style_plot(g.addPlot(row=0, col=0), "ROI signal (background subtracted)",
                                      "delay (fs)", "mean S (counts)")
        self.p_norm = theme.style_plot(g.addPlot(row=1, col=0), "Normalised", "delay (fs)", "mean S / mean N")
        self.p_diode = theme.style_plot(g.addPlot(row=2, col=0), "Diodes per scan", "delay (fs)", "mean diode")
        for p in (self.p_raw, self.p_diode):
            p.addLegend(offset=(-10, 10), colCount=3 if p is self.p_raw else 1)
            theme.style_plot(p, p._xtg["title"], p._xtg["x"], p._xtg["y"])
        self.p_norm.setXLink(self.p_raw)
        self.p_diode.setXLink(self.p_raw)
        g.ci.layout.setRowStretchFactor(0, 3)
        g.ci.layout.setRowStretchFactor(1, 3)
        g.ci.layout.setRowStretchFactor(2, 2)
        v.addWidget(g)
        return w

    def _build_corr(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(_label("signal ROI:", "muted", wrap=False))
        self.cmb_sig = ShrinkCombo(200, 110)
        self.cmb_sig.currentTextChanged.connect(lambda *_: self._draw_corr())
        row.addWidget(self.cmb_sig)
        row.addWidget(_label("   diodes:", "muted", wrap=False))
        self.cmb_diode_view = QtWidgets.QComboBox()
        self.cmb_diode_view.addItems(["distribution", "vs shot number"])
        self.cmb_diode_view.setToolTip("histograms, or each diode vs shot number in acquisition (scan) order")
        self.cmb_diode_view.currentTextChanged.connect(lambda *_: self._draw_corr())
        row.addWidget(self.cmb_diode_view)
        row.addStretch(1)
        v.addLayout(row)
        v.addWidget(_label("points coloured by delay (viridis: early = dark, late = yellow)", "muted"))
        g = _glw()
        self.c_pp = theme.style_plot(g.addPlot(row=0, col=0), "Pump vs probe", "probe diode", "pump diode")
        self.c_hpu = theme.style_plot(g.addPlot(row=0, col=1), "Pump diode", "pump", "shots")
        self.c_hpr = theme.style_plot(g.addPlot(row=0, col=2), "Probe diode", "probe", "shots")
        self.c_spu = theme.style_plot(g.addPlot(row=1, col=0), "Signal vs pump", "pump diode", "signal")
        self.c_spr = theme.style_plot(g.addPlot(row=1, col=1), "Signal vs probe", "probe diode", "signal")
        self.c_sn = theme.style_plot(g.addPlot(row=1, col=2), "Signal vs normaliser", "normaliser", "signal")
        v.addWidget(g)
        return w

    # ------------------------------------------------------------ ROI profiles page
    def _build_prof(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_label("One ROI on the mean image (the image chosen on the Detectors page) with two "
                           "orthogonal projections over a wider window: x = sum over the ROI rows for every "
                           "column, y = sum over the ROI columns for every row. Shaded: the ROI. Dotted: the "
                           "background (background ROIs' mean per-pixel level x pixels summed). Dashed: zero. "
                           "Orange: Gaussian + constant fit on the ROI ± half its width; the fraction of the Gaussian inside the ROI tells "
                           "whether the ROI counts the whole peak.", "muted"))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(_label("ROI:", "muted", wrap=False))
        self.cmb_prof = ShrinkCombo(200, 110)
        self.cmb_prof.currentTextChanged.connect(lambda *_: self._draw_prof())
        row.addWidget(self.cmb_prof)
        row.addWidget(_label("   window:", "muted", wrap=False))
        self.sp_prof = QtWidgets.QDoubleSpinBox()
        self.sp_prof.setRange(1.2, 20)
        self.sp_prof.setSingleStep(0.5)
        self.sp_prof.setValue(3.0)
        self.sp_prof.setSuffix(" x ROI")
        self.sp_prof.valueChanged.connect(lambda *_: self._draw_prof())
        row.addWidget(self.sp_prof)
        self.lbl_prof = _label("", "muted", wrap=False)
        row.addWidget(self.lbl_prof, 1)
        v.addLayout(row)
        g = _glw()
        self.pf_img = g.addPlot(row=0, col=0)
        theme.style_plot(self.pf_img, "ROI (mean image)", "x (column)", "y (row)")
        self.pf_img.invertY(True)
        self.pf_img.setAspectLocked(True)
        self.pf_y = theme.style_plot(g.addPlot(row=0, col=1), "y projection", "counts", "y (row)")
        self.pf_y.invertY(True)
        self.pf_x = theme.style_plot(g.addPlot(row=1, col=0), "x projection", "x (column)", "counts")
        g.ci.layout.setColumnStretchFactor(0, 3)
        g.ci.layout.setColumnStretchFactor(1, 2)
        g.ci.layout.setRowStretchFactor(0, 3)
        g.ci.layout.setRowStretchFactor(1, 2)
        v.addWidget(g, 1)
        return w

    def _mean_image(self, det):
        """The mean image shown on the Detectors page (its run choice), or None."""
        scans = self.sorted_scans()
        if not scans:
            return None
        s = self.views[det].source.currentData()
        if s is None or s not in self.scans:
            n = np.array([self.scans[k].n for k in scans], float)
            return sum(self.scans[k].mean_image(det) * w for k, w in zip(scans, n)) / n.sum()
        return self.scans[s].mean_image(det)

    def _draw_prof(self):
        if not hasattr(self, "pf_img"):
            return
        keys = self.signal_keys()
        cur = self.cmb_prof.currentText()
        self.cmb_prof.blockSignals(True)
        self.cmb_prof.clear()
        self.cmb_prof.addItems([k[0] for k in keys])
        self.cmb_prof.setCurrentIndex(max(self.cmb_prof.findText(cur), 0))
        self.cmb_prof.blockSignals(False)
        if self.tabs.currentIndex() != self.prof_tab:
            return                                        # drawn when the page is opened
        for p in (self.pf_img, self.pf_x, self.pf_y):
            p.clear()
        self.prof_fit = {}
        key = next((k for k in keys if k[0] == self.cmb_prof.currentText()), None)
        im = None if key is None else self._mean_image(key[1])
        if im is None:
            self.lbl_prof.setText("   load scans and place a ROI first")
            return
        _, det, roi = key
        g = roi.geometry()
        bk = self.views[det].panel.background_geoms()
        lvl = None
        if bk:
            tot = [an.roi_stats(im[None], b) for b in bk]
            n = sum(t[1] for t in tot)
            lvl = sum(float(t[0][0]) for t in tot if t[1]) / n if n else None
        pr = an.roi_profiles(im, g, lvl, self.sp_prof.value())
        y0, y1, x0, x1 = pr["window"]
        img = pg.ImageItem(np.asarray(pr["crop"], np.float32))
        img.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        img.setColorMap(self.views[det].lut.gradient.colorMap())      # same colours as the Detectors page
        fin = np.isfinite(pr["crop"])
        if fin.any():
            img.setLevels(np.nanpercentile(pr["crop"], [1, 99.5]))
        self.pf_img.addItem(img)
        col = pg.mkColor(roi.color)
        from .rois import mirror
        self.pf_roi = mirror(roi)                         # drag here = drag on the detector, and back
        self.pf_img.addItem(self.pf_roi)
        for b in bk:                                      # background ROIs inside the window
            bo = QtWidgets.QGraphicsEllipseItem(b[0] - b[2], b[1] - b[3], 2 * b[2], 2 * b[3])
            bo.setPen(pg.mkPen(theme.neutral(160), width=1, style=QtCore.Qt.DotLine))
            self.pf_img.addItem(bo)
        self.pf_img.setXRange(x0, x1, padding=0)
        self.pf_img.setYRange(y0, y1, padding=0)
        zero = pg.mkPen(theme.neutral(140), width=1, style=QtCore.Qt.DashLine)
        bpen = pg.mkPen(theme.neutral(180), width=2, style=QtCore.Qt.DotLine)
        fpen = pg.mkPen((255, 165, 0), width=2)
        info = []
        for ax, p in (("x", self.pf_x), ("y", self.pf_y)):
            d = pr[ax]
            a, b = d["edges"]
            r = (b - a) / 2                               # fit on the ROI +- its half-width: not the neighbours
            near = (d["pos"] >= a - r) & (d["pos"] <= b + r)
            fit = an.gauss_fit(d["pos"][near], d["prof"][near], peak=(a, b))
            self.prof_fit[ax] = fit
            rot = ax == "y"                               # y projection drawn sideways, aligned with the image
            xy = (lambda u, w: (w, u)) if rot else (lambda u, w: (u, w))
            lo = np.nanmin(np.concatenate([d["prof"], d["bkg"], [0.0]]))
            hi = np.nanmax(np.concatenate([d["prof"], d["bkg"], [0.0]]))
            span = pg.LinearRegionItem((a, b), orientation="horizontal" if rot else "vertical", movable=False,
                                       brush=pg.mkBrush(col.red(), col.green(), col.blue(), 40),
                                       pen=pg.mkPen(col.red(), col.green(), col.blue(), 120))
            p.addItem(span)
            p.addItem(pg.InfiniteLine(0, angle=0 if not rot else 90, pen=zero))
            p.plot(*xy(d["pos"], d["prof"]), pen=pg.mkPen(col, width=2), symbol="o", symbolSize=4,
                   symbolBrush=col, symbolPen=None, name="data")
            p.plot(*xy(d["pos"], d["bkg"]), pen=bpen, name="background")
            if fit is not None:
                A, mu, sg, c = fit
                t = np.linspace(max(d["pos"][0], a - r), min(d["pos"][-1], b + r), 400)
                p.plot(*xy(t, A * np.exp(-0.5 * ((t - mu) / sg) ** 2) + c), pen=fpen, name="Gaussian fit")
                frac = an.gauss_fraction(mu, sg, a, b)
                info.append(f"{ax}: centre {mu:.1f}, FWHM {2.3548 * sg:.1f} px, ROI {b - a:.1f} px wide, "
                            f"{100 * frac:.0f}% of the Gaussian inside")
            else:
                info.append(f"{ax}: no Gaussian fit")
            (p.setXRange if rot else p.setYRange)(lo, hi, padding=0.05)
            (p.setYRange if rot else p.setXRange)(d["pos"][0] - 0.5, d["pos"][-1] + 0.5, padding=0)   # own zoom
        self.lbl_prof.setText("   " + "   |   ".join(info))

    # ------------------------------------------------------------ parameter scan page
    def _build_param(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.addWidget(_label(
            "ROI signal against a parameter recorded per train: a motor stepped inside one run (sample rotation, "
            "grating-sample distance), a slow drift (temperature), or one value per run across several runs. "
            "Type the source and key (or pick a preset from the previous experiments) and press Read. "
            "Shots from all used scans in the table are pooled; cleaning and normalisation are as on the other pages.",
            "muted"))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(_label("preset:", "muted", wrap=False))
        self.cmb_ppreset = ShrinkCombo(230, 120)
        self.cmb_ppreset.addItems(["custom"] + list(PARAM_PRESETS))
        self.cmb_ppreset.setToolTip("Parameters read in the p7016 notebooks (rocking_MID.ipynb)")
        self.cmb_ppreset.currentTextChanged.connect(self._param_preset_chosen)
        row.addWidget(self.cmb_ppreset)
        self.ed_psrc = QtWidgets.QLineEdit(self.cfg.param.source)
        self.ed_psrc.setPlaceholderText("source, e.g. MID_EXP_UPP/MDL/DATA_SELECTOR_1")
        self.ed_pkey = QtWidgets.QLineEdit(self.cfg.param.key)
        self.ed_pkey.setPlaceholderText("key, e.g. midExpUppMotorT3.actualPosition")
        for ed, wd in ((self.ed_psrc, 3), (self.ed_pkey, 3)):
            ed.setMinimumWidth(110)
            row.addWidget(ed, wd)
        self.ed_plabel = QtWidgets.QLineEdit(self.cfg.param_label)
        self.ed_plabel.setPlaceholderText("name")
        self.ed_punit = QtWidgets.QLineEdit(self.cfg.param_unit)
        self.ed_punit.setPlaceholderText("unit")
        self.ed_punit.setMaximumWidth(60)
        row.addWidget(self.ed_plabel, 2)
        row.addWidget(self.ed_punit)
        self.b_pread = QtWidgets.QPushButton("Read", objectName="primary")
        self.b_pread.setToolTip("Read this parameter for all loaded scans (and for scans loaded later)")
        self.b_pread.clicked.connect(self.apply_param)
        row.addWidget(self.b_pread)
        v.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(_label("points:", "muted", wrap=False))
        self.cmb_pbin = ShrinkCombo(0, 120)
        self.cmb_pbin.addItems(["auto (one per motor step)", "equal-width bins"])
        self.cmb_pbin.setToolTip("auto: one point per motor position if the parameter is stepped (up to 60 "
                                 "positions),\notherwise equal-width bins (continuous drift, e.g. temperature)")
        self.sp_pbins = QtWidgets.QSpinBox()
        self.sp_pbins.setRange(2, 500)
        self.sp_pbins.setValue(30)
        self.sp_pbins.setPrefix("bins ")
        self.cmb_pgroup = ShrinkCombo(0, 110)
        self.cmb_pgroup.addItems(["all scans pooled", "one curve per scan", "one curve per delay"])
        self.cmb_psig = ShrinkCombo(200, 110)
        self.cmb_psig.setToolTip("ROI for the per-scan / per-delay curves and the shot scatter")
        for wdg in (self.cmb_pbin, self.sp_pbins, self.cmb_pgroup):
            row.addWidget(wdg)
        row.addWidget(_label("   ROI:", "muted", wrap=False))
        row.addWidget(self.cmb_psig)
        self.lbl_pinfo = elastic(_label("", "muted", wrap=False), tip=False)
        row.addWidget(self.lbl_pinfo, 1)
        v.addLayout(row)
        self.cmb_pbin.currentTextChanged.connect(lambda *_: self._draw_param())
        self.sp_pbins.valueChanged.connect(lambda *_: self._draw_param())
        self.cmb_pgroup.currentTextChanged.connect(lambda *_: self._draw_param())
        self.cmb_psig.currentTextChanged.connect(lambda *_: self._draw_param())
        row = QtWidgets.QHBoxLayout()
        self.cb_pfit = QtWidgets.QCheckBox("Gaussian fit")
        self.cb_pfit.setToolTip("Fit the chosen curve of the normalised plot with 1 or 2 Gaussians + a constant.\n"
                                "Drag the guides on the plot to set the start values: solid vertical line = "
                                "peak position,\nshaded band = FWHM, dashed horizontal line = baseline. "
                                "The fit runs again after each drag.")
        self.cmb_pfit_n = QtWidgets.QComboBox()
        self.cmb_pfit_n.addItems(["1 Gaussian", "2 Gaussians"])
        self.cmb_pfit_curve = ShrinkCombo(180, 110)
        self.cmb_pfit_curve.setToolTip("curve of the normalised plot to fit")
        self.b_pfit_reset = QtWidgets.QPushButton("Reset guides")
        self.b_pfit_reset.setToolTip("put the guides back on the data (highest points, FWHM from the data)")
        self.cb_plog = self._log_box(lambda: (self.pp_norm, self.pp_raw, self.pp_int), self._draw_param)
        for wdg in (self.cb_plog, self.cb_pfit, self.cmb_pfit_n, self.cmb_pfit_curve, self.b_pfit_reset):
            row.addWidget(wdg)
        self.lbl_pfit = _label("", "muted", wrap=True)
        self.lbl_pfit.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        row.addWidget(self.lbl_pfit, 1)
        v.addLayout(row)
        self.cb_pfit.toggled.connect(lambda *_: self._param_fit(reset=False))
        self.cmb_pfit_n.currentIndexChanged.connect(lambda *_: self._param_fit(reset=True))
        self.cmb_pfit_curve.currentTextChanged.connect(lambda *_: self._param_fit(reset=True))
        self.b_pfit_reset.clicked.connect(lambda: self._param_fit(reset=True))
        self._pfit_guides, self._pfit_items = None, []
        for wdg in (self.cmb_pfit_n, self.cmb_pfit_curve, self.b_pfit_reset):
            wdg.setEnabled(False)
        self.cb_pfit.toggled.connect(lambda on: [w_.setEnabled(on) for w_ in
                                                 (self.cmb_pfit_n, self.cmb_pfit_curve, self.b_pfit_reset)])
        g = _glw()
        self.pp_norm = theme.style_plot(g.addPlot(row=0, col=0, colspan=2), "Normalised ROI signal", "parameter",
                                        "mean S / mean N")
        self.pp_raw = theme.style_plot(g.addPlot(row=0, col=2), "ROI signal (background subtracted)", "parameter",
                                       "mean S")
        self.pp_shot = theme.style_plot(g.addPlot(row=1, col=0), "Shots", "parameter", "signal")
        self.pp_int = theme.style_plot(g.addPlot(row=1, col=1), "Pump / probe", "parameter", "mean")
        self.pp_trace = theme.style_plot(g.addPlot(row=1, col=2), "Parameter vs shot", "shot (scan order)",
                                         "parameter")
        for p in (self.pp_norm, self.pp_int):
            p.addLegend(offset=(-10, 10), colCount=2, labelTextSize="7.5pt", verSpacing=-6)
            theme.style_plot(p, p._xtg["title"], p._xtg["x"], p._xtg["y"])
            p._xtg["small_legend"] = True                  # compact, see-through legend
            theme.restyle_plot(p)
        g.ci.layout.setRowStretchFactor(0, 3)
        g.ci.layout.setRowStretchFactor(1, 2)
        v.addWidget(g)
        return w

    def _param_preset_chosen(self, name):
        if name in PARAM_PRESETS:
            src, key, unit = PARAM_PRESETS[name]
            self.ed_psrc.setText(src)
            self.ed_pkey.setText(key)
            self.ed_plabel.setText(name.split(" (")[0])
            self.ed_punit.setText(unit)

    def bkg_mode(self):
        """("roi", None), ("none", None) or ("run", run number)."""
        d = self.cmb_bkg.currentData() if hasattr(self, "cmb_bkg") else None
        if isinstance(d, int) and d in self.scans:
            return "run", d
        return (d if d in ("roi", "none") else "roi"), None

    def bkg_geoms(self, det):
        """Background ROIs of a detector: only in 'background ROI' mode."""
        if self.bkg_mode()[0] != "roi":
            return []
        return self.views[det].panel.background_geoms()

    def _fill_bkg_combo(self):
        cur = self.cmb_bkg.currentData() if self.cmb_bkg.count() else "roi"
        self.cmb_bkg.blockSignals(True)
        self.cmb_bkg.clear()
        self.cmb_bkg.addItem("background ROI", "roi")
        self.cmb_bkg.addItem("none", "none")
        for s in sorted(self.scans, key=lambda k: (np.nan_to_num(self.scans[k].delay, nan=np.inf), k)):
            dl = self.scans[s].delay
            self.cmb_bkg.addItem(f"run {s}  ({'?' if np.isnan(dl) else f'{dl:g}'} fs)", s)
        i = self.cmb_bkg.findData(cur)
        self.cmb_bkg.setCurrentIndex(max(i, 0))
        self.cmb_bkg.blockSignals(False)

    def _update_bkg_flag(self):
        mode, run = self.bkg_mode()
        txt = ""
        if mode == "run":
            dl = self.scans[run].delay
            if not np.isfinite(dl):
                txt = f"⚠ run {run} has no delay: is it really before time zero?"
            elif dl >= 0:
                txt = f"⚠ run {run} is at delay {dl:g} fs (≥ 0): not a background run"
        if txt and txt != getattr(self, "_last_bkg_flag", ""):
            self.log(txt)
        self._last_bkg_flag = txt
        self.lbl_bkgwarn.setText("  " + txt if txt else "")
        titles = {"roi": "ROI signal (background ROI subtracted)", "none": "ROI signal (no background subtraction)",
                  "run": f"ROI signal minus run {run}"}
        theme.set_title(self.p_raw, titles[mode] + (" · per pixel" if self.per_pixel() else ""))
        self.p_raw.setLabel("left", "mean S per pixel (counts)" if self.per_pixel() else "mean S (counts)")

    def _bkg_changed(self):
        mode, run = self.bkg_mode()
        self.log("background: " + {"roi": "background ROI", "none": "none"}.get(mode, f"run {run}"))
        self.recompute()

    def _xaxis_chosen(self, i):
        if i == 1:
            self.set_param_visible(True)
            self.ed_psrc.setFocus()
            self.log("another variable: paste its source and key on the 'Parameter scan' page, then press Read")
        self.cmb_xaxis.setCurrentIndex(0)

    def set_param_visible(self, on):
        on = bool(on)
        self.cfg.param_enabled = on
        if self.b_param.isChecked() != on:
            self.b_param.blockSignals(True)
            self.b_param.setChecked(on)
            self.b_param.blockSignals(False)
        self.tabs.setTabVisible(self.param_tab, on)
        if on:
            self.tabs.setCurrentIndex(self.param_tab)
            self._draw_param()

    def set_pos_window(self, on):
        """ROI position check (centre of mass / max) in its own window."""
        if getattr(self, "pos_win", None) is None:
            self.pos_win = RoiPositionWindow(self)
            self.pos_win.closed.connect(lambda: self.b_pos.setChecked(False))
        if self.b_pos.isChecked() != bool(on):
            self.b_pos.blockSignals(True)
            self.b_pos.setChecked(bool(on))
            self.b_pos.blockSignals(False)
        if on:
            self.pos_win.show()
            self.pos_win.raise_()
            self.pos_win.refresh()
        elif self.pos_win.isVisible():
            self.pos_win.hide()

    def param_axis_label(self):
        u = self.cfg.param_unit.strip()
        return f"{self.cfg.param_label or 'parameter'}" + (f" ({u})" if u else "")

    def apply_param(self):
        """Take the source typed on the page and read it for every loaded scan."""
        src, key = self.ed_psrc.text().strip(), self.ed_pkey.text().strip()
        self.cfg.param = Source(src, key)
        self.cfg.param_label = self.ed_plabel.text().strip() or key.split(".")[0] or "parameter"
        self.cfg.param_unit = self.ed_punit.text().strip()
        self.cfg.param_enabled = True
        if not src or not key:
            self.log("parameter scan: type a source and a key")
            self._draw_param()
            return
        self.log(f"parameter: {src} / {key}")
        if not self.scans:
            self._draw_param()
            return
        need_reload = []
        for s, d in self.scans.items():
            try:
                x = self.backend.load_param(s, d.train)
            except Exception as e:
                self.log(f"scan {s}: parameter not read: {type(e).__name__}: {e}")
                d.param = None
                continue
            if x is None:
                need_reload.append(s)
            else:
                d.param = np.asarray(x, float)
        if need_reload:
            self.reload_scans()
        else:
            self.recompute()

    def set_detector_used(self, det, on):
        """Use one or both detectors (cfg.use_detectors; at least one stays on)."""
        dets = list(self.cfg.image_detectors())
        use = set(self.cfg.use_detectors or dets)
        use = use | {det} if on else use - {det}
        if not use:
            self.log("at least one detector must stay on")
            self.cb_dets[det].blockSignals(True)
            self.cb_dets[det].setChecked(True)
            self.cb_dets[det].blockSignals(False)
            return
        self.cfg.use_detectors = [] if use == set(dets) else [d for d in dets if d in use]
        if det in self.cb_dets and self.cb_dets[det].isChecked() != on:
            self.cb_dets[det].setChecked(on)
        self.views[det].setVisible(on)
        self.log(f"detectors: {', '.join(self.cfg.detectors[d].label for d in dets if self.cfg.active(d))}")
        if self.scans:
            self.reload_scans()
        else:
            self.recompute()

    def _mask_toggled(self, on):
        self.cfg.apply_mask = bool(on)
        self.log(f"bad-pixel masks {'on' if on else 'off'}")
        if self.scans:
            self.reload_scans()

    def _mask_reread(self):
        from . import maskstore
        maskstore.clear(self.cfg.proposal)
        self.log(f"{maskstore.path_for(self.cfg.proposal).name} deleted: bad-pixel masks are read again")
        if self.scans:
            self._force_read = True                       # the cache files hold the old masks
            self.reload_scans()

    def _mask_pt_toggled(self, on):
        self.cfg.mask_per_train = bool(on)
        self.log(f"bad-pixel mask {'of every frame' if on else 'read once per run'}")
        if self.scans:
            self.reload_scans()

    def _photonize_toggled(self, on):
        self.cfg.photonize = bool(on)
        self.log(f"photonizing the Jungfraus {'on' if on else 'off'}")
        if self.backend_kind == "simulated":
            self.log("(simulated data are not in keV: photonizing applies to real data only)")
        if self.scans:
            self.reload_scans()

    def reload_scans(self):
        """Read the loaded scans again (new sources), keeping 'use' ticks and typed delays."""
        keep_use = dict(self.use)
        delays = {s: (d.delay, d.delay_from) for s, d in self.scans.items()}
        order = list(getattr(self, "_typed_order", [])) or sorted(self.scans)
        self.load([s for s in order if s in self.scans] + [s for s in self.scans if s not in order], append=False)
        for s in self.scans:
            self.use[s] = keep_use.get(s, True)
            old, how = delays.get(s, (np.nan, "data"))
            if how == "typed":
                self.scans[s].delay, self.scans[s].delay_from = old, how
        self._fill_scan_table()
        self._fill_sources()
        self.recompute()

    def param_values(self, s):
        x = self.scans[s].param
        return np.full(self.scans[s].n, np.nan) if x is None else np.asarray(x, float)

    def _param_points(self, x, num, den):
        mode = "auto" if self.cmb_pbin.currentText().startswith("auto") else "bins"
        return an.param_series(x, num, den, mode=mode, nbins=self.sp_pbins.value())

    def _draw_param(self):
        if not hasattr(self, "pp_norm") or not self.cfg.param_enabled:
            return
        plots = (self.pp_norm, self.pp_raw, self.pp_shot, self.pp_int, self.pp_trace)
        for p in plots:
            p.clear()
        xl = self.param_axis_label()
        for p in plots[:4]:
            p._xtg["x"] = xl
        self.pp_trace._xtg["y"] = xl
        for p in plots:
            theme.set_title(p, p._xtg["title"])
        cur = self.cmb_psig.currentText()
        keys = self.signal_keys()
        self.cmb_psig.blockSignals(True)
        self.cmb_psig.clear()
        self.cmb_psig.addItems([k[0] for k in keys])
        self.cmb_psig.setCurrentIndex(max(self.cmb_psig.findText(cur), 0))
        self.cmb_psig.blockSignals(False)
        scans = self.sorted_scans()
        missing = [s for s in scans if self.scans[s].param is None]
        if not self.cfg.param.source:
            self._param_info("   type a source and key, then Read")
            return
        if not scans or len(missing) == len(scans):
            self._param_info("   no parameter values yet: press Read" if scans else "   load scans first")
            return
        use = [s for s in scans if s not in missing]
        x = self._concat_over(use, self.param_values)
        steps = an.param_steps(x)
        what = (f"{len(steps)} positions" if steps is not None and self.cmb_pbin.currentText().startswith("auto")
                else f"{self.sp_pbins.value()} bins")
        fin = x[np.isfinite(x)]
        rng = f"{fin.min():.4g} … {fin.max():.4g}" if fin.size else "no finite values"
        info = f"   {len(use)} scans · {fin.size} shots · {rng} · {what}"
        if missing:
            info += f" · no parameter in scan {', '.join(map(str, missing))}"
        self._param_info(info)
        norm = self.cmb_norm.currentText()
        nrm = self._concat_over(use, self.norm_values)
        theme.set_title(self.pp_norm, f"Normalised by {self.norm_label()}")
        group = self.cmb_pgroup.currentText()
        sel = next((k for k in keys if k[0] == self.cmb_psig.currentText()), keys[0] if keys else None)
        first_det = next(iter(self.views), None)
        if group == "all scans pooled":
            for label, det, roi in keys:
                bkg = self.bkg_geoms(det)
                sig = self._concat_over(use, lambda s: self.roi_values(det, s, roi, bkg))
                dash = det != first_det
                self._curve(self.pp_norm, *self._param_points(x, sig, nrm)[:3], roi.color, label, dash)
                self._curve(self.pp_raw, *self._param_points(x, sig, None)[:3], roi.color, label, dash)
            multi = len([d for d in self.views if self.cfg.active(d)]) > 1
            for det, view in self.views.items():                 # background ROIs, as on the delay page
                if not self.cfg.active(det):
                    continue
                for roi in view.panel.rois:
                    if not (roi.background and roi.enabled):
                        continue
                    label = f"bkg: {roi.name}" + (
                        f" [{self.cfg.detectors[det].label.replace('Jung_', '')}]" if multi else "")
                    sig = self._concat_over(use, lambda s, d=det, r=roi: self._roi_values(d, s, r, ()))
                    self._curve(self.pp_norm, *self._param_points(x, sig, nrm)[:3], roi.color, label,
                                style=QtCore.Qt.DotLine)
                    self._curve(self.pp_raw, *self._param_points(x, sig, None)[:3], roi.color, label,
                                style=QtCore.Qt.DotLine)
        elif sel is not None:
            _, det, roi = sel
            bkg = self.bkg_geoms(det)
            if group == "one curve per scan":
                groups = [(f"scan {s}", [s]) for s in use]
            else:
                dl = sorted({self.scans[s].delay for s in use}, key=lambda t: (np.isnan(t), t))
                groups = [(f"{t:g} fs", [s for s in use if self.scans[s].delay == t or
                                         (np.isnan(t) and np.isnan(self.scans[s].delay))]) for t in dl]
            cmap = pg.colormap.get("viridis")
            for i, (name, ss) in enumerate(groups):
                c = tuple(int(v) for v in cmap.map(i / max(len(groups) - 1, 1), mode="byte")[:3])
                xs = self._concat_over(ss, self.param_values)
                sig = self._concat_over(ss, lambda s: self.roi_values(det, s, roi, bkg))
                nn = self._concat_over(ss, self.norm_values)
                self._curve(self.pp_norm, *self._param_points(xs, sig, nn)[:3], c, name)
                self._curve(self.pp_raw, *self._param_points(xs, sig, None)[:3], c, name)
            theme.set_title(self.pp_norm, f"{sel[0]} · normalised by {norm}")
        for arm, color in (("pump", theme.PUMP), ("probe", theme.PROBE)):
            val = self._concat_over(use, lambda s: self.inten(s, arm))
            self._curve(self.pp_int, *self._param_points(x, val, None)[:3], color, arm)
        if sel is not None:
            _, det, roi = sel
            bkg = self.bkg_geoms(det)
            sig = self._concat_over(use, lambda s: self.roi_values(det, s, roi, bkg))
            self._scatter(self.pp_shot, x, sig, self._delay_colors_over(use), f"{roi.name}: kept shots",
                          with_r=False)
        for p in plots:
            p.enableAutoRange()
        for p in (self.pp_norm, self.pp_raw):
            p._include_zero = not self._is_log(p)
            if self._is_log(p):                              # no zero on a log axis
                continue
            p.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen(theme.neutral(140), width=1,
                                                              style=QtCore.Qt.DashLine)))
        self._link_param_hidden()
        self._param_fit()
        n = np.arange(x.size)
        self.pp_trace.plot(n, x, pen=None, symbol="o", symbolSize=3, symbolPen=None,
                           symbolBrush=pg.mkBrush(theme.neutral(160)))

    # ------------------------------------------------------------ parameter scan: Gaussian fit
    def _pfit_curves(self):
        return {c.name(): c for c in self.pp_norm.listDataItems()
                if c.name() and not c.name().startswith("bkg: ") and hasattr(c, "_err")}

    def _param_fit(self, reset=False):
        """Fit the chosen normalised curve with 1-2 Gaussians + constant, from the guide lines."""
        if not hasattr(self, "cb_pfit"):
            return
        for it in self._pfit_items:
            self.pp_norm.removeItem(it)
        self._pfit_items = []
        self.pfit_result = None
        curves = self._pfit_curves()
        names = list(curves)
        cur = self.cmb_pfit_curve.currentText()
        if [self.cmb_pfit_curve.itemText(i) for i in range(self.cmb_pfit_curve.count())] != names:
            self.cmb_pfit_curve.blockSignals(True)
            self.cmb_pfit_curve.clear()
            self.cmb_pfit_curve.addItems(names)
            pick = cur if cur in names else self.cmb_psig.currentText()
            self.cmb_pfit_curve.setCurrentIndex(max(self.cmb_pfit_curve.findText(pick), 0))
            self.cmb_pfit_curve.blockSignals(False)
        if not self.cb_pfit.isChecked():
            self.lbl_pfit.setText("")
            return
        c = curves.get(self.cmb_pfit_curve.currentText())
        if c is None:
            self.lbl_pfit.setText("no curve to fit")
            return
        x, y = (np.asarray(a, float) for a in (c.xData, c.yData))   # data, not the log10 display
        e = np.asarray(c._err, float)
        n = self.cmb_pfit_n.currentIndex() + 1
        g = self._pfit_guides
        if reset or g is None or len(g["centres"]) != n:
            g = self._pfit_guides = self._new_pfit_guides(x, y, n)
        log = self._is_log(self.pp_norm)
        if g.get("log", False) != log:                    # log y switched: same baseline, new units
            v = g["base"].value()
            g["base"].setValue(np.log10(v) if log and v > 0 else
                               float(np.log10(np.nanmin(y[y > 0]))) if log and (y > 0).any() else
                               0.0 if log else 10 ** v)
            g["log"] = log
        for it in g["centres"] + g["bands"] + [g["base"]]:
            if it.scene() is None or it not in self.pp_norm.items:
                self.pp_norm.addItem(it, ignoreBounds=True)
        centres = [ln.value() for ln in g["centres"]]
        fwhms = [abs(b.getRegion()[1] - b.getRegion()[0]) for b in g["bands"]]
        base = g["base"].value()
        base = 10 ** base if log else base                # on a log axis the line sits at log10(value)
        res = an.gauss_multi_fit(x, y, e, centres, fwhms, base)
        if res is None:
            self.lbl_pfit.setText("fit did not converge: move the guides closer to the peaks")
            return
        p, pe = res
        self.pfit_result = dict(p=p, perr=pe, curve=c.name())
        t = np.linspace(np.nanmin(x), np.nanmax(x), 500)
        fit = self.pp_norm.plot(t, an.gauss_sum(t, p), pen=pg.mkPen((255, 165, 0), width=2))
        self._pfit_items.append(fit)
        cols = [(255, 165, 0), (0, 200, 255)]
        if n > 1:
            for i in range(n):
                part = self.pp_norm.plot(t, an.gauss_sum(t, [p[0]] + list(p[1 + 3 * i:4 + 3 * i])),
                                         pen=pg.mkPen(cols[i], width=1, style=QtCore.Qt.DashLine))
                self._pfit_items.append(part)
        u = f" {self.cfg.param_unit}" if self.cfg.param_unit else ""
        txt = [f"<b>fit of {c.name()}</b> (FWHM = 2.355 σ):"]
        for i in range(n):
            A, cc, w = p[1 + 3 * i:4 + 3 * i]
            dA, dc, dw = pe[1 + 3 * i:4 + 3 * i]
            area = A * w * np.sqrt(np.pi / (4 * np.log(2)))
            txt.append(f"G{i + 1}: centre <b>{cc:.4g} ± {dc:.2g}</b>{u}, FWHM <b>{w:.4g} ± {dw:.2g}</b>{u}, "
                       f"amplitude {A:.4g} ± {dA:.2g}, area {area:.4g}")
        txt.append(f"baseline {p[0]:.4g} ± {pe[0]:.2g}")
        self.lbl_pfit.setText("&nbsp;&nbsp; ".join(txt))

    def _new_pfit_guides(self, x, y, n):
        """Guide lines started on the data: centre(s) at the highest point(s), FWHM from the data."""
        old = self._pfit_guides
        if old is not None:
            for it in old["centres"] + old["bands"] + [old["base"]]:
                self.pp_norm.removeItem(it)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if not len(x):
            x, y = np.array([0.0, 1.0]), np.array([0.0, 0.0])
        o = np.argsort(x)
        x, y = x[o], y[o]
        base = float(np.min(y))
        span = float(np.ptp(x)) or 1.0
        i0 = int(np.argmax(y))
        cs = [x[i0]]
        if n > 1:                                         # second: highest point away from the first
            far = np.abs(x - x[i0]) > span / 6
            cs.append(x[far][np.argmax(y[far])] if far.any() else x[i0] + span / 4)
        half = base + (y[i0] - base) / 2
        above = x[y >= half]
        w = float(np.ptp(above)) if len(above) > 1 else span / 6
        w = min(max(w, span / 20), span / (2 * n))
        cols = [(255, 165, 0), (0, 200, 255)]
        if self._is_log(self.pp_norm):
            pos = y[y > 0]
            base = float(np.log10(np.min(pos))) if len(pos) else 0.0
        g = dict(log=self._is_log(self.pp_norm), centres=[], bands=[], base=pg.InfiniteLine(base, angle=0, movable=True,
                                                             pen=pg.mkPen((200, 200, 200), width=2,
                                                                          style=QtCore.Qt.DashLine),
                                                             label="baseline", labelOpts=dict(position=0.05)))
        for i, c in enumerate(cs):
            col = cols[i]
            ln = pg.InfiniteLine(c, angle=90, movable=True, pen=pg.mkPen(col, width=2),
                                 label=f"G{i + 1}", labelOpts=dict(position=0.95, color=col))
            band = pg.LinearRegionItem((c - w / 2, c + w / 2), movable=True,
                                       brush=pg.mkBrush(col[0], col[1], col[2], 35),
                                       pen=pg.mkPen(col[0], col[1], col[2], 160))

            def shift(_, ln=ln, band=band):               # the band (FWHM) follows its centre line
                a, b = band.getRegion()
                h = (b - a) / 2
                band.blockSignals(True)
                band.setRegion((ln.value() - h, ln.value() + h))
                band.blockSignals(False)
            ln.sigPositionChanged.connect(shift)
            for it in (ln, band):
                it.setZValue(-5 if it is band else 20)
                (it.sigPositionChangeFinished if it is ln else it.sigRegionChangeFinished).connect(
                    lambda *_: self._param_fit())
            g["centres"].append(ln)
            g["bands"].append(band)
        g["base"].sigPositionChangeFinished.connect(lambda *_: self._param_fit())
        return g

    def _link_param_hidden(self):
        """A trace hidden in the normalised plot (legend click) is hidden in the background-subtracted
        plot too; the choice is kept when the page is redrawn."""
        hidden = self.__dict__.setdefault("_param_hidden", set())
        raw = {it.name(): it for it in self.pp_raw.listDataItems() if it.name()}
        for it in self.pp_norm.listDataItems():
            nm = it.name()
            if not nm:
                continue
            other = raw.get(nm)

            def sync(it=it, nm=nm, other=other):
                (hidden.discard if it.isVisible() else hidden.add)(nm)
                if other is not None and other.isVisible() != it.isVisible():
                    other.setVisible(it.isVisible())
            it.visibleChanged.connect(sync)
            if nm in hidden:
                it.setVisible(False)
                if other is not None:
                    other.setVisible(False)
        for p in (self.pp_norm, self.pp_raw):
            self.rescale_y(p)

    def _concat_over(self, scans, fn):
        if not scans:
            return np.array([])
        return np.concatenate([np.asarray(fn(s), float)[self.keep[s]] for s in scans])

    def _delay_colors_over(self, scans):
        t = self._concat_over(scans, lambda s: np.full(self.scans[s].n, self.scans[s].delay))
        fin = np.isfinite(t)
        lo, hi = (np.min(t[fin]), np.max(t[fin])) if fin.any() else (0, 1)
        u = np.where(fin, (t - lo) / max(hi - lo, 1e-9), 0.5)
        cols = pg.colormap.get("viridis").map(u, mode="byte")
        cols[:, 3] = 150
        return cols

    def _param_info(self, text):
        self.lbl_pinfo.setText(text)
        self.lbl_pinfo.setToolTip(text.strip())   # the label may be cut short in a narrow window

    def _build_crl(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        self.crl_banner = _label(
            "Beam pointing of each arm on the CRLs before the split-and-delay line. A feedback loop keeps the beams "
            "centred, so positions should stay near 0: a drift, a wide spread, or a diode that drops off-centre "
            "(white line = binned mean) means the loop is not keeping up.", "muted")
        v.addWidget(self.crl_banner)
        g = _glw()
        self.crl_plots = {}
        for r, arm in enumerate(("pump", "probe")):
            self.crl_plots[arm] = (
                theme.style_plot(g.addPlot(row=r, col=0), f"{arm.capitalize()} arm pointing", "x (µm)", "y (µm)"),
                theme.style_plot(g.addPlot(row=r, col=1), f"{arm} diode vs x", "x (µm)", f"{arm} diode"),
                theme.style_plot(g.addPlot(row=r, col=2), f"{arm} diode vs y", "y (µm)", f"{arm} diode"),
            )
        v.addWidget(g)
        return w

    def spec_mode(self):
        """"monitors": the spectrometers ARE the pump / probe intensity monitors (p7016);
        "upstream": spectrometers before the SDL, compared with the diamond diodes."""
        return "monitors" if self.cfg.intensity_from == "spectrometers" else "upstream"

    def _build_spec(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        if self.spec_mode() == "monitors":
            txt = ("Pump and probe intensity from the spectrometers: each spectrum is data.adc[frame, b:c] (frame = "
                   "Gotthard frame in the train, b:c = pixel window), edge-baseline subtracted and summed inside the "
                   "shaded band. Drag the band to change what counts as the pump / probe intensity: the whole "
                   "analysis (cleaning, normalisation) follows. The gas monitor (XGM) sees pump + probe together.")
        else:
            txt = ("Spectrometer upstream of the SDL vs the diamond diodes (after the SDL and the monochromators). "
                   "With self-seeded SASE the full integral includes the SASE pedestal, so its correlation with the "
                   "diodes can be close to 0. Drag the shaded band on a spectrum to integrate only part of it "
                   "(e.g. the seed line).")
        v.addWidget(_label(txt, "muted"))
        row = QtWidgets.QHBoxLayout()
        self.cb_specfit = QtWidgets.QCheckBox("fit mean spectrum: zero line + broad pedestal + 2 spikes")
        self.cb_specfit.setChecked(self.spec_mode() != "monitors")
        self.cb_specfit.setToolTip(
            "Fitted inside the shaded band. Each Gaussian's area is its share of the spectrum above the zero\n"
            "line; the components are added, so no part of the integral is counted twice. The mean XGM pulse\n"
            "energy (kept shots) is split between the components in proportion to their areas.")
        self.cb_specfit.toggled.connect(lambda *_: self._draw_spec())
        row.addWidget(self.cb_specfit)
        self.cb_specasym = QtWidgets.QCheckBox("asymmetric pedestal (σ left / right)")
        self.cb_specasym.setChecked(True)
        self.cb_specasym.setToolTip("The HIREX pedestal rises faster than it falls: a split Gaussian (one centre,\n"
                                    "σ left and σ right) fits it; untick for a plain Gaussian. The two spikes\n"
                                    "share one σ (spectrometer resolution).")
        self.cb_specasym.toggled.connect(lambda *_: self._draw_spec())
        row.addWidget(self.cb_specasym)
        self.cb_specgauss = QtWidgets.QCheckBox("Gaussian spikes only")
        self.cb_specgauss.setToolTip("Spikes are pseudo-Voigt: (1-η) Gaussian + η Lorentzian, same FWHM, η fitted\n"
                                     "(the HIREX spikes have wings a Gaussian cannot follow). Tick for η = 0.")
        self.cb_specgauss.toggled.connect(lambda *_: self._draw_spec())
        row.addWidget(self.cb_specgauss)
        row.addStretch(1)
        v.addLayout(row)
        self.lbl_specfit = _label("", "muted")
        self.lbl_specfit.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        v.addWidget(self.lbl_specfit)
        g = _glw()
        self.spec_plots, self.spec_regions, self.spec_windows = {}, {}, {}
        mon = self.spec_mode() == "monitors"
        # monitors (p7016): one row per spectrometer; upstream (11456): a 2 x 2 block per spectrometer
        cells = ([(0, 0), (0, 1), (1, 0), (1, 1)] if not mon else [(0, c) for c in range(4)])
        for r, (name, sp) in enumerate(self.cfg.spectrometers.items()):
            r0 = r if mon else 2 * r
            unit = "eV" if sp.eV0 is not None and sp.dE is not None else "px"
            where = f"[{sp.frame}, {sp.px[0]}:{sp.px[1]}]" if sp.frame >= 0 else f"[{sp.px[0]}:{sp.px[1]}]"
            ps = theme.style_plot(g.addPlot(row=r0 + cells[0][0], col=cells[0][1]),
                                  f"{sp.label} {where}" if mon else f"{sp.label}: mean spectrum", unit, "counts")
            ps.addLegend(offset=(-10, 5), labelTextSize='8pt', colCount=5)
            reg = pg.LinearRegionItem(values=(sp.px[0], sp.px[1] - 1), brush=pg.mkBrush(91, 140, 255, 28))
            reg.setZValue(-5)
            reg.sigRegionChangeFinished.connect(lambda *_, n=name: self._spec_region_changed(n))
            ps.addItem(reg)
            self.spec_regions[name] = reg
            self.spec_windows[name] = None
            if mon:
                cols = ("Distribution", "vs shot number", "vs XGM")
            else:                                         # 11456: mean + fit | integral; XGM | integral vs XGM
                cols = ("Integral distribution", "XGM shot by shot", "Integral vs XGM")
            self.spec_plots[name] = (ps,) + tuple(
                theme.style_plot(g.addPlot(row=r0 + cells[c + 1][0], col=cells[c + 1][1]), t, None, None)
                for c, t in enumerate(cols))
        self.xgm_plots = None
        if self.cfg.xgm.source and mon:
            r = len(self.cfg.spectrometers) * (1 if mon else 2)
            names = (("XGM distribution", "XGM vs shot number", "Pump vs probe")
                     if mon else ("XGM distribution", "XGM vs shot number", "Pump diode vs XGM", "Probe diode vs XGM"))
            self.xgm_plots = tuple(theme.style_plot(g.addPlot(row=r if mon else r + c // 2, col=c if mon else c % 2),
                                                    t, None, None) for c, t in enumerate(names))
        if mon:
            for c, f in enumerate((5, 4, 4, 4)):
                g.ci.layout.setColumnStretchFactor(c, f)
        v.addWidget(g)
        return w

    def _spec_region_changed(self, name):
        axis = next((self.scans[s].spec_axis[name] for s in self.sorted_scans()
                     if name in self.scans[s].spec_axis), None)
        if axis is None:
            return
        lo, hi = self.spec_regions[name].getRegion()
        inside = np.flatnonzero((axis >= lo) & (axis <= hi))     # works for a falling eV axis too
        i0, i1 = (int(inside[0]), int(inside[-1]) + 1) if inside.size else (0, 0)
        self.spec_windows[name] = None if (i0 <= 0 and i1 >= len(axis)) else (i0, i1)
        if self.spec_mode() == "monitors" and name in (self.cfg.pump_spec, self.cfg.probe_spec):
            self.recompute()                 # the pump / probe intensity itself changed
        else:
            self._draw_spec()

    def set_spec_visible(self, on):
        on = bool(on)
        self.cfg.spec_enabled = on
        if self.b_spec.isChecked() != on:
            self.b_spec.blockSignals(True)
            self.b_spec.setChecked(on)
            self.b_spec.blockSignals(False)
        self.tabs.setTabVisible(self.spec_tab, on)
        if on:
            self._draw_spec()

    # ============================================================ theme / CRL
    def _theme_text(self):
        dark = theme.mode() == "dark"
        self.b_theme.setText("☀" if dark else "☾")           # icon only: keeps the header narrow
        self.b_theme.setToolTip("Switch to light mode" if dark else "Switch to dark mode")

    def toggle_theme(self):
        old = theme.mode()
        theme.apply(QtWidgets.QApplication.instance(), "light" if old == "dark" else "dark")
        if self.cmb_cmap.currentText() == theme.DEFAULT_CMAP[old]:   # user kept the default: follow theme
            self.set_cmap(theme.DEFAULT_CMAP[theme.mode()])
        self._theme_text()
        self.recompute()

    def set_crl_visible(self, on):
        on = bool(on)
        self.cfg.crl_enabled = on
        if self.b_crl.isChecked() != on:
            self.b_crl.blockSignals(True)
            self.b_crl.setChecked(on)
            self.b_crl.blockSignals(False)
        self.tabs.setTabVisible(self.crl_tab, on)
        if on:
            self._draw_crl()

    # ============================================================ loading
    def log(self, msg):
        self.log_box.appendPlainText(time.strftime("%H:%M:%S ") + msg)
        self.log_box.verticalScrollBar().setValue(self.log_box.verticalScrollBar().maximum())
        self.statusBar().showMessage(msg, 5000)

    def _preset_chosen(self, *_):
        """Switch proposal: 7016 / 11456 load their sources file, custom asks for one.
        The pages differ between proposals, so the window is rebuilt (loaded scans are dropped)."""
        preset = self.cmb_preset.currentData()
        if preset == self.cfg.preset and preset != "custom":
            return
        path = None
        if preset == "custom":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Sources file for a custom proposal", "",
                                                            "YAML / JSON (*.yaml *.yml *.json);;All files (*)")
        self.switch_preset(preset, path or None)

    def switch_preset(self, preset, custom_path=None):
        try:
            cfg = config_for(preset, custom_path)
        except Exception as e:                       # e.g. a file that is not there: say so, keep the window
            self.log(f"proposal {preset}: {type(e).__name__}: {e}")
            QtWidgets.QMessageBox.warning(self, "Sources file", str(e))
            return None
        if preset == "custom" and not custom_path:
            cfg.proposal = self.sp_prop.value()
        new = XTGMidWindow(cfg, self.backend_kind, self.sim_kw)
        new.resize(self.size())
        new.move(self.pos())
        new.show()
        new.log(f"proposal {cfg.proposal or '(not set)'}: sources from "
                f"{getattr(cfg, '_source_file', '') or custom_path or 'built-in defaults'}")
        if preset in ("7016", "11456") and not getattr(cfg, "_source_file", ""):
            new.log(f"{preset}: Sources_{preset}.yaml not found anywhere (also not in {PRESET_DIR}): "
                    "built-in defaults. Re-unzip the package.")
        elif preset == "11456" and str(PRESET_DIR) in getattr(cfg, "_source_file", str(PRESET_DIR)):
            new.log("11456: no Sources_11456.yaml found in the start folder, using the template (placeholders)")
        XTGMidWindow.last = new
        self.close()
        return new

    def _backend_changed(self, kind):
        self.backend_kind = kind
        self.backend = make_backend(kind, self.cfg, **(self.sim_kw if kind == "simulated" else {}))
        self.pills["backend"].setText(kind)
        sims = getattr(self.backend, "scans", lambda: [])()
        if sims and not self.ed_scans.text():                 # hint only: nothing is loaded until Load
            self.ed_scans.setText(f"{min(sims)}-{max(sims)}")

    def _ensure_rois(self):
        """Place the default ROIs on the reference run's image before the other runs are
        reduced (they are reduced with the ROIs as they are at that moment)."""
        d = self.scans.get(self.ref_scan)
        if d is None:
            return
        for det, v in self.views.items():
            if det in d.images:
                v.panel.shape = d.mean_image(det).shape
                if not v.panel.rois:
                    v.panel.defaults()

    def roi_spec(self):
        """{detector: (all ROI geometries, background geometries)} for reducing the runs
        that are not the reference run (switched-off ROIs too, so ticking them is free)."""
        return {det: ([r.geometry() for r in v.panel.rois], v.panel.background_geoms())
                for det, v in self.views.items() if self.cfg.active(det)}

    def load(self, scans, append=False):
        self.cfg.proposal = self.sp_prop.value()
        if not append:
            self.scans.clear()
            self.use.clear()
            self._cache.clear()
            if getattr(self, "ref_scan", None) not in scans:
                self.ref_scan = scans[0] if scans else None
        elif getattr(self, "ref_scan", None) not in self.scans and scans:
            self.ref_scan = scans[0]
        known = delay_file.load(self.delays_path())
        self._typed_order = list(dict.fromkeys((list(getattr(self, '_typed_order', [])) if append else []) + list(scans)))
        scans = sorted(scans, key=lambda s: s != self.ref_scan)    # reference first: it places the ROIs
        ref = [s for s in scans if s == self.ref_scan]
        rest = [s for s in scans if s != self.ref_scan]
        force = getattr(self, "_force_read", False)
        pre = None
        if ref and rest and all(v.panel.rois for d, v in self.views.items() if self.cfg.active(d)):
            pre = self._start_reduce(rest, force)              # ROIs known: the other runs are reduced meanwhile
        keep = getattr(self, "_keep_overview", {})             # new AGIPD tiles: the all-tiles view stays
        self.backend.read_overview = not any(s in keep for s in ref)
        self._set_crop()
        try:
            for s, d in load_many(self.backend, [(s, None) for s in ref]):
                if not isinstance(d, Exception) and s in keep:
                    d.overview = keep[s]
                self._add_loaded(s, d, known)
        finally:
            self.backend.read_overview = True
        self._ensure_rois()
        self._cache_reference()
        for s, d in self._reduce(rest, force=force, pre=pre):
            self._add_loaded(s, d, known)
        self._force_read = False
        self.statusBar().clearMessage()
        self._fill_ref_combo()
        self._fill_bkg_combo()
        self._update_delay_label()
        n_file = sum(self.scans[s].delay_from == "file" for s in scans if s in self.scans)
        dp = self.delays_path()
        if not dp.is_file():
            self.log(f"no delays file {dp} (delays from the data)")
        else:
            self.log(f"{n_file} of {len(scans)} delays filled in from {dp}")
        self._fill_scan_table()
        self._fill_sources()
        self._update_cells_flag()
        self.recompute()
        self.save_rois()

    def _add_loaded(self, s, d, known):
        if isinstance(d, Exception):        # keep going, report in the log
            self.log(f"scan {s}: {type(d).__name__}: {d}")
            return
        d.delay_data, d.delay_from = d.delay, "data"
        if s in known:                      # the delays file wins over the data
            d.delay, d.delay_from = known[s], "file"
        self.scans[s] = d
        self.use.setdefault(s, True)
        self._cache = {k: v for k, v in self._cache.items() if k[1] != s}
        self.log(f"scan {s}: {d.n} shots, delay {d.delay:g} fs")
        for name, what in d.masks.items():
            self.log(f"scan {s}: {name} bad-pixel mask {what}")
        for note in d.notes:
            self.log(f"scan {s}: {note}")

    def _fill_scan_table(self):
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(self.scans))
        order = self.cmb_order.currentText()
        if order == "run number":
            rows = sorted(self.scans)
        elif order == "as typed":
            rows = [s for s in getattr(self, "_typed_order", []) if s in self.scans]
            rows += [s for s in self.scans if s not in rows]
        else:
            rows = self.sorted_scans(all_=True)
        tips = {"data": "read from the data", "file": f"from {self.delays_path().name}",
                "typed": f"typed here, saved to {self.delays_path().name}"}
        for i, s in enumerate(rows):
            d = self.scans[s]
            on = QtWidgets.QTableWidgetItem()
            on.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            on.setCheckState(QtCore.Qt.Checked if self.use[s] else QtCore.Qt.Unchecked)
            on.setData(QtCore.Qt.UserRole, s)
            self.tbl.setItem(i, 0, on)
            for j, val, edit in ((1, str(s), False), (2, "" if np.isnan(d.delay) else f"{d.delay:g}", True),
                                 (3, str(d.n), False), (4, "", False)):
                it = QtWidgets.QTableWidgetItem(val)
                if not edit:
                    it.setFlags(QtCore.Qt.ItemIsEnabled)
                if j == 2:
                    it.setToolTip(f"delay {tips.get(d.delay_from, '')}; type a value to set it, "
                                  "clear it to go back to the data")
                    if d.delay_from != "data":
                        f = it.font()
                        f.setBold(True)
                        it.setFont(f)
                self.tbl.setItem(i, j, it)
        self.tbl.blockSignals(False)

    def _scan_item_changed(self, item):
        s = self.tbl.item(item.row(), 0).data(QtCore.Qt.UserRole)
        if item.column() == 0:
            self.use[s] = item.checkState() == QtCore.Qt.Checked
        elif item.column() == 2:
            self.set_delay(s, item.text())
            QtCore.QTimer.singleShot(0, self._fill_scan_table)     # re-sort / re-style after the edit
        self._fill_sources()
        self._schedule()

    # ------------------------------------------------------------ run -> delay file
    def delays_path(self):
        return delay_file.path_for(self.cfg.proposal)

    def _update_delay_label(self):
        p = self.delays_path()
        n = len(delay_file.load(p))
        self.lbl_delays.setText(f"Typed delays are saved to {p.name} ({n} run{'s' * (n != 1)}) and filled in "
                                "when a run is loaded again. Bold = from that file.")
        self.lbl_delays.setToolTip(str(p))

    def set_delay(self, s, text):
        """Delay of run s typed in the table: saved to the delays file (empty -> removed,
        back to the delay read from the data)."""
        d = self.scans[s]
        table = delay_file.load(self.delays_path())
        try:
            val = float(str(text).strip())
        except ValueError:
            val = np.nan
        if np.isfinite(val):
            d.delay, d.delay_from = val, "typed"
            table[s] = val
        else:
            d.delay, d.delay_from = d.delay_data, "data"
            table.pop(s, None)
        try:
            delay_file.save(self.delays_path(), table)
        except OSError as e:
            self.log(f"could not save {self.delays_path()}: {e}")
        self._update_delay_label()
        self.write_runtable([s])

    def _fill_sources(self):
        for det, view in self.panes().items():
            cur = view.source.currentText()
            view.source.blockSignals(True)
            view.source.clear()
            view.source.addItem(ALL_SCANS)
            for s in self.sorted_scans():
                view.source.addItem(f"scan {s}  (Δt = {self.scans[s].delay:g} fs)", s)
            i = view.source.findText(cur)
            view.source.setCurrentIndex(max(i, 0))
            view.source.blockSignals(False)
            if view is self.mosaic:
                self._draw_mosaic()
            else:
                self._draw_image(det)

    def _show_sources(self):
        lines = [f"{'name':<14}{'source':<52}key"]
        for n, d in self.cfg.detectors.items():
            lines.append(f"{n:<14}{d.data.source:<52}{d.data.key}")
        for n, sp in self.cfg.spectrometers.items():
            lines.append(f"{n:<14}{sp.data.source:<52}{sp.data.key}")
        if self.cfg.apply_mask:
            lines.append("")
            lines.append("bad-pixel masks (mask > 0 -> NaN):")
            for n, d in list(self.cfg.detectors.items()) + list(self.cfg.spectrometers.items()):
                lines.append(f"{n:<14}{mask_key_for(d.data.key, d.mask_key) or '(none)'}")
        else:
            lines.append("")
            lines.append("bad-pixel masks: off")
        lines.append("")
        if not self.cfg.photonize:
            lines.append("photonize Jungfraus: off")
        elif self.cfg.photon_energy_keV and self.cfg.photon_energy_keV > 0:
            lines.append(f"photonize Jungfraus: {self.cfg.photon_energy_keV:g} keV (fixed)")
        else:
            pe = self.cfg.photon_energy
            lines.append(f"photonize Jungfraus: photon energy from {pe.source} / {pe.key}")
        for k in ("pump", "probe", "delay") + self.cfg.CRL_KEYS:
            s = getattr(self.cfg, k)
            lines.append(f"{k:<14}{s.source:<52}{s.key}")
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Data sources")
        box.setText("Source names (PLACEHOLDER = not known yet). Edit them in a YAML file and start with "
                    "--config; --write-config dumps these defaults.")
        box.setDetailedText("\n".join(lines))
        box.exec_() if hasattr(box, "exec_") else box.exec()

    def _update_cells_flag(self):
        """Red flag in the header when a loaded run has a Jungfrau with more than one memory cell."""
        from .backends import CELLS_FLAG
        bad = {s: n for s, d in self.scans.items() for n in d.notes if n.startswith(CELLS_FLAG) and "memory cells" in n}
        self.pill_cells.setVisible(bool(bad))
        if bad:
            self.pill_cells.setText(f"⚠ Jungfrau burst mode: {len(bad)} run{'s' * (len(bad) != 1)}")
            self.pill_cells.setToolTip("More than one memory cell per train (single mode expected):\n"
                                       + "\n".join(f"run {s}: {n}" for s, n in sorted(bad.items())))

    def _update_placeholder_pill(self):
        ph = self.cfg.placeholders()
        self.pill_ph.setVisible(bool(ph))
        self.pill_ph.setText(f"{len(ph)} placeholder{'s' * (len(ph) != 1)}")
        self.pill_ph.setToolTip("Placeholder source names (edit them in the sources file):\n" + "\n".join(ph))
        self.pills["backend"].setText(self.backend_kind)

    # ============================================================ analysis
    def sorted_scans(self, all_=False):
        ss = [s for s in self.scans if all_ or self.use.get(s)]
        return sorted(ss, key=lambda s: (np.nan_to_num(self.scans[s].delay, nan=np.inf), s))

    def _schedule(self, *_):
        self._timer.start()

    def inten(self, s, arm):
        """Per-shot pump or probe intensity of scan s: the diode, or (p7016) the integral of
        the arm's spectrometer inside the band drawn on the spectrometer page."""
        d = self.scans[s]
        name = self.cfg.pump_spec if arm == "pump" else self.cfg.probe_spec
        if self.cfg.intensity_from != "spectrometers" or name not in d.spectra:
            return d.pump if arm == "pump" else d.probe
        win = self.spec_windows.get(name)
        key = ("inten", s, name, win)
        if key not in self._cache:
            self._cache[key] = an.spectrum_integral(d.spectra[name], self.cfg.spectrometers[name].n_edge, win)[0]
        return self._cache[key]

    def roi_values(self, det, scan, roi, bkg):
        """Per-shot ROI signal of a scan; in 'run' background mode minus the mean of the
        background run (its kept shots)."""
        v = self._roi_values(det, scan, roi, bkg)
        mode, run = self.bkg_mode()
        if mode != "run":
            return v
        b = self._roi_values(det, run, roi, bkg)
        keep = self.keep.get(run)
        b = b[keep] if keep is not None and len(keep) == len(b) else b
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return v - np.nanmean(b)

    def _set_crop(self):
        """The reference run keeps only boxes around the ROIs (crop.py): the current ROIs, or
        the default ones (as fractions of the image) for a detector that has none yet."""
        from .rois import DEFAULT_ROIS, GENERIC
        geoms = {}
        for det, v in self.views.items():
            if self.cfg.detectors[det].kind != "image":
                continue                                  # AGIPD stack: small, kept whole
            geoms[det] = ([r.geometry() for r in v.panel.rois] if v.panel.rois else
                          [tuple(x[1:5]) for x in DEFAULT_ROIS.get(det, GENERIC)])
        self.backend.crop_geoms = geoms

    def _roi_values(self, det, scan, roi, bkg):
        key = (det, scan, roi.geometry(), tuple(bkg))
        if key not in self._cache:
            if len(self._cache) > 2000:        # old ROI positions
                self._cache.clear()
            d = self.scans[scan]
            if det in d.stats:                 # not the reference run: numbers kept at load time
                v = d.stats[det].signal(roi.geometry(), bkg)
                if v is None:                  # ROI moved since: this run must be read again
                    self._stale.add(scan)
                    return np.full(d.n, np.nan)
                self._cache[key] = v
            else:
                try:
                    self._cache[key] = an.roi_signal(d.images[det], roi.geometry(), bkg)
                except OutsideCrop:            # reference run: ROI moved out of the kept boxes
                    self._stale.add(scan)
                    return np.full(d.n, np.nan)
        v = self._cache[key]
        if self.per_pixel():
            n = self._roi_npx(det, scan, roi)
            v = v / n if n else np.full(len(v), np.nan)
        return v

    def per_pixel(self):
        return hasattr(self, "cmb_value") and self.cmb_value.currentIndex() == 1

    def _roi_npx(self, det, scan, roi):
        """Pixels of the ROI that are ever finite in this scan (masked / gap pixels do not count)."""
        key = ("npx", det, scan, roi.geometry())
        if key not in self._cache:
            d = self.scans[scan]
            if det in d.stats:
                from .reduce import geom_key
                n = d.stats[det].npx.get(geom_key(roi.geometry()), 0)
            else:
                try:
                    n = an.roi_stats(d.images[det], roi.geometry())[1]
                except OutsideCrop:
                    self._stale.add(scan)
                    return 0
            self._cache[key] = n
        return self._cache[key]

    # ------------------------------------------------------------ reference run / light runs
    def _fill_ref_combo(self):
        self.cmb_ref.blockSignals(True)
        self.cmb_ref.clear()
        for s in sorted(self.scans):
            self.cmb_ref.addItem(f"{s}  (all images)" if s == self.ref_scan else str(s), s)
        i = self.cmb_ref.findData(self.ref_scan)
        self.cmb_ref.setCurrentIndex(max(i, 0))
        self.cmb_ref.blockSignals(False)

    def set_reference(self, scan):
        """Make `scan` the run whose images are kept; the old one is reduced to numbers."""
        if scan is None or scan == self.ref_scan or scan not in self.scans:
            return
        old, self.ref_scan = self.ref_scan, scan
        self.log(f"reference run: {scan} (all images kept); run {old} keeps only its numbers")
        self._reread([s for s in (old, scan) if s in self.scans])
        self._fill_ref_combo()
        self._fill_bkg_combo()

    def _reread(self, scans, merge=False):
        """Bring runs up to date with the current ROIs / reference run, keeping delay and
        'use': the reference run is read with all its images, the others come from their
        cache files (only ROIs not reduced before are read from the run files)."""
        def replace(s, d):
            if isinstance(d, Exception):
                self.log(f"scan {s}: {type(d).__name__}: {d}")
                return
            old = self.scans[s]
            d.delay, d.delay_data, d.delay_from = old.delay, old.delay_data, old.delay_from
            self.scans[s] = d
            self._cache = {k: v for k, v in self._cache.items() if k[1] != s}

        for s in scans:                                   # a reference run leaving: its numbers from its images
            if s != self.ref_scan and s in self.scans and self.scans[s].images:
                self._cache_reference(s)
        if self.ref_scan in scans:
            self.statusBar().showMessage(f"reading run {self.ref_scan} with all its images")
            QtWidgets.QApplication.processEvents()
            self._set_crop()
            for s, d in load_many(self.backend, [(self.ref_scan, None)]):
                replace(s, d)
            self._cache_reference()
        for s, d in self._reduce([s for s in scans if s != self.ref_scan]):
            replace(s, d)
        self.statusBar().clearMessage()
        if getattr(self, "pos_win", None) is not None:
            self.pos_win._cache.clear()
        self.recompute()

    def recalc_stale(self):
        stale = sorted(self._stale & set(self.scans))
        if stale:
            self.log(f"ROIs changed: reading runs {', '.join(map(str, stale))} again")
            self._reread(stale, merge=True)
            self.save_rois()

    def _update_stale(self):
        n = len(self._stale & set(self.scans))
        self.b_recalc.setVisible(n > 0)
        self.b_recalc.setText(f"Recalculate {n} run{'s' * (n != 1)} for the new ROIs")

    # ------------------------------------------------------------ reduction engine + cache
    def _start_reduce(self, scans, force=False):
        """Start the engine on these runs in a background thread (worker processes for real
        data) while the reference run is read here.  Handed to _reduce(pre=...)."""
        import threading
        pre = dict(spec=self.roi_spec(), out=[], t0=time.time(), scans=list(scans))

        def work():
            try:
                for item in compute.ensure_many(self.backend, scans, pre["spec"], force=force):
                    pre["out"].append(item)
            except Exception as e:      # noqa: BLE001 - _reduce falls back to the normal path
                pre["error"] = e
        pre["thread"] = threading.Thread(target=work, daemon=True)
        pre["thread"].start()
        return pre

    def _reduce(self, scans, force=False, pre=None):
        """Have the engine (compute.py) bring the cache files of these runs up to date with
        the current ROIs, then load them (only their numbers).  Yields (scan, ScanData or
        the exception).  pre: the same work already started by _start_reduce."""
        if not scans:
            return
        spec, t0, n_done, did = self.roi_spec(), time.time(), 0, {}

        def tick():
            self._timer.stop()                     # no redraw with half of the runs loaded
            self.statusBar().showMessage(f"reducing {len(scans)} runs ({n_done} done, {time.time() - t0:.0f} s)")
            QtWidgets.QApplication.processEvents()
            self._timer.stop()

        results = None
        if pre is not None:
            t0 = pre["t0"]
            while pre["thread"].is_alive():
                n_done = len(pre["out"])
                tick()
                pre["thread"].join(0.1)
            if "error" not in pre and pre["spec"] == spec and pre["scans"] == list(scans):
                results = pre["out"]               # else: ROIs changed meanwhile, bring the files up to date
        n_done = 0
        for s, info in (results if results is not None else
                        compute.ensure_many(self.backend, scans, spec, force=force and pre is None, tick=tick)):
            n_done += 1
            if isinstance(info, Exception):
                yield s, info
                continue
            did[info["did"]] = did.get(info["did"], 0) + 1
            try:
                yield s, store.load_light(info["path"], detectors=list(self.cfg.active_image_detectors()))
            except Exception as e:      # noqa: BLE001 - reported by the caller
                yield s, e
        words = {"cached": "from the cache", "rois": "new ROIs only", "read": "read"}
        self.log(f"{len(scans)} runs in {time.time() - t0:.1f} s: "
                 + ", ".join(f"{n} {words[k]}" for k, n in did.items()))

    def _cache_reference(self, s=None):
        """Write the numbers of a run whose images are in memory (the reference run) to its
        cache file, so it needs no reading when it is no longer the reference."""
        s = self.ref_scan if s is None else s
        d = self.scans.get(s)
        if d is None or not d.images:
            return
        from .reduce import reduce_images
        try:
            fp, path = compute.fp_of(self.backend), store.run_path(self.cfg, self.backend.name, s)
            spec = compute.full_rois(self.cfg, self.roi_spec())
            st = store.status(path, fp, spec)
            if st == "ok":
                return
            stats = {det: reduce_images(d.images[det], d.train, *spec[det]) for det in spec if det in d.images}
            if st == "none":
                store.write_run(path, d, fp, stats=stats, ptag=store.param_tag(self.cfg))
            else:
                store.add_stats(path, stats)
        except Exception as e:          # noqa: BLE001 - e.g. a read-only folder: no cache, still works
            self.log(f"scan {s}: cache not written ({type(e).__name__}: {e})")

    # ------------------------------------------------------------ ROI database
    def det_rois(self):
        return {det: v.panel.to_dicts() for det, v in self.views.items()}

    def agipd_tiles(self) -> dict:
        """{AGIPD stacked-tiles detector: its tiles} (empty without AGIPD)."""
        return {n: list(d.tiles) for n, d in self.cfg.detectors.items() if d.kind == "agipd_tiles"}

    def save_rois(self):
        """Save the ROIs on screen (and the AGIPD tiles they sit on) as the last ROIs and as
        the ROIs of the loaded runs."""
        cur = json_dumps([self.det_rois(), self.agipd_tiles()])
        runs = tuple(sorted(self.scans))
        if (cur, runs) == getattr(self, "_rois_saved", None):
            return
        if roidb.save(self.cfg.proposal, self.det_rois(), runs, tiles=self.agipd_tiles()):
            self._rois_saved = (cur, runs)
        else:
            self.log(f"ROIs could not be saved to {roidb.path_for(self.cfg.proposal)}")
        self._fill_roirun_combo()
        self.write_runtable()

    def write_runtable(self, runs=None):
        """Update runs_<proposal>.csv (run, delay and its origin, trains, ROIs, tiles, time)."""
        runs = sorted(self.scans) if runs is None else runs
        if not runs:
            return
        det_rois, tiles = self.det_rois(), self.agipd_tiles()
        rows = {s: dict(delay_fs=self.scans[s].delay, delay_from=self.scans[s].delay_from,
                        n_trains=self.scans[s].n, det_rois=det_rois, tiles=tiles) for s in runs}
        if not runtable.update(self.cfg.proposal, rows):
            self.log(f"could not write {runtable.path_for(self.cfg.proposal)}")

    def _restore_rois(self):
        e = roidb.entry(self.cfg.proposal)
        if e.get("detectors"):
            self._apply_saved(e, reload=False)
            self.log(f"ROIs of the last session restored ({roidb.path_for(self.cfg.proposal)})")
        else:
            self.log(f"no saved ROIs in {roidb.path_for(self.cfg.proposal)}")
        self._fill_roirun_combo()

    def _apply_saved(self, e, reload=True):
        """Put back saved ROIs ({'detectors': ..., 'tiles': ...}): first the AGIPD tiles they
        were drawn on, then the ROIs.  Loaded runs are read again if the tiles changed."""
        new_tiles = {n: list(t) for n, t in (e.get("tiles") or {}).items()
                     if n in self.cfg.detectors and self.cfg.detectors[n].kind == "agipd_tiles" and t}
        changed = any(self.cfg.detectors[n].tiles != t for n, t in new_tiles.items())
        for n, t in new_tiles.items():
            self.cfg.detectors[n].tiles = t
        if new_tiles and self.mosaic is not None:
            self.mosaic.ed_tiles.setText(" ".join(map(str, next(iter(new_tiles.values())))))
            self.mosaic._mark()
        self._set_det_rois(e.get("detectors") or {})
        if changed and reload and self.scans:
            self.log(f"AGIPD tiles to analyse: {' '.join(map(str, next(iter(new_tiles.values()))))}")
            self._keep_overview = {s: d.overview for s, d in self.scans.items() if d.overview}
            try:
                self.reload_scans()
            finally:
                self._keep_overview = {}

    def _set_det_rois(self, det_rois):
        for det, rois in det_rois.items():
            if det in self.views and rois:
                self.views[det].panel.set_dicts(rois)

    def use_rois_of_run(self, run):
        if run is None:
            return
        e = roidb.entry(self.cfg.proposal, run)
        if not e.get("detectors"):
            self.log(f"no ROIs saved for run {run}")
            return
        self._apply_saved(e)
        self.log(f"ROIs of run {run} loaded")
        self._schedule()

    def rois_from_file(self, path=None):
        """ROIs (and AGIPD tiles) of an exported .h5 file, or of a ROI file (.json)."""
        if path is None:
            from .delays import start_dir
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "ROIs from an exported file", str(start_dir()),
                                                            "Exported data or ROI files (*.h5 *.json)")
            if not path:
                return
        from pathlib import Path
        from . import export
        from .delays import start_dir
        try:
            e = export.rois(path) if export.is_reduced(path) else {"detectors": roidb.read_roi_file(path)}
        except Exception as ex:      # noqa: BLE001
            self.log(f"no ROIs read from {path}: {type(ex).__name__}: {ex}")
            return
        e["detectors"] = {self._det_key(k): v for k, v in (e.get("detectors") or {}).items()}
        e["tiles"] = {self._det_key(k): v for k, v in (e.get("tiles") or {}).items()}
        self._apply_saved(e)
        self.log(f"ROIs loaded from {Path(path).name}")
        self._schedule()

    def _det_key(self, k):
        """Detector key from a key or a label (Jung_diffraction -> jf1)."""
        if k in self.cfg.detectors:
            return k
        return next((n for n, d in self.cfg.detectors.items() if d.label == k), k)

    def _fill_roirun_combo(self):
        if not hasattr(self, "cmb_roirun"):
            return
        cur = self.cmb_roirun.currentData()
        self.cmb_roirun.clear()
        for r in roidb.runs_with_rois(self.cfg.proposal):
            self.cmb_roirun.addItem(str(r), r)
        i = self.cmb_roirun.findData(cur)
        self.cmb_roirun.setCurrentIndex(max(i, 0))

    def closeEvent(self, ev):
        self.save_rois()
        super().closeEvent(ev)

    def memory_mb(self) -> float:
        tot = 0
        for d in self.scans.values():
            tot += sum(a.nbytes for a in d.images.values() if a is not None)
            tot += sum(st.nbytes for st in d.stats.values())
            if not getattr(d.spectra, "lazy", False):            # cached runs: spectra stay on disk
                tot += sum(a.nbytes for a in d.spectra.values() if a is not None)
        return tot / 1e6

    def signal_keys(self):
        """(label, detector, roi) for every signal ROI.  Label = the ROI name; only when two
        detectors have a ROI of the same name is a short detector tag added (JF1, JF2 …)."""
        rois = [(det, r) for det, view in self.views.items() if self.cfg.active(det)
                for r in view.panel.signal_rois()]
        count = {}
        for _, r in rois:
            count[r.name] = count.get(r.name, 0) + 1
        out, seen = [], {}
        for det, r in rois:
            label = r.name
            if count[r.name] > 1:
                tag = self.cfg.detectors[det].label.replace("Jung_", "").replace("Jungfrau ", "JF")
                label = f"{r.name} [{tag}]"
            seen[label] = seen.get(label, 0) + 1
            if seen[label] > 1:                     # same name twice on one detector: keep both
                label += f" ({seen[label]})"
            out.append((label, det, r))
        return out

    def recompute(self):
        scans = self.sorted_scans()
        self._stale = set()
        cut, skipped = {}, {}
        self._fill_roi_combo(self.cmb_cutroi)
        for s in scans:
            r = {}
            self.keep[s] = an.clean_scan(self.inten(s, 'pump'), self.inten(s, 'probe'), self.sp_mad.value(),
                                         self.sp_min.value(), self.cb_pos.isChecked(), report=r,
                                         threshold=self.sp_pos.value())
            self._roi_cut(s, r)
            for k, v in r["cut"].items():
                cut[k] = cut.get(k, 0) + v
            for k in r["skipped"]:
                skipped.setdefault(k, []).append(s)
        txt = "cut: " + (", ".join(f"{v} {k}" for k, v in cut.items() if v) or "none")
        if skipped:
            txt += "<br><span style='color:#e0a030'>not applied (would cut all shots): " + "; ".join(
                f"{k} in scan {', '.join(map(str, v))}" for k, v in skipped.items()) + "</span>"
            msg = "; ".join(f"{k}: scans {', '.join(map(str, v))}" for k, v in skipped.items())
            if msg != getattr(self, "_last_skip_msg", None):
                self.log(f"cut skipped, it would remove every shot ({msg})")
                self._last_skip_msg = msg
        self.lbl_cuts.setText(txt)
        for i in range(self.tbl.rowCount()):
            s = self.tbl.item(i, 0).data(QtCore.Qt.UserRole)
            if s in self.keep and self.use.get(s):
                self.tbl.blockSignals(True)
                self.tbl.item(i, 4).setText(str(int(self.keep[s].sum())))
                self.tbl.blockSignals(False)
        self._fill_normroi()
        self._compute_series(scans)
        self._draw_delay(scans)
        cur = self.cmb_sig.currentText()
        self.cmb_sig.blockSignals(True)
        self.cmb_sig.clear()
        self.cmb_sig.addItems([k[0] for k in self.signal_keys()])
        self.cmb_sig.setCurrentIndex(max(self.cmb_sig.findText(cur), 0))
        self.cmb_sig.blockSignals(False)
        self._draw_corr()
        self._draw_crl()
        self._draw_spec()
        self._draw_param()
        self._draw_prof()
        if getattr(self, "pos_win", None) is not None:
            self.pos_win.refresh()
        self.fit_page.refresh()
        n_all = sum(self.scans[s].n for s in scans)
        n_keep = sum(int(self.keep[s].sum()) for s in scans)
        delays = {self.scans[s].delay for s in scans if np.isfinite(self.scans[s].delay)}
        self.pills["scans"].setText(f"{len(scans)} scans")
        self.pills["delays"].setText(f"{len(delays)} delays")
        self.pills["shots"].setText(f"{n_keep}/{n_all} shots kept")
        self.pills["memory"].setText(f"{self.memory_mb():.0f} MB")
        self.pills["memory"].setToolTip("memory used by the loaded runs (reference run: all images;\n"
                                        "other runs: only their numbers)")
        self._update_stale()
        self._update_bkg_flag()
        if getattr(self, "cb_autosave", None) is not None and self.cb_autosave.isChecked() and self.series:
            self._autosave_timer.start()

    def roi_cut(self):
        """((label, det, roi), min or None, max or None) of the 'cut on ROI' setting, or None."""
        if not hasattr(self, "cmb_cutroi"):
            return None
        lo = self.sp_cutmin.value() if self.cb_cutmin.isChecked() else None
        hi = self.sp_cutmax.value() if self.cb_cutmax.isChecked() else None
        k = next((k for k in self.signal_keys() if k[0] == self.cmb_cutroi.currentText()), None)
        return None if k is None or (lo is None and hi is None) else (k, lo, hi)

    def _roi_cut(self, s, report):
        """Drop from keep[s] the shots whose ROI signal is outside [min, max] (see roi_cut)."""
        c = self.roi_cut()
        if c is None:
            return
        (label, det, roi), lo, hi = c
        v = np.asarray(self._roi_values(det, s, roi, self.bkg_geoms(det)), float)
        if not self.per_pixel():                         # the cut is always on the mean per pixel
            n = self._roi_npx(det, s, roi)
            v = v / n if n else np.full(len(v), np.nan)
        ok = np.isfinite(v)
        if lo is not None:
            ok &= v >= lo
        if hi is not None:
            ok &= v <= hi
        keep = self.keep[s]
        name = (f"{label} outside [{lo:g}, {hi:g}]" if lo is not None and hi is not None
                else f"{label} < {lo:g}" if lo is not None else f"{label} > {hi:g}")
        if len(ok) != len(keep) or not (keep & ok).any():
            report["skipped"].append(name)               # would remove every shot: not applied
            return
        report["cut"][name] = int((keep & ~ok).sum())
        self.keep[s] = keep & ok

    def _fill_normroi(self):
        """ROIs offered as normaliser: the signal ROIs (kept selection if still there)."""
        self._fill_roi_combo(self.cmb_normroi)

    def _fill_roi_combo(self, cmb):
        """none + the signal ROIs (kept selection if still there)."""
        cur = cmb.currentText()
        names = ["none"] + [k[0] for k in self.signal_keys()]
        if [cmb.itemText(i) for i in range(cmb.count())] != names:
            cmb.blockSignals(True)
            cmb.clear()
            cmb.addItems(names)
            cmb.setCurrentIndex(max(cmb.findText(cur), 0))
            cmb.blockSignals(False)

    def norm_roi(self):
        """(label, det, roi) chosen in 'and by ROI', or None."""
        name = self.cmb_normroi.currentText() if hasattr(self, "cmb_normroi") else "none"
        return next((k for k in self.signal_keys() if k[0] == name), None)

    def norm_label(self) -> str:
        n, k = self.cmb_norm.currentText(), self.norm_roi()
        if k is None:
            return n
        return k[0] if n == "none" else f"{k[0]} x {n}"

    def norm_values(self, s) -> np.ndarray:
        """Per-shot normaliser of run s (all shots): pump / probe choice x the chosen ROI."""
        v = an.normaliser(self.cmb_norm.currentText(), self.inten(s, 'pump'), self.inten(s, 'probe'))
        k = self.norm_roi()
        if k is not None:
            _, det, roi = k
            r = np.asarray(self.roi_values(det, s, roi, self.bkg_geoms(det)), float).copy()
            r[~np.isfinite(r) | (r == 0)] = np.nan
            v = v * r
        return v

    def _compute_series(self, scans):
        """series[label] = dict(raw=(t, y, e, n), norm=(t, y, e, n), color)."""
        self.series = {}
        delays = [self.scans[s].delay for s in scans]
        for label, det, roi in self.signal_keys():
            bkg = self.bkg_geoms(det)
            sig = [self.roi_values(det, s, roi, bkg)[self.keep[s]] for s in scans]
            nrm = [self.norm_values(s)[self.keep[s]] for s in scans]
            ones = [np.ones_like(x) for x in sig]
            per_run = {s: dict(raw=(d, *an.ratio_of_means(a, o)[:2]), norm=(d, *an.ratio_of_means(a, b)[:2]))
                       for s, d, a, o, b in zip(scans, delays, sig, ones, nrm)}
            self.series[label] = dict(raw=an.delay_series(delays, sig, ones),
                                      norm=an.delay_series(delays, sig, nrm), color=roi.color,
                                      det=det, dash=det != next(iter(self.views)), per_run=per_run,
                                      name=re.sub(r" \[[^\]]*\]", "", label))
        self.bkg_series = {}
        multi = len([d for d in self.views if self.cfg.active(d)]) > 1
        for det, view in self.views.items():
            if not self.cfg.active(det):
                continue
            for roi in view.panel.rois:
                if not (roi.background and roi.enabled):
                    continue
                label = f"bkg: {roi.name}" + (f" [{self.cfg.detectors[det].label.replace('Jung_', '')}]" if multi else "")
                sig = [self._roi_values(det, s, roi, ())[self.keep[s]] for s in scans]
                nrm = [self.norm_values(s)[self.keep[s]] for s in scans]
                ones = [np.ones_like(x) for x in sig]
                per_run = {s: dict(raw=(d, *an.ratio_of_means(a, o)[:2]), norm=(d, *an.ratio_of_means(a, b)[:2]))
                           for s, d, a, o, b in zip(scans, delays, sig, ones, nrm)}
                self.bkg_series[label] = dict(raw=an.delay_series(delays, sig, ones),
                                              norm=an.delay_series(delays, sig, nrm), color=roi.color,
                                              det=det, per_run=per_run, name=f"bkg: {roi.name}")

    def all_series(self) -> dict:
        """Signal ROI curves, then the background ROI curves ('bkg: ...'): what Fit, Compare
        and the export offer."""
        return {**self.series, **getattr(self, "bkg_series", {})}

    def _curve(self, p, t, y, e, color, name, dash=False, style=None):
        """Data points + error bars.  Hiding the curve (click its legend entry) hides its error
        bars too and rescales the y axis to the curves still shown."""
        if len(t) == 0:
            return None
        style = style or (QtCore.Qt.DashLine if dash else QtCore.Qt.SolidLine)
        y_, e_ = np.asarray(y, float), np.nan_to_num(np.asarray(e, float))
        if self._is_log(p):                    # the view is in log10 units: bars and limits too
            with np.errstate(invalid="ignore", divide="ignore"):
                ly = np.where(y_ > 0, np.log10(y_), np.nan)
                top = np.log10(y_ + e_) - ly
                low = y_ - e_
                bot = np.where(low > 0, ly - np.log10(np.where(low > 0, low, 1)), top)
            eb = pg.ErrorBarItem(x=np.asarray(t, float), y=ly, top=np.nan_to_num(top),
                                 bottom=np.nan_to_num(bot), beam=0,
                                 pen=pg.mkPen(tuple(color[:3]) + (230,), width=1.5))
            lims = (ly - bot, ly + top)
        else:
            eb = theme.error_bars(t, y, e, color)
            lims = (y_ - e_, y_ + e_)
        p.addItem(eb)
        c = p.plot(t, y, pen=pg.mkPen(color, width=1, style=style), symbol="o", symbolSize=4,
                   symbolBrush=color, symbolPen=None, name=name)
        c._eb = eb
        c._err = np.asarray(e, float)
        c._ylims = lims

        def shown():
            eb.setVisible(c.isVisible())
            self.rescale_y(p)
        c.visibleChanged.connect(shown)
        return c

    @staticmethod
    def _is_log(p):
        return bool(getattr(p, "_log_y", False))

    def _log_box(self, plots, redraw):
        """'log y' check box: plots() get a log10 y axis (points <= 0 are not drawn)."""
        cb = QtWidgets.QCheckBox("log y")
        cb.setToolTip("log scale on the y axis of these plots (points at or below zero are not drawn)")

        def toggled(on):
            for p in plots():
                p._log_y = on
                p.getAxis("left").logTickValues = _log_ticks    # labels at 1, 2, 5 x 10^n only
                p.setLogMode(y=on)
            redraw()
        cb.toggled.connect(toggled)
        return cb

    @staticmethod
    def rescale_y(p):
        """y axis of plot p to the curves (with error bars) that are shown; x is left alone."""
        lo, hi = [], []
        for it in p.listDataItems():
            lims = getattr(it, "_ylims", None)
            if it.isVisible() and lims is not None:
                lo.append(lims[0])
                hi.append(lims[1])
        if not lo:
            return
        lo, hi = np.concatenate(lo), np.concatenate(hi)
        ok = np.isfinite(lo) & np.isfinite(hi)
        if not ok.any():
            return
        a, b = float(lo[ok].min()), float(hi[ok].max())
        if getattr(p, "_include_zero", False):              # keep the zero line in view
            a, b = min(a, 0.0), max(b, 0.0)
        if b <= a:
            a, b = a - 0.5, b + 0.5
        p.getViewBox().setYRange(a, b, padding=0.05)

    def _draw_delay(self, scans):
        for p in (self.p_raw, self.p_norm, self.p_diode):
            p.clear()
        hidden = self._hidden = getattr(self, "_hidden", set())
        pairs = []
        rows = [(label, s, None) for label, s in self.series.items()]
        rows += [(label, s, QtCore.Qt.DotLine) for label, s in getattr(self, "bkg_series", {}).items()]
        for label, s, style in rows:
            a = self._curve(self.p_raw, *s["raw"][:3], s["color"], label, s.get("dash", False), style)
            b = self._curve(self.p_norm, *s["norm"][:3], s["color"], label, s.get("dash", False), style)
            pairs.append((label, a, b))
        for label, a, b in pairs:               # legend click on the top plot: same curve below too
            if a is None:
                continue

            def sync(label=label, a=a, b=b):
                (hidden.discard if a.isVisible() else hidden.add)(label)
                if b is not None and b.isVisible() != a.isVisible():
                    b.setVisible(a.isVisible())
            a.visibleChanged.connect(sync)
            if label in hidden:
                a.setVisible(False)
        for p in (self.p_raw, self.p_norm, self.p_diode):   # fit the curves shown, also after a ROI is switched off
            self.rescale_y(p)
        delays = [self.scans[s].delay for s in scans]
        for name, attr, color in (("pump", "pump", theme.PUMP), ("probe", "probe", theme.PROBE)):
            vals = [self.inten(s, attr)[self.keep[s]] for s in scans]
            t, y, e, _ = an.delay_series(delays, vals, [np.ones_like(v) for v in vals])
            self._curve(self.p_diode, t, y, e, color, name)
        theme.set_title(self.p_norm, f"Normalised by {self.norm_label()}")

    def _scatter(self, p, x, y, colors, title=None, with_r=True, profile=False):
        p.clear()
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum():
            if colors is None:
                brushes = pg.mkBrush(theme.neutral(120))
            else:                       # one QBrush per distinct colour keeps pyqtgraph's symbol cache hot
                u, inv = np.unique(np.asarray(colors)[ok], axis=0, return_inverse=True)
                brushes = np.array([pg.mkBrush(*c) for c in u.tolist()], dtype=object)[inv.ravel()]
            p.addItem(pg.ScatterPlotItem(x[ok], y[ok], size=5, pen=None, brush=brushes))
        if profile and ok.sum() > 20:      # binned mean of y vs x: shows non-linear dependence
            edges = np.unique(np.nanpercentile(x[ok], np.linspace(2, 98, 13)))
            idx = np.digitize(x[ok], edges)
            xm = [np.nanmean(x[ok][idx == i]) for i in range(1, len(edges)) if (idx == i).sum() > 3]
            ym = [np.nanmean(y[ok][idx == i]) for i in range(1, len(edges)) if (idx == i).sum() > 3]
            p.plot(xm, ym, pen=pg.mkPen(theme.pal()["text"], width=1.5), symbol="o", symbolSize=4,
                   symbolBrush=theme.pal()["text"], symbolPen=None)
        if title:
            r = an.pearson(x, y) if with_r else np.nan
            theme.set_title(p, f"{title}  ·  r = {r:.2f}" if np.isfinite(r) else title)

    def _concat(self, fn):
        scans = self.sorted_scans()
        if not scans:
            return np.array([])
        return np.concatenate([np.asarray(fn(s), float)[self.keep[s]] for s in scans])

    def _delay_colors(self):
        scans = self.sorted_scans()
        if not scans:
            return np.zeros((0, 4), np.uint8)
        t = self._concat(lambda s: np.full(self.scans[s].n, self.scans[s].delay))
        fin = np.isfinite(t)
        lo, hi = (np.min(t[fin]), np.max(t[fin])) if fin.any() else (0, 1)
        u = np.where(fin, (t - lo) / max(hi - lo, 1e-9), 0.5)
        cols = pg.colormap.get("viridis").map(u, mode="byte")
        cols[:, 3] = 150
        return cols

    def _draw_corr(self):
        pump = self._concat(lambda s: self.inten(s, 'pump'))
        probe = self._concat(lambda s: self.inten(s, 'probe'))
        cols = self._delay_colors()
        self._scatter(self.c_pp, probe, pump, cols, "Pump vs probe")
        self._cut_marks(self.c_pp, self._concat_cut(lambda s: self.inten(s, 'probe')),
                        self._concat_cut(lambda s: self.inten(s, 'pump')))
        if self.cmb_diode_view.currentText() == "vs shot number":
            self._draw_diode_trace()
        else:
            for p, x, c, name in ((self.c_hpu, pump, theme.PUMP, "pump"), (self.c_hpr, probe, theme.PROBE, "probe")):
                p.clear()
                theme.set_title(p, self.arm_label(name).capitalize())
                p.setLabel("bottom", name)
                p.setLabel("left", "shots")
                x = x[np.isfinite(x)]
                if x.size:
                    h, e = np.histogram(x, bins=50)
                    p.plot(e, h, stepMode="center", fillLevel=0, brush=c + (110,), pen=pg.mkPen(c, width=1))
        keys = {k[0]: k for k in self.signal_keys()}
        sel = keys.get(self.cmb_sig.currentText())
        for p in (self.c_spu, self.c_spr, self.c_sn):
            p.clear()
        if sel is None or not self.sorted_scans():
            return
        _, det, roi = sel
        bkg = self.bkg_geoms(det)
        sig = self._concat(lambda s: self.roi_values(det, s, roi, bkg))
        nrm_name = self.norm_label()
        nrm = self._concat(self.norm_values)
        self._scatter(self.c_spu, pump, sig, cols, f"{roi.name} vs pump")
        self._scatter(self.c_spr, probe, sig, cols, f"{roi.name} vs probe")
        self._scatter(self.c_sn, nrm, sig, cols, f"{roi.name} vs {nrm_name}")
        self.c_sn.setLabel("bottom", nrm_name)
        cut = self._concat_cut(lambda s: self.roi_values(det, s, roi, bkg))
        for p, fx in ((self.c_spu, lambda s: self.inten(s, 'pump')), (self.c_spr, lambda s: self.inten(s, 'probe')),
                      (self.c_sn, self.norm_values)):
            self._cut_marks(p, self._concat_cut(fx), cut)

    def _concat_cut(self, fn):
        """Like _concat, but the shots that the cuts removed."""
        scans = self.sorted_scans()
        if not scans:
            return np.array([])
        return np.concatenate([np.asarray(fn(s), float)[~self.keep[s]] for s in scans])

    @staticmethod
    def _cut_marks(p, x, y):
        """Cut shots as grey x (as on the diode-vs-shot plots), behind the kept points."""
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.any():
            it = pg.ScatterPlotItem(x[ok], y[ok], size=6, symbol="x", pen=pg.mkPen(theme.neutral(160)), brush=None)
            it.setZValue(-1)
            p.addItem(it)

    def spec_integrals(self, name):
        """(integral, pump, probe, scans) over kept shots of used scans, or None if no data."""
        scans = [s for s in self.sorted_scans() if name in self.scans[s].spectra]
        if not scans:
            return None
        integ = np.concatenate([self.spec_values(s, name)[self.keep[s]] for s in scans])
        pump = np.concatenate([self.inten(s, 'pump')[self.keep[s]] for s in scans])
        probe = np.concatenate([self.inten(s, 'probe')[self.keep[s]] for s in scans])
        return integ, pump, probe, scans

    def spec_values(self, s, name):
        """Per-shot integral of spectrometer `name` in scan s, inside its band."""
        if self.spec_mode() == "monitors" and name in (self.cfg.pump_spec, self.cfg.probe_spec):
            return self.inten(s, "pump" if name == self.cfg.pump_spec else "probe")
        sp, win = self.cfg.spectrometers[name], self.spec_windows.get(name)
        key = ("spec", s, name, win)
        if key not in self._cache:
            self._cache[key] = an.spectrum_integral(self.scans[s].spectra[name], sp.n_edge, win)[0]
        return self._cache[key]

    def _spec_sum(self, s, name):
        """(sum, count) over the kept shots of scan s of its finite spectrum values, per pixel."""
        key = ("specsum", s, name, hash(self.keep[s].tobytes()))
        if key not in self._cache:
            a = self.scans[s].spectra[name][self.keep[s]]
            fin = np.isfinite(a)
            self._cache[key] = np.array([np.where(fin, a, 0).sum(axis=0), fin.sum(axis=0)], float)
        return self._cache[key]

    def _hist(self, p, x, color, title, xlabel):
        p.clear()
        theme.set_title(p, title)
        p.setLabel("bottom", xlabel)
        p.setLabel("left", "shots")
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if x.size:
            h, e = np.histogram(x, bins=50)
            p.plot(e, h, stepMode="center", fillLevel=0, brush=tuple(color[:3]) + (110,),
                   pen=pg.mkPen(tuple(color[:3]), width=1))

    def _trace(self, p, fn, color, title, ylabel):
        """fn(s) -> per-shot values vs shot number, scans in acquisition (scan-number) order.
        Kept shots coloured, cut shots grey ×; dashed lines mark scan boundaries."""
        p.clear()
        theme.set_title(p, title)
        p.setLabel("bottom", "shot number (scan order)")
        p.setLabel("left", ylabel)
        scans = sorted(s for s in self.scans if self.use.get(s))
        vals = [(s, fn(s)) for s in scans]
        vals = [(s, np.asarray(y, float)) for s, y in vals if y is not None]
        if not vals:
            return
        y = np.concatenate([v for _, v in vals])
        keep = np.concatenate([self.keep.get(s, np.ones(self.scans[s].n, bool)) for s, _ in vals])
        x = np.arange(len(y))
        c = tuple(color[:3])
        p.plot(x[~keep], y[~keep], pen=None, symbol="x", symbolSize=6, symbolPen=pg.mkPen(theme.neutral(160)))
        p.plot(x[keep], y[keep], pen=pg.mkPen(c + (90,), width=1), symbol="o", symbolSize=3,
               symbolBrush=c, symbolPen=None)
        start = 0
        for s, v in vals:
            if start:
                p.addItem(pg.InfiniteLine(start, angle=90, pen=pg.mkPen(theme.neutral(90), style=QtCore.Qt.DashLine)))
            start += len(v)

    def xgm_values(self, s):
        x = self.scans[s].xgm
        return None if x is None else np.asarray(x, float)

    def _spec_color(self, name):
        if name == self.cfg.pump_spec:
            return theme.PUMP
        if name == self.cfg.probe_spec:
            return theme.PROBE
        return theme.neutral()

    def _draw_spec(self):
        if not hasattr(self, "spec_plots") or not self.cfg.spec_enabled:
            return
        mon = self.spec_mode() == "monitors"
        xgm_all = self._concat(lambda s: self.xgm_values(s) if self.xgm_values(s) is not None
                               else np.full(self.scans[s].n, np.nan))
        fits = {}
        for name, (ps, p1, p2, p3) in self.spec_plots.items():
            for p in (p1, p2, p3):
                p.clear()
            for it in [i for i in ps.listDataItems()]:
                ps.removeItem(it)
            res = self.spec_integrals(name)
            if res is None:
                theme.set_title(p1, "no data from this spectrometer")
                continue
            integ, pump, probe, scans = res
            axis = self.scans[scans[0]].spec_axis[name]
            reg = self.spec_regions[name]
            if getattr(reg, "_axis_len", None) != len(axis) or getattr(reg, "_axis0", None) != axis[0]:
                reg._axis_len, reg._axis0 = len(axis), axis[0]        # band starts over the whole axis (px or eV)
                reg.blockSignals(True)
                reg.setRegion((float(np.min(axis)), float(np.max(axis))))
                reg.blockSignals(False)
                self.spec_windows[name] = None
            tot = sum(self._spec_sum(s, name) for s in scans)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = tot[0] / tot[1]
            ps.plot(axis, mean, pen=pg.mkPen(theme.pal()["text"], width=1))
            if self.cb_specfit.isChecked():
                fits[name] = self._draw_specfit(ps, name, axis, mean, scans)
            win = self.spec_windows.get(name)
            what = "integral" if win is None else f"integral [{axis[win[0]]:g}, {axis[min(win[1], len(axis)) - 1]:g}]"
            label = self.cfg.spectrometers[name].label
            col = self._spec_color(name)
            if mon:
                short = label.split(" ")[0]
                self._hist(p1, integ, col, f"{short} distribution", what)
                self._trace(p2, lambda s, n=name: self.spec_values(s, n), col, f"{short} vs shot", what)
                if np.isfinite(xgm_all).any():
                    self._scatter(p3, xgm_all, integ, np.tile(tuple(col[:3]) + (130,), (len(integ), 1)),
                                  f"{short} vs XGM", profile=True)
                    p3.setLabel("bottom", "XGM (µJ)")
                    p3.setLabel("left", what)
                else:
                    theme.set_title(p3, "no XGM data")
            else:
                self._hist(p1, integ, theme.neutral(), "Integral distribution" if win is None
                           else f"Integral distribution {what[9:]}", what)
                if np.isfinite(xgm_all).any():
                    fin = xgm_all[np.isfinite(xgm_all)]
                    self._trace(p2, self.xgm_values, theme.neutral(),
                                f"XGM shot by shot (mean {fin.mean():.4g}, std {fin.std():.3g} µJ)", "XGM (µJ)")
                    self._scatter(p3, xgm_all, integ, np.tile(theme.PUMP + (130,), (len(integ), 1)),
                                  f"{label.split(' ')[0]} {what} vs XGM", profile=True)
                    p3.setLabel("bottom", "XGM (µJ)")
                    p3.setLabel("left", what)
                else:
                    theme.set_title(p2, "no XGM data" if self.cfg.xgm.source else "no XGM source configured")
                    theme.set_title(p3, "no XGM data")
        self._draw_xgm(xgm_all)
        self.lbl_specfit.setText(self._specfit_text(fits) if self.cb_specfit.isChecked() else "")

    SPECFIT_COLORS = ((240, 170, 60), (90, 200, 120), (220, 90, 200))

    def kept_xgm(self, scans):
        """XGM values (µJ) of the kept shots of these scans."""
        out = [np.asarray(self.xgm_values(s), float)[self.keep.get(s, np.ones(self.scans[s].n, bool))]
               for s in scans if self.xgm_values(s) is not None]
        return np.concatenate(out) if out else np.array([])

    def _draw_specfit(self, ps, name, axis, mean, scans):
        """Fit the mean spectrum inside the band; draw the zero line, the 3 Gaussians and their sum."""
        win = self.spec_windows.get(name)
        i0, i1 = win if win is not None else (0, len(axis))
        x, y = np.asarray(axis[i0:i1], float), np.asarray(mean[i0:i1], float)
        key = ("specfit", name, hash(y.tobytes()), hash(x.tobytes()), self.cb_specasym.isChecked(),
               self.cb_specgauss.isChecked())
        if key not in self._cache:
            start = specfit.HIREX_START if "hirex" in name.lower() else None
            self._cache[key] = specfit.fit(x, y, start=start, asym=self.cb_specasym.isChecked(),
                                              gauss_only=self.cb_specgauss.isChecked())
        res = self._cache[key]
        if res is None:
            return None
        p = res["p"]
        xs = np.sort(x)
        xf = np.linspace(xs[0], xs[-1], max(4 * len(xs), 2000))
        ps.plot(xs[[0, -1]], [p[0], p[0]], pen=pg.mkPen(theme.neutral(150), width=1, style=QtCore.Qt.DashLine),
                name="zero line")
        for comp, nm, col in zip(specfit.components(xf, p, res["dx"]), specfit.NAMES, self.SPECFIT_COLORS):
            ps.plot(xf, p[0] + comp, pen=pg.mkPen(col, width=1.5, style=QtCore.Qt.DashLine), name=nm)
        ps.plot(xf, specfit.model(xf, p, res["dx"]), pen=pg.mkPen((91, 140, 255), width=1.5), name="fit")
        res["xgm"] = specfit.split_energy(res, self.kept_xgm(scans))
        res["label"] = self.cfg.spectrometers[name].label
        res["unit"] = "eV" if self.cfg.spectrometers[name].eV0 is not None and self.cfg.spectrometers[name].dE is not None else "px"
        return res

    def _specfit_text(self, fits):
        lines = []
        for name, res in fits.items():
            if res is None:
                lines.append(f"<b>{self.cfg.spectrometers[name].label}</b>: fit failed")
                continue
            p, u, xe = res["p"], res["unit"], res["xgm"]
            ratio = res["areas"].sum() / res["data_area"] if res["data_area"] else np.nan
            head = (f"<b>{res['label']}</b> fit (zero line {p[0]:.3g}; sum of areas / data integral above it = "
                    f"{ratio:.3f}; rms residual {res['rms']:.3g}; spike shape η = {p[specfit.ETA]:.2f}, "
                    f"0 = Gaussian, 1 = Lorentzian)")
            if xe is not None:
                head += (f"<br>XGM (kept shots): mean <b>{xe['mean']:.4g} µJ</b>, std {xe['std']:.3g}, "
                         f"error of mean {xe['sem']:.2g}, N = {xe['n']}")
            else:
                head += "<br>no XGM data: energies not available"
            parts = []
            for k, nm in enumerate(specfit.NAMES):
                x0, wtxt = specfit.describe(p, k)
                t = (f"<span style='color:rgb{self.SPECFIT_COLORS[k]}'>■</span> {nm}: x0 {x0:.5g} {u}, "
                     f"{wtxt} {u}, area {100 * res['frac'][k]:.1f} ± {100 * res['frac_err'][k]:.1f} %")
                if xe is not None:
                    t += f" → <b>{xe['energy'][k]:.4g} ± {xe['energy_err'][k]:.2g} µJ</b>"
                parts.append(t)
            lines.append(head + "<br>" + "<br>".join(parts))
        return "<br>".join(lines)

    def _draw_xgm(self, xgm_all):
        if not self.xgm_plots:
            return
        for p in self.xgm_plots:
            p.clear()
        if not np.isfinite(xgm_all).any():
            theme.set_title(self.xgm_plots[0], "no XGM data in these scans")
            return
        c = theme.neutral()
        fin = xgm_all[np.isfinite(xgm_all)]
        self._hist(self.xgm_plots[0], xgm_all, c,
                   f"XGM distribution (mean {fin.mean():.4g}, std {fin.std():.3g} µJ)", "XGM (µJ)")
        self._trace(self.xgm_plots[1], self.xgm_values, c, "XGM shot by shot", "XGM (µJ)")
        pump = self._concat(lambda s: self.inten(s, "pump"))
        probe = self._concat(lambda s: self.inten(s, "probe"))
        if self.spec_mode() == "monitors":
            pl = self.cfg.spectrometers.get(self.cfg.pump_spec)
            ql = self.cfg.spectrometers.get(self.cfg.probe_spec)
            pn, qn = (pl.label.split(" ")[0] if pl else "pump"), (ql.label.split(" ")[0] if ql else "probe")
            self._scatter(self.xgm_plots[2], probe, pump, self._delay_colors(), f"{pn} vs {qn}")
            self.xgm_plots[2].setLabel("bottom", ql.label if ql else "probe")
            self.xgm_plots[2].setLabel("left", pl.label if pl else "pump")
        else:
            for p, y, col, name in ((self.xgm_plots[2], pump, theme.PUMP, "Pump diode"),
                                    (self.xgm_plots[3], probe, theme.PROBE, "Probe diode")):
                self._scatter(p, xgm_all, y, np.tile(col + (130,), (len(y), 1)), f"{name} vs XGM", profile=True)
                p.setLabel("bottom", "XGM (µJ)")
                p.setLabel("left", name.lower())

    def _draw_diode_trace(self):
        """Each intensity monitor vs shot number (scan order)."""
        for p, attr, c in ((self.c_hpu, "pump", theme.PUMP), (self.c_hpr, "probe", theme.PROBE)):
            self._trace(p, lambda s, a=attr: self.inten(s, a), c, f"{self.arm_label(attr)} vs shot",
                        self.arm_label(attr))

    def arm_label(self, arm):
        """'pump diode', or the spectrometer that measures the arm (p7016: HIREX / DES)."""
        if self.spec_mode() == "monitors":
            name = self.cfg.pump_spec if arm == "pump" else self.cfg.probe_spec
            sp = self.cfg.spectrometers.get(name)
            if sp is not None:
                return f"{arm} ({sp.label.split(' ')[0]})"
        return f"{arm} diode"

    def _draw_crl(self):
        if not hasattr(self, "crl_plots") or not self.cfg.crl_enabled:
            return
        scans = [s for s in self.sorted_scans() if self.scans[s].crl]
        for arm, (pxy, px, py) in self.crl_plots.items():
            for p in (pxy, px, py):
                p.clear()
            if not scans:
                pxy.addItem(pg.TextItem("no CRL position data in these scans", color=theme.pal()["muted"]))
                continue
            x = self._concat(lambda s: self.scans[s].crl.get(f"crl_{arm}_x", np.full(self.scans[s].n, np.nan)))
            y = self._concat(lambda s: self.scans[s].crl.get(f"crl_{arm}_y", np.full(self.scans[s].n, np.nan)))
            inten = self._concat(lambda s: self.inten(s, arm))
            c = theme.PUMP if arm == "pump" else theme.PROBE
            fin = np.isfinite(inten)
            if fin.any():
                lo, hi = np.nanpercentile(inten, [2, 98])
                u = np.round(np.clip((inten - lo) / max(hi - lo, 1e-9), 0, 1) * 15) / 15
                cm = pg.colormap.get("viridis").map(np.nan_to_num(u), mode="byte")
                cm[:, 3] = 170
                cols = cm
            else:
                cols = None
            self._scatter(pxy, x, y, cols, f"{arm.capitalize()} arm pointing (colour = {arm} diode)",
                          with_r=False)
            self._scatter(px, x, inten, np.tile(c + (130,), (len(x), 1)), f"{arm} diode vs x",
                          profile=True)
            self._scatter(py, y, inten, np.tile(c + (130,), (len(y), 1)), f"{arm} diode vs y",
                          profile=True)

    def _draw_image(self, det):
        view = self.views[det]
        scans = self.sorted_scans()
        if not scans or not self.cfg.active(det):
            view.show_image(None)
            return
        s = view.source.currentData()
        if s is None or s not in self.scans:
            n = np.array([self.scans[k].n for k in scans], float)
            im = sum(self.scans[k].mean_image(det) * w for k, w in zip(scans, n)) / n.sum()
        else:
            im = self.scans[s].mean_image(det)
        view.show_image(im.astype(np.float32))
        d = self.cfg.detectors[det]
        if d.kind == "agipd_tiles":                  # number the stacked tiles
            view.set_labels([(c0, r0, f"tile {t}") for t, (r0, c0) in agipd.stack_origins(d.tiles).items()])

    def _draw_mosaic(self):
        if self.mosaic is None:
            return
        scans = [s for s in self.sorted_scans() if self.scans[s].overview]
        if not scans:
            self.mosaic.show_image(None)
            return
        s = self.mosaic.source.currentData()
        use = [s] if s in self.scans and self.scans[s].overview else scans
        n = np.array([self.scans[k].n for k in use], float)
        tiles = {}
        for t in range(agipd.N_TILES):
            have = [(self.scans[k].overview[t], w) for k, w in zip(use, n) if t in self.scans[k].overview]
            if have:
                tiles[t] = sum(a * w for a, w in have) / sum(w for _, w in have)
        self.mosaic.show_image(agipd.assemble(tiles))

    # ============================================================ export
    def export_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            f.write(f"# normalisation: {self.norm_label()}; MAD cut {self.sp_mad.value()}; "
                    f"min diode/median {self.sp_min.value()}\n")
            for det, view in self.views.items():
                f.write(f"# {det} ROIs: {view.panel.to_json().replace(chr(10), ' ')}\n")
            w.writerow(["roi", "delay_fs", "signal", "signal_err", "norm", "norm_err", "n_shots"])
            for label, s in self.series.items():
                t, y, e, n = s["raw"]
                _, yn, en, _ = s["norm"]
                for row in zip(t, y, e, yn, en, n):
                    w.writerow([label, *[f"{v:.6g}" for v in row]])

    def export_path(self):
        from pathlib import Path
        from .delays import start_dir
        txt = self.ed_export.text().strip() or f"xtg_{self.cfg.proposal or 'custom'}_reduced.h5"
        p = Path(txt).expanduser()
        if p.suffix.lower() not in (".h5", ".hdf5"):
            p = p.with_name(p.name + ".h5")
        return p if p.is_absolute() else start_dir() / p

    def _browse_export(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Reduced data file", str(self.export_path()),
                                                        "HDF5 (*.h5 *.hdf5)",
                                                        options=QtWidgets.QFileDialog.DontConfirmOverwrite)
        if path:
            self.ed_export.setText(path)
            self._overwrite_ok = None

    def _confirm_overwrite(self, path, auto):
        """Ask before replacing an existing file (once per file name for auto-save)."""
        if not path.exists() or getattr(self, "_overwrite_ok", None) == str(path):
            return True
        text = (f"{path.name} already exists.\n\n"
                + ("Overwrite it now and after every new computation (auto-save)?" if auto else "Overwrite it?"))
        ans = self.ask_yes_no("Overwrite reduced data file", text)
        if ans:
            self._overwrite_ok = str(path)
        elif auto:
            self.cb_autosave.setChecked(False)
            self.log("auto-save off: choose another file name, or tick auto-save again to be asked again")
        return ans

    def ask_yes_no(self, title, text):            # tests replace this
        r = QtWidgets.QMessageBox.question(self, title, text, QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                                           QtWidgets.QMessageBox.No)
        return r == QtWidgets.QMessageBox.Yes

    def export_now(self, ask=True, auto=False):
        if not self.series:
            if not auto:
                self.log("nothing to export: load runs first")
            return None
        path = self.export_path()
        if not self._confirm_overwrite(path, auto):
            return None
        try:
            self.export_h5(path)
        except Exception as e:          # noqa: BLE001
            self.log(f"export failed: {type(e).__name__}: {e}")
            return None
        self._overwrite_ok = str(path)
        self.log(f"{'auto-saved' if auto else 'wrote'} {path}")
        return path

    def export_h5(self, path):
        """Write the reduced data of the used runs and active detectors (export.py)."""
        from . import export
        scans = self.sorted_scans()
        runs = {}
        for s in scans:
            d, k = self.scans[s], self.keep[s]
            spec = {}
            for name in self.cfg.spectrometers:
                if name in d.spectra:
                    spec[name] = export.mean_err(self.spec_values(s, name)[k])
            xgm = self.xgm_values(s)
            runs[s] = dict(delay=d.delay, n_shots=d.n, n_kept=int(k.sum()),
                           pump=export.mean_err(self.inten(s, "pump")[k]),
                           probe=export.mean_err(self.inten(s, "probe")[k]), spec=spec,
                           xgm=None if xgm is None else export.mean_err(np.asarray(xgm)[k]))
        dets = {}
        for label, sr in self.all_series().items():
            det = sr["det"]
            dl = self.cfg.detectors[det].label
            g = dets.setdefault(dl, dict(key=det, rois=self.views[det].panel.to_dicts(), traces={}, per_run={},
                                         tiles=list(self.cfg.detectors[det].tiles)))
            g["traces"][sr["name"]] = dict(raw=sr["raw"], norm=sr["norm"])
            g["per_run"][sr["name"]] = sr["per_run"]
        mode, brun = self.bkg_mode()
        meta = dict(proposal=int(self.cfg.proposal or 0), normalisation=self.norm_label(),
                    mad_cut=float(self.sp_mad.value()), min_over_median=float(self.sp_min.value()),
                    drop_nonpositive=int(self.cb_pos.isChecked()),
                    diode_threshold=float(self.sp_pos.value()),
                    roi_cut=("none" if self.roi_cut() is None else
                             f"{self.roi_cut()[0][0]}: min {self.roi_cut()[1]}, max {self.roi_cut()[2]}"),
                    background=f"run {brun}" if mode == "run" else mode, roi_value=self.cmb_value.currentText(),
                    intensity_from=self.cfg.intensity_from, software="xtg_mid_gui")
        export.write(path, meta, runs, dets)


# ---------------------------------------------------------------- entry point
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="XTG analysis GUI for European XFEL MID")
    ap.add_argument("--config", help="YAML/JSON file with the source names (see --write-config)")
    ap.add_argument("--write-config", metavar="FILE", help="write the default (placeholder) config and exit")
    ap.add_argument("--backend", choices=["simulated", "extra_data"], default="extra_data",
                    help="extra_data = real runs on Maxwell (default); simulated = fake data for testing")
    ap.add_argument("--proposal", type=int, help="proposal number (7016 / 11456 pick their preset)")
    ap.add_argument("--preset", choices=list(PRESETS),
                    help="7016 = previous beamtime (AGIPD, HIREX/DES, XGM), 11456 = this beamtime "
                         "(default), custom = --config file")
    ap.add_argument("--scans", help="scans to load at start, e.g. '20-40' (default: none, press Load)")
    ap.add_argument("--light", action="store_true", help="start in light mode")
    ap.add_argument("--no-crl", action="store_true", help="hide the CRL pointing page")
    ap.add_argument("--no-spec", action="store_true", help="hide the upstream spectrometer page")
    args = ap.parse_args(argv)

    from .config import preset_of_file
    preset = args.preset or ((preset_of_file(args.config) or "custom") if args.config else
                             str(args.proposal) if str(args.proposal) in ("7016", "11456") else
                             "custom" if args.proposal else "11456")
    try:
        cfg = config_for(preset, args.config)
    except (OSError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.write_config:
        cfg.save(args.write_config)
        print(f"wrote {args.write_config}")
        return 0
    if args.proposal is not None:
        cfg.proposal = args.proposal
    if args.no_crl:
        cfg.crl_enabled = False
    if args.no_spec:
        cfg.spec_enabled = False
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    theme.apply(app, "light" if args.light else "dark")
    win = XTGMidWindow(cfg, args.backend)
    if args.scans:
        win.ed_scans.setText(args.scans)
    win.show()
    if args.scans and (args.backend == "simulated" or cfg.proposal):   # nothing is loaded unless asked
        QtCore.QTimer.singleShot(0, lambda: win.load(parse_scans(args.scans)))
    return app.exec_() if hasattr(app, "exec_") else app.exec()
