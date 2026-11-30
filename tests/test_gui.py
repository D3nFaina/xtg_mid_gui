"""Offscreen GUI smoke test: load, ROIs, theme switch, CRL toggle, export."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pg = pytest.importorskip("pyqtgraph")
from pyqtgraph.Qt import QtCore, QtWidgets  # noqa: E402

from xtg_mid_gui import theme  # noqa: E402
from xtg_mid_gui.gui import XTGMidWindow  # noqa: E402


@pytest.fixture(scope="module")
def win():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply(app, "dark")
    w = XTGMidWindow(sim_kw=dict(n_shots=20))
    w.load([101, 102, 103, 104])
    yield w
    w.close()


def test_default_rois(win):
    for det in ("jf1", "jf2"):
        panel = win.views[det].panel
        assert len(panel.rois) == 4
        assert sum(r.background for r in panel.rois) == 1
    assert len(win.series) == 6                     # 3 signal ROIs x 2 detectors
    assert all(len(s["norm"][0]) == 4 for s in win.series.values())


def test_add_rename_move_delete_roi(win):
    panel = win.views["jf1"].panel
    spec = panel.spawn()
    assert spec.name == "ROI 5" and len(panel.rois) == 5
    panel.rename(spec, "my peak")
    spec.item.setPos((5, 5))
    win.recompute()
    label = "my peak"
    assert label in win.series
    panel.remove(spec)
    win.recompute()
    assert label not in win.series and len(panel.rois) == 4


def test_add_scans_and_typed_delay(win):
    win.load([105], append=True)
    assert len(win.scans) == 5
    win.scans[105].delay = win.scans[101].delay     # same delay -> merged point
    win.recompute()
    s = next(iter(win.series.values()))
    assert len(s["norm"][0]) == 4 and s["norm"][3].sum() > 0


def test_theme_and_crl_toggle(win):
    win.toggle_theme()
    assert theme.mode() == "light"
    win.toggle_theme()
    assert theme.mode() == "dark"
    win.set_crl_visible(False)
    assert not win.tabs.isTabVisible(win.crl_tab)
    win.set_crl_visible(True)
    assert win.tabs.isTabVisible(win.crl_tab)


def test_export(win, tmp_path):
    p = tmp_path / "out.csv"
    win.export_csv(p)
    rows = [r for r in p.read_text().splitlines() if not r.startswith("#")]
    assert rows[0].startswith("roi,delay_fs") and len(rows) > 10
    assert np.isfinite(float(rows[1].split(",")[2]))


def test_spectrometer_page(win):
    win.set_spec_visible(False)
    assert not win.tabs.isTabVisible(win.spec_tab)
    win.set_spec_visible(True)
    assert win.tabs.isTabVisible(win.spec_tab)
    full = win.spec_integrals("spec1")[0]
    win.spec_regions["spec1"].setRegion((190, 212))
    win._spec_region_changed("spec1")
    assert win.spec_windows["spec1"] == (190, 213)
    seed = win.spec_integrals("spec1")[0]
    assert seed.shape == full.shape and np.all(seed < full)


def test_roi_shape_toggle_is_per_roi(win):
    panel = win.views["jf1"].panel
    a, b = panel.rois[0], panel.rois[1]
    g0 = a.geometry()
    panel.set_shape(a, "rectangle")
    assert a.shape == "rectangle" and b.shape == "ellipse"
    assert a.geometry()[:5] == pytest.approx(g0[:5], abs=0.05)   # same centre/size/angle
    assert a.item in panel.view.addedItems
    win.recompute()
    assert panel.to_json().count('"rectangle"') == 1
    panel.set_shape(a, "ellipse")
    assert a.shape == "ellipse"


def test_colormaps(win):
    for name in theme.COLORMAPS:
        win.set_cmap(name)
    win.set_cmap(theme.DEFAULT_CMAP["dark"])
    win.toggle_theme()                                  # default follows the theme
    assert win.cmb_cmap.currentText() == theme.DEFAULT_CMAP["light"]
    win.set_cmap("magma")
    win.toggle_theme()                                  # an explicit choice is kept
    assert win.cmb_cmap.currentText() == "magma"


def test_full_page_keeps_edits(win):
    v1, v2 = win.views["jf1"], win.views["jf2"]
    r2 = v2.plot.getViewBox().viewRange()
    win.toggle_full("jf1")
    assert win.full_page == "jf1" and v2.isHidden() and win.sidebar.isHidden()
    spec = v1.panel.spawn("added in full page")
    win.toggle_full("jf1")
    assert win.full_page is None and not v2.isHidden() and not win.sidebar.isHidden()
    assert spec in v1.panel.rois
    assert np.ravel(v2.plot.getViewBox().viewRange()) == pytest.approx(np.ravel(r2), abs=2)
    v1.panel.remove(spec)


def test_diode_trace_toggle(win):
    win.cmb_diode_view.setCurrentText("vs shot number")
    n = sum(win.scans[s].n for s in win.scans if win.use[s])
    xs = [it.getData()[0] for it in win.c_hpu.listDataItems()]
    assert sum(len(x) for x in xs) == n
    win.cmb_diode_view.setCurrentText("distribution")


def test_log_scale_is_display_only(win):
    view = win.views["jf1"]
    before = dict(next(iter(win.series.values())))["raw"][1].copy()
    lin = view.img.image.copy()
    win.set_log(True)
    assert view.log_scale and np.nanmax(view.img.image) == pytest.approx(np.log10(np.nanmax(lin)), rel=1e-4)
    win.recompute()
    assert np.allclose(next(iter(win.series.values()))["raw"][1], before)    # ROI sums unchanged
    win.set_log(False)
    assert np.allclose(view.img.image, lin)


def test_rotated_roi_keeps_centre_on_shape_switch_and_json(win):
    from xtg_mid_gui.rois import RoiSpec
    panel = win.views["jf1"].panel
    spec = panel.add(RoiSpec("rot", (60, 40), (20, 8), (255, 0, 0), angle=30))
    assert spec.geometry()[:5] == (60, 40, 20, 8, 30)
    panel.set_shape(spec, "rectangle")
    assert spec.geometry()[:2] == (60, 40)
    again = RoiSpec.from_dict(spec.to_dict())
    assert again.geometry()[:5] == (60, 40, 20, 8, 30)
    panel.remove(spec)


def test_duplicate_roi_names_keep_both_curves(win):
    panel = win.views["jf1"].panel
    spec = panel.spawn()
    panel.rename(spec, panel.rois[0].name)
    win.recompute()
    labels = [k[0] for k in win.signal_keys()]
    assert len(labels) == len(set(labels)) and len(win.series) == len(labels)
    panel.remove(spec)
    win.recompute()


def test_spectrometer_band_on_falling_ev_axis(win):
    name = next(iter(win.cfg.spectrometers))
    s0 = win.sorted_scans()[0]
    axis = 9000.0 - 0.1 * np.arange(len(win.scans[s0].spec_axis[name]))      # dE < 0
    for s in win.scans.values():
        s.spec_axis[name] = axis
    win.set_spec_visible(True)
    win._draw_spec()
    lo, hi = win.spec_regions[name].getRegion()
    assert np.isclose(lo, axis.min()) and np.isclose(hi, axis.max())
    win.spec_regions[name].setRegion((axis[200], axis[100]))
    win._spec_region_changed(name)
    assert win.spec_windows[name] == (100, 201)


@pytest.fixture(scope="module")
def win7016():
    from xtg_mid_gui.config import config_for
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply(app, "dark")
    w = XTGMidWindow(config_for("7016"), sim_kw=dict(n_shots=12))
    w.load([101, 102, 103, 104, 105])
    yield w
    w.close()


def test_7016_pages(win7016):
    w = win7016
    tabs = [w.tabs.tabText(i) for i in range(w.tabs.count()) if w.tabs.isTabVisible(i)]
    assert "Spectrometers && XGM" in tabs and "CRL pointing" not in tabs
    assert w.mosaic is not None and list(w.views) == ["agipd_sub"]
    from xtg_mid_gui import agipd
    assert w.mosaic._raw.shape == agipd.canvas_shape()
    assert len(w.series) == 3 and all(len(s["norm"][0]) == 5 for s in w.series.values())
    assert w.xgm_plots is not None and len(w.spec_plots) == 2
    assert w.cmb_preset.currentData() == "7016"


def test_7016_tile_choice_keeps_rois_on_their_tiles(win7016):
    w = win7016
    panel = w.views["agipd_sub"].panel
    bragg = next(r for r in panel.rois if "Bragg" in r.name)
    y0 = bragg.geometry()[1]
    w.mosaic.toggle_tile(3)                      # click on tile 3 in the all-tiles view: added at the bottom
    assert w.mosaic.chosen() == [8, 10, 15, 3]
    ov = w.scans[w.ref_scan].overview
    w.mosaic.b_apply.click()
    assert w.scans[w.ref_scan].overview is ov                  # all-tiles view kept, not read again
    assert w.cfg.detectors["agipd_sub"].tiles == [8, 10, 15, 3]
    assert w.views["agipd_sub"]._raw.shape[0] == 4 * 128 + 3 * 8
    assert bragg.geometry()[1] == pytest.approx(y0)            # tile 15 still third from the top
    w.mosaic.ed_tiles.setText("15 8 10 3")       # stacked in the order typed
    w.mosaic.b_apply.click()
    assert bragg.geometry()[1] == pytest.approx(y0 - 2 * 136)  # tile 15 now on top
    w.mosaic.ed_tiles.setText("8 10 15")
    w.mosaic.b_apply.click()
    assert bragg.geometry()[1] == pytest.approx(y0)


def test_7016_spectrometer_band_sets_pump_intensity(win7016):
    w = win7016
    s = w.sorted_scans()[0]
    full = w.inten(s, "pump").copy()
    w.spec_regions["hirex"].setRegion((1990, 2010))
    w._spec_region_changed("hirex")
    part = w.inten(s, "pump")
    assert w.spec_windows["hirex"] is not None and np.all(part < full)
    w.spec_regions["hirex"].setRegion((1750, 2249))
    w._spec_region_changed("hirex")
    assert np.allclose(w.inten(s, "pump"), full)


def test_switch_proposal_rebuilds_window(win7016, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    new = win7016.switch_preset("11456")
    try:
        assert new.cfg.proposal == 11456 and new.mosaic is None
        assert len(new.cfg.spectrometers) == 1 and len(new.spec_plots) == 1
        assert set(new.views) == {"jf1", "jf2"} and not new.scans      # nothing loaded automatically
        back = new.switch_preset("7016")
        assert back.mosaic is not None
        back.close()
    finally:
        new.close()


def test_typed_delays_are_saved_and_filled_in(tmp_path, monkeypatch):
    from xtg_mid_gui import delays
    monkeypatch.setenv("XTG_MID_START_DIR", str(tmp_path))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = XTGMidWindow(sim_kw=dict(n_shots=8, delays=[100, 200, 300, 400]))
    w.load([104, 101, 103])                      # any order, with a gap
    path = w.delays_path()
    assert path.parent == tmp_path and not path.exists()
    row = {w.tbl.item(i, 0).data(QtCore.Qt.UserRole): i for i in range(w.tbl.rowCount())}
    w.tbl.item(row[103], 2).setText("-10")      # type a delay in the table
    assert delays.load(path) == {103: -10.0} and w.scans[103].delay == -10.0
    w.cmb_order.setCurrentText("run number")
    assert [w.tbl.item(i, 1).text() for i in range(3)] == ["101", "103", "104"]
    w.cmb_order.setCurrentText("delay")
    assert w.tbl.item(0, 1).text() == "103"     # -10 fs comes first
    w.cmb_order.setCurrentText("as typed")
    assert [w.tbl.item(i, 1).text() for i in range(3)] == ["104", "101", "103"]
    w.load([103, 102])                           # a new session: 103 gets its delay from the file
    assert w.scans[103].delay == -10.0 and w.scans[103].delay_from == "file"
    assert w.scans[102].delay_from == "data"
    w.set_delay(103, "")                          # cleared: back to the data, removed from the file
    assert delays.load(path) == {} and w.scans[103].delay == w.scans[103].delay_data
    w.close()


def test_bad_pixel_mask_toggle(win):
    assert win.cb_mask.isChecked() and win.cfg.apply_mask
    n = len(win.scans)
    win.cb_mask.setChecked(False)                    # reloads the scans without masks
    assert not win.cfg.apply_mask and len(win.scans) == n
    win.cb_mask.setChecked(True)
    assert win.cfg.apply_mask and len(win.scans) == n


def test_photonize_toggle(win):
    assert not win.cb_phot.isChecked() and not win.cfg.photonize
    n = len(win.scans)
    win.cb_phot.setChecked(True)                     # reloads (simulated data: no effect on values)
    assert win.cfg.photonize and len(win.scans) == n
    win.cb_phot.setChecked(False)
    assert not win.cfg.photonize


def test_background_toggle_and_xaxis():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from pyqtgraph.Qt import QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = XTGMidWindow(sim_kw=dict(n_shots=20))
    w.load([101, 102, 103])
    det = next(iter(w.views))
    roi = w.views[det].panel.signal_rois()[0]
    with_bkg = w.roi_values(det, 102, roi, w.bkg_geoms(det))
    w.cmb_bkg.setCurrentIndex(w.cmb_bkg.findData("none"))
    assert w.bkg_geoms(det) == []
    no_bkg = w.roi_values(det, 102, roi, w.bkg_geoms(det))
    assert np.all(np.isfinite(no_bkg)) and not np.allclose(no_bkg, with_bkg)
    assert np.allclose(no_bkg, w.scans[102].stats[det].sums[__import__("xtg_mid_gui.reduce", fromlist=["x"]).geom_key(roi.geometry())])
    w.cmb_xaxis.activated.emit(1)
    assert w.tabs.isTabVisible(w.param_tab) and w.cmb_xaxis.currentIndex() == 0
    assert w.sidebar_scroll.widget().minimumSizeHint().width() <= 262


def test_background_run_and_flag():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from pyqtgraph.Qt import QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = XTGMidWindow(sim_kw=dict(n_shots=20))
    w.load([101, 102, 103])
    det = next(iter(w.views))
    roi = w.views[det].panel.signal_rois()[0]
    w.cmb_bkg.setCurrentIndex(w.cmb_bkg.findData("none"))
    plain = {s: w.roi_values(det, s, roi, w.bkg_geoms(det)) for s in (101, 102)}
    w.scans[101].delay = -500.0
    w._fill_bkg_combo()
    w.cmb_bkg.setCurrentIndex(w.cmb_bkg.findData(101))
    w._bkg_changed()
    assert w.bkg_mode() == ("run", 101) and w.bkg_geoms(det) == []
    v = w.roi_values(det, 102, roi, w.bkg_geoms(det))
    assert np.allclose(v, plain[102] - np.nanmean(plain[101][w.keep[101]]))
    assert w.lbl_bkgwarn.text() == ""
    w.scans[101].delay = 200.0
    w.recompute()
    assert "≥ 0" in w.lbl_bkgwarn.text()
    labels = [k[0] for k in w.signal_keys()]
    assert not any("Jungfrau" in l for l in labels) and len(set(labels)) == len(labels)


def test_roi_value_per_pixel():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from pyqtgraph.Qt import QtWidgets
    from xtg_mid_gui import analysis as an
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = XTGMidWindow(sim_kw=dict(n_shots=20))
    w.load([101, 102])
    det = next(iter(w.views))
    roi = w.views[det].panel.signal_rois()[0]
    bkg = w.bkg_geoms(det)
    tot = {s: w.roi_values(det, s, roi, bkg) for s in (101, 102)}
    w.cmb_value.setCurrentIndex(1)
    npx = an.roi_stats(w.scans[101].images[det], roi.geometry())[1]
    assert npx > 0 and np.allclose(w.roi_values(det, 101, roi, bkg), tot[101] / npx)
    assert np.allclose(w.roi_values(det, 102, roi, bkg), tot[102] / npx)       # light run: same pixel count


def test_background_trace_and_hiding_rescales(win):
    w = win
    w.recompute()
    assert any(k.startswith("bkg: ") for k in w.bkg_series)
    names = [i.name() for i in w.p_raw.listDataItems()]
    assert any(n.startswith("bkg: ") for n in names)
    vb = w.p_raw.getViewBox()
    keep = "TG +1"
    for it in w.p_raw.listDataItems():
        if it.name() != keep:
            it.setVisible(False)                 # = clicking its legend entry
            assert not it._eb.isVisible()
    top = vb.viewRange()[1][1]
    s = w.series[keep]["raw"]
    assert top < 1.3 * np.nanmax(np.asarray(s[1]) + np.asarray(s[2]))
    assert [i.isVisible() for i in w.p_norm.listDataItems()].count(True) == 1
    w.recompute()                                 # stays hidden after a redraw
    assert [i.isVisible() for i in w.p_raw.listDataItems()].count(True) == 1
    for it in w.p_raw.listDataItems():
        it.setVisible(True)
    assert not w._hidden


def test_contrast_levels_and_home(win):
    from xtg_mid_gui.gui import ImagePane
    rng = np.random.default_rng(0)
    im = rng.normal(10, 1, (200, 200))
    im[100:104, 100:104] += 5                    # faint spot, 5 noise widths
    im[20:30, 20:30] += 1000                     # bright Bragg peak
    lo, hi = ImagePane.contrast_levels(im)
    assert 7 < lo < 9 and 11 < hi < 16 < 1000    # background spans the scale, faint spot (15) at the top, Bragg saturates
    v = win.views["jf1"]
    v.img.setLevels((0, 1))
    v.home()
    assert tuple(np.round(v.img.levels, 6)) == tuple(np.round(ImagePane.contrast_levels(v.img.image), 6))


def test_normalise_by_bragg_roi():
    """'and by ROI' = Bragg: each shot divided by the Bragg ROI x the pump/probe choice;
    the Bragg curve itself becomes flat (1)."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    w = XTGMidWindow(sim_kw=dict(n_shots=15))
    w.load([101, 102, 103])
    keys = {k[0]: k for k in w.signal_keys()}
    bragg = next(n for n in keys if n.startswith("Bragg"))
    assert w.cmb_normroi.findText(bragg) > 0
    w.cmb_norm.setCurrentText("none")
    w.cmb_normroi.setCurrentText(bragg)
    w.recompute()
    assert w.norm_label() == bragg
    assert np.allclose(w.series[bragg]["norm"][1], 1.0)
    w.cmb_norm.setCurrentText("pump^2")
    w.recompute()
    assert w.norm_label() == f"{bragg} x pump^2"
    _, det, roi = keys[bragg]
    other = next(n for n in keys if n != bragg and keys[n][1] == det)
    s = 102
    k = w.keep[s]
    sig = w.roi_values(det, s, keys[other][2], w.bkg_geoms(det))[k]
    den = (w.roi_values(det, s, roi, w.bkg_geoms(det)) * w.inten(s, "pump") ** 2)[k]
    assert w.series[other]["per_run"][s]["norm"][1] == pytest.approx(np.nanmean(sig) / np.nanmean(den))
    w.cmb_normroi.setCurrentText("none")
    w.recompute()
    assert w.norm_label() == "pump^2"
    w.close()


def test_jungfrau_burst_mode_flag():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    w = XTGMidWindow(sim_kw=dict(n_shots=10))
    w.load([101, 102])
    assert not w.pill_cells.isVisibleTo(w)
    w.scans[102].notes.append("WARNING jf1: 16 memory cells per train (burst mode?), 1 expected; averaged over cells 'all'")
    w._update_cells_flag()
    assert w.pill_cells.isVisibleTo(w) and "1 run" in w.pill_cells.text() and "run 102" in w.pill_cells.toolTip()
    w.close()


def test_log_on_top_threshold_and_runs_table(win):
    from xtg_mid_gui import runtable
    assert win.log_box.isVisibleTo(win.sidebar) and not win.sidebar_scroll.isAncestorOf(win.log_box)
    win.cb_pos.setChecked(True)
    win.sp_pos.setValue(1e5)                      # above every simulated diode value: cut skipped, not applied
    win.recompute()
    assert "diode <= 100000" in win.lbl_cuts.text()
    win.sp_pos.setValue(0)
    win.recompute()
    win.write_runtable()
    t = runtable.load(win.cfg.proposal)
    assert set(win.scans) <= set(t) and all(t[s]["rois"] for s in win.scans)


def test_hirex_fit_and_xgm_11456():
    from xtg_mid_gui.config import config_for
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    cfg = config_for("11456")
    assert cfg.xgm.source == "SA2_XTD1_XGM/XGM/DOOCS:output" and cfg.xgm.key == "data.intensityTD"
    assert cfg.xgm.pulses == "0:1"
    w = XTGMidWindow(cfg, sim_kw=dict(n_shots=40))
    w.load([101, 102])
    w._draw_spec()
    assert w.cb_specfit.isChecked() and "µJ" in w.lbl_specfit.text() and "peak 2" in w.lbl_specfit.text()
    ps, hist, xgm, vs = w.spec_plots["hirex"]
    assert w.xgm_plots is None and "XGM shot by shot" in xgm.titleLabel.text and "vs XGM" in vs.titleLabel.text
    assert "Integral distribution" in hist.titleLabel.text
    w.close()


def test_roi_cut_min_max_each_optional():
    """'cut on ROI' (mean per pixel): no limit ticked = no cut; min only, max only, or both;
    cut shots are grey x on the correlation plots."""
    import numpy as np
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = XTGMidWindow(sim_kw=dict(n_shots=60))
    w.load([101, 102])
    s = 101
    base = w.keep[s].copy()
    label, det, roi = w.signal_keys()[0]
    w.cmb_cutroi.setCurrentText(label)
    w.recompute()
    assert np.array_equal(w.keep[s], base)                       # nothing ticked: no cut
    v = w._roi_values(det, s, roi, w.bkg_geoms(det)) / w._roi_npx(det, s, roi)   # mean per pixel
    med = float(np.nanmedian(v[base]))
    w.sp_cutmin.setValue(med)
    w.cb_cutmin.setChecked(True)
    w.recompute()
    assert np.array_equal(w.keep[s], base & (v >= med)) and label in w.lbl_cuts.text()
    w.cb_cutmin.setChecked(False)
    w.sp_cutmax.setValue(med)
    w.cb_cutmax.setChecked(True)
    w.recompute()
    assert np.array_equal(w.keep[s], base & (v <= med))
    w.cb_cutmin.setChecked(True)
    w.sp_cutmin.setValue(float(np.nanpercentile(v[base], 20)))
    w.recompute()
    assert np.array_equal(w.keep[s], base & (v <= med) & (v >= w.sp_cutmin.value()))
    w.cmb_sig.setCurrentText(label)
    w._draw_corr()
    marks = [it for it in w.c_spu.items if isinstance(it, pg.ScatterPlotItem) and it.opts["symbol"] == "x"]
    assert marks and len(marks[0].data) == int((~w.keep[101]).sum() + (~w.keep[102]).sum())
    w.sp_cutmin.setValue(1e9)                                    # would cut every shot: not applied
    w.recompute()
    assert np.array_equal(w.keep[s], base) and "not applied" in w.lbl_cuts.text()
    w.close()
    app.processEvents()
