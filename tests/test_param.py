"""Parameter scanned inside a run or across runs (sample rotation, temperature ...)."""
import os
import sys
import types

import numpy as np
import pytest

from xtg_mid_gui import analysis as an
from xtg_mid_gui.backends import ExtraDataBackend, SimulatedBackend, match_trains
from xtg_mid_gui.config import PARAM_PRESETS, Source, SourceConfig, config_for


def test_param_series_steps_and_bins():
    rng = np.random.default_rng(1)
    x = np.repeat(np.linspace(0, 2, 5), 40) + rng.normal(0, 1e-4, 200)
    y = 1 + x
    c, v, e, n = an.param_series(x, y)
    assert len(c) == 5 and np.allclose(v, 1 + np.linspace(0, 2, 5), atol=1e-3) and np.all(n == 40)
    xc = rng.uniform(0, 10, 2000)                                   # continuous drift -> bins
    assert an.param_steps(xc) is None
    c, v, e, n = an.param_series(xc, 2 * xc, mode="auto", nbins=20)
    assert len(c) == 20 and np.allclose(v, 2 * c, rtol=0.05)
    c, v, e, n = an.param_series(x, y, np.full_like(y, 2.0), mode="bins", nbins=10)
    assert np.allclose(v, (1 + c) / 2, atol=0.01)                  # normalised: ratio of means
    assert an.param_series([np.nan], [1.0])[0].size == 0


def test_simulated_param_only_when_enabled():
    cfg = SourceConfig()
    assert SimulatedBackend(cfg, n_shots=18).load_scan(101).param is None
    cfg.param_enabled, cfg.param = True, Source(*PARAM_PRESETS["phi, sample rotation (p7016, motor T3)"][:2])
    d = SimulatedBackend(cfg, n_shots=18).load_scan(101)
    assert d.param.shape == (18,) and len(an.param_steps(d.param)) == 9


def test_match_trains():
    out = match_trains(np.array([10, 11, 13]), np.array([1.0, 2.0, 3.0]), np.array([11, 12, 13]))
    assert np.allclose(out, [2.0, np.nan, 3.0], equal_nan=True)


def test_extra_data_reads_param(monkeypatch):
    from test_presets import _ByIndex, _ById, _KD, _fake_run
    run = _fake_run()
    run.keys[("MID_EXP_UPP/MDL/DATA_SELECTOR_1", "midExpUppMotorT3.actualPosition")] = _KD(
        np.arange(1000, 1006), np.array([0.0, 0, 0.5, 0.5, 1.0, 1.0]))
    monkeypatch.setitem(sys.modules, "extra_data",
                        types.SimpleNamespace(open_run=lambda *a, **k: run, by_index=_ByIndex(), by_id=_ById()))
    cfg = config_for("7016")
    assert cfg.param.key == "midExpUppMotorT3.actualPosition" and not cfg.param_enabled
    be = ExtraDataBackend(cfg)
    assert be.load_scan(42).param is None                      # off: not read
    cfg.param_enabled = True
    d = be.load_scan(42)
    assert np.allclose(d.param, [0, 0, 0.5, 0.5, 1, 1])
    assert np.allclose(be.load_param(42, d.train), d.param)    # fast path: parameter only
    cfg.param = Source("WRONG/NAME", "x")
    assert be.load_scan(42).param is None                      # a wrong name does not lose the run


def test_phase_mask_rot_preset_reads_the_smarpod_rx_axis(monkeypatch):
    """The SmarPod RX preset reads the motor even if its key is spelled differently in the run."""
    from xtg_mid_gui.config import PARAM_PRESETS
    from test_presets import _ByIndex, _ById, _KD, _fake_run
    src, key, unit = PARAM_PRESETS["phase mask rot (p11456, SmarPod RX)"]
    assert src == "MID_EXP_SMARACT/SMARPOD_70_1" and unit == "deg"
    values = np.array([0.0, 0, 0.2, 0.2, 0.4, 0.4])
    for run_key in (key, "actualPosition.rx", "actualPositionRX"):
        run = _fake_run()
        run.keys[(src, run_key)] = _KD(np.arange(1000, 1006), values)
        run.keys[(src, "rx.targetPosition")] = _KD(np.arange(1000, 1006), values * 0 + 9)
        run.keys[(src, "ry.actualPosition")] = _KD(np.arange(1000, 1006), values * 0 + 7)
        monkeypatch.setitem(sys.modules, "extra_data",
                            types.SimpleNamespace(open_run=lambda *a, **k: run, by_index=_ByIndex(), by_id=_ById()))
        cfg = config_for("7016")                          # the fake run has the 7016 sources
        cfg.param, cfg.param_enabled = Source(src, key), True
        be = ExtraDataBackend(cfg)
        d = be.load_scan(42)
        assert np.allclose(d.param, values), run_key
        assert np.allclose(be.load_param(42, d.train), values)


def test_shot_number_preset_needs_no_motor(monkeypatch):
    """The shot-number preset plots against the train index in the run, without reading anything."""
    from xtg_mid_gui.config import PARAM_PRESETS, SHOT_SOURCE
    from test_presets import _ByIndex, _ById, _fake_run
    src, key, _ = PARAM_PRESETS["shot number (train index in the run)"]
    assert src == SHOT_SOURCE
    run = _fake_run()
    monkeypatch.setitem(sys.modules, "extra_data",
                        types.SimpleNamespace(open_run=lambda *a, **k: run, by_index=_ByIndex(), by_id=_ById()))
    cfg = config_for("7016")
    cfg.param, cfg.param_enabled = Source(src, key), True
    be = ExtraDataBackend(cfg)
    d = be.load_scan(42)
    assert np.array_equal(d.param, np.arange(len(d.train)))
    assert np.array_equal(be.load_param(42, d.train), np.arange(len(d.train)))
    cfg.param = Source("WRONG/NAME", "x")
    assert be.load_scan(42).param is None


# ---------------------------------------------------------------- GUI
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_param_page_pools_runs_and_finds_the_peak():
    pytest.importorskip("pyqtgraph")
    from pyqtgraph.Qt import QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = XTGMidWindow(sim_kw=dict(n_shots=45))
    w.load([101])
    assert not w.tabs.isTabVisible(w.param_tab)
    w.b_param.setChecked(True)
    assert w.tabs.isTabVisible(w.param_tab) and "Read" in w.lbl_pinfo.text()
    w.cmb_ppreset.setCurrentText("phi, sample rotation (p7016, motor T3)")
    assert w.ed_pkey.text() == "midExpUppMotorT3.actualPosition" and w.ed_punit.text() == "deg"
    w.apply_param()                                             # single run
    curves = {c.name(): c.getData() for c in w.pp_norm.listDataItems()}
    x, y = curves["TG +1"]
    assert len(x) == 9 and abs(x[np.nanargmax(y)] - 0.25) < 0.2
    w.load([102, 103], append=True)                             # more runs: read on load, pooled
    assert all(w.scans[s].param is not None for s in (101, 102, 103))
    assert "3 scans" in w.lbl_pinfo.text()
    w.cmb_pgroup.setCurrentText("one curve per scan")
    assert len(w.pp_norm.listDataItems()) == 3
    w.cmb_pgroup.setCurrentText("one curve per delay")
    w.cmb_pbin.setCurrentText("equal-width bins")
    w.sp_pbins.setValue(5)
    assert all(len(c.getData()[0]) <= 5 for c in w.pp_norm.listDataItems())
    w.b_param.setChecked(False)
    assert not w.tabs.isTabVisible(w.param_tab) and not w.cfg.param_enabled
    w.close()


def test_param_page_background_zero_line_and_hidden_traces():
    pytest.importorskip("pyqtgraph")
    import pyqtgraph as pg
    from pyqtgraph.Qt import QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    w = XTGMidWindow(sim_kw=dict(n_shots=45))
    w.load([101, 102])
    w.b_param.setChecked(True)
    w.cmb_ppreset.setCurrentText("phi, sample rotation (p7016, motor T3)")
    w.apply_param()
    for p in (w.pp_norm, w.pp_raw):
        names = [c.name() for c in p.listDataItems()]
        assert any(n.startswith("bkg: ") for n in names) and "TG +1" in names
        assert any(isinstance(i, pg.InfiniteLine) and i.angle == 0 and i.value() == 0 for i in p.items)
        lo, hi = p.getViewBox().viewRange()[1]
        assert lo <= 0 <= hi                                  # zero line in view
    norm = {c.name(): c for c in w.pp_norm.listDataItems()}
    raw = {c.name(): c for c in w.pp_raw.listDataItems()}
    norm["TG +1"].setVisible(False)                           # legend click in the main plot
    assert not raw["TG +1"].isVisible() and raw["Bragg"].isVisible()
    w._draw_param()                                           # kept after a redraw
    assert not {c.name(): c for c in w.pp_raw.listDataItems()}["TG +1"].isVisible()
    {c.name(): c for c in w.pp_norm.listDataItems()}["TG +1"].setVisible(True)
    assert {c.name(): c for c in w.pp_raw.listDataItems()}["TG +1"].isVisible()
    w.close()


def test_gauss_multi_fit_two_peaks():
    x = np.linspace(-1, 1, 41)
    y = an.gauss_sum(x, [5.0, 10.0, -0.4, 0.3, 4.0, 0.5, 0.2])
    p, pe = an.gauss_multi_fit(x, y, np.full_like(x, 0.1), centres=(-0.3, 0.4), fwhms=(0.4, 0.3), base=4.0)
    assert np.allclose(p, [5.0, 10.0, -0.4, 0.3, 4.0, 0.5, 0.2], atol=1e-3)


def test_param_page_gaussian_fit_with_guides():
    pytest.importorskip("pyqtgraph")
    from pyqtgraph.Qt import QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    w = XTGMidWindow(sim_kw=dict(n_shots=90))
    w.load([101, 102])
    w.b_param.setChecked(True)
    w.cmb_ppreset.setCurrentText("phi, sample rotation (p7016, motor T3)")
    w.apply_param()
    w.cb_pfit.setChecked(True)
    assert w.pfit_result is not None and abs(w.pfit_result["p"][2] - 0.25) < 0.2   # simulated rocking peak
    assert "centre" in w.lbl_pfit.text() and "FWHM" in w.lbl_pfit.text()
    w.cmb_pfit_n.setCurrentIndex(1)
    assert len(w._pfit_guides["centres"]) == 2 and len(w.pfit_result["p"]) == 7
    w._draw_param()                                               # guides and fit survive a redraw
    assert all(ln in w.pp_norm.items for ln in w._pfit_guides["centres"]) and w.pfit_result is not None
    w.cb_pfit.setChecked(False)
    assert w.pfit_result is None and w.lbl_pfit.text() == ""
    w.close()


def test_log_y_toggles_on_delay_and_param_pages():
    """'log y' gives a log10 y axis; the Gaussian fit gives the same numbers in both modes."""
    pytest.importorskip("pyqtgraph")
    from pyqtgraph.Qt import QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = XTGMidWindow(sim_kw=dict(n_shots=45))
    w.load([101, 102])
    lin = w.p_raw.getViewBox().viewRange()[1]
    w.cb_dlog.setChecked(True)
    log = w.p_raw.getViewBox().viewRange()[1]
    assert w.p_raw.ctrl.logYCheck.isChecked() and log[1] < 10 < lin[1]      # log10 units
    w.cb_dlog.setChecked(False)
    assert not w.p_raw.ctrl.logYCheck.isChecked()
    w.b_param.setChecked(True)
    w.cmb_ppreset.setCurrentText("phi, sample rotation (p7016, motor T3)")
    w.apply_param()
    w.cb_pfit.setChecked(True)
    a = w.pfit_result
    w.cb_plog.setChecked(True)
    assert w.pp_norm.ctrl.logYCheck.isChecked()
    b = w.pfit_result
    assert a is not None and b is not None
    assert np.allclose(a["p"], b["p"], rtol=1e-3)
    w.close()
    app.processEvents()
