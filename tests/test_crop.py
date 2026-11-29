"""Reference run kept only around the ROIs (crop.py)."""
import os

import numpy as np
import pytest

from xtg_mid_gui import analysis as an
from xtg_mid_gui import crop
from xtg_mid_gui.reduce import reduce_images


def _stack(n=12, ny=120, nx=200, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(5, 1, (n, ny, nx)).astype(np.float32)
    a[:, 3, 4] = np.nan
    return a


def test_crop_matches_full_images_and_refuses_outside():
    full = _stack()
    sig, bkg = (50.0, 40.0, 8.0, 6.0, 0.0, "ellipse"), (150.0, 90.0, 10.0, 5.0, 0.0, "rectangle")
    st = crop.crop_stack(full, [sig, bkg], margin=5)
    assert len(st.boxes) == 2 and st.nbytes < full.nbytes / 5
    with np.errstate(all="ignore"):
        assert np.allclose(st.mean[4:], np.nanmean(full, axis=0)[4:])
    assert np.allclose(an.roi_signal(st, sig, [bkg]), an.roi_signal(full, sig, [bkg]))
    moved = (53.0, 42.0, 8.0, 6.0, 0.0, "ellipse")                   # inside the margin: no re-read
    assert np.allclose(an.roi_signal(st, moved, [bkg]), an.roi_signal(full, moved, [bkg]))
    for mode in ("com", "max"):
        assert np.allclose(an.roi_position(st, sig, mode), an.roi_position(full, sig, mode))
    a, b = reduce_images(st, np.arange(12), [sig], [bkg]), reduce_images(full, np.arange(12), [sig], [bkg])
    assert np.allclose(a.signal(sig, [bkg]), b.signal(sig, [bkg]))
    assert np.allclose(a.position(sig, "com", [bkg])[0], b.position(sig, "com", [bkg])[0])
    with pytest.raises(crop.OutsideCrop):
        an.roi_signal(st, (100.0, 60.0, 8.0, 6.0, 0.0), [bkg])
    far = (100.0, 60.0, 8.0, 6.0, 0.0, "ellipse")
    assert reduce_images(st, np.arange(12), [far], [bkg]).signal(far, [bkg]) is None   # left out
    sub = st[np.arange(12) % 2 == 0]
    assert len(sub) == 6 and np.allclose(an.roi_signal(sub, sig), an.roi_signal(full[::2], sig))
    assert crop.boxes_for((100, 100), [(0.5, 0.5, 0.1, 0.1)], margin=0) == [(39, 61, 39, 61)]   # fractions


def test_boxes_merge_when_they_overlap():
    b = crop.boxes_for((100, 100), [(30, 30, 5, 5, 0), (38, 30, 5, 5, 0), (80, 80, 3, 3, 0)], margin=2)
    assert len(b) == 2


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_gui_reference_run_reads_again_when_a_roi_leaves_the_crop(monkeypatch):
    pytest.importorskip("pyqtgraph")
    from pyqtgraph.Qt import QtCore, QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    monkeypatch.setattr(crop, "MARGIN", 2)
    w = XTGMidWindow(sim_kw=dict(n_shots=20))
    w.load([101, 102])
    det = next(iter(w.scans[101].images))
    im = w.scans[101].images[det]
    assert isinstance(im, crop.CropStack) and im.nbytes < 20 * 100 * 160 * 4
    roi = w.views[det].panel.rois[0]
    roi.item.setPos(roi.item.pos() + QtCore.QPointF(40, 30))       # far out of the kept box
    w._cache.clear()
    assert np.isnan(w._roi_values(det, 101, roi, ())).all() and 101 in w._stale
    w.recalc_stale()
    v = w._roi_values(det, 101, roi, ())
    full = type(w.backend)(w.cfg, n_shots=20).load_scan(101).images[det]     # no crop: every pixel
    assert isinstance(full, np.ndarray) and np.allclose(v, an.roi_signal(full, roi.geometry()))
    w.close()


def test_extra_data_reference_run_keeps_only_the_crop(monkeypatch):
    import sys
    import types
    from test_presets import _ById, _ByIndex, _jf_fake_run
    from xtg_mid_gui.backends import ExtraDataBackend
    from xtg_mid_gui.config import Detector, Source, SourceConfig
    monkeypatch.setitem(sys.modules, "extra_data", types.SimpleNamespace(
        open_run=lambda prop, run, data="proc": _jf_fake_run(), by_index=_ByIndex(), by_id=_ById()))
    cfg = SourceConfig(proposal=11456, spec_enabled=False, crl_enabled=False,
                       detectors={"jf1": Detector("Jungfrau 1", Source("MID_EXP_JF500K1/CORR/JNGFR01:daqOutput", "data.adc"))},
                       pump=Source("PUMP", "v"), probe=Source("PROBE", "v"), delay=Source("", ""))
    be = ExtraDataBackend(cfg)
    full = be.load_scan(1).images["jf1"]
    be.crop_geoms = {"jf1": [(0.5, 0.5, 0.0, 0.0, 0.0)]}          # one pixel ROI at the corner
    d = be.load_scan(1)
    im = d.images["jf1"]
    assert isinstance(im, crop.CropStack) and im.shape == full.shape
    assert np.allclose(im[:, 0:2, 0:2], full[:, 0:2, 0:2], equal_nan=True)
    assert np.allclose(d.mean_image("jf1"), np.nanmean(full, axis=0), equal_nan=True)


def test_roi_profiles_and_gaussian_fraction():
    yy, xx = np.mgrid[0:100, 0:160]
    img = 2.0 + 300 * np.exp(-((xx + 0.5 - 40) ** 2 / (2 * 6.0 ** 2) + (yy + 0.5 - 50) ** 2 / (2 * 4.0 ** 2)))
    img += 900 * np.exp(-((xx + 0.5 - 75) ** 2 + (yy + 0.5 - 50) ** 2) / (2 * 5.0 ** 2))   # bright neighbour
    pr = an.roi_profiles(img, (40.0, 50.0, 12.0, 10.0, 0.0), bkg_level=2.0, factor=3.0)
    d = pr["x"]
    assert np.allclose(d["bkg"], 2.0 * 20)                               # 20 rows summed
    near = (d["pos"] >= 28 - 12) & (d["pos"] <= 52 + 12)
    A, mu, s, c = an.gauss_fit(d["pos"][near], d["prof"][near], peak=d["edges"])
    assert abs(mu - 40) < 0.5 and abs(s - 6) < 0.6                     # not the neighbour at 75
    assert abs(an.gauss_fraction(mu, s, *d["edges"]) - 0.954) < 0.03     # +-2 sigma


def test_roi_profiles_page():
    pytest.importorskip("pyqtgraph")
    from pyqtgraph.Qt import QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    w = XTGMidWindow(sim_kw=dict(n_shots=20))
    w.load([101])
    w.tabs.setCurrentIndex(w.prof_tab)
    w.cmb_prof.setCurrentText("TG +1")
    assert set(w.prof_fit) == {"x", "y"} and all(f is not None for f in w.prof_fit.values())
    assert "% of the Gaussian inside" in w.lbl_prof.text()
    names = [c.name() for c in w.pf_x.listDataItems()]
    assert {"data", "background", "Gaussian fit"} <= set(names)
    w.close()


def test_roi_profiles_roi_follows_the_detector_both_ways():
    pytest.importorskip("pyqtgraph")
    from pyqtgraph.Qt import QtCore, QtWidgets
    from xtg_mid_gui.gui import XTGMidWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841
    w = XTGMidWindow(sim_kw=dict(n_shots=20))
    w.load([101])
    w.tabs.setCurrentIndex(w.prof_tab)
    w.cmb_prof.setCurrentText("TG +1")
    roi = next(k[2] for k in w.signal_keys() if k[0] == "TG +1")
    w.pf_roi.setPos(w.pf_roi.pos() + QtCore.QPointF(3, 2))          # drag on the profiles page
    assert abs(roi.geometry()[0] - w.pf_roi.getState()["pos"][0] - roi.geometry()[2]) < 1e-6
    w.recompute()
    x0 = roi.geometry()[0]
    roi.item.setPos(roi.item.pos() + QtCore.QPointF(-4, 0))          # drag on the detector
    w.recompute()
    st = w.pf_roi.getState()
    assert abs(st["pos"][0] + st["size"][0] / 2 - (x0 - 4)) < 1e-6
    w.close()
