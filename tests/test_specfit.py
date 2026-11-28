from pathlib import Path

import numpy as np

from xtg_mid_gui import specfit as sf

TRUE = np.array([0.3, 1750, 1888, 30, 50, 1080, 1888.1, 1.6, 290, 1891.2, 1.6])


def _spectrum(seed, p=TRUE):
    x = np.arange(1757, 2061.)
    return x, sf.model(x, p) + np.random.default_rng(seed).normal(0, 0.5, len(x))


def test_pedestal_and_close_twin_spikes():
    tf = TRUE[sf.AREAS] / TRUE[sf.AREAS].sum()
    for seed in range(3):
        x, y = _spectrum(seed)
        r = sf.fit(x, y)
        assert r is not None
        assert np.allclose(r["frac"], tf, atol=0.01)
        assert abs(r["p"][6] - 1888.1) < 0.1 and abs(r["p"][9] - 1891.2) < 0.15
        assert abs(r["areas"].sum() / r["data_area"] - 1) < 0.02      # nothing counted twice


def test_symmetric_pedestal_option():
    p = TRUE.copy()
    p[3] = p[4] = 40
    x, y = _spectrum(1, p)
    r = sf.fit(x, y, asym=False)
    assert r["p"][3] == r["p"][4] and abs(r["p"][3] - 40) < 1


def test_digitised_hirex_spectrum():
    """The real p11456 spectrum (digitised from the GUI): pedestal ~57 %, spikes ~34 % and ~9 %."""
    d = np.loadtxt(Path(__file__).parent / "data" / "hirex_p11456_digitised.txt")
    x, y = d[:, 0], d[:, 1]
    m = (x >= 1757) & (x <= 2060)
    for start in (None, sf.HIREX_START):
        r = sf.fit(x[m], y[m], start=start)
        assert np.allclose(r["frac"], [0.566, 0.343, 0.091], atol=0.02)
        assert 1887.5 < r["p"][6] < 1888.6 and 1890.5 < r["p"][9] < 1892
        assert r["p"][3] < r["p"][4]                                    # rises faster than it falls
        assert abs(r["areas"].sum() / r["data_area"] - 1) < 0.03


def test_split_energy_sums_to_xgm_mean():
    x, y = _spectrum(0)
    r = sf.fit(x, y)
    xgm = np.random.default_rng(2).normal(800, 50, 400)
    e = sf.split_energy(r, xgm)
    assert np.isclose(e["energy"].sum(), xgm.mean()) and e["n"] == 400 and np.all(e["energy_err"] > 0)
    assert sf.split_energy(r, [np.nan]) is None


def test_start_outside_data_is_ignored():
    x = np.arange(0, 400.)
    p = TRUE - np.r_[0, 0, 1700, 0, 0, 0, 1700, 0, 0, 1700, 0]
    assert sf.fit(x, sf.model(x, p), start=sf.HIREX_START) is not None
