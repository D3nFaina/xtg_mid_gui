from pathlib import Path

import numpy as np

from xtg_mid_gui import specfit as sf

DATA = Path(__file__).parent / "data"
#               c0   A_b  x_b  sL  sR   A_1   x_1   s_1  A_2   x_2   s_2  eta
TRUE = np.array([0.3, 3500, 1888, 29, 49, 1670, 1887.8, 0.6, 1040, 1889.9, 0.6, 1.0])


def _spectrum(seed, p=TRUE):
    x = np.arange(1750, 2100.)
    return x, sf.model(x, p) + np.random.default_rng(seed).normal(0, 0.5, len(x))


def _load(name):
    d = np.loadtxt(DATA / name)
    m = (d[:, 0] >= 1757) & (d[:, 0] <= 2060)
    return d[m, 0], d[m, 1]


def test_close_twin_spikes_with_wings():
    tf = TRUE[sf.AREAS] / TRUE[sf.AREAS].sum()
    for seed in range(3):
        x, y = _spectrum(seed)
        r = sf.fit(x, y, start=sf.HIREX_START)
        assert np.allclose(r["frac"], tf, atol=0.01)
        assert abs(r["p"][6] - 1887.8) < 0.1 and abs(r["p"][9] - 1889.9) < 0.1
        assert abs(r["areas"].sum() / r["data_area"] - 1) < 0.02      # nothing counted twice


def test_den_second_plot_two_spikes_resolved():
    """Den's plot of 23:46: spikes at px 1888 (~745) and 1890 (~500) with a dip (~425) between."""
    x, y = _load("hirex_p11456_spikes.txt")
    r = sf.fit(x, y, start=sf.HIREX_START)
    assert abs(r["p"][6] - 1887.8) < 0.3 and abs(r["p"][9] - 1890.0) < 0.3
    assert r["rms"] < 3 and abs(r["areas"].sum() / r["data_area"] - 1) < 0.02
    assert np.allclose(r["frac"], [0.56, 0.27, 0.17], atol=0.03)
    i = np.flatnonzero(np.isin(x, [1888, 1889, 1890]))
    fitted = sf.model(x[i], r["p"])
    assert fitted[1] < fitted[0] and fitted[1] < fitted[2]           # the dip is there


def test_first_plot_and_gaussian_only():
    x, y = _load("hirex_p11456_digitised.txt")
    for go in (False, True):
        r = sf.fit(x, y, start=sf.HIREX_START, gauss_only=go)
        assert 1887.5 < r["p"][6] < 1888.8 and 1890.5 < r["p"][9] < 1892
        assert r["p"][3] < r["p"][4]                                   # pedestal rises faster than it falls
        assert abs(r["areas"].sum() / r["data_area"] - 1) < 0.03
        assert (r["p"][sf.ETA] == 0) == go


def test_symmetric_pedestal_option():
    p = TRUE.copy()
    p[3] = p[4] = 40
    x, y = _spectrum(1, p)
    r = sf.fit(x, y, asym=False)
    assert r["p"][3] == r["p"][4] and abs(r["p"][3] - 40) < 1.5


def test_split_energy_sums_to_xgm_mean():
    x, y = _spectrum(0)
    r = sf.fit(x, y)
    xgm = np.random.default_rng(2).normal(800, 50, 400)
    e = sf.split_energy(r, xgm)
    assert np.isclose(e["energy"].sum(), xgm.mean()) and e["n"] == 400 and np.all(e["energy_err"] > 0)
    assert sf.split_energy(r, [np.nan]) is None


def test_start_outside_data_is_ignored():
    x = np.arange(0, 400.)
    p = TRUE - np.r_[0, 0, 1700, 0, 0, 0, 1700, 0, 0, 1700, 0, 0]
    assert sf.fit(x, sf.model(x, p), start=sf.HIREX_START) is not None
