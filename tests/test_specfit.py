import numpy as np

from xtg_mid_gui import specfit as sf


def _spectrum(seed):
    x = np.arange(1700, 2100.)
    true = np.array([0.3, 17 * 50 * 2.5066, 1905, 50, 280 * 1.2 * 2.5066, 1888, 1.2, 150 * 2.5066, 1890.5, 1.0])
    return x, sf.model(x, true) + np.random.default_rng(seed).normal(0, 0.5, len(x)), true


def test_three_gaussians_close_twin_peaks():
    for seed in range(3):
        x, y, true = _spectrum(seed)
        r = sf.fit(x, y)
        assert r is not None
        tf = true[[1, 4, 7]] / true[[1, 4, 7]].sum()
        assert np.allclose(r["frac"], tf, atol=0.01)
        assert abs(r["p"][5] - 1888) < 0.1 and abs(r["p"][8] - 1890.5) < 0.1
        assert abs(r["areas"].sum() / r["data_area"] - 1) < 0.02      # nothing counted twice


def test_split_energy_sums_to_xgm_mean():
    x, y, _ = _spectrum(0)
    r = sf.fit(x, y)
    xgm = np.random.default_rng(2).normal(800, 50, 400)
    e = sf.split_energy(r, xgm)
    assert np.isclose(e["energy"].sum(), xgm.mean()) and e["n"] == 400 and np.all(e["energy_err"] > 0)
    assert sf.split_energy(r, [np.nan]) is None


def test_hirex_start_values_used():
    x, y, true = _spectrum(5)
    r = sf.fit(x, y, start=sf.HIREX_START)
    tf = true[[1, 4, 7]] / true[[1, 4, 7]].sum()
    assert np.allclose(r["frac"], tf, atol=0.01)
    xo = np.arange(0, 500.)                              # start outside the data: ignored, still fits
    assert sf.fit(xo, sf.model(xo, true - np.r_[0, 0, 1650, 0, 0, 1650, 0, 0, 1650, 0]), start=sf.HIREX_START) is not None
