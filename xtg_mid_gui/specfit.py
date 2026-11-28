"""Mean spectrum = constant baseline ("zero line") + one broad Gaussian + two narrow Gaussians,
and the split of the gas-monitor (XGM) pulse energy between the three components.

Each Gaussian is  A / (σ √(2π)) · exp(-(x - x0)² / 2σ²), so A is its area (integral).  The
components are added (not subtracted from each other), so every count above the baseline is
given to exactly one model: the areas never double count.  The XGM mean is the energy of the
whole spectrum above the baseline, so component i carries  E_i = XGM · A_i / (A_1 + A_2 + A_3).
"""
from __future__ import annotations

import numpy as np

NAMES = ("broad", "peak 1", "peak 2")
_last_error = [""]
SQ2PI = np.sqrt(2 * np.pi)


# Start values read off the p11456 HIREX mean spectrum (pixels, frame 20; 2026-11-28):
# zero line 0, broad pedestal ~18 counts high centred near px 1900 (falls to 0 by ~1780 / ~2020),
# twin spike at px 1888 (~280 counts above the pedestal) and px 1890 (~150 counts), each ~1-1.5 px wide.
# Given as (height above the zero line, centre, sigma); used together with starts estimated from the data.
HIREX_START = dict(zero=0.0, broad=(18.0, 1900.0, 45.0), peak1=(280.0, 1888.0, 1.3), peak2=(150.0, 1890.0, 1.0))


def start_params(start):
    """(height, centre, sigma) start values -> model parameter vector (areas)."""
    out = [start.get("zero", 0.0)]
    for k in ("broad", "peak1", "peak2"):
        h, x0, sg = start[k]
        out += [h * sg * SQ2PI, x0, sg]
    return np.array(out, float)


def gauss(x, area, x0, sig):
    return area / (sig * SQ2PI) * np.exp(-0.5 * ((x - x0) / sig) ** 2)


def model(x, p):
    """p = [c0, A_b, x_b, s_b, A_1, x_1, s_1, A_2, x_2, s_2]"""
    return p[0] + gauss(x, *p[1:4]) + gauss(x, *p[4:7]) + gauss(x, *p[7:10])


def jac(x, p):
    """d model / d p, shape (len(x), 10)."""
    J = np.empty((len(x), 10))
    J[:, 0] = 1.0
    for k in range(3):
        a, x0, sg = p[1 + 3 * k:4 + 3 * k]
        u = (x - x0) / sg
        g = np.exp(-0.5 * u * u) / (sg * SQ2PI)
        J[:, 1 + 3 * k] = g
        J[:, 2 + 3 * k] = a * g * u / sg
        J[:, 3 + 3 * k] = a * g * (u * u - 1) / sg
    return J


def _guess(x, y):
    dx = abs(float(np.median(np.diff(x)))) or 1.0
    n = len(x)
    edge = max(3, n // 20)
    c0 = float(np.nanmedian(np.r_[y[:edge], y[-edge:]]))
    z = y - c0
    i1 = int(np.nanargmax(z))
    # narrow peaks: width from the half maximum of the highest one
    half = z[i1] / 2
    lo = i1
    while lo > 0 and z[lo] > half:
        lo -= 1
    hi = i1
    while hi < n - 1 and z[hi] > half:
        hi += 1
    s_n = max(min(i1 - lo, hi - i1) * dx / 1.1775, dx / 2)       # narrower side: the twin peak widens the other
    # broad part: the spectrum with the narrow peaks cut out
    cut = np.abs(x - x[i1]) > 10 * s_n
    w = np.clip(z, 0, None) * cut
    if w.sum() <= 0:
        w = np.clip(z, 0, None)
    xb = float(np.sum(w * x) / w.sum())
    sb = float(np.sqrt(max(np.sum(w * (x - xb) ** 2) / w.sum(), (5 * s_n) ** 2)))
    a_b = float(np.sum(w) * dx / max(cut.mean(), 0.5))
    a_1 = float(max(z[i1] - gauss(x[i1], a_b, xb, sb), z[i1] * 0.3) * s_n * SQ2PI)
    # second narrow peak: the highest other local maximum near the first one
    rest = z - gauss(x, a_b, xb, sb)
    loc = np.zeros(n, bool)
    loc[1:-1] = (z[1:-1] >= z[:-2]) & (z[1:-1] >= z[2:])
    loc &= (np.abs(x - x[i1]) <= 10 * s_n) & (np.arange(n) != i1)
    if loc.any():
        i2 = int(np.flatnonzero(loc)[np.argmax(rest[loc])])
        x2, a_2 = float(x[i2]), float(max(rest[i2], z[i1] * 0.1) * s_n * SQ2PI)
    else:                                                          # no second maximum: start on the shoulder
        x2, a_2 = float(x[i1] + 1.5 * s_n), a_1 / 3
    return np.array([c0, a_b, xb, sb, a_1, float(x[i1]), s_n, a_2, x2, s_n])


def fit(x, y, start=None):
    """Fit the mean spectrum.  Returns a dict, or None if there is too little data.

    p, cov            fitted parameters (see model) and their covariance
    areas, area_err   area of broad, peak 1, peak 2 (peak 1 = the lower x of the two narrow ones)
    frac, frac_err    area fractions (errors from the covariance, by sampling)
    data_area         integral of (data - c0) over the fitted window, to compare with sum(areas)

    start: optional {zero, broad, peak1, peak2: (height, centre, sigma)} start values (e.g. HIREX_START),
    tried together with starts estimated from the data (highest point, half width, second maximum);
    the start giving the smallest residual wins.  Ignored if its peaks are outside the data.
    """
    from scipy.optimize import curve_fit

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 15:
        return None
    if x[0] > x[-1]:
        x, y = x[::-1], y[::-1]
    dx = float(np.median(np.diff(x)))
    span = float(x[-1] - x[0])
    g = _guess(x, y)
    x1, s_n = g[5], g[6]
    win = max(15 * s_n, 10 * dx)                   # the two narrow peaks stay near the highest point
    lo = np.array([-np.inf, 0, x[0], 3 * dx, 0, x1 - win, dx / 4, 0, x1 - win, dx / 4])
    hi = np.array([np.inf, np.inf, x[-1], span, np.inf, x1 + win, win, np.inf, x1 + win, win])
    eps = 1e-6 * max(span, 1.0)

    def clip(q):
        return np.minimum(np.maximum(q, np.where(np.isfinite(lo), lo + eps, q)), np.where(np.isfinite(hi), hi - eps, q))

    # the twin peak can sit on either side and is easily missed: try several starts, keep the best
    starts = [g]
    if start is not None:
        q = start_params(start)
        if x[0] <= q[5] <= x[-1] and x[0] <= q[8] <= x[-1]:
            starts.insert(0, q)
            x1 = q[5]                              # narrow peaks searched around the given position
            lo[5] = lo[8] = min(lo[5], x1 - win)
            hi[5] = hi[8] = max(hi[5], x1 + win)
    for k in (-4, -3, -2, -1.5, -1, 1, 1.5, 2, 3, 4):
        q = g.copy()
        q[8], q[9], q[6] = x1 + k * max(s_n, dx), max(s_n / 2, dx / 2), max(s_n / 1.5, dx / 2)
        q[7] = q[4] / 2
        starts.append(q)
    best = None
    for q in starts:
        try:
            p_, c_ = curve_fit(lambda xx, *r: model(xx, r), x, y, p0=clip(q), bounds=(lo, hi), max_nfev=1000,
                               jac=lambda xx, *r: jac(xx, r), x_scale="jac")
        except (RuntimeError, ValueError) as e:
            _last_error[0] = str(e)
            continue
        chi = float(np.sum((y - model(x, p_)) ** 2))
        if best is None or chi < best[0]:
            best = (chi, p_, c_)
    if best is None:
        return None
    _, p, cov = best
    if not np.all(np.isfinite(cov)):
        cov = np.zeros((len(p), len(p)))
    # the broad Gaussian is the widest one; the narrow ones are ordered by position
    blocks = [(1, 4), (4, 7), (7, 10)]
    order = sorted(blocks, key=lambda b: -p[b[0] + 2])
    broad, narrow = order[0], sorted(order[1:], key=lambda b: p[b[0] + 1])
    idx = [0] + [i for b in (broad, *narrow) for i in range(*b)]
    p, cov = p[idx], cov[np.ix_(idx, idx)]
    areas = p[[1, 4, 7]]
    area_err = np.sqrt(np.clip(np.diag(cov)[[1, 4, 7]], 0, None))
    frac = areas / areas.sum()
    rng = np.random.default_rng(0)
    try:
        smp = rng.multivariate_normal(areas, cov[np.ix_([1, 4, 7], [1, 4, 7])], 4000, check_valid="ignore")
        smp = np.clip(smp, 0, None)
        f = smp / np.where(smp.sum(1, keepdims=True) > 0, smp.sum(1, keepdims=True), np.nan)
        frac_err = np.nanstd(f, axis=0)
    except (np.linalg.LinAlgError, ValueError):
        frac_err = np.full(3, np.nan)
    resid = y - model(x, p)
    data_area = float(np.trapezoid(y - p[0], x) if hasattr(np, "trapezoid") else np.trapz(y - p[0], x))
    return dict(p=p, cov=cov, areas=areas, area_err=area_err, frac=frac, frac_err=frac_err,
                data_area=data_area, rms=float(np.sqrt(np.mean(resid ** 2))), x=x)


def split_energy(res, xgm):
    """XGM shots (µJ) -> per component: (mean µJ, error µJ).  Error combines the XGM
    standard error of the mean and the fit error of the fraction."""
    xgm = np.asarray(xgm, float)
    xgm = xgm[np.isfinite(xgm)]
    if res is None or not xgm.size:
        return None
    m = float(xgm.mean())
    sem = float(xgm.std(ddof=1) / np.sqrt(xgm.size)) if xgm.size > 1 else np.nan
    e = m * res["frac"]
    err = np.sqrt((sem * res["frac"]) ** 2 + (m * res["frac_err"]) ** 2)
    return dict(mean=m, std=float(xgm.std(ddof=1)) if xgm.size > 1 else np.nan, sem=sem, n=int(xgm.size),
                energy=e, energy_err=err)
