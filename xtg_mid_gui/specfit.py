"""Mean spectrum = constant baseline ("zero line") + a broad pedestal + two narrow peaks,
and the split of the gas-monitor (XGM) pulse energy between the three components.

* Broad pedestal: a split Gaussian (σ_left, σ_right around one centre).  The p11456 HIREX
  pedestal is clearly asymmetric (rises over ~80 px, falls over ~130 px); a symmetric
  Gaussian leaves a large residual there.  Set ``asym=False`` for a plain Gaussian.
* Narrow peaks: Gaussians integrated over each pixel (the spikes are only 1-2 px wide, so
  sampling the curve at the pixel centre would bias width and area).
* The two spikes share one σ (they are ~3 px apart and overlap; with free widths the fit trades
  width and area between them).  Set ``same_width=False`` to free them.
* Weights: σ_i = √(max(y_i - c0, 0) + noise²) (counting-like), so the long, low pedestal
  counts in the fit and is not swamped by the 300-count spikes.

Every parameter "A" is the area of its component, so the components are added, never
subtracted from each other: each count above the zero line belongs to exactly one model and
nothing is counted twice.  The XGM mean is the energy of the whole spectrum above the zero
line, so component i carries  E_i = XGM · A_i / (A_broad + A_1 + A_2).
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf

NAMES = ("broad", "peak 1", "peak 2")
SQ2PI = np.sqrt(2 * np.pi)
S2 = np.sqrt(2.0)
_last_error = [""]

# Start values read off the p11456 HIREX mean spectrum (pixels, frame 20, digitised from the GUI
# plot of 2026-11-28): zero line 0; pedestal ~18 counts high, peak near px 1888, falling to 0 by
# ~1800 on the left and ~2020 on the right (σ_left ~28, σ_right ~50); spike at px 1888 (~280 counts
# above the pedestal, σ ~1.6) and a second one at px 1891 (~150 counts, σ ~1.4).
# (height above the zero line, centre, σ) - the pedestal with (σ_left, σ_right).
HIREX_START = dict(zero=0.0, broad=(18.0, 1888.0, (28.0, 50.0)), peak1=(280.0, 1888.2, 1.6),
                   peak2=(150.0, 1891.3, 1.4))

# p = [c0, A_b, x_b, sL_b, sR_b, A_1, x_1, s_1, A_2, x_2, s_2]
BROAD, PEAK1, PEAK2 = slice(1, 5), slice(5, 8), slice(8, 11)
AREAS = [1, 5, 8]


def split_gauss(x, area, x0, sl, sr):
    h = area / (np.sqrt(np.pi / 2) * (sl + sr))
    s = np.where(x < x0, sl, sr)
    return h * np.exp(-0.5 * ((x - x0) / s) ** 2)


def pix_gauss(x, area, x0, sig, w=1.0):
    """Gaussian of area `area` integrated over pixels of width w centred on x (divided by w)."""
    return area * 0.5 * (erf((x + w / 2 - x0) / (S2 * sig)) - erf((x - w / 2 - x0) / (S2 * sig))) / w


def gauss(x, area, x0, sig):
    return area / (sig * SQ2PI) * np.exp(-0.5 * ((x - x0) / sig) ** 2)


def components(x, p, w=1.0):
    """The three components (without the zero line) at x."""
    return (split_gauss(x, *p[BROAD]), pix_gauss(x, *p[PEAK1], w), pix_gauss(x, *p[PEAK2], w))


def model(x, p, w=1.0):
    b, g1, g2 = components(x, p, w)
    return p[0] + b + g1 + g2


def start_params(start):
    """{zero, broad: (h, x0, (sL, sR) or s), peak1/2: (h, x0, s)} -> parameter vector (areas)."""
    h, x0, s = start["broad"]
    sl, sr = (s, s) if np.isscalar(s) else s
    out = [start.get("zero", 0.0), h * np.sqrt(np.pi / 2) * (sl + sr), x0, sl, sr]
    for k in ("peak1", "peak2"):
        h, x0, s = start[k]
        out += [h * s * SQ2PI, x0, s]
    return np.array(out, float)


def _guess(x, y):
    """Start values from the data: highest point, its half width on the narrower side, the
    pedestal from the spectrum with the spike cut out, the second spike as the next maximum."""
    dx = abs(float(np.median(np.diff(x)))) or 1.0
    n = len(x)
    edge = max(3, n // 20)
    c0 = float(np.nanmedian(np.r_[y[:edge], y[-edge:]]))
    z = y - c0
    i1 = int(np.nanargmax(z))
    half = z[i1] / 2
    lo = i1
    while lo > 0 and z[lo] > half:
        lo -= 1
    hi = i1
    while hi < n - 1 and z[hi] > half:
        hi += 1
    s_n = max(min(i1 - lo, hi - i1) * dx / 1.1775, dx / 2)
    cut = np.abs(x - x[i1]) > 10 * s_n
    w = np.clip(z, 0, None) * cut
    if w.sum() <= 0:
        w = np.clip(z, 0, None)
    xb = float(np.sum(w * x) / w.sum())
    left, right = w * (x < xb), w * (x >= xb)
    sl = float(np.sqrt(max(np.sum(left * (x - xb) ** 2) / max(left.sum(), 1e-12), (5 * s_n) ** 2)))
    sr = float(np.sqrt(max(np.sum(right * (x - xb) ** 2) / max(right.sum(), 1e-12), (5 * s_n) ** 2)))
    a_b = float(np.sum(w) * dx / max(cut.mean(), 0.5))
    ped = split_gauss(x, a_b, xb, sl, sr)
    a_1 = float(max(z[i1] - ped[i1], z[i1] * 0.3) * s_n * SQ2PI)
    rest = z - ped
    loc = np.zeros(n, bool)
    loc[1:-1] = (z[1:-1] >= z[:-2]) & (z[1:-1] >= z[2:])
    loc &= (np.abs(x - x[i1]) <= 10 * s_n) & (np.arange(n) != i1)
    if loc.any():
        i2 = int(np.flatnonzero(loc)[np.argmax(rest[loc])])
        x2, a_2 = float(x[i2]), float(max(rest[i2], z[i1] * 0.1) * s_n * SQ2PI)
    else:
        x2, a_2 = float(x[i1] + 1.5 * s_n), a_1 / 3
    return np.array([c0, a_b, xb, sl, sr, a_1, float(x[i1]), s_n, a_2, x2, s_n])


def fit(x, y, start=None, asym=True, same_width=True, weighted=True):
    """Fit the mean spectrum.  Returns a dict, or None if there is too little data.

    p, cov            fitted parameters (BROAD / PEAK1 / PEAK2 slices) and their covariance
    areas, area_err   area of broad, peak 1, peak 2 (peak 1 = the lower x of the two narrow ones)
    frac, frac_err    area fractions (errors from the covariance, by sampling)
    data_area         sum of (data - c0) x pixel width over the window, to compare with sum(areas)
    start             optional start values (HIREX_START format), tried with starts from the data;
                      the start with the smallest weighted residual wins
    asym              False: the pedestal is a symmetric Gaussian (σ_left = σ_right)
    same_width        True: both narrow spikes have the same σ (the spectrometer resolution); without
                      it the two overlapping spikes trade width and area and the split is unstable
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
    edge = max(3, len(x) // 20)
    noise2 = max(float(np.var(np.r_[y[:edge], y[-edge:]])), 1e-6 * float(np.nanmax(np.abs(y))) ** 2, 1e-12)
    x1, s_n = g[6], g[7]
    starts = [g]
    if start is not None:
        q = start_params(start)
        if x[0] <= q[6] <= x[-1] and x[0] <= q[9] <= x[-1]:
            starts.insert(0, q)
            x1 = q[6]
    win = max(15 * s_n, 10 * dx)
    lo = np.array([-np.inf, 0, x[0], 2 * dx, 2 * dx, 0, x1 - win, dx / 4, 0, x1 - win, dx / 4])
    hi = np.array([np.inf, np.inf, x[-1], span, span, np.inf, x1 + win, win, np.inf, x1 + win, win])
    eps = 1e-6 * max(span, 1.0)

    def clip(q):
        return np.minimum(np.maximum(q, np.where(np.isfinite(lo), lo + eps, q)),
                          np.where(np.isfinite(hi), hi - eps, q))

    for k in (-4, -3, -2, -1.5, -1, 1, 1.5, 2, 3, 4):     # the twin peak can sit on either side
        q = g.copy()
        q[9], q[10], q[7] = x1 + k * max(s_n, dx), max(s_n / 2, dx / 2), max(s_n / 1.5, dx / 2)
        q[8] = q[5] / 2
        starts.append(q)

    # tied parameters: σ_right = σ_left (symmetric pedestal), σ_2 = σ_1 (same width for the twin spikes)
    free = [i for i in range(11) if not ((not asym and i == 4) or (same_width and i == 10))]

    def expand(r):
        q = np.empty(11)
        q[free] = r
        if not asym:
            q[4] = q[3]
        if same_width:
            q[10] = q[7]
        return q

    def f(xx, *r):
        return model(xx, expand(np.asarray(r)), dx)

    best = None
    for q in starts:
        sig = np.sqrt(np.clip(y - q[0], 0, None) + noise2) if weighted else None
        try:
            r, c = curve_fit(f, x, y, p0=clip(q)[free], bounds=(lo[free], hi[free]), sigma=sig,
                             max_nfev=3000, x_scale="jac")
        except (RuntimeError, ValueError) as e:
            _last_error[0] = str(e)
            continue
        p_ = expand(r)
        res_w = (y - model(x, p_, dx)) / (sig if sig is not None else 1)
        chi = float(np.sum(res_w ** 2))
        if best is None or chi < best[0]:
            best = (chi, p_, c)
    if best is None:
        return None
    _, p, c = best
    cov = np.zeros((11, 11))
    if np.all(np.isfinite(c)):
        cov[np.ix_(free, free)] = c
        for tied, src in ((4, 3), (10, 7)):
            if tied not in free:
                cov[tied, :], cov[:, tied] = cov[src, :], cov[:, src]
                cov[tied, tied] = cov[src, src]
    if p[6] > p[9]:                                         # peak 1 = the lower x
        sw = np.r_[0:5, 8:11, 5:8]
        p, cov = p[sw], cov[np.ix_(sw, sw)]
    areas = p[AREAS]
    area_err = np.sqrt(np.clip(np.diag(cov)[AREAS], 0, None))
    frac = areas / areas.sum()
    try:
        smp = np.random.default_rng(0).multivariate_normal(areas, cov[np.ix_(AREAS, AREAS)], 4000,
                                                           check_valid="ignore")
        smp = np.clip(smp, 0, None)
        tot = smp.sum(1, keepdims=True)
        frac_err = np.nanstd(smp / np.where(tot > 0, tot, np.nan), axis=0)
    except (np.linalg.LinAlgError, ValueError):
        frac_err = np.full(3, np.nan)
    resid = y - model(x, p, dx)
    return dict(p=p, cov=cov, areas=areas, area_err=area_err, frac=frac, frac_err=frac_err,
                data_area=float(np.sum(y - p[0]) * dx), rms=float(np.sqrt(np.mean(resid ** 2))),
                x=x, dx=dx, asym=asym, same_width=same_width)


def describe(p, k):
    """(centre, width text) of component k (0 = broad)."""
    if k == 0:
        _, x0, sl, sr = p[BROAD]
        return x0, (f"σ {sl:.3g}" if np.isclose(sl, sr) else f"σ left {sl:.3g} / right {sr:.3g}")
    _, x0, s = p[(PEAK1, PEAK2)[k - 1]]
    return x0, f"σ {s:.3g}"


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
