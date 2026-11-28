"""Mean spectrum = constant baseline ("zero line") + a broad pedestal + two narrow spikes,
and the split of the gas-monitor (XGM) pulse energy between the three components.

* Pedestal: split Gaussian (one centre, σ_left and σ_right): the p11456 HIREX pedestal rises
  over ~80 px and falls over ~130 px.  ``asym=False`` makes it a plain Gaussian.
* Spikes: pseudo-Voigt  (1-η)·Gaussian + η·Lorentzian with the same FWHM, integrated over each
  pixel.  η is shared by both spikes and fitted (0 = pure Gaussian, 1 = pure Lorentzian);
  ``gauss_only=True`` fixes η = 0.  The measured spikes are ~1.5 px wide with wings that reach
  ±5 px: a Gaussian cannot have both, so with η = 0 the wings are left out of every component.
* Fit in two steps: (1) the pedestal on the spectrum with the spike region cut out, (2) the
  spikes on what is left, started at the two highest local maxima; then everything together,
  starting from (1)+(2) and from other placements of the second spike.  Smallest χ² wins.

Every "A" is the area of its component (for the spikes including the Lorentzian tails).  The
components are added, never subtracted from each other, so each count above the zero line
belongs to exactly one model and nothing is counted twice.  The XGM mean is the energy of the
whole spectrum above the zero line, so component i carries E_i = XGM · A_i / ΣA.
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf

NAMES = ("broad", "peak 1", "peak 2")
SQ2PI = np.sqrt(2 * np.pi)
S2 = np.sqrt(2.0)
HWHM = np.sqrt(2 * np.log(2))           # Lorentzian HWHM = this x Gaussian σ  (same FWHM)
_last_error = [""]

# Start values from the p11456 HIREX mean spectra (pixels, frame 20, 2026-11-28): pedestal peaking
# near px 1888 (σ_left ~28, σ_right ~50), spikes at px ~1888 and ~1890, σ ~0.6-0.8 px.
# (height above the zero line, centre, σ); the pedestal with (σ_left, σ_right).
HIREX_START = dict(zero=0.0, broad=(30.0, 1888.0, (28.0, 50.0)), peak1=(600.0, 1888.0, 0.7),
                   peak2=(400.0, 1890.0, 0.7), eta=0.5)

# p = [c0, A_b, x_b, sL_b, sR_b, A_1, x_1, s_1, A_2, x_2, s_2, eta]
BROAD, PEAK1, PEAK2, ETA = slice(1, 5), slice(5, 8), slice(8, 11), 11
AREAS = [1, 5, 8]
NPAR = 12


def split_gauss(x, area, x0, sl, sr):
    h = area / (np.sqrt(np.pi / 2) * (sl + sr))
    s = np.where(x < x0, sl, sr)
    return h * np.exp(-0.5 * ((x - x0) / s) ** 2)


def pix_gauss(x, area, x0, sig, w=1.0):
    """Gaussian of area `area` averaged over pixels of width w centred on x."""
    return area * 0.5 * (erf((x + w / 2 - x0) / (S2 * sig)) - erf((x - w / 2 - x0) / (S2 * sig))) / w


def pix_lorentz(x, area, x0, hwhm, w=1.0):
    return area / np.pi * (np.arctan((x + w / 2 - x0) / hwhm) - np.arctan((x - w / 2 - x0) / hwhm)) / w


def pix_pvoigt(x, area, x0, sig, eta, w=1.0):
    g = pix_gauss(x, area, x0, sig, w)
    return g if eta == 0 else (1 - eta) * g + eta * pix_lorentz(x, area, x0, HWHM * sig, w)


def gauss(x, area, x0, sig):
    return area / (sig * SQ2PI) * np.exp(-0.5 * ((x - x0) / sig) ** 2)


def components(x, p, w=1.0):
    """The three components (without the zero line) at x."""
    return (split_gauss(x, *p[BROAD]), pix_pvoigt(x, *p[PEAK1], p[ETA], w), pix_pvoigt(x, *p[PEAK2], p[ETA], w))


def model(x, p, w=1.0):
    b, g1, g2 = components(x, p, w)
    return p[0] + b + g1 + g2


def start_params(start):
    """{zero, broad: (h, x0, (sL, sR) or s), peak1/2: (h, x0, s), eta} -> parameter vector."""
    h, x0, s = start["broad"]
    sl, sr = (s, s) if np.isscalar(s) else s
    out = [start.get("zero", 0.0), h * np.sqrt(np.pi / 2) * (sl + sr), x0, sl, sr]
    for k in ("peak1", "peak2"):
        h, x0, s = start[k]
        out += [h * s * SQ2PI, x0, s]
    return np.array(out + [start.get("eta", 0.5)], float)


def _pedestal_guess(x, y, c0, xp, cutw):
    w = np.clip(y - c0, 0, None) * (np.abs(x - xp) > cutw)
    if w.sum() <= 0:
        w = np.clip(y - c0, 0, None)
    xb = float(np.sum(w * x) / w.sum())
    left, right = w * (x < xb), w * (x >= xb)
    dx = abs(float(np.median(np.diff(x)))) or 1.0
    sl = float(np.sqrt(max(np.sum(left * (x - xb) ** 2) / max(left.sum(), 1e-12), (3 * dx) ** 2)))
    sr = float(np.sqrt(max(np.sum(right * (x - xb) ** 2) / max(right.sum(), 1e-12), (3 * dx) ** 2)))
    frac = max(np.mean(np.abs(x - xp) > cutw), 0.5)
    return [float(np.sum(w) * dx / frac), xb, sl, sr]


def _spike_window(z, i1, dx):
    """Half width (px) of the spike region: grows until the data is back near the pedestal level
    found just outside it."""
    n = len(z)
    for W in range(3, 40):
        lo, hi = max(i1 - W, 0), min(i1 + W, n - 1)
        out_l = np.median(z[max(lo - 15, 0):lo]) if lo > 0 else 0.0
        out_r = np.median(z[hi + 1:hi + 16]) if hi < n - 1 else 0.0
        if z[lo] <= 1.3 * max(out_l, 0) + 0.02 * z[i1] and z[hi] <= 1.3 * max(out_r, 0) + 0.02 * z[i1]:
            return W * dx
    return 40 * dx


def fit(x, y, start=None, asym=True, gauss_only=False):
    """Fit the mean spectrum.  Returns a dict, or None if there is too little data.

    p, cov            parameters (BROAD / PEAK1 / PEAK2 slices, ETA) and covariance
    areas, area_err   area of broad, peak 1, peak 2 (peak 1 = the lower x of the two spikes)
    frac, frac_err    area fractions (errors from the covariance, by sampling)
    data_area         sum of (data - c0) x pixel width over the window, to compare with sum(areas)
    start             optional start values (HIREX_START format), tried as one more start
    asym              False: symmetric pedestal;  gauss_only: spikes are pure Gaussians (η = 0)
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
    n = len(x)
    edge = max(3, n // 20)
    c0 = float(np.nanmedian(np.r_[y[:edge], y[-edge:]]))
    z = y - c0
    i1 = int(np.argmax(z))
    xp = float(x[i1])
    W = _spike_window(z, i1, dx)
    out = np.abs(x - xp) > W

    # (1) pedestal without the spikes
    ped0 = _pedestal_guess(x, y, c0, xp, W)
    fp = (lambda xx, c, a, x0, sl, sr: c + split_gauss(xx, a, x0, sl, sr))
    blo, bhi = [-np.inf, 0, x[0], 2 * dx, 2 * dx], [np.inf, np.inf, x[-1], span, span]
    try:
        pp, _ = curve_fit(fp, x[out], y[out], p0=np.clip([c0] + ped0, np.array(blo) + 1e-9, np.array(bhi) - 1e-9),
                          bounds=(blo, bhi), max_nfev=3000) if out.sum() > 8 else (np.r_[c0, ped0], None)
    except (RuntimeError, ValueError):
        pp = np.r_[c0, ped0]
    if not asym:
        pp[3] = pp[4] = 0.5 * (pp[3] + pp[4])
    # (2) spikes on the rest: the two highest local maxima in the spike region
    m = ~out
    xm, rm = x[m], y[m] - fp(x[m], *pp)
    loc = [i for i in range(1, len(rm) - 1) if rm[i] >= rm[i - 1] and rm[i] >= rm[i + 1]]
    loc = sorted(loc, key=lambda i: -rm[i])
    ia = loc[0] if loc else int(np.argmax(rm))
    s0 = max(0.7 * dx, dx / 2)
    cand2 = [xm[i] for i in loc[1:3]] + [xm[ia] + k * dx for k in (-3, -2, -1.5, 1.5, 2, 3)]
    eta0 = 0.0 if gauss_only else 0.5
    starts = []
    for x2 in cand2:
        h2 = max(float(np.interp(x2, xm, rm)), 0.1 * rm[ia])
        starts.append(np.r_[pp, rm[ia] * s0 * SQ2PI, xm[ia], s0, h2 * s0 * SQ2PI, x2, s0, eta0])
    if start is not None:
        q = start_params(start)
        if x[0] <= q[6] <= x[-1] and x[0] <= q[9] <= x[-1]:
            if gauss_only:
                q[ETA] = 0.0
            starts.append(q)

    lo = np.array([-np.inf, 0, x[0], 2 * dx, 2 * dx, 0, xp - W, dx / 5, 0, xp - W, dx / 5, 0.0])
    hi = np.array([np.inf, np.inf, x[-1], span, span, np.inf, xp + W, W, np.inf, xp + W, W, 1.0])
    free = [i for i in range(NPAR) if not ((not asym and i == 4) or (gauss_only and i == ETA))]

    def expand(r):
        q = np.zeros(NPAR)
        q[free] = r
        if not asym:
            q[4] = q[3]
        if gauss_only:
            q[ETA] = 0.0
        return q

    def f(xx, *r):
        return model(xx, expand(np.asarray(r)), dx)

    eps = 1e-6 * max(span, 1.0)

    def clip(q):
        q = np.minimum(np.maximum(q, np.where(np.isfinite(lo), lo + eps, q)), np.where(np.isfinite(hi), hi - eps, q))
        q[ETA] = min(max(q[ETA], 0.0), 1.0)
        return q

    best = None
    for q in starts:
        try:
            r, c = curve_fit(f, x, y, p0=clip(q)[free], bounds=(lo[free], hi[free]), max_nfev=4000, x_scale="jac")
        except (RuntimeError, ValueError) as e:
            _last_error[0] = str(e)
            continue
        p_ = expand(r)
        chi = float(np.sum((y - model(x, p_, dx)) ** 2))
        if best is None or chi < best[0]:
            best = (chi, p_, c)
    if best is None:
        return None
    _, p, c = best
    cov = np.zeros((NPAR, NPAR))
    if np.all(np.isfinite(c)):
        cov[np.ix_(free, free)] = c
        if not asym:
            cov[4, :], cov[:, 4] = cov[3, :], cov[:, 3]
            cov[4, 4] = cov[3, 3]
    if p[6] > p[9]:                                         # peak 1 = the lower x
        sw = np.r_[0:5, 8:11, 5:8, 11]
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
                x=x, dx=dx, asym=asym, gauss_only=gauss_only, window=W)


def describe(p, k):
    """(centre, width text) of component k (0 = broad)."""
    if k == 0:
        _, x0, sl, sr = p[BROAD]
        return x0, (f"σ {sl:.3g}" if np.isclose(sl, sr) else f"σ left {sl:.3g} / right {sr:.3g}")
    _, x0, s = p[(PEAK1, PEAK2)[k - 1]]
    return x0, f"FWHM {2.3548 * s:.3g}"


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
