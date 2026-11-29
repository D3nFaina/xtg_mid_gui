"""Pure analysis functions (no Qt), shared by the GUI, the tests and scripts."""
from __future__ import annotations

import warnings

import numpy as np


# ---------------------------------------------------------------- ROIs
def ellipse_mask(shape, cx, cy, rx, ry, angle_deg=0.0) -> np.ndarray:
    """Boolean mask of an ellipse centred at (cx, cy) in pixel coords
    (x = column, y = row), semi-axes rx, ry, rotated by angle_deg."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    a = np.deg2rad(angle_deg)
    dx, dy = xx + 0.5 - cx, yy + 0.5 - cy
    u = dx * np.cos(a) + dy * np.sin(a)
    v = -dx * np.sin(a) + dy * np.cos(a)
    return (u / max(rx, 1e-9)) ** 2 + (v / max(ry, 1e-9)) ** 2 <= 1.0


def rect_mask(shape, cx, cy, rx, ry, angle_deg=0.0) -> np.ndarray:
    """Boolean mask of a (rotated) rectangle with half-widths rx, ry, same convention as ellipse_mask."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    a = np.deg2rad(angle_deg)
    dx, dy = xx + 0.5 - cx, yy + 0.5 - cy
    u = dx * np.cos(a) + dy * np.sin(a)
    v = -dx * np.sin(a) + dy * np.cos(a)
    return (np.abs(u) <= rx) & (np.abs(v) <= ry)


def roi_crop(shape, geom):
    """(row slice, col slice, mask in the crop) for geom = (cx, cy, rx, ry, angle[, kind]),
    kind = "ellipse" (default) or "rectangle"."""
    ny, nx = shape
    cx, cy, rx, ry, ang = geom[:5]
    kind = geom[5] if len(geom) > 5 else "ellipse"
    r = (np.hypot(rx, ry) if str(kind).startswith("rect") else max(rx, ry)) + 1
    y0, y1 = int(max(0, np.floor(cy - r))), int(min(ny, np.ceil(cy + r)))
    x0, x1 = int(max(0, np.floor(cx - r))), int(min(nx, np.ceil(cx + r)))
    if y1 <= y0 or x1 <= x0:
        return slice(0, 0), slice(0, 0), np.zeros((0, 0), bool)
    f = rect_mask if str(kind).startswith("rect") else ellipse_mask
    m = f((y1 - y0, x1 - x0), cx - x0, cy - y0, rx, ry, ang)
    return slice(y0, y1), slice(x0, x1), m


ellipse_crop = roi_crop          # backwards-compatible name


def roi_stats(images: np.ndarray, geom) -> tuple[np.ndarray, int]:
    """Per-shot SUM over the ROI (ellipse or rect) and its pixel count (NaN pixels ignored)."""
    ys, xs, m = roi_crop(images.shape[1:], geom)
    if m.sum() == 0:
        return np.full(len(images), np.nan), 0
    crop = images[:, ys, xs][:, m].astype(np.float64)
    good = np.isfinite(crop).any(axis=0)          # pixels in a gap (e.g. between AGIPD tiles) do not count
    npx = int(good.sum())
    if npx == 0:
        return np.full(len(images), np.nan), 0
    return np.nansum(crop[:, good], axis=1), npx


def roi_signal(images, geom, bkg_geoms=()) -> np.ndarray:
    """Integrated ROI counts minus npx * (mean per-pixel level of the background ROIs)."""
    s, npx = roi_stats(images, geom)
    if not bkg_geoms or npx == 0:
        return s
    tot, n = np.zeros(len(images)), 0
    for g in bkg_geoms:
        b, nb = roi_stats(images, g)
        if nb:
            tot += b
            n += nb
    return s - npx * tot / n if n else s


# ---------------------------------------------------------------- spectrometers
def spectrum_integral(spec, n_edge=20, window=None):
    """Per-shot integral and centroid of (n, npx) spectra.

    Each shot gets an edge-baseline subtraction (mean of the first/last n_edge px).
    window = (i0, i1) pixel indices into the spectrum restricts the integral and
    centroid, e.g. to the seed line.  Returns (integral, centroid_px_index)."""
    spec = np.asarray(spec, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN edges / shots
        if n_edge > 0 and spec.shape[1] > 2 * n_edge:
            # NaN pixels (dead / masked) are left out of the baseline; no finite edge pixel -> 0
            base = np.nanmean(np.concatenate([spec[:, :n_edge], spec[:, -n_edge:]], axis=1), axis=1)
            spec = spec - np.nan_to_num(base)[:, None]
        i0, i1 = (0, spec.shape[1]) if window is None else (max(0, int(window[0])), min(spec.shape[1], int(window[1])))
        sub = spec[:, i0:i1]
        empty = ~np.isfinite(sub).any(axis=1)                 # no valid pixel in the window
        integ = np.nansum(sub, axis=1)
        integ[empty] = np.nan
        w = np.clip(np.nan_to_num(sub, nan=0.0), 0, None)
        ws = w.sum(axis=1)
        cen = (w * np.arange(i0, i1)[None]).sum(axis=1) / ws
    cen[ws <= 0] = np.nan
    return integ, cen


# ---------------------------------------------------------------- photonizing
def photonize(a, photon_energy) -> np.ndarray:
    """Energy-calibrated detector frames (keV) -> photon counts: values < 0 become NaN,
    the others round(value / photon_energy).  NaN (masked) pixels stay NaN."""
    a = np.asarray(a, np.float32)
    with np.errstate(invalid="ignore"):
        out = np.rint(a / np.float32(photon_energy))
        out[a < 0] = np.nan
    return out


# ---------------------------------------------------------------- shot cleaning
def robust_mask(x, nmad=5.0) -> np.ndarray:
    """True = keep. Median/MAD z-score cut (as in the p7016 notebook)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return ok
    med = np.nanmedian(x[ok])
    mad = np.nanmedian(np.abs(x[ok] - med)) * 1.4826
    if mad == 0:
        return ok
    return ok & (np.abs(x - med) <= nmad * mad)


def clean_scan(pump, probe, nmad=5.0, min_frac=0.0, positive=True, report=None,
               threshold=0.0) -> np.ndarray:
    """Keep shots with finite diodes, (optionally) diodes above `threshold`, inside the MAD cut,
    and above min_frac x median (drops X-ray-off shots).

    A cut that would remove EVERY shot of the scan is not applied (e.g. diodes that are
    negative-going or have an offset, or a monitor that is all NaN); its name goes into
    report["skipped"].  report["cut"] counts the shots each applied cut removed."""
    pump, probe = np.asarray(pump, float), np.asarray(probe, float)
    rep = {"cut": {}, "skipped": []} if report is None else report
    rep.setdefault("cut", {})
    rep.setdefault("skipped", [])
    keep = np.isfinite(pump) & np.isfinite(probe)
    if not keep.any():
        rep["skipped"].append("no finite diode values")
        return np.ones(len(pump), bool)

    def apply(name, m):
        nonlocal keep
        new = keep & m
        if new.any():
            rep["cut"][name] = int(keep.sum() - new.sum())
            keep = new
        else:
            rep["skipped"].append(name)

    with np.errstate(invalid="ignore"):
        if positive:
            apply(f"diode <= {threshold:g}", (pump > threshold) & (probe > threshold))
        if nmad > 0:
            apply("MAD", robust_mask(pump, nmad) & robust_mask(probe, nmad))
        if min_frac > 0:
            mp, mq = np.nanmedian(pump[keep]), np.nanmedian(probe[keep])
            if mp > 0 and mq > 0:
                apply("beam off", (pump > min_frac * mp) & (probe > min_frac * mq))
            else:
                rep["skipped"].append("beam off (median <= 0)")
    return keep


# ---------------------------------------------------------------- normalisation
NORMALISERS = {
    "none": lambda pu, pr: np.ones_like(pu),
    "probe": lambda pu, pr: pr,
    "pump": lambda pu, pr: pu,
    "pump^2": lambda pu, pr: pu ** 2,
    "pump x probe": lambda pu, pr: pu * pr,
    "pump^2 x probe": lambda pu, pr: pu ** 2 * pr,
}


def normaliser(name, pump, probe) -> np.ndarray:
    v = np.asarray(NORMALISERS[name](np.asarray(pump, float), np.asarray(probe, float)), float).copy()
    v[~np.isfinite(v) | (v == 0)] = np.nan
    return v


def ratio_of_means(num, den):
    """r = <num>/<den> and its standard error (ratio-estimator residuals),
    which handles correlated num/den correctly.  Returns (r, se, n)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den = num[ok], den[ok]
    n = len(num)
    if n == 0:
        return np.nan, np.nan, 0
    mn, md = np.nanmean(num), np.nanmean(den)
    if md == 0:
        return np.nan, np.nan, n
    r = mn / md
    se = np.sqrt(np.nansum((num - r * den) ** 2) / max(n - 1, 1) / n) / abs(md)
    return r, se, n


def delay_series(delays, per_scan_num, per_scan_den):
    """Combine scans into a delay series.

    delays: (n_scans,) one delay per scan.  per_scan_num / den: lists of per-shot
    arrays (signal, normaliser) for each scan.  Scans with the same delay are
    merged (all their shots pooled).  Returns sorted (delay, value, error, n_shots).
    """
    delays = np.asarray(delays, float)
    out = []
    for d in np.unique(delays[np.isfinite(delays)]):
        idx = np.flatnonzero(delays == d)
        num = np.concatenate([per_scan_num[i] for i in idx])
        den = np.concatenate([per_scan_den[i] for i in idx])
        out.append((d, *ratio_of_means(num, den)))
    if not out:
        z = np.array([])
        return z, z, z, z
    a = np.array(out, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def pearson(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def param_steps(x, max_steps=60):
    """Motor positions of a stepped scan: groups values closer than 0.5 % of the range.
    Returns the step centres, or None if the values are not clearly stepped or there
    are more than max_steps positions (a continuous scan, e.g. a drifting temperature)."""
    x = np.sort(np.asarray(x, float)[np.isfinite(x)])
    if x.size == 0:
        return np.array([])
    span = x[-1] - x[0]
    if span <= 0:
        return np.array([x[0]])
    cuts = np.flatnonzero(np.diff(x) > 0.005 * span)
    if cuts.size + 1 > max_steps or cuts.size == 0:
        return None
    groups = np.split(x, cuts + 1)
    centres = np.array([np.nanmean(g) for g in groups])
    width = max(g[-1] - g[0] for g in groups)
    if width > 0.25 * np.diff(centres).min():          # values spread out: not a stepped motor
        return None
    return centres


def param_series(x, num, den=None, mode="auto", nbins=30, max_steps=60, min_shots=3):
    """Signal vs a parameter scanned inside the run(s).

    x, num, den: per-shot arrays (parameter, signal, normaliser; den=None -> 1).
    mode "auto": one point per motor step if the parameter is stepped (<= max_steps
    distinct positions), else nbins equal-width bins; "bins": always nbins bins.
    Each point = ratio of means of the shots in it (as for the delay series).
    Returns (centre, value, error, n_shots); points with < min_shots are dropped."""
    x, num = np.asarray(x, float), np.asarray(num, float)
    den = np.ones_like(num) if den is None else np.asarray(den, float)
    ok = np.isfinite(x) & np.isfinite(num) & np.isfinite(den)
    x, num, den = x[ok], num[ok], den[ok]
    z = np.array([])
    if x.size == 0:
        return z, z, z, z
    steps = param_steps(x, max_steps) if mode == "auto" else None
    if steps is not None and steps.size:
        mid = (steps[1:] + steps[:-1]) / 2
        idx = np.searchsorted(mid, x)                 # nearest step
        groups = range(steps.size)
    else:
        lo, hi = x.min(), x.max()
        edges = np.linspace(lo, hi if hi > lo else lo + 1, int(max(nbins, 1)) + 1)
        idx = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
        groups = range(len(edges) - 1)
    out = []
    for g in groups:
        m = idx == g
        if m.sum() >= min_shots:
            out.append((np.nanmean(x[m]), *ratio_of_means(num[m], den[m])))
    if not out:
        return z, z, z, z
    a = np.array(out, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


# ---------------------------------------------------------------- ROI position check
def roi_bkg_level(images, bkg_geoms=()) -> np.ndarray:
    """Per-frame mean per-pixel level of the background ROIs (0 if none)."""
    tot, n = np.zeros(len(images)), 0
    for g in bkg_geoms:
        b, nb = roi_stats(images, g)
        if nb:
            tot += b
            n += nb
    return tot / n if n else tot


def roi_position(images, geom, mode="com", bkg_level=None):
    """Per-frame position (x, y) in pixel coords (x = column, y = row, pixel centre at +0.5,
    as the ROIs) of the intensity inside the ROI.

    mode "com": centre of mass of (I - background), negative values set to 0;
    mode "max": the brightest pixel.  NaN where the ROI is empty."""
    if not hasattr(images, "covers"):                       # crop.CropStack: indexed as it is
        images = np.asarray(images)
    n = len(images)
    ys, xs, m = roi_crop(images.shape[1:], geom)
    nanxy = np.full(n, np.nan), np.full(n, np.nan)
    if m.sum() == 0:
        return nanxy
    crop = images[:, ys, xs].astype(np.float64)
    if bkg_level is not None:
        crop = crop - np.asarray(bkg_level, float).reshape(-1, 1, 1)
    yy, xx = np.mgrid[ys, xs]
    xx, yy = xx[m] + 0.5, yy[m] + 0.5
    v = crop[:, m]                                          # (n, npx)
    if mode == "max":
        ok = np.isfinite(v).any(axis=1)
        k = np.argmax(np.where(np.isfinite(v), v, -np.inf), axis=1)
        x, y = xx[k].astype(float), yy[k].astype(float)
        x[~ok], y[~ok] = np.nan, np.nan
        return x, y
    w = np.clip(np.nan_to_num(v, nan=0.0), 0, None)
    tot = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(tot > 0, (w * xx).sum(axis=1) / tot, np.nan)
        y = np.where(tot > 0, (w * yy).sum(axis=1) / tot, np.nan)
    return x, y


# ---------------------------------------------------------------- comparing traces
COMPARE_MODES = ("plain (not normalised)", "normalised (0 to 1)", "normalised to the peak in a delay range")


def normalise_trace(t, y, e, mode=0, t_range=None):
    """Scale one delay trace for the comparison panel.

    mode 0: as it is; 1: (y - min) / (max - min), so it runs from 0 to 1; 2: y / max of y
    for delays inside t_range = (t1, t2) (same units as t).  Errors are scaled with y.
    Returns (y, e, factor); NaN y if the scale cannot be found (e.g. no point in the range)."""
    t, y, e = (np.asarray(a, float) for a in (t, y, e))
    ok = np.isfinite(y)
    nan = np.full_like(y, np.nan)
    if mode == 0:
        return y, e, 1.0
    if not ok.any():
        return nan, nan, np.nan
    if mode == 1:
        lo, hi = np.nanmin(y), np.nanmax(y)
        if hi <= lo:
            return nan, nan, np.nan
        return (y - lo) / (hi - lo), e / (hi - lo), 1.0 / (hi - lo)
    t1, t2 = sorted(t_range) if t_range is not None else (-np.inf, np.inf)
    m = ok & (t >= t1) & (t <= t2)
    if not m.any():
        return nan, nan, np.nan
    peak = np.max(y[m])
    if peak <= 0:
        return nan, nan, np.nan
    return y / peak, e / abs(peak), 1.0 / peak


# ---------------------------------------------------------------- ROI profiles
def roi_profiles(img, geom, bkg_level=None, factor=3.0):
    """Two orthogonal projections of a ROI on a (mean) image, over a window `factor` times
    the ROI size (so the tails outside the ROI show).

    x profile: for every column of the window, the sum over the ROI's rows (its y extent);
    y profile: for every row, the sum over the ROI's columns.  The ROI angle is ignored.
    bkg_level: mean per-pixel background (background ROIs); its profile is the level times
    the finite pixels summed.  Returns {"window": (y0, y1, x0, x1), "crop": image of the window,
    "x"/"y": dict(pos, prof, bkg, edges)} (pos = pixel centres, edges = ROI edges)."""
    img = np.asarray(img, float)
    ny, nx = img.shape
    cx, cy, rx, ry = (float(v) for v in geom[:4])
    hx, hy = max(factor * rx, rx + 5), max(factor * ry, ry + 5)
    x0, x1 = int(max(0, np.floor(cx - hx))), int(min(nx, np.ceil(cx + hx)))
    y0, y1 = int(max(0, np.floor(cy - hy))), int(min(ny, np.ceil(cy + hy)))
    by0, by1 = int(max(0, np.floor(cy - ry))), int(min(ny, np.ceil(cy + ry)))
    bx0, bx1 = int(max(0, np.floor(cx - rx))), int(min(nx, np.ceil(cx + rx)))
    lvl = 0.0 if bkg_level is None or not np.isfinite(bkg_level) else float(bkg_level)
    out = {"window": (y0, y1, x0, x1), "crop": img[y0:y1, x0:x1], "band": ((by0, by1), (bx0, bx1))}
    for ax, band, (a, b), c, r in (("x", img[by0:by1, x0:x1], (x0, x1), cx, rx),
                                   ("y", img[y0:y1, bx0:bx1].T, (y0, y1), cy, ry)):
        fin = np.isfinite(band)
        prof = np.where(fin, band, 0).sum(axis=0) if band.size else np.zeros(b - a)
        npx = fin.sum(axis=0) if band.size else np.zeros(b - a)
        prof = np.where(npx > 0, prof, np.nan)
        out[ax] = dict(pos=np.arange(a, b) + 0.5, prof=prof, bkg=lvl * npx, edges=(c - r, c + r))
    return out


def gauss_fit(x, y, peak=None):
    """Gaussian + constant: (A, mu, sigma, c) or None.  Least squares on the finite points.
    peak = (a, b): the Gaussian starts on the maximum between a and b (the ROI), so a
    brighter neighbour elsewhere in the window is not taken."""
    from scipy.optimize import curve_fit
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return None
    k = max(1, len(y) // 10)
    c0 = float(np.median(np.concatenate([y[:k], y[-k:]])))
    inside = (x >= peak[0]) & (x <= peak[1]) if peak is not None else np.ones(len(x), bool)
    i = int(np.flatnonzero(inside)[np.argmax(y[inside])]) if inside.any() else int(np.argmax(y))
    a0 = float(y[i] - c0)
    w = y - c0
    s0 = max(np.sqrt(abs(np.sum(w.clip(0) * (x - x[i]) ** 2) / max(w.clip(0).sum(), 1e-12))), 0.5)
    try:
        p, _ = curve_fit(lambda t, A, m, s, c: A * np.exp(-0.5 * ((t - m) / s) ** 2) + c, x, y,
                         p0=(a0, x[i], s0, c0), maxfev=5000)
    except Exception:                      # noqa: BLE001 - no convergence: no fit drawn
        return None
    p[2] = abs(p[2])
    return tuple(float(v) for v in p)


def gauss_fraction(mu, sigma, a, b):
    """Fraction of a Gaussian's area between a and b."""
    from scipy.special import erf
    if not sigma > 0:
        return np.nan
    return float(0.5 * (erf((b - mu) / (np.sqrt(2) * sigma)) - erf((a - mu) / (np.sqrt(2) * sigma))))


def gauss_sum(x, p):
    """p = [baseline, A1, c1, fwhm1, A2, c2, fwhm2, ...]."""
    x = np.asarray(x, float)
    y = np.full(x.shape, float(p[0]))
    for i in range(1, len(p), 3):
        A, c, w = p[i:i + 3]
        y = y + A * np.exp(-4 * np.log(2) * ((x - c) / w) ** 2)
    return y


def gauss_multi_fit(x, y, e=None, centres=(), fwhms=(), base=None):
    """Least-squares fit of n Gaussians (n = len(centres)) + constant, started from the
    given centres / FWHMs (the guide lines).  Weighted by the error bars e when they are
    all finite and > 0.  Returns (p, perr) as in gauss_sum, or None."""
    from scipy.optimize import curve_fit
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    sig = None
    if e is not None:
        e = np.asarray(e, float)
        ok &= np.isfinite(e)
        if ok.any() and np.all(e[ok] > 0):
            sig = e[ok]
    x, y = x[ok], y[ok]
    n = len(centres)
    if n == 0 or len(x) < 3 * n + 1:
        return None
    b0 = float(np.nanmin(y)) if base is None else float(base)
    p0 = [b0]
    lo, hi = [-np.inf], [np.inf]
    span = float(np.ptp(x)) or 1.0
    for c, w in zip(centres, fwhms):
        a0 = float(np.interp(c, *zip(*sorted(zip(x, y))))) - b0
        p0 += [a0, float(c), max(abs(float(w)), span * 1e-3)]
        lo += [-np.inf, x.min() - span, span * 1e-4]
        hi += [np.inf, x.max() + span, 10 * span]
    try:
        p, cov = curve_fit(lambda t, *q: gauss_sum(t, q), x, y, p0=p0, sigma=sig,
                           absolute_sigma=False, bounds=(lo, hi), maxfev=20000)
    except Exception:                      # noqa: BLE001 - no convergence: no fit
        return None
    perr = np.sqrt(np.clip(np.diag(cov), 0, None)) if np.all(np.isfinite(cov)) else np.full(len(p), np.nan)
    return p, perr
