"""Detect cyclic (banded) seismicity in SAM time series: banded tremor and cyclic swarms.

Banded tremor is a train of tremor or swarm "bands" that repeat every few hours to a day. In RSAM it is a quasi-periodic
modulation of log amplitude. This module finds it in four steps:

1. ``split_transients``: separate short transient events (rockfalls, discrete earthquakes) from the continuous
   (tremor) level of a 1-min SAM series. This is a vectorised, MAD-based version of the idea in
   ``sam_decomposition.despike_and_extract_events``.
2. ``cycle_band``: put a series in the cycle band, log10 amplitude, short running mean minus long running mean.
3. ``periodicity_scan``: slide a multi-day window and measure, from the NaN-aware autocorrelation, the dominant
   period and how periodic the window is (ACF height and prominence at the first strong local maximum).
4. ``stacked_scan`` + ``stack_decision`` (average the stations' ACFs in each window, then threshold by period tier)
   or ``network_periodicity`` (per-station decisions and a vote); ``detect_episodes`` merges periodic windows into
   episodes; ``weighted_composite`` + ``pick_cycles`` pick individual bands (peak time, height, interval).

Helpers: ``mask_flat`` (dead or flat channels), ``remove_clock_cycle`` (clock-locked daily noise) and
``clock_locking`` (are picked cycles locked to time of day?).

First used for the 1995-2004 banded-tremor catalogue of Soufriere Hills, Montserrat (VDAP RSAM).

All functions take pandas Series (or dicts of Series) with a regular DatetimeIndex; ``series_from_sam`` converts a
``flovopy.processing.sam.SAM`` object. Nothing here depends on a particular volcano.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

__all__ = ["series_from_sam", "split_transients", "cycle_band", "remove_clock_cycle", "mask_flat", "nan_acf", "acf_period",
           "periodicity_scan", "stacked_scan", "network_periodicity", "stack_decision", "detect_episodes", "composite", "weighted_composite", "pick_cycles",
           "clock_locking"]


# --------------------------------------------------------------------------------------------- input
def series_from_sam(sam, metric="mean"):
    """SAM object -> {seed_id: Series} on a DatetimeIndex (UTC, naive)."""
    out = {}
    for sid, df in sam.dataframes.items():
        if df is None or len(df) == 0 or metric not in df:
            continue
        t = pd.to_datetime(pd.to_numeric(df["time"], errors="coerce"), unit="s")
        s = pd.Series(pd.to_numeric(df[metric], errors="coerce").to_numpy(float), index=t).sort_index()
        out[sid] = s[~s.index.duplicated()]
    return out


# ---------------------------------------------------------------------------------- 1. transients
def split_transients(x, window=19, z=4.0, max_len=3, floor=0.02):
    """Split a 1-min SAM array into continuous level and short transients.

    A sample is a transient when it is more than ``z`` robust standard deviations (1.4826 x MAD, at least
    ``floor`` x the median) above a centred running median of ``window`` samples, in a run of at most ``max_len``
    samples. Longer excursions are left in the continuous level: they are tremor, not events.

    Returns (level, excess, is_event): level has transients replaced by the running median; excess is the
    amplitude above the median at transients (0 elsewhere).
    """
    x = np.asarray(x, float)
    s = pd.Series(x)
    med = s.rolling(window, center=True, min_periods=window // 2).median().to_numpy()
    mad = pd.Series(np.abs(x - med)).rolling(window, center=True, min_periods=window // 2).median().to_numpy()
    thr = med + z * 1.4826 * np.maximum(mad, floor * np.abs(med))
    hi = np.isfinite(x) & np.isfinite(thr) & (x > thr)
    d = np.diff(np.r_[0, hi.astype(np.int8), 0])
    on, off = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = (off - on) <= max_len
    ev = np.zeros(len(x), bool)
    if keep.any():
        # mark kept runs with a cumulative-sum trick
        mark = np.zeros(len(x) + 1, np.int32)
        np.add.at(mark, on[keep], 1)
        np.add.at(mark, off[keep], -1)
        ev = np.cumsum(mark[:-1]) > 0
    level = np.where(ev, med, x)
    excess = np.where(ev, x - med, 0.0)
    return level, excess, ev


# ---------------------------------------------------------------------------------- 2. cycle band
def _runmean(s, n):
    return s.rolling(n, center=True, min_periods=max(1, n // 3)).mean()


def cycle_band(s, short="1h", long="48h", log=True):
    """Series -> cycle band: (log10) amplitude, running mean over ``short`` minus running mean over ``long``."""
    s = s.astype(float)
    if log:
        s = np.log10(s.where(s > 0))
    dt = s.index[1] - s.index[0]
    ns = max(1, int(pd.Timedelta(short) / dt))
    nl = max(ns + 1, int(pd.Timedelta(long) / dt))
    return _runmean(s, ns) - _runmean(s, nl)


def mask_flat(s, window="6h", min_std=0.01, floor=None):
    """Mask stretches where a SAM series is flat (dead or saturated channel).

    A sample is flat if the running standard deviation of log10(s) over ``window`` is below ``min_std`` (a live
    channel fluctuates by several per cent minute to minute), or if its running median over ``window`` is
    <= ``floor`` (a dead channel left at the RSAM floor of 1-2 counts). Returns s with flat samples NaN.
    """
    s = s.astype(float)
    lg = np.log10(s.where(s > 0))
    dt = s.index[1] - s.index[0]
    n = max(3, int(pd.Timedelta(window) / dt))
    sd = lg.rolling(n, center=True, min_periods=n // 2).std()
    flat = sd < min_std
    # extend each flat stretch by half a window on both sides (the rolling window blurs its edges)
    flat = flat.rolling(n, center=True, min_periods=1).max().astype(bool)
    if floor is not None:  # sitting at the digitiser floor for the whole window: dead channel
        med = s.rolling(n, center=True, min_periods=n // 2).median()
        flat |= (med <= floor).rolling(n, center=True, min_periods=1).max().astype(bool)
    return s.where(~flat)


def remove_clock_cycle(x, span_days=15, min_days=5):
    """Subtract the clock-locked daily profile from a regular Series (e.g. a cycle-band series).

    For each time of day, the running median over ``span_days`` days (centred, at least ``min_days`` values) is the
    local daily profile; it is removed. Cultural, thermal and wind noise repeat at the same clock time every day and
    are removed; volcanic cycles whose period is not exactly 24 h (or 12, 8 h) drift through the clock and survive,
    attenuated by roughly 1/sqrt(span_days). A volcanic cycle locked to 24 h would be removed too.
    """
    dt = x.index[1] - x.index[0]
    nb = int(pd.Timedelta("1D") / dt)
    t0 = x.index[0].normalize()
    full = x.reindex(pd.date_range(t0, x.index[-1].normalize() + pd.Timedelta("1D") - dt, freq=dt))
    M = pd.DataFrame(full.to_numpy(float).reshape(-1, nb))
    prof = M.rolling(span_days, center=True, min_periods=min_days).median()
    prof = prof - prof.mean(axis=1).to_numpy()[:, None]  # keep each day's mean level
    out = pd.Series((M - prof.fillna(0.0)).to_numpy().ravel(), index=full.index)
    return out.reindex(x.index)


# ------------------------------------------------------------------------------- 3. periodicity
def nan_acf(x, maxlag, minn=10):
    """Autocorrelation of x (NaN = missing) for lags 0..maxlag, Pearson over overlapping valid pairs (via FFT)."""
    x = np.asarray(x, float)
    m = np.isfinite(x).astype(float)
    v = np.where(m > 0, x, 0.0)
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))

    F = {k: np.fft.rfft(a, nfft) for k, a in (("m", m), ("v", v), ("v2", v * v))}

    def c(a, b):
        return np.fft.irfft(F[a] * np.conj(F[b]), nfft)[:maxlag + 1]

    N = np.round(c("m", "m"))
    sx, sy = c("v", "m"), c("m", "v")          # sum of x(t+k) and x(t) over valid pairs
    sxx, syy = c("v2", "m"), c("m", "v2")
    sxy = c("v", "v")
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / N
        r = cov / np.sqrt((sxx - sx ** 2 / N) * (syy - sy ** 2 / N))
    r[N < minn] = np.nan
    return r


def acf_period(r, lags, pmin, pmax, rel=0.8):
    """Dominant period from an ACF: the first local maximum with lag in [pmin, pmax] whose height is at least
    ``rel`` x the highest local maximum there.

    Returns (period, acf_at_period, prominence) where prominence = acf(P) - min(acf over 0..P), or NaNs.
    """
    ok = (lags >= pmin) & (lags <= pmax)
    if ok.sum() < 3 or not np.isfinite(r[ok]).any():
        return np.nan, np.nan, np.nan
    rr = np.where(np.isfinite(r), r, -np.inf)
    i = np.flatnonzero(ok)
    loc = i[(rr[i] >= rr[np.clip(i - 1, 0, None)]) & (rr[i] >= rr[np.clip(i + 1, None, len(r) - 1)])
            & (rr[i] > rr[np.clip(i - 2, 0, None)]) & (rr[i] > rr[np.clip(i + 2, None, len(r) - 1)])]
    if len(loc) == 0:
        return np.nan, np.nan, np.nan
    # first local maximum reaching ``rel`` x the highest one: avoids locking onto harmonics (2P, 3P) of a clean cycle
    top = rr[loc].max()
    k = loc[np.flatnonzero(rr[loc] >= (rel * top if top > 0 else top))[0]]
    trough = np.nanmin(r[:k + 1])
    # parabolic refinement of the peak lag
    if 0 < k < len(r) - 1 and np.isfinite(r[k - 1:k + 2]).all():
        a, b, c = r[k - 1], r[k], r[k + 1]
        den = a - 2 * b + c
        frac = 0.5 * (a - c) / den if den != 0 else 0.0
    else:
        frac = 0.0
    step = lags[1] - lags[0]
    return lags[k] + frac * step, r[k], r[k] - trough


def periodicity_scan(x, window="4D", step="6h", pmin="2.5h", pmax="30h", min_frac=0.6):
    """Sliding-window periodicity of a cycle-band Series.

    For each window (centred on its time label): fraction of valid samples, dominant period (h), ACF at that period
    and its prominence. Period search is limited to [pmin, min(pmax, window/2.5)] so at least ~2.5 cycles fit.
    """
    dt = x.index[1] - x.index[0]
    W, S = int(pd.Timedelta(window) / dt), int(pd.Timedelta(step) / dt)
    lo = pd.Timedelta(pmin) / dt
    hi = min(pd.Timedelta(pmax) / dt, W / 2.5)
    maxlag = int(np.ceil(hi)) + 2
    lags = np.arange(maxlag + 1)
    v = x.to_numpy(float)
    rows = []
    for i0 in range(0, len(v) - W + 1, S):
        seg = v[i0:i0 + W]
        frac = np.isfinite(seg).mean()
        row = dict(time=x.index[i0 + W // 2], frac=frac, period_h=np.nan, acf=np.nan, prom=np.nan)
        if frac >= min_frac and np.nanstd(seg) > 0:
            r = nan_acf(seg - np.nanmean(seg), maxlag, minn=int(0.3 * W))
            p, a, pr = acf_period(r, lags, lo, hi)
            row.update(period_h=p * dt / pd.Timedelta("1h"), acf=a, prom=pr)
        rows.append(row)
    return pd.DataFrame(rows).set_index("time")


def stacked_scan(bands, window="4D", step="6h", pmin="2.5h", pmax="30h", min_frac=0.6, min_sta=2, local_tol=0.15,
                 stack="mean", top_frac=0.5):
    """Network periodicity from the stacked (mean) autocorrelation of several cycle-band series.

    ``bands`` is {sid: Series} on a common regular index. In each window, the ACF of every series with at least
    ``min_frac`` valid samples is computed and the ACFs are averaged; the dominant period, ACF and prominence are
    taken from the stack (as in ``acf_period``). Stacking averages out station noise that is incoherent between
    sites, so weak but network-wide banding stands out. With ``stack="top"`` each lag is averaged over the upper
    ``top_frac`` of the stations (at least ``min_sta``): banding seen only near the vent is not diluted by distant
    sites, at the cost of a higher noise floor (compensate with stricter thresholds / ``n_agree``).
    Also returned: n_sta (series stacked) and n_agree (series whose own ACF has a local maximum within ``local_tol``
    of the stacked period).
    """
    B = pd.concat(bands, axis=1).sort_index()
    dt = B.index[1] - B.index[0]
    W, S = int(pd.Timedelta(window) / dt), int(pd.Timedelta(step) / dt)
    lo = pd.Timedelta(pmin) / dt
    hi = min(pd.Timedelta(pmax) / dt, W / 2.5)
    maxlag = int(np.ceil(hi)) + 2
    lags = np.arange(maxlag + 1)
    V = B.to_numpy(float)
    rows = []
    for i0 in range(0, len(V) - W + 1, S):
        seg = V[i0:i0 + W]
        acfs = []
        for j in range(seg.shape[1]):
            x = seg[:, j]
            if np.isfinite(x).mean() < min_frac or not np.nanstd(x) > 0:
                continue
            acfs.append(nan_acf(x - np.nanmean(x), maxlag, minn=int(0.3 * W)))
        row = dict(time=B.index[i0 + W // 2], n_sta=len(acfs), period_h=np.nan, acf=np.nan, prom=np.nan, n_agree=0)
        if len(acfs) >= min_sta:
            A = np.vstack(acfs)
            if stack == "top":
                k_top = max(min_sta, int(np.ceil(top_frac * len(acfs))))
                As = -np.sort(-np.where(np.isfinite(A), A, -np.inf), axis=0)[:k_top]
                r = np.where(np.isfinite(As), As, np.nan).mean(axis=0)
            else:
                with np.errstate(all="ignore"):
                    r = np.nanmean(A, axis=0)
            p, a, pr = acf_period(r, lags, lo, hi)
            row.update(period_h=p * dt / pd.Timedelta("1h"), acf=a, prom=pr)
            if np.isfinite(p):
                w = max(1, int(round(local_tol * p)))
                k = int(round(p))
                lo_k, hi_k = max(1, k - w), min(maxlag - 1, k + w)
                # a station agrees if its ACF peaks (local max) inside the tolerance band and is positive there
                inner = A[:, lo_k:hi_k + 1]
                ismax = (inner >= A[:, lo_k - 1:hi_k]) & (inner >= A[:, lo_k + 1:hi_k + 2]) & (inner > 0)
                row["n_agree"] = int(ismax.any(axis=1).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("time")


# ------------------------------------------------------------------------------------ 4. network
def network_periodicity(scans, acf_min=0.3, prom_min=0.45, min_sta=2, frac_sta=0.5, ptol=0.25):
    """Combine per-station scans {sid: DataFrame} into one network decision per window.

    A station is periodic in a window if acf >= acf_min and prom >= prom_min. The window is periodic if at least
    ``min_sta`` stations and at least ``frac_sta`` of the stations with data are periodic, with periods within
    ``ptol`` (fraction) of their median. Returns columns: n_data, n_periodic, period_h (median of periodic stations),
    acf_med, prom_med, periodic (bool).
    """
    A = pd.concat({k: v["acf"] for k, v in scans.items()}, axis=1)
    PR = pd.concat({k: v["prom"] for k, v in scans.items()}, axis=1)
    P = pd.concat({k: v["period_h"] for k, v in scans.items()}, axis=1)
    has = A.notna()
    per = (A >= acf_min) & (PR >= prom_min)
    pmed = P.where(per).median(axis=1)
    consistent = per & ((P - pmed.to_numpy()[:, None]).abs() <= ptol * pmed.to_numpy()[:, None])
    out = pd.DataFrame({
        "n_data": has.sum(axis=1), "n_periodic": consistent.sum(axis=1),
        "period_h": P.where(consistent).median(axis=1),
        "acf_med": A.where(consistent).median(axis=1), "prom_med": PR.where(consistent).median(axis=1),
    })
    out["periodic"] = (out.n_periodic >= min_sta) & (out.n_periodic >= frac_sta * out.n_data)
    return out


def stack_decision(sc, tiers=((20.0, 0.2, 0.3, 2), (30.0, 0.35, 0.6, 3))):
    """Periodic/not for each window of a ``stacked_scan`` result.

    ``tiers`` are (max period h, min stacked ACF, min prominence, min agreeing stations), applied to the first tier
    whose max period is >= the window's period: long periods are held to a stricter standard because a multi-day
    window holds few of their cycles. Returns sc with a boolean column ``periodic``.
    """
    out = sc.copy()
    ok = np.zeros(len(sc), bool)
    lo = 0.0
    for pmax, a, pr, n in tiers:
        sel = (sc.period_h > lo) & (sc.period_h <= pmax)
        ok |= (sel & (sc.acf >= a) & (sc.prom >= pr) & (sc.n_agree >= n)).to_numpy()
        lo = pmax
    out["periodic"] = ok
    return out


def detect_episodes(net, max_gap="24h", min_windows=2):
    """Merge periodic windows (network_periodicity output) into episodes.

    Windows closer than ``max_gap`` are joined; an episode needs ``min_windows`` periodic windows. Returns a
    DataFrame with start, end (centres of the first/last periodic window), n_windows, period_h (median),
    period_min/max, acf_med.
    """
    p = net[net.periodic]
    if p.empty:
        return pd.DataFrame(columns=["start", "end", "n_windows", "period_h", "period_min", "period_max", "acf_med"])
    grp = (p.index.to_series().diff() > pd.Timedelta(max_gap)).cumsum()
    rows = []
    for _, g in p.groupby(grp.to_numpy()):
        if len(g) < min_windows:
            continue
        rows.append(dict(start=g.index[0], end=g.index[-1], n_windows=len(g),
                         period_h=g.period_h.median(), period_min=g.period_h.min(), period_max=g.period_h.max(),
                         acf_med=g.acf_med.median()))
    return pd.DataFrame(rows)


def composite(bands, t0=None, t1=None, min_sta=1):
    """Network composite of cycle-band series {sid: Series}: mean of per-station z-scores over [t0, t1]."""
    Z = {}
    for k, s in bands.items():
        s = s.loc[t0:t1]
        if s.notna().sum() < 10 or not np.nanstd(s) > 0:
            continue
        Z[k] = (s - s.mean()) / s.std()
    if not Z:
        return pd.Series(dtype=float)
    Z = pd.concat(Z, axis=1)
    c = Z.mean(axis=1)
    return c.where(Z.notna().sum(axis=1) >= min_sta)


def weighted_composite(bands, t0, t1, period_h, min_w=0.05):
    """Composite cycle band over [t0, t1], each station's z-score weighted by its own ACF at ``period_h``.

    Stations that do not show the cycle (ACF <= ``min_w``) get no weight, so distant or noisy sites do not dilute
    bands seen only near the vent. Returns (composite Series, {sid: weight}).
    """
    w, Z = {}, {}
    for k, s in bands.items():
        s = s.loc[t0:t1]
        if s.notna().sum() < 20 or not np.nanstd(s) > 0:
            continue
        dt = s.index[1] - s.index[0]
        lag = int(round(period_h * pd.Timedelta("1h") / dt))
        if lag >= len(s) // 2:
            continue
        r = nan_acf((s - s.mean()).to_numpy(float), lag + 1, minn=max(10, len(s) // 5))
        a = r[lag] if np.isfinite(r[lag]) else np.nan
        if np.isfinite(a) and a > min_w:
            w[k] = float(a)
            Z[k] = (s - s.mean()) / s.std()
    if not Z:
        return pd.Series(dtype=float), w
    Z = pd.concat(Z, axis=1)
    wv = pd.Series(w)[Z.columns]
    num = (Z * wv).sum(axis=1, min_count=1)
    den = Z.notna().mul(wv).sum(axis=1)
    return (num / den).where(den > 0), w


def pick_cycles(c, period_h, prominence=0.6, min_sep=0.6):
    """Pick band peaks in a composite cycle-band series.

    ``period_h`` is a scalar or a Series (local period, interpolated to c's index). Peaks must be at least
    ``min_sep`` x the local period apart and have prominence >= ``prominence`` (in z units).
    Returns DataFrame: time, height, prominence, interval_h (to previous peak).
    """
    dt = c.index[1] - c.index[0]
    v = c.interpolate(limit=int(pd.Timedelta("2h") / dt), limit_area="inside").to_numpy(float)
    if np.ndim(period_h) == 0:
        pmin = float(period_h)
    else:
        pmin = float(np.nanmin(period_h))
    dist = max(1, int(min_sep * pmin * pd.Timedelta("1h") / dt))
    v2 = np.where(np.isfinite(v), v, -np.inf)
    pk, pr = find_peaks(v2, distance=dist, prominence=prominence)
    out = pd.DataFrame({"time": c.index[pk], "height": v[pk], "prominence": pr["prominences"]})
    out = out[np.isfinite(out.height)]
    out["interval_h"] = out.time.diff().dt.total_seconds() / 3600
    return out.reset_index(drop=True)


def clock_locking(times, period_h=24.0):
    """Mean resultant length (0..1) of event times taken modulo ``period_h``.

    Values near 1 for picks with a ~24 h (or ~12 h) period mean the cycle is locked to clock time: suspect
    cultural or thermal noise, not volcanic banding.
    """
    t = pd.DatetimeIndex(times)
    if len(t) < 3:
        return np.nan
    ph = 2 * np.pi * ((t - t.normalize()) / pd.Timedelta(hours=period_h) % 1)
    return float(np.abs(np.exp(1j * np.asarray(ph, float)).mean()))
