"""Shared pieces of the detectors and QC tests: the flag table and the time-series tools they all use.

Every detector (:mod:`flovopy.detectors`) and every QC test (:mod:`flovopy.qc`) has the same interface::

    flags = module.detect(store, start, end, seed_ids=None, **params) -> pandas.DataFrame

`store` is a :class:`flovopy.features.store.FeatureStore` (10-s band-RMS features per channel-day). `start` and
`end` (exclusive) bound the flags; a detector that needs history (a 48-h background, a 7-day floor) reads it
from the store itself. `seed_ids` is a list of ids or shell patterns, or None for every channel the detector
applies to. `params` override the module's ``DEFAULTS``.

The flag table has one row per flagged interval:

=========  ==================================================================================================
seed_id    NET.STA.LOC.CHA, or a pattern such as ``MV.*.*.*`` for a network-level flag
start      pandas Timestamp (UTC, naive), inclusive
end        pandas Timestamp, exclusive
flag       short tag: rain, wind, machinery, thunder, dead, flat, railed, clipped, noisy, spike, dropout,
           dc_step, gain_step, ...
detector   module that raised it (``detectors.rain``, ``qc.dead``, ...)
score      the largest detector statistic in the interval (z-score, ratio, count: see each module)
detail     free text
=========  ==================================================================================================

:func:`to_grid` turns the table into a regular per-minute (or any frequency) boolean matrix.
"""
from __future__ import annotations

from fnmatch import fnmatchcase

import numpy as np
import pandas as pd

FLAG_COLUMNS = ["seed_id", "start", "end", "flag", "detector", "score", "detail"]
MAD_K = 1.4826


def empty_flags() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c in ("start", "end") else
                                      float if c == "score" else object) for c in FLAG_COLUMNS})


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(str(x)) if not isinstance(x, pd.Timestamp) else x
    return t.tz_convert(None) if t.tzinfo else t


def bridge_runs(mask: pd.Series, bridge: int = 0, min_len: int = 1) -> pd.Series:
    """Boolean Series with gaps of at most `bridge` samples between True runs filled, then runs shorter than
    `min_len` samples removed (BelhamLahars machinery_detector.runs)."""
    f = np.asarray(mask.fillna(False).to_numpy(), dtype=bool)
    i = np.flatnonzero(f)
    out = np.zeros_like(f)
    if len(i):
        br = np.flatnonzero(np.diff(i) > bridge + 1)
        for a, b in zip(np.r_[i[0], i[br + 1]], np.r_[i[br], i[-1]]):
            if b - a + 1 >= min_len:
                out[a:b + 1] = True
    return pd.Series(out, index=mask.index)


def flags_from_mask(mask: pd.Series, seed_id: str, flag: str, detector: str, score: pd.Series | None = None,
                    step: pd.Timedelta | None = None, bridge: int = 0, min_len: int = 1, detail: str = "") -> pd.DataFrame:
    """Intervals where the boolean, regularly sampled `mask` is True. Each interval runs from its first True
    sample to the last True sample plus one `step` (default: the index spacing). `score` (same index) gives the
    interval's score, its maximum. `bridge` and `min_len` are in samples (see :func:`bridge_runs`)."""
    if mask is None or len(mask) == 0:
        return empty_flags()
    m = mask.astype("boolean").fillna(False).astype(bool)
    if bridge or min_len > 1:
        m = bridge_runs(m, bridge, min_len)
    if step is None:
        step = (mask.index[1] - mask.index[0]) if len(mask) > 1 else pd.Timedelta("1min")
    v = m.to_numpy()
    if not v.any():
        return empty_flags()
    d = np.diff(np.r_[0, v.astype(int), 0])
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    idx = mask.index
    rows = []
    for a, b in zip(starts, stops):
        sc = float(np.nanmax(score.iloc[a:b + 1].to_numpy(dtype=float))) if score is not None and \
            np.isfinite(score.iloc[a:b + 1].to_numpy(dtype=float)).any() else np.nan
        rows.append(dict(seed_id=seed_id, start=idx[a], end=idx[b] + step, flag=flag, detector=detector,
                         score=sc, detail=detail))
    return pd.DataFrame(rows, columns=FLAG_COLUMNS)


def rolling_quantile(x: pd.Series, window: int, q: float, min_periods: int | None = None,
                     center: bool = True) -> pd.Series:
    """Rolling quantile over `window` samples (a background or floor level)."""
    return x.rolling(window, center=center, min_periods=min_periods or max(1, window // 6)).quantile(q)


def hour_cycle(y: pd.Series, where: pd.Series | None = None) -> pd.Series:
    """Median of `y` by UTC hour (over the samples where `where` is True), aligned to y's index."""
    yy = y if where is None else y.where(where)
    med = yy.groupby(yy.index.hour).median()
    return pd.Series(med.reindex(y.index.hour).to_numpy(), index=y.index)


def robust_sigma(y) -> float:
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    return float(MAD_K * np.median(np.abs(y - np.median(y)))) if len(y) else np.nan


def excess_z(x: pd.Series, bg_window: int, bg_q: float = 0.2, cycle: bool = True,
             where: pd.Series | None = None) -> tuple[pd.Series, pd.Series, float]:
    """x = B + D(hour) + e, z = e / (1.4826 MAD e). B is the rolling `bg_q` quantile over `bg_window` samples
    (of the samples where `where` is True, e.g. dry minutes), D the median of x - B by UTC hour.
    Returns (z, e, sigma). (BelhamLahars rain/flow_detector.zscore and band_proxy.)"""
    base = x if where is None else x.where(where)
    B = rolling_quantile(base, bg_window, bg_q)
    y = x - B
    if cycle:
        y = y - hour_cycle(y, where)
    s = robust_sigma(y - np.nanmedian(y))
    return (y - np.nanmedian(y)) / s if s and np.isfinite(s) else y * np.nan, y, s


def running_median(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, center=True, min_periods=max(1, n // 2)).median()


def select_ids(ids, patterns) -> list[str]:
    if patterns is None:
        return sorted(ids)
    if isinstance(patterns, str):
        patterns = [patterns]
    return sorted(i for i in ids if any(fnmatchcase(i, p) for p in patterns))


def to_grid(flags: pd.DataFrame, start, end, freq: str = "1min", by=("seed_id", "flag")) -> pd.DataFrame:
    """Boolean matrix: index = regular times [start, end) at `freq`, one column per unique `by` value
    (a (seed_id, flag) MultiIndex by default). A cell is True when any flag interval overlaps it."""
    start, end = _ts(start), _ts(end)
    idx = pd.date_range(start, end, freq=freq, inclusive="left")
    by = [by] if isinstance(by, str) else list(by)
    keys = list(dict.fromkeys(map(tuple, flags[by].to_numpy()))) if len(flags) else []
    step = pd.Timedelta(freq)
    out = {}
    for k in keys:
        g = flags[(flags[by].apply(tuple, axis=1) == k)]
        col = np.zeros(len(idx), bool)
        for a, b in zip(g.start, g.end):
            col |= (idx + step > a) & (idx < b)
        out[k if len(by) > 1 else k[0]] = col
    df = pd.DataFrame(out, index=idx)
    if len(by) > 1 and len(df.columns):
        df.columns = pd.MultiIndex.from_tuples(df.columns, names=by)
    return df


def daily_summary(flags: pd.DataFrame) -> pd.DataFrame:
    """Minutes flagged per UTC day, seed_id and flag (intervals split at midnight)."""
    rows = []
    for r in flags.itertuples():
        a, b = r.start, r.end
        while a < b:
            d1 = a.normalize() + pd.Timedelta("1D")
            e = min(b, d1)
            rows.append((a.normalize(), r.seed_id, r.flag, (e - a).total_seconds() / 60))
            a = e
    if not rows:
        return pd.DataFrame(columns=["day", "seed_id", "flag", "minutes"])
    d = pd.DataFrame(rows, columns=["day", "seed_id", "flag", "minutes"])
    return d.groupby(["day", "seed_id", "flag"], as_index=False).minutes.sum()
