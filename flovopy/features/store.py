"""A directory of channel-day feature files, and multi-day access to them.

Layout (the same as BelhamLahars ``bandrms``, so that archive can be read directly)::

    <root>/<NET.STA.LOC.CHA>/<YYYY>.<JJJ>.npz

    store = FeatureStore("/raid/data/Montserrat/BelhamLahars/bandrms")
    x = store.band_level("MV.MTB3.10.HDF", "2018-11-01", "2018-11-08", 80, 112)   # 10-s log10 RMS
    std = store.series("MV.MTB3.00.HHZ", "2018-11-01", "2018-11-08", "std")
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from flovopy.detectors.base import select_ids, _ts
from flovopy.features.bandrms import DayFeatures, STAT_FIELDS


class FeatureStore:
    def __init__(self, root):
        self.root = Path(root)
        self._load = lru_cache(maxsize=256)(self._load_uncached)

    # ------------------------------------------------------------------ files
    def path(self, seed_id: str, day) -> Path:
        t = _day(day)
        return self.root / seed_id / f"{t.year}.{t.dayofyear:03d}.npz"

    def ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and p.name.count(".") == 3)

    def select(self, patterns=None) -> list[str]:
        return select_ids(self.ids(), patterns)

    def days(self, seed_id: str) -> list[pd.Timestamp]:
        out = []
        for p in sorted((self.root / seed_id).glob("*.npz")):
            y, j = p.stem.split(".")[:2]
            out.append(pd.Timestamp(f"{y}-01-01") + pd.Timedelta(days=int(j) - 1))
        return out

    def _load_uncached(self, seed_id: str, key: str):
        p = self.root / seed_id / f"{key}.npz"
        return DayFeatures.load(p, seed_id) if p.exists() else None

    def load(self, seed_id: str, day) -> DayFeatures | None:
        t = _day(day)
        return self._load(seed_id, f"{t.year}.{t.dayofyear:03d}")

    def save(self, feats: DayFeatures) -> Path:
        p = self.path(feats.seed_id, pd.Timestamp(feats.t0, unit="s"))
        feats.save(p)
        return p

    def sampling_rate(self, seed_id: str) -> float:
        for d in self.days(seed_id)[:1]:
            return self.load(seed_id, d).fs
        return np.nan

    def dead_days(self, seed_id: str, start, end, spread: float = 1.5, band=None) -> list[pd.Timestamp]:
        """Days whose 10-s levels in `band` (default: 25 Hz .. 0.45 fs, BelhamLahars' lahar CF band; the top
        two log bands for lower rates) hardly vary: p95/p5 < `spread` (BelhamLahars detect.day_qc), or that
        have fewer than 100 non-flat blocks. A dead or disconnected sensor records a steady electronic floor."""
        fs = self.sampling_rate(seed_id)
        if band is None:
            band = (25.0, 0.45 * fs) if 0.45 * fs > 37.5 else (0.45 * fs / 2.25, 0.45 * fs)
        x = self.band_level(seed_id, start, end, *band)
        if x is None:
            return []
        ok = _day_spread_ok(x, spread)
        bad = ~ok.groupby(ok.index.normalize()).any()
        have = x.groupby(x.index.normalize()).count() > 0
        return list(bad[bad & have.reindex(bad.index, fill_value=False)].index)

    def mask_days(self, x: pd.Series, days) -> pd.Series:
        """`x` with the samples of the given days set to NaN."""
        if not len(days):
            return x
        return x.where(~x.index.normalize().isin(pd.DatetimeIndex(days)))

    # ------------------------------------------------------------------ series
    def _frames(self, seed_id, start, end):
        start, end = _ts(start), _ts(end)
        d = _day(start)
        while d < end:
            f = self.load(seed_id, d)
            if f is not None:
                yield f
            d += pd.Timedelta("1D")

    def series(self, seed_id: str, start, end, field: str, mask_flat: bool = False) -> pd.Series | None:
        """One per-block quantity on the 10-s grid [start, end): cov, flat, peak, a stat (mean, std, absmax,
        n_at_max, const_run, n_spikes), ``spec:<k>`` (log band k) or ``rms:<k>`` (named band k).
        Days without a file are NaN. None if the channel has no file in the interval."""
        start, end = _ts(start), _ts(end)
        parts = []
        for f in self._frames(seed_id, start, end):
            if field in ("cov", "flat", "peak"):
                v = getattr(f, field).astype(float)
            elif field in STAT_FIELDS:
                v = np.asarray(f.stats[field], float)
            elif field.startswith("spec:"):
                v = f.spec[int(field[5:])].astype(float)
            elif field.startswith("rms:"):
                v = f.rms[int(field[4:])].astype(float)
            else:
                raise KeyError(field)
            if mask_flat:
                v = np.where(f.flat, np.nan, v)
            parts.append(pd.Series(v, index=f.times()))
        if not parts:
            return None
        s = pd.concat(parts)
        s = s[~s.index.duplicated()]
        dt = pd.Timedelta(seconds=float(self._dt(seed_id, start, end)))
        idx = pd.date_range(start, end, freq=dt, inclusive="left")
        return s.reindex(idx)

    def _dt(self, seed_id, start, end):
        for f in self._frames(seed_id, start, end):
            return f.dt
        return 10.0

    def bands_for(self, seed_id: str, fmin: float, fmax: float, start=None) -> list[int]:
        """Indices of the log bands whose centre lies in [fmin, fmax]."""
        days = self.days(seed_id)
        if not days:
            return []
        f = self.load(seed_id, _day(start) if start is not None and self.path(seed_id, start).exists() else days[0])
        c = np.sqrt(f.lbands[:, 0] * f.lbands[:, 1])
        return [int(k) for k in np.flatnonzero((c >= fmin) & (c <= fmax))]

    def band_level(self, seed_id: str, start, end, fmin: float, fmax: float, mask_flat: bool = True,
                   resample: str | None = None) -> pd.Series | None:
        """log10 RMS in [fmin, fmax] on the 10-s grid, by summing the power of the log bands whose centre lies
        in the range (BelhamLahars: 0.5 log10 sum 10**(2 spec)). With `resample` (e.g. '1min', '1h'), the
        median of the 10-s values in each interval. None if the channel has no band in the range."""
        start, end = _ts(start), _ts(end)
        parts = []
        for f in self._frames(seed_id, start, end):
            c = np.sqrt(f.lbands[:, 0] * f.lbands[:, 1])
            k = (c >= fmin) & (c <= fmax)
            if not k.any():
                continue
            v = 0.5 * np.log10((10 ** (2 * f.spec[k].astype(np.float64))).sum(0))
            if mask_flat:
                v = np.where(f.flat, np.nan, v)
            parts.append(pd.Series(v, index=f.times()))
        if not parts:
            return None
        s = pd.concat(parts)
        s = s[~s.index.duplicated()]
        idx = pd.date_range(start, end, freq=pd.Timedelta(seconds=self._dt(seed_id, start, end)), inclusive="left")
        s = s.reindex(idx)
        if resample:
            s = s.resample(resample).median()
        return s


def _day_spread_ok(x10: pd.Series, spread: float, min_count: int = 100) -> pd.Series:
    """Per 10-s sample: True where its day's 10-s levels vary by at least `spread` (p95/p5, linear) and the day
    has at least `min_count` values."""
    d = x10.groupby(x10.index.normalize())
    sp = 10 ** (d.transform(lambda v: v.quantile(.95)) - d.transform(lambda v: v.quantile(.05)))
    return (sp >= spread) & (d.transform("count") >= min_count)


def _day(t) -> pd.Timestamp:
    if hasattr(t, "timestamp") and not isinstance(t, pd.Timestamp) and hasattr(t, "julday"):
        t = pd.Timestamp(t.timestamp, unit="s")
    return _ts(t).normalize()
