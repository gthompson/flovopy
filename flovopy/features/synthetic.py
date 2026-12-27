"""Synthetic feature stores for tests and examples, so detectors can be exercised without waveform archives.

    from flovopy.features.synthetic import synthetic_day
    feats = synthetic_day("XX.STA.00.HHZ", "2020-01-01", fs=100.0, level=lambda f, t: 1.0 + 0 * t)

`level(fc, t)` returns log10 band RMS for band-centre frequency fc (Hz) at block times t (s after midnight, one
array); `std`, `mean` and other block statistics default to values consistent with a quiet live channel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flovopy.features.bandrms import DayFeatures, DT, log_bands, named_bands


def synthetic_day(seed_id: str, day, fs: float = 100.0, level=None, std=None, mean=None, absmax=None,
                  n_at_max=None, const_run=None, n_spikes=None, cov=None, flat=None, peak=None,
                  seed: int = 0, noise: float = 0.25) -> DayFeatures:
    """One channel-day of features. Each statistic may be a scalar, an array (8640,) or a callable of t (s)."""
    rng = np.random.default_rng(seed)
    nbins = int(86400 / DT)
    t = np.arange(nbins) * DT
    lb = log_bands(fs)
    fc = np.sqrt(lb[:, 0] * lb[:, 1])
    if level is None:
        level = lambda f, tt: np.ones_like(tt)                    # noqa: E731
    spec = np.vstack([np.asarray(level(f, t), float) + noise * rng.standard_normal(nbins) for f in fc])

    def arr(v, default, dtype=np.float32):
        if v is None:
            v = default
        if callable(v):
            v = v(t)
        return np.broadcast_to(np.asarray(v, dtype), (nbins,)).copy()

    lin = 10 ** spec
    bb = np.sqrt((lin ** 2).sum(0))
    nb = named_bands(fs)
    rms = np.vstack([np.sqrt((lin[(fc >= a) & (fc < b)] ** 2).sum(0)) for a, b in nb]).astype(np.float32)
    stats = dict(mean=arr(mean, 0.0), std=arr(std, bb), absmax=arr(absmax, 4 * bb),
                 n_at_max=arr(n_at_max, 1, np.int32), const_run=arr(const_run, 1, np.int32),
                 n_spikes=arr(n_spikes, 0, np.int16))
    day0 = pd.Timestamp(day).normalize()
    return DayFeatures(seed_id=seed_id, t0=day0.timestamp(), dt=DT, fs=fs, lbands=lb, spec=spec.astype(np.float16),
                       bands=nb, rms=rms, cov=arr(cov, 1.0), flat=arr(flat, False, bool),
                       peak=arr(peak, 3 * stats["std"]), stats=stats)


def synthetic_store(root, seed_ids, days, fs: float = 100.0, **kw):
    """A FeatureStore at `root` with `seed_ids` x `days`. Keyword values are as in :func:`synthetic_day`, or
    callables with the seed id and day first: level(seed_id, day, fc, t), std(seed_id, day, t), ..."""
    from flovopy.features.store import FeatureStore
    store = FeatureStore(root)
    for i, sid in enumerate(seed_ids):
        for j, d in enumerate(pd.to_datetime(list(days))):
            args = {}
            for k, v in kw.items():
                n = getattr(getattr(v, "__code__", None), "co_argcount", 0) if callable(v) else 0
                args[k] = (lambda vv, s_, d_: (lambda *a: vv(s_, d_, *a)))(v, sid, d) if n >= 3 else v
            store.save(synthetic_day(sid, d, fs=fs, seed=97 * i + j, **args))
    return store
