"""Noisy channels: a day whose typical noise level is far above the channel's own normal level.

BelhamLahars ``availability.noisy_days`` (2026-12-24): the day's median 1-5 Hz band RMS is at least 10 times
the channel's April-June 2018 median (MTB3 HHZ from August 2018 was 100-700 times). The 1-sps channels cannot
see this, so the test is on the band-RMS features.

The baseline is either a fixed reference period (``baseline=("2018-04-01", "2018-07-01")``) or, by default, the
median of the channel's daily medians over the ``baseline_days`` before each day (at least ``min_days`` of
them). Days with less than ``min_hours`` of non-flat data are skipped. A whole day is flagged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flovopy.detectors.base import empty_flags, flags_from_mask

DETECTOR = "qc.noisy"
DEFAULTS = dict(band=(1.0, 5.0), factor=10.0, baseline=None, baseline_days=60, min_days=7, min_hours=1.0)


def daily_levels(store, seed_id, start, end, band=(1.0, 5.0), min_hours=1.0) -> pd.Series:
    """log10 of the daily median band RMS (NaN for days with less than `min_hours` of data)."""
    x = store.band_level(seed_id, start, end, *band)
    if x is None:
        return pd.Series(dtype=float)
    n = x.resample("1D").count()
    d = x.resample("1D").median()
    return d.where(n >= min_hours * 360)


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    p = {**DEFAULTS, **params}
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end)
    out = []
    for sid in store.select(seed_ids):
        if p["baseline"] is not None:
            b0, b1 = (pd.Timestamp(t) for t in p["baseline"])
            base = daily_levels(store, sid, b0, b1, p["band"], p["min_hours"]).median()
            d = daily_levels(store, sid, start, end, p["band"], p["min_hours"])
            ref = pd.Series(base, index=d.index)
        else:
            h0 = start - pd.Timedelta(days=p["baseline_days"])
            dd = daily_levels(store, sid, h0, end, p["band"], p["min_hours"])
            if dd.empty:
                continue
            ref = dd.shift(1).rolling(p["baseline_days"], min_periods=p["min_days"]).median()
            if ref[start:].isna().all():                     # not enough history: use the period itself
                ref = pd.Series(dd[start:].median(), index=dd.index)
            d, ref = dd[start:], ref[start:]
        if d.empty:
            continue
        ratio = 10 ** (d - ref)
        out.append(flags_from_mask(ratio >= p["factor"], sid, "noisy", DETECTOR, score=ratio,
                                   step=pd.Timedelta("1D"),
                                   detail=f"daily median {p['band'][0]:g}-{p['band'][1]:g} Hz RMS / baseline"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()
