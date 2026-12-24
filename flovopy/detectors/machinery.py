"""Machinery (e.g. sand mining in a river bed): long bursts of 10-30 Hz noise far above the quiet floor.

Ported from BelhamLahars ``rain/machinery_detector.py`` (2026-12-24). At MTB4, near the mouth of the Belham
valley, daytime bursts of 10-30 Hz noise 10-1000 times above the quiet floor start near 08:00 and 13:00 local
time on working days. MTB1, at the top of the valley, stays quiet, and MBGH on the MVO network tracks the
bursts, so the source is real. At MTB3 the same rule also flags bursts at all hours (not mining-specific);
Belham kept MTB4 only.

Per seismic channel, on 1-min medians of the 10-s log10 RMS in ``band``:

    F = rolling 7-day 10th percentile (the quiet floor);  e = 10-min running median of (x - F)
    machinery when  e >= ``e_on`` (1.0 = 10x)
               and  e - e_ref >= ``local`` (5x louder, relative to its floor, than at a ``reference`` station,
                    when one is given and has data)
               and  not wet (``wet``: a boolean minute Series, e.g. from :mod:`flovopy.detectors.rain`; with
                    ``use_rain=True`` the rain detector's network flag, widened by +-30 min, is used)
    runs shorter than ``min_run`` minutes are dropped, and gaps under ``bridge`` minutes are bridged.

Days whose 10-s levels hardly vary (p95/p5 < 1.5 in linear units) are dead and skipped.
:func:`daily_summary` reports machine minutes and first/last times per local day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flovopy.detectors.base import empty_flags, flags_from_mask, bridge_runs, rolling_quantile, running_median

DETECTOR = "detectors.machinery"
DEFAULTS = dict(channels=("*.*.*.?HZ",), band=(10.0, 30.0), floor_days=7, floor_q=0.1, smooth=10, e_on=1.0,
                local=0.7, reference=None, wet=None, use_rain=False, min_run=20, bridge=10, dead_spread=1.5)


def excess(store, sid, start, end, **params) -> pd.Series | None:
    """e(t) for one channel, per minute, with the history the floor needs."""
    p = {**DEFAULTS, **params}
    half = pd.Timedelta(days=p["floor_days"] / 2)
    a, b = pd.Timestamp(start) - half, pd.Timestamp(end) + half
    x10 = store.band_level(sid, a, b, *p["band"])
    if x10 is None:
        return None
    from flovopy.features.store import _day_spread_ok
    x10 = x10.where(_day_spread_ok(x10, p["dead_spread"]))
    x = x10.resample("1min").median()
    F = rolling_quantile(x, int(p["floor_days"] * 1440), p["floor_q"], min_periods=1440)
    e = running_median(x - F, p["smooth"])
    return e[pd.Timestamp(start):pd.Timestamp(end) - pd.Timedelta("1ns")]


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    p = {**DEFAULTS, **params}
    wet = p["wet"]
    if wet is None and p["use_rain"]:
        from flovopy.detectors import rain
        Z = rain.zscores(store, start, end)
        if len(Z.columns):
            w = Z.median(axis=1) > rain.DEFAULTS["z_on"]
            wet = w.rolling(61, center=True, min_periods=1).max().astype(bool)
    out = []
    refs = p["reference"] or {}
    for sid in store.select(seed_ids if seed_ids is not None else list(p["channels"])):
        e = excess(store, sid, start, end, **p)
        if e is None or e.notna().sum() == 0:
            continue
        on = e >= p["e_on"]
        ref = refs.get(sid) if isinstance(refs, dict) else refs
        if ref:
            er = excess(store, ref, start, end, **p)
            if er is not None:
                er = er.reindex(e.index)
                on &= (e - er >= p["local"]) | er.isna()
        if wet is not None:
            on &= ~wet.reindex(e.index).fillna(False).astype(bool)
        on = bridge_runs(on, p["bridge"], p["min_run"])
        out.append(flags_from_mask(on, sid, "machinery", DETECTOR, score=e, step=pd.Timedelta("1min"),
                                   detail=f"{p['band'][0]:g}-{p['band'][1]:g} Hz log10 excess over the "
                                          f"{p['floor_days']}-day floor"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()


def daily_summary(flags: pd.DataFrame, utc_offset_hours: float = -4.0) -> pd.DataFrame:
    """Per local day and channel: machine minutes, first start and last end (local time, HH:MM), weekday.
    Montserrat is UTC-4 all year."""
    f = flags[flags.flag == "machinery"]
    rows = []
    off = pd.Timedelta(hours=utc_offset_hours)
    g_all = f.assign(t_on=f.start + off, t_off=f.end + off)
    for (sid, day), g in g_all.groupby(["seed_id", g_all.t_on.dt.normalize()]):
        rows.append(dict(day=day, seed_id=sid, weekday=day.day_name()[:3],
                         minutes=float((g.t_off - g.t_on).dt.total_seconds().sum() / 60),
                         first_on=g.t_on.min().strftime("%H:%M"), last_off=g.t_off.max().strftime("%H:%M")))
    return pd.DataFrame(rows, columns=["day", "seed_id", "weekday", "minutes", "first_on", "last_off"])
