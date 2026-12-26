"""Wind, from low-frequency infrasound band power.

Ported from BelhamLahars ``rain/wind_detector.py`` (commit af4d1a7, 2026-12-24). Reference: hourly METAR wind
at John A. Osborne airport, Montserrat (TRPG, ~6 km NE of the Belham array; reports only ~10-22 UTC), from
the Iowa Environmental Mesonet ASOS archive (:func:`fetch_iem_metar`). Over 2018-2019 hours without rain:

* the best band is the lowest infrasound band (0.5-0.7 Hz, centre 0.6 Hz);
* index AUC 0.97 for METAR >= 18 kt against <= 12 kt (0.92-0.99 within each UTC hour); 2.2 kt RMS after a
  straight-line calibration; monthly r = 0.95 against the airport;
* seismic bands below 2 Hz also track wind (AUC 0.96 at 1.2 Hz).

Method (hourly):

    L_c(h)  = hourly median of channel c's log10 band RMS, minus the channel's own median (over the history);
              dead channel-days (:meth:`FeatureStore.dead_days`) are left out first, as in BelhamLahars
    I(h)    = median of L_c over the available microphones
    W(h)    = I(h) - 0.5 * median of I by UTC hour      (wind has a daily cycle; only half of it is removed)
    windy   = W >= ``threshold``;  estimated speed = ``kt_slope`` * W + ``kt_intercept``

The Belham calibration (:func:`calibrate` on 2018-2019) gave the defaults below. They depend on the site and
on how many microphones are averaged, so re-calibrate for another network. Flags are network-level
(seed_id ``NET.*.*.*``) with the estimated wind speed (kt) as the score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flovopy.detectors.base import empty_flags, flags_from_mask
from flovopy.detectors.rain import auc

DETECTOR = "detectors.wind"
# Calibrated on MTB1-4 HDF against TRPG METAR, dry hours 2018-03-29..2019-12-31 (calibrate_belham.py, 2026-12-24):
# threshold = 90th percentile of W over hours <= 12 kt; kt by least squares. AUC 0.95, 2.2 kt RMS, hit 0.85.
DEFAULTS = dict(channels=("*.*.*.?D?",), band=(0.5, 0.7), history_days=30, hour_weight=0.5, threshold=0.134,
                kt_slope=6.42, kt_intercept=12.68, min_channels=1, min_hours=1, dead_spread=1.5)


def hourly_levels(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    """L_c(h) for each channel (columns), relative to each channel's median over [start - history, end)."""
    p = {**DEFAULTS, **params}
    a = pd.Timestamp(start) - pd.Timedelta(days=p["history_days"])
    L = {}
    for sid in store.select(seed_ids if seed_ids is not None else list(p["channels"])):
        x = store.band_level(sid, a, end, *p["band"])
        if x is None:
            continue
        if p["dead_spread"]:                       # drop dead channel-days (BelhamLahars detect.bad_days)
            x = store.mask_days(x, store.dead_days(sid, a, end, p["dead_spread"]))
        x = x.resample("1h").median()
        if x.notna().sum() < 24:
            continue
        L[sid] = x - x.median()
    return pd.DataFrame(L)


def index(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    """Hourly wind index W, the number of microphones, and the estimated speed (kt), per network."""
    p = {**DEFAULTS, **params}
    L = hourly_levels(store, start, end, seed_ids, **p)
    out = []
    for net in sorted({c.split(".")[0] for c in L.columns}):
        cols = [c for c in L.columns if c.startswith(net + ".")]
        I = L[cols].median(axis=1, skipna=True)
        n = L[cols].notna().sum(axis=1)
        hr = I.groupby(I.index.hour).transform("median")
        W = (I - p["hour_weight"] * hr).where(n >= p["min_channels"])
        out.append(pd.DataFrame(dict(network=net, index=W, n_channels=n,
                                     est_kt=p["kt_slope"] * W + p["kt_intercept"])))
    if not out:
        return pd.DataFrame(columns=["network", "index", "n_channels", "est_kt"])
    D = pd.concat(out)
    return D[(D.index >= pd.Timestamp(start)) & (D.index < pd.Timestamp(end))]


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    p = {**DEFAULTS, **params}
    D = index(store, start, end, seed_ids, **p)
    out = []
    for net, g in D.groupby("network"):
        g = g.asfreq("1h") if len(g) > 1 else g
        out.append(flags_from_mask(g["index"] >= p["threshold"], f"{net}.*.*.*", "wind", DETECTOR,
                                   score=g["est_kt"], step=pd.Timedelta("1h"), min_len=p["min_hours"],
                                   detail="score = estimated wind speed (kt)"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()


def calibrate(W: pd.Series, kt: pd.Series, windy: float = 18.0, calm: float = 12.0, dry: pd.Series | None = None,
              false_alarm: float = 0.10) -> dict:
    """Threshold (1 - `false_alarm` quantile of W over hours <= `calm` kt), linear kt = slope*W + intercept,
    AUC (>= `windy` against <= `calm`) and RMS error, over hours with both values (and `dry`, if given)."""
    kt = kt.reindex(W.index)
    k = W.notna() & kt.notna()
    if dry is not None:
        k &= dry.reindex(W.index).fillna(False).astype(bool)
    thr = float(W[k & (kt <= calm)].quantile(1 - false_alarm))
    slope, icpt = np.polyfit(W[k], kt[k], 1)
    est = slope * W[k] + icpt
    return dict(threshold=thr, kt_slope=float(slope), kt_intercept=float(icpt),
                auc=auc(W[k & (kt >= windy)], W[k & (kt <= calm)]),
                rms_kt=float(np.sqrt(np.mean((est - kt[k]) ** 2))),
                hit=float((W[k & (kt >= windy)] >= thr).mean()), n=int(k.sum()))


def read_iem_metar(path) -> pd.DataFrame:
    """Hourly METAR (columns sknt, gust, drct) from an IEM ASOS CSV, one row per UTC hour (the last report)."""
    m = pd.read_csv(path, parse_dates=["valid"], na_values="M", comment="#")
    m = m.set_index("valid").sort_index()
    m = m[~m.index.duplicated()]
    m.index = m.index.floor("h")
    if "sknt" in m:
        m.loc[m.sknt > 60, [c for c in ("sknt", "gust") if c in m]] = np.nan     # TRPG has one 174-kt report
    return m.groupby(level=0).last()


def fetch_iem_metar(station: str, start, end, path, fields=("sknt", "gust", "drct")) -> str:
    """Download METAR fields (default wind speed, gust, direction; ``wxcodes`` gives present weather such as TS)
    for an ICAO station from the Iowa Environmental Mesonet ASOS archive (public, no account) to `path`."""
    import urllib.request
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    data = "".join(f"&data={f}" for f in fields)
    url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
           f"station={station}{data}&year1={a.year}&month1={a.month}&day1={a.day}"
           f"&year2={b.year}&month2={b.month}&day2={b.day}&tz=Etc%2FUTC&format=onlycomma&latlon=no"
           "&missing=M&trace=T&direct=no&report_type=3&report_type=4")
    with urllib.request.urlopen(url, timeout=300) as r:
        data = r.read()
    with open(path, "wb") as f:
        f.write(data)
    return str(path)
