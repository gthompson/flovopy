"""Dead channels: the sensor is unpowered or disconnected, so the digitizer records only its own noise floor
(or a constant).

Two sources, generalised here:

* KSC (``kscrockets/reports/floor.py``, 2026-12-20): a Nanometrics Centaur input with no live sensor records
  the same digitizer noise in counts whatever sensor is configured. A channel-day is "at the floor" when the
  daily median 10-min RMS is below fixed levels in three bands (6 / 6 / 8 counts in 0.1-0.5 / 0.5-5 / 5-40 Hz).
* BelhamLahars (``availability.py``, 2026-12-24): 10-min windows with std below a per-channel-type threshold,
  set midway (geometrically) between a known-good and a known-dead period (:func:`threshold_between`).

Here each 10-min window is tested on the median over its 10-s blocks of (a) the broadband std (counts) and (b)
the RMS in up to three bands (lp 0.5-1, mid 1-5, hp 5-40 Hz; the 10-s blocks cannot resolve the KSC
0.1-0.5 Hz band). A window is ``dead`` when every measure that has a threshold is below it, and ``flat`` when
most blocks span at most one count. Thresholds are in the store's units (counts for raw SDS) and depend on
the digitizer, so they can be given per seed-id pattern (``thresholds={"MV.MTB*": {...}}``).
"""
from __future__ import annotations

from fnmatch import fnmatchcase

import numpy as np
import pandas as pd

from flovopy.detectors.base import empty_flags, flags_from_mask

DETECTOR = "qc.dead"
# Counts, in this module's bands (lp 0.5-1, mid 1-5, hp 5-40 Hz): geometric midpoints between the dead and the
# quietest live (1st percentile of 10-min windows) levels of Centaur channels on the Belham array: MTB2 after
# 2019-08-08 (dead) against MTB1-4 in 2018-2019 (calibrated 2026-12-24 from the BelhamLahars archive).
#   infraBSU (?D?): dead 1.1 / 2.3 / 5.3, quietest live >= 3.5 / 3.7 / 6.0 -> the hp band cannot separate them
#   Trillium Compact (?H?): dead 1.2 / 2.0 / 0.8, quietest live >= 21 / 14 / 7.3
# (KSC's Centaur floor, 6 / 6 / 8 counts, is in 0.1-0.5 / 0.5-5 / 5-40 Hz on 10-min windows: not the same bands.)
CENTAUR_FLOOR = {"*.*.*.?D?": dict(std=None, lp=2.0, mid=3.0, hp=None),
                 "*": dict(std=None, lp=5.0, mid=5.0, hp=2.5)}
BANDS = dict(lp=(0.5, 1.0), mid=(1.0, 5.0), hp=(5.0, 40.0))
DEFAULTS = dict(window="10min", thresholds=None, flat_frac=0.5, min_cov=0.5)


def threshold_between(good: float, dead: float) -> float:
    """Geometric midpoint between a known-good level and a known-dead level (BelhamLahars calibration)."""
    return float(np.sqrt(good * dead))


def thresholds_for(seed_id: str, thresholds) -> dict:
    """The threshold dict for `seed_id`: `thresholds` may be one dict, or {pattern: dict} (first match wins;
    unmatched ids fall back to :data:`CENTAUR_FLOOR`)."""
    if thresholds is not None and not any(isinstance(v, dict) for v in thresholds.values()):
        return dict(thresholds)
    for table in (thresholds or {}, CENTAUR_FLOOR):
        for pat, t in table.items():
            if fnmatchcase(seed_id, pat):
                return dict(t)
    return {}


def levels(store, seed_id, start, end, window="10min") -> pd.DataFrame:
    """Per window: median std, median band RMS (lp/mid/hp, linear units), fraction of flat blocks, coverage."""
    std = store.series(seed_id, start, end, "std")
    if std is None:
        return pd.DataFrame()
    cols = dict(std=std, flat=store.series(seed_id, start, end, "flat"), cov=store.series(seed_id, start, end, "cov"))
    for name, (f1, f2) in BANDS.items():
        b = store.band_level(seed_id, start, end, f1, f2, mask_flat=False)
        if b is not None:
            cols[name] = 10 ** b
    D = pd.DataFrame(cols)
    agg = {c: "median" for c in D.columns if c not in ("flat", "cov")}
    agg.update(flat="mean", cov="mean")
    return D.resample(window).agg(agg)


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    p = {**DEFAULTS, **params}
    out = []
    for sid in store.select(seed_ids):
        W = levels(store, sid, start, end, p["window"])
        if W.empty:
            continue
        thr = thresholds_for(sid, p["thresholds"])
        live = W["cov"] >= p["min_cov"]
        tests = [W[k] < v for k, v in thr.items() if v is not None and k in W]
        if tests:
            dead = np.logical_and.reduce([t.to_numpy() for t in tests]) & live.to_numpy()
            ratio = np.fmax.reduce(np.vstack([(W[k] / v).to_numpy() for k, v in thr.items()
                                              if v is not None and k in W]), axis=0)
            out.append(flags_from_mask(pd.Series(dead, W.index), sid, "dead", DETECTOR,
                                       score=pd.Series(ratio, W.index), step=pd.Timedelta(p["window"]),
                                       detail="level/threshold (max over bands)"))
        flat = (W["flat"] >= p["flat_frac"]) & live
        out.append(flags_from_mask(flat, sid, "flat", DETECTOR, score=W["flat"], step=pd.Timedelta(p["window"]),
                                   detail="fraction of flat 10-s blocks"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()
