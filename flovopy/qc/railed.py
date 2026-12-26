"""Railed (persistently saturated) and clipped (transiently saturated) channels.

* railed: the DC level sits near full scale, e.g. a Trillium mass at its stop or a microphone pinned at the
  rail. BelhamLahars ``availability.py`` uses |mean| >= 2e6 counts (about 0.24 of 2**23) in 10-min windows;
  KSC ``health_data`` uses a daily median of at least 20 % of full scale. The default here is
  ``rail_frac`` = 0.24 of full scale, tested on the window median of the 10-s block means.
* clipped: samples at the digitizer's full scale (KSC ``ksclib/qc.py``: >= 98 % of full scale). A clipped
  amplitude is a lower bound.
* plateau: for archives whose full scale is unknown, a block whose largest |x| is reached by at least
  ``plateau_n`` samples while its peak is at least ``plateau_snr`` times the window's median std: a
  flat-topped loud signal. This is a heuristic; check it before trusting it.

``full_scale`` (counts) is one number or {seed-id pattern: number}; the default is 2**23 (24-bit
digitizers: Centaur, RT130, Raspberry Shake, Guralp).
"""
from __future__ import annotations

from fnmatch import fnmatchcase

import numpy as np
import pandas as pd

from flovopy.detectors.base import empty_flags, flags_from_mask

DETECTOR = "qc.railed"
FULL_SCALE_24BIT = 2 ** 23
DEFAULTS = dict(window="10min", full_scale=FULL_SCALE_24BIT, rail_frac=0.24, clip_frac=0.98, plateau_n=5,
                plateau_snr=20.0)


def full_scale_for(seed_id: str, full_scale) -> float:
    if isinstance(full_scale, dict):
        for pat, v in full_scale.items():
            if fnmatchcase(seed_id, pat):
                return float(v)
        return float(FULL_SCALE_24BIT)
    return float(full_scale)


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    p = {**DEFAULTS, **params}
    out = []
    win = pd.Timedelta(p["window"])
    for sid in store.select(seed_ids):
        mean = store.series(sid, start, end, "mean")
        if mean is None:
            continue
        fsc = full_scale_for(sid, p["full_scale"])
        absmax = store.series(sid, start, end, "absmax")
        nmax = store.series(sid, start, end, "n_at_max")
        peak = store.series(sid, start, end, "peak")
        std = store.series(sid, start, end, "std")
        dc = mean.abs().resample(win).median()
        out.append(flags_from_mask(dc >= p["rail_frac"] * fsc, sid, "railed", DETECTOR, score=dc / fsc, step=win,
                                   detail=f"|DC| / full scale ({fsc:.0f} counts)"))
        clip = (absmax >= p["clip_frac"] * fsc)
        out.append(flags_from_mask(clip.resample("1min").max().astype(bool), sid, "clipped", DETECTOR,
                                   score=(absmax / fsc).resample("1min").max(), step=pd.Timedelta("1min"),
                                   detail="max |x| / full scale"))
        wstd = std.resample(win).median().reindex(std.index, method="ffill")
        snr = peak / wstd.replace(0, np.nan)
        plat = (nmax >= p["plateau_n"]) & (snr >= p["plateau_snr"]) & ~clip
        out.append(flags_from_mask(plat.resample("1min").max().astype(bool), sid, "plateau", DETECTOR,
                                   score=nmax.where(plat).resample("1min").max(), step=pd.Timedelta("1min"),
                                   detail="samples at max |x| in a loud block (full scale unknown?)"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()
