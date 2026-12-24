"""Calibration (gain) changes: a step in a channel's level relative to its neighbours.

The KSC relative-calibration analysis (``kscrockets/calibration.py``, 2026-12-24) fits each rocket launch's
peak amplitudes with a 1/r decay and follows each channel's residual from event to event. A changepoint is a
median step of at least 0.15 dex (x1.41) with |step| / SE >= 4, the local maximum of |z| within +-5 events.
Montserrat has no repeatable sources, so the same changepoint test runs here on a continuous-noise
quantity:

    q_c(day) = daily 10th percentile of the channel's log10 band RMS in ``band`` (default 0.5-2 Hz: ocean and
               surf noise, recorded by every station on a small island)
    r_c(day) = q_c(day) - median over the other channels of the same kind of q(day)   (leave-one-out)

The reference removes changes that every station shares (weather, swell). Kind = the SEED instrument code
(``H`` seismic, ``D`` pressure, ...), so seismometers are compared with seismometers. Give ``reference`` =
{seed_id: [reference ids]} to compare with chosen channels instead, e.g. the co-located sensor.

A ``gain_step`` flag covers the day after the change; its score is the step as a factor (10**step: 0.5 =
gain halved). Expect false steps where a station's site noise changes for real (a new road, a noisy
neighbour); check each one against the waveforms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flovopy.detectors.base import empty_flags, flags_from_mask
from flovopy.qc.steps import median_steps, _local_max

DETECTOR = "qc.calibration"
DEFAULTS = dict(band=(0.5, 2.0), quantile=0.1, history_days=30, side=7, min_side=4, step_min_dex=0.15,
                step_z=4.0, sigma_floor=0.05, reference=None, min_hours=6.0)


def daily_quiet_level(store, seed_id, start, end, band=(0.5, 2.0), q=0.1, min_hours=6.0) -> pd.Series:
    x = store.band_level(seed_id, start, end, *band)
    if x is None:
        return pd.Series(dtype=float)
    n = x.resample("1D").count()
    return x.resample("1D").quantile(q).where(n >= min_hours * 360)


def relative_levels(store, seed_ids, start, end, **params) -> pd.DataFrame:
    """Daily r_c for each channel (columns), leave-one-out against its kind or the given references."""
    p = {**DEFAULTS, **params}
    Q = pd.DataFrame({sid: daily_quiet_level(store, sid, start, end, p["band"], p["quantile"], p["min_hours"])
                      for sid in seed_ids})
    if Q.empty:
        return Q
    R = {}
    for sid in Q.columns:
        refs = (p["reference"] or {}).get(sid)
        if refs is None:
            kind = sid.split(".")[3][1:2]
            refs = [c for c in Q.columns if c != sid and c.split(".")[3][1:2] == kind]
        refs = [c for c in refs if c in Q.columns and c != sid]
        if len(refs) < (1 if (p["reference"] or {}).get(sid) else 2):
            continue
        R[sid] = Q[sid] - Q[refs].median(axis=1)
    return pd.DataFrame(R)


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    p = {**DEFAULTS, **params}
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end)
    ids = store.select(seed_ids)
    h0 = start - pd.Timedelta(days=p["history_days"])
    R = relative_levels(store, ids, h0, end + pd.Timedelta(days=p["side"]), **p)
    out = []
    for sid in R.columns:
        r = R[sid]
        v = r.to_numpy(float)
        step, z = median_steps(v, p["side"], p["min_side"], floor=p["sigma_floor"])
        keep = (np.abs(np.nan_to_num(step)) >= p["step_min_dex"]) & (np.abs(np.nan_to_num(z)) >= p["step_z"])
        mask = pd.Series(False, index=r.index)
        mask.iloc[_local_max(step, z, p["side"], keep, v)] = True
        mask = mask[start:end - pd.Timedelta("1ns")]
        out.append(flags_from_mask(mask, sid, "gain_step", DETECTOR,
                                   score=pd.Series(10 ** step, r.index)[mask.index], step=pd.Timedelta("1D"),
                                   detail=f"x factor of {p['band'][0]:g}-{p['band'][1]:g} Hz p{100 * p['quantile']:.0f} "
                                          "level relative to reference channels"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()
