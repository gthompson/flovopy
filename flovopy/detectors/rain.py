"""Rain, from high-frequency infrasound (or seismic) band power.

Ported from BelhamLahars ``rain/band_proxy.py`` and ``rain/flow_detector.rain_flags`` (2026-12-22/24). Against
the SGH laser disdrometer (Belham valley, Montserrat, April 2018 - March 2019), the best band out of 16
log-spaced bands from 0.5 to 112 Hz was **infrasound 80-112 Hz: AUC 0.87** for rain >= 2 mm/h against dry
minutes (MTB3; the other microphones 0.75). Rain noise is confined to frequencies above ~25 Hz, so seismic
10-30 Hz stays nearly rain-blind.

Per channel, on 1-min medians of the 10-s log10 band RMS:

    x(t) = B(t) + D(hour) + e(t),   z = e / (1.4826 MAD e)
    B  20th percentile over a centred 48-h window;  D  median of x - B by UTC hour
    wet when the 5-min running median of z exceeds ``z_on``

``z_on`` is calibrated against a rain gauge with :func:`calibrate`: Belham used the 99.5th percentile of
gauge-dry minutes (no rain within 2 h). The default (6.0) is that calibration for the Belham microphones; at
it, 17-29 % of minutes with >= 2 mm/h are flagged (light rain is missed; heavy rain is not).
Channel flags are ``rain``; with ``network=True``, the median z over a network's channels also gives a
network flag (seed_id ``NET.*.*.*``).

Wind also raises infrasound, mostly below a few Hz, so a strong wind can lift 80-112 Hz too; compare
with :mod:`flovopy.detectors.wind`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flovopy.detectors.base import empty_flags, excess_z, flags_from_mask, running_median

DETECTOR = "detectors.rain"
# z_on: 99.5th percentile of gauge-dry minutes, SGH disdrometer 2018-04..2019-03 (calibrate_belham.py, 2026-12-24):
# MTB3 HDF 5.5 (AUC 0.87), network median of MTB1-4 6.5 (AUC 0.74); the default sits between them.
DEFAULTS = dict(channels=("*.*.*.?D?",), band=(80.0, 112.0), bg_hours=48, bg_q=0.2, smooth=5, z_on=6.0,
                min_minutes=2, network=True, min_coverage=0.2, dead_spread=1.5)


def band_for(fs: float, band=(80.0, 112.0)) -> tuple[float, float]:
    """The requested band, moved down to the top of the channel's range when fs is too low (top two log bands)."""
    top = 0.45 * fs
    if band[0] < top:
        return band[0], min(band[1], top)
    return top / 1.5, top


def zscores(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    """Per-minute rain z (smoothed) for each channel; the store is read 1 day either side for the background."""
    p = {**DEFAULTS, **params}
    a, b = pd.Timestamp(start) - pd.Timedelta("1D"), pd.Timestamp(end) + pd.Timedelta("1D")
    Z = {}
    for sid in store.select(seed_ids if seed_ids is not None else list(p["channels"])):
        fs = store.sampling_rate(sid)
        x = store.band_level(sid, a, b, *band_for(fs, p["band"]))
        if x is not None and p["dead_spread"]:
            x = store.mask_days(x, store.dead_days(sid, a, b, p["dead_spread"]))
        x = x.resample("1min").median() if x is not None else None
        if x is None or x.notna().mean() < p["min_coverage"] * 0.5:
            continue
        z, _, _ = excess_z(x, p["bg_hours"] * 60, p["bg_q"])
        Z[sid] = running_median(z, p["smooth"])
    Z = pd.DataFrame(Z)
    return Z[pd.Timestamp(start):pd.Timestamp(end) - pd.Timedelta("1ns")] if len(Z) else Z


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    p = {**DEFAULTS, **params}
    Z = zscores(store, start, end, seed_ids, **p)
    out = []
    for sid in Z.columns:
        out.append(flags_from_mask(Z[sid] > p["z_on"], sid, "rain", DETECTOR, score=Z[sid],
                                   step=pd.Timedelta("1min"), min_len=p["min_minutes"],
                                   detail=f"{p['band'][0]:g}-{p['band'][1]:g} Hz excess z"))
    if p["network"] and len(Z.columns):
        for net in sorted({c.split(".")[0] for c in Z.columns}):
            zn = Z[[c for c in Z.columns if c.startswith(net + ".")]].median(axis=1)
            out.append(flags_from_mask(zn > p["z_on"], f"{net}.*.*.*", "rain", DETECTOR, score=zn,
                                       step=pd.Timedelta("1min"), min_len=p["min_minutes"],
                                       detail="network median z"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()


def auc(pos, neg) -> float:
    """Area under the ROC curve from two samples (rank statistic)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 10 or len(neg) < 10:
        return np.nan
    ranks = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def gauge_dry_wet(rate: pd.Series, wet_mmh: float = 2.0, dry_gap_min: int = 120, any_mmh: float = 0.1):
    """(dry, wet) boolean minute series from a 1-min rain-rate series (mm/h): wet = max over +-5 min >= `wet_mmh`;
    dry = no rain >= `any_mmh` within `dry_gap_min` minutes (BelhamLahars band_proxy)."""
    r = rate.astype(float)
    rr = r.rolling(11, center=True, min_periods=1).max()
    w = (r.fillna(0) >= any_mmh).to_numpy()
    i = np.arange(len(r))
    last = pd.Series(np.where(w, i, np.nan)).ffill().to_numpy()
    nxt = pd.Series(np.where(w, i, np.nan)).bfill().to_numpy()
    dry = pd.Series(~(i - last <= dry_gap_min) & ~(nxt - i <= dry_gap_min), index=r.index) & r.notna()
    return dry, (rr >= wet_mmh) & r.notna()


def calibrate(z: pd.Series, rate: pd.Series, q: float = 0.995) -> dict:
    """Threshold and skill of one z series against a 1-min gauge rate (mm/h, same time base).
    Returns z_on (the `q` quantile of gauge-dry minutes), AUC (wet vs dry), hit rate and false-alarm rate."""
    rate = rate.reindex(z.index)
    dry, wet = gauge_dry_wet(rate)
    zon = float(z[dry].quantile(q))
    return dict(z_on=zon, auc=auc(z[wet], z[dry]), hit=float((z[wet] > zon).mean()),
                false_alarm=float((z[dry] > zon).mean()), n_wet=int(z[wet].notna().sum()),
                n_dry=int(z[dry].notna().sum()))
