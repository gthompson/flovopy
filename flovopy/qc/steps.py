"""Steps and dropouts: sudden, persistent changes of the DC level, and runs of one constant value inside live
data.

* dropout (KSC ``ksclib/qc.py``): a run of identical samples of at least ``dropout_s`` seconds inside live data.
  Example: 1R.BCHH.62.CD6 on 2020-11-05 had 30 055 samples of 0 in a trace at about 3e5 counts. A high-pass
  filter turns it into a step. Runs at the rail are railing, not dropouts (:mod:`flovopy.qc.railed`).
* dc_step: the median DC level over the ``side`` minutes after a time differs from that over the ``side``
  minutes before by at least ``min_step`` times the typical block std. The change must be significant
  (|z| >= ``step_z``, with standard errors from the MAD of each side as in the KSC relative-calibration
  changepoints, ``kscrockets.calibration._steps``) and the local maximum of |z| within +-``side`` minutes. At
  least ``abrupt`` (half) of it must happen within two minutes, so ramps and slow DC drift (common on
  microphones) do not count.
  Mass re-centring, Gem 16-bit overflow (:mod:`flovopy.ingest.gem_overflow` repairs those) and digitizer
  resets look like this.

The raw-sample functions :func:`longest_constant_run` and :func:`find_steps` work on one array of counts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flovopy.detectors.base import empty_flags, flags_from_mask, MAD_K

DETECTOR = "qc.steps"
DEFAULTS = dict(dropout_s=1.0, live_std=4.0, side=10, min_step=5.0, step_z=6.0, abrupt=0.5, rail=0.98 * 2 ** 23)


def longest_constant_run(x) -> tuple[int, float]:
    """(length, value) of the longest run of identical consecutive samples (KSC ksclib.qc)."""
    x = np.asarray(x)
    if x.size == 0:
        return 0, np.nan
    change = np.flatnonzero(np.diff(x) != 0)
    starts = np.r_[0, change + 1]
    ends = np.r_[change + 1, x.size]
    k = int(np.argmax(ends - starts))
    return int(ends[k] - starts[k]), float(x[starts[k]])


def _mad(v):
    v = v[np.isfinite(v)]
    return MAD_K * np.median(np.abs(v - np.median(v))) if len(v) else np.nan


def median_steps(v: np.ndarray, side: int, min_side: int | None = None, floor: float = 0.0):
    """step[i] = median(v[i:i+side]) - median(v[i-side:i]) and its z score (NaN where a side is short)."""
    n = len(v)
    min_side = min_side or max(2, side // 2)
    step, z = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(1, n):
        pre, post = v[max(0, i - side):i], v[i:i + side]
        pre, post = pre[np.isfinite(pre)], post[np.isfinite(post)]
        if len(pre) < min_side or len(post) < min_side:
            continue
        se = lambda x: 1.2533 * max(_mad(x), floor) / np.sqrt(len(x))
        step[i] = np.median(post) - np.median(pre)
        den = np.hypot(se(pre), se(post))
        z[i] = step[i] / den if den > 0 else np.sign(step[i]) * np.inf if step[i] else 0.0
    return step, z


def _refine(v, i, side):
    """Best split of v[i-side : i+side] into two constant segments (least squares): median steps have a plateau
    of near-equal values around a change, so the |z| maximum alone can miss the true day by a few samples."""
    lo, hi = max(0, i - side), min(len(v), i + side)
    w = v[lo:hi]
    best, arg = np.inf, i
    for j in range(lo + 1, hi):
        a, b = w[:j - lo], w[j - lo:]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 1 or len(b) < 1:
            continue
        rss = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if rss < best:
            best, arg = rss, j
    return arg


def _abrupt(v, i, step, frac):
    """True if most of the step happens within two samples of i (a jump, not a ramp or slow drift)."""
    if not np.isfinite(step) or step == 0 or i < 1:
        return False
    j = [abs(v[i] - v[i - 1])]
    if i + 1 < len(v):
        j.append(abs(v[i + 1] - v[i - 1]))
    if i >= 2:
        j.append(abs(v[i] - v[i - 2]))
    j = [x for x in j if np.isfinite(x)]
    return bool(j) and max(j) >= frac * abs(step)


def _local_max(step, z, side, keep, v=None):
    """Indices of significant steps: local maxima of |z| within +-side among `keep`, refined on `v` if given."""
    out = []
    az = np.abs(np.nan_to_num(z, nan=0.0, posinf=1e12, neginf=1e12))
    for i in np.flatnonzero(keep):
        lo, hi = max(0, i - side), min(len(z), i + side + 1)
        if np.argmax(az[lo:hi]) + lo == i:
            j = _refine(np.asarray(v, float), i, side) if v is not None else i
            if j not in out:
                out.append(j)
    return out


def find_steps(x, fs: float, side_s: float = 5.0, min_step: float = 5.0, step_z: float = 6.0) -> list[dict]:
    """Persistent DC steps in raw counts `x`: 1-s block medians, then :func:`median_steps` over `side_s`
    seconds each side. A step must exceed `min_step` times the median 1-s robust spread."""
    x = np.asarray(x, float)
    n = int(fs)
    m = len(x) // n
    if m < 4:
        return []
    blocks = x[:m * n].reshape(m, n)
    med = np.median(blocks, axis=1)
    spread = np.median(MAD_K * np.median(np.abs(blocks - med[:, None]), axis=1))
    side = max(2, int(round(side_s)))
    step, z = median_steps(med, side, floor=spread / 4)
    keep = (np.abs(np.nan_to_num(step)) >= min_step * max(spread, 1.0)) & (np.abs(np.nan_to_num(z)) >= step_z)
    return [dict(sample=int(i * n), step=float(step[i]), z=float(z[i])) for i in _local_max(step, z, side, keep, med)]


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    p = {**DEFAULTS, **params}
    out = []
    one = pd.Timedelta("1min")
    for sid in store.select(seed_ids):
        mean = store.series(sid, start, end, "mean")
        if mean is None or mean.notna().sum() == 0:
            continue
        fs = store.sampling_rate(sid)
        run = store.series(sid, start, end, "const_run")
        std = store.series(sid, start, end, "std")
        flat = store.series(sid, start, end, "flat").fillna(0).astype(bool)
        live = std.where(~flat).resample("10min").median().reindex(std.index, method="ffill") >= p["live_std"]
        at_rail = mean.abs() >= p["rail"]
        drop = (run >= p["dropout_s"] * fs) & live & ~at_rail
        out.append(flags_from_mask(drop.resample("1min").max().astype(bool), sid, "dropout", DETECTOR,
                                   score=(run / fs).where(drop).resample("1min").max(), step=one,
                                   detail="longest constant run (s)"))
        m1 = mean.resample("1min").median()
        s1 = std.where(~flat).resample("1min").median()
        typ = float(np.nanmedian(s1)) if s1.notna().any() else np.nan
        if not np.isfinite(typ) or typ <= 0:
            continue
        step, z = median_steps(m1.to_numpy(float), p["side"], floor=typ / 10)
        keep = (np.abs(np.nan_to_num(step)) >= p["min_step"] * typ) & (np.abs(np.nan_to_num(z)) >= p["step_z"])
        idx = [i for i in _local_max(step, z, p["side"], keep, m1.to_numpy(float))
               if _abrupt(m1.to_numpy(float), i, step[i], p["abrupt"])]
        mask = pd.Series(False, index=m1.index)
        mask.iloc[idx] = True
        out.append(flags_from_mask(mask, sid, "dc_step", DETECTOR, score=pd.Series(step / typ, m1.index), step=one,
                                   detail="DC step / typical block std (signed)"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()
