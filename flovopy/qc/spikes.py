"""Spikes: isolated few-sample glitches in raw counts.

Raw-sample functions (`find_spikes`, `despike`, `spike_controls_amplitude`) are ported from the KSC repository
(ksclib/qc.py, 2026-12-21). There they found glitches such as 1R.BCHH.62.CD7 in Feb-May 2020: jumps of 2e7
counts, beyond the 24-bit range, even during scrubs. A spike is a jump of more than `k` robust steps from a
quiet trace that comes back within `max_width` samples and is quiet again afterwards. Loud real arrivals
oscillate or decay over many samples, so they fail the quiet tests.

The feature extractor (:mod:`flovopy.features.bandrms`) stores the number of spikes in each 10-s block
(``n_spikes``). :func:`detect` turns those counts into flags.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flovopy.detectors.base import flags_from_mask, empty_flags

DETECTOR = "qc.spikes"
DEFAULTS = dict(min_spikes=1, window="1min")


def _robust_step(x: np.ndarray) -> float:
    d = np.diff(x)
    return max(1.4826 * float(np.median(np.abs(d - np.median(d)))), 1.0)


def find_spikes(x, k: float = 50.0, max_width: int = 5, quiet: float = 0.25) -> list[tuple[int, int]]:
    """(start, stop) sample ranges of isolated glitches in `x` (raw counts).

    A spike starts with a jump of more than `k` robust steps from a quiet trace: the step before it must be
    below `quiet` times the jump. It must come back to within 20 % of the jump in at most `max_width` samples
    and be quiet again after (the next step below `quiet` times the jump)."""
    x = np.asarray(x, dtype=float)
    if x.size < 4:
        return []
    s = _robust_step(x)
    jumps = np.flatnonzero(np.abs(np.diff(x)) > k * s) + 1
    out, last = [], -1
    for i in jumps:
        if i <= last or i < 2:
            continue
        base, jump = x[i - 1], abs(x[i] - x[i - 1])
        if abs(x[i - 1] - x[i - 2]) >= quiet * jump:
            continue
        for w in range(1, max_width + 1):
            j = i + w
            if j >= x.size:
                break
            if abs(x[j] - base) < 0.2 * jump:
                if j + 1 >= x.size or abs(x[j + 1] - x[j]) < quiet * jump:
                    out.append((int(i), int(j)))
                    last = j
                break
    return out


def despike(x, spikes) -> np.ndarray:
    """Copy of `x` with each (start, stop) range replaced by a straight line between its neighbours."""
    y = np.asarray(x, dtype=float).copy()
    for a, b in spikes:
        y[a:b] = np.interp(np.arange(a, b), [a - 1, b], [y[a - 1], y[b]])
    return y


def spike_controls_amplitude(x, spikes, effect: float = 0.2) -> bool:
    """True if removing the spikes shrinks the largest deviation from the median by more than `effect`.

    A spike buried in a loud arrival does not control the amplitude, so it should not flag the channel."""
    if not spikes:
        return False
    x = np.asarray(x, dtype=float)
    med = float(np.median(x))
    before = np.max(np.abs(x - med))
    after = np.max(np.abs(despike(x, spikes) - med))
    return bool(after > 0 and before > (1 + effect) * after)


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    """Windows (default 1 min) holding at least `min_spikes` spikes, from the stored per-block counts."""
    p = {**DEFAULTS, **params}
    rows = []
    for sid in store.select(seed_ids):
        n = store.series(sid, start, end, "n_spikes")
        if n is None or n.notna().sum() == 0:
            continue
        w = n.resample(p["window"]).sum(min_count=1)
        rows.append(flags_from_mask(w >= p["min_spikes"], sid, "spike", DETECTOR, score=w,
                                    step=pd.Timedelta(p["window"])))
    return pd.concat(rows, ignore_index=True) if rows else empty_flags()
