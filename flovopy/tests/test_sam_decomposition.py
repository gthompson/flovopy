"""The vectorised despike_and_extract_events must match the original per-sample loop."""
import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime

from flovopy.processing.sam_decomposition import despike_and_extract_events, _short_runs


def _reference_clean(data, window=9, z_thresh=1.2, max_len=3):
    """The original loop (flovopy before 2027-01), per trace."""
    data = data.astype(np.float64)
    padded = np.pad(data, window, mode="reflect")
    median = np.array([np.median(padded[i:i + 2 * window + 1]) for i in range(len(data))])
    std = np.array([np.std(padded[i:i + 2 * window + 1]) for i in range(len(data))])
    spike_mask = (data - median) > z_thresh * std
    regions, in_spike = [], False
    for i, is_spike in enumerate(spike_mask):
        if is_spike and not in_spike:
            start_idx, in_spike = i, True
        elif not is_spike and in_spike:
            in_spike = False
            if 1 <= (i - start_idx) <= max_len:
                regions.append((start_idx, i))
    full_mask = np.zeros(len(data), dtype=bool)
    for s, e in regions:
        full_mask[s:e] = True
    if full_mask.any():
        good = np.where(~full_mask)[0]
        data = np.interp(np.arange(len(data)), good, data[good])
    return data, regions


def _stream(seed, n=3000, nsta=3):
    rng = np.random.default_rng(seed)
    t0 = UTCDateTime(2000, 1, 1)
    base = 100 + 30 * np.sin(np.arange(n) / 300.0)
    st = Stream()
    spikes = rng.choice(n - 5, 60, replace=False)
    for k in range(nsta):
        x = base * np.exp(0.1 * rng.standard_normal(n))
        for i in spikes:
            x[i:i + rng.integers(1, 6)] += rng.uniform(50, 500)
        x[-2:] += 400  # a run open at the end: must not count
        st.append(Trace(x.astype(np.float32), header=dict(station=f"S{k}", starttime=t0, delta=60.0)))
    return st


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_reference_loop(seed):
    st = _stream(seed)
    clean, cat = despike_and_extract_events(st)
    for tr, tc in zip(st, clean):
        ref, regions = _reference_clean(tr.data)
        np.testing.assert_array_equal(tc.data, ref)
    assert len(cat) > 0


def test_short_runs_edges():
    m = np.array([1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1], bool)
    assert _short_runs(m, 3) == [(0, 1), (7, 9)]
