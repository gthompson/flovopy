"""The vectorised despike_and_extract_events must match the original per-sample loop."""
import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime

from flovopy.processing.sam_decomposition import (
    compute_geometric_mean_trace, decompose_sam, despike_and_extract_events, sliding_counts_energy, _short_runs)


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


# ---------------------------------------------------------------- sliding hourly counts / energy

def _reference_counts_energy(catalog, window_sec=3600, step_sec=60):
    """The original loop over bins x events (flovopy before 2027-01)."""
    catalog = sorted(catalog, key=lambda e: e['time'])
    times = [e['time'] for e in catalog]
    t_min, t_max = min(times), max(times)
    bins, t = [], t_min
    while t <= t_max:
        bins.append(t)
        t += step_sec
    counts, energy = [], []
    for t0 in bins:
        t1 = min(t0 + window_sec, t_max)
        w = [e for e in catalog if t0 <= e['time'] < t1]
        counts.append(len(w))
        energy.append(sum((e.get('max_amplitude') or 0) ** 2 for e in w))
    return bins, counts, energy


@pytest.mark.parametrize("seed", [0, 1])
def test_sliding_counts_energy_matches_loop(seed):
    rng = np.random.default_rng(seed)
    t0 = UTCDateTime(1997, 6, 1)
    offs = np.sort(rng.choice(3 * 1440, 400, replace=False)) * 60.0  # whole minutes, like SAM
    offs[5] = offs[4]  # two events in the same minute
    cat = [{'time': t0 + o, 'max_amplitude': (None if k % 17 == 0 else float(rng.uniform(1, 1e3)))}
           for k, o in enumerate(offs)]
    rng.shuffle(cat)
    rb, rc, re = _reference_counts_energy(cat)
    b, c, e = sliding_counts_energy(cat)
    assert b == rb
    np.testing.assert_array_equal(c, rc)
    np.testing.assert_allclose(e, re, rtol=1e-9, atol=1e-6)


def test_sliding_counts_energy_empty():
    b, c, e = sliding_counts_energy([])
    assert b == [] and len(c) == 0 and len(e) == 0


# ---------------------------------------------------------------- geometric mean, end to end

def test_geometric_mean_unequal_traces():
    t0 = UTCDateTime(2000, 1, 1)
    a = Trace(np.full(10, 4.0), header=dict(station="A", starttime=t0, delta=60.0))
    b = Trace(np.full(6, 16.0), header=dict(station="B", starttime=t0 + 120, delta=60.0))
    g = compute_geometric_mean_trace(Stream([a, b]))
    assert g.stats.npts == 10 and g.stats.starttime == t0
    np.testing.assert_allclose(g.data[:2], 4.0)
    np.testing.assert_allclose(g.data[2:8], 8.0, rtol=1e-6)
    np.testing.assert_allclose(g.data[8:], 4.0)


def test_decompose_sam_writes_next_to_outfile(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    from flovopy.processing.sam import RSAM
    monkeypatch.chdir(tmp_path)  # nothing may land in the cwd except via outfile
    rng = np.random.default_rng(3)
    n = 4 * 1440
    t = UTCDateTime(1997, 6, 1).timestamp + 60.0 * np.arange(n)
    base = 100 * (1 + 0.8 * (np.sin(2 * np.pi * np.arange(n) / 500.0) > 0.7))
    spikes = rng.choice(n - 5, 150, replace=False)
    dfs = {}
    for k in range(4):
        x = base * np.exp(0.05 * rng.standard_normal(n))
        x[spikes] += rng.uniform(200, 800, len(spikes))
        dfs[f"MV.S{k}..SHZ"] = __import__("pandas").DataFrame({"time": t, "mean": x})
    out = tmp_path / "res"
    out.mkdir()
    cat = decompose_sam(RSAM(dataframes=dfs), outfile=str(out / "d.png"))
    assert cat is not None and len(cat) > 0
    names = sorted(p.name for p in out.iterdir())
    assert "sam_events.xml" in names and "d.png" in names and "d_timeline.png" in names
    assert not (tmp_path / "sam_events.xml").exists()
