"""flovopy.features: 10-s band RMS and block statistics; the feature store; the flag-table tools."""
import numpy as np
import pandas as pd
import pytest
from obspy import Stream, Trace, UTCDateTime

from flovopy.features.bandrms import compute_day, log_bands, DayFeatures
from flovopy.features.store import FeatureStore
from flovopy.features.synthetic import synthetic_day, synthetic_store
from flovopy.detectors import base

DAY = UTCDateTime("2020-03-01")
FS = 40.0


def _day_trace(x, fs=FS, start=DAY):
    return Trace(np.asarray(x), header=dict(network="XX", station="ABC", location="00", channel="HHZ",
                                            sampling_rate=fs, starttime=start))


@pytest.fixture(scope="module")
def feats():
    rng = np.random.default_rng(1)
    n = int(86400 * FS)
    t = np.arange(n) / FS
    x = 1000 + 100 * np.sin(2 * np.pi * 5.0 * t) + rng.normal(0, 1, n)
    x[int(3600 * FS):int(3610 * FS)] = 1000                  # one flat 10-s block (constant value)
    x[int(7200 * FS) + 7] += 50000                            # one spike
    x = np.round(x).astype(np.int32)
    tr1 = _day_trace(x[:int(40000 * FS)])
    tr2 = _day_trace(x[int(43600 * FS):], start=DAY + 43600)   # a one-hour gap
    return compute_day(Stream([tr1, tr2]), day=DAY)


def test_sine_band_rms_and_coverage(feats):
    lb = feats.lbands
    k = int(np.flatnonzero((lb[:, 0] <= 5) & (lb[:, 1] > 5))[0])
    v = feats.spec[k].astype(float)
    assert np.nanmedian(v) == pytest.approx(np.log10(100 / np.sqrt(2)), abs=0.03)
    gap = slice(4000, 4360)                                   # 40000..43600 s
    assert np.all(feats.cov[gap] == 0) and np.all(np.isnan(feats.spec[:, gap].astype(float)))
    assert feats.cov[0] == 1.0
    assert np.nanmedian(feats.stats["mean"]) == pytest.approx(1000, abs=1)
    assert np.nanmedian(feats.stats["std"]) == pytest.approx(100 / np.sqrt(2), rel=0.05)


def test_flat_constant_run_and_spike(feats):
    assert feats.flat[360] and not feats.flat[361]
    assert feats.stats["const_run"][360] == 400
    assert feats.stats["n_spikes"][720] == 1
    assert feats.stats["n_spikes"][:700].sum() == 0
    assert feats.stats["absmax"][720] > 50000


def test_log_bands_cover_half_nyquist():
    lb = log_bands(250.0)
    assert lb.shape == (16, 2) and lb[0, 0] == pytest.approx(0.5) and lb[-1, 1] == pytest.approx(112.5)


def test_store_roundtrip_and_band_level(tmp_path, feats):
    store = FeatureStore(tmp_path)
    p = store.save(feats)
    assert p.name == "2020.061.npz" and store.ids() == ["XX.ABC.00.HHZ"]
    g = DayFeatures.load(p)
    assert np.array_equal(g.flat, feats.flat) and g.version == "1"
    s = store.series("XX.ABC.00.HHZ", "2020-03-01", "2020-03-02", "std")
    assert len(s) == 8640 and s.index[0] == pd.Timestamp("2020-03-01")
    lvl = store.band_level("XX.ABC.00.HHZ", "2020-03-01", "2020-03-02", 4, 6, resample="1h")
    assert lvl.iloc[0] == pytest.approx(np.log10(100 / np.sqrt(2)), abs=0.05)
    # days without a file are NaN, not missing
    s2 = store.series("XX.ABC.00.HHZ", "2020-02-29", "2020-03-02", "std")
    assert len(s2) == 2 * 8640 and s2.iloc[:8640].isna().all()


def test_belham_files_without_stats_load_as_nan(tmp_path, feats):
    d = tmp_path / "XX.ABC.00.HHZ"
    d.mkdir()
    np.savez_compressed(d / "2020.061.npz", t0=feats.t0, dt=10.0, fs=FS, bands=feats.bands, rms=feats.rms,
                        lbands=feats.lbands, spec=feats.spec, cov=feats.cov, flat=feats.flat, peak=feats.peak)
    g = FeatureStore(tmp_path).load("XX.ABC.00.HHZ", "2020-03-01")
    assert g.version == "belham" and np.isnan(g.stats["std"]).all()


def test_flags_from_mask_bridge_grid_and_summary():
    idx = pd.date_range("2020-01-01 23:55", periods=20, freq="1min")
    m = pd.Series(False, index=idx)
    m.iloc[2:5] = True
    m.iloc[6:8] = True                                         # gap of 1 sample
    m.iloc[15] = True                                          # short run
    f = base.flags_from_mask(m, "XX.A.00.HHZ", "x", "test", bridge=1, min_len=3)
    assert len(f) == 1
    assert f.start[0] == idx[2] and f.end[0] == idx[7] + pd.Timedelta("1min")
    g = base.to_grid(f, "2020-01-01 23:55", "2020-01-02 00:15")
    assert g.sum().iloc[0] == 6
    d = base.daily_summary(f)
    assert d.minutes.sum() == 6 and len(d) == 2               # split at midnight


def test_synthetic_store_callables(tmp_path):
    s = synthetic_store(tmp_path, ["XX.A.00.HHZ", "XX.B.00.HHZ"], ["2020-01-01"],
                        level=lambda sid, d, f, t: np.full_like(t, 2.0 if sid.startswith("XX.A") else 1.0))
    a = s.band_level("XX.A.00.HHZ", "2020-01-01", "2020-01-02", 1, 5).median()
    b = s.band_level("XX.B.00.HHZ", "2020-01-01", "2020-01-02", 1, 5).median()
    assert a - b == pytest.approx(1.0, abs=0.05)
