import numpy as np
import pytest
from flovopy.enhanced.trace import EnhancedTrace
from flovopy.enhanced.stream import EnhancedStream
from flovopy.processing.frequency import (
    estimate_noise_psd,
    frequency_track,
    instantaneous_frequency,
    _filter,
    IncompatibleBandError,
    InstantaneousFrequencySettings,
)


def trace(x, fs=100):
    return EnhancedTrace(x, dict(sampling_rate=float(fs)))


t = np.arange(2000) / 100
tone = np.cos(2 * np.pi * 8 * t)
band = (2, 30)


@pytest.mark.parametrize(
    "x", [tone, tone * np.exp(-t / 12), tone * (1 + 0.4 * np.cos(2 * np.pi * t))]
)
def test_weighted_moment(x):
    d = trace(x).frequency_track(band=band, filter_mode=None)
    np.testing.assert_allclose(d.if_weighted_hz, d.centroid_hz, atol=0.02)
    np.testing.assert_allclose(d.dominant_hz, 8)
    assert list(d.t_s) == list(range(2, 19))
    scaled = frequency_track(trace(x * 11), band=band, filter_mode=None)
    np.testing.assert_allclose(scaled.if_weighted_hz, d.if_weighted_hz, atol=1e-8)


def test_chirp():
    d = frequency_track(trace(np.sin(2 * np.pi * (5 * t + 0.25 * t * t))), band=band)
    np.testing.assert_allclose(
        d.if_median_hz.iloc[1:-1], 5 + 0.5 * d.t_s.iloc[1:-1], atol=0.05
    )


def test_signed():
    tr = trace(np.cos(2 * np.pi * 5 * t) + 0.8 * np.cos(2 * np.pi * 12 * t))
    a, b = [
        tr.frequency_track(band=band, filter_mode=None, if_policy=p)
        for p in ("signed", "positive")
    ]
    assert (a.if_negative_fraction > 0).all()
    assert (a.if_valid_fraction > b.if_valid_fraction).all()
    np.testing.assert_equal(
        a.if_negative_fraction.values, b.if_negative_fraction.values
    )
    assert tr.instantaneous_frequency().time_trace_s.iloc[0] == 0.005


def test_gaps_and_modes():
    x = tone.copy()
    x[150:200] = np.nan
    x[900:1000] = np.nan
    for mode in ("causal", "zero-phase"):
        y = _filter(x, 100, band, mode)
        assert np.isnan(y[:200]).all()
        np.testing.assert_equal(y[1000:], _filter(x[1000:], 100, band, mode))
    assert np.isnan(_filter(tone[:26], 100, (20, 35), "zero-phase")).all()
    impulse = np.zeros_like(t)
    impulse[500] = 1
    assert not _filter(impulse, 100, band, "causal")[:500].any()
    assert _filter(impulse, 100, band, "zero-phase")[:500].any()
    masked = np.ma.masked_invalid(x)
    d = frequency_track(trace(masked), band=band)
    assert d.available_fraction.iloc[0] == 0.875
    assert "insufficient_data" in d.quality_flags.iloc[0]
    assert np.ma.getmaskarray(masked).sum() == 150
    assert instantaneous_frequency(masked, 100).equals(instantaneous_frequency(x, 100))


def test_noise():
    noise = np.random.default_rng(123).normal(size=2000)
    p = estimate_noise_psd(noise, 100)
    assert p.density.sum() * 0.5 == pytest.approx(noise.var(), rel=0.1)
    tr = trace(noise + tone)
    a = frequency_track(tr, band=band, noise_psd=p, min_snr=100)
    b = frequency_track(tr, band=band, noise_waveform=noise)
    np.testing.assert_equal(a.snr_power.values, b.snr_power.values)
    np.testing.assert_allclose(a.snr_excess, a.snr_power - 1)
    assert all("low_snr" in f for f in a.exclusion_reasons)
    d = frequency_track(tr, band=band, noise=(0, 1), min_snr=2)
    assert d.snr_power.isna().all() and d.quality_flags.iloc[0] == ("missing_noise",)
    with pytest.raises(ValueError):
        frequency_track(tr, band=band, noise_psd=p, seg_s=1)


def test_stream():
    traces = [trace(tone.copy(), fs) for fs in (100, 200, 50)]
    stream = EnhancedStream(traces=traces)
    before = stream.copy()
    d = stream.frequency_track(band=band)
    assert [len(frame) for frame in d.values()] == [17, 7, 0]
    assert "error" in d[2, traces[2].id].attrs
    assert stream == before
    with pytest.raises(IncompatibleBandError):
        frequency_track(traces[2], band=band)
    with pytest.raises(TypeError):
        frequency_track(traces[0])


def test_zero_short_and_smoothing():
    assert frequency_track(trace(tone[:3]), band=band).empty
    d = frequency_track(trace(np.zeros_like(t)), band=band)
    assert d.centroid_hz.isna().all() and (d.if_valid_fraction == 0).all()
    x = np.random.default_rng(5).normal(size=2000)
    d = instantaneous_frequency(
        x, 100, InstantaneousFrequencySettings(hilbert_envelope_floor_fraction=0.8)
    )
    assert d.instantaneous_hz_valid.notna().any()
    v = d.instantaneous_hz_valid
    runs = v.isna().cumsum()
    expected = (
        v.groupby(runs)
        .transform(
            lambda group: group.rolling(25, center=True, min_periods=13).median()
        )
        .where(v.notna())
    )
    np.testing.assert_equal(d.instantaneous_hz_smoothed.values, expected.values)


def test_fractional_alignment():
    d = frequency_track(
        trace(tone), band=band, t_start=0.1, t_end=5.1, step_s=0.1, seg_s=4
    )
    assert len(d) == 11
    assert (d.available_fraction == 1).all()
    assert d.centroid_hz.notna().all()
    np.testing.assert_allclose(d.window_end_s, d.window_start_s + 4)
