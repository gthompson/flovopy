"""Frozen expectations from FloVoPy 3755cfc and ksclib.frequency."""

import numpy as np
import pandas as pd
from obspy import Trace
from flovopy.processing.event_windows import PretriggerSettings, hilbert_diagnostic
from flovopy.processing.frequency import frequency_track


def test_legacy_schema_and_rolling_mask():
    x = np.random.default_rng(12).normal(size=6000)
    x[500:600] = np.nan
    d = hilbert_diagnostic(x, 200, PretriggerSettings())
    assert len(d) == 5898
    assert (
        list(d)
        == (
            "time_trace_s envelope_counts phase_midpoint_rad instantaneous_hz_raw "
            "instantaneous_hz_valid instantaneous_hz_smoothed edge_excluded low_envelope "
            "nonpositive_or_nonfinite_frequency envelope_floor_counts"
        ).split()
    )
    assert "".join(dtype.kind for dtype in d.dtypes) == "ffffffbbbf"
    assert d.time_trace_s.iloc[0] == 0.0025
    for part in (d.iloc[:499], d.iloc[499:]):
        v = part.instantaneous_hz_valid
        expected = v.rolling(51, center=True, min_periods=26).median().where(v.notna())
        pd.testing.assert_series_equal(
            part.instantaneous_hz_smoothed, expected, check_names=False
        )


def test_ksc_snapshot():
    tr = Trace(np.random.default_rng(12).normal(size=6000), dict(sampling_rate=200.0))
    d = frequency_track(tr, tr.stats.starttime, 5, 29, noise=(0, 5), band=(1, 40))
    assert len(d) == 21
    keys = "t_s centroid_hz dominant_hz snr_power if_median_hz if_q10_hz if_q90_hz if_weighted_hz if_valid_fraction".split()
    np.testing.assert_allclose(
        d[keys].iloc[0],
        [
            7,
            21.1996088774,
            29.5,
            1.0099384767,
            19.5890507113,
            6.0832491578,
            34.4045843825,
            19.4428198378,
            0.99,
        ],
        rtol=1e-8,
    )
