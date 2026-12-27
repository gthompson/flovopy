"""Runs of exact zeros >= 1 s and NaN samples are written as gaps, not data."""
import numpy as np
from obspy import Stream, Trace, UTCDateTime, read

from flovopy.core.gaputils import mask_zero_runs
from flovopy.core.miniseed_io import write_mseed

T0 = UTCDateTime(2005, 2, 1)


def _tr(data, sr=100.0, cha="BHZ"):
    return Trace(np.asanyarray(data), header=dict(network="MV", station="MBBY", location="",
                                               channel=cha, sampling_rate=sr, starttime=T0))


def _noise(n, seed=0):
    return np.random.default_rng(seed).integers(-500, 500, n).astype(np.int32) | 1   # never 0


def test_one_second_dropout_becomes_gap(tmp_path):
    d = _noise(3000)
    d[1000:1100] = 0                       # exactly 1.00 s, like MVO Earthworm dropouts
    out = write_mseed(_tr(d), str(tmp_path / "x.mseed"))
    st = read(out); st.sort(keys=["starttime"])
    assert len(st) == 2
    assert st[0].stats.npts == 1000 and st[1].stats.npts == 1900
    assert st[1].stats.starttime == T0 + 11.0
    assert all(tr.data.dtype == np.int32 and tr.stats.mseed.encoding == "STEIM2" for tr in st)
    np.testing.assert_array_equal(st[1].data, d[1100:])


def test_short_zero_run_is_kept(tmp_path):
    d = _noise(3000)
    d[1000:1099] = 0                       # 0.99 s: data
    out = write_mseed(_tr(d), str(tmp_path / "x.mseed"))
    st = read(out)
    assert len(st) == 1
    np.testing.assert_array_equal(st[0].data, d)


def test_nan_runs_become_gaps_and_float_counts_become_int(tmp_path):
    d = _noise(3000).astype(np.float32)
    d[500:503] = np.nan                    # NaN of any length is a gap
    d[2000:2150] = 0.0                     # zero-fill from an earlier merge
    out = write_mseed(_tr(d), str(tmp_path / "x.mseed"))
    st = read(out); st.sort(keys=["starttime"])
    assert [tr.stats.npts for tr in st] == [500, 1497, 850]
    assert all(tr.data.dtype == np.int32 for tr in st)


def test_slow_channels_untouched(tmp_path):
    d = np.zeros(600, dtype=np.int32); d[::7] = 3          # 1 Hz, repeats are real
    m = mask_zero_runs(_tr(d, sr=1.0, cha="LDO"))
    assert not np.ma.isMaskedArray(m.data)


def test_all_zero_trace_not_written(tmp_path):
    assert write_mseed(_tr(np.zeros(500, np.int32)), str(tmp_path / "x.mseed")) is None


def test_rule_can_be_disabled(tmp_path):
    d = _noise(1000); d[100:400] = 0
    out = write_mseed(_tr(d), str(tmp_path / "x.mseed"), zero_run_s=None)
    st = read(out)
    assert len(st) == 1
    np.testing.assert_array_equal(st[0].data, d)


def test_stream_with_existing_gap_and_dropout(tmp_path):
    a = _tr(_noise(1000, 1)); b = _tr(_noise(1000, 2)); b.stats.starttime = T0 + 20
    b.data[400:600] = 0
    st = Stream([a, b]); st.merge()        # masked gap between a and b
    out = write_mseed(st, str(tmp_path / "x.mseed"))
    got = read(out)
    assert len(got) == 3 and sum(tr.stats.npts for tr in got) == 1800
