"""EnhancedSDSClient writes are lossless by default.

Integer data stay integer (STEIM2), gaps are skipped (never filled), flat
traces are kept, day files split exactly at midnight, and merging into an
existing day file preserves every sample.
"""
import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime, read

from flovopy.enhanced.sdsclient import EnhancedSDSClient
from flovopy.core.miniseed_io import integerize_trace, write_mseed

T0 = UTCDateTime(2016, 1, 10)


def _tr(data, start, sr=100.0, cha="HHZ"):
    return Trace(np.asanyarray(data), header=dict(network="NU", station="MASN", location="",
                                               channel=cha, sampling_rate=sr, starttime=start))


def _read_day(client, day, cha="HHZ"):
    path = client.build_sds_filename("NU", "MASN", "", cha, day)
    return path, read(str(path))


def test_int_with_gap_is_skipped_not_filled(tmp_path):
    client = EnhancedSDSClient(tmp_path)
    a = _tr(np.arange(1000, dtype=np.int32) + 20_000_001, T0 + 3600)
    b = _tr(np.arange(1000, dtype=np.int32) - 5, T0 + 7200)
    client.write_stream(Stream([a, b]))
    path, st = _read_day(client, T0)
    st.sort(keys=["starttime"])
    assert len(st) == 2
    for tr, src in zip(st, (a, b)):
        assert tr.data.dtype == np.int32
        assert tr.stats.mseed.encoding == "STEIM2"
        assert tr.stats.starttime == src.stats.starttime
        np.testing.assert_array_equal(tr.data, src.data)   # > 2**24 exact


def test_merge_into_existing_day_file_preserves_samples(tmp_path):
    client = EnhancedSDSClient(tmp_path)
    full = np.random.default_rng(0).integers(-2**27, 2**27, 30000).astype(np.int32)
    first = _tr(full[:20000], T0)
    second = _tr(full[10000:], T0 + 100)          # identical overlap
    client.write_stream(Stream([first]))
    client.write_stream(Stream([second]), merge=True)
    _, st = _read_day(client, T0)
    assert len(st) == 1
    assert st[0].data.dtype == np.int32
    np.testing.assert_array_equal(st[0].data, full)


def test_merge_with_gap_into_existing_keeps_gap(tmp_path):
    client = EnhancedSDSClient(tmp_path)
    client.write_stream(Stream([_tr(np.arange(500, dtype=np.int32), T0)]))
    client.write_stream(Stream([_tr(np.arange(500, dtype=np.int32), T0 + 60)]), merge=True)
    _, st = _read_day(client, T0)
    assert len(st) == 2
    assert sum(tr.stats.npts for tr in st) == 1000
    assert all(tr.data.dtype == np.int32 for tr in st)
    assert not any(np.ma.isMaskedArray(tr.data) for tr in st)


def test_midnight_sample_goes_to_next_day_only(tmp_path):
    client = EnhancedSDSClient(tmp_path)
    start = T0 + 86400 - 1.0                      # 100 samples before midnight
    client.write_stream(Stream([_tr(np.arange(200, dtype=np.int32), start)]))
    _, d1 = _read_day(client, T0)
    _, d2 = _read_day(client, T0 + 86400)
    assert d1[0].stats.npts == 100 and d1[0].data[-1] == 99
    assert d2[0].stats.starttime == T0 + 86400
    assert d2[0].stats.npts == 100 and d2[0].data[0] == 100


def test_integral_floats_written_as_int_steim2(tmp_path):
    client = EnhancedSDSClient(tmp_path)
    client.write_stream(Stream([_tr(np.arange(300, dtype=np.float64) - 150, T0)]))
    _, st = _read_day(client, T0)
    assert st[0].data.dtype == np.int32
    assert st[0].stats.mseed.encoding == "STEIM2"


def test_non_integral_floats_stay_float(tmp_path):
    client = EnhancedSDSClient(tmp_path)
    client.write_stream(Stream([_tr(np.linspace(0, 1, 300, dtype=np.float32), T0)]))
    _, st = _read_day(client, T0)
    assert st[0].stats.mseed.encoding == "FLOAT32"


def test_flat_trace_kept_zero_trace_dropped(tmp_path):
    # A flat non-zero trace is data. A trace of zeros lasting >= 1 s is a gap
    # (zero_run_s rule), so nothing is written for it.
    client = EnhancedSDSClient(tmp_path)
    client.write_stream(Stream([_tr(np.full(400, -3475, dtype=np.int32), T0),
                                _tr(np.zeros(400, dtype=np.int32), T0, cha="HHN")]))
    _, z = _read_day(client, T0)
    assert z[0].stats.npts == 400 and np.all(z[0].data == -3475)
    assert not client.build_sds_filename("NU", "MASN", "", "HHN", T0).exists()


def test_steim2_overflow_falls_back_to_int32(tmp_path):
    data = np.zeros(1000, dtype=np.int32)
    data[500] = 2**31 - 1
    data[501] = -2**31
    out = write_mseed(_tr(data, T0), str(tmp_path / "x.mseed"),
                      fill_value=None, encoding="auto", zero_run_s=None)
    tr = read(out)[0]
    assert tr.stats.mseed.encoding == "INT32"
    np.testing.assert_array_equal(tr.data, data)


def test_legacy_fill_still_available(tmp_path):
    client = EnhancedSDSClient(tmp_path)
    st = Stream([_tr(np.arange(100, dtype=np.int32), T0),
                 _tr(np.arange(100, dtype=np.int32), T0 + 10)])
    client.write_stream(st, merge=True, fill_value=0.0, ensure_float32_data=True,
                        encoding=None)
    _, out = _read_day(client, T0)
    assert len(out) == 1 and out[0].stats.npts == 1100


def test_integerize_trace_rules():
    tr = _tr(np.array([1.0, 2.0, np.nan]), T0)
    integerize_trace(tr)
    assert tr.data.dtype == np.float64            # NaN: untouched
    tr = _tr(np.array([1.0, 2.5]), T0)
    integerize_trace(tr)
    assert tr.data.dtype == np.float64            # non-integral: untouched
    tr = _tr(np.ma.masked_array([1.0, 0.0, 3.0], mask=[0, 1, 0]), T0)
    integerize_trace(tr)
    assert tr.data.dtype == np.int32 and np.ma.count_masked(tr.data) == 1


def test_stage_miniseed_tree_reports_conflicts(tmp_path):
    from flovopy.ingest.miniseed import stage_miniseed_tree
    src = tmp_path / "src"
    src.mkdir()
    base = np.arange(6000, dtype=np.int32)
    _tr(base[:4000], T0).write(str(src / "a.mseed"), format="MSEED")
    _tr(base[2000:], T0 + 20).write(str(src / "b.mseed"), format="MSEED")   # identical overlap
    bad = base[3000:5000].copy()
    bad[100:200] += 7
    _tr(bad, T0 + 30).write(str(src / "c.mseed"), format="MSEED")          # conflicting overlap
    rep = stage_miniseed_tree(src, tmp_path / "sds", verbose=False,
                              conflicts_dir=tmp_path / "conf")
    # the whole 2000-sample overlap of c is reported, not just the 100 differing samples
    assert rep['counts'].get('conflict_samples', 0) == 2000
    assert len(rep['conflicts']) == 1
    saved = rep['conflicts'][0]['saved']
    assert len(saved) >= 1                                   # losing piece kept
    kept = read(saved[0])[0]
    assert kept.data.dtype == np.int32
    st = read(str(EnhancedSDSClient(tmp_path / "sds").build_sds_filename("NU", "MASN", "", "HHZ", T0)))
    assert len(st) == 1 and st[0].stats.npts == 6000 and st[0].data.dtype == np.int32
