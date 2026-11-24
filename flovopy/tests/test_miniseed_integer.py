"""write_mseed stores integer-valued float data (raw counts) as int32 STEIM2."""
import numpy as np
from obspy import Stream, Trace, UTCDateTime, read

from flovopy.core.miniseed_io import integer_valued_to_int32, write_mseed


def _tr(data, sta='AAA'):
    return Trace(np.asarray(data), header=dict(network='XB', station=sta, channel='EHZ',
                                               starttime=UTCDateTime(1991, 6, 1), sampling_rate=100.0))


def _written(tmp_path, st, **kw):
    path = write_mseed(st, str(tmp_path / 'x.mseed'), **kw)
    return read(path, details=True)


def test_integer_valued_floats_become_steim2(tmp_path):
    counts = np.array([-2048, -1, 0, 1, 2047], dtype=np.float32)
    st = Stream([_tr(counts), _tr(counts.astype(np.float64), 'BBB')])
    out = _written(tmp_path, st)
    for tr in out:
        assert tr.stats.mseed.encoding == 'STEIM2' and tr.data.dtype == np.int32
        assert tr.data.tolist() == counts.astype(int).tolist()


def test_real_floats_stay_float(tmp_path):
    out = _written(tmp_path, Stream([_tr(np.array([0.5, 1.0, 2.0], dtype=np.float32))]))
    assert out[0].stats.mseed.encoding == 'FLOAT32'


def test_float_encoding_or_opt_out_keeps_float(tmp_path):
    counts = np.arange(5, dtype=np.float32)
    assert _written(tmp_path, Stream([_tr(counts)]), encoding='FLOAT32')[0].stats.mseed.encoding == 'FLOAT32'
    assert _written(tmp_path, Stream([_tr(counts)]), integer_if_exact=False)[0].stats.mseed.encoding == 'FLOAT32'


def test_helper_reports_and_limits():
    st = Stream([_tr(np.array([1.0, 2.0])), _tr(np.array([1.0, np.nan]), 'BBB'),
                 _tr(np.array([0.0, 3e9]), 'CCC'), _tr(np.array([1, 2], dtype=np.int32), 'DDD')])
    out, converted = integer_valued_to_int32(st)
    assert converted == ['XB.AAA..EHZ']
    assert [tr.data.dtype.kind for tr in out] == ['i', 'f', 'f', 'i']
    assert st[0].data.dtype.kind == 'f'  # input unchanged
