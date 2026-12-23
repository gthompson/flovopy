"""flovopy.legacy.suds.reader: format detection and the generic reader."""
import gzip
import struct

import numpy as np
import pytest

from flovopy.legacy.suds import (UnknownFormatError, detect_format, read_dmx, read_mux, read_suds,
                                 read_suds_file, read_wva)
from flovopy.tests.test_suds_mux import _file as mux_file, _stationcomp, _tag
from flovopy.tests.test_wva import _file as wva_file


def _dmx():
    from obspy.io.dmx.core import descript_trace_dtypes
    d = np.zeros(1, dtype=descript_trace_dtypes)
    d['network'], d['st_name'], d['component'] = b'unk', b'BUGZ', b'_'
    d['begintime'], d['length'], d['rate'], d['datatype'] = 676866481.778, 600, 100.0, b's'
    data = np.arange(600, dtype='<u2') + 1800
    return _stationcomp('BUGZ', '_') + _tag(7, d.tobytes(), data.tobytes())


def _blob(fmt):
    if fmt == 'mux':
        head, blocks, _ = mux_file()
        return head + b''.join(blocks)
    return _dmx() if fmt == 'dmx' else wva_file()[0]


OWN = {'dmx': read_dmx, 'mux': read_mux, 'wva': read_wva}
FORMATS = sorted(OWN)


def _write(tmp_path, blob, name):
    p = tmp_path / name
    p.write_bytes(blob)
    return p


@pytest.mark.parametrize('fmt', FORMATS)
@pytest.mark.parametrize('name', ['x.DMX', 'x.wvm', 'x.WVA', 'x.001'])
def test_contents_decide_whatever_the_extension(tmp_path, fmt, name):
    p = _write(tmp_path, _blob(fmt), name)
    st, rep = read_suds(p)
    own, _ = OWN[fmt](p)
    assert detect_format(p) == rep['format'] == fmt and rep['format_basis'] == 'contents'
    assert rep['extension_mismatch'] == (name != 'x.001' and name != {
        'dmx': 'x.DMX', 'mux': 'x.wvm', 'wva': 'x.WVA'}[fmt])
    assert len(st) == len(own) > 0
    for a, b in zip(st, own):
        assert a.id == b.id and a.stats.starttime == b.stats.starttime
        np.testing.assert_array_equal(a.data, b.data)


def test_gzipped_mux(tmp_path):
    assert detect_format(_write(tmp_path, gzip.compress(_blob('mux')), 'x.WVZ')) == 'mux'


@pytest.mark.parametrize('name,fmt', [('x.DMX', 'dmx'), ('x.WVM', 'mux')])
def test_extension_used_when_contents_do_not_say(tmp_path, name, fmt):
    p = _write(tmp_path, _stationcomp('BUGZ', '_'), name)         # no waveform structure
    st, rep = read_suds(p)
    assert (rep['format'], rep['format_basis'], len(st)) == (fmt, 'extension', 0)


def test_truncated_first_waveform_structure(tmp_path):
    assert detect_format(_write(tmp_path, _dmx()[:-50], 'x')) == 'dmx'


@pytest.mark.parametrize('blob', [b'', b'hello' * 500, _stationcomp('BUGZ', '_')])
def test_unknown_format(tmp_path, blob):
    p = _write(tmp_path, blob, 'x.dat')
    with pytest.raises(UnknownFormatError):
        read_suds(p)
    assert len(read_suds_file(p)) == 0


def test_resync_on_wva_acts_as_prefix(tmp_path):
    st, rep = read_suds(_write(tmp_path, _blob('wva')[:-100], 'x.WVA'), mode='resync')
    assert rep['method'] == 'prefix' and rep['partial'] and len(st) == 3


@pytest.mark.parametrize('fmt', FORMATS)
def test_read_suds_file_applies_vdap_fixes(tmp_path, fmt):
    p = _write(tmp_path, _blob(fmt), 'x')
    raw, _ = read_suds(p)
    st = read_suds_file(p, defaultnet='XB')
    assert len(st) == len(raw) > 0
    for a, b in zip(st, raw):
        assert a.data.dtype == np.int32 and a.stats.vdap_original_id == b.id
        assert a.stats.network == ('NICA' if fmt == 'mux' else 'XB')
        np.testing.assert_array_equal(a.data, b.data.astype(int) - 2048)
