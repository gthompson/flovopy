"""flovopy.legacy.suds.wva: pre-SUDS multiplexed event files, on synthetic data."""
import struct

import numpy as np
import pytest
from obspy import UTCDateTime

from flovopy.legacy.suds import MUXDefectError, WVADefectError, is_wva, read_mux, read_wva

RATE = 3125 / 31
BS = 512
NAMES = ['XXXX', 'BUGZ', 'PPOE', 'PIEZ'] + ['XXXX'] * 12
GAINS = [1] + [4] * 15
FLAGS = [0, 1, 0, 1] + [0] * 12
START, TRIGGER = 676866481, 676866492


def _file(nblocks=3, names=NAMES, seed=0):
    n = len(names)
    head = bytearray(1024)
    struct.pack_into('<HHHf', head, 0, 255, BS, n, RATE)
    struct.pack_into('<%dH' % n, head, 10, *range(n))
    struct.pack_into('<%dH' % n, head, 42, *GAINS)
    struct.pack_into('<%dH' % n, head, 74, *FLAGS)
    for k, s in enumerate(names):
        head[138 + 24 * k:142 + 24 * k] = s.encode()
        struct.pack_into('<H', head, 148 + 24 * k, k)
    struct.pack_into('<iHhh', head, 522, TRIGGER, 355, 480, 1)
    struct.pack_into('<iHhh', head, 532, START, 778, 480, 1)
    data = np.random.default_rng(seed).integers(0, 4096, (nblocks, n, BS)).astype('<u2')
    return bytes(head) + data.tobytes(), data


def _write(tmp_path, blob):
    p = tmp_path / 'x.WVA'
    p.write_bytes(blob)
    return p


def test_demultiplexes_named_channels(tmp_path):
    blob, data = _file()
    p = _write(tmp_path, blob)
    st, rep = read_wva(p)
    assert is_wva(p) and not rep['partial'] and rep['blocks_used'] == 3
    assert [tr.id for tr in st] == ['unk.BUGZ.._', 'unk.PPOE.._', 'unk.PIEZ.._']
    for tr in st:
        np.testing.assert_array_equal(tr.data, data[:, tr.stats.wva.channel_number].ravel())
        assert tr.data.dtype == np.uint16
        assert tr.stats.starttime == UTCDateTime(START) + 0.778
        assert tr.stats.sampling_rate == pytest.approx(RATE, rel=1e-6)


def test_header_times_and_zone(tmp_path):
    w = read_wva(_write(tmp_path, _file()[0]))[0][0].stats.wva
    assert w.trigger_time == UTCDateTime(TRIGGER) + 0.355
    assert w.timezone_minutes_west == 480 and w.dst is True
    assert w.pc_clock_start == UTCDateTime(START) + 0.778 - 7 * 3600


@pytest.mark.parametrize('utc, hours', [
    ('1991-04-07T09:59:59', 8), ('1991-04-07T10:00:00', 7),
    ('1991-10-27T08:59:59', 7), ('1991-10-27T09:00:00', 8), ('1991-12-05T00:00:00', 8)])
def test_pc_clock_follows_us_daylight_rule(tmp_path, utc, hours):
    blob = bytearray(_file()[0])
    struct.pack_into('<iHhh', blob, 532, int(UTCDateTime(utc).timestamp), 0, 480, 1)
    w = read_wva(_write(tmp_path, bytes(blob)))[0][0].stats.wva
    assert w.pc_clock_start == UTCDateTime(utc) - hours * 3600


def test_unused_channels_have_distinct_ids(tmp_path):
    st, _ = read_wva(_write(tmp_path, _file()[0]), keep_unused=True)
    assert len({tr.id for tr in st}) == 16
    assert [tr.stats.wva.gain for tr in st] == GAINS
    assert [tr.stats.wva.trigger_flag for tr in st] == FLAGS


def test_truncated_file(tmp_path):
    blob, data = _file()
    p = _write(tmp_path, blob[:-100])
    with pytest.raises(WVADefectError, match='incomplete last block'):
        read_wva(p)
    st, rep = read_wva(p, mode='prefix')
    assert rep['partial'] and rep['blocks_used'] == 2
    np.testing.assert_array_equal(st[0].data, data[:2, 1].ravel())


def test_header_only_file(tmp_path):
    p = _write(tmp_path, _file()[0][:1024])
    with pytest.raises(WVADefectError, match='no samples'):
        read_wva(p)
    st, rep = read_wva(p, mode='prefix')
    assert len(st) == 0 and rep['partial']


@pytest.mark.parametrize('blob', [b'', b'S6' + bytes(2000), bytes(2000)])
def test_other_formats_are_rejected(tmp_path, blob):
    p = _write(tmp_path, blob)
    assert not is_wva(p)
    with pytest.raises(WVADefectError, match='not a WVA file'):
        read_wva(p, mode='prefix')


def test_suds_reader_rejects_wva(tmp_path):
    with pytest.raises(MUXDefectError):
        read_mux(_write(tmp_path, _file()[0]))
