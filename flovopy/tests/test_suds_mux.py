"""flovopy.legacy.suds.mux: multiplexed PC-SUDS (WVI/WVZ) reader."""
import gzip
import struct

import numpy as np
import pytest

from flovopy.legacy.suds.mux import MUXDefectError, read_mux

RATE = 100.16026
BS = 256
T0 = 946904134.7397444
STAS = ['TIME', 'MOCN', 'SCRN']


def _tag(kind, body, data=b''):
    return struct.pack('<cchii', b'S', b'6', kind, len(body), len(data)) + body + data


def _stationcomp(sta, comp):
    body = b'NICA' + sta.encode().ljust(5, b'\x00') + comp.encode()
    return _tag(5, body.ljust(76, b'\x00'))


def _block(k, nch, rng, t=None):
    t = T0 + k * BS / RATE if t is None else t
    hdr = struct.pack('<4sdhhfcchii', b'NICA', t, 0, nch, RATE, b's', b'_', 2048, -32767, BS)
    data = rng.integers(0, 4096, size=(nch, BS)).astype('<u2')
    return _tag(6, hdr, data.tobytes()), data


def _file(nblocks=6, seed=0):
    rng = np.random.default_rng(seed)
    head = _tag(28, b'xeINETER-NIC'.ljust(24, b'\x00'))
    head += b''.join(_stationcomp(s, 't' if s == 'TIME' else 'z') for s in STAS)
    blocks, arrays = [], []
    for k in range(nblocks):
        b, a = _block(k, len(STAS), rng)
        blocks.append(b)
        arrays.append(a)
    return head, blocks, arrays


def _write(tmp_path, blob, name='x.WVI'):
    p = tmp_path / name
    p.write_bytes(blob)
    return p


def test_clean_file_decodes_channel_major(tmp_path):
    head, blocks, arrays = _file()
    st, rep = read_mux(_write(tmp_path, head + b''.join(blocks)))
    assert not rep['partial'] and rep['contiguous_runs'] == 1
    assert [tr.id for tr in st] == ['NICA.TIME..t', 'NICA.MOCN..z', 'NICA.SCRN..z']
    for k, tr in enumerate(st):
        np.testing.assert_array_equal(tr.data, np.concatenate([a[k] for a in arrays]))
        assert tr.stats.starttime.timestamp == pytest.approx(T0, abs=1e-6)
        assert tr.stats.sampling_rate == pytest.approx(RATE, rel=1e-6)


def test_trailing_junk_strict_raises_prefix_keeps_blocks(tmp_path):
    head, blocks, arrays = _file()
    p = _write(tmp_path, head + b''.join(blocks) + b'\x00\x01junk' * 5)
    with pytest.raises(MUXDefectError):
        read_mux(p)
    st, rep = read_mux(p, mode='prefix')
    assert rep['partial'] and rep['guard_blocks_dropped'] == 1
    assert st[1].stats.npts == 5 * BS                 # last block guarded
    np.testing.assert_array_equal(st[1].data, np.concatenate([a[1] for a in arrays[:5]]))
    st, rep = read_mux(p, mode='prefix', guard_block=False)
    assert st[1].stats.npts == 6 * BS


def test_midfile_damage_resync_leaves_gap(tmp_path):
    head, blocks, arrays = _file(nblocks=8)
    damaged = blocks[3][:100] + b'\xff\xfe\xfd' + blocks[3][100:]   # bytes inserted in block 3
    p = _write(tmp_path, head + b''.join(blocks[:3]) + damaged + b''.join(blocks[4:]))
    st, rep = read_mux(p, mode='resync')
    assert rep['defects'] and rep['contiguous_runs'] == 2
    # the defect is detected after block 3 (whose data hold the inserted bytes);
    # the guard drops block 3, so blocks 0-2 and 4-7 remain, with a gap between
    tz = st.select(station='MOCN')
    assert [tr.stats.npts for tr in tz] == [3 * BS, 4 * BS]
    np.testing.assert_array_equal(tz[0].data, np.concatenate([a[1] for a in arrays[:3]]))
    assert tz[1].stats.starttime.timestamp == pytest.approx(T0 + 4 * BS / RATE, abs=1e-6)
    np.testing.assert_array_equal(tz[1].data, np.concatenate([a[1] for a in arrays[4:]]))
    st0, _ = read_mux(p, mode='prefix')
    assert st0.select(station='MOCN')[0].stats.npts == 3 * BS


def test_gzip_and_truncated_gzip(tmp_path):
    head, blocks, arrays = _file()
    blob = head + b''.join(blocks)
    st, rep = read_mux(_write(tmp_path, gzip.compress(blob), 'x.WVZ'))
    assert rep['gzip'] and not rep['partial'] and st[0].stats.npts == 6 * BS
    cut = gzip.compress(blob)[:-2000]
    with pytest.raises(MUXDefectError):
        read_mux(_write(tmp_path, cut, 'y.WVZ'))
    st, rep = read_mux(_write(tmp_path, cut, 'y.WVZ'), mode='resync')
    assert rep['partial'] and 0 < st[0].stats.npts < 6 * BS
    n = st[0].stats.npts
    np.testing.assert_array_equal(st[0].data, np.concatenate([a[0] for a in arrays])[:n])


def test_overwritten_header_start_infer_timing(tmp_path):
    head, blocks, arrays = _file(nblocks=8)
    rng = np.random.default_rng(9)
    junk = lambda b: rng.integers(0, 256, 22, dtype=np.uint8).tobytes() + b[22:]
    damaged = blocks[:3] + [junk(blocks[3]), junk(blocks[4])] + blocks[5:]
    p = _write(tmp_path, head + b''.join(damaged))
    with pytest.raises(MUXDefectError):
        read_mux(p)
    st, rep = read_mux(p, infer_timing=True)        # strict: repaired headers are not defects
    assert not rep['defects'] and rep['inferred_blocks_used'] == 2 and rep['contiguous_runs'] == 3
    tz = st.select(station='MOCN')
    assert [tr.stats.npts for tr in tz] == [3 * BS, 2 * BS, 3 * BS]
    assert [tr.stats.mux.timing_inferred for tr in tz] == [False, True, False]
    assert tz[1].stats.starttime.timestamp == pytest.approx(T0 + 3 * BS / RATE, abs=1e-6)
    np.testing.assert_array_equal(np.concatenate([tr.data for tr in tz]),
                                  np.concatenate([a[1] for a in arrays]))
    # a block not at the expected position, or with a different header tail, is not accepted
    bad = bytearray(blocks[3]); bad[40] ^= 0xFF               # blocksize byte
    p2 = _write(tmp_path, head + b''.join(blocks[:3]) + junk(bytes(bad)) + b''.join(blocks[4:]), 'y.WVI')
    _, rep2 = read_mux(p2, mode='resync', infer_timing=True)
    assert rep2['inferred_blocks_used'] == 0 and rep2['defects']


def test_sample_range_rejects_garbage_block(tmp_path):
    head, blocks, arrays = _file(nblocks=6)
    bad = bytearray(blocks[2]); bad[-2:] = b'\xff\xff'        # one sample = 65535
    p = _write(tmp_path, head + b''.join(blocks[:2]) + bytes(bad) + b''.join(blocks[3:]))
    st, rep = read_mux(p)                                     # no range check: accepted
    assert not rep['defects'] and st[0].stats.npts == 6 * BS
    st, rep = read_mux(p, mode='resync', sample_range=(0, 4095), guard_block=False)
    assert rep['defects'][0]['reason'].endswith('samples out of range')
    assert [tr.stats.npts for tr in st.select(station='MOCN')] == [2 * BS, 3 * BS]
