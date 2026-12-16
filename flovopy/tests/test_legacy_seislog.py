"""SEISLOG (OS9/QNX) reader: synthetic files built from the os9sei/qnxsei layout,
plus a check against real MVO DSN files and their SEISAN conversions when present."""
import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from flovopy.legacy.seislog import (MVO_Y2K_YEARS, mvo_dsn_seed_id, parse_block_header,
                                    read_seislog, is_seislog)

CHANS = [('STA1', 'SBJZ'), ('STA1', 'SBJN'), ('STA2', 'S JZ')]


def put(buf, a, text):
    """Write text at Fortran column a (1-based)."""
    buf[a - 1:a - 1 + len(text)] = text.encode('latin1')


def make_file(path, start, data, spb=75, variant='os9', y4=False, stamp=None, header_year=None,
              drop_bytes=None):
    """data: (nchan, nblock*spb) int array.  stamp(k) -> datetime for block k."""
    nch, n = data.shape
    nblock = n // spb
    rl = 64 + 4 * spb * nch
    h = bytearray(b' ' * 1024)
    yy = (header_year or start.year) % 100
    put(h, 1, 'TST  ')
    put(h, 17, f'{yy:02d} {start.timetuple().tm_yday:3d} {start.month:2d} {start.day:2d}    '
               f'{start.hour:2d} {start.minute:2d} {start.second + start.microsecond / 1e6:6.3f}')
    put(h, 63, f'{nch:2d}')
    put(h, 65, f'{1 / 75.19:16.7f}')
    put(h, 81, f'{n:8d}')
    put(h, 95, ' 4')
    put(h, 97, '96')
    put(h, 105, f'{rl:8d}')
    for i, (s, c) in enumerate(CHANS[:nch]):
        put(h, 161 + 8 * i, s + c)
    if variant == 'qnx':
        put(h, 897, '2')
    off0 = (1 + 1024 // rl) * rl                 # os9sei: record ib + 1024/rlength
    out = bytearray(h) + bytes(off0 - 1024)
    endian = '<' if variant == 'qnx' else '>'
    for k in range(nblock):
        t = stamp(k) if stamp else start + dt.timedelta(seconds=k)
        yr = f'{t.year:4d}' if y4 else f'{t.year % 100:02d}'
        if variant == 'qnx':
            txt = f'{t.hour:02d} {t.minute:02d} {t.second + t.microsecond / 1e6:6.3f} {t.day:02d} {t.month:02d} {yr}     SET'
        else:
            txt = f'{t.hour:02d}:{t.minute:02d}:{t.second + t.microsecond / 1e6:06.3f} {t.day:02d}/{t.month:02d}/{yr} ' \
                  f'{t.timetuple().tm_yday:03d} A SNC'
        bh = txt.encode().ljust(64, b'\x00')
        blk = data[:, k * spb:(k + 1) * spb].T.astype(endian + 'i4').tobytes()
        out += bh + blk
    if drop_bytes:
        a, b = drop_bytes
        out = out[:a] + out[b:]
    Path(path).write_bytes(bytes(out))
    return rl


class SeislogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.data = rng.integers(-100000, 100000, size=(3, 75 * 40)).astype(np.int32)
        self.t0 = dt.datetime(1997, 7, 1, 12, 51, 0, 40000)

    def tearDown(self):
        self.tmp.cleanup()

    def test_os9_values_rate_and_timing(self):
        p = self.dir / 'a.T'
        make_file(p, self.t0, self.data)
        f = read_seislog(p)
        self.assertEqual(f.variant, 'os9')
        np.testing.assert_array_equal(f.data, self.data)
        tm = f.timing()
        self.assertEqual(tm['clock_class'], 'ok')
        self.assertAlmostEqual(tm['rate_from_blocks'], 75.0)
        self.assertAlmostEqual(tm['rate_header'], 75.19, places=1)
        st = f.to_stream()
        self.assertEqual(len(st), 3)
        self.assertEqual(st[0].stats.sampling_rate, 75.0)
        self.assertEqual(st[0].stats.starttime.datetime, self.t0)
        self.assertEqual(st[2].stats.channel, 'SJZ')
        self.assertEqual(st[2].stats.seislog['component'], 'S JZ')
        self.assertTrue(is_seislog(p))

    def test_qnx_little_endian_y2k_stamps(self):
        p = self.dir / 'q.T'
        t0 = dt.datetime(2002, 3, 4, 5, 6, 7)
        make_file(p, t0, self.data, variant='qnx', y4=True)
        f = read_seislog(p)
        self.assertEqual(f.variant, 'qnx')
        np.testing.assert_array_equal(f.data, self.data)
        self.assertEqual(f.block_times[3], t0 + dt.timedelta(seconds=3))
        self.assertEqual(f.timing()['clock_status'], ['SET'])
        self.assertAlmostEqual(f.qnxsei_rate(), 75.0)

    def test_lost_chunk_resynchronised(self):
        p = self.dir / 'lost.T'
        rl = 64 + 4 * 75 * 3
        # remove the tail of block 10 and all of blocks 11-14 (block 15 survives intact)
        off0 = (1 + 1024 // rl) * rl
        make_file(p, self.t0, self.data, drop_bytes=(off0 + rl * 10 + 500, off0 + rl * 15))
        f = read_seislog(p)
        self.assertEqual(f.physical_breaks, [10])
        self.assertEqual(f.dropped_piece_sizes, {500: 1})
        self.assertEqual(f.nblock, 35)
        np.testing.assert_array_equal(f.data[:, :750], self.data[:, :750])
        np.testing.assert_array_equal(f.data[:, 750:], self.data[:, 75 * 15:])
        st = f.to_stream()
        self.assertEqual(len(st), 6)
        self.assertEqual(st[1].stats.starttime.datetime, self.t0 + dt.timedelta(seconds=15))
        self.assertEqual(f.timing()['clock_class'], 'jump')
        with self.assertRaises(Exception):
            f.to_stream(mode='header')

    def test_jitter_is_not_a_gap(self):
        p = self.dir / 'jit.T'
        jumps = {5, 6, 20}
        make_file(p, self.t0, self.data,
                  stamp=lambda k: self.t0 + dt.timedelta(seconds=k + (1 if k in jumps else 0)))
        f = read_seislog(p)
        tm = f.timing()
        self.assertEqual(tm['clock_class'], 'jitter')
        self.assertEqual(tm['jitter_blocks'], 3)
        self.assertEqual(f.block_segments(), [(0, 40)])
        self.assertEqual(len(f.to_stream(mode='blocks')), 3)

    def test_drift_and_mvo_y2k(self):
        p = self.dir / 'y2k.T'
        t0 = dt.datetime(1993, 1, 5, 13, 14, 50, 40000)
        make_file(p, t0, self.data, stamp=lambda k: t0 + dt.timedelta(seconds=k // 2))
        f = read_seislog(p)
        self.assertEqual(f.header['year'], 1993)
        self.assertEqual(f.timing()['clock_class'], 'drift')
        g = read_seislog(p, year_map=MVO_Y2K_YEARS)
        self.assertEqual(g.year_correction, 8)
        self.assertEqual(g.header['starttime'], t0.replace(year=2001))
        self.assertEqual(g.block_times[0].year, 2001)

    def test_block_header_parsing(self):
        t, _, s = parse_block_header(b'12:51:00.040 01/07/97 182 A SNC')
        self.assertEqual(t, dt.datetime(1997, 7, 1, 12, 51, 0, 40000))
        t, _, s = parse_block_header(b'23:43:14.040 28/02/2001 059 C')
        self.assertEqual(t, dt.datetime(2001, 2, 28, 23, 43, 14, 40000))
        t, _, s = parse_block_header(b'24:60:67107.039 31/00/91 365 A SNC')
        self.assertIsNone(t)

    def test_mvo_ids(self):
        self.assertEqual(mvo_dsn_seed_id('MBGH', 'SBJZ'), 'MV.MBGH..BHZ')
        self.assertEqual(mvo_dsn_seed_id('MBWH', 'S JA'), 'MV.MBWH..SHA')
        self.assertIsNone(mvo_dsn_seed_id('DUMM', 'S JZ'))
        self.assertIsNone(mvo_dsn_seed_id('MBLG', 'DUMM'))


REAL = Path('/home/thompsong/work/PROJECTS/MASTERING/seislog/WAV/DSNC_')


@unittest.skipUnless((REAL / '1997/07/9707_01_1251_00T.MVO_18_C').exists(), 'MVO DSN originals not present')
class RealMVOTests(unittest.TestCase):
    def test_equals_seisan_conversion(self):
        from obspy import read
        for t, s in [('1997/07/9707_01_1251_00T.MVO_18_C', '1997/07/1997-07-01-1251-00S.MVO___018'),
                     ('2000/05/0005_01_0016_50T.MVO_19_C', '2000/05/2000-05-01-0016-50S.MVO___019')]:
            f = read_seislog(REAL / t)
            st = read(str(REAL / s), format='SEISAN')
            self.assertEqual(len(st), f.header['nchan'])
            for i, tr in enumerate(st):
                np.testing.assert_array_equal(tr.data, f.data[i])
            self.assertEqual(f.timing()['rate_from_blocks'], 75.0)

    def test_mvo_y2k_file_equals_corrected_copy(self):
        a = read_seislog(REAL / '1993/01/9301_05_1314_50T.MVO_19_C', year_map=MVO_Y2K_YEARS)
        b = read_seislog(REAL / '2001/01/0101_05_1314_50T.MVO_19_C')
        self.assertEqual(a.header['starttime'], b.header['starttime'])
        np.testing.assert_array_equal(a.data, b.data)


if __name__ == '__main__':
    unittest.main()
