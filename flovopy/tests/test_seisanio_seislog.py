"""SEISLOG (OS9/QNX) reader: synthetic files built from the os9sei/qnxsei layout,
plus a check against real MVO DSN files and their SEISAN conversions when present."""
import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from flovopy.seisanio.seislog import (MVO_Y2K_YEARS, mvo_dsn_seed_id, parse_block_header,
                                      read_seislog, is_seislog, seislog_to_wavfile)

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

    def test_clock_anchor_corrects_header(self):
        # header written 1 s late; block clock right (with jitter)
        p = self.dir / 'late.T'
        make_file(p, self.t0 + dt.timedelta(seconds=1), self.data,
                  stamp=lambda k: self.t0 + dt.timedelta(seconds=k + (1 if k in (3, 17) else 0)))
        f = read_seislog(p)
        st = f.to_stream()
        self.assertEqual(st[0].stats.starttime.datetime, self.t0)
        self.assertEqual(f.anchor_shift_s, -1.0)
        st = f.to_stream(anchor='header')
        self.assertEqual(st[0].stats.starttime.datetime, self.t0 + dt.timedelta(seconds=1))

    def test_drift_keeps_header_time(self):
        p = self.dir / 'drift.T'
        make_file(p, self.t0, self.data, stamp=lambda k: self.t0 + dt.timedelta(seconds=k // 2))
        f = read_seislog(p)
        self.assertEqual(f.to_stream()[0].stats.starttime.datetime, self.t0)
        self.assertEqual(f.anchor_shift_s, 0.0)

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

    def test_mvo_y2k_block_stamps_mapped_on_their_own(self):
        # header already corrected to 2001, block stamps still 1993
        p = self.dir / 'hdrfixed.T'
        t0 = dt.datetime(2001, 2, 6, 20, 3, 14, 40000)
        make_file(p, t0, self.data, stamp=lambda k: t0.replace(year=1993) + dt.timedelta(seconds=k))
        g = read_seislog(p, year_map=MVO_Y2K_YEARS)
        self.assertEqual(g.year_correction, 0)
        self.assertEqual(g.block_times[0], t0)
        self.assertEqual(g.timing()['clock_class'], 'ok')

    def test_fill_blocks_dropped(self):
        # recorder left the end unwritten: blocks 30-39 are ASCII 'l', and the last
        # 10 frames of block 29 run into the fill
        p = self.dir / 'fill.T'
        rl = make_file(p, self.t0, self.data)
        raw = bytearray(p.read_bytes())
        off0 = (1 + 1024 // rl) * rl
        o29 = off0 + 29 * rl
        nb = 4 * 3 * 10
        raw[o29 + rl - nb:o29 + rl] = b'l' * nb
        raw[off0 + 30 * rl:] = b'l' * (10 * rl)
        p.write_bytes(bytes(raw))
        f = read_seislog(p)
        self.assertEqual(f.fill_blocks, list(range(29, 40)))
        self.assertEqual(f.nblock, 29)
        st = f.to_stream()
        self.assertEqual(len(st), 3)
        self.assertNotIn(0x6C6C6C6C, st[0].data)

    def test_short_live_run_before_stale_buffer(self):
        # 5 live blocks, then a buffer stamped two days earlier
        p = self.dir / 'stale5.T'
        old = self.t0 - dt.timedelta(days=2)
        make_file(p, self.t0, self.data,
                  stamp=lambda k: self.t0 + dt.timedelta(seconds=k) if k < 5 else old + dt.timedelta(seconds=k))
        f = read_seislog(p)
        self.assertEqual(f.timing()['clock_class'], 'jump')
        self.assertEqual(f.block_segments(), [(0, 5), (5, 40)])
        st = f.to_stream(mode='blocks')
        self.assertEqual(st[0].stats.starttime.datetime, self.t0)
        self.assertEqual(st[1].stats.starttime.datetime, old + dt.timedelta(seconds=5))

    def test_block_of_other_channel_count_dropped(self):
        # a 4-channel block spliced into a 3-channel file must not be read with 3 channels
        p = self.dir / 'foreign.T'
        rl = make_file(p, self.t0, self.data)
        raw = bytearray(p.read_bytes())
        off0 = (1 + 1024 // rl) * rl
        q = self.dir / 'four.T'
        d4 = np.vstack([self.data, self.data[:1]])
        import flovopy.tests.test_seisanio_seislog as T
        saved = T.CHANS
        T.CHANS = CHANS + [('STA3', 'S JZ')]
        rl4 = make_file(q, self.t0 - dt.timedelta(days=3), d4)
        T.CHANS = saved
        raw4 = q.read_bytes()
        off4 = (1 + 1024 // rl4) * rl4
        blk4 = raw4[off4:off4 + rl4]
        cut = off0 + 20 * rl
        p.write_bytes(bytes(raw[:cut]) + blk4 + bytes(raw[cut:]))
        f = read_seislog(p)
        self.assertEqual(f.nblock, 40)
        self.assertEqual(f.dropped_piece_sizes, {rl4: 1})
        np.testing.assert_array_equal(f.data, self.data)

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


class SeislogToWavfileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        rng = np.random.default_rng(1)
        self.data = rng.integers(-100000, 100000, size=(3, 75 * 40)).astype(np.int32)
        self.t0 = dt.datetime(1993, 7, 1, 12, 51, 0, 40000)   # MVO Y2K: really 2001
        self.out = self.dir / 'WAV'

    def tearDown(self):
        self.tmp.cleanup()

    def convert(self, p, **kw):
        kw = dict(dict(year_map=MVO_Y2K_YEARS, seed_id=mvo_dsn_seed_id, network='MV'), **kw)
        return seislog_to_wavfile(p, self.out, 'MVO', **kw)

    def test_writes_seisan_named_miniseed(self):
        from obspy import read
        p = self.dir / 'a.T'
        make_file(p, self.t0, self.data)
        r = self.convert(p)
        self.assertEqual(Path(r['path']), self.out / '2001/07/2001-07-01-1251-00M.MVO___003')
        self.assertEqual(r['unmapped'], [])
        self.assertEqual(r['notes'], [])
        st = read(r['path'])
        got = {tr.id: tr for tr in st}
        for i, sid in enumerate(['MV.STA1..BHZ', 'MV.STA1..BHN', 'MV.STA2..SHZ']):
            np.testing.assert_array_equal(got[sid].data, self.data[i])
            self.assertEqual(got[sid].stats.sampling_rate, 75.0)
        self.assertEqual(len(st), 3)
        # an existing file is kept
        mtime = os.path.getmtime(r['path'])
        self.assertEqual(self.convert(p)['path'], r['path'])
        self.assertEqual(os.path.getmtime(r['path']), mtime)

    def test_unmapped_channels_keep_seislog_codes(self):
        from obspy import read
        p = self.dir / 'u.T'
        make_file(p, self.t0, self.data)
        r = self.convert(p, seed_id=lambda s, c: None if s == 'STA2' else mvo_dsn_seed_id(s, c))
        self.assertEqual(r['unmapped'], ['STA2:S JZ'])
        self.assertIn('MV.STA2..SJZ', [tr.id for tr in read(r['path'])])

    def test_segments_written_unmerged_and_named_from_header(self):
        from obspy import read
        p = self.dir / 'lost.T'
        rl = 64 + 4 * 75 * 3
        off0 = (1 + 1024 // rl) * rl
        make_file(p, self.t0, self.data, drop_bytes=(off0 + rl * 10 + 500, off0 + rl * 15))
        r = self.convert(p)
        self.assertEqual(Path(r['path']).name, '2001-07-01-1251-00M.MVO___003')
        self.assertIn('6 segments for 3 channels, written unmerged', r['notes'])
        st = read(r['path'])
        self.assertEqual(len(st), 6)
        self.assertEqual(sum(tr.stats.npts for tr in st), 3 * 75 * 35)

    def test_int32_when_steim2_cannot_encode(self):
        from obspy import read
        p = self.dir / 'big.T'
        data = self.data.copy()
        data[0, ::2] = 2 ** 30              # steps of 2**30: more than Steim2's 30 bits
        data[0, 1::2] = 0
        make_file(p, self.t0, data)
        r = self.convert(p)
        self.assertIn('INT32 encoding (Steim2 could not encode it)', r['notes'])
        st = read(r['path'])
        self.assertEqual(st[0].stats.mseed.encoding, 'INT32')
        got = {tr.id: tr.data for tr in st}
        np.testing.assert_array_equal(got['MV.STA1..BHZ'], data[0])
        np.testing.assert_array_equal(got['MV.STA1..BHN'], data[1])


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

    def test_clock_anchor_joins_consecutive_files(self):
        # header of the first file is 1 s late; with the block clock the files join exactly
        a = read_seislog(REAL / '1997/10/9710_02_1524_27T.MVO_18_C')
        b = read_seislog(REAL / '1997/10/9710_02_1544_26T.MVO_18_C')
        ta, tb = a.to_stream(), b.to_stream()
        self.assertEqual(a.anchor_shift_s, -1.0)
        self.assertAlmostEqual(tb[0].stats.starttime - ta[0].stats.endtime, 1 / 75, places=6)
        ha = a.to_stream(anchor='header')
        self.assertAlmostEqual(tb[0].stats.starttime - ha[0].stats.endtime, 1 / 75 - 1, places=6)

    def test_mvo_y2k_file_equals_corrected_copy(self):
        a = read_seislog(REAL / '1993/01/9301_05_1314_50T.MVO_19_C', year_map=MVO_Y2K_YEARS)
        b = read_seislog(REAL / '2001/01/0101_05_1314_50T.MVO_19_C')
        self.assertEqual(a.header['starttime'], b.header['starttime'])
        np.testing.assert_array_equal(a.data, b.data)


if __name__ == '__main__':
    unittest.main()
