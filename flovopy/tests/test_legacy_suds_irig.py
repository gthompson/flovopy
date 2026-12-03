"""flovopy.legacy.suds.irig on synthetic IRIG channels."""
import unittest
import numpy as np
from obspy import Stream, Trace, UTCDateTime
from flovopy.legacy.suds.irig import (apply_irig_corrections, check_irig, decode_irig_frames,
                                       irig_groups, minute_tick_offsets)

SR = 100.0
SECONDS = ([1, 2, 3, 4, 6, 7, 8], [1, 2, 4, 8, 10, 20, 40])
MINUTES = ([10, 11, 12, 13, 15, 16, 17], [1, 2, 4, 8, 10, 20, 40])
HOURS = ([20, 21, 22, 23, 25, 26], [1, 2, 4, 8, 10, 20])
DOY = ([30, 31, 32, 33, 35, 36, 37, 38, 40, 41], [1, 2, 4, 8, 10, 20, 40, 80, 100, 200])


def bcd_bits(value, field):
    idx, weights = field
    bits = {}
    for i, w in sorted(zip(idx, weights), key=lambda x: -x[1]):
        bits[i] = 1 if value >= w else 0
        value -= w * bits[i]
    return bits


def full_code(header_start, offset, seconds=60.0, station='IRIG'):
    """IRIG-E-like channel whose header clock is `offset` s ahead of true time."""
    n = int(seconds * SR)
    t_true = header_start.timestamp - offset + np.arange(n) / SR
    data = np.zeros(n, dtype=np.int32)
    frame0 = np.floor(t_true[0] / 10) * 10 - 10
    for F in np.arange(frame0, t_true[-1] + 10, 10.0):
        t = UTCDateTime(F)
        bits = {}
        for value, field in ((t.second, SECONDS), (t.minute, MINUTES), (t.hour, HOURS), (t.julday, DOY)):
            bits.update(bcd_bits(value, field))
        for k in range(100):
            width = 0.08 if k == 0 or k % 10 == 9 else (0.05 if bits.get(k) == 1 else 0.02)
            on = (t_true >= F + 0.1 * k) & (t_true < F + 0.1 * k + width)
            data[on] = 4000
    return Trace(data=data, header=dict(station=station, sampling_rate=SR, starttime=header_start))


def ticks(header_start, offset, seconds=130.0):
    """Minute-tick channel: 0.2 s pulse every 10 s, 0.43 s pulse on the minute."""
    n = int(seconds * SR)
    t_true = header_start.timestamp - offset + np.arange(n) / SR
    phase = np.mod(t_true, 10.0)
    data = np.where(phase < 0.2, 3000, 0).astype(np.int32)
    data[np.mod(t_true, 60.0) < 0.43] = 3000
    return Trace(data=data, header=dict(station='IRIG', sampling_rate=SR, starttime=header_start))


def seis(station, start, seconds=60.0):
    rng = np.random.default_rng(len(station))
    return Trace(data=rng.integers(-50, 50, int(seconds * SR)).astype(np.int32),
                 header=dict(station=station, sampling_rate=SR, starttime=start))


T0 = UTCDateTime('2014-07-10T02:36:03.2')


class IrigTests(unittest.TestCase):
    def test_decode_full_code_offsets(self):
        for off in (0.0, 0.45, -2.18, -18000.0):
            frames = decode_irig_frames(full_code(T0, off))
            self.assertGreaterEqual(len(frames), 4)
            self.assertTrue(all(abs(f[2] - off) < 0.02 for f in frames), (off, [f[2] for f in frames]))

    def test_year_boundary(self):
        start = UTCDateTime('2006-01-01T00:00:05')       # header in January, IRIG still in December
        frames = decode_irig_frames(full_code(start, 30.0))
        self.assertTrue(frames)
        self.assertTrue(all(abs(f[2] - 30.0) < 0.02 for f in frames))
        self.assertEqual(frames[0][0].year, 2005)

    def test_minute_ticks_mod60(self):
        m = minute_tick_offsets(ticks(T0, 7.3))
        self.assertTrue(m.size >= 2 and np.allclose(m, 7.3, atol=0.02))
        m = minute_tick_offsets(ticks(T0, 67.3))      # whole minutes are invisible
        self.assertTrue(np.allclose(m, 7.3, atol=0.02))

    def test_groups_status_and_apply(self):
        st = Stream([seis('LEAD', T0),
                     full_code(T0, 0.0), seis('OLLZ', T0), seis('TOLZ', T0),
                     full_code(T0, 0.45), seis('ACIZ', T0), seis('PIRZ', T0),
                     full_code(T0, -18000.0), seis('BISZ', T0)])
        groups, leading = irig_groups(st)
        self.assertEqual([g[1] for g in groups], [[1, 2, 3], [4, 5, 6], [7, 8]])
        self.assertEqual(leading, [0])
        res = check_irig(st)
        self.assertEqual([r['status'] for r in res], ['ok', 'offset', 'whole_hours'])
        self.assertAlmostEqual(res[1]['correction_s'], -0.45, places=2)
        self.assertIsNone(res[2]['correction_s'])
        self.assertAlmostEqual(res[2]['candidate_correction_s'], 18000.0, places=1)

        out, log = apply_irig_corrections(st, res)
        self.assertEqual([i for i, _, _ in log], [4, 5, 6])
        self.assertAlmostEqual(out[5].stats.starttime - T0, -0.45, places=2)
        self.assertEqual(out[8].stats.starttime, T0)           # 5-h group not applied by default
        self.assertEqual(out[0].stats.starttime, T0)           # groups disagree -> leading untouched
        self.assertEqual(st[5].stats.starttime, T0)            # input not modified
        np.testing.assert_array_equal(out[5].data, st[5].data)

        out, _ = apply_irig_corrections(st, res, use_candidates=('whole_hours',))
        self.assertAlmostEqual(out[8].stats.starttime - T0, 18000.0, places=1)

    def test_uniform_correction_reaches_leading_traces(self):
        st = Stream([seis('LEAD', T0), full_code(T0, 2.4), seis('OLLZ', T0)])
        res = check_irig(st)
        self.assertEqual(res[0]['status'], 'offset')
        out, log = apply_irig_corrections(st, res)
        self.assertAlmostEqual(out[0].stats.starttime - T0, -2.4, places=2)

    def test_mod60_and_none(self):
        st = Stream([ticks(T0, 7.3), seis('ALF2', T0, 130), Trace(np.zeros(500, dtype=np.int32),
                     header=dict(station='IRIG', sampling_rate=SR, starttime=T0)), seis('BIS1', T0)])
        res = check_irig(st)
        self.assertEqual([r['status'] for r in res], ['mod60', 'none'])
        self.assertAlmostEqual(res[0]['candidate_correction_s'], -7.3, places=1)
        out, log = apply_irig_corrections(st, res)
        self.assertEqual(log, [])

    def test_few_frames_unreliable(self):
        st = Stream([full_code(T0, 0.45, seconds=22), seis('ACIZ', T0, 22)])
        res = check_irig(st)
        self.assertEqual(res[0]['status'], 'unreliable')
        self.assertLess(res[0]['n_frames'], 3)


if __name__ == '__main__':
    unittest.main()
