"""flovopy.legacy.suds.timebase and the HYPO71 catalogue builder, on synthetic data."""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from obspy import Stream, UTCDateTime, read_events
from obspy.core.util import AttribDict

from flovopy.legacy.hypo71 import build_event, parse_hypo71_line
from flovopy.legacy.suds.timebase import (OffsetInterpolator, choose_clock_offset, event_sequence_key,
                                          measure_irig, pick_time_basis, read_irig_log,
                                          stored_time_correction)
from flovopy.legacy.suds.vdap import extract_event_id
from flovopy.tests.test_legacy_suds_irig import T0, full_code, seis

LOG = """IRIG-E decoder - Version 2.60

******************************************************************************
D:\\DMX_PHA\\1995\\95072700.DMX failed decode on 12/20/02 09:27:32.650
******************************************************************************
IRIG-E decoder - Version 2.60

D:\\DMX_PHA\\1995\\95072702.DMX corrected on 12/20/02 09:27:32.760
Corrected IST:  07/27/95 16:38:22.114
Delta T:        +14681.429470
Corrected rate: 100.175000
Delta rate      +0.014745
Frame 1: Quality=0, Lock=No, Time=07/27/95 16:38:30.000
Frame 2: Quality=0, Lock=Yes, Time=07/27/95 16:38:40.000
"""


class TimebaseTests(unittest.TestCase):
    def test_sequence_key_orders_across_century(self):
        keys = [event_sequence_key(e) for e in ('0007282B', '9507280B', '9507280!', '95072810', '0007282C')]
        self.assertEqual(keys[1], '199507280B')
        self.assertEqual(sorted(keys), ['199507280!', '199507280B', '1995072810', '200007282B', '200007282C'])
        self.assertIsNone(event_sequence_key('IRIG.LOG'))

    def test_stored_time_correction(self):
        st = Stream([seis('MGHZ', T0), seis('MLGT', T0)])
        for tr in st:
            tr.stats.dmx = AttribDict(descripttrace=AttribDict(timecorrect=-13.0134, rate_correct=0.0078))
        self.assertAlmostEqual(stored_time_correction(st)[0], -13.0134)
        st[1].stats.dmx.descripttrace.timecorrect = 0.0   # a zero on one trace is "not corrected"
        self.assertAlmostEqual(stored_time_correction(st)[0], -13.0134)
        st[1].stats.dmx.descripttrace.timecorrect = 5.0
        with self.assertRaises(ValueError):
            stored_time_correction(st)
        self.assertEqual(stored_time_correction(Stream([seis('A', T0)])), (None, None))

    def test_read_irig_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'irig.out'
            p.write_text(LOG)
            df = read_irig_log(p)
        self.assertEqual(list(df.event_id), ['95072700', '95072702'])
        self.assertEqual(list(df.status), ['failed', 'corrected'])
        self.assertAlmostEqual(df.offset_s[1], -14681.42947)
        self.assertEqual((df.n_frames[1], df.n_locked[1]), (2, 1))

    def test_measure_irig_accepts_two_frames(self):
        # 30 s record: two decodable 10-s frames, which check_irig alone calls unreliable
        st = Stream([full_code(T0, 13.02, seconds=30.0), seis('MGHZ', T0, 30.0)])
        m = measure_irig(st)
        self.assertEqual(m['status'], 'ok')
        self.assertAlmostEqual(m['offset_s'], 13.02, delta=0.02)
        self.assertEqual(measure_irig(Stream([seis('MGHZ', T0)]))['status'], 'none')
        one = measure_irig(Stream([full_code(T0, 13.02, seconds=25.0)]))    # a single frame is not enough
        self.assertEqual((one['status'], one['offset_s']), ('none', None))

    def test_choose_clock_offset(self):
        c = choose_clock_offset(dict(decoded=13.02, stored=13.01, log=None))
        self.assertEqual((c['source'], c['agreement']), ('decoded', 'agree'))
        c = choose_clock_offset(dict(decoded=None, stored=float('nan'), log=-14681.4))
        self.assertEqual((c['source'], c['agreement'], c['n_sources']), ('log', 'single', 1))
        c = choose_clock_offset(dict(decoded=10.0, log=12.0))
        self.assertEqual(c['agreement'], 'disagree')
        self.assertIsNone(choose_clock_offset({})['offset_s'])
        c = choose_clock_offset(dict(decoded=-12104.7, log=-12096.7), reference_s=-12096.0)
        self.assertEqual((c['source'], c['resolved_by']), ('log', 'reference'))
        c = choose_clock_offset(dict(decoded=-1.49e7, log=1.66e7), max_abs_offset_s=86400)
        self.assertIsNone(c['offset_s'])
        self.assertEqual(set(c['rejected']), {'decoded', 'log'})

    def test_interpolator(self):
        t = UTCDateTime('1999-07-01')
        it = OffsetInterpolator(['1', '3', '5', '7'], [t, t + 86400, t + 2 * 86400, t + 3 * 86400],
                                [100.0, 110.0, 120.0, -13671.0])
        r = it.lookup('2', t + 43200)
        self.assertEqual(r['method'], 'interpolated')
        self.assertAlmostEqual(r['offset_s'], 105.0)
        r = it.lookup('6', t + 2.2 * 86400)            # clock reset between 5 and 7
        self.assertEqual(r['method'], 'nearest')
        self.assertEqual(r['offset_s'], 120.0)
        self.assertGreater(r['uncertainty_s'], 10000)
        self.assertEqual(it.lookup('3', t)['method'], 'measured')
        self.assertEqual(it.lookup('9', t + 30 * 86400)['method'], 'none')

    def test_pick_time_basis(self):
        raw0, raw1 = UTCDateTime('1999-07-01T18:43:00'), UTCDateTime('1999-07-01T18:43:28')
        off = 1084.56                                   # header ahead of IRIG by 18 min
        irig_picks = [raw0 - off + 10, raw0 - off + 12]
        self.assertEqual(pick_time_basis(irig_picks, raw0, raw1, off), 'irig')
        self.assertEqual(pick_time_basis([raw0 + 10], raw0, raw1, off), 'raw')
        self.assertEqual(pick_time_basis([raw0 + 10], raw0, raw1, 0.3), 'either')
        self.assertEqual(pick_time_basis([raw0 + 999], raw0, raw1, off), 'neither')

    def test_event_id_extensions(self):
        self.assertEqual(extract_event_id(Path('9507280b.dmx')), '9507280B')
        self.assertIsNone(extract_event_id(Path('9507280B.WVM')))
        self.assertEqual(extract_event_id(Path('9507280!.WVM'), ('DMX', 'WVM')), '9507280!')


class Hypo71CatalogTests(unittest.TestCase):
    PUN = '950805 15 7 47.26 16-43.92  62- 9.51   3.91   0.41 10 183  0.9 0.05  0.6  0.4 C1'
    SUM = '000113 2331 42.12 16-42.73  62-10.51   2.00         7 176  2.0  .06   .3 94.5 C1'

    def test_summary_dash_hemisphere_and_blank_magnitude(self):
        self.assertIsNone(parse_hypo71_line(self.PUN))             # strict default unchanged
        v = parse_hypo71_line(self.PUN, dash_hemisphere=True, extended=True)
        self.assertAlmostEqual(v['latitude'], 16 + 43.92 / 60)
        self.assertAlmostEqual(v['longitude'], -(62 + 9.51 / 60))
        self.assertEqual((v['gap'], v['rms'], v['quality'], v['magnitude']), (183.0, 0.05, 'C1', 0.41))
        self.assertIsNone(parse_hypo71_line(self.SUM, dash_hemisphere=True))
        v = parse_hypo71_line(self.SUM, dash_hemisphere=True, require_magnitude=False, extended=True)
        self.assertIsNone(v['magnitude'])
        self.assertEqual(v['erz_km'], 94.5)

    def test_build_event_round_trip(self):
        o = parse_hypo71_line(self.PUN, dash_hemisphere=True, extended=True)
        o.update(label='pun', source='9508052K.PUN:1', raw_line=self.PUN)
        t = UTCDateTime('1995-08-05T15:07:48.54')
        picks = [dict(station='MBET', seed_id='MV.MBET..EHZ', phase='P', time=t, onset='I', first_motion='D',
                      weight=0, raw_line='MBETIPD0 950805150748.54', raw_lineno=4, raw_file='9508052K.PHA'),
                 dict(station='MLGT', seed_id='MV.MLGT..EHZ', phase='S', time=t + 1.0, onset=None,
                      first_motion=None, weight=1)]
        ev = build_event('9508052K', picks, [o], prefix='smi:test/asn', time_shift_s=4 * 3600,
                         time_uncertainty_s=0.05, agency_id='MVO', comments=['suds_event=9508052K'])
        self.assertEqual(ev.preferred_origin().time, o['origin_time'] + 4 * 3600)
        self.assertEqual(ev.picks[0].time, t + 4 * 3600)
        self.assertEqual((ev.picks[0].onset, ev.picks[0].polarity), ('impulsive', 'negative'))
        self.assertEqual([a.time_weight for a in ev.preferred_origin().arrivals], [1.0, 0.75])
        self.assertAlmostEqual(ev.preferred_magnitude().mag, 0.41)
        self.assertEqual(ev.preferred_origin().quality.azimuthal_gap, 183.0)
        buf = io.BytesIO()
        from obspy import Catalog
        Catalog([ev]).write(buf, format='QUAKEML')
        buf.seek(0)
        back = read_events(buf)[0]
        self.assertEqual(len(back.picks), 2)
        self.assertEqual(back.preferred_origin().arrivals[1].pick_id, back.picks[1].resource_id)

    def test_build_event_picks_only(self):
        ev = build_event('X1', [dict(station='MGAT', seed_id='MV.MGAT..EHZ', phase='P',
                                     time=UTCDateTime(2000, 1, 1), weight=None)])
        self.assertFalse(ev.origins)
        self.assertEqual(len(ev.picks), 1)


if __name__ == '__main__':
    unittest.main()
