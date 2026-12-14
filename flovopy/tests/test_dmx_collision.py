"""Two DMX files that map to one SEISAN name: duplicates and name shifts."""
import struct, tempfile, unittest, warnings
from pathlib import Path
import numpy as np
from obspy import UTCDateTime, read
from obspy.io.dmx.core import descript_trace_dtypes
from flovopy.legacy.suds.vdap import convert_dmx_to_seisan

T0 = UTCDateTime('1996-09-18T02:37:30.2')


def record(station, data, begin=T0):
    data = np.asarray(data, dtype='<u2')
    desc = np.zeros(1, dtype=descript_trace_dtypes)
    desc['network'] = b'unk'; desc['st_name'] = station.encode(); desc['component'] = b'Z'
    desc['begintime'] = float(begin); desc['datatype'] = b's'
    desc['length'] = len(data); desc['rate'] = 100
    return struct.pack('<cchii', b'S', b'6', 7, 64, len(data.tobytes())) + desc.tobytes() + data.tobytes()


def convert(raw, out, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return convert_dmx_to_seisan(raw, out, network='MV', database='ASN26', **kw)


class CollisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); p = Path(self.tmp.name)
        self.raw = p / 'raw'; self.raw.mkdir(); self.out = p / 'WAV'

    def tearDown(self):
        self.tmp.cleanup()

    def test_identical_streams_are_duplicates(self):
        rec = record('AAAZ', [2048, 2050, 2047, 2049])
        (self.raw / '9609173E.DMX').write_bytes(rec)
        (self.raw / '9609173F.DMX').write_bytes(rec)
        r = convert(self.raw, self.out)
        log = r['file_log'].set_index('event_id')
        self.assertEqual(log.loc['9609173F', 'status'], 'duplicate')
        self.assertEqual(r['summary']['duplicate'], 1)
        self.assertEqual(r['summary']['failed'], 0)
        idx = r['waveform_index'].set_index('event_id')
        self.assertEqual(idx.loc['9609173E', 'wav_file'], idx.loc['9609173F', 'wav_file'])
        self.assertEqual(len([f for f in self.out.rglob('*') if f.is_file()]), 1)

    def test_different_streams_fail_by_default(self):
        (self.raw / '9609173E.DMX').write_bytes(record('AAAZ', [2048, 2050, 2047, 2049]))
        (self.raw / '9609173F.DMX').write_bytes(record('AAAZ', [2048, 2060, 2040, 2049], T0 + 0.5))
        r = convert(self.raw, self.out)
        self.assertEqual(r['summary']['failed'], 1)
        self.assertIn('collision', r['failures'].error.iloc[0])

    def test_shift_gives_a_free_name_and_keeps_true_times(self):
        (self.raw / '9609173E.DMX').write_bytes(record('AAAZ', [2048, 2050, 2047, 2049]))
        (self.raw / '9609173F.DMX').write_bytes(record('AAAZ', [2048, 2060, 2040, 2049], T0 + 0.5))
        r = convert(self.raw, self.out, collision='shift')
        self.assertEqual(r['summary']['failed'], 0)
        self.assertEqual(r['summary']['written'], 2)
        idx = r['waveform_index'].set_index('event_id')
        self.assertEqual(idx.loc['9609173E', 'wav_name_shift_s'], 0)
        self.assertEqual(idx.loc['9609173F', 'wav_name_shift_s'], 1)
        self.assertTrue(idx.loc['9609173E', 'wav_file'].endswith('1996-09-18-0237-30M.ASN26_001'))
        self.assertTrue(idx.loc['9609173F', 'wav_file'].endswith('1996-09-18-0237-31M.ASN26_001'))
        tr = read(idx.loc['9609173F', 'wav_file'])[0]
        self.assertAlmostEqual(tr.stats.starttime - (T0 + 0.5), 0, places=3)

    def test_bad_collision_option(self):
        with self.assertRaises(ValueError):
            convert(self.raw, self.out, collision='rename')


if __name__ == '__main__':
    unittest.main()
