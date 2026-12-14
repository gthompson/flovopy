"""flovopy.legacy.suds.dmx: validated DMX walk, prefix and resync recovery."""
import struct, tempfile, unittest, warnings
from pathlib import Path
import numpy as np
from obspy import UTCDateTime, read
from obspy.io.dmx.core import descript_trace_dtypes
from flovopy.legacy.suds.dmx import DMXDefectError, read_dmx, scan_dmx
from flovopy.legacy.suds.vdap import read_dmx_file, convert_dmx_to_seisan

T0 = UTCDateTime('1991-06-01')


def stationcomp(station):
    body = b'unk\x00' + station.encode().ljust(5, b'\x00') + b'v' + b'\x00' * 66
    return struct.pack('<cchii', b'S', b'6', 5, len(body), 0) + body


def record(station='AAAZ', data=(2048, 2049, 2050, 2047), start=T0, descriptor=b'\x00', extra=b''):
    data = np.asarray(data, dtype='<u2')
    desc = np.zeros(1, dtype=descript_trace_dtypes)
    desc['network'] = b'unk'; desc['st_name'] = station.encode(); desc['component'] = b'v'
    desc['begintime'] = float(start); desc['datatype'] = b's'; desc['length'] = len(data)
    desc['rate'] = 100; desc['descriptor'] = descriptor
    return struct.pack('<cchii', b'S', b'6', 7, 64 + len(extra), len(data.tobytes())) + desc.tobytes() + extra \
        + data.tobytes()


BAD_TAG = struct.pack('<cchii', b'S', b'6', 7, -9806, -9810)   # the tag that sends ObsPy into an endless loop
JUNK = b'\x07\xff' * 20 + b'S6' + b'\x00' * 30 + b'\xff' * 10  # includes a false 'S6' sync pair


class LegacyDMXTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, blob, name='file.DMX'):
        p = self.dir / name; p.write_bytes(blob); return p

    def test_clean_file_matches_obspy(self):
        p = self.write(stationcomp('AAAZ') + record('AAAZ') + stationcomp('BBBN') + record('BBBN', [1, 2, 3])
                       + record('CCCZ', []))
        ours, report = read_dmx(p)
        ref = read(str(p), format='DMX')
        self.assertFalse(report['partial'])
        self.assertEqual(len(ours), len(ref))
        for a, b in zip(ours, ref):
            self.assertEqual(a.stats.station, b.stats.station); self.assertEqual(a.stats.starttime, b.stats.starttime)
            self.assertEqual(a.stats.sampling_rate, b.stats.sampling_rate)
            self.assertEqual(a.data.dtype, b.data.dtype); np.testing.assert_array_equal(a.data, b.data)
            self.assertEqual(dict(a.stats.dmx.descripttrace), dict(b.stats.dmx.descripttrace))
            self.assertFalse(hasattr(a.stats, 'dmx_recovery'))

    def test_96_byte_descriptor(self):
        # Montserrat ASN 1996-97 files: 64-byte descriptor + 32 reserved bytes
        extra = b'\x00' * 32
        p = self.write(stationcomp('AAAZ') + record('AAAZ', extra=extra) + record('BBBZ', [5, 6, 7], extra=extra))
        st, report = read_dmx(p)
        self.assertFalse(report['partial'])
        self.assertEqual([t.stats.station for t in st], ['AAAZ', 'BBBZ'])
        np.testing.assert_array_equal(st[1].data, [5, 6, 7])
        self.assertEqual(st[0].stats.sampling_rate, 100); self.assertEqual(st[0].stats.starttime, T0)
        self.assertEqual(st[0].stats.dmx.descriptor_extra, extra)

    def test_other_descriptor_sizes_still_rejected(self):
        p = self.write(record('AAAZ') + record('BBBZ', extra=b'\x00' * 16))
        with self.assertRaises(DMXDefectError) as cm:
            read_dmx(p)
        self.assertIn('unexpected trace descriptor size', cm.exception.report['stop_reason'])

    def test_zero_sample_trace_is_not_a_defect(self):
        st, report = read_dmx(self.write(record('AAAZ') + record('CAVZ', []) + record('BBBZ')))
        self.assertFalse(report['partial']); self.assertEqual([t.stats.npts for t in st], [4, 0, 4])

    def test_latin1_header_bytes(self):
        st, report = read_dmx(self.write(record('AAAZ', descriptor=b'\xfd')))
        self.assertFalse(report['partial']); self.assertEqual(st[0].stats.dmx.descripttrace.descriptor, '\xfd')

    def test_strict_raises_instead_of_looping(self):
        p = self.write(record('AAAZ') + record('BBBZ') + BAD_TAG + record('CCCZ'))
        with self.assertRaises(DMXDefectError) as cm:
            read_dmx(p)
        self.assertEqual(cm.exception.report['stop_reason'], 'invalid_structure_tag')

    def test_prefix_stops_and_guards(self):
        p = self.write(record('AAAZ') + record('BBBZ') + BAD_TAG + record('CCCZ'))
        st, report = read_dmx(p, mode='prefix')
        self.assertEqual([t.stats.station for t in st], ['AAAZ'])
        self.assertTrue(report['discarded_guard_trace'])
        st, _ = read_dmx(p, mode='prefix', guard_last_trace=False)
        self.assertEqual([t.stats.station for t in st], ['AAAZ', 'BBBZ'])

    def test_resync_skips_damage_and_reports_it(self):
        head = record('AAAZ') + record('BBBZ')
        p = self.write(head + JUNK + record('CCCZ') + record('DDDZ'))
        st, report = read_dmx(p, mode='resync', guard_last_trace=False)
        self.assertEqual([t.stats.station for t in st], ['AAAZ', 'BBBZ', 'CCCZ', 'DDDZ'])
        self.assertEqual(report['defects'], [{'start': len(head), 'end': len(head) + len(JUNK),
                                              'reason': 'invalid_structure_tag'}])
        self.assertEqual(report['skipped_bytes'], len(JUNK))
        self.assertEqual([t.stats.dmx_recovery.segment for t in st], [0, 0, 1, 1])
        st, report = read_dmx(p, mode='resync')
        self.assertEqual([t.stats.station for t in st], ['AAAZ', 'CCCZ', 'DDDZ'])
        self.assertEqual(report['discarded_guard_traces'], 1)

    def test_resync_rejects_far_begintime(self):
        far = record('XXXZ', start=T0 + 30 * 86400)
        p = self.write(record('AAAZ') + JUNK + far + record('CCCZ'))
        st, report = read_dmx(p, mode='resync', guard_last_trace=False)
        self.assertEqual([t.stats.station for t in st], ['AAAZ', 'CCCZ'])
        self.assertEqual(report['defects'][0]['end'], len(record('AAAZ') + JUNK + far))

    def test_damage_to_end_of_file(self):
        p = self.write(record('AAAZ') + record('BBBZ') + JUNK)
        st, report = read_dmx(p, mode='resync', guard_last_trace=False)
        self.assertEqual(len(st), 2); self.assertEqual(report['defects'][0]['end'], p.stat().st_size)

    def test_scan_without_resync_records_one_defect(self):
        blob = record('AAAZ') + JUNK + record('CCCZ')
        records, defects = scan_dmx(blob)
        self.assertEqual(len(records), 1); self.assertEqual(len(defects), 1)
        self.assertEqual(defects[0]['end'], len(blob))

    def test_read_dmx_file_resync_mode(self):
        p = self.write(record('AAAZ') + record('BBBZ') + JUNK + record('CCCZ') + record('DDDZ'))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            st = read_dmx_file(p, defaultnet='XB', recovery_mode='resync')
        self.assertEqual([t.stats.station for t in st], ['AAAZ', 'CCCZ', 'DDDZ'])
        self.assertTrue(any('damaged byte range' in str(x.message) for x in w))
        np.testing.assert_array_equal(st[1].data, [0, 1, 2, -1])
        self.assertEqual(st[0].stats.dmx_recovery.method, 'resync')
        self.assertFalse(read_dmx_file(p, recover_partial=False))

    def test_converter_resync_flags(self):
        raw = self.dir / 'raw'; raw.mkdir()
        (raw / '91060100.DMX').write_bytes(record('AAAZ') + record('BBBZ') + JUNK + record('CCCZ') + record('DDDZ'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = convert_dmx_to_seisan(raw, self.dir / 'WAV', network='XB', database='TEST',
                                      recover_partial=True, recovery_mode='resync')
        self.assertTrue(r['waveform_index'].partial_recovery.iloc[0])
        self.assertIn('"resync"', r['waveform_index'].recovery_details.iloc[0])


if __name__ == '__main__':
    unittest.main()
