"""RT130 state-of-health (stream 0) parsing without rt2ms."""
import csv

import pytest

from flovopy.ingest import rt130


def sh_packet(year, doy, text, unit=b'\x91\xf8'):
    """One 1024-byte SH packet: BCD year/time/byte-count header + text at 24."""
    body = text.encode('latin1')
    nbytes = 24 + len(body)
    hdr = (b'SH' + b'\x00' + bytes.fromhex(f'{year % 100:02d}') + unit
           + bytes.fromhex(f'{doy:03d}000000000') + bytes.fromhex(f'{nbytes:04d}'))
    hdr += b'\x00' * (24 - len(hdr))
    return (hdr + body).ljust(1024, b'\x00')


SOH_TEXT_1 = ('290:00:00:05 BATTERY VOLTAGE = 13.2V, TEMPERATURE = 27.5C, BACKUP = 3.1V\r\n'
              '290:00:01:00 EXTERNAL CLOCK IS LOCKED\r\n'
              '290:00:01:10 INTERNAL CLOCK PHASE ERROR OF -12 USECONDS\r\n'
              '290:00:02:00 GPS: POSITION: N28:34:12.00 W080:39:00.00 +00012M\r\n'
              '290:00:02:30 GPS: POSITION: N00:00:00.00 E000:00:00.00 +00000M\r\n'
              '290:00:03:00 DISK 1* USED:   1234 AVAIL:  98765\r\n'
              '290:00:04:00 AUTO DUMP CALLED\r\n')


@pytest.fixture
def raw_root(tmp_path):
    root = tmp_path / 'RAW'
    # -1.cf: two SH packets, the second line split across them, plus a DT packet
    d1 = root / 'RT130-91F8-1.cf' / '2018290' / '91F8' / '0'
    d1.mkdir(parents=True)
    half = len(SOH_TEXT_1) // 2
    (d1 / '000000000_00000000').write_bytes(
        sh_packet(2018, 290, SOH_TEXT_1[:half]) + b'DT'.ljust(1024, b'\x00')
        + sh_packet(2018, 290, SOH_TEXT_1[half:]))
    # -2.cf: duplicates one line and adds one new one
    d2 = root / 'RT130-91F8-2.cf' / '2018290' / '91F8' / '0'
    d2.mkdir(parents=True)
    (d2 / '000000000_00000000').write_bytes(sh_packet(
        2018, 290, '290:00:01:00 EXTERNAL CLOCK IS LOCKED\r\n'
                   '290:00:05:00 EXTERNAL CLOCK IS UNLOCKED\r\n'))
    # stream 1 must be ignored
    (root / 'RT130-91F8-1.cf' / '2018290' / '91F8' / '1').mkdir()
    (root / 'RT130-91F8-1.cf' / '2018290' / '91F8' / '1' / 'x').write_bytes(
        sh_packet(2018, 290, '290:00:09:00 SHOULD NOT APPEAR\r\n'))
    return root


def test_read_soh_lines_joins_split_lines(raw_root):
    f = raw_root / 'RT130-91F8-1.cf' / '2018290' / '91F8' / '0' / '000000000_00000000'
    lines = rt130.read_soh_lines(f)
    assert len(lines) == 7
    assert lines[0] == ('2018-290T00:00:05', 'BATTERY VOLTAGE = 13.2V, TEMPERATURE = 27.5C, BACKUP = 3.1V')
    assert lines[-1] == ('2018-290T00:04:00', 'AUTO DUMP CALLED')


def test_year_boundary(tmp_path):
    f = tmp_path / 'x'
    f.write_bytes(sh_packet(2019, 1, '365:23:59:58 EXTERNAL CLOCK IS LOCKED\r\n'))
    assert rt130.read_soh_lines(f) == [('2018-365T23:59:58', 'EXTERNAL CLOCK IS LOCKED')]


def test_parse_soh_message():
    p = rt130.parse_soh_message
    assert p('BATTERY VOLTAGE = 13.2V, TEMPERATURE = -2.0C, BACKUP = 3.1V') == [
        ('battery_V', 13.2, 'V'), ('temperature_C', -2.0, 'C'), ('backup_V', 3.1, 'V')]
    assert p('INTERNAL CLOCK PHASE ERROR OF -848 USECONDS') == [('phase_error_us', -848, 'us')]
    assert p('EXTERNAL CLOCK FAILED TO LOCK') == [('clock_lock', -1, 'state')]
    lat, lon, el = p('GPS: POSITION: S28:30:00.00 W080:30:00.00 -00003M')
    assert lat == ('gps_lat', -28.5, 'deg') and lon == ('gps_lon', -80.5, 'deg') and el == ('gps_elev_m', -3, 'm')
    assert p('GPS: POSITION: N00:00:00.00 E000:00:00.00 +00000M') == []
    assert p('AUTO DUMP CALLED') == []


def test_convert_soh(raw_root, tmp_path):
    out = tmp_path / 'out'
    summary = rt130.convert_soh([raw_root], out, mseed=True, stamap={'91F8': 'BHP5'})
    assert summary['91F8']['files'] == 2
    assert summary['91F8']['lines'] == 8          # 7 + 1 new, duplicate dropped
    log = (out / 'log' / '91F8.log').read_text().splitlines()
    assert 'SHOULD NOT APPEAR' not in '\n'.join(log)
    assert log == sorted(log)
    rows = list(csv.DictReader(open(out / 'params' / '91F8.csv')))
    assert {r['param'] for r in rows} >= {'battery_V', 'clock_lock', 'gps_lat', 'disk_used'}
    assert sum(r['param'] == 'gps_lat' for r in rows) == 1   # 0,0 fix dropped
    assert 'AUTO DUMP CALLED' in (out / 'unparsed_message_kinds.tsv').read_text()

    from obspy import read
    st = read(str(out / 'sds' / '2018' / '1R' / 'BHP5' / 'LCL.D' / '1R.BHP5..LCL.D.2018.290'))
    assert [int(tr.data[0]) for tr in st.sort(['starttime'])] == [1, 0]
    vei = read(str(out / 'sds' / '2018' / '1R' / 'BHP5' / 'VEI.D' / '1R.BHP5..VEI.D.2018.290'))
    assert vei[0].data[0] == 13200 and str(vei[0].stats.starttime) == '2018-10-17T00:00:05.000000Z'
