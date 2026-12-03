"""REF TEK RT130 ingestion using EPIC PASSOFT rt2ms (2021.090+).

rt2ms performs proprietary REF TEK decoding; FLOVOpy validates its time-aware
parfile and stages its day-volume MiniSEED without modifying raw CF-card data.

State-of-health (stream 0) files are read directly, without rt2ms:
``read_soh_lines`` decodes the SH packets of one file, ``parse_soh_message``
extracts numeric values, and ``convert_soh`` writes a de-duplicated text log,
a parameter CSV and (optionally) SOH channels in an SDS tree for every DAS
under one or more RAW roots (layout ``.../YYYYDDD/<DAS>/0/<file>``).
"""
from __future__ import annotations

import collections
import csv
import os
import re
import shutil
import subprocess
from pathlib import Path

REQUIRED = ('das', 'refchan', 'refstrm', 'netcode', 'station', 'location',
            'channel', 'samplerate', 'gain', 'implement_time')
DAY_FILE = re.compile(r'^[^.]+\.[^.]+\.[^.]*\.[^.]+\.\d{4}\.\d{3}$')


def cf_directories(raw_dir):
    """Return EPIC .cf directories, without guessing at REF TEK card layouts."""
    root = Path(raw_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sorted(p for p in root.glob('*.cf') if p.is_dir())


def inspect_parfile(path, *, require_final=False):
    """Validate rt2ms parfile structure and summarize IDs, not instrument setup."""
    path = Path(path)
    issues, rows = [], []
    with path.open(newline='') as f:
        reader = csv.reader((line for line in f if line.strip() and not line.lstrip().startswith('#')), delimiter=';')
        try:
            fields = [x.strip().lower() for x in next(reader)]
        except StopIteration:
            raise ValueError(f'Empty parfile: {path}')
        if fields != list(REQUIRED):
            raise ValueError(f'Unexpected parfile columns: {fields}; expected {REQUIRED}')
        for line_no, values in enumerate(reader, 2):
            if len(values) != len(REQUIRED):
                issues.append(f'row {line_no}: expected {len(REQUIRED)} columns, got {len(values)}')
                continue
            row = dict(zip(REQUIRED, (v.strip() for v in values)))
            rows.append(row)
            if require_final and (row['netcode'] in ('', 'XX') or not row['station'] or not row['channel']):
                issues.append(f"row {line_no}: unresolved NSLC {row['netcode']}.{row['station']}.{row['location']}.{row['channel']}")
            try:
                from datetime import datetime
                datetime.fromisoformat(row['implement_time'].replace('Z', '+00:00'))
                float(row['samplerate']); float(row['gain'])
            except (ValueError, TypeError):
                issues.append(f'row {line_no}: invalid implement_time, samplerate or gain')
    if not rows:
        issues.append('no valid channel rows')
    return {'path': str(path), 'rows': len(rows), 'stations': sorted({r['station'] for r in rows}),
            'networks': sorted({r['netcode'] for r in rows}), 'issues': issues}


def run_rt2ms(workspace, *, phase='explore', raw_dir='RAW', parfile='parfile.txt',
              executable='rt2ms', execute=False):
    """Explore (-e), convert (-p), or extract SOH logs (-X) with EPIC rt2ms.

    Work directory contains RAW/*.cf; dir.list is written with absolute paths.
    Conversion requires a manually reviewed parfile. No shell execution.
    """
    if phase not in ('explore', 'convert', 'logs'):
        raise ValueError('phase must be explore, convert or logs')
    work = Path(workspace).expanduser().resolve()
    raw = (work / raw_dir).resolve()
    if not raw.is_dir() or work not in raw.parents:
        raise ValueError(f'RAW directory missing or outside workspace: {raw}')
    cards = cf_directories(raw)
    if cards:
        listing = work / 'dir.list'
        args = ['-D', 'dir.list']
    else:
        listing = None
        args = ['-d', str(raw)]
    if phase == 'explore':
        args += ['-e']
    elif phase == 'logs':
        args += ['-X']
    else:
        parpath = (work / parfile).resolve()
        if not parpath.is_file():
            raise FileNotFoundError(f'Run explore and review parfile first: {parpath}')
        audit = inspect_parfile(parpath, require_final=True)
        if audit['issues']:
            raise ValueError('Parfile review failed: ' + '; '.join(audit['issues']))
        args += ['-p', str(parpath)]
    cmd = [executable, *args]
    report = {'phase': phase, 'command': cmd, 'workspace': str(work),
              'cf_directories': len(cards), 'dir_list': str(listing) if listing else None,
              'executed': execute}
    if not execute:
        return report
    if shutil.which(executable) is None:
        raise FileNotFoundError(f'{executable} not found; install EarthScope PASSOFT')
    if listing:
        listing.write_text(''.join(str(p) + '\n' for p in cards))
    completed = subprocess.run(cmd, cwd=work, text=True, capture_output=True, check=False)
    report.update(returncode=completed.returncode, stdout_tail=completed.stdout[-5000:],
                  stderr_tail=completed.stderr[-5000:], message_log=str(work / 'rt2ms.msg'))
    if completed.returncode:
        raise RuntimeError(f'rt2ms exited {completed.returncode}: {completed.stderr[-1500:]}')
    return report


def stage_rt130(mseed_dir, output_sds, *, dry_run=True, strict=True):
    """Stage rt2ms STA.NET.LOC.CHAN.YEAR.DOY files in daily batches.

    Files without a MiniSEED extension are supported; avoid scanning LOGS or RAW.
    """
    from .miniseed import stage_miniseed_tree
    source = Path(mseed_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    candidates = [p for p in source.rglob('*') if p.is_file() and DAY_FILE.fullmatch(p.name)]
    if not candidates:
        raise ValueError(f'No EPIC rt2ms daily files found under {source}')
    # The generic scanner filters with glob patterns, so a unique filename pattern
    # is supplied for extensionless daily volumes; restrict the root to MSEED/.
    result = stage_miniseed_tree(source, output_sds, patterns=('*.????.???',),
                                 dry_run=dry_run, strict=strict)
    result['rt130_daily_files'] = len(candidates)
    return result


# ---------------------------------------------------------------------------
# State of health (stream 0) without rt2ms
# ---------------------------------------------------------------------------
PACKET_BYTES = 1024
SOH_LINE = re.compile(r'^(\d{3}):(\d{2}):(\d{2}):(\d{2}) (.*)$')


def _bcd(b):
    return int(b.hex())


def _dms(s):
    """'N28:34:21.53' -> decimal degrees (negative for S/W)."""
    d, m, sec = map(float, s[1:].split(':'))
    v = d + m / 60 + sec / 3600
    return -v if s[0] in 'SW' else v


def _gps_position(m):
    lat, lon = _dms(m[1]), _dms(m[2])
    if lat == 0 and lon == 0:          # no GPS fix
        return []
    return [('gps_lat', round(lat, 6), 'deg'), ('gps_lon', round(lon, 6), 'deg'),
            ('gps_elev_m', int(m[3]), 'm')]


SOH_PARSERS = [
    (re.compile(r'BATTERY VOLTAGE = ([\d.]+)V, TEMPERATURE = ([-\d.]+)C, BACKUP = ([\d.]+)V'),
     lambda m: [('battery_V', float(m[1]), 'V'), ('temperature_C', float(m[2]), 'C'),
                ('backup_V', float(m[3]), 'V')]),
    (re.compile(r'INTERNAL CLOCK PHASE ERROR OF\s+([-\d]+)\s+USECONDS'),
     lambda m: [('phase_error_us', int(m[1]), 'us')]),
    (re.compile(r'EXTERNAL CLOCK IS LOCKED'), lambda m: [('clock_lock', 1, 'state')]),
    (re.compile(r'EXTERNAL CLOCK IS UNLOCKED'), lambda m: [('clock_lock', 0, 'state')]),
    (re.compile(r'EXTERNAL CLOCK FAILED TO LOCK'), lambda m: [('clock_lock', -1, 'state')]),
    (re.compile(r'EXTERNAL CLOCK POWER IS TURNED OFF'), lambda m: [('clock_lock', -2, 'state')]),
    (re.compile(r'EXTERNAL CLOCK POWER IS TURNED ON'), lambda m: [('clock_lock', 2, 'state')]),
    (re.compile(r'GPS: POSITION: ([NS][\d:.]+) ([EW][\d:.]+) ([-+]\d+)M'), _gps_position),
    (re.compile(r'DISK \d\* USED:\s+(\d+)\s+AVAIL:\s+(\d+)'),
     lambda m: [('disk_used', int(m[1]), 'blocks'), ('disk_avail', int(m[2]), 'blocks')]),
]

# parameter -> (SEED channel, integer scale) for SDS output
SOH_CHANNELS = {'battery_V': ('VEI', 1000), 'temperature_C': ('VKI', 1),
                'backup_V': ('VEB', 1000), 'phase_error_us': ('LCE', 1),
                'clock_lock': ('LCL', 1), 'gps_lat': ('GLA', 1e6),
                'gps_lon': ('GLO', 1e6), 'gps_elev_m': ('GEL', 1),
                'disk_used': ('VDU', 1)}


def iter_soh_files(roots, units=None):
    """Yield (das, path) for every file in a ``.../<DAS>/0/`` stream-0 folder."""
    if isinstance(roots, (str, os.PathLike)):
        roots = [roots]
    for root in roots:
        for dp, dn, fn in os.walk(root):
            dn.sort()
            parts = Path(dp).parts
            if len(parts) < 3 or parts[-1] != '0':
                continue
            das = parts[-2]
            if units and das not in units:
                continue
            for f in sorted(fn):
                yield das, Path(dp) / f


def read_soh_lines(path):
    """Return [(iso_time, message)] for every SH text line in one RT130 file.

    The line text carries only DDD:HH:MM:SS; the year comes from the packet
    header, and a line whose day-of-year is >300 days from the header's is
    moved across the year boundary. Non-SH packets are skipped.
    """
    data = Path(path).read_bytes()
    buf, hdr, raw = '', None, []
    for i in range(0, len(data) - PACKET_BYTES + 1, PACKET_BYTES):
        p = data[i:i + PACKET_BYTES]
        if p[:2] != b'SH':
            continue
        try:
            hdr = (2000 + _bcd(p[3:4]), int(p[6:12].hex()[:3]))
        except ValueError:
            continue
        nbytes = _bcd(p[12:14]) if p[12:14].hex().isdigit() else PACKET_BYTES
        text = p[24:max(24, min(nbytes, PACKET_BYTES))].decode('latin1')
        buf += text.replace('\x00', '').replace('\r', '')
        *lines, buf = buf.split('\n')
        raw.extend((hdr, ln) for ln in lines)
    if buf.strip() and hdr:
        raw.append((hdr, buf))
    out = []
    for (year, hdoy), ln in raw:
        m = SOH_LINE.match(ln.strip())
        if not m:
            continue
        doy = int(m[1])
        y = year - 1 if doy - hdoy > 300 else year + 1 if hdoy - doy > 300 else year
        out.append((f'{y:04d}-{doy:03d}T{m[2]}:{m[3]}:{m[4]}', m[5].rstrip()))
    return out


def parse_soh_message(msg):
    """Return [(param, value, unit)] for one SOH message ([] if not recognised)."""
    for rx, fn in SOH_PARSERS:
        m = rx.search(msg)
        if m:
            return fn(m)
    return []


def soh_time(t):
    """'YYYY-DDDTHH:MM:SS' -> obspy UTCDateTime."""
    from obspy import UTCDateTime
    return UTCDateTime(t)  # ISO ordinal-date form is parsed natively


def write_soh_sds(params, sds_root, station, *, network='1R', location=''):
    """Write parsed SOH values as 1-sample INT32 records in an SDS tree.

    params: iterable of (iso_time, param, value, unit). Each value becomes its
    own record so the irregular SOH cadence is kept exactly. Returns the number
    of day files written. Existing day files are overwritten.
    """
    import numpy as np
    from obspy import Stream, Trace
    days = collections.defaultdict(Stream)
    for t, name, v, _ in params:
        if name not in SOH_CHANNELS:
            continue
        cha, scale = SOH_CHANNELS[name]
        tr = Trace(np.array([int(round(v * scale))], dtype=np.int32),
                   header={'network': network, 'station': station, 'location': location,
                           'channel': cha, 'sampling_rate': 1.0, 'starttime': soh_time(t)})
        days[(cha, tr.stats.starttime.year, tr.stats.starttime.julday)] += tr
    for (cha, yr, jd), st in sorted(days.items()):
        d = Path(sds_root) / f'{yr}' / network / station / f'{cha}.D'
        d.mkdir(parents=True, exist_ok=True)
        st.write(str(d / f'{network}.{station}.{location}.{cha}.D.{yr}.{jd:03d}'),
                 format='MSEED', encoding='INT32', reclen=512)
    return len(days)


def convert_soh(roots, outdir, *, mseed=False, network='1R', location='',
                units=None, stamap=None):
    """Convert all stream-0 SOH files under ``roots`` without rt2ms.

    Lines are de-duplicated per DAS across files (e.g. RT130-<DAS>-1.cf and
    -2.cf, or overlapping copies). Writes, under ``outdir``:
      log/<DAS>.log                  ISO-time<TAB>message, sorted
      params/<DAS>.csv               time_utc,param,value,unit
      unparsed_message_kinds.tsv     counts of messages no parser recognised
      sds/...                        (mseed=True) SOH channels, see SOH_CHANNELS
    stamap maps DAS id -> SDS station code (default: the DAS id).
    Raw files are only read. Returns a per-DAS summary dict.
    """
    out = Path(outdir)
    (out / 'log').mkdir(parents=True, exist_ok=True)
    (out / 'params').mkdir(parents=True, exist_ok=True)
    stamap = stamap or {}
    lines = collections.defaultdict(set)
    nfiles = collections.Counter()
    for das, path in iter_soh_files(roots, units):
        nfiles[das] += 1
        lines[das].update(read_soh_lines(path))
    unparsed = collections.Counter()
    summary = {}
    for das in sorted(lines):
        rows = sorted(lines[das])
        with open(out / 'log' / f'{das}.log', 'w') as f:
            f.writelines(f'{t}\t{msg}\n' for t, msg in rows)
        params = set()
        for t, msg in rows:
            vals = parse_soh_message(msg)
            if not vals:
                unparsed[re.sub(r'\d', '#', msg)[:50]] += 1
            params.update((t, name, v, unit) for name, v, unit in vals)
        params = sorted(params)
        with open(out / 'params' / f'{das}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['time_utc', 'param', 'value', 'unit'])
            w.writerows(params)
        summary[das] = {'files': nfiles[das], 'lines': len(rows), 'values': len(params)}
        if mseed:
            summary[das]['sds_day_files'] = write_soh_sds(
                params, out / 'sds', stamap.get(das, das), network=network, location=location)
    with open(out / 'unparsed_message_kinds.tsv', 'w') as f:
        f.writelines(f'{v}\t{k}\n' for k, v in unparsed.most_common())
    return summary
