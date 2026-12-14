"""PC-SUDS demultiplexed (DMX) reader with structural validation and recovery.

ObsPy's DMX reader (``obspy.io.dmx``) trusts every structure tag. A corrupt tag
with negative or zero lengths makes it seek backwards and re-read the same bytes
forever, allocating traces until memory runs out; it also decodes header text as
UTF-8 and fails on bytes such as 0xfd that occur in real PC-SUDS headers. This
module walks the same structures itself and never hands raw file bytes to ObsPy.

Every structure tag (``<cchii``: sync, machine, id, len_struct, len_data) and
every trace descriptor (id 7) is validated before use. The first failed check is
a *defect*. Three modes decide what happens next:

``strict``  raise :class:`DMXDefectError` at the first defect.
``prefix``  keep complete traces before the first defect and stop there.
``resync``  skip forward to the next offset that passes the same checks plus a
            begin-time window and a valid following tag, and continue. Skipped
            byte ranges are reported.

With ``guard_last_trace=True`` (default) the trace immediately preceding each
defect is discarded as a precaution, because the damage may have begun inside
its samples. In ``prefix`` mode an independent SUD2ASC text file can instead
confirm traces sample by sample (``ascii_file``).

Trace descriptors are normally 64 bytes. Some PC-SUDS files (Montserrat ASN,
1996-97) write a 96-byte descriptor: the same 64-byte layout followed by 32
reserved bytes. Both sizes are read; the reserved bytes are skipped and kept
in ``stats.dmx.descriptor_extra``. ObsPy rejects the 96-byte form.

No byte edits, clock corrections, sample repairs, ID mapping or count offsets
are applied. Header text is decoded as latin-1 (identical to ASCII for ASCII
headers). For an undamaged file the returned Stream equals ObsPy's.
"""
from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path

import numpy as np
from obspy import Stream, Trace, UTCDateTime
from obspy.core.util.attribdict import AttribDict
from obspy.io.dmx.core import descript_trace_dtypes, structtag_dtypes, types

__all__ = ['read_dmx', 'scan_dmx', 'inspect_prefix', 'compare_ascii',
           'recover_dmx_prefix', 'DMXDefectError', 'MODES']

MODES = ('strict', 'prefix', 'resync')
TAG = struct.Struct('<cchii')
DESCRIPTOR_SIZE = descript_trace_dtypes.itemsize
DESCRIPTOR_SIZES = (DESCRIPTOR_SIZE, 96)   # 96: 64-byte layout + 32 reserved bytes
RESYNC_WINDOW_S = 2 * 86400       # resync candidates must start within this of the first trace
_STATION = re.compile(r'[A-Za-z0-9_]{1,5}')


class DMXDefectError(ValueError):
    """Raised in ``strict`` mode; ``.report`` holds the scan report."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _decode(record, dtypes):
    out = AttribDict()
    for key, (fmt, _) in dtypes.fields.items():
        value = record[key]
        out[key] = value.decode('latin-1') if 'S' in str(fmt) else value
    return out


def _check_tag(blob, pos, machine):
    """Return (tag tuple, None) if a structure tag at pos is valid, else (None, reason)."""
    if pos + TAG.size > len(blob):
        return None, 'incomplete_structure_tag'
    sync, mach, kind, length, payload = TAG.unpack_from(blob, pos)
    if sync != b'S' or (machine is not None and mach != machine) or not 0 < kind < 100 \
            or min(length, payload) < 0 or length + payload <= 0:
        return None, 'invalid_structure_tag'
    if pos + TAG.size + length + payload > len(blob):
        return None, 'structure_exceeds_file'
    return (sync, mach, kind, length, payload), None


def _check_trace(blob, pos, length, payload):
    """Validate a trace descriptor at pos (tag start). Return (descriptor record, None) or (None, reason)."""
    if length not in DESCRIPTOR_SIZES:
        return None, 'invalid_trace_descriptor: unexpected trace descriptor size'
    desc = np.frombuffer(blob, dtype=descript_trace_dtypes, count=1, offset=pos + TAG.size)[0]
    dtype = desc['datatype'].decode('latin-1')
    n = int(desc['length'])
    if dtype not in types or n < 0 or n * np.dtype(types[dtype]).itemsize != payload:
        return None, 'invalid_trace_descriptor: sample count/data size mismatch'
    rate = float(desc['rate'])
    if not np.isfinite(rate) or not 0 < rate <= 10000:
        return None, 'invalid_trace_descriptor: invalid sampling rate'
    t = float(desc['begintime'])
    if not np.isfinite(t) or not 1900 <= UTCDateTime(t).year <= 2100:
        return None, 'invalid_trace_descriptor: implausible recorded year'
    if not _STATION.fullmatch(desc['st_name'].decode('latin-1').strip()):
        return None, 'invalid_trace_descriptor: invalid station text'
    if np.dtype(types[dtype]).kind == 'f':
        data = np.frombuffer(blob, dtype=types[dtype], count=n, offset=pos + TAG.size + length)
        if not np.isfinite(data).all():
            return None, 'invalid_trace_descriptor: nonfinite waveform samples'
    return desc, None


def _resync_ok(blob, pos, machine, t_ref):
    """Stricter test for an offset found by scanning: valid tag, valid descriptor
    (if a trace) starting near the file's other traces, and a valid next tag (or EOF)."""
    tag, reason = _check_tag(blob, pos, machine)
    if reason:
        return False
    _, _, kind, length, payload = tag
    if kind == 7:
        desc, reason = _check_trace(blob, pos, length, payload)
        if reason or (t_ref is not None and abs(float(desc['begintime']) - t_ref) > RESYNC_WINDOW_S):
            return False
    nxt = pos + TAG.size + length + payload
    return nxt == len(blob) or _check_tag(blob, nxt, machine)[1] is None


def scan_dmx(blob, *, resync=False):
    """Walk the structures of a DMX byte string.

    Returns (records, defects): records are dicts for every valid trace
    descriptor (``offset``, ``segment``, ``descriptor`` record, ``tag``) and
    defects are dicts (``start``, ``end``, ``reason``); ``end`` is the offset
    where reading resumed, or the file length if it never did.
    """
    n = len(blob)
    machine = blob[1:2] if n >= 2 and blob[:1] == b'S' else None
    records, defects, t_ref, pos = [], [], None, 0
    while pos < n:
        tag, reason = _check_tag(blob, pos, machine)
        desc = None
        if not reason and tag[2] == 7:
            desc, reason = _check_trace(blob, pos, tag[3], tag[4])
        if reason:
            start = pos
            if resync:
                q = pos + 1
                while True:
                    q = blob.find(b'S', q)
                    if q < 0 or _resync_ok(blob, q, machine, t_ref):
                        break
                    q += 1
            defects.append({'start': start, 'end': n if (not resync or q < 0) else q, 'reason': reason})
            if not resync or q < 0:
                break
            pos = q
            continue
        if desc is not None:
            if t_ref is None:
                t_ref = float(desc['begintime'])
            records.append({'offset': pos, 'segment': len(defects), 'descriptor': desc, 'tag': tag})
        pos += TAG.size + tag[3] + tag[4]
    return records, defects


def _trace(blob, rec):
    pos, desc = rec['offset'], rec['descriptor']
    _, _, _, length, _ = rec['tag']
    d = _decode(desc, descript_trace_dtypes)
    data = np.frombuffer(blob, dtype=types[d.datatype], count=int(d.length),
                         offset=pos + TAG.size + length).copy()
    tr = Trace(data=data)
    tr.stats.network = d.network.strip()
    tr.stats.station = d.st_name.strip()
    tr.stats.channel = d.component
    tr.stats.sampling_rate = d.rate
    tr.stats.starttime = UTCDateTime(d.begintime)
    tag = _decode(np.frombuffer(blob, dtype=structtag_dtypes, count=1, offset=pos)[0], structtag_dtypes)
    tr.stats.dmx = AttribDict({'descripttrace': d, 'structtag': tag})
    if length > DESCRIPTOR_SIZE:
        start = pos + TAG.size + DESCRIPTOR_SIZE
        tr.stats.dmx['descriptor_extra'] = blob[start:pos + TAG.size + length]
    return tr


def read_dmx(path, *, mode='strict', guard_last_trace=True, ascii_file=None, station=None):
    """Read a PC-SUDS DMX file without ObsPy's unbounded loop.

    Returns (Stream, report). For a clean file the Stream matches
    ``obspy.read(path, format='DMX')`` and ``report['partial']`` is False;
    traces then carry no ``dmx_recovery`` stats. Otherwise every returned trace
    has ``stats.dmx_recovery`` (the report plus ``trace_offset`` and
    ``segment``: 0 before the first defect, k after the k-th resync).
    ``station`` keeps only traces whose st_name matches (as ObsPy's reader).
    """
    if mode not in MODES:
        raise ValueError('mode must be one of %s' % (MODES,))
    if ascii_file is not None and mode != 'prefix':
        raise ValueError('ascii_file is only supported with mode="prefix"')
    path = Path(path)
    blob = path.read_bytes()
    records, defects = scan_dmx(blob, resync=(mode == 'resync'))
    first = defects[0]['start'] if defects else len(blob)
    report = {'method': {'strict': 'strict', 'prefix': 'validated_prefix', 'resync': 'resync'}[mode],
              'source_sha256': hashlib.sha256(blob).hexdigest(), 'source_bytes': len(blob),
              'valid_prefix_bytes': first, 'stop_reason': defects[0]['reason'] if defects else 'end_of_file',
              'partial': bool(defects), 'defects': defects,
              'skipped_bytes': sum(d['end'] - d['start'] for d in defects),
              'discarded_guard_trace': False, 'discarded_guard_traces': 0, 'ascii_compared': False}
    if defects and mode == 'strict':
        raise DMXDefectError('%s: %s at byte %d of %d' % (path.name, report['stop_reason'], first, len(blob)), report)
    if station is not None:
        records = [r for r in records if r['descriptor']['st_name'].decode('latin-1').strip() == station]
    if defects and ascii_file is not None and Path(ascii_file).exists():
        stream = Stream([_trace(blob, r) for r in records])
        comparison = compare_ascii(ascii_file, stream)
        report.update(ascii_compared=True, ascii_comparison=comparison)
        accepted = 0
        for rec in comparison.get('traces', []):
            if rec['trace_index'] != accepted or rec['status'] != 'match':
                break
            accepted += 1
        if accepted < len(records):
            report['valid_prefix_bytes'] = records[accepted]['offset']
        records = records[:accepted]
    elif defects and guard_last_trace:
        # drop the last trace before each defect (segment k ends at defect k)
        last = {}
        for i, r in enumerate(records):
            last[r['segment']] = i
        drop = {i for seg, i in last.items() if seg < len(defects)}
        if drop:
            if 0 in last and last[0] in drop:
                report['valid_prefix_bytes'] = records[last[0]]['offset']
            records = [r for i, r in enumerate(records) if i not in drop]
            report.update(discarded_guard_trace=True, discarded_guard_traces=len(drop))
    report['accepted_traces'] = len(records)
    stream = Stream([_trace(blob, r) for r in records])
    if defects:
        for tr, rec in zip(stream, records):
            tr.stats.dmx_recovery = AttribDict({**report, 'trace_offset': rec['offset'],
                                                'segment': rec['segment']})
    return stream, report


# --- compatibility API of the former flovopy.core.dmx_recovery ---------------

def inspect_prefix(blob):
    """Return (stop_offset, trace summaries, reason) for complete traces before the first defect."""
    records, defects = scan_dmx(blob, resync=False)
    traces = []
    for r in records:
        d = r['descriptor']
        dtype = d['datatype'].decode('latin-1')
        n = int(d['length'])
        data = np.frombuffer(blob, dtype=types[dtype], count=n, offset=r['offset'] + TAG.size + r['tag'][3])
        station = d['st_name'].decode('latin-1').strip()
        traces.append({'offset': r['offset'], 'station': station,
                       'network': d['network'].decode('latin-1').strip(),
                       'component': d['component'].decode('latin-1').strip(), 'npts': n,
                       'rate': float(d['rate']), 'recorded_epoch': float(d['begintime']),
                       'constant': bool(n and np.all(data == data[0])),
                       'irig': station.upper().startswith('IRIG')})
    if defects:
        return defects[0]['start'], traces, defects[0]['reason']
    return len(blob), traces, 'end_of_file'


def recover_dmx_prefix(path, *, ascii_file=None, guard_last_trace=True):
    """Former API: ``read_dmx(path, mode='prefix', ...)``."""
    return read_dmx(path, mode='prefix', ascii_file=ascii_file, guard_last_trace=guard_last_trace)


def compare_ascii(path, stream):
    """Compare complete SUD2ASC trace blocks with stream traces, in order;
    an incomplete block is not evidence."""
    if not path or not Path(path).exists():
        return {'status': 'not_available'}
    text = Path(path).read_bytes().decode('cp1252')
    results, index = [], 0
    for block in re.split(r'(?m)^\$\s+', text):
        if not re.match(r'7\s+\d+\s*;', block):
            continue
        fields, data, samples = {}, [], False
        for line in block.splitlines():
            if ';' in line:
                value, key = line.split(';', 1)
                fields[key.strip()] = value.strip()
                if key.strip() == 'rate correction':
                    samples = True
            elif samples:
                try:
                    data.extend(float(v) for v in line.split())
                except ValueError:
                    break
        try:
            n = int(fields['number of samples'])
        except (KeyError, ValueError):
            continue
        if len(data) != n:
            results.append({'trace_index': index, 'status': 'incomplete_ascii', 'samples': len(data), 'declared': n})
        elif index >= len(stream):
            results.append({'trace_index': index, 'status': 'extra_ascii_trace'})
        else:
            tr = stream[index]
            same = fields.get('station name') == tr.stats.station and n == tr.stats.npts \
                and np.array_equal(tr.data, np.asarray(data))
            results.append({'trace_index': index, 'status': 'match' if same else 'mismatch', 'samples': n,
                            'ascii_station': fields.get('station name'), 'binary_station': tr.stats.station,
                            'different_samples': int(np.count_nonzero(tr.data != np.asarray(data)))
                            if n == tr.stats.npts else None})
        index += 1
    return {'status': 'compared', 'traces': results}
