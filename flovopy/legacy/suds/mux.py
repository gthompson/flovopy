"""PC-SUDS multiplexed (WVI/WVZ) reader: a Python DEMUX with validation and recovery.

A multiplexed PC-SUDS file is a chain of structures, each introduced by a
12-byte structure tag (``<cchii``: sync 'S', machine, id, len_struct,
len_data). The ones that matter here:

* id 5  STATIONCOMP (76 bytes): one per channel, in channel order. Bytes 0-3
  network, 4-8 station name, 9 component.
* id 6  MUXDATA (32-byte header + data): one block of samples for every
  channel. Header: netname[4], begintime (f8, epoch s), loctime (i2),
  numchans (i2), dig_rate (f4), typedata (c), descript (c), spareg (i2),
  numsamps (i4), blocksize (i4). The data hold ``blocksize`` samples of
  channel 0, then of channel 1, ... (channel-major within a block).

Win-SUDS DEMUX.EXE concatenates the blocks of each channel into one trace
(starting at the first block's begintime) and writes a DMX file. For an
undamaged file, :func:`read_mux` returns exactly the traces
``flovopy.legacy.suds.dmx.read_dmx`` reads from DEMUX's output: same ids,
start times, sampling rates, dtypes and samples.

Unlike DEMUX.EXE, which writes a header-only DMX when it meets a damaged
structure anywhere in the file, this reader validates every structure tag and
MUXDATA header and, in ``prefix`` or ``resync`` mode, keeps every intact
block. Each block is placed by its own begintime, so a missing block is a gap
(separate traces), never silently closed up. Modes:

``strict``  raise :class:`MUXDefectError` at the first defect.
``prefix``  keep blocks before the first defect.
``resync``  skip forward to the next offset that passes the MUXDATA checks,
            begins within ``RESYNC_WINDOW_S`` of the first block and is
            followed by a valid tag (or end of file); continue from there.

With ``guard_block=True`` (default) the block immediately preceding each
defect is discarded, because the damage may have begun inside its samples.

``infer_timing=True`` (off by default) also recovers blocks whose header
start was overwritten (a damage pattern in the INETER 1999-2000 archive:
from the sync byte alone up to the first 22 bytes - tag, network name and
the low 6 bytes of begintime). Such a block is accepted only if it starts
exactly where the previous accepted block ends, its last 20 header bytes
(loctime, numchans, dig_rate, typedata, descript, spareg, numsamps,
blocksize) equal those of the previous block, and a valid structure, a
similarly damaged block or end of file follows it. If its stored begintime
is still within half a sample of the previous block's end, it is used (tag
repair only). Otherwise the begintime is *inferred* as the previous block's
end time: such blocks become separate traces with
``stats.mux.timing_inferred = True``, listed in ``report['inferred_blocks']``;
their timing rests on the digitizer writing contiguous blocks (true for
every intact file in the archive).
Gzip-compressed input (``.WVZ``) is decompressed transparently; a truncated
gzip stream yields its readable prefix and is reported as a defect.
No sample repair, clock correction or id mapping is applied.
"""
from __future__ import annotations

import gzip
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from obspy import Stream, Trace, UTCDateTime
from obspy.core.util.attribdict import AttribDict
from obspy.io.dmx.core import types

__all__ = ['read_mux', 'scan_mux', 'MUXDefectError', 'MODES']

MODES = ('strict', 'prefix', 'resync')
TAG = struct.Struct('<cchii')
MUXHDR = struct.Struct('<4sdhhfcchii')        # 32 bytes
STATIONCOMP_ID, MUXDATA_ID = 5, 6
OVERWRITE_BYTES = 22                          # tag (12) + netname (4) + begintime[0:6]
RESYNC_WINDOW_S = 2 * 86400
_TIME_TOL_SAMPLES = 0.5


class MUXDefectError(ValueError):
    """Raised in ``strict`` mode; ``.report`` holds the scan report."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _read_bytes(path):
    """Return (bytes, gzip_note). Gzip input is decompressed; a damaged gzip
    stream yields what could be decompressed plus a note."""
    raw = Path(path).read_bytes()
    if raw[:2] != b'\x1f\x8b':
        return raw, None
    try:
        return gzip.decompress(raw), None
    except (OSError, EOFError, zlib.error) as exc:
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        out = b''
        try:
            out = d.decompress(raw)
        except zlib.error:
            # decompress in small pieces to keep the readable prefix
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out = b''
            for i in range(0, len(raw), 512):
                try:
                    out += d.decompress(raw[i:i + 512])
                except zlib.error:
                    break
        return out, f'gzip: {type(exc).__name__}: {exc}'


def _check_tag(blob, pos, machine):
    if pos + TAG.size > len(blob):
        return None, 'incomplete_structure_tag'
    sync, mach, kind, length, payload = TAG.unpack_from(blob, pos)
    if sync != b'S' or (machine is not None and mach != machine) or not 0 < kind < 100 \
            or min(length, payload) < 0 or length + payload <= 0:
        return None, 'invalid_structure_tag'
    if pos + TAG.size + length + payload > len(blob):
        return None, 'structure_exceeds_file'
    return (sync, mach, kind, length, payload), None


def _check_mux(blob, pos, length, payload, nchan, t_ref):
    """Validate a MUXDATA block at pos (tag start). Return (header dict, None) or (None, reason)."""
    if length != MUXHDR.size:
        return None, 'invalid_muxdata: unexpected header size'
    net, bt, _lt, nch, rate, typ, desc, _spare, _nsamp, bsize = MUXHDR.unpack_from(blob, pos + TAG.size)
    typ = typ.decode('latin-1')
    if typ not in types:
        return None, 'invalid_muxdata: unknown data type'
    if nch <= 0 or (nchan is not None and nch != nchan):
        return None, 'invalid_muxdata: channel count mismatch'
    if bsize <= 0 or nch * bsize * np.dtype(types[typ]).itemsize != payload:
        return None, 'invalid_muxdata: block size/data size mismatch'
    if not np.isfinite(rate) or not 0 < rate <= 10000:
        return None, 'invalid_muxdata: invalid sampling rate'
    if not np.isfinite(bt) or not 1900 <= UTCDateTime(bt).year <= 2100:
        return None, 'invalid_muxdata: implausible begintime'
    if t_ref is not None and abs(bt - t_ref) > RESYNC_WINDOW_S:
        return None, 'invalid_muxdata: begintime far from first block'
    return {'offset': pos, 'network': net.decode('latin-1').strip('\x00 '), 'begintime': bt,
            'numchans': nch, 'rate': float(rate), 'typedata': typ,
            'descript': desc.decode('latin-1'), 'blocksize': bsize,
            'data_offset': pos + TAG.size + length, 'payload': payload,
            'timing_inferred': False, 'header_repaired': False}, None


def _samples_ok(blob, hdr, sample_range):
    if sample_range is None:
        return True
    a = np.frombuffer(blob, dtype=types[hdr['typedata']], count=hdr['numchans'] * hdr['blocksize'],
                      offset=hdr['data_offset'])
    return bool(a.min() >= sample_range[0] and a.max() <= sample_range[1])


def _infer_block(blob, pos, prev, machine):
    """Try to accept a block at pos whose header start is damaged.

    ``prev`` is the previous accepted block header dict. The block must start
    exactly where ``prev`` ends, its header tail (loctime .. blocksize, the
    last 20 header bytes) must equal ``prev``'s, and a valid structure, a
    block with the same header tail, or end of file must follow it. If the
    stored begintime is within half a sample of ``prev``'s end time it is
    kept (only the tag was damaged: ``timing_inferred`` False); otherwise
    begintime is inferred as ``prev``'s end time. Returns a header dict or None.
    """
    size = TAG.size + MUXHDR.size + prev['payload']
    end = pos + size
    if pos != prev['offset'] + size or end > len(blob):
        return None
    tail = slice(TAG.size + 12, TAG.size + MUXHDR.size)         # loctime .. blocksize
    ptail = blob[prev['offset']:prev['offset'] + size][tail]
    if blob[pos:end][tail] != ptail:
        return None
    if end != len(blob) and _check_tag(blob, end, machine)[1] is not None \
            and blob[end:end + TAG.size + MUXHDR.size][tail] != ptail:
        return None
    expect = prev['begintime'] + prev['blocksize'] / prev['rate']
    stored = struct.unpack_from('<d', blob, pos + TAG.size + 4)[0]
    inferred = not (np.isfinite(stored) and abs(stored - expect) <= _TIME_TOL_SAMPLES / prev['rate'])
    hdr = dict(prev)
    hdr.update(offset=pos, begintime=expect if inferred else stored,
               data_offset=pos + TAG.size + MUXHDR.size, timing_inferred=inferred,
               header_repaired=True)
    return hdr


def scan_mux(blob, *, resync=False, infer_timing=False, sample_range=None):
    """Walk a multiplexed SUDS byte string.

    Returns (channels, blocks, defects, header_structs): channels are
    (network, station, component) from STATIONCOMP structures in order,
    blocks are validated MUXDATA header dicts (with ``segment`` = number of
    defects before it, and ``timing_inferred`` True for blocks accepted by
    ``infer_timing``), defects are dicts (start, end, reason).
    """
    n = len(blob)
    machine = blob[1:2] if n >= 2 and blob[:1] == b'S' else None
    channels, blocks, defects, structs = [], [], [], []
    t_ref, pos = None, 0
    while pos < n:
        tag, reason = _check_tag(blob, pos, machine)
        hdr = None
        if not reason and tag[2] == MUXDATA_ID:
            hdr, reason = _check_mux(blob, pos, tag[3], tag[4], len(channels) or None, t_ref)
            if not reason and not _samples_ok(blob, hdr, sample_range):
                hdr, reason = None, 'invalid_muxdata: samples out of range'
        if reason and infer_timing and blocks:
            inf = _infer_block(blob, pos, blocks[-1], machine)
            if inf is not None and _samples_ok(blob, inf, sample_range):
                inf['segment'] = len(defects)
                inf['damage_reason'] = reason
                blocks.append(inf)
                pos = inf['data_offset'] + inf['payload']
                continue
        if reason:
            start = pos
            q = -1
            if resync:
                q = pos + 1
                while True:
                    q = blob.find(b'S', q)
                    if q < 0:
                        break
                    t2, r2 = _check_tag(blob, q, machine)
                    if not r2 and t2[2] == MUXDATA_ID:
                        h2, r3 = _check_mux(blob, q, t2[3], t2[4], len(channels) or None, t_ref)
                        nxt = q + TAG.size + t2[3] + t2[4]
                        if not r3 and _samples_ok(blob, h2, sample_range) and (nxt == n or _check_tag(blob, nxt, machine)[1] is None):
                            break
                    q += 1
            defects.append({'start': start, 'end': n if q < 0 else q, 'reason': reason})
            if q < 0:
                break
            pos = q
            continue
        kind, length = tag[2], tag[3]
        if kind == STATIONCOMP_ID and not blocks and length >= 10:
            body = blob[pos + TAG.size:pos + TAG.size + length]
            channels.append((body[0:4].decode('latin-1').strip('\x00 '),
                             body[4:9].decode('latin-1').strip('\x00 '),
                             body[9:10].decode('latin-1').strip('\x00 ')))
        elif hdr is not None:
            if t_ref is None:
                t_ref = hdr['begintime']
            hdr['segment'] = len(defects)
            blocks.append(hdr)
        else:
            structs.append((kind, pos))
        pos += TAG.size + tag[3] + tag[4]
    return channels, blocks, defects, structs


def _assemble(blob, channels, blocks):
    """Turn validated blocks into traces, split wherever block times are not contiguous."""
    stream = Stream()
    if not blocks:
        return stream, 0
    nch = blocks[0]['numchans']
    if len(channels) != nch:
        channels = [('', f'CH{k:02d}', '') for k in range(nch)]
    # group consecutive blocks into contiguous runs (same rate/type/blocksize, expected start time)
    runs, cur = [], [blocks[0]]
    for b in blocks[1:]:
        p = cur[-1]
        expect = p['begintime'] + p['blocksize'] / p['rate']
        if (b['rate'] == p['rate'] and b['typedata'] == p['typedata'] and b['numchans'] == p['numchans']
                and b['timing_inferred'] == p['timing_inferred']
                and abs(b['begintime'] - expect) <= _TIME_TOL_SAMPLES / p['rate']):
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    for run in runs:
        dt = types[run[0]['typedata']]
        per = [[] for _ in range(nch)]
        for b in run:
            arr = np.frombuffer(blob, dtype=dt, count=nch * b['blocksize'], offset=b['data_offset'])
            arr = arr.reshape(nch, b['blocksize'])
            for k in range(nch):
                per[k].append(arr[k])
        for k, (net, sta, comp) in enumerate(channels):
            tr = Trace(data=np.concatenate(per[k]).copy())
            tr.stats.network = net or run[0]['network']
            tr.stats.station = sta
            tr.stats.channel = comp
            tr.stats.sampling_rate = run[0]['rate']
            tr.stats.starttime = UTCDateTime(run[0]['begintime'])
            tr.stats.mux = AttribDict({'blocks': len(run), 'first_block_offset': run[0]['offset'],
                                       'blocksize': run[0]['blocksize'],
                                       'typedata': run[0]['typedata'], 'channel_index': k,
                                       'timing_inferred': run[0]['timing_inferred']})
            stream.append(tr)
    return stream, len(runs)


def read_mux(path, *, mode='strict', guard_block=True, infer_timing=False, sample_range=None):
    """Read a multiplexed PC-SUDS file (WVI, or gzip-compressed WVZ).

    Returns (Stream, report). For an undamaged file the Stream equals
    ``read_dmx()`` of DEMUX.EXE's output. With ``mode='prefix'`` or
    ``'resync'`` every intact MUXDATA block is kept (minus the guard block
    before each defect) and traces are split wherever block start times are
    not contiguous; ``report`` lists defects, skipped bytes and dropped blocks.
    ``infer_timing=True`` additionally recovers blocks with an overwritten
    header start (see module docstring); those traces carry
    ``stats.mux.timing_inferred = True`` and ``report['inferred_blocks']``
    lists them. Works in every mode; in ``strict`` mode a file whose only
    damage is such headers is not an error.
    ``sample_range=(lo, hi)`` treats a block with any sample outside the range
    as damaged (e.g. ``(0, 4095)`` for 12-bit offset-binary data); damaged
    headers are often followed by garbage samples.
    """
    if mode not in MODES:
        raise ValueError('mode must be one of %s' % (MODES,))
    path = Path(path)
    blob, gz_note = _read_bytes(path)
    channels, blocks, defects, _ = scan_mux(blob, resync=(mode == 'resync'), infer_timing=infer_timing,
                                         sample_range=sample_range)
    if gz_note:
        defects.append({'start': len(blob), 'end': len(blob), 'reason': gz_note})
    raw = path.read_bytes()
    report = {'method': mode, 'source_sha256': hashlib.sha256(raw).hexdigest(),
              'source_bytes': len(raw), 'decoded_bytes': len(blob), 'gzip': raw[:2] == b'\x1f\x8b',
              'channels': ['.'.join(c) for c in channels],
              'valid_prefix_bytes': defects[0]['start'] if defects else len(blob),
              'stop_reason': defects[0]['reason'] if defects else 'end_of_file',
              'partial': bool(defects), 'defects': defects,
              'skipped_bytes': sum(d['end'] - d['start'] for d in defects),
              'blocks_found': len(blocks), 'guard_blocks_dropped': 0,
              'infer_timing': infer_timing, 'sample_range': sample_range,
              'repaired_blocks': [{'offset': b['offset'], 'begintime': UTCDateTime(b['begintime']).isoformat(),
                                   'timing_inferred': b['timing_inferred'],
                                   'damage_reason': b['damage_reason']}
                                  for b in blocks if b['header_repaired']]}
    report['inferred_blocks'] = [b for b in report['repaired_blocks'] if b['timing_inferred']]
    report['timing_inferred'] = bool(report['inferred_blocks'])
    if defects and mode == 'strict':
        raise MUXDefectError('%s: %s at byte %d of %d' % (path.name, report['stop_reason'],
                                                          report['valid_prefix_bytes'], len(blob)), report)
    if mode == 'prefix':
        blocks = [b for b in blocks if b['segment'] == 0]
    if defects and guard_block and blocks:
        last = {}
        for i, b in enumerate(blocks):
            last[b['segment']] = i
        # a block is a guard victim if a defect follows it (its segment < number of defects
        # that begin after the block); gzip truncation counts as a defect at the end
        n_def = len(defects) if mode == 'resync' else 1
        drop = {i for seg, i in last.items() if seg < n_def}
        blocks = [b for i, b in enumerate(blocks) if i not in drop]
        report['guard_blocks_dropped'] = len(drop)
    report['blocks_used'] = len(blocks)
    stream, nruns = _assemble(blob, channels, blocks)
    report['contiguous_runs'] = nruns
    report['inferred_blocks_used'] = sum(b['timing_inferred'] for b in blocks)
    report['repaired_blocks_used'] = sum(b['header_repaired'] for b in blocks)
    if defects or report['repaired_blocks']:
        for tr in stream:
            tr.stats.mux_recovery = AttribDict({k: v for k, v in report.items() if k != 'channels'})
    return stream, report
