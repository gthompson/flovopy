"""Reader for the pre-SUDS multiplexed event files (WVA) of the VDAP acquisition PC.

These are NOT PC-SUDS files: there are no structure tags, so ``read_mux`` cannot
read them. They hold the same event as the SUDS DMX file of the same name, and for
the channels the DMX kept, :func:`read_wva` returns the traces
``flovopy.legacy.suds.dmx.read_dmx`` reads from it: same ids, start times, sampling
rates, dtypes and samples.

The layout was worked out from five Pinatubo files of 13 June 1991
(910613A1-A5.WVA) and checked against their DMX files; no format description was
available. All values are little-endian::

    0     u2      255 (format marker)
    2     u2      samples per channel in a block (512)
    4     u2      number of channels (16)
    6     f4      sampling rate, Hz
    10    16 u2   channel numbers
    42    16 u2   gain (1 for channel 0, 4 for the others in every file seen)
    74    16 u2   0 or 1 per channel; probably whether it took part in triggering
                  (1 for the vertical stations, 0 for PPOE, PPON and unused inputs)
    138   16 x 24 bytes: station name (from byte 0), channel number (u2 at byte 10)
    522   10 bytes  C ``timeb``: probably the trigger time
    532   10 bytes  C ``timeb``: time of the first sample (= DMX start time)
    1024  samples: u2 offset binary; each block holds 512 samples of channel 0,
          then 512 of channel 1, ...

A ``timeb`` is epoch seconds (i4), milliseconds (u2), minutes west of Greenwich (i2)
and a daylight-saving flag (i2). The flag says that the zone observes daylight time,
not that it was in force: it is also set in the Pinatubo files of November and
December 1991. Epoch seconds were made from the PC's wall clock with that time zone,
so they are UTC only if the PC clock was on that zone's time. At Pinatubo it was not.
Pinatubo files before 26 May 1991 have zone and flag 0 although MDETECT did convert
from California time, so ``pc_clock_start`` is 7 h too late for them. Times are returned as stored, like those of ``read_dmx``;
``stats.wva.pc_clock_start`` is the PC wall clock itself.
"""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np
from obspy import Stream, Trace, UTCDateTime
from obspy.core.util.attribdict import AttribDict

__all__ = ['read_wva', 'is_wva', 'WVADefectError']

MARKER = 255
MAX_CHANNELS = 16                              # the per-channel header arrays have 16 slots
DATA_OFFSET = 1024
NAME_OFFSET, NAME_STEP, NAME_LENGTH = 138, 24, 10
TRIGGER_OFFSET, START_OFFSET = 522, 532
UNUSED_NAMES = ('XXXX', '')
MODES = ('strict', 'prefix')
_HEAD = struct.Struct('<HHHf')
_TIMEB = struct.Struct('<iHhh')


class WVADefectError(ValueError):
    """The file is not a WVA file or, in ``strict`` mode, is not complete."""


def _head(blob):
    """Return (blocksize, nchan, rate), or None if the header is not a WVA header."""
    if len(blob) < DATA_OFFSET:
        return None
    marker, blocksize, nchan, rate = _HEAD.unpack_from(blob, 0)
    if marker != MARKER or not 0 < blocksize <= 8192 or not 0 < nchan <= MAX_CHANNELS:
        return None
    if not (np.isfinite(rate) and 0 < rate <= 10000):
        return None
    return blocksize, nchan, float(rate)


def is_wva(path):
    """True if the file starts with a plausible WVA header."""
    with open(path, 'rb') as f:
        return _head(f.read(DATA_OFFSET)) is not None


def _us_dst(standard):
    """True if US daylight time (1987-2006 rule, as in the C library) was in force at
    ``standard``, a time on the zone's standard clock."""
    start = UTCDateTime(standard.year, 4, 1, 2)
    start += (6 - start.weekday) % 7 * 86400            # first Sunday in April, 02:00
    end = UTCDateTime(standard.year, 10, 31, 1)
    end -= (end.weekday + 1) % 7 * 86400                # last Sunday in October, 01:00 standard
    return start <= standard < end


def _timeb(blob, offset):
    seconds, ms, zone, dst = _TIMEB.unpack_from(blob, offset)
    if seconds <= 0 or ms > 999 or abs(zone) > 14 * 60:
        return None
    time = UTCDateTime(ns=(seconds * 1000 + ms) * 1_000_000)
    standard = time - zone * 60
    return {'time': time, 'timezone_minutes_west': zone, 'dst': bool(dst),
            'pc_clock': standard + (3600 if dst and _us_dst(standard) else 0)}


def read_wva(path, *, mode='strict', keep_unused=False):
    """Read a WVA file. Returns (Stream, report).

    Channels named ``XXXX`` (unused inputs, absent from the DMX) are skipped unless
    ``keep_unused`` is True; they then get their channel number as location code,
    because they would otherwise share one id. Data are raw counts (uint16, 2048
    offset not removed). Each trace has ``stats.wva`` with the channel number, gain,
    trigger flag, trigger time, time-zone setting and PC wall-clock start.

    A file that ends inside a block raises :class:`WVADefectError` in ``strict``
    mode; ``prefix`` keeps the complete blocks. The format has no per-block header,
    so damage inside the samples cannot be detected.
    """
    if mode not in MODES:
        raise ValueError('mode must be one of %s' % (MODES,))
    path = Path(path)
    blob = path.read_bytes()
    head = _head(blob)
    if head is None:
        raise WVADefectError('%s: not a WVA file' % path.name)
    blocksize, nchan, rate = head
    start, trigger = _timeb(blob, START_OFFSET), _timeb(blob, TRIGGER_OFFSET)
    if start is None:
        raise WVADefectError('%s: invalid start time' % path.name)

    nblocks, extra = divmod(len(blob) - DATA_OFFSET, 2 * nchan * blocksize)
    if mode == 'strict' and (extra or not nblocks):
        raise WVADefectError('%s: %s' % (path.name, 'incomplete last block (%d bytes)' % extra
                                         if extra else 'no samples'))
    data = np.frombuffer(blob, '<u2', count=nblocks * nchan * blocksize, offset=DATA_OFFSET)
    data = data.reshape(nblocks, nchan, blocksize).transpose(1, 0, 2).reshape(nchan, -1)
    numbers = struct.unpack_from('<%dH' % nchan, blob, 10)
    gains = struct.unpack_from('<%dH' % nchan, blob, 42)
    flags = struct.unpack_from('<%dH' % nchan, blob, 74)

    stream, names = Stream(), []
    for k in range(nchan):
        pos = NAME_OFFSET + k * NAME_STEP
        name = blob[pos:pos + NAME_LENGTH].split(b'\0')[0].decode('latin-1').strip()
        names.append(name)
        unused = name.upper() in UNUSED_NAMES
        if not nblocks or (unused and not keep_unused):
            continue
        tr = Trace(data=data[k].astype(np.uint16))
        tr.stats.network, tr.stats.station, tr.stats.channel = 'unk', name, '_'     # as in the DMX
        if unused:
            tr.stats.location = '%02d' % numbers[k]
        tr.stats.sampling_rate = rate
        tr.stats.starttime = start['time']
        tr.stats.wva = AttribDict({
            'channel_number': numbers[k], 'gain': gains[k], 'trigger_flag': flags[k],
            'trigger_time': trigger['time'] if trigger else None,
            'timezone_minutes_west': start['timezone_minutes_west'], 'dst': start['dst'],
            'pc_clock_start': start['pc_clock']})
        stream.append(tr)
    report = {'method': mode, 'source_sha256': hashlib.sha256(blob).hexdigest(),
              'source_bytes': len(blob), 'channels': names, 'blocksize': blocksize,
              'blocks_used': nblocks, 'trailing_bytes': extra,
              'partial': bool(extra or not nblocks), 'start': start, 'trigger': trigger}
    return stream, report
