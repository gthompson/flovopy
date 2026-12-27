"""Hourly binary SSAM files (.FFT) written by MDETECT, one spectrum per channel about every 61 s.

A file is a chain of SUDS-style blocks: a 12-byte tag ('S', machine code, i2 id, i4 structure
length, i4 data length) and a structure, all little-endian. The IDs are MDETECT's own; standard
SUDS uses 31 and 32 for other things::

    31  header, 232 bytes: u2 channels (16), u2 bands (16), 16 names of 5 characters,
        20 bytes not identified, 16 pairs of f4 band limits (Hz)
    32  one record, 520 bytes: u2 channels, u2 bands, i4 time, u2 value[channel][band]

A new header is written whenever the program starts, so a file can hold several and the channel
list can change inside it. The time is epoch seconds on MDETECT's clock, the same clock as the
waveform headers of the time; it is returned as stored. Values equal the text SSAM files made
from them, whose labels are these times cut to the minute.
"""
from pathlib import PurePosixPath
import re
import struct

import numpy as np
import pandas as pd

from .common import file_metadata, finish, input_members

_TAG = struct.Struct('<cchii')
_NAME = re.compile(r'(\d{8})\.FFT$', re.I)
HEADER, RECORD = 31, 32


def _blocks(blob):
    """Yield (id, structure) and finally ('rest', number of bytes left over)."""
    p = 0
    while p + _TAG.size <= len(blob):
        sync, _, kind, length, data = _TAG.unpack_from(blob, p)
        if sync != b'S' or length < 0 or data < 0 or p + _TAG.size + length + data > len(blob):
            break
        yield kind, blob[p + _TAG.size:p + _TAG.size + length]
        p += _TAG.size + length + data
    yield 'rest', len(blob) - p


def _header(block):
    channels, bands = struct.unpack_from('<HH', block)
    if len(block) != 24 + 5 * channels + 8 * bands:
        raise ValueError(f'SSAM header of {len(block)} bytes for {channels} channels and {bands} bands')
    names = [block[4 + 5 * i:9 + 5 * i].split(b'\0')[0].decode('latin-1').strip() for i in range(channels)]
    limits = np.frombuffer(block, '<f4', 2 * bands, 24 + 5 * channels).reshape(bands, 2)
    if not np.isfinite(limits).all() or (limits[:, 0] < 0).any() or (limits[:, 1] <= limits[:, 0]).any():
        raise ValueError('SSAM header has invalid band limits')
    return names, bands, limits


def read_ssam_fft(source, *, strict=False, unused=('XXXX',)):
    """Read .FFT files from a file, ZIP or folder into a BOBDataset like that of ``read_ssam``.

    One row per time and named channel; ``series`` is the channel name and ``source_line`` the
    number of the record in its file, from 1. ``unused`` names (any case) are left out.
    ``name_offset_s`` is the hour in the file name (YYMMDDHH) minus the hour of the stored time,
    in seconds: the shift between the program's local clock and its stored time.
    A file cut off inside a record keeps its complete records and gets a line in ``errors``.
    """
    skip = {u.upper() for u in unused}
    parts, errors, files, limits, channels = [], [], [], None, 0
    for name, blob in input_members(source):
        base = _NAME.search(PurePosixPath(name).name)
        if not base:
            continue
        info, names, n = file_metadata(name, blob), None, 0
        times, slots, values = [], [], []
        def fail(reason):
            errors.append(dict(source_file=name, source_line=n, raw_line='', reason=reason))
        for kind, block in _blocks(blob):
            if kind == 'rest':
                if block:
                    fail(f'{block} bytes left after the last complete record')
            elif kind == HEADER:
                names, bands, new = _header(block)
                if limits is not None and not np.array_equal(limits, new):
                    raise ValueError(f'{name}: band limits differ from those of the earlier files')
                limits = new
            elif kind == RECORD:
                n += 1
                if names is None:
                    fail('record before any header')
                    continue
                shape = struct.unpack_from('<HH', block)
                if shape != (len(names), bands) or len(block) != 8 + 2 * len(names) * bands:
                    fail(f'record shape {shape} does not match its header')
                    continue
                stamp, = struct.unpack_from('<i', block, 4)
                used = [i for i, c in enumerate(names) if c and c.upper() not in skip]
                table = np.frombuffer(block, '<u2', len(names) * bands, 8).reshape(len(names), bands)
                times += [stamp] * len(used)
                slots += [(names[i], i, n) for i in used]
                values.append(table[used])
            else:
                fail(f'unknown structure {kind}')
        info['records'] = n
        files.append(info)
        if not times:
            continue
        frame = pd.DataFrame(slots, columns=['series', 'channel_slot', 'source_line'])
        frame.insert(1, 'source_file', name)
        frame['recorded_time'] = pd.to_datetime(np.array(times), unit='s')
        label = pd.to_datetime('19' + base[1], format='%Y%m%d%H', errors='coerce')
        frame['name_offset_s'] = (label - frame.recorded_time.dt.floor('h')).dt.total_seconds()
        block = np.concatenate(values).astype(float)
        frame = pd.concat([frame, pd.DataFrame(block, columns=[f'value_{i + 1:02d}_raw' for i in range(bands)])], axis=1)
        parts.append(frame)
    if not files:
        raise ValueError('No .FFT inputs found.')
    rows = pd.concat(parts, ignore_index=True) if parts else []
    result = finish(rows, dict(format='mdetect_fft', files=files, time_basis='MDETECT clock, as stored'), errors,
                    missing_values=(), strict=strict)
    result.metadata.update(
        observable='SSAM band values', quantity='reported_band_amplitude',
        units='arbitrary units; amplitude scaling unverified', expected_fields=0 if limits is None else len(limits),
        band_policy='Band limits stored in the file headers',
        band_definitions=[] if limits is None else [
            dict(name=f'BN{i + 1:02d}', low_hz=round(float(a), 4), high_hz=round(float(b), 4))
            for i, (a, b) in enumerate(limits)])
    return result
