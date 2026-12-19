"""Reader for SEISLOG event files written on OS9 (VME) and QNX computers.

The format is taken from SEISAN's converters ``os9sei.for`` and ``qnxsei.for``
(J. Havskov et al.) and checked against the original MVO DSN (Montserrat)
files, whose SEISAN conversions it reproduces sample for sample.

File layout
-----------
* 1024-byte ASCII main header, fixed Fortran columns (1-based):

  ====== =========================================================
  1-5    network / station code (e.g. ``MVO``)
  17-44  start: ``yy doy mm dd    hh mm ss.sss``
  63-64  number of channels
  65-80  sample interval [s] (f16.7) -- often rounded (MVO DSN: 0.0133000)
  81-88  samples per channel
  94     byte order: 1 big-endian (VME), 2 little-endian (PC/QNX); blank = 1
  95-96  bytes per sample (``' 2'`` or ``' 4'``)
  97-98  digitizer (A/D) unit number
  105-112 block (record) length in bytes
  161-   8 characters per channel: station (4) + component (4)
  881-   original file name (newer files)
  897    ``'2'`` for a QNX file (BGS convention)
  ====== =========================================================

* Data blocks of ``rlength`` bytes; block *k* (0-based) starts at byte
  ``(k + 1 + 1024 // rlength) * rlength`` (os9sei's direct-access record
  ``ib + 1024/rlength``).  Bytes between the header and the first block are unused.
* Each block is a 64-byte ASCII block header followed by multiplexed samples
  (ch1, ch2, ..., chN, ch1, ...).  The block header starts with the block's own
  time, ``hh:mm:ss.sss dd/mm/yy`` (any separators; qnxsei reads it as
  ``(i2,1x,i2,1x,f6.3,1x,i2,1x,i2,1x,i2)``), or with a 4-digit year in the
  Y2K-patched variant.  OS9 then has ``doy`` and clock flags (e.g. ``A SNC``);
  QNX has a clock status (``SET`` when synchronised) at columns 27-29 (29-31
  with a 4-digit year).
* OS9: samples 2 or 4 bytes, byte order from the header.  QNX: 4-byte
  little-endian (qnxsei always reads 4-byte words and forces byte order 2).

Timing
------
Every block carries a timestamp, so the reader reports the block clock as well
as the data.  SEISAN's converters time the whole file from the main header
(os9sei uses the header's sample interval; qnxsei estimates the rate from the
first and last ten block times).  This reader keeps both pieces of
information: :meth:`SeislogFile.timing` classifies the block clock, and
:meth:`SeislogFile.to_stream` defaults to the header start time with the rate
implied by the block clock (samples per block / seconds per block), starting a
new trace only where bytes are missing from the file.

The reader never changes values.  Damaged files (bytes lost mid-file, blocks
of a different channel count, truncation) are re-synchronised on the block
timestamps; whatever cannot be placed is reported, not guessed.

:func:`seislog_to_wavfile` converts one file to a SEISAN-named MiniSEED file,
as ``os9sei``/``qnxsei`` convert to SEISAN format.  Formerly
``flovopy.legacy.seislog``, which still re-exports this module.
"""
from __future__ import annotations

import collections
import datetime as dt
import os
import re
from dataclasses import dataclass, field

import numpy as np

HEADER_BYTES = 1024
BLOCK_HEADER_BYTES = 64
# unwritten parts of a file: ASCII 'llll' or zero bytes (read as int32)
FILL_VALUES = {0x6C6C6C6C, 0}

# any block-header timestamp, separators free ('12:51:00.040 01/07/97', '12 51  0.040 01 07 97')
_ANCHOR = re.compile(rb'[ \d]\d[: ][ \d]\d[: ][ \d]\d\.\d{3} [ \d]\d[/ ][ \d]\d[/ ]\d\d')


class SeislogError(ValueError):
    """The file cannot be read as SEISLOG."""


def _col(h, a, b):
    return h[a - 1:b]


def _year4(yy):
    return yy + 2000 if yy < 50 else yy + 1900


def read_header(raw: bytes) -> dict:
    """Parse the 1024-byte main header (bytes or the first 1024 bytes of a file)."""
    if len(raw) < HEADER_BYTES:
        raise SeislogError('shorter than the 1024-byte SEISLOG header')
    h = raw[:HEADER_BYTES].decode('latin1')
    if _col(h, 10, 14).strip():
        raise SeislogError('old (pre-June-1992) SEISLOG header format is not supported')
    d = {'text': h, 'code': _col(h, 1, 5)}
    try:
        yy = int(_col(h, 17, 18))
        d['patches'] = []
        if d['code'].startswith('GUV'):              # os9sei patch for GUV files
            yy = yy + 8 - 100
            d['patches'].append('GUV year +8')
        if yy == 10:                                  # os9sei: 'patch to use old qnx'
            yy = 0
            d['patches'].append('year 10 -> 00 (old QNX)')
        d['year'] = _year4(yy)
        d['doy'] = int(_col(h, 20, 22))
        d['month'] = int(_col(h, 24, 25))
        d['day'] = int(_col(h, 27, 28))
        d['hour'] = int(_col(h, 33, 34))
        d['minute'] = int(_col(h, 36, 37))
        d['second'] = float(_col(h, 39, 44))
        d['nchan'] = int(_col(h, 63, 64))
        d['delta'] = float(_col(h, 65, 80))
        d['nsamp'] = int(_col(h, 81, 88))
        d['rlength'] = int(_col(h, 105, 112))
    except ValueError as e:
        raise SeislogError(f'bad SEISLOG main header: {e}') from None
    bo = _col(h, 94, 94).strip()
    d['byte_order'] = int(bo) if bo.isdigit() else 0
    bl = _col(h, 95, 96).strip()
    d['byte_length'] = int(bl) if bl.isdigit() else 2
    u = _col(h, 97, 98).strip()
    d['unit'] = int(u) if u.isdigit() else 0
    d['qnx_flag'] = _col(h, 897, 897) == '2'
    d['original_name'] = _col(h, 881, 960).strip()
    d['channels'] = [(_col(h, 161 + 8 * i, 164 + 8 * i), _col(h, 165 + 8 * i, 168 + 8 * i))
                     for i in range(d['nchan'])]
    s = int(d['second'])
    d['starttime'] = dt.datetime(d['year'], d['month'], d['day'], d['hour'], d['minute'], s) + \
        dt.timedelta(microseconds=int(round((d['second'] - s) * 1e6)))
    return d


def parse_block_header(b: bytes):
    """Parse a block header.  Returns (datetime or None, text, clock_status)."""
    t = b.split(b'\x00')[0].decode('latin1', 'replace')
    y4 = len(t) >= 23 and t[19:21] in ('19', '20') and t[21:23].isdigit() and \
        (len(t) == 23 or not t[23].isdigit())
    status = (t[28:31] if y4 else t[26:29]).strip()
    try:
        hh, mm = int(t[0:2]), int(t[3:5])
        ss = float(t[6:12])
        dd, mo = int(t[13:15]), int(t[16:18])
        yy = int(t[19:23]) if y4 else _year4(int(t[19:21]))
        t0 = dt.datetime(yy, mo, dd, hh, mm) + dt.timedelta(seconds=ss)
    except (ValueError, IndexError):
        return None, t, status
    if not (0 <= ss < 61 and hh < 24 and mm < 60):
        return None, t, status
    return t0, t, status


def _block_offsets(raw, off0, rl, nblock, chan_bytes=None):
    """Byte offsets of the complete data blocks, and the pieces that do not fit.

    Normally block k is at off0 + k*rl.  When that grid breaks (bytes lost, or
    blocks of another length), block timestamps found in the bytes are used as
    anchors; between anchors whole blocks are kept and a shorter remainder is
    dropped (and reported with its size).  A span that is exactly one block of
    another channel count (64 + chan_bytes*m bytes, e.g. a 21-channel block in an
    18-channel file) is dropped whole: reading it with this file's layout would
    scramble the channels."""
    n_avail = max(0, (len(raw) - off0) // rl)
    grid = [off0 + k * rl for k in range(min(nblock, n_avail))]
    anchors = sorted(m.start() for m in _ANCHOR.finditer(raw, off0))
    aset = set(anchors)
    if len(grid) == nblock and all(o in aset for o in grid):
        return grid, []
    if not anchors:
        return grid, []
    offs, dropped = [], []
    pts = anchors + [len(raw)]
    if anchors[0] > off0:
        pts = [off0] + pts
    for a, b in zip(pts[:-1], pts[1:]):
        span = b - a
        if (chan_bytes and b != len(raw) and span != rl and span > BLOCK_HEADER_BYTES
                and (span - BLOCK_HEADER_BYTES) % chan_bytes == 0 and a in aset):
            dropped.append(span)           # one foreign block of another channel count
            continue
        o = a
        while o + rl <= b and len(offs) < nblock:
            offs.append(o)
            o += rl
        if o < b and b != len(raw):
            dropped.append(b - o)
    return offs, dropped



def _clock_t0(c):
    """Start time from block stamps already counted back to one block: the most
    common value (ties: the one nearest the median).  Robust to +-1 s jitter and
    never a half-second average of two stamps."""
    import collections
    ref = c[0]
    v = [round((x - ref).total_seconds(), 3) for x in c]
    cnt = collections.Counter(v)
    top = max(cnt.values())
    med = float(np.median(v))
    best = min((x for x, k in cnt.items() if k == top), key=lambda x: (abs(x - med), x))
    return ref + dt.timedelta(seconds=best)


@dataclass
class SeislogFile:
    """A decoded SEISLOG file.  ``data`` has shape (nchan, nblocks * samples_per_block)."""
    path: str
    variant: str
    header: dict
    data: np.ndarray
    samples_per_block: int
    block_times: list
    block_text: list
    block_status: list
    offsets: list
    nblock_expected: int
    dropped_piece_sizes: dict = field(default_factory=dict)
    fill_blocks: list = field(default_factory=list)
    trailing_bytes: int = 0
    year_correction: int = 0
    untimed_blocks: list = field(default_factory=list)

    # -- structure ------------------------------------------------------
    @property
    def nblock(self):
        return len(self.offsets)

    @property
    def physical_breaks(self):
        """Block indices before which bytes are missing from the file."""
        rl = self.header['rlength']
        return [k for k in range(1, len(self.offsets)) if self.offsets[k] != self.offsets[k - 1] + rl]

    @property
    def resynchronised(self):
        rl = self.header['rlength']
        off0 = self.offsets[0] if self.offsets else 0
        return bool(self.physical_breaks) or any(o != off0 + k * rl for k, o in enumerate(self.offsets))

    @property
    def channels(self):
        return self.header['channels']

    # -- timing ----------------------------------------------------------
    def block_residuals(self, seconds_per_block=1.0):
        """Block timestamp minus a straight line through the first readable
        block at ``seconds_per_block``; NaN where a stamp is unreadable."""
        ts = self.block_times
        i0 = next((i for i, t in enumerate(ts) if t is not None), None)
        r = np.full(len(ts), np.nan)
        if i0 is not None:
            for i, t in enumerate(ts):
                if t is not None:
                    r[i] = (t - ts[i0]).total_seconds() - (i - i0) * seconds_per_block
        return r, i0

    def seconds_per_block(self):
        """Median step between consecutive readable block stamps (1.0 for the MVO DSN)."""
        ts = self.block_times
        d = [(ts[i] - ts[i - 1]).total_seconds() for i in range(1, len(ts))
             if ts[i] is not None and ts[i - 1] is not None and i not in self.physical_breaks]
        d = [x for x in d if x > 0]
        return float(np.median(d)) if d else None

    def qnxsei_rate(self):
        """Sample rate as qnxsei estimates it: samples / (mean of last 10 block
        times - mean of first 10 + 10 s).  None if fewer than 31 blocks or bad stamps."""
        ts = self.block_times
        if len(ts) <= 30 or any(t is None for t in ts[:10] + ts[-10:]):
            return None
        ref = ts[0]
        first = np.mean([(t - ref).total_seconds() for t in ts[:10]])
        last = np.mean([(t - ref).total_seconds() for t in ts[-10:]])
        span = last - first + 10.0
        return self.header['nsamp'] / span if span > 0 else None

    def timing(self, min_run=31):
        """Summarise the block clock.

        ``clock_class``:
          ok            every stamp on a straight line at the median block step
          jitter        stamps wobble or stall and come back to the line (data contiguous)
          drift         stamps creep in steps of <= 2 s (e.g. a stalled block clock)
          jump          larger steps: splice, lost chunk or stale buffer
          stale         the first readable block is not at the header time
          partial_times some stamps unreadable (otherwise ok)
          no_times      no readable stamps
        """
        spb_s = self.seconds_per_block() or 1.0
        r, i0 = self.block_residuals(spb_s)
        c, njit = _clean_residuals(r)
        ts = self.block_times
        hd = self.header
        out = {'blocks': len(ts), 'blocks_expected': self.nblock_expected,
               'unparsed': int(sum(t is None for t in ts)),
               'seconds_per_block': spb_s,
               'rate_from_blocks': self.samples_per_block / spb_s,
               'rate_header': 1.0 / hd['delta'] if hd['delta'] else None,
               'rate_qnxsei': self.qnxsei_rate(),
               'jitter_blocks': njit,
               'max_abs_residual_s': float(np.nanmax(np.abs(r))) if i0 is not None else None,
               'hdr_offset_s': ((hd['starttime'] + dt.timedelta(seconds=i0 * spb_s)) - ts[i0]).total_seconds()
               if i0 is not None else None,
               'clock_status': sorted(set(s for s in self.block_status if s)),
               'physical_breaks': self.physical_breaks}
        cc = c[~np.isnan(c)]
        steps = np.abs(np.diff(cc)) if len(cc) > 1 else np.zeros(1)
        mx, ho = out['max_abs_residual_s'], out['hdr_offset_s']
        mxc = float(np.max(np.abs(cc))) if len(cc) else 0.0     # after removing jitter/stalls
        if mx is None:
            cls = 'no_times'
        elif ho is not None and abs(ho) > 1.001:
            cls = 'stale'
        elif mxc > 1.001 and steps.max() > 2.001:
            cls = 'jump'
        elif mxc > 1.001:
            cls = 'drift'
        elif mx >= 1e-3:
            cls = 'jitter'
        elif out['unparsed']:
            cls = 'partial_times'
        else:
            cls = 'ok'
        out['clock_class'] = cls
        return out

    def block_segments(self, min_run=31):
        """(first_block, end_block) runs where the cleaned block clock has no step
        larger than 1.5 blocks, split also where bytes are missing."""
        spb_s = self.seconds_per_block() or 1.0
        r, i0 = self.block_residuals(spb_s)
        if i0 is None:
            return [(0, len(r))]
        c, _ = _clean_residuals(r)
        cuts = [0] + [k for k in range(1, len(c)) if abs(c[k] - c[k - 1]) > 1.5 * spb_s]
        cuts = sorted(set(cuts + self.physical_breaks))
        return list(zip(cuts, cuts[1:] + [len(r)]))

    # -- output ------------------------------------------------------------
    def to_stream(self, sampling_rate='blocks', mode='physical', network='', location='', drop_untimed=False,
                  anchor='auto'):
        """Return an obspy Stream, one trace per channel and segment.

        sampling_rate: 'blocks' (samples per block / median block step; 75.0 for
            the MVO DSN), 'header' (1/header delta, as os9sei writes it), 'qnxsei'
            (qnxsei's estimate) or a number.
        mode: 'physical' -- one trace per run of blocks contiguous in the file
            (a new trace only where bytes are missing), timed per ``anchor``.
            'blocks' -- also split where
            the block clock jumps, each trace timed from its block stamps.  'header'
            -- one trace from the header time (refused if bytes are missing).
        anchor (mode='physical'): 'clock' -- each run from the most common of its
            readable block stamps (counted back to its first block); robust to
            jitter.  'header' -- first run from the main header, as os9sei and
            qnxsei do.  'auto' (default) -- 'clock', but 'header' when the block
            clock drifts (``timing()`` class drift) or has no stamps, or when the
            clock time is > 30 days from the header.  On the MVO DSN 'clock'
            joins consecutive files with no gap, while ~10% of main headers are
            off by a whole second.  The first run's clock-minus-header offset is
            left in ``self.anchor_shift_s``.
        drop_untimed: a run of blocks after missing bytes with no readable stamp
            cannot be placed in time; drop it (listed in ``self.untimed_blocks``)
            instead of raising.

        Station and channel are the SEISLOG codes as written (channel = component
        with blanks removed, which may be 4 characters); the raw codes and the
        channel's position are in ``tr.stats.seislog``.
        """
        from obspy import Stream, Trace, UTCDateTime
        fs = self._rate(sampling_rate)
        self.untimed_blocks = []
        self.anchor_shift_s = 0.0
        if anchor == 'auto':
            anchor = 'header' if self.timing()['clock_class'] in ('drift', 'no_times') else 'clock'
        if anchor not in ('clock', 'header'):
            raise ValueError(f'unknown anchor {anchor!r}')
        spb = self.samples_per_block
        n = self.nblock
        ts = self.block_times
        if mode == 'header':
            if self.physical_breaks:
                raise SeislogError('bytes are missing inside the file; use mode="physical"')
            segs = [(0, n, self.header['starttime'])]
        elif mode in ('physical', 'blocks'):
            if mode == 'physical':
                cuts = [0] + self.physical_breaks
                ranges = list(zip(cuts, cuts[1:] + [n]))
            else:
                ranges = self.block_segments()
            segs = []
            for a, b in ranges:
                if mode == 'physical' and anchor == 'clock':
                    sec = spb / fs
                    hdr_t = self.header['starttime'] + dt.timedelta(seconds=a * sec)
                    c = [(ts[j] - dt.timedelta(seconds=(j - a) * sec)) for j in range(a, b) if ts[j] is not None]
                    t0 = None
                    if c:
                        ref = c[0]
                        t0 = _clock_t0(c)
                        if abs((t0 - hdr_t).total_seconds()) > 30 * 86400:
                            t0 = None
                    if t0 is None and a == 0:
                        t0 = hdr_t
                    if t0 is None:
                        if drop_untimed:
                            self.untimed_blocks += list(range(a, b))
                            continue
                        raise SeislogError(f'no usable timestamp in blocks {a}-{b - 1} after a break')
                    if a == 0:
                        self.anchor_shift_s = round((t0 - hdr_t).total_seconds(), 3)
                elif a == 0 and mode == 'physical':
                    t0 = self.header['starttime']
                elif mode == 'blocks':
                    # most common of the run's readable stamps, each counted back to block a
                    sec = spb / fs
                    c = [(ts[j] - dt.timedelta(seconds=(j - a) * sec)) for j in range(a, b) if ts[j] is not None]
                    if not c:
                        if drop_untimed:
                            self.untimed_blocks += list(range(a, b))
                            continue
                        raise SeislogError(f'no readable timestamp in blocks {a}-{b - 1}')
                    ref = c[0]
                    t0 = _clock_t0(c)
                else:
                    # first readable stamp in the segment, counted back to its first block
                    j = next((j for j in range(a, b) if ts[j] is not None), None)
                    if j is None:
                        if drop_untimed:
                            self.untimed_blocks += list(range(a, b))
                            continue
                        raise SeislogError(f'no readable timestamp in blocks {a}-{b - 1} after a break')
                    t0 = ts[j] - dt.timedelta(seconds=(j - a) * spb / fs)
                segs.append((a, b, t0))
        else:
            raise ValueError(f'unknown mode {mode!r}')
        st = Stream()
        for ic, (sta, comp) in enumerate(self.channels):
            for a, b, t0 in segs:
                tr = Trace(data=self.data[ic, a * spb:b * spb].copy())
                tr.stats.network = network
                tr.stats.station = sta.strip()
                tr.stats.location = location
                tr.stats.channel = comp.replace(' ', '')
                tr.stats.sampling_rate = fs
                tr.stats.starttime = UTCDateTime(t0)
                tr.stats.seislog = {'station': sta, 'component': comp, 'index': ic,
                                    'first_block': a, 'file': os.path.basename(self.path),
                                    'variant': self.variant}
                st.append(tr)
        return st

    def _rate(self, sampling_rate):
        if isinstance(sampling_rate, (int, float)):
            return float(sampling_rate)
        if sampling_rate == 'blocks':
            return self.samples_per_block / (self.seconds_per_block() or 1.0)
        if sampling_rate == 'header':
            return 1.0 / self.header['delta']
        if sampling_rate == 'qnxsei':
            r = self.qnxsei_rate()
            if r is None:
                raise SeislogError('qnxsei rate needs > 30 blocks with readable first/last stamps')
            return r
        raise ValueError(f'unknown sampling_rate {sampling_rate!r}')


def _clean_residuals(r, min_run=31, big_step=30.0):
    """Remove timestamp jitter, spikes and short stalls: the cleaned residual is
    a running median over ``min_run`` blocks (NaN-aware), which follows real
    steps and slow drift but ignores excursions shorter than about half the
    window.  The residuals are first split where consecutive readable stamps
    step by more than ``big_step`` seconds and the level (median of the 3
    stamps either side) changes as much (never jitter), so a short run at a
    file's start or end before a big jump (e.g. 5 live blocks, then a stale
    buffer) is kept.  Returns (cleaned, n_blocks_that_differ_from_it)."""
    n = len(r)
    if n == 0 or np.all(np.isnan(r)):
        return r.copy(), 0
    ok = np.flatnonzero(~np.isnan(r))
    cuts = [0]
    for i in range(1, len(ok)):
        if abs(r[ok[i]] - r[ok[i - 1]]) > big_step:
            # a real step changes the level: median of the next 3 readable stamps vs
            # median of the previous 3.  A one-block spike, and its return, do not.
            if abs(np.median(r[ok[i:i + 3]]) - np.median(r[ok[max(0, i - 3):i]])) > big_step:
                cuts.append(int(ok[i]))
    cuts.append(n)
    c = np.empty(n)
    h = min_run // 2
    import warnings
    for a, b in zip(cuts[:-1], cuts[1:]):
        x = r[a:b]
        if np.all(np.isnan(x)):
            c[a:b] = np.nan
            continue
        pad = np.concatenate([np.full(h, np.nan), x, np.full(h, np.nan)])
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * h + 1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            c[a:b] = np.nanmedian(win, axis=1)
    # fill any all-NaN windows from the nearest value
    if np.isnan(c).any():
        idx = np.flatnonzero(~np.isnan(c))
        c = np.interp(np.arange(n), idx, c[idx])
    c = np.round(c, 3)
    nj = int(np.sum(~np.isnan(r) & (np.abs(r - c) > 1e-3)))
    return c, nj


MVO_Y2K_YEARS = {1992: 2000, 1993: 2001}
"""Montserrat Volcano Observatory: OS9 was not Y2K-safe, so BGS put a box in the
MVO Operations Room that subtracted exactly 8 years from the GPS time code; OS9
stamped 2000 as 1992 and 2001 as 1993, and the 8 years were added back after
transfer.  Pass ``year_map=MVO_Y2K_YEARS`` for files still stamped 1992/1993."""


def read_seislog(path, variant='auto', year_map=None) -> SeislogFile:
    """Decode a SEISLOG file.

    variant: 'os9', 'qnx' or 'auto' (QNX if the header's column 897 is '2').
    year_map: optional {stamped_year: true_year} applied to the header and,
        separately, to each block stamp (e.g. :data:`MVO_Y2K_YEARS`); the header
        change is recorded in ``year_correction``.  Never applied by default.
    """
    with open(path, 'rb') as fh:
        raw = fh.read()
    hd = read_header(raw)
    if variant == 'auto':
        variant = 'qnx' if hd['qnx_flag'] else 'os9'
    if variant not in ('os9', 'qnx'):
        raise ValueError(f'unknown variant {variant!r}')
    ycorr = 0
    if year_map and hd['year'] in year_map:
        ycorr = year_map[hd['year']] - hd['year']
        hd['starttime'] = hd['starttime'].replace(year=hd['year'] + ycorr)
        hd['year'] += ycorr
    rl = hd['rlength']
    nch = hd['nchan']
    if variant == 'qnx':
        bl, endian = 4, '<'
    else:
        bl = 4 if (hd['unit'] in (99, 53, 56, 63, 31) or hd['byte_length'] == 4) else 2
        endian = '<' if (hd['byte_order'] == 2 or hd['unit'] == 63) else '>'
    words = (rl - BLOCK_HEADER_BYTES) // bl
    if rl <= BLOCK_HEADER_BYTES or (rl - BLOCK_HEADER_BYTES) % bl or words % nch:
        raise SeislogError(f'block length {rl} does not hold whole samples for {nch} channels')
    spb = words // nch
    nblock = hd['nsamp'] * nch // words
    off0 = (1 + HEADER_BYTES // rl) * rl
    offsets, dropped = _block_offsets(raw, off0, rl, nblock, chan_bytes=(rl - BLOCK_HEADER_BYTES) // nch)
    dtype = np.dtype(f'{endian}i{bl}')
    # fill: the recorder sometimes left the rest of a file unwritten, filled with
    # ASCII 'l' (0x6C6C6C6C) or zero bytes.  A block with no readable stamp whose
    # words all equal one fill value is dropped, and so is the block before it if
    # that block's last frame is the same fill (it runs into the fill part-way).
    # Dropped blocks are listed (as file block positions) in ``fill_blocks``.
    def _words(o):
        return np.frombuffer(raw, dtype=dtype, count=words, offset=o + BLOCK_HEADER_BYTES)
    fill = set()
    for k, o in enumerate(offsets):
        w = _words(o)
        if w.size and int(w[0]) in FILL_VALUES and np.all(w == w[0]) \
                and parse_block_header(raw[o:o + BLOCK_HEADER_BYTES])[0] is None:
            fill.add(k)
    for k in sorted(fill):
        if k > 0 and k - 1 not in fill and np.all(_words(offsets[k - 1])[-nch:] == _words(offsets[k])[0]):
            fill.add(k - 1)
    fill_pos = [(offsets[k] - off0) // rl for k in sorted(fill)]
    offsets = [o for k, o in enumerate(offsets) if k not in fill]
    data = np.empty((nch, len(offsets) * spb), dtype=np.int32)
    times, texts, status = [], [], []
    for k, o in enumerate(offsets):
        t0, txt, cs = parse_block_header(raw[o:o + BLOCK_HEADER_BYTES])
        # each stamp is mapped on its own: some MVO files had only the header
        # corrected after transfer, their block stamps still read 1993
        if year_map and t0 is not None and t0.year in year_map:
            try:
                t0 = t0.replace(year=year_map[t0.year])
            except ValueError:
                t0 = None
        times.append(t0)
        texts.append(txt)
        status.append(cs)
        blk = np.frombuffer(raw, dtype=dtype, count=words, offset=o + BLOCK_HEADER_BYTES)
        data[:, k * spb:(k + 1) * spb] = blk.reshape(spb, nch).T
    end = offsets[-1] + rl if offsets else off0
    return SeislogFile(path=str(path), variant=variant, header=hd, data=data, samples_per_block=spb,
                       block_times=times, block_text=texts, block_status=status, offsets=offsets,
                       nblock_expected=nblock, dropped_piece_sizes=dict(collections.Counter(dropped)),
                       trailing_bytes=len(raw) - end, year_correction=ycorr, fill_blocks=fill_pos)


def read_os9(path, **kw):
    """Read an OS9 SEISLOG file; keyword arguments go to :meth:`SeislogFile.to_stream`
    except ``year_map`` which goes to :func:`read_seislog`."""
    ym = kw.pop('year_map', None)
    return read_seislog(path, 'os9', ym).to_stream(**kw)


def read_qnx(path, **kw):
    """Read a QNX SEISLOG file (as qnxsei does: 4-byte little-endian). Untested on
    real QNX files; built from qnxsei.for."""
    ym = kw.pop('year_map', None)
    return read_seislog(path, 'qnx', ym).to_stream(**kw)


def is_seislog(path) -> bool:
    """True if the file has a readable SEISLOG main header and a block-header
    timestamp where the first block should be."""
    try:
        with open(path, 'rb') as fh:
            raw = fh.read(HEADER_BYTES)
            hd = read_header(raw)
            rl = hd['rlength']
            fh.seek((1 + HEADER_BYTES // rl) * rl)
            b = fh.read(BLOCK_HEADER_BYTES)
        return parse_block_header(b)[0] is not None
    except (SeislogError, OSError, ZeroDivisionError):
        return False


MVO_DSN_CHANNELS = {
    # MVO DSN SEISLOG component -> SEED channel, verified by identical samples against
    # the 2015 SEISAN->SDS archive (see montserrat_sds_work REPORT.md section 8).
    'SBJZ': 'BHZ', 'SBJN': 'BHN', 'SBJE': 'BHE',
    'S JZ': 'SHZ', 'S JN': 'SHN', 'S JE': 'SHE', 'S JA': 'SHA',
    'A JN': 'SHN', 'PRES': 'BDF',
}


def mvo_dsn_seed_id(station, component, network='MV'):
    """SEED id for an MVO DSN channel, or None where the mapping is not obvious
    (DUMM/TEST/blank stations, unknown components): keep those as written."""
    s = station.strip()
    if not s or s in ('DUMM', 'TEST') or component not in MVO_DSN_CHANNELS:
        return None
    return f'{network}.{s}..{MVO_DSN_CHANNELS[component]}'


def seislog_to_wavfile(path, out_root, dbstring, *, year_map=None, seed_id=None, network='',
                       as_os9sei=False, max_anchor_shift_s=60.0, skip_existing=True,
                       year_month_dirs=True):
    """Convert one SEISLOG file to a SEISAN-named MiniSEED file (``...M.DBSTR_nnn``).

    The flovopy equivalent of ``os9sei``/``qnxsei``, writing through
    :func:`flovopy.seisanio.utils.helpers.write_wavfile`.  Proven on ~44,000 MVO
    DSN files with ``year_map=MVO_Y2K_YEARS, seed_id=mvo_dsn_seed_id,
    network='MV', dbstring='MVO'``.

    Timing is the reader's default (block clock), unless ``as_os9sei`` (header
    rate and time, as SEISAN does).  If the block clock is more than
    ``max_anchor_shift_s`` from the main header (a clock jump or stale buffer),
    the header time is used so the file name matches the source.  Untimed runs
    of blocks are dropped.

    seed_id: optional ``f(station, component) -> 'NET.STA.LOC.CHA' or None``.  A
        channel it cannot map (or every channel, without one) keeps its SEISLOG
        code, cut to the 3 characters MiniSEED allows, and is listed in
        ``unmapped``.

    A channel recorded in several segments (bytes missing, stale blocks) is
    written unmerged, gaps and overlaps kept, and the file is named from the
    header time and the number of distinct channels.  If Steim2 cannot encode
    the data (differences over 30 bits), it is written as INT32; the samples
    are the same.

    Returns a dict: ``path`` (written or existing file; None if no data),
    ``seislog`` (the :class:`SeislogFile`), ``stream`` (what was written),
    ``unmapped`` (sorted ``'STA:COMP'`` list) and ``notes`` (list of strings).
    """
    from flovopy.seisanio.utils.helpers import write_wavfile

    f = read_seislog(path, year_map=year_map)
    notes = []
    kw = dict(sampling_rate='header', anchor='header') if as_os9sei else {}
    st = f.to_stream(network=network, drop_untimed=True, **kw)
    shift = getattr(f, 'anchor_shift_s', 0.0) or 0.0
    if not as_os9sei and abs(shift) > max_anchor_shift_s:
        st = f.to_stream(network=network, drop_untimed=True, anchor='header')
        notes.append('block clock %+.0f s from header; header time used' % shift)
    unmapped = []
    for tr in st:
        comp = tr.stats.seislog['component']
        sid = seed_id(tr.stats.station, comp) if seed_id else None
        if sid:
            tr.id = sid
        else:
            code = comp.replace(' ', '')
            if len(code) > 3:
                tr.stats.channel = code[:3]
            unmapped.append('%s:%s' % (tr.stats.station, comp))
    st.traces = [tr for tr in st if tr.stats.npts > 0]
    out = dict(path=None, seislog=f, stream=st, unmapped=sorted(set(unmapped)), notes=notes)
    if not st:
        notes.append('no data')
        return out

    wkw = dict(skip_existing=skip_existing, year_month_dirs=year_month_dirs)
    ids = [tr.id for tr in st]
    nid = len(set(ids))
    if len(ids) != nid:
        t = f.header['starttime']
        wkw.update(merge_traces=False, align_traces=False, numchans=nid,
                   basename='%s-%02dM.%s_%03d' % (t.strftime('%Y-%m-%d-%H%M'), t.second,
                                                  str(dbstring).ljust(5, '_'), nid))
        notes.append('%d segments for %d channels, written unmerged' % (len(ids), nid))
    try:
        out['path'] = write_wavfile(st, out_root, dbstring, **wkw)
    except OSError:
        # a failed Steim2 write may leave a partial file: overwrite it
        wkw['skip_existing'] = False
        out['path'] = write_wavfile(st, out_root, dbstring, write_kwargs=dict(encoding='INT32'), **wkw)
        notes.append('INT32 encoding (Steim2 could not encode it)')
    return out
