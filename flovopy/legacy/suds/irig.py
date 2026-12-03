"""Decode recorded IRIG time-code channels and derive per-digitizer time corrections.

PC-SUDS acquisition systems record an IRIG time-code channel next to the seismic
channels of each digitizer. This module reads that channel directly (pure Python;
no Win-SUDS IRIG.EXE needed, cf. :mod:`flovopy.legacy.suds.winsuds`) and measures
the header-clock error.

Two formats are supported:

* **Full time code** (IRIG-E-like): 10 pulses/s, pulse widths 20/50/80 ms =
  bit 0 / bit 1 / position marker, IRIG-B field layout (seconds, minutes, hours,
  day of year), one frame every 10 s. The frame reference is the second of two
  consecutive markers. Gives the absolute offset ``header - IRIG``. The code
  carries day-of-year only; the year comes from the trace start (with a
  year-boundary check).
* **Minute ticks**: a short pulse every 10 s and a wide (0.35–0.6 s) pulse on
  the minute. Gives the header error **modulo 60 s** only.

Each IRIG trace times the traces that follow it in the file, up to the next IRIG
trace (one digitizer); this needs the original SUDS trace order, e.g. from
:func:`flovopy.legacy.suds.read_dmx`. Traces before the first IRIG trace belong
to no group.

Group status (``check_irig``):

=============  ===================================================  ==============
status         rule                                                 correction_s
=============  ===================================================  ==============
ok             full code, |offset| <= tol                           0
offset         full code, >= min_frames frames within max_spread    -offset
whole_hours    full code, offset within 1 s of a nonzero multiple   None
               of 3600 s (time-zone error in header OR time-code
               generator: direction cannot be told from the IRIG);
               ``candidate_correction_s`` = -offset
unreliable     full code, too few frames, spread too large, or      None
               |offset| > max_offset (default 1 day)
mod60          minute ticks only; ``candidate_correction_s`` =      None
               -offset, right only if the true error was < 30 s
none           no decodable IRIG                                    None
=============  ===================================================  ==============

``correction_s`` is the value to ADD to trace start times. Nothing is applied
unless :func:`apply_irig_corrections` is called, which shifts start times only
(samples are untouched) and by default applies only the ``offset`` status.
"""
from __future__ import annotations

import numpy as np
from obspy import UTCDateTime

__all__ = ['find_pulses', 'decode_irig_frames', 'minute_tick_offsets', 'irig_groups',
           'check_irig', 'apply_irig_corrections', 'is_irig_trace']

_SECONDS = ([1, 2, 3, 4, 6, 7, 8], [1, 2, 4, 8, 10, 20, 40])
_MINUTES = ([10, 11, 12, 13, 15, 16, 17], [1, 2, 4, 8, 10, 20, 40])
_HOURS = ([20, 21, 22, 23, 25, 26], [1, 2, 4, 8, 10, 20])
_DOY = ([30, 31, 32, 33, 35, 36, 37, 38, 40, 41], [1, 2, 4, 8, 10, 20, 40, 80, 100, 200])
_MARKERS = (9, 19, 29, 39, 49)


def is_irig_trace(trace):
    """True for SUDS time-code channels (station name starting with IRIG)."""
    return trace.stats.station.replace('\x00', '').strip('_ ').upper().startswith('IRIG')


def find_pulses(trace, *, min_contrast=50):
    """Return [(onset_sample, width_ms, symbol)] for the pulses in an IRIG trace.

    The trace is thresholded halfway between its 0.5th and 99.5th percentiles
    (pulses may fill only a few percent of the record). ``symbol`` is 0, 1 or
    'P' for 20/50/80 ms pulses, else None. Returns [] if the range is below
    ``min_contrast`` counts.
    """
    d = np.asarray(trace.data, dtype=float)
    if d.size < 2:
        return []
    lo, hi = np.percentile(d, [0.5, 99.5])
    if hi - lo < min_contrast:
        return []
    b = d > (lo + hi) / 2
    up = np.flatnonzero(~b[:-1] & b[1:]) + 1
    dn = np.flatnonzero(b[:-1] & ~b[1:]) + 1
    sr = trace.stats.sampling_rate
    out = []
    for u in up:
        k = np.searchsorted(dn, u)
        if k < len(dn):
            w = (dn[k] - u) / sr * 1000
            sym = 0 if w < 35 else 1 if w < 65 else 'P' if w < 95 else None
            out.append((int(u), float(w), sym))
    return out


def _bcd(frame, field):
    idx, weights = field
    return sum(w for i, w in zip(idx, weights) if frame[i] == 1)


def decode_irig_frames(trace, *, year=None, pulses=None):
    """Decode full-time-code frames. Returns [(irig_time, header_time, header - irig)].

    ``year`` defaults to the trace start year; frames more than 180 days from
    the header are moved to the adjacent year (the code has day-of-year only).
    """
    ps = find_pulses(trace) if pulses is None else pulses
    if not ps:
        return []
    year = trace.stats.starttime.year if year is None else year
    sr = trace.stats.sampling_rate
    syms = [p[2] for p in ps]
    onsets = np.array([p[0] for p in ps])
    res = []
    for i in range(1, len(ps) - 60):
        if not (syms[i] == 'P' and syms[i - 1] == 'P'):
            continue
        frame = syms[i:i + 60]
        gaps = np.diff(onsets[i:i + 60]) / sr
        if np.any(np.abs(gaps - 0.1) > 0.03) or not all(frame[k] == 'P' for k in _MARKERS):
            continue
        sec, mi, hr, doy = (_bcd(frame, f) for f in (_SECONDS, _MINUTES, _HOURS, _DOY))
        if not (0 < doy <= 366 and hr < 24 and mi < 60 and sec < 60):
            continue
        t_irig = UTCDateTime(year=year, julday=1) + (doy - 1) * 86400 + hr * 3600 + mi * 60 + sec
        t_hdr = trace.stats.starttime + onsets[i] / sr
        dt = t_hdr - t_irig
        if abs(dt) > 180 * 86400:
            y2 = year + (1 if dt > 0 else -1)
            t_irig = UTCDateTime(year=y2, julday=1) + (t_irig - UTCDateTime(year=year, julday=1))
            dt = t_hdr - t_irig
        res.append((t_irig, t_hdr, dt))
    return res


def minute_tick_offsets(trace, *, pulses=None, wide_ms=(350, 600)):
    """Header error modulo 60 s (in [-30, 30)) for each wide on-the-minute tick."""
    ps = find_pulses(trace) if pulses is None else pulses
    out = []
    for u, w, _ in ps or []:
        if wide_ms[0] < w < wide_ms[1]:
            e = (trace.stats.starttime + u / trace.stats.sampling_rate).timestamp % 60.0
            out.append(e - 60 if e >= 30 else e)
    return np.array(out)


def irig_groups(stream, *, is_irig=is_irig_trace):
    """Split a stream (original SUDS order) into digitizer groups.

    Returns (groups, leading): groups is [(irig_index, [member indices incl. the IRIG])],
    leading the indices of traces before the first IRIG trace.
    """
    groups, leading = [], []
    for i, tr in enumerate(stream):
        if is_irig(tr):
            groups.append((i, [i]))
        elif groups:
            groups[-1][1].append(i)
        else:
            leading.append(i)
    return groups, leading


def _classify(mode, offset, spread, n, *, tol, min_frames, max_spread, max_offset):
    if mode == 'full':
        if abs(offset) <= tol:
            return 'ok', 0.0, None
        if abs(offset) > max_offset:     # e.g. a misread day-of-year
            return 'unreliable', None, None
        hours = round(offset / 3600)
        if hours and abs(offset - hours * 3600) <= 1:
            return 'whole_hours', None, -offset
        if spread <= max_spread and n >= min_frames:
            return 'offset', -offset, None
        return 'unreliable', None, None
    if mode == 'mod60':
        return 'mod60', None, -offset
    return 'none', None, None


def check_irig(stream, *, tol=0.05, min_frames=3, max_spread=0.1, max_offset=86400.0,
               is_irig=is_irig_trace):
    """Measure the header error of every digitizer group in a SUDS stream.

    Returns one dict per IRIG trace: ``irig_index``, ``irig_id``, ``member_indices``,
    ``member_ids``, ``mode`` ('full', 'mod60' or 'none'), ``n_frames``, ``offset_s``
    (median header - IRIG), ``spread_s`` (max - min over frames), ``first_irig_time``,
    ``status``, ``correction_s`` and ``candidate_correction_s`` (see module docstring).
    """
    groups, _ = irig_groups(stream, is_irig=is_irig)
    results = []
    for gi, members in groups:
        tr = stream[gi]
        mode, n, off, spread, first = 'none', 0, None, None, None
        try:
            ps = find_pulses(tr)
            frames = decode_irig_frames(tr, pulses=ps) if ps else []
            if frames:
                dts = np.array([f[2] for f in frames])
                mode, n, off, spread, first = 'full', len(frames), float(np.median(dts)), float(np.ptp(dts)), frames[0][0]
            elif ps:
                m = minute_tick_offsets(tr, pulses=ps)
                if m.size:
                    mode, n, off, spread = 'mod60', int(m.size), float(np.median(m)), float(np.ptp(m))
        except Exception:      # a damaged IRIG trace is reported as undecodable
            mode = 'none'
        status, corr, cand = _classify(mode, off, spread, n, tol=tol, min_frames=min_frames, max_spread=max_spread,
                                       max_offset=max_offset)
        results.append(dict(irig_index=gi, irig_id=tr.id, member_indices=members,
                            member_ids=[stream[i].id for i in members], mode=mode, n_frames=n,
                            offset_s=off, spread_s=spread, first_irig_time=first, status=status,
                            correction_s=corr, candidate_correction_s=cand))
    return results


def apply_irig_corrections(stream, results, *, statuses=('offset',), use_candidates=(),
                           leading='uniform', inplace=False):
    """Shift trace start times by each group's correction.

    ``statuses``: group statuses whose ``correction_s`` is applied ('ok' adds 0).
    ``use_candidates``: statuses whose ``candidate_correction_s`` is applied too,
    e.g. ('whole_hours',) or ('mod60',); only with independent evidence.
    ``leading``: traces before the first IRIG trace get the common correction when
    all groups have one agreeing within 0.05 s ('uniform'), or are left alone (None).

    Returns (stream, log) where log lists (trace index, id, shift_s). Samples are
    not modified; with ``inplace=False`` the input stream is copied first.
    """
    st = stream if inplace else stream.copy()
    shifts = {}
    used = []
    for r in results:
        s = None
        if r['status'] in statuses and r['correction_s'] is not None:
            s = r['correction_s']
        elif r['status'] in use_candidates and r['candidate_correction_s'] is not None:
            s = r['candidate_correction_s']
        used.append(s)
        if s:
            for i in r['member_indices']:
                shifts[i] = s
    if leading == 'uniform' and used and all(s is not None for s in used) and max(used) - min(used) <= 0.05:
        _, lead = irig_groups(st)
        for i in lead:
            shifts.setdefault(i, float(np.median(used)))
    log = []
    for i, s in sorted(shifts.items()):
        if s:
            st[i].stats.starttime += s
            log.append((i, st[i].id, s))
    return st, log
