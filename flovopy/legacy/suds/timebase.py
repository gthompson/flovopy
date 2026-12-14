"""Per-event clock corrections for PC-SUDS archives: IRIG measurements, fallbacks, time zones.

A PC-SUDS event file is stamped by the acquisition PC's clock (the *header* or
*raw* time). The recorded IRIG time-code channel gives the time of the IRIG
generator (a GPS clock), which may itself run on local time. Three layers:

1. **Measurement** (``header - IRIG``, seconds), from up to three sources per event:

   ``decoded``  this package's decoder (:func:`flovopy.legacy.suds.irig.check_irig`)
                on the waveform file;
   ``stored``   the correction Win-SUDS IRIG.EXE wrote into the file. IRIG.EXE never
                changes the begin time: it stores ``time_correct`` in every DMX trace
                descriptor (and a TIMECORRECTION record in multiplexed files), and the
                corrected time is ``begintime + time_correct``. Readers, ObsPy's
                included, ignore the field, so ``stored = -time_correct``;
   ``log``      an IRIG.EXE log (``Delta T`` per file, :func:`read_irig_log`), which
                covers files that no longer exist or were never corrected in place.

   :func:`choose_clock_offset` picks one and records whether the others agree.
2. **Fallback** for events with no measurement: :class:`OffsetInterpolator`
   interpolates between neighbouring measured events (by sequence key), never
   across a clock step, and gives an uncertainty.
3. **Time zone of the IRIG generator**: a :class:`flovopy.core.clock.ClockRegimes`
   table (stream ``irig``; rows bounded by sequence key) gives the hours to add
   to IRIG time to obtain UTC.

``UTC = raw - offset + zone_offset``. Picks and hypocentres written by analysts
who worked on IRIG-corrected files are already on IRIG time and need only the
zone offset; :func:`pick_time_basis` checks this per event.

Sequence keys: VDAP event names ``YYMMDDNN`` (NN a base-36 counter) sort in
recording order once the century is prefixed (:func:`event_sequence_key`).
"""
from __future__ import annotations

import math
import re
from bisect import bisect_left
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime

from .irig import check_irig

__all__ = ['event_sequence_key', 'stored_time_correction', 'read_irig_log', 'measure_irig',
           'choose_clock_offset', 'OffsetInterpolator', 'pick_time_basis', 'MEASUREMENT_SOURCES']

MEASUREMENT_SOURCES = ('decoded', 'stored', 'log')


def event_sequence_key(event_id, *, pivot=70):
    """Sortable key for a VDAP event name: ``'9507280B'`` -> ``'199507280B'``.

    Years below ``pivot`` are 20xx. Returns None for names that do not start
    with six digits. The counter characters are kept as written (upper-cased).
    """
    name = Path(str(event_id)).name.split('.')[0].upper()
    if not re.match(r'\d{6}', name):
        return None
    century = '20' if int(name[:2]) < pivot else '19'
    return century + name


def stored_time_correction(stream):
    """Return (time_correct_s, rate_correct) stored by IRIG.EXE in DMX trace descriptors.

    Values are taken from ``stats.dmx.descripttrace`` (``timecorrect``,
    ``rate_correct``). Returns (None, None) when the field is absent or zero on
    every trace (never corrected), and raises ValueError when traces disagree.
    Values of more than a year are treated as corrupt and returned as None.
    """
    vals, rates = set(), set()
    for tr in stream:
        d = tr.stats.get('dmx', {}).get('descripttrace') if 'dmx' in tr.stats else None
        if not d or 'timecorrect' not in d:
            continue
        vals.add(round(float(d['timecorrect']), 6))
        for rk in ('rate_correct', 'ratecorrect'):
            if rk in d:
                rates.add(round(float(d[rk]), 9))
    vals.discard(0.0)
    if not vals:
        return None, None
    if len(vals) > 1:
        raise ValueError(f'Traces carry different time corrections: {sorted(vals)}')
    v = vals.pop()
    if not math.isfinite(v) or abs(v) > 366 * 86400:
        return None, None
    rate = rates.pop() if len(rates) == 1 else None
    return v, rate


_LOG_FILE = re.compile(r'^(?P<path>\S+?\.(?:DMX|dmx|WVM|wvm|WVI|wvi))\s+(?P<status>corrected|failed decode)\s+on')


def read_irig_log(path, *, event_id=lambda p: re.split(r'[\\/]', p)[-1].rsplit('.', 1)[0]):
    """Parse a Win-SUDS IRIG.EXE log (``IRIG.LOG``, or captured console output).

    Returns a DataFrame with one row per file entry: ``path``, ``event_id``,
    ``status`` ('corrected' or 'failed'), ``corrected_ist`` (text as logged),
    ``delta_t_s`` (IRIG.EXE's time correction, i.e. IRIG - header),
    ``offset_s`` (header - IRIG = -delta_t_s), ``corrected_rate``,
    ``delta_rate``, ``n_frames``, ``n_locked``, ``log_line``. Later entries for
    the same file are kept (callers decide; see ``drop_duplicates``).
    """
    rows, cur = [], None
    with open(Path(path).expanduser(), errors='replace') as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.rstrip()
            m = _LOG_FILE.match(line)
            if m:
                if cur:
                    rows.append(cur)
                p = m['path']
                cur = dict(path=p, event_id=event_id(p), status=m['status'].split()[0],
                           corrected_ist=None, delta_t_s=math.nan, corrected_rate=math.nan,
                           delta_rate=math.nan, n_frames=0, n_locked=0, log_line=lineno)
                continue
            if cur is None:
                continue
            key, _, value = line.partition(':')
            value = value.strip()
            if line.startswith('Corrected IST:'):
                cur['corrected_ist'] = value
            elif line.startswith('Delta T:'):
                cur['delta_t_s'] = float(value)
            elif line.startswith('Corrected rate:'):
                cur['corrected_rate'] = float(value)
            elif line.startswith('Delta rate'):
                cur['delta_rate'] = float(line.split()[-1])
            elif line.startswith('Frame '):
                cur['n_frames'] += 1
                cur['n_locked'] += 'Lock=Yes' in line
    if cur:
        rows.append(cur)
    df = pd.DataFrame(rows, columns=['path', 'event_id', 'status', 'corrected_ist', 'delta_t_s',
                                     'corrected_rate', 'delta_rate', 'n_frames', 'n_locked', 'log_line'])
    df.insert(5, 'offset_s', -df['delta_t_s'])
    return df


def measure_irig(stream, *, min_frames=2, max_spread=0.1, max_offset_s=None, **check_kw):
    """Summarise the decoded IRIG of one event file: header - IRIG for the whole file.

    Groups decoded with the full time code (any status except 'none'/'mod60')
    with at least ``min_frames`` frames and a frame spread <= ``max_spread``
    count; their median is ``offset_s``. Short triggered records often hold two
    10-s frames only, which :func:`check_irig` (default 3) calls unreliable;
    two agreeing frames are accepted here because an independent source can
    confirm them (:func:`choose_clock_offset`). Groups that disagree by more
    than 0.1 s make ``status='inconsistent'``.

    An offset larger than ``max_offset_s`` (e.g. a misread day of year) is not
    used: ``status='implausible'``. No limit by default: PC clocks a whole day
    off are real (Montserrat, May 1998).

    Returns dict(offset_s, n_frames, spread_s, n_groups, n_used, status, groups)
    with ``status`` 'ok', 'inconsistent', 'whole_hours' (offset within 1 s of
    a whole number of hours, kept but flagged), 'implausible', 'mod60' or 'none'.
    """
    groups = check_irig(stream, **check_kw)
    used = [g for g in groups if g['mode'] == 'full' and g['offset_s'] is not None
            and g['n_frames'] >= min_frames and (g['spread_s'] or 0) <= max_spread]
    out = dict(offset_s=None, n_frames=0, spread_s=None, n_groups=len(groups), n_used=len(used),
               status='none', groups=groups)
    if not used:
        if any(g['mode'] == 'mod60' for g in groups):
            out['status'] = 'mod60'
        return out
    offs = np.array([g['offset_s'] for g in used])
    if max_offset_s is not None and np.all(np.abs(offs) > max_offset_s):
        out.update(status='implausible', spread_s=float(np.ptp(offs)),
                   n_frames=int(sum(g['n_frames'] for g in used)))
        out['implausible_offset_s'] = float(np.median(offs))
        return out
    offs = offs[np.abs(offs) <= max_offset_s] if max_offset_s is not None else offs
    out.update(offset_s=float(np.median(offs)), n_frames=int(sum(g['n_frames'] for g in used)),
               spread_s=float(np.ptp(offs)))
    if np.ptp(offs) > 0.1:
        out['status'] = 'inconsistent'
    else:
        hours = round(out['offset_s'] / 3600)
        out['status'] = 'whole_hours' if hours and abs(out['offset_s'] - hours * 3600) <= 1 else 'ok'
    return out


def choose_clock_offset(measurements, *, priority=MEASUREMENT_SOURCES, agree_tol_s=0.5,
                        max_abs_offset_s=None, reference_s=None):
    """Choose one header - IRIG offset from several measurements of the same event.

    ``measurements`` maps source name -> offset_s (None or NaN = unavailable).
    The first available source in ``priority`` is used. Returns dict with
    ``offset_s``, ``source``, ``n_sources``, ``max_disagreement_s`` (largest
    difference between available sources) and ``agreement``: 'single',
    'agree' (all within ``agree_tol_s``) or 'disagree'. A disagreement is
    reported, not resolved, unless ``reference_s`` is given (e.g. the offset
    interpolated from neighbouring events): then the available source closest
    to it is chosen and ``resolved_by='reference'``. Values with
    ``|offset| > max_abs_offset_s`` are discarded first (listed in ``rejected``).
    """
    avail = {k: float(v) for k, v in measurements.items()
             if v is not None and not (isinstance(v, float) and math.isnan(v))}
    rejected = {}
    if max_abs_offset_s is not None:
        rejected = {k: v for k, v in avail.items() if abs(v) > max_abs_offset_s}
        avail = {k: v for k, v in avail.items() if k not in rejected}
    out = dict(offset_s=None, source=None, n_sources=len(avail), max_disagreement_s=None,
               agreement=None, rejected=rejected, resolved_by=None)
    for k in priority:
        if k in avail:
            out['offset_s'], out['source'] = avail[k], k
            break
    if out['source'] is None and avail:     # a source not named in priority
        out['source'], out['offset_s'] = next(iter(avail.items()))
    if len(avail) > 1:
        v = list(avail.values())
        spread = max(v) - min(v)
        out['max_disagreement_s'] = spread
        out['agreement'] = 'agree' if spread <= agree_tol_s else 'disagree'
        if out['agreement'] == 'disagree' and reference_s is not None and math.isfinite(reference_s):
            k = min(avail, key=lambda s: (abs(avail[s] - reference_s), priority.index(s) if s in priority else 99))
            out.update(source=k, offset_s=avail[k], resolved_by='reference')
    elif avail:
        out['agreement'] = 'single'
    return out


class OffsetInterpolator:
    """Header - IRIG offsets of measured events, for events that have none.

    Parameters
    ----------
    keys, times, offsets
        Sequence keys (sortable strings), raw header times and measured
        offsets (s) of measured events.
    max_step_s
        Two consecutive measurements whose offsets differ by more than
        ``max_step_s + max_drift_s_per_day * days`` are separated by a clock
        step (a reset): no interpolation across it.
    max_gap_days
        Neighbours further away than this (raw time) are not used.

    :meth:`lookup` returns dict(offset_s, uncertainty_s, method, neighbours),
    with method 'interpolated' (between two neighbours in one clock segment,
    uncertainty = half the change of offset between them, at least
    ``min_uncertainty_s``), 'nearest' (only one usable neighbour, or a step
    between them: uncertainty = the step, or the drift allowance over the
    distance), or 'none'.
    """

    def __init__(self, keys, times, offsets, *, max_step_s=5.0, max_drift_s_per_day=15.0,
                 max_gap_days=3.0, min_uncertainty_s=0.5):
        rows = sorted((str(k), UTCDateTime(t).timestamp, float(o))
                      for k, t, o in zip(keys, times, offsets)
                      if k is not None and o is not None and math.isfinite(float(o)))
        self.keys = [r[0] for r in rows]
        self.t = np.array([r[1] for r in rows])
        self.off = np.array([r[2] for r in rows])
        self.max_step_s, self.drift = max_step_s, max_drift_s_per_day
        self.max_gap_s, self.min_unc = max_gap_days * 86400.0, min_uncertainty_s

    def __len__(self):
        return len(self.keys)

    def _step(self, i, j):
        days = abs(self.t[j] - self.t[i]) / 86400.0
        return abs(self.off[j] - self.off[i]) > self.max_step_s + self.drift * days

    def lookup(self, key, raw_time):
        key, t = str(key), UTCDateTime(raw_time).timestamp
        none = dict(offset_s=None, uncertainty_s=None, method='none', neighbours='')
        if not self.keys:
            return none
        i = bisect_left(self.keys, key)
        if i < len(self.keys) and self.keys[i] == key:
            return dict(offset_s=float(self.off[i]), uncertainty_s=0.0, method='measured',
                        neighbours=key)
        lo, hi = i - 1, i
        near = [j for j in (lo, hi) if 0 <= j < len(self.keys) and abs(self.t[j] - t) <= self.max_gap_s]
        if not near:
            return none
        if len(near) == 2 and not self._step(lo, hi) and self.t[hi] > self.t[lo]:
            w = (t - self.t[lo]) / (self.t[hi] - self.t[lo])
            w = min(max(w, 0.0), 1.0)
            off = self.off[lo] + w * (self.off[hi] - self.off[lo])
            unc = max(self.min_unc, abs(self.off[hi] - self.off[lo]) / 2)
            return dict(offset_s=float(off), uncertainty_s=float(unc), method='interpolated',
                        neighbours=f'{self.keys[lo]};{self.keys[hi]}')
        j = min(near, key=lambda k: abs(self.t[k] - t))
        if len(near) == 2:
            unc = abs(self.off[hi] - self.off[lo])
        else:
            unc = self.max_step_s + self.drift * abs(self.t[j] - t) / 86400.0
        return dict(offset_s=float(self.off[j]), uncertainty_s=float(max(unc, self.min_unc)),
                    method='nearest', neighbours=self.keys[j])


def pick_time_basis(pick_times, raw_start, raw_end, offset_s, *, margin_s=5.0):
    """Which clock were picks written on: the corrected (IRIG) or the raw header clock?

    Picks must fall inside the record. With ``offset_s`` = header - IRIG, the
    record spans ``[raw_start, raw_end]`` on the header clock and
    ``[raw_start - offset_s, raw_end - offset_s]`` on the IRIG clock. Returns
    'irig' or 'raw' when the picks fit only one window, 'either' when they fit
    both (|offset| small compared with the record), or 'neither'.
    """
    if offset_s is None or not pick_times:
        return 'unknown'
    ts = [UTCDateTime(t) for t in pick_times]
    lo, hi = min(ts), max(ts)
    rs, re_ = UTCDateTime(raw_start) - margin_s, UTCDateTime(raw_end) + margin_s
    fits_raw = rs <= lo and hi <= re_
    fits_irig = rs - offset_s <= lo and hi <= re_ - offset_s
    if fits_raw and fits_irig:
        return 'either'
    return 'irig' if fits_irig else 'raw' if fits_raw else 'neither'
