"""VDAP HYPO71 phase-card (.PHA) readers and pick utilities.

Moved from flovopy.core.vdap (which remains as a deprecated alias).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from obspy import Trace, UTCDateTime

from flovopy.legacy.suds.vdap import fix_legacy_vdap_id  # phase cards use VDAP station codes

_VDAP_STAMP = re.compile(r'(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})(\.\d+)?')


def _vdap_reference_minute(yymmddhhmm):
    """UTCDateTime of a YYMMDDHHMM string; minute 60 rolls into the next hour."""
    if not re.fullmatch(r'\d{10}', yymmddhhmm):
        raise ValueError(f'Invalid VDAP timestamp: {yymmddhhmm!r}')
    yy, mo, day, hour, minute = (int(yymmddhhmm[i:i+2]) for i in range(0, 10, 2))
    year = yy + (1900 if yy >= 70 else 2000)
    if not 1 <= mo <= 12 or not 1 <= day <= 31 or hour > 24 or minute > 60:
        raise ValueError(f'Invalid VDAP timestamp: {yymmddhhmm!r}')
    return UTCDateTime(year, mo, day) + hour*3600 + minute*60


def parse_vdap_phase_line(line, *, network='', dialect='auto', issues=None):
    """Decode one VDAP phase record (single-event or monthly file) into picks.

    This is the single implementation of VDAP/HYPO71 phase-card decoding; the
    goal is to keep every reading that can be decoded unambiguously.

    Dialects: compact tokenized records ``STA [P|S] QUAL YYMMDDHHMMSS.ff`` and
    the fixed-column card: station+component (cols 1-4), P quality (5-8),
    YYMMDDHHMM SS.SS (9-23; a few legacy cards are shifted one column), and an
    S field of seconds (cols 31-36) followed by onset/S/motion/weight (37-40).

    Rules:
    * Placeholder stations (XXX, XXXX, XXXXIPU0 ...) return [].
    * Blank columns are zero-filled in place. Blank P seconds give no P pick;
      the card then supplies only the reference minute for the S pick.
    * Minutes and seconds of 60 or more roll over arithmetically (HYPO71).
    * S seconds are counted from the written reference minute, not from the
      P time. An S later in the next minute is written as seconds >= 60
      (HYPO71). An S earlier than the P on the same card is not physical and
      is skipped (noted in ``issues``); it is never moved a minute later. In
      the 1991 Pinatubo files every such S lies 0.01-5.6 s before its P.
    * Onset (I/E), first motion (U/D) and weight are kept for P and S.
    * Malformed cards (bad station, timestamp or no phase) raise ValueError;
      nothing is guessed. A damaged or ambiguous S field does not discard a
      valid P: the S is skipped and a message is appended to ``issues`` (a
      list) when given.
    """
    if dialect not in ('auto', 'tokenized', 'fixed'):
        raise ValueError("dialect must be 'auto', 'tokenized', or 'fixed'")
    text = line.rstrip('\r\n')
    if not text.strip():
        return []
    tokens = text.split()
    if tokens[0].upper().startswith('XXX'):
        return []

    def note(message):
        if issues is not None:
            issues.append(message)

    def timestamp(value):
        match = _VDAP_STAMP.fullmatch(value)
        if not match:
            raise ValueError(f'Invalid VDAP timestamp: {value!r}')
        return _vdap_reference_minute(value[:10]) + int(match[6]) + float(match[7] or 0)

    def metadata(station):
        if not re.fullmatch(r'[A-Z0-9]{2,6}', station):
            raise ValueError(f'Invalid station identifier: {station!r}')
        trace = Trace(); trace.stats.station = station
        fix_legacy_vdap_id(trace, network=network or None)
        return dict(station=trace.stats.station, channel=trace.stats.channel, seed_id=trace.id)

    def pick(meta, phase, time, code='', weight=None):
        onset = next((c for c in code[:1] if c in 'IE'), None)
        motion = next((c for c in code if c in 'UD'), None)
        if weight is None and code and code[-1].isdigit():
            weight = int(code[-1])
        return dict(**meta, phase=phase, time=time, onset=onset,
                    first_motion=motion, weight=weight)

    quality_pattern = r'(?P<onset>[IE])?(?P<phase>[PS])?(?P<motion>[UD])?(?P<weight>\d)?'
    # Tokenized only when the last token is a complete compact timestamp; a
    # fixed card with a bare "P" code (e.g. "QADZ P   91 818123059.91") also
    # splits into four tokens but its last token is not a 12-digit stamp.
    stamp_like = bool(_VDAP_STAMP.fullmatch(tokens[-1]))
    compact_quality = re.fullmatch(quality_pattern, tokens[1].upper()) if len(tokens) == 3 else None
    token_like = stamp_like and ((len(tokens) == 4 and tokens[1].upper() in ('P', 'S')) or
                                 (compact_quality is not None and compact_quality['phase'] is not None))
    if dialect == 'tokenized' or (dialect == 'auto' and token_like):
        if len(tokens) == 3:
            station, code, stamp = tokens
            quality = re.fullmatch(quality_pattern, code.upper())
            phase = quality['phase'] if quality else None
        elif len(tokens) == 4:
            station, phase, code, stamp = tokens
            phase = phase.upper()
            quality = re.fullmatch(quality_pattern, code.upper())
        else:
            raise ValueError('Expected station [phase] quality timestamp')
        if not quality or not any(quality.groups()) or phase not in ('P', 'S'):
            raise ValueError('Unsupported phase/quality fields')
        if quality['phase'] and quality['phase'] != phase:
            raise ValueError('Phase/quality mismatch')
        return [pick(metadata(station.upper()), phase, timestamp(stamp),
                     code.upper(), int(quality['weight']) if quality['weight'] else None)]

    if len(text) < 23:
        raise ValueError('Short fixed-column phase record')
    meta = metadata(text[:4].strip().upper())
    pcode = text[4:8].upper().ljust(4)
    # Zero-fill blanks in place, never after stripping: S-only cards leave the
    # P-seconds columns blank, and stripping first shifts the minute.
    start = 8
    while start < 11 and text[start:start+1] == ' ':
        start += 1
    field = text[start:start+15].ljust(15)
    p_seconds = field[10:15]
    reference = _vdap_reference_minute(field[:10].replace(' ', '0'))
    picks = []
    ptime = reference
    if p_seconds.strip():
        sec = p_seconds.replace(' ', '0')
        # SS.SS is right-justified: the decimal point is always in column 21
        # (field index 12). Cards missing characters fail this check.
        if field[12] != '.' or not re.fullmatch(r'\d{0,2}\.\d+', sec):
            raise ValueError(f'Invalid VDAP timestamp: {field!r}')
        ptime = reference + float(sec)
        if pcode[1:2] == 'P':
            picks.append(pick(meta, 'P', ptime, pcode))
    elif pcode[1:2] == 'P':
        note('P code without P seconds; no P pick')

    s_field = text[30:41]
    if 'S' in s_field.upper():
        # The S phase letter belongs in column 38 (index 37); fall back to the
        # single S anywhere in indices 35-40.
        spos = [i for i, c in enumerate(text) if c.upper() == 'S' and 35 <= i <= 40]
        pos = 37 if text[37:38].upper() == 'S' else (spos[0] if len(spos) == 1 else None)
        if pos is None:
            note(f'Ambiguous S field {s_field!r}; S skipped')
        else:
            if len(spos) > 1:
                note(f'Extra S characters in {s_field!r}; S read at column {pos+1}')
            try:
                value = float(text[pos-7:pos-1].strip())
                if not math.isfinite(value) or value < 0:
                    raise ValueError
            except ValueError:
                note(f'Invalid S seconds {text[pos-7:pos-1]!r}; S skipped')
            else:
                stime = reference + value
                if stime < ptime:
                    note(f'S ({value:g} s) earlier than P ({float(ptime - reference):g} s); S skipped')
                else:
                    scode = text[max(0, pos-1):pos+3].upper()
                    picks.append(pick(meta, 'S', stime, scode))
    if not picks:
        raise ValueError('No supported phase fields')
    return picks


def read_vdap_pha_file(path, *, network='', dialect='auto', strict=True,
                       return_diagnostics=False, allow_terminal_separator=False):
    """Read one event's VDAP PHA file; retain file/line provenance.

    Multi-event 10/100 separators are rejected, never merged into one event.
    allow_terminal_separator=True accepts one final 10/100 marker only when
    followed by blank lines or a DOS EOF marker, never another event.
    With strict=False, malformed lines are returned as structured diagnostics;
    I/O errors always raise. No deduplication or outlier rejection is applied.
    Return picks, or (picks, diagnostics) if return_diagnostics=True.
    """
    if dialect not in ('auto', 'tokenized', 'fixed'):
        raise ValueError('Invalid dialect')
    path = Path(path)
    picks, diagnostics = [], []
    with path.open('r', encoding='utf-8', errors='strict') as stream:
        lines=stream.readlines()
        for lineno, raw in enumerate(lines, 1):
            line = raw.rstrip('\r\n')
            if line.strip() in ('10', '100'):
                if allow_terminal_separator and picks and all(not rest.strip().strip('\x1a').strip() for rest in lines[lineno:]):
                    break
                raise ValueError(f'{path}:{lineno}: multi-event delimiters are unsupported')
            try:
                parsed = parse_vdap_phase_line(line, network=network, dialect=dialect)
            except (ValueError, IndexError) as exc:
                diagnostic = dict(source_file=str(path), source_line=lineno,
                                  raw_line=line, error=str(exc))
                if strict:
                    raise ValueError(f'{path}:{lineno}: {exc}') from exc
                diagnostics.append(diagnostic)
                continue
            for item in parsed:
                item.update(raw_line=line, raw_lineno=lineno, raw_file=path.name)
                picks.append(item)
    return (picks, diagnostics) if return_diagnostics else picks


def read_vdap_pha_blocks(path, *, network='', dialect='auto'):
    """Read a multi-event VDAP PHA file (e.g. monthly) as separator blocks.

    Events are delimited only by lines containing ``10`` or ``100``; no time
    splitting, deduplication or outlier rejection is applied here (see
    dedupe_picks and filter_picks_near_median). Every pick carries raw_line,
    raw_lineno and raw_file. Undecodable characters are replaced, so a damaged
    card becomes a diagnostic rather than an I/O error.

    Returns ``(blocks, diagnostics)``. Each block is a dict with block_index
    (counting all separator blocks, including empty ones), first_line,
    last_line and picks. Diagnostics are dicts with source_file, source_line,
    raw_line, severity ('error' = line rejected, 'warning' = part of a line
    skipped) and message.
    """
    path = Path(path)
    blocks, diagnostics = [], []
    current = dict(block_index=0, first_line=None, last_line=None, picks=[])

    def close():
        blocks.append(current)

    with path.open('r', encoding='utf-8', errors='replace') as stream:
        for lineno, raw in enumerate(stream, 1):
            line = raw.rstrip('\r\n')
            if not line.strip() or not line.strip('\x1a').strip():
                continue
            if line.strip() in ('10', '100'):
                close()
                current = dict(block_index=current['block_index'] + 1,
                               first_line=None, last_line=None, picks=[])
                continue
            issues = []
            try:
                parsed = parse_vdap_phase_line(line, network=network, dialect=dialect, issues=issues)
            except (ValueError, IndexError) as exc:
                diagnostics.append(dict(source_file=path.name, source_line=lineno, raw_line=line,
                                        severity='error', message=str(exc)))
                continue
            diagnostics.extend(dict(source_file=path.name, source_line=lineno, raw_line=line,
                                    severity='warning', message=m) for m in issues)
            if current['first_line'] is None:
                current['first_line'] = lineno
            current['last_line'] = lineno
            for item in parsed:
                item.update(raw_line=line, raw_lineno=lineno, raw_file=path.name)
                current['picks'].append(item)
    close()
    return blocks, diagnostics


def dedupe_picks(picks, time_eps_s=1e-3):
    """Drop repeated picks: same seed_id and phase within ``time_eps_s``.

    Picks are returned sorted by (seed_id, phase, time); the first of each
    duplicate run is kept.
    """
    out, last = [], {}
    for p in sorted(picks, key=lambda p: (p.get('seed_id') or '', p.get('phase') or '', float(p['time']))):
        key = (p.get('seed_id') or '', p.get('phase') or '')
        if key in last and abs(p['time'] - last[key]) <= time_eps_s:
            continue
        out.append(p)
        last[key] = p['time']
    return out


def split_picks_by_time_gap(picks, max_gap_s=20.0, *, min_stations=3):
    """Split one phase-card block into events where it holds more than one.

    Picks are sorted by time and cut wherever consecutive picks are more than
    ``max_gap_s`` apart. Each piece with at least ``min_stations`` distinct
    stations is an event. Smaller pieces (stray or mistimed cards) are merged
    into the nearest event in time, so later outlier filtering still sees and
    reports them. With fewer than two such events the block is returned
    unchanged as a single group. Picks without a time stay with the first
    group. Returns a list of pick lists in time order.
    """
    timed = sorted((p for p in picks if p.get('time') is not None), key=lambda p: p['time'])
    untimed = [p for p in picks if p.get('time') is None]
    if len(timed) < 2:
        return [list(picks)] if picks else []
    pieces = [[timed[0]]]
    for previous, pick in zip(timed, timed[1:]):
        if float(pick['time'] - previous['time']) > max_gap_s:
            pieces.append([pick])
        else:
            pieces[-1].append(pick)
    major = [i for i, piece in enumerate(pieces) if len({p.get('station') for p in piece}) >= min_stations]
    if len(major) < 2:
        return [list(picks)]
    groups = {i: list(pieces[i]) for i in major}
    for i, piece in enumerate(pieces):
        if i in groups:
            continue
        mid = piece[len(piece) // 2]['time']
        nearest = min(major, key=lambda j: min(abs(float(mid - pieces[j][0]['time'])),
                                               abs(float(mid - pieces[j][-1]['time']))))
        groups[nearest].extend(piece)
    out = [sorted(groups[i], key=lambda p: p['time']) for i in major]
    out[0] = untimed + out[0]
    return out


def filter_picks_near_median(picks, max_offset_s, *, min_picks=3):
    """Split picks into those within ``max_offset_s`` of the median time and the rest.

    Groups with fewer than ``min_picks`` timed picks are returned unchanged,
    since there is no support for calling outliers. Returns (kept, rejected).
    """
    times = [float(p['time']) for p in picks if p.get('time') is not None]
    if len(picks) < min_picks or len(times) < min_picks:
        return list(picks), []
    median = float(np.median(times))
    kept = [p for p in picks if abs(float(p['time']) - median) <= max_offset_s]
    rejected = [p for p in picks if abs(float(p['time']) - median) > max_offset_s]
    return kept, rejected
