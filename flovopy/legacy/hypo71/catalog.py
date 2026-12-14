"""Build ObsPy events from HYPO71 phase cards and summary lines.

Inputs are the plain dicts of :mod:`flovopy.legacy.hypo71.phases` (picks) and
:func:`flovopy.legacy.hypo71.summary.parse_hypo71_line` (origins, with
``extended=True`` for quality fields). Times are used as given: apply clock
corrections first, or pass ``time_shift_s`` (added to every pick and origin
time) together with ``time_uncertainty_s``.

Nothing is invented: an event without an origin has picks only (no
coordinates); a blank magnitude gives no Magnitude. HYPO71 weight codes 0-4
become arrival time weights 1, 0.75, 0.5, 0.25, 0. Raw card text and file
provenance are kept as comments.
"""
from __future__ import annotations

import math

from obspy import UTCDateTime
from obspy.core.event import (Arrival, Comment, CreationInfo, Event, EventDescription, Magnitude,
                              Origin, OriginQuality, OriginUncertainty, Pick, QuantityError,
                              ResourceIdentifier, WaveformStreamID)
from obspy.geodetics import kilometers2degrees

__all__ = ['HYPO71_WEIGHTS', 'pick_from_dict', 'origin_from_summary', 'build_event']

HYPO71_WEIGHTS = {0: 1.0, 1: 0.75, 2: 0.5, 3: 0.25, 4: 0.0}


def _rid(prefix, *parts):
    return ResourceIdentifier('/'.join([prefix.rstrip('/')] + [str(p) for p in parts]))


def _finite(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def pick_from_dict(p, *, prefix, event_key, index, time_shift_s=0.0, time_uncertainty_s=None,
                   seed_id=None, creation_info=None):
    """One phase-card pick dict -> ObsPy Pick. ``seed_id`` overrides ``p['seed_id']``."""
    sid = seed_id or p.get('seed_id') or f"..{p.get('station', '')}.{p.get('channel', '')}"
    net, sta, loc, cha = (sid.split('.') + ['', '', '', ''])[:4]
    pick = Pick(resource_id=_rid(prefix, 'pick', event_key, index),
                time=UTCDateTime(p['time']) + time_shift_s,
                waveform_id=WaveformStreamID(network_code=net, station_code=sta,
                                             location_code=loc, channel_code=cha),
                phase_hint=p.get('phase'), evaluation_mode='manual', creation_info=creation_info)
    if time_uncertainty_s is not None:
        pick.time_errors = QuantityError(uncertainty=float(time_uncertainty_s))
    onset = p.get('onset')
    pick.onset = {'I': 'impulsive', 'E': 'emergent'}.get(onset)
    pick.polarity = {'U': 'positive', 'C': 'positive', 'D': 'negative'}.get(p.get('first_motion'))
    text = [f"weight={p['weight']}" if p.get('weight') is not None else None,
            f"source={p['raw_file']}:{p['raw_lineno']}" if p.get('raw_file') else None,
            f"card={p['raw_line']!r}" if p.get('raw_line') else None]
    text = '; '.join(t for t in text if t)
    if text:
        pick.comments.append(Comment(text=text))
    return pick


def origin_from_summary(o, *, prefix, event_key, time_shift_s=0.0, time_uncertainty_s=None,
                        method_id=None, creation_info=None, label=None):
    """HYPO71 summary dict -> ObsPy Origin (quality and uncertainties when present)."""
    org = Origin(resource_id=_rid(prefix, 'origin', event_key, label or 'hypo71'),
                 time=UTCDateTime(o['origin_time']) + time_shift_s,
                 latitude=o['latitude'], longitude=o['longitude'], depth=o['depth_km'] * 1000.0,
                 depth_type='from location', evaluation_mode='manual', creation_info=creation_info)
    if method_id:
        org.method_id = ResourceIdentifier(method_id)
    if time_uncertainty_s is not None:
        org.time_errors = QuantityError(uncertainty=float(time_uncertainty_s))
    q = OriginQuality()
    if _finite(o.get('n_ass')):
        q.used_phase_count = int(o['n_ass'])
    if _finite(o.get('gap')):
        q.azimuthal_gap = float(o['gap'])
    if _finite(o.get('dmin_km')):
        q.minimum_distance = kilometers2degrees(float(o['dmin_km']))
    rms = o.get('rms', o.get('time_residual'))
    if _finite(rms):
        q.standard_error = float(rms)
    org.quality = q
    if _finite(o.get('erh_km')):
        org.origin_uncertainty = OriginUncertainty(horizontal_uncertainty=float(o['erh_km']) * 1000.0,
                                                   preferred_description='horizontal uncertainty')
    if _finite(o.get('erz_km')):
        org.depth_errors = QuantityError(uncertainty=float(o['erz_km']) * 1000.0)
    notes = [f"quality={o['quality']}" if o.get('quality') else None,
             f"source={o['source']}" if o.get('source') else None,
             f"line={o['raw_line']!r}" if o.get('raw_line') else None]
    notes = '; '.join(n for n in notes if n)
    if notes:
        org.comments.append(Comment(text=notes))
    return org


def build_event(event_key, picks=(), origins=(), *, prefix='smi:local/hypo71', time_shift_s=0.0,
                time_uncertainty_s=None, magnitude_type=None, seed_id_for=None, agency_id=None,
                author=None, description=None, comments=(), event_type=None,
                event_type_certainty=None):
    """Build one Event from phase-card picks and HYPO71 summary origins.

    ``origins`` is a sequence of summary dicts; the first is preferred. Each may
    carry ``label`` (used in its resource ID, e.g. 'pun', 'summaryall'),
    ``source`` and ``raw_line``. Arrivals linking every pick are attached to the
    preferred origin. A summary magnitude becomes a Magnitude on its origin
    (``magnitude_type`` as given; None leaves it unset). ``seed_id_for(pick)``
    may return a SEED id for a pick (e.g. the waveform trace it was read on).
    Station-channel duplicates are kept (phase cards may hold repeats).
    """
    ci = CreationInfo(agency_id=agency_id, author=author) if (agency_id or author) else None
    ev = Event(resource_id=_rid(prefix, 'event', event_key), creation_info=ci)
    if event_type:
        ev.event_type = event_type
        if event_type_certainty:
            ev.event_type_certainty = event_type_certainty
    if description:
        ev.event_descriptions.append(EventDescription(text=description, type='earthquake name'))
    for i, p in enumerate(picks):
        ev.picks.append(pick_from_dict(p, prefix=prefix, event_key=event_key, index=i,
                                       time_shift_s=time_shift_s, time_uncertainty_s=time_uncertainty_s,
                                       seed_id=seed_id_for(p) if seed_id_for else None,
                                       creation_info=ci))
    for k, o in enumerate(origins):
        org = origin_from_summary(o, prefix=prefix, event_key=event_key, time_shift_s=time_shift_s,
                                  time_uncertainty_s=time_uncertainty_s, creation_info=ci,
                                  label=o.get('label') or f'hypo71_{k}')
        ev.origins.append(org)
        if _finite(o.get('magnitude')):
            mag = Magnitude(resource_id=_rid(prefix, 'magnitude', event_key, o.get('label') or k),
                            mag=float(o['magnitude']), magnitude_type=magnitude_type,
                            origin_id=org.resource_id, creation_info=ci)
            ev.magnitudes.append(mag)
    if ev.origins:
        pref = ev.origins[0]
        ev.preferred_origin_id = pref.resource_id
        for i, pk in enumerate(ev.picks):
            w = picks[i].get('weight')
            pref.arrivals.append(Arrival(resource_id=_rid(prefix, 'arrival', event_key, i),
                                         pick_id=pk.resource_id, phase=pk.phase_hint,
                                         time_weight=HYPO71_WEIGHTS.get(w) if w is not None else None))
        own = [m for m in ev.magnitudes if m.origin_id == pref.resource_id]
        if own:
            ev.preferred_magnitude_id = own[0].resource_id
    for c in comments:
        ev.comments.append(Comment(text=str(c)))
    return ev
