"""Catalog-to-REA export using ObsPy's public Nordic writer.

ObsPy 1.5's header writer is repaired here:
- the fraction of a second in type-1 ("SS.s") and high-accuracy H ("SS.sss")
  lines is taken from the first digit(s) of the microsecond integer, so
  58.08 s is written as "58.8" and 58.012 s as "58.120". Origin times are
  rewritten, rounded correctly (with minute/hour/day carry);
- a magnitude with no type is written as "W" (moment magnitude); it is
  written with a blank type instead;
- a missing RMS (``origin.quality.standard_error`` None) is written as
  "0.0", which reads as a perfect fit; it is blanked.
Each origin gets one type-1 line, or two when it has more than three
magnitudes. A continuation line (magnitudes 4-6) has blank station-count and
RMS fields, which ObsPy always fills on an origin's first line, so the lines
are assigned to origins by that field and not by adjacency.

Originless-event anchors and dataset comments are caller policies. A manifest
makes reruns idempotent for stable event IDs, verifies reused output hashes,
and records standard-filename collision shifts. Do not run concurrent writers
against the same root/manifest. The manifest is written once at the end (also
after an exception or interrupt) and checkpointed at most every
``checkpoint_seconds`` while running, so the cost grows linearly with the
number of events rather than with its square.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import io
import json
import os
import tempfile
import time as _time
import warnings
from collections import Counter

from obspy import UTCDateTime
from obspy.core.event import Catalog, Origin, ResourceIdentifier


def _atomic_json(path, data):
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix='.rea-manifest-', delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write((json.dumps(data, indent=2, sort_keys=True)+'\n').encode())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


WRITER_VERSION = 'flovopy-nordic-repair-3'


def _blank_unknown_magnitude_types(event):
    """ObsPy maps magnitude_type None to 'W'; an unmappable label maps to blank."""
    for magnitude in event.magnitudes:
        if magnitude.magnitude_type is None:
            magnitude.magnitude_type = 'unknown'
    return event


def _round_time(t, step_ns):
    """Round half-up to a multiple of step_ns, in integer nanoseconds (no float ties)."""
    ns = UTCDateTime(t).ns
    return UTCDateTime(ns=(ns + step_ns // 2) // step_ns * step_ns)


def repair_nordic_header_times(text, origins):
    """Rewrite origin times in Nordic type-1 and H lines, and blank a missing RMS.

    ``origins`` lists origins in the order ObsPy writes them (preferred first,
    then the others in event order). Each origin starts with a type-1 line
    whose station-count/RMS field (columns 49-55) ObsPy always fills; a
    following type-1 line with that field blank continues the same origin
    (magnitudes 4-6). An H line belongs to the preceding origin. ``text`` must
    be ObsPy's unrepaired output. Returns the repaired text.
    """
    lines = text.split('\n')
    index = -1
    previous_type = None
    for k, line in enumerate(lines):
        kind = line[79:80] if len(line) >= 80 else ''
        if kind == '1':
            continuation = previous_type == '1' and not line[48:55].strip()
            if not continuation:
                index += 1
            if 0 <= index < len(origins) and origins[index].time is not None:
                t = _round_time(origins[index].time, 100_000_000)
                fields = f' {t.year:4d} {t.month:2d}{t.day:2d} {t.hour:2d}{t.minute:2d} {t.second + t.microsecond / 1e6:4.1f}'
                line = fields + line[20:]
                if not continuation:
                    quality = origins[index].quality
                    if quality is None or quality.standard_error is None:
                        line = line[:51] + '    ' + line[55:]
                lines[k] = line
        elif kind == 'H' and 0 <= index < len(origins) and origins[index].time is not None:
            t = _round_time(origins[index].time, 1_000_000)
            fields = f' {t.year:4d} {t.month:2d}{t.day:2d} {t.hour:2d}{t.minute:2d} {t.second + t.microsecond / 1e6:6.3f}'
            lines[k] = fields + line[22:]
        if kind:
            previous_type = kind
    return '\n'.join(lines)


def _fingerprint(event, parameters):
    buffer = io.BytesIO()
    Catalog(events=[event], resource_id=ResourceIdentifier('smi:local/flovopy/fingerprint')).write(buffer, format='QUAKEML')
    return hashlib.sha256(buffer.getvalue()+json.dumps(parameters, sort_keys=True).encode()).hexdigest()


def export_catalog_to_rea(
    catalog, rea_root, *, database=None, author='OBSP', event_type='L',
    nordic_format='OLD', high_accuracy=True, waveform_files=None,
    anchor_time=None, prepare_event=None, collision='error', max_shift_seconds=30,
    overwrite=False, continue_on_error=True, write_select=False,
    checkpoint_seconds=60,
):
    """Export an ObsPy Catalog to [database/]YYYY/MM standard Nordic S-files.

    waveform_files(event) -> list[str] supplies waveform links (default none).
    anchor_time(event) -> (UTCDateTime, source_label) or None is used ONLY if
    no existing origin has a time. The caller chooses that policy; no generic
    pick/waveform time inference is performed. Derived anchors have no invented
    coordinates/depth and deterministic, event-specific resource IDs.
    prepare_event(copy) -> Event optionally adds dataset-specific metadata.
    Input events are never mutated. Timeless events are reported as skipped.

    collision='error' reports events needing the same second's filename.
    'shift' tries later filename seconds, up to max_shift_seconds; origin/pick
    times are unchanged. The shift is recorded in the returned rows/manifest.
    Only overwrite=True permits replacing this exporter's own tracked changed
    event. Untracked or other-event files are never overwritten. Stable event
    IDs and identical export settings are required for reuse on reruns.

    Return written/reused paths, skipped/failed records, per-event rows and
    manifest_path. The manifest contains the exact SHA256 of each output.
    Optional select_all.out concatenates verified successful export files.

    The manifest is saved when the loop ends (normally, on an exception or on
    an interrupt) and, while running, at most every ``checkpoint_seconds``
    (None: only at the end). A hard kill can lose at most that interval of
    tracking; such S-files are then untracked and never overwritten.

    Warnings from ObsPy's Nordic writer are collected and issued once per
    distinct message at the end, with the number of events that raised it.
    """
    if nordic_format not in ('OLD', 'NEW') or (not callable(event_type) and event_type not in ('L','R','D')):
        raise ValueError('Invalid Nordic format or event type')
    if not isinstance(author, str) or len(author)>4:
        raise ValueError('author must have at most four characters')
    if collision not in ('error', 'shift'):
        raise ValueError("collision must be 'error' or 'shift'")
    if not isinstance(max_shift_seconds, int) or isinstance(max_shift_seconds, bool) or max_shift_seconds<0:
        raise ValueError('max_shift_seconds must be a nonnegative integer')
    if database is not None and (not database or Path(database).name!=database or database in ('.','..')):
        raise ValueError('database must be a single directory name')
    root = Path(rea_root).expanduser().resolve()
    if database is not None:
        root /= database
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root/'.flovopy_rea_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'version':1,'events':{}}
    if manifest.get('version')!=1 or not isinstance(manifest.get('events'),dict):
        raise ValueError('Unsupported REA manifest')
    entries = manifest['events']
    def tracked_path(entry):
        path = (root/entry['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Manifest path escapes REA root')
        return path
    owners = {tracked_path(entry):key for key,entry in entries.items()}
    keys=[str(event.resource_id) for event in catalog]
    if len(keys)!=len(set(keys)):
        raise ValueError('Catalog must have distinct event resource IDs')
    result=dict(written=[],reused=[],skipped=[],failed=[],rows=[],manifest_path=manifest_path)
    writer_warnings=Counter()
    dirty=False
    last_save=_time.monotonic()
    try:
        for original,key in zip(catalog,keys):
            try:
                event=original.copy()
                if prepare_event is not None:
                    event=prepare_event(event)
                    if event is None:
                        raise ValueError('prepare_event must return an Event')
                preferred=event.preferred_origin()
                origin=preferred if preferred is not None and preferred.time is not None else next(
                    (o for o in event.origins if o.time is not None),None)
                source='existing_origin'
                if origin is None and anchor_time is not None:
                    anchor=anchor_time(event)
                    if anchor is not None:
                        time,source=anchor
                        uid=hashlib.sha256(key.encode()).hexdigest()
                        origin=Origin(time=UTCDateTime(time),resource_id=ResourceIdentifier('smi:local/flovopy/anchor/'+uid))
                        event.origins.append(origin)
                if origin is None:
                    result['skipped'].append(dict(event_id=key,reason='no_time_anchor'))
                    continue
                event.preferred_origin_id=origin.resource_id
                _blank_unknown_magnitude_types(event)
                evtype = event_type(event) if callable(event_type) else event_type
                if evtype not in ('L', 'R', 'D'):
                    raise ValueError('Invalid event type')
                waves=list(waveform_files(event)) if waveform_files is not None else []
                if any(not isinstance(w,str) for w in waves):
                    raise ValueError('waveform_files must supply strings')
                waves=list(dict.fromkeys(Path(w).name for w in waves if w))
                parameters=dict(author=author,event_type=evtype,nordic_format=nordic_format,
                                high_accuracy=high_accuracy,waveforms=waves,collision=collision,
                                max_shift_seconds=max_shift_seconds,writer=WRITER_VERSION)
                fingerprint=_fingerprint(event,parameters)
                old=entries.get(key)
                target=None;shift=0
                if old is not None:
                    previous=tracked_path(old)
                    if old['fingerprint']==fingerprint and previous.is_file():
                        if hashlib.sha256(previous.read_bytes()).hexdigest()==old['sha256']:
                            result['reused'].append(previous)
                            result['rows'].append(dict(event_id=key,path=str(previous),status='reused',
                                origin_source=old['origin_source'],filename_offset_s=old['filename_offset_s']))
                            continue
                        if not overwrite:
                            raise ValueError('Tracked output was modified; explicit overwrite required')
                    elif old['fingerprint']!=fingerprint and not overwrite:
                        raise ValueError('Event/settings changed; explicit overwrite required')
                    if old.get('origin_time') != str(origin.time):
                        raise ValueError('Origin time changed; use a new export root to avoid stale filenames')
                    if previous.exists():
                        # Keep the already assigned standard filename for updates.
                        target=previous;shift=old['filename_offset_s']
                if target is None:
                    for shift in range((max_shift_seconds if collision=='shift' else 0)+1):
                        time=origin.time+shift
                        name=f'{time.day:02d}-{time.hour:02d}{time.minute:02d}-{time.second:02d}{evtype}.S{time.year:04d}{time.month:02d}'
                        candidate=root/f'{time.year:04d}'/f'{time.month:02d}'/name
                        if candidate not in owners and not candidate.exists():
                            target=candidate;break
                    if target is None:
                        raise FileExistsError('No free standard S-file name within collision policy')
                target.parent.mkdir(parents=True,exist_ok=True)
                handle=tempfile.NamedTemporaryFile(dir=target.parent,prefix='.nordic-',delete=False)
                temporary=Path(handle.name);handle.close()
                try:
                    # Public writer writes only the requested file. No os.chdir.
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        # Expected for magnitudes with no type (written blank on purpose).
                        warnings.filterwarnings('ignore', message='unknown is not convertible')
                        Catalog(events=[event]).write(str(temporary),format='NORDIC',userid=author,
                            evtype=evtype,wavefiles=[waves],nordic_format=nordic_format,
                            high_accuracy=high_accuracy)
                    writer_warnings.update({(w.category,str(w.message)) for w in caught})
                    if not temporary.stat().st_size:
                        raise OSError('Nordic writer produced an empty file')
                    written_order=[origin]+[o for o in event.origins if o is not origin and o != origin]
                    temporary.write_text(repair_nordic_header_times(temporary.read_text(), written_order))
                    if target.exists() and owners.get(target)!=key:
                        raise FileExistsError(f'Output belongs to another event: {target}')
                    if target.exists():
                        os.replace(temporary,target)
                    else:
                        # Exclusive creation avoids clobbering an untracked competing file.
                        os.link(temporary,target)
                finally:
                    temporary.unlink(missing_ok=True)
                entries[key]=dict(path=str(target.relative_to(root)),fingerprint=fingerprint,
                    sha256=hashlib.sha256(target.read_bytes()).hexdigest(),origin_source=source,
                    filename_offset_s=shift,origin_time=str(origin.time))
                owners[target]=key
                dirty=True
                if checkpoint_seconds is not None and _time.monotonic()-last_save>=checkpoint_seconds:
                    _atomic_json(manifest_path,manifest)
                    dirty=False;last_save=_time.monotonic()
                result['written'].append(target)
                result['rows'].append(dict(event_id=key,path=str(target),status='written',
                                          origin_source=source,filename_offset_s=shift))
            except Exception as exc:
                result['failed'].append(dict(event_id=key,error=f'{type(exc).__name__}: {exc}'))
                if not continue_on_error:
                    raise
    finally:
        if dirty:
            _atomic_json(manifest_path,manifest)
    for (category,message),count in sorted(writer_warnings.items(),key=lambda kv:-kv[1]):
        warnings.warn(f'{message} (Nordic writer; {count} events)',category,stacklevel=2)
    if write_select:
        select=root/'select_all.out'
        # Only include verified outputs for this invocation; do not re-encode events.
        content='\n'.join(Path(row['path']).read_text() for row in result['rows'])
        temp=tempfile.NamedTemporaryFile(dir=root,prefix='.select-',delete=False)
        tmp=Path(temp.name)
        try:
            with temp:temp.write(content.encode())
            os.replace(tmp,select)
        finally:
            tmp.unlink(missing_ok=True)
        result['select_path']=select
    return result
