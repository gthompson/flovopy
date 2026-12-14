"""VDAP tools for demultiplexed PC-SUDS (DMX) waveform files.

- read_dmx_file: read a DMX file (validated reader, optional recovery) with
  legacy VDAP fixes (default network, 2048-count offset)
- convert_dmx_to_seisan: DMX files to SEISAN-named MiniSEED plus indexes
- fix_legacy_vdap_id: decode/normalise legacy VDAP trace IDs
- snap_sampling_rate(s), fix_sampling_rate, remove_IRIG_channel,
  discover_dmx_files, extract_event_id: conversion helpers
- detect_pretrigger_window: VDAP entry point for the generic triggered-record
  onset/noise analysis in flovopy.processing.detection

Moved from flovopy.core.vdap (which remains as a deprecated alias).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from obspy import read, Stream, Trace

# ============================================================================
# DMX to SEISAN DB wrapper (with waveform files to MiniSEED)
# ============================================================================


def convert_dmx_to_seisan(
    rawtop: str | Path,
    seisan_wav_db: str | Path,
    *,
    network: str,
    database: str,
    sampling_rate: float | None = None,
    rate_max_denominator: int | None = 100,
    pattern: str = "**/*.DMX",
    max_files: int | None = None,
    remove_irig: bool = True,
    recover_partial: bool = False,
    recovery_mode: str = "prefix",
    event_id_func=None,
    id_fixer=None,
    time_correction=None,
    out_waveform_index: str | Path | None = None,
    out_trace_id_map: str | Path | None = None,
    out_trace_id_map_tex: str | Path | None = None,
    out_failures: str | Path | None = None,
    out_trace_id_provenance: str | Path | None = None,
    out_file_log: str | Path | None = None,
    files=None,
    reader=None,
    overwrite: bool = False,
    collision: str = "error",
    continue_on_error: bool = True,
    verbose: bool = False,
) -> dict:
    """Convert legacy DMX files to SEISAN-named MiniSEED and build indexes.

    ``sampling_rate`` corrects metadata only; it does not resample samples.
    By default (``sampling_rate=None``) the original header rate is kept,
    snapped to the nearest fraction with denominator <= ``rate_max_denominator``
    (see snap_sampling_rate) so that traces merge and the rate survives the
    MiniSEED round trip; ``rate_max_denominator=None`` disables snapping.
    The index records ``raw_sampling_rate`` (header) and ``sampling_rate``
    (saved). Data correction is delegated to read_dmx_file (float conversion and
    subtraction of 2048). Low gain is preserved by fix_legacy_vdap_id.

    event_id_func(path) returns an event ID, or None to reject a filename.
    The default expects YYMMDDNN.DMX. id_fixer(trace, network=network)
    modifies each trace in place; the default is fix_legacy_vdap_id.

    The index records the SUDS trace-descriptor time fields ``dmx_localtime``
    (as stored; nominally minutes to add to GMT for local time, written in
    seconds by some VDAP software) and ``dmx_timecorrect`` (unique values,
    ";"-joined) as clock evidence.

    time_correction(path, event_id, starttime, header) may return a tuple
    ``(offset_seconds, label)``; ``header`` holds the ``localtime`` and
    ``timecorrect`` values (single value, or None if absent or mixed). Every
    trace start time is shifted by the offset before the SEISAN name is
    chosen (see flovopy.core.clock). An offset of None marks the file as
    failed (stage ``clock``) rather than guessing. The index then records
    ``raw_starttime``, ``clock_offset_s`` and ``clock_regime``. Without it,
    header times are kept as read.

    Files are sorted, merged (method=1, zero-filled) and padded to the union
    of their time windows before writing. Existing files are reused unless
    overwrite=True. Their actual saved headers supply the waveform index;
    their IDs and sample rates must match the proposed conversion. Reused files
    must be regenerated explicitly to apply changed IDs or rate corrections.

    Traces are dropped before writing when they have no samples, are flat
    (every sample equal, e.g. a dead channel) or are the IRIG time code
    (``remove_irig``). Nothing is dropped silently: each dropped trace is a
    row in trace_id_provenance (``trace_status`` ``no_samples``, ``flat`` or
    ``irig``, with an empty ``fixed_id``), the index counts them
    (``dropped_traces``, ``dropped_trace_ids``), and file_log has one row per
    DMX file with its outcome (``written``, ``existing``, ``duplicate``, ``empty`` when no
    trace is left, or ``failed``), so its rows add up to every file found.

    Returns DataFrames: waveform_index, trace_id_map (unique verified output-ID
    mappings), trace_id_provenance (per-file observed mappings and status),
    failures, file_log; plus a summary dictionary. Existing-file mappings are included
    only when saved IDs and sample rates match the proposed conversion.
    CSV/LaTeX exports are optional; empty tables retain their column names.
    Per-file exceptions are collected unless continue_on_error=False.

    ``files`` (an explicit list of paths) replaces the ``pattern`` search, e.g.
    to choose one source file per event. ``reader(path) -> Stream`` replaces
    read_dmx_file, e.g. :func:`read_wvm_file` for multiplexed files; it must
    apply the same sample fixes and set ``stats.vdap_original_id``.

    Two files can map to one SEISAN name (same corrected start second and
    trace count). If their prepared streams are identical, the later file is
    a ``duplicate``: nothing is written and its index row points to the first
    file. Otherwise ``collision="error"`` (default) fails the later file and
    ``collision="shift"`` advances its file-name time a second at a time
    until the name is free. The data keep their true start time; the index
    column ``wav_name_shift_s`` records the shift (0 when there is none).

    Files with structural defects are failures unless recover_partial=True;
    recovery_mode ("prefix" or "resync") is passed to read_dmx_file, and the
    index then gains partial_recovery and recovery_details columns.
    """
    # Local imports avoid loading SEISAN helpers during ordinary VDAP imports.
    from flovopy.core.trace_utils import remove_empty_traces
    from flovopy.seisanio.utils.helpers import write_wavfile

    rawtop = Path(rawtop).expanduser()
    outroot = Path(seisan_wav_db).expanduser()
    if not rawtop.is_dir():
        raise NotADirectoryError(str(rawtop))
    if not network or not database:
        raise ValueError("network and database must be nonempty")
    if sampling_rate is not None and (
        not math.isfinite(sampling_rate) or sampling_rate <= 0
    ):
        raise ValueError("sampling_rate must be finite and positive")
    if collision not in ("error", "shift"):
        raise ValueError('collision must be "error" or "shift"')
    if max_files is not None and (
        isinstance(max_files, bool) or not isinstance(max_files, int) or max_files <= 0
    ):
        raise ValueError("max_files must be a positive integer or None")

    event_id_func = extract_event_id if event_id_func is None else event_id_func
    id_fixer = fix_legacy_vdap_id if id_fixer is None else id_fixer
    if files is not None:
        files = sorted(Path(f).expanduser() for f in files)
        files = [p for p in files if p.is_file()]
    else:
        files = [p for p in discover_dmx_files(rawtop, pattern) if p.is_file()]
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} under {rawtop}")

    index_columns = ["event_id", "dmx_file", "wav_file", "starttime", "endtime",
                     "stations", "channels", "ntraces", "status",
                     "raw_sampling_rate", "sampling_rate", "dmx_localtime", "dmx_timecorrect",
                     "dropped_traces", "dropped_trace_ids", "wav_name_shift_s"]
    if time_correction is not None:
        index_columns += ["raw_starttime", "clock_offset_s", "clock_regime"]
    provenance_columns = ["dmx_file", "event_id", "original_id", "fixed_id", "status",
                          "trace_status", "npts"]
    file_log_columns = ["dmx_file", "event_id", "status", "stage", "traces_read", "traces_saved",
                        "traces_no_samples", "traces_flat", "traces_irig", "wav_file", "error"]
    index_rows, provenance_rows, failures, file_log = [], [], [], []
    successful_map = {}
    claimed_paths = {}  # resolved output path -> (source file, stream fingerprint)
    counts = dict(processed=len(files), written=0, existing=0, duplicate=0, empty=0, failed=0)

    recovery_reports = {}
    for i, dmx in enumerate(files, 1):
        event_id = None
        pairs = []
        dropped = []  # (original_id, reason, npts)
        kept_npts = {}
        traces_read = 0
        wav_file = error = ""
        status = "failed"
        stage = "event_id"
        try:
            event_id = event_id_func(dmx)
            if not event_id:
                raise ValueError(f"Cannot derive event ID from {dmx.name}")
            if verbose:
                print(f"[{i}/{len(files)}] {event_id}: {dmx}")
            stage = "read"
            if reader is not None:
                st = reader(dmx)
            else:
                st = read_dmx_file(dmx, defaultnet=network, verbose=verbose,
                                   recover_partial=recover_partial, recovery_mode=recovery_mode)
            if not st:
                raise ValueError("DMX reader returned an empty stream")
            if any(hasattr(t.stats,"dmx_recovery") for t in st):
                recovery_reports[str(dmx)] = dict(st[0].stats.dmx_recovery)
            elif any(hasattr(t.stats, "mux_recovery") for t in st):
                recovery_reports[str(dmx)] = dict(st[0].stats.mux_recovery)
            stage = "prepare"
            traces_read = len(st)
            for tr in list(st):
                original = tr.stats.get("vdap_original_id", tr.id)
                if tr.stats.npts == 0:
                    dropped.append((original, "no_samples", 0))
                elif not remove_empty_traces(Stream([tr]), inplace=False):  # flat (or all NaN)
                    dropped.append((original, "flat", int(tr.stats.npts)))
                elif remove_irig and (tr.stats.station or "").upper().startswith("IRIG"):
                    dropped.append((original, "irig", int(tr.stats.npts)))
                else:
                    continue
                st.remove(tr)
            if not st:
                counts["empty"] += 1
                status = "empty"
                continue
            raw_rates = sorted({float(tr.stats.sampling_rate) for tr in st})
            header = _dmx_time_fields(st)
            if sampling_rate is not None:
                fix_sampling_rate(st, sampling_rate)
            else:
                snap_sampling_rates(st, rate_max_denominator)
            for tr in st:
                original = tr.stats.get("vdap_original_id", tr.id)
                kept_npts[original] = int(tr.stats.npts)
                id_fixer(tr, network=network)
                pairs.append((original, tr.id))

            proposed = {}
            for original, fixed in pairs:
                if original in proposed and proposed[original] != fixed:
                    raise ValueError(f"Conflicting mappings for {original}")
                proposed[original] = fixed
                if original in successful_map and successful_map[original] != fixed:
                    raise ValueError(f"Mapping changed between files for {original}")

            st.sort(keys=["station", "channel"])
            st.merge(method=1, fill_value=0)
            start = min(tr.stats.starttime for tr in st)
            end = max(tr.stats.endtime for tr in st)
            st.trim(start, end, pad=True, fill_value=0)
            t = min(tr.stats.starttime for tr in st)
            clock = {}
            if time_correction is not None:
                stage = "clock"
                offset, label = time_correction(dmx, event_id, t, header)
                if offset is None:
                    raise ValueError(f"No clock correction for {event_id} at {t}: {label}")
                for tr in st:
                    tr.stats.starttime += offset
                clock = dict(raw_starttime=t.isoformat(), clock_offset_s=float(offset),
                             clock_regime=label)
                t = min(tr.stats.starttime for tr in st)
                stage = "prepare"
            fingerprint = _stream_fingerprint(st)
            name_shift = 0
            while True:
                tn = t + name_shift
                name = (f"{tn.year:04d}-{tn.month:02d}-{tn.day:02d}-"
                        f"{tn.hour:02d}{tn.minute:02d}-{tn.second:02d}M."
                        f"{str(database).ljust(5, '_')}_{len(st):03d}")
                target = outroot / f"{tn.year:04d}" / f"{tn.month:02d}" / name
                key = target.resolve()
                claim = claimed_paths.get(key)
                if claim is None or claim[1] == fingerprint:
                    break
                if collision != "shift" or name_shift >= 59:
                    raise ValueError(f"Output filename collision with {claim[0]}: {target}")
                name_shift += 1
            if claim is not None:
                # Same data as a file already converted in this run.
                wavpath = target
                status = "duplicate"
            else:
                claimed_paths[key] = (str(dmx), fingerprint)
                existed = target.exists()
                stage = "write"
                if name_shift:
                    # The writer files by the data's own year and month.
                    month_dir = outroot / f"{t.year:04d}" / f"{t.month:02d}"
                    if month_dir != target.parent:
                        raise ValueError(f"Shifted name leaves the month directory: {target}")
                wavpath = Path(write_wavfile(
                    st, outroot, database,
                    skip_existing=not overwrite,
                    sort_traces=False, merge_traces=False, align_traces=False,
                    basename=name if name_shift else None,
                ))
                if wavpath.resolve() != key or not wavpath.is_file():
                    raise OSError(f"Writer did not produce expected file: {target}")
                status = "existing" if existed and not overwrite else "written"
            stage = "verify"
            # Index what is on disk, including when an existing file was reused.
            saved = read(str(wavpath), headonly=True)
            if not saved:
                raise OSError(f"Saved waveform has no traces: {wavpath}")
            expected_ids = {tr.id for tr in st}
            if {tr.id for tr in saved} != expected_ids:
                raise ValueError("Saved IDs differ from proposed IDs; regenerate with overwrite=True")
            expected_rates = {tr.id: tr.stats.sampling_rate for tr in st}
            if any(not math.isclose(tr.stats.sampling_rate, expected_rates[tr.id], rel_tol=1e-9)
                   for tr in saved):
                raise ValueError("Saved sample rates differ; regenerate with overwrite=True")
            index_rows.append(dict(
                event_id=event_id, dmx_file=str(dmx), wav_file=str(wavpath),
                starttime=min(tr.stats.starttime for tr in saved).isoformat(),
                endtime=max(tr.stats.endtime for tr in saved).isoformat(),
                stations=",".join(sorted({tr.stats.station for tr in saved})),
                channels=",".join(sorted({tr.stats.channel for tr in saved})),
                ntraces=len(saved), status=status,
                raw_sampling_rate=";".join(repr(r) for r in raw_rates),
                sampling_rate=";".join(repr(r) for r in sorted(
                    {float(tr.stats.sampling_rate) for tr in saved})),
                dmx_localtime=header["localtime_all"], dmx_timecorrect=header["timecorrect_all"],
                dropped_traces=len(dropped),
                dropped_trace_ids=";".join(f"{old}:{why}" for old, why, _ in dropped),
                wav_name_shift_s=name_shift,
                **clock,
            ))
            successful_map.update(proposed)
            wav_file = str(wavpath)
            counts[status] += 1
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            counts["failed"] += 1
            failures.append(dict(dmx_file=str(dmx), event_id=event_id,
                                 stage=stage, error=f"{type(exc).__name__}: {exc}"))
            if verbose:
                print(f"Failed at {stage}: {dmx} | {exc}")
            if not continue_on_error:
                raise
        finally:
            provenance_rows.extend(dict(
                dmx_file=str(dmx), event_id=event_id, original_id=old,
                fixed_id=new, status=status, trace_status="kept", npts=kept_npts.get(old),
            ) for old, new in pairs)
            provenance_rows.extend(dict(
                dmx_file=str(dmx), event_id=event_id, original_id=old,
                fixed_id="", status=status, trace_status=why, npts=npts,
            ) for old, why, npts in dropped)
            reasons = [why for _, why, _ in dropped]
            file_log.append(dict(
                dmx_file=str(dmx), event_id=event_id, status=status,
                stage="" if status in ("written", "existing") else stage,
                traces_read=traces_read,
                traces_saved=traces_read - len(dropped) if status in ("written", "existing") else 0,
                traces_no_samples=reasons.count("no_samples"), traces_flat=reasons.count("flat"),
                traces_irig=reasons.count("irig"), wav_file=wav_file, error=error,
            ))

    index = pd.DataFrame(index_rows, columns=index_columns)
    if recover_partial:
        index["partial_recovery"] = index["dmx_file"].map(lambda p:p in recovery_reports)
        index["recovery_details"] = index["dmx_file"].map(lambda p:__import__("json").dumps(recovery_reports.get(p,{}),default=str))
    mapping = pd.DataFrame(sorted(successful_map.items()),
                           columns=["original_id", "fixed_id"])
    provenance = pd.DataFrame(provenance_rows, columns=provenance_columns)
    failure_table = pd.DataFrame(failures, columns=["dmx_file", "event_id", "stage", "error"])
    file_table = pd.DataFrame(file_log, columns=file_log_columns)
    if len(file_table) != len(files):
        raise RuntimeError(f"file log has {len(file_table)} rows for {len(files)} files")
    for table, path in [(index, out_waveform_index), (mapping, out_trace_id_map),
                        (failure_table, out_failures), (provenance, out_trace_id_provenance),
                        (file_table, out_file_log)]:
        if path is not None:
            path = Path(path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False)
    if out_trace_id_map_tex is not None:
        path = Path(out_trace_id_map_tex).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        mapping.to_latex(path, index=False, escape=True,
                         caption="Verified output DMX trace ID mappings.",
                         label="tab:trace_id_mapping")
    return dict(waveform_index=index, trace_id_map=mapping,
                trace_id_provenance=provenance, failures=failure_table,
                file_log=file_table, summary=counts)


# -----------------------------------------------------------------------------
# DMX waveform reading
# -----------------------------------------------------------------------------

def read_dmx_file(
    dmx_file: str | Path,
    fix: bool = True,
    defaultnet: str = "",
    verbose: bool = False,
    *,
    recover_partial: bool = True,
    recovery_ascii: str | Path | None = None,
    recovery_mode: str = "prefix",
) -> Stream:
    """
    Read a legacy VDAP DMX waveform file.

    If fix=True, fill missing network codes with defaultnet and subtract the
    legacy 2048-count offset, keeping the samples as int32 counts.

    The file is read with flovopy.legacy.suds.dmx.read_dmx, which validates every
    SUDS structure (ObsPy's DMX reader loops without bound on a corrupt
    structure tag). A clean file gives the same Stream as ObsPy. A file with a
    structural defect is recovered when recover_partial=True: recovery_mode
    "prefix" keeps validated traces before the first defect; "resync" also
    skips each damaged byte range and continues at the next valid structure.
    Either way the last trace before each defect is excluded unless
    recovery_ascii (SUD2ASC text, prefix mode only) confirms it. Partial
    results emit a RuntimeWarning and carry stats.dmx_recovery provenance.
    recover_partial=False retains strict historical failure behavior. The
    converter requires explicit recover_partial=True to publish partial data.
    Unrecoverable read failures return an empty Stream. Correction
    errors propagate to the caller; partially corrected data are not returned.

    Station and channel ID conversion must be applied separately.
    """
    dmx_file = Path(dmx_file)

    if verbose:
        print(f"Reading {dmx_file}")

    from flovopy.legacy.suds.dmx import DMXDefectError, read_dmx

    if recovery_mode not in ("prefix", "resync"):
        raise ValueError("recovery_mode must be 'prefix' or 'resync'")
    try:
        st, _ = read_dmx(dmx_file, mode="strict")
    except DMXDefectError as exc:
        if not recover_partial:
            print(f"Failed to read DMX file: {dmx_file} | {exc}")
            return Stream()
        import warnings
        try:
            st, report = read_dmx(dmx_file, mode=recovery_mode, ascii_file=recovery_ascii)
            if not st:
                print(f"No validated DMX traces: {dmx_file} | {exc}")
                return Stream()
            for tr in st:
                tr.stats.dmx_recovery["original_error"] = repr(exc)
            skipped = "remainder excluded" if recovery_mode == "prefix" else \
                f"{len(report['defects'])} damaged byte range(s) skipped"
            warnings.warn(f"Partial DMX recovery: {dmx_file.name}: {len(st)} trace(s); {skipped}",
                          RuntimeWarning, stacklevel=2)
        except Exception as recovery_error:
            print(f"Failed to recover DMX file: {dmx_file} | {recovery_error}")
            return Stream()
    except Exception as exc:
        print(f"Failed to read DMX file: {dmx_file} | {exc}")
        return Stream()

    for tr in st:
        tr.stats.vdap_original_id = tr.id

    if fix:
        for tr in st:
            network = getattr(tr.stats, "network", None)
            if network is None or network.strip().lower() in ("", "unk"):
                tr.stats.network = defaultnet

            # Counts stay integer: 12-bit samples less the offset are exact in int32.
            tr.data = tr.data.astype(np.int32) - 2048

    if verbose:
        print(f"Read successful: {len(st)} trace(s)")

    return st


# -----------------------------------------------------------------------------
# Legacy VDAP ID fixing
# -----------------------------------------------------------------------------

def fix_legacy_vdap_id(
    trace: Trace,
    network: Optional[str] = None,
    default_channel: str = "EHZ",
    default_lowgain_channel: str = "ELZ",
) -> None:
    """
    Decode and normalize a legacy VDAP-style trace ID in place.

    Parameters
    ----------
    trace
        Trace to modify.
    network
        Optional network code to assign.
    default_channel
        Default channel for ordinary legacy seismic traces.
        Currently retained for API compatibility.
    default_lowgain_channel
        Default low-gain channel.
        Currently retained for API compatibility.

    Notes
    -----
    This function interprets legacy cases where:
    - station code embeds orientation or low-gain suffixes
    - channel may be empty, partial, or one character long
    - `IRIG` station is treated as timing channel `ACE`
    """
    if network:
        trace.stats.network = network

    sta = (trace.stats.station or "").strip().upper()
    loc = (trace.stats.location or "").strip().upper()
    chan = (trace.stats.channel or "").strip().upper()

    if sta == "IRIG":
        trace.stats.channel = "ACE"
        return

    bandcode = "E"
    instrumentcode = "H"
    orientationcode = "Z"

    if len(chan) == 3:
        bandcode = chan[0]
        instrumentcode = chan[1]
        orientationcode = chan[2]

    elif len(chan) == 2:
        bandcode = chan[0]
        if chan[1] in "ZNE":
            instrumentcode = "H"
            orientationcode = chan[1]
        elif chan[1] in "HLD":
            instrumentcode = chan[1]
            orientationcode = "Z"

    elif len(chan) == 1:
        c = chan[0]
        if c in "VZ":
            orientationcode = "Z"
        elif c in "NE":
            orientationcode = c
        elif c == "L":
            instrumentcode = "L"
            orientationcode = "Z"

    if len(sta) >= 2:
        last2 = sta[-2:]
        if last2[0] == "L" and last2[1] in "ZNEV":
            instrumentcode = "L"
            orientationcode = "Z" if last2[1] == "V" else last2[1]
            sta = sta[:-2]

    if len(sta) >= 4:
        last1 = sta[-1]
        if last1 in "ZNEV":
            orientationcode = "Z" if last1 == "V" else last1
            sta = sta[:-1]
        elif last1 == "L":
            instrumentcode = "L"
            orientationcode = "Z"
            sta = sta[:-1]

    if not bandcode or bandcode == "X":
        bandcode = "E"
    if not instrumentcode or instrumentcode == "X":
        instrumentcode = "H"
    if not orientationcode or orientationcode == "X":
        orientationcode = "Z"
    if orientationcode == "V":
        orientationcode = "Z"
    if instrumentcode not in ("H", "L", "D"):
        instrumentcode = "H"

    trace.stats.network = (trace.stats.network or "").strip().upper()
    trace.stats.station = sta
    trace.stats.location = loc
    trace.stats.channel = f"{bandcode}{instrumentcode}{orientationcode}"

# ============================================================================
# Helpers
# ============================================================================

def _stream_fingerprint(st):
    """Hash of trace IDs, start times, rates and samples, to spot duplicates."""
    import hashlib
    h = hashlib.sha1()
    for tr in sorted(st, key=lambda tr: (tr.id, tr.stats.starttime)):
        h.update(f"{tr.id}|{tr.stats.starttime.ns}|{tr.stats.sampling_rate!r}|".encode())
        h.update(np.ascontiguousarray(tr.data).tobytes())
    return h.hexdigest()


def _dmx_time_fields(st):
    """Collect SUDS descriptrace ``localtime``/``timecorrect`` values from a DMX stream."""
    out = {}
    for field in ("localtime", "timecorrect"):
        values = sorted({float(tr.stats.dmx.descripttrace[field]) for tr in st
                         if "dmx" in tr.stats and "descripttrace" in tr.stats.dmx
                         and field in tr.stats.dmx.descripttrace})
        out[field] = values[0] if len(values) == 1 else None
        out[field + "_all"] = ";".join(f"{v:g}" for v in values)
    return out


def remove_IRIG_channel(st):
    to_remove = [tr for tr in st if (tr.stats.station or "").upper().startswith("IRIG")]
    for tr in to_remove:
        st.remove(tr)


def fix_sampling_rate(st, fs):
    for tr in st:
        tr.stats.sampling_rate = fs


def snap_sampling_rate(fs, max_denominator=100):
    """Return ``fs`` snapped to the nearest fraction with a small denominator.

    DMX headers store the acquisition rate as float32. For the VDAP PCs this is
    100.80644989... Hz, the float32 image of 3125/31 Hz (a 9.92 ms sample
    interval). Snapping removes float32 noise so traces from one file (or
    several files) have identical rates and can be merged, and the value
    survives a MiniSEED write/read unchanged. The relative change is ~1e-8,
    unlike forcing a nominal rate (100 Hz is 0.8% off).
    """
    from fractions import Fraction
    fs = float(fs)
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError(f"Invalid sampling rate {fs!r}")
    if max_denominator is None:
        return fs
    snapped = float(Fraction(fs).limit_denominator(int(max_denominator)))
    # Accept the fraction only within ~3 float32 ulps of the header value; a
    # small denominator keeps neighbouring float32 values on the same fraction.
    return snapped if math.isclose(snapped, fs, rel_tol=2e-7) else fs


def snap_sampling_rates(st, max_denominator=100):
    """Snap every trace rate in place; keep the header value in stats."""
    for tr in st:
        raw = float(tr.stats.sampling_rate)
        if "vdap_raw_sampling_rate" not in tr.stats:
            tr.stats.vdap_raw_sampling_rate = raw
        tr.stats.sampling_rate = snap_sampling_rate(raw, max_denominator)
    return st

def discover_dmx_files(rawtop, pattern):
    return sorted(Path(rawtop).glob(pattern))


def extract_event_id(dmx_path: Path, extensions=("DMX",)):
    """
    Extract YYMMDDNN from YYMMDDNN.DMX (case-insensitive).

    ``extensions`` lists accepted extensions, e.g. ("DMX", "WVM"). The counter
    NN is two base-36 characters; a few archive names have a non-alphanumeric
    counter character (e.g. ``9507280!``), which is accepted and kept.
    """
    exts = "|".join(re.escape(e.upper()) for e in extensions)
    m = re.match(rf"(\d{{6}}[0-9A-Z!#$%&_-]{{2}})\.(?:{exts})$", Path(dmx_path).name.upper())
    return m.group(1) if m else None


def read_wvm_file(wvm_file: str | Path, fix: bool = True, defaultnet: str = "", *,
                  recovery_modes=("strict", "prefix", "resync")) -> Stream:
    """Read a multiplexed PC-SUDS (WVM/WVI/WVZ) file like :func:`read_dmx_file` reads a DMX.

    Uses :func:`flovopy.legacy.suds.mux.read_mux`, trying ``recovery_modes`` in
    order until one returns traces; for an intact file the traces equal
    DEMUX.EXE + read_dmx (ids, start times, rates, samples). With ``fix=True``
    an empty network becomes ``defaultnet`` and 12-bit unsigned samples
    (SUDS type 's', offset binary) have 2048 subtracted, as int32; other types
    are left as stored. Each trace gets ``stats.vdap_original_id`` and
    ``stats.mux_read_mode``; a partial recovery also keeps the reader report in
    ``stats.mux_recovery``. Returns an empty Stream if nothing is readable.
    """
    from flovopy.legacy.suds.mux import read_mux
    st, report, used = Stream(), None, None
    for mode in recovery_modes:
        try:
            st, report = read_mux(wvm_file, mode=mode)
        except Exception:
            continue
        if st:
            used = mode
            break
    if not st:
        return Stream()
    for tr in st:
        tr.stats.vdap_original_id = tr.id
        tr.stats.mux_read_mode = used
        if used != "strict":
            tr.stats.mux_recovery = {k: v for k, v in report.items() if k != "blocks"}
        if fix:
            if (tr.stats.network or "").strip().lower() in ("", "unk"):
                tr.stats.network = defaultnet
            if tr.stats.get("mux", {}).get("typedata") == "s":
                tr.data = tr.data.astype(np.int32) - 2048
    return st


def detect_pretrigger_window(trace_or_stream, *, settings=None):
    """Propose quiet prefixes and onset support in an already triggered record.

    Discoverable VDAP entry point for the generic implementation in
    ``flovopy.processing.detection.detect_pretrigger_window``. Settings and
    results are identical: no independent VDAP algorithm/defaults are applied.
    Use ``PretriggerSettings`` from ``flovopy.processing.detection`` to change
    the initial assumed noise duration, guard or station support. In particular,
    ``network_min_stations=1`` explicitly enables single-station analysis.

    This estimates quiet waveform prefixes, not the recorder's trigger time or
    configured buffer length. All proposals need review, especially for emergent
    rockfall/PDC signals. No files are written and inputs are not modified.
    """
    from flovopy.processing.detection import detect_pretrigger_window as detect
    return detect(trace_or_stream, settings=settings)
