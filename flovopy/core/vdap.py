"""
vdap.py
-------

Utilities for working with legacy VDAP (Volcano Disaster Assistance Program)
data products, including:

- HYPO71 earthquake catalog files
- demultiplexed SUDS waveform files (DMX)
- fixed-width STATION0.HYP station coordinate files
- legacy VDAP-style waveform trace IDs

Main functionality
------------------
- parse_hypo71_line
- parse_hypo71_file
- read_dmx_file
- parse_station0_line
- read_station0_file
- subset_stations_within_radius
- fix_legacy_vdap_id
- convert_dmx_to_seisan
- detect_pretrigger_window (generic triggered-record onset/noise analysis)
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from obspy import read, Stream, Trace, UTCDateTime
from obspy.core.event import Catalog, Event, Origin, Magnitude, Comment

from obspy.core.inventory import Inventory, Network, Station, Channel, Site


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
    overwrite: bool = False,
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
    DMX file with its outcome (``written``, ``existing``, ``empty`` when no
    trace is left, or ``failed``), so its rows add up to every file found.

    Returns DataFrames: waveform_index, trace_id_map (unique verified output-ID
    mappings), trace_id_provenance (per-file observed mappings and status),
    failures, file_log; plus a summary dictionary. Existing-file mappings are included
    only when saved IDs and sample rates match the proposed conversion.
    CSV/LaTeX exports are optional; empty tables retain their column names.
    Per-file exceptions are collected unless continue_on_error=False.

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
    if max_files is not None and (
        isinstance(max_files, bool) or not isinstance(max_files, int) or max_files <= 0
    ):
        raise ValueError("max_files must be a positive integer or None")

    event_id_func = extract_event_id if event_id_func is None else event_id_func
    id_fixer = fix_legacy_vdap_id if id_fixer is None else id_fixer
    files = [p for p in discover_dmx_files(rawtop, pattern) if p.is_file()]
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} under {rawtop}")

    index_columns = ["event_id", "dmx_file", "wav_file", "starttime", "endtime",
                     "stations", "channels", "ntraces", "status",
                     "raw_sampling_rate", "sampling_rate", "dmx_localtime", "dmx_timecorrect",
                     "dropped_traces", "dropped_trace_ids"]
    if time_correction is not None:
        index_columns += ["raw_starttime", "clock_offset_s", "clock_regime"]
    provenance_columns = ["dmx_file", "event_id", "original_id", "fixed_id", "status",
                          "trace_status", "npts"]
    file_log_columns = ["dmx_file", "event_id", "status", "stage", "traces_read", "traces_saved",
                        "traces_no_samples", "traces_flat", "traces_irig", "wav_file", "error"]
    index_rows, provenance_rows, failures, file_log = [], [], [], []
    successful_map = {}
    claimed_paths = {}
    counts = dict(processed=len(files), written=0, existing=0, empty=0, failed=0)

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
            st = read_dmx_file(dmx, defaultnet=network, verbose=verbose, recover_partial=recover_partial,
                               recovery_mode=recovery_mode)
            if not st:
                raise ValueError("DMX reader returned an empty stream")
            if any(hasattr(t.stats,"dmx_recovery") for t in st):
                recovery_reports[str(dmx)] = dict(st[0].stats.dmx_recovery)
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
            name = (f"{t.year:04d}-{t.month:02d}-{t.day:02d}-"
                    f"{t.hour:02d}{t.minute:02d}-{t.second:02d}M."
                    f"{str(database).ljust(5, '_')}_{len(st):03d}")
            target = outroot / f"{t.year:04d}" / f"{t.month:02d}" / name
            key = target.resolve()
            if key in claimed_paths:
                raise ValueError(f"Output filename collision with {claimed_paths[key]}: {target}")
            claimed_paths[key] = str(dmx)
            existed = target.exists()
            stage = "write"
            wavpath = Path(write_wavfile(
                st, outroot, database,
                skip_existing=not overwrite,
                sort_traces=False, merge_traces=False, align_traces=False,
            ))
            if wavpath.resolve() != key or not wavpath.is_file():
                raise OSError(f"Writer did not produce expected file: {target}")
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
            status = "existing" if existed and not overwrite else "written"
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
# Coordinate helpers
# -----------------------------------------------------------------------------

def dm_to_decimal(deg: int, minutes: float, hemisphere: str) -> float:
    """
    Convert degrees + decimal minutes to signed decimal degrees.

    Parameters
    ----------
    deg
        Integer degrees.
    minutes
        Decimal arc-minutes.
    hemisphere
        One of N, S, E, W.

    Returns
    -------
    float
        Signed decimal degrees.
    """
    value = float(deg) + float(minutes) / 60.0
    if hemisphere.upper() in {"S", "W"}:
        value *= -1.0
    return value


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Great-circle distance in kilometers.
    """
    r_earth_km = 6371.0

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r_earth_km * math.asin(math.sqrt(a))


# -----------------------------------------------------------------------------
# HYPO71 parsing
# -----------------------------------------------------------------------------

def parse_hypo71_line(line: str, *, verbose: bool = False) -> Optional[dict]:
    """Parse the supported fixed-column HYPO71 summary dialect.

    Normalize hour/minute/second overflow by arithmetic from midnight.
    Blank optional quality fields are allowed; nonnumeric quality text is
    retained in n_ass_raw/time_residual_raw without rejecting the origin.
    Return UTCDateTime origin_time and the existing VDAP numeric field names.
    Unsupported/malformed origin records return None (optionally logged).
    """
    try:
        year = int(line[0:2]); month = int(line[2:4]); day = int(line[4:6])
        year += 1900 if year >= 70 else 2000
        hour = int(line[7:9].strip() or 0)
        minute = int(line[9:11].strip() or 0)
        seconds = float(line[12:17].strip() or 0)
        if hour < 0 or minute < 0 or not math.isfinite(seconds) or seconds < 0:
            raise ValueError('Invalid negative/nonfinite clock field')
        origin_time = UTCDateTime(year, month, day) + hour*3600 + minute*60 + seconds
        lat_deg = int(line[17:20]); lat_hem = line[20].upper()
        lat_min = float(line[21:26])
        lon_deg = int(line[27:30]); lon_hem = line[30].upper()
        lon_min = float(line[31:36])
        if lat_hem not in 'NS' or lon_hem not in 'EW':
            raise ValueError('Missing/invalid hemisphere')
        if not (0 <= lat_min < 60 and 0 <= lon_min < 60):
            raise ValueError('Invalid coordinate minutes')
        latitude = dm_to_decimal(lat_deg, lat_min, lat_hem)
        longitude = dm_to_decimal(lon_deg, lon_min, lon_hem)
        depth = float(line[37:43]); magnitude = float(line[44:50])
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError('Coordinates out of range')
        if not all(math.isfinite(v) for v in (depth, magnitude)):
            raise ValueError('Nonfinite depth/magnitude')
        nraw = line[51:53].strip(); rraw = line[62:].strip()
        def optional(text, converter):
            try:
                value = converter(text) if text else None
                return value if value is None or math.isfinite(value) else None
            except ValueError:
                return None
        return dict(origin_time=origin_time, latitude=latitude, longitude=longitude,
                    depth_km=depth, magnitude=magnitude,
                    n_ass=optional(nraw, int), time_residual=optional(rraw, float),
                    n_ass_raw=nraw or None, time_residual_raw=rraw or None)
    except (ValueError, IndexError, TypeError) as exc:
        if verbose:
            print(f'Failed to parse HYPO71 line: {line.rstrip()} | {exc}')
        return None



def parse_hypo71_file(file_path: str | Path, *, verbose: bool = True) -> tuple[Catalog, list[str]]:
    """
    Parse a HYPO71 file into an ObsPy Catalog.

    Parameters
    ----------
    file_path
        Path to the HYPO71 text file.
    verbose
        If True, print summary information.

    Returns
    -------
    (Catalog, list[str])
        Parsed ObsPy Catalog and list of unparsed lines.
    """
    file_path = Path(file_path)
    catalog = Catalog()
    unparsed_lines: list[str] = []

    with file_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            event_data = parse_hypo71_line(line)
            if event_data is None:
                unparsed_lines.append(line)
                continue

            event = Event()

            origin = Origin(
                time=event_data["origin_time"],
                latitude=event_data["latitude"],
                longitude=event_data["longitude"],
                depth=event_data["depth_km"] * 1000.0,
            )
            if event_data["n_ass"] is not None:
                origin.comments.append(Comment(text=f"n_ass: {event_data['n_ass']}"))
            if event_data["time_residual"] is not None:
                origin.comments.append(Comment(text=f"time_residual: {event_data['time_residual']} sec"))

            magnitude = Magnitude(mag=event_data["magnitude"])

            event.origins.append(origin)
            event.magnitudes.append(magnitude)
            catalog.append(event)

    if verbose:
        print(f"Parsed: {len(catalog)} | Unparsed: {len(unparsed_lines)}")

    return catalog, unparsed_lines


# -----------------------------------------------------------------------------
# STATION0.HYP parsing
# -----------------------------------------------------------------------------

def parse_station0_line(line: str, expected_len: Optional[int] = 27) -> Optional[dict]:
    """
    Parse one fixed-width STATION0.HYP station line.

    Expected layout
    ---------------
      cols  0:2   -> two leading blanks
      cols  2:6   -> station code
      cols  6:8   -> latitude degrees
      cols  8:13  -> latitude minutes
      col  13     -> latitude hemisphere (N/S)
      cols 14:17  -> longitude degrees
      cols 17:22  -> longitude minutes
      col  22     -> longitude hemisphere (E/W)
      cols 23:27  -> elevation in meters

    Parameters
    ----------
    line
        Input text line.
    expected_len
        Exact expected line length. If not None, lines with other lengths
        are ignored.

    Returns
    -------
    dict or None
        Parsed station record, or None if parsing fails.
    """
    line = line.rstrip("\n")

    if expected_len is not None and len(line) != expected_len:
        return None

    try:
        station = line[2:6].strip()
        lat_deg = int(line[6:8].strip())
        lat_min = float(line[8:13].strip())
        lat_hemi = line[13].strip().upper()

        lon_deg = int(line[14:17].strip())
        lon_min = float(line[17:22].strip())
        lon_hemi = line[22].strip().upper()

        elevation_m = int(line[23:27].strip())

        if not station:
            return None
        if lat_hemi not in {"N", "S"}:
            return None
        if lon_hemi not in {"E", "W"}:
            return None

        latitude = dm_to_decimal(lat_deg, lat_min, lat_hemi)
        longitude = dm_to_decimal(lon_deg, lon_min, lon_hemi)

        return {
            "station": station,
            "lat_deg": lat_deg,
            "lat_min": lat_min,
            "lat_hemi": lat_hemi,
            "lon_deg": lon_deg,
            "lon_min": lon_min,
            "lon_hemi": lon_hemi,
            "elevation_m": elevation_m,
            "latitude": latitude,
            "longitude": longitude,
        }

    except (ValueError, IndexError):
        return None


def read_station0_file(filepath: str | Path, expected_len: int = 27) -> pd.DataFrame:
    """
    Read a fixed-width STATION0.HYP station file into a pandas DataFrame.

    Parameters
    ----------
    filepath
        Path to the input text file.
    expected_len
        Exact required line length. Lines with other lengths are ignored.

    Returns
    -------
    pandas.DataFrame
        DataFrame of successfully parsed station rows.
    """
    filepath = Path(filepath)
    records: list[dict] = []

    with filepath.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parsed = parse_station0_line(line, expected_len=expected_len)
            if parsed is not None:
                records.append(parsed)

    return pd.DataFrame(records)


def subset_stations_within_radius(
    df: pd.DataFrame,
    center_lat: float,
    center_lon: float,
    radius_km: float,
) -> pd.DataFrame:
    """
    Return stations within a given radius of a center point.

    Parameters
    ----------
    df
        DataFrame from `read_station0_file()`.
    center_lat, center_lon
        Center point in decimal degrees.
    radius_km
        Radius in kilometers.

    Returns
    -------
    pandas.DataFrame
        Filtered DataFrame with added `distance_km` column.
    """
    if df.empty:
        return df.copy()

    out = df.copy()
    out["distance_km"] = out.apply(
        lambda row: haversine_km(
            row["latitude"],
            row["longitude"],
            center_lat,
            center_lon,
        ),
        axis=1,
    )
    out = out.loc[out["distance_km"] <= radius_km].sort_values("distance_km")
    return out.reset_index(drop=True)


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

    If fix=True, fill missing network codes with defaultnet and convert
    samples to float before subtracting the legacy 2048-count offset.

    The file is read with flovopy.legacy.dmx.read_dmx, which validates every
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

    from flovopy.legacy.dmx import DMXDefectError, read_dmx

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

            tr.data = tr.data.astype(float) - 2048.0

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


def extract_event_id(dmx_path: Path):
    """
    Extract YYMMDDNN from YYMMDDNN.DMX
    """
    m = re.match(r"(\d{6}[0-9A-Z]{2})\.DMX$", dmx_path.name.upper())
    return m.group(1) if m else None


# ============================================================================
# Station0 to Inventory
# ============================================================================


def station0_to_inventory(
    station0: str | Path | pd.DataFrame,
    *,
    network_code: str = "XX",
    source: str = "STATION0.HYP",
    sender: str = "",
    module: str = "flovopy.vdap",
    include_channels: bool = False,
    channel_codes: Optional[list[str]] = None,
    location_code: str = "",
    sample_rate: float = 100.0,
    start_date: UTCDateTime | str | None = None,
    end_date: UTCDateTime | str | None = None,
    station_type: str = "",
) -> Inventory:
    """
    Convert a STATION0.HYP station table into an ObsPy Inventory.

    Parameters
    ----------
    station0
        Either:
        - path to a STATION0.HYP file, or
        - pandas DataFrame returned by `read_station0_file()`

    network_code
        Network code to assign to all stations.
    source
        Inventory source string.
    sender
        Optional sender/creator string.
    module
        Optional module/software identifier.
    include_channels
        If True, create placeholder Channel entries for each station.
        If False, create Station objects only.
    channel_codes
        List of channel codes to create when `include_channels=True`.
        Default is ["BHZ"].
    location_code
        Location code to assign to generated channels.
    sample_rate
        Sample rate to assign to generated channels.
    start_date, end_date
        Optional start/end dates for stations and channels.
    station_type
        Optional free-text station description.

    Returns
    -------
    obspy.core.inventory.Inventory
        Inventory containing one Network with stations from the STATION0.HYP file.

    Notes
    -----
    This creates a minimal metadata representation suitable for:
    - plotting station maps
    - associating waveforms with approximate station coordinates
    - bootstrapping legacy metadata

    It does NOT create instrument responses.
    """
    if isinstance(station0, (str, Path)):
        df = read_station0_file(station0)
    elif isinstance(station0, pd.DataFrame):
        df = station0.copy()
    else:
        raise TypeError("station0 must be a file path or a pandas DataFrame")

    if df.empty:
        return Inventory(networks=[], source=source, sender=sender, module=module)

    if channel_codes is None:
        channel_codes = ["BHZ"]

    if start_date is not None:
        start_date = UTCDateTime(start_date)
    if end_date is not None:
        end_date = UTCDateTime(end_date)

    stations: list[Station] = []

    for _, row in df.iterrows():
        sta_code = str(row["station"]).strip().upper()
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        elev = float(row.get("elevation_m", 0.0))

        station = Station(
            code=sta_code,
            latitude=lat,
            longitude=lon,
            elevation=elev,
            creation_date=start_date,
            start_date=start_date,
            end_date=end_date,
            site=Site(name=sta_code),
        )

        if station_type:
            station.description = station_type

        if include_channels:
            for chan_code in channel_codes:
                channel = Channel(
                    code=chan_code,
                    location_code=location_code,
                    latitude=lat,
                    longitude=lon,
                    elevation=elev,
                    depth=0.0,
                    azimuth=0.0,
                    dip=-90.0 if chan_code.endswith("Z") else 0.0,
                    sample_rate=sample_rate,
                    start_date=start_date,
                    end_date=end_date,
                )
                station.channels.append(channel)

        stations.append(station)

    network = Network(
        code=network_code,
        stations=stations,
        description=f"Inventory created from {source}",
        start_date=start_date,
        end_date=end_date,
    )

    inv = Inventory(
        networks=[network],
        source=source,
        sender=sender,
        module=module,
    )
    return inv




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
