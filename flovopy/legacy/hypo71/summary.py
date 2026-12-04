"""HYPO71 summary (catalog) lines to an ObsPy Catalog.

Moved from flovopy.core.vdap (which remains as a deprecated alias).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from obspy import UTCDateTime
from obspy.core.event import Catalog, Event, Origin, Magnitude, Comment

from ._geo import dm_to_decimal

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
