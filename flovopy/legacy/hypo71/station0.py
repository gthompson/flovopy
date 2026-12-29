"""SEISAN/HYPO71 STATION0.HYP station coordinate files.

Moved from flovopy.core.vdap (which remains as a deprecated alias).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from obspy import UTCDateTime
from obspy.core.inventory import Inventory, Network, Station, Channel, Site

from ._geo import dm_to_decimal, haversine_km

# -----------------------------------------------------------------------------
# STATION0.HYP parsing
# -----------------------------------------------------------------------------

def station0_minutes(field: str) -> float:
    """
    Minutes from a 5-character STATION0.HYP minutes field.

    SEISAN writes minutes as F5.3, so a field without a decimal point has an
    implied one: '44613' is 44.613 minutes and ' 9609' is 9.609 minutes.
    A field with a decimal point is read as written: '44.53' is 44.53 minutes.
    (Reading '44613' as 44613 minutes, or as 44 minutes 61.3 seconds, puts
    stations hundreds of metres to kilometres from their true positions.)
    """
    f = field.strip()
    if not f:
        raise ValueError("empty minutes field")
    if "." in f:
        return float(f)
    return float(f.replace(" ", "0")) / 1000.0


def parse_station0_line(line: str, expected_len: Optional[int] = 27) -> Optional[dict]:
    """
    Parse one fixed-width STATION0.HYP station line.

    Expected layout
    ---------------
      cols  0:2   -> two leading blanks
      cols  2:6   -> station code
      cols  6:8   -> latitude degrees
      cols  8:13  -> latitude minutes (F5.3: '44613' = 44.613; see station0_minutes)
      col  13     -> latitude hemisphere (N/S)
      cols 14:17  -> longitude degrees
      cols 17:22  -> longitude minutes (F5.3)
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
        lat_min = station0_minutes(line[8:13])
        lat_hemi = line[13].strip().upper()

        lon_deg = int(line[14:17].strip())
        lon_min = station0_minutes(line[17:22])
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
