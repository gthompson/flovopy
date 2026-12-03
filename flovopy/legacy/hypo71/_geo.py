"""Coordinate helpers for HYPO71-era fixed-width formats."""
from __future__ import annotations

import math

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
