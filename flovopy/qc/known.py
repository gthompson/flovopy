"""Curated known issues: one row per finding, of any length of time.

Generalised from the KSC data-quality register (``ksclib/data_quality.py`` and ``03_stationxml/data_quality.csv``,
2026-12-21). Automatic flags (``flovopy-flags``) find candidates; once someone has checked a problem, it goes
into a table like this, and processing drops or annotates those channel-times.

    from flovopy.qc import known
    table = known.load("data_quality.csv")
    known.flags(table, "MV.MTB3.00.HHZ", "2018-08-01", "2018-08-02")     # rows overlapping that window
    st = known.drop_flagged(st, table)                                   # drop traces overlapping dead/suspect rows
    flags = known.as_flags(table)                                        # in the common flag-table form

Columns:

===========  =====================================================================================
seed_id      NET.STA.LOC.CHA; shell wildcards allowed (``MV.MTB?.00.HH?``)
starttime    ISO UTC
endtime      ISO UTC, exclusive
severity     ``dead`` (no usable signal) | ``suspect`` (use with care, or not for amplitudes) |
             ``info`` (a caveat, e.g. repaired overflow, a gap)
issue        short tag, the same vocabulary as the automatic flags where possible: no_signal,
             digitizer_floor, railed, clipping, noisy, spikes, dropout, dc_step, gain_drop,
             unstable_gain, no_power, mass_off_centre, electrical_pulse, ...
found_by     notebook / script / report with the evidence
date_found   YYYY-MM-DD
evidence     what was seen
===========  =====================================================================================
Extra columns (KSC's ``in_ksc_xml``) are kept.
"""
from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path

import pandas as pd

from flovopy.detectors.base import FLAG_COLUMNS

COLUMNS = ["seed_id", "starttime", "endtime", "severity", "issue", "found_by", "date_found", "evidence"]
SEVERITIES = ("dead", "suspect", "info")


def load(path) -> pd.DataFrame:
    """The table, with times as pandas UTC timestamps. Checks columns and severities."""
    path = Path(path)
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in COLUMNS if c not in t]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    bad = sorted(set(t.severity) - set(SEVERITIES))
    if bad:
        raise ValueError(f"{path}: unknown severity {bad}")
    for c in ("starttime", "endtime"):
        t[c] = pd.to_datetime(t[c], utc=True, format="mixed")
    return t


def _ts(x):
    t = pd.Timestamp(str(x))
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def flags(table, seed_id, starttime, endtime, severities=SEVERITIES) -> pd.DataFrame:
    """Rows of `table` matching `seed_id` that overlap [starttime, endtime)."""
    t0, t1 = _ts(starttime), _ts(endtime)
    m = table.seed_id.map(lambda p: fnmatchcase(seed_id, p)) & (table.starttime < t1) & (table.endtime > t0) & \
        table.severity.isin(severities)
    return table[m]


def drop_flagged(st, table, severities=("dead", "suspect")):
    """Copy of the obspy Stream without traces that overlap a row of the given severities."""
    from obspy import Stream
    return Stream([tr for tr in st if flags(table, tr.id, tr.stats.starttime.datetime,
                                            tr.stats.endtime.datetime, severities).empty])


def as_flags(table) -> pd.DataFrame:
    """The table in the common flag form of :mod:`flovopy.detectors.base` (UTC-naive times)."""
    return pd.DataFrame(dict(seed_id=table.seed_id, start=table.starttime.dt.tz_convert(None),
                             end=table.endtime.dt.tz_convert(None), flag=table.issue,
                             detector="qc.known:" + table.severity, score=float("nan"),
                             detail=table.evidence))[FLAG_COLUMNS]
