"""Deprecated alias: the contents of flovopy.core.vdap have moved.

Function names are unchanged:

- DMX/VDAP waveform tools -> flovopy.legacy.suds (module flovopy.legacy.suds.vdap):
  read_dmx_file, convert_dmx_to_seisan, fix_legacy_vdap_id, remove_IRIG_channel,
  fix_sampling_rate, snap_sampling_rate, snap_sampling_rates, discover_dmx_files,
  extract_event_id, detect_pretrigger_window
- HYPO71 summary lines -> flovopy.legacy.hypo71 (summary): parse_hypo71_line, parse_hypo71_file
- STATION0.HYP -> flovopy.legacy.hypo71 (station0): parse_station0_line, read_station0_file,
  subset_stations_within_radius, station0_to_inventory
- VDAP phase cards -> flovopy.legacy.hypo71 (phases): parse_vdap_phase_line,
  read_vdap_pha_file, read_vdap_pha_blocks, dedupe_picks, split_picks_by_time_gap,
  filter_picks_near_median
- dm_to_decimal, haversine_km -> flovopy.legacy.hypo71
"""
import warnings

from flovopy.legacy.hypo71 import *  # noqa: F401,F403
from flovopy.legacy.hypo71.phases import _VDAP_STAMP, _vdap_reference_minute  # noqa: F401
from flovopy.legacy.suds.vdap import (  # noqa: F401
    _dmx_time_fields, convert_dmx_to_seisan, detect_pretrigger_window, discover_dmx_files,
    extract_event_id, fix_legacy_vdap_id, fix_sampling_rate, read_dmx_file, remove_IRIG_channel,
    snap_sampling_rate, snap_sampling_rates)

warnings.warn('flovopy.core.vdap has moved: DMX/VDAP waveform tools to flovopy.legacy.suds, '
              'HYPO71/STATION0.HYP/phase-card readers to flovopy.legacy.hypo71 '
              '(function names unchanged)', FutureWarning, stacklevel=2)
