"""HYPO71-era location formats.

- summary: HYPO71 summary (catalog) lines -> ObsPy Catalog
- station0: STATION0.HYP station files -> DataFrame / ObsPy Inventory
- catalog: picks + summary origins -> ObsPy Event (picks, arrivals, origin, magnitude)
- phases: VDAP HYPO71 phase cards (.PHA) and pick utilities

See docs/legacy_hypo71.md.
"""
from ._geo import dm_to_decimal, haversine_km
from .phases import (dedupe_picks, filter_picks_near_median, parse_vdap_phase_line,
                     read_vdap_pha_blocks, read_vdap_pha_file, split_picks_by_time_gap)
from .station0 import (parse_station0_line, read_station0_file, station0_to_inventory,
                       subset_stations_within_radius)
from .summary import parse_hypo71_file, parse_hypo71_line
from .catalog import build_event, origin_from_summary, pick_from_dict

__all__ = ['dm_to_decimal', 'haversine_km', 'dedupe_picks', 'filter_picks_near_median',
           'parse_vdap_phase_line', 'read_vdap_pha_blocks', 'read_vdap_pha_file',
           'split_picks_by_time_gap', 'parse_station0_line', 'read_station0_file',
           'station0_to_inventory', 'subset_stations_within_radius', 'parse_hypo71_file',
           'parse_hypo71_line', 'build_event', 'origin_from_summary', 'pick_from_dict']
