# HYPO71-era formats: `flovopy.legacy.hypo71`

Moved from `flovopy.core.vdap` (still importable from there with a `FutureWarning`; names unchanged).

| module | functions |
|---|---|
| `summary` | `parse_hypo71_line`, `parse_hypo71_file`: HYPO71 summary (catalog) lines to an ObsPy `Catalog`. Options for the standard layout: `dash_hemisphere=True` (HYPO71's `-` = default N/W, so `62-10.51` is west and negative), `require_magnitude=False` (blank MAG gives None), `extended=True` (gap, dmin, rms, erh, erz, quality columns) |
| `catalog` | `build_event`, `pick_from_dict`, `origin_from_summary`: phase-card picks and summary origins to an ObsPy `Event` with Picks, Arrivals (HYPO71 weight 0-4 gives time_weight 1-0), Origin (quality, horizontal/depth errors), Magnitude, provenance comments; `time_shift_s` and `time_uncertainty_s` apply a clock correction |
| `station0` | `parse_station0_line`, `read_station0_file`, `subset_stations_within_radius`, `station0_to_inventory`: STATION0.HYP coordinate files to a DataFrame or ObsPy `Inventory` |
| `phases` | `parse_vdap_phase_line`, `read_vdap_pha_file`, `read_vdap_pha_blocks`, `dedupe_picks`, `split_picks_by_time_gap`, `filter_picks_near_median`: VDAP HYPO71 phase cards (.PHA) |
| `_geo` | `dm_to_decimal`, `haversine_km` |

All are importable from `flovopy.legacy.hypo71`. Phase-card station codes are decoded with `flovopy.legacy.suds.fix_legacy_vdap_id`.
