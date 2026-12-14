"""PC-SUDS and VDAP waveform tools.

- dmx: validated reader for demultiplexed PC-SUDS (DMX) files, with optional
  recovery past corrupt structures (read_dmx, scan_dmx, ...)
- mux: Python DEMUX for multiplexed PC-SUDS (WVI, or gzipped WVZ) files; equals
  DEMUX.EXE + read_dmx on intact files and keeps every intact block of damaged
  ones (read_mux, scan_mux)
- vdap: VDAP DMX workflows (read_dmx_file, convert_dmx_to_seisan,
  fix_legacy_vdap_id, sampling-rate helpers, detect_pretrigger_window)
- timebase: per-event clock corrections (IRIG decode / IRIG.EXE stored value or log,
  interpolation, IRIG time zone) and pick time-basis checks
- irig: decode recorded IRIG time-code channels (full code or minute ticks), measure
  per-digitizer header-clock errors and optionally shift trace start times
- winsuds: wrappers for the external Win-SUDS utilities (DEMUX, IRIG, SUD2MSED, ...)

See docs/legacy_suds.md and docs/winsuds.md.
"""
from . import irig, timebase, winsuds
from .dmx import (DMXDefectError, compare_ascii, inspect_prefix, read_dmx, recover_dmx_prefix,
                  scan_dmx)
from .mux import MUXDefectError, read_mux, scan_mux
from .irig import apply_irig_corrections, check_irig, decode_irig_frames, irig_groups, minute_tick_offsets
from .vdap import (convert_dmx_to_seisan, detect_pretrigger_window, discover_dmx_files,
                   extract_event_id, fix_legacy_vdap_id, fix_sampling_rate, read_dmx_file, read_wvm_file,
                   remove_IRIG_channel, snap_sampling_rate, snap_sampling_rates)

__all__ = ['irig', 'timebase', 'winsuds', 'read_wvm_file', 'DMXDefectError', 'compare_ascii', 'inspect_prefix', 'read_dmx',
           'recover_dmx_prefix', 'scan_dmx', 'MUXDefectError', 'read_mux', 'scan_mux', 'convert_dmx_to_seisan', 'detect_pretrigger_window',
           'discover_dmx_files', 'extract_event_id', 'fix_legacy_vdap_id', 'fix_sampling_rate',
           'read_dmx_file', 'remove_IRIG_channel', 'snap_sampling_rate', 'snap_sampling_rates',
           'apply_irig_corrections', 'check_irig', 'decode_irig_frames', 'irig_groups', 'minute_tick_offsets']
