# PC-SUDS and VDAP tools: `flovopy.legacy.suds`

| module | contents |
|---|---|
| `flovopy.legacy.suds.dmx` | validated DMX reader: `read_dmx`, `scan_dmx`, `DMXDefectError`; former `recover_dmx_prefix`, `inspect_prefix`, `compare_ascii` |
| `flovopy.legacy.suds.vdap` | VDAP DMX workflows: `read_dmx_file`, `convert_dmx_to_seisan`, `fix_legacy_vdap_id`, `snap_sampling_rate(s)`, `fix_sampling_rate`, `remove_IRIG_channel`, `discover_dmx_files`, `extract_event_id`, `detect_pretrigger_window` |
| `flovopy.legacy.suds.irig` | IRIG time-code decoding and per-digitizer clock corrections: `check_irig`, `apply_irig_corrections`, `decode_irig_frames`, `minute_tick_offsets`, `irig_groups` |
| `flovopy.legacy.suds.winsuds` | wrappers for the external Win-SUDS utilities (see `winsuds.md`) |

All public names are importable from `flovopy.legacy.suds`. HYPO71, STATION0.HYP and VDAP phase-card readers are in `flovopy.legacy.hypo71` (`legacy_hypo71.md`).

The old modules `flovopy.core.vdap`, `flovopy.core.winsuds` and `flovopy.core.dmx_recovery` remain as aliases that emit a `FutureWarning` naming the new location; function names did not change.

## DMX reader

`read_dmx(path, mode=..., guard_last_trace=True, ascii_file=None, station=None)` reads a demultiplexed PC-SUDS file and returns `(Stream, report)`. It replaces direct use of ObsPy's DMX reader, which has two failure modes on real archives:

- A structure tag with negative or zero lengths makes `obspy.io.dmx` seek backwards and re-read the same bytes forever, allocating traces until memory runs out (several GB for a 400 kB file) instead of raising.
- Header text is decoded as UTF-8, so files with bytes such as 0xfd in the one-byte `descriptor` field raise `UnicodeDecodeError`.

`read_dmx` walks the structures itself, decodes header text as latin-1 and validates every structure tag (sync `S` plus the file's machine byte, id 1–99, non-negative lengths, structure inside the file) and every trace descriptor (64-byte descriptor, known data type, `length * itemsize == len_data`, rate in (0, 10000], year 1900–2100, station text `[A-Za-z0-9_]{1,5}`, finite float samples). Zero-sample traces are valid. For a file with no defect the Stream is identical to `obspy.read(path, format='DMX')`, including `stats.dmx`, and traces carry no `dmx_recovery`.

### Modes

| mode | at the first defect |
|---|---|
| `strict` (default) | raise `DMXDefectError` (its `.report` describes the defect) |
| `prefix` | keep complete traces before it and stop |
| `resync` | scan forward for the next offset that passes the same checks, starts within 2 days of the file's first trace, and is followed by another valid tag (or EOF); continue from there |

`guard_last_trace=True` discards the trace immediately preceding each defect, since damage may begin inside its samples. In `prefix` mode `ascii_file` (SUD2ASC text) can instead confirm traces sample by sample; recovery then stops before the first unconfirmed trace.

No byte edits, clock corrections, sample repairs, ID mapping or count offsets are applied, and source files are only read.

### Provenance

The report holds `method`, `source_sha256`, `source_bytes`, `valid_prefix_bytes`, `stop_reason`, `partial`, `defects` (each `start`, `end`, `reason`; `end` is where reading resumed, or the file length), `skipped_bytes`, `discarded_guard_trace(s)`, `accepted_traces` and any ASCII comparison. When a file has a defect, each returned trace carries `stats.dmx_recovery`: the report plus `trace_offset` and `segment` (0 before the first defect, *k* after the *k*-th resync). MiniSEED does not keep this; retain it in an index.

`scan_dmx(blob, resync=False)` exposes the walk (trace records and defects) without building traces.

### VDAP integration

`flovopy.legacy.suds.read_dmx_file` reads with `mode='strict'`. On a defect, `recover_partial=True` (reader default) retries with `recovery_mode` (`'prefix'` by default, or `'resync'`), emits a RuntimeWarning and adds `original_error` to `stats.dmx_recovery`; `recover_partial=False` returns an empty Stream. Fix/count-offset behaviour is applied once, after reading. `convert_dmx_to_seisan` defaults to `recover_partial=False`, so production output does not change silently; with `recover_partial=True` it passes `recovery_mode` through and adds `partial_recovery` and `recovery_details` columns to the waveform index.

`recover_dmx_prefix(path)` is `read_dmx(path, mode="prefix")`; it and `inspect_prefix`/`compare_ascii` keep their former signatures.

### Validation on archive data (Nevado del Ruiz OVSM, Galeras OVSP)

- 1,994 random undamaged files: identical to ObsPy (data, IDs, times, rates, all descriptor fields). ObsPy could not read 4 further files in the sample (UTF-8 headers).
- 800 OVSM files from August 2003: all read; 309 of them fail in ObsPy with `UnicodeDecodeError`.
- 346 files with corrupt structure tags (ObsPy loops on these): `prefix` keeps 10,185 traces / 51.9 M samples, `resync` 12,124 traces / 67.8 M samples (both with the guard). Where a resynced trace overlaps the same station's trace from before the defect (within-file duplicates recorded by two digitizers), 1,293 of 1,315 overlaps are sample-identical, 14 match at a 1–2 sample offset and 8 match with E/N labels swapped in the source. All 184 checkable guard traces were intact on this dataset.

Agreement between overlapping copies supports the structural recovery; it does not validate acquisition clocks or signal quality.

## MUX reader (Python DEMUX): `flovopy.legacy.suds.mux`

`read_mux(path, mode='strict'|'prefix'|'resync', guard_block=True, infer_timing=False, sample_range=None)` reads a multiplexed PC-SUDS file (`.WVI`, or the gzip-compressed `.WVZ`) directly and returns `(Stream, report)`; no Win-SUDS executable is needed.

Layout: STATIONCOMP structures (id 5, 76 bytes) list the channels in order (network bytes 0-3, station 4-8, component 9). Each MUXDATA structure (id 6) has a 32-byte header (`netname[4]`, `begintime` f8, `loctime` i2, `numchans` i2, `dig_rate` f4, `typedata` c, `descript` c, `spareg` i2, `numsamps` i4, `blocksize` i4) followed by `blocksize` samples of channel 0, then channel 1, and so on (channel-major within each block).

- Intact files: the result equals DEMUX.EXE's DMX read with `read_dmx()` (ids, start times, rates, dtypes, samples). Validated on the INETER/Telica 1999-2000 archive (`/mnt/10TB_A/NICARAGUA/mel/raw`).
- Damaged files: DEMUX.EXE writes a header-only DMX when any structure is damaged. `read_mux` validates every tag and MUXDATA header; `prefix` keeps blocks before the first defect, `resync` continues at the next valid MUXDATA block (begintime within 2 days of the first block and followed by a valid tag). The block just before each defect is dropped by default (`guard_block`), because inserted bytes inside its samples are what usually break the next tag.
- Every block is placed by its own `begintime`; non-contiguous blocks start a new trace, so a dropped block leaves a gap instead of being closed up.
- Truncated `.WVZ` gzip streams yield their readable prefix and are reported as a defect.
- Unlike DEMUX.EXE, no TIMECORRECTION structures are applied.
- `infer_timing=True` (opt-in) recovers blocks whose header start was overwritten (from the sync byte up to the first 22 bytes, i.e. tag, network and low begintime bytes). A block is accepted only at exactly the expected file position, with its last 20 header bytes (loctime .. blocksize) identical to the previous block's, and followed by a valid structure, another such block or end of file. Its begintime is the previous block's end time, unless the stored begintime is still within half a sample of it. Inferred blocks become separate traces with `stats.mux.timing_inferred = True` and are listed in `report['inferred_blocks']`. In the INETER archive it accepts 115 blocks in 6 events (their stored begintimes are garbage), but every one of those blocks also holds out-of-range samples, so none survives `sample_range=(0, 4095)`: there, the header damage came with data damage.
- `sample_range=(lo, hi)` (opt-in) rejects a block with any sample outside the range, e.g. `(0, 4095)` for 12-bit offset-binary data. In the INETER archive it removed garbage blocks with valid headers from 5 damaged events.

## IRIG time codes: `flovopy.legacy.suds.irig`

Reads the recorded IRIG channel(s) of a SUDS stream in pure Python (no Win-SUDS `IRIG.EXE`) and measures how far each digitizer's header clock is from the time code. Nothing changes unless `apply_irig_corrections` is called.

```python
from flovopy.legacy.suds import read_dmx, check_irig, apply_irig_corrections
st, _ = read_dmx('07100236.RHB', mode='resync')      # keep the original trace order
results = check_irig(st)                              # one dict per IRIG trace (digitizer)
fixed, log = apply_irig_corrections(st, results)      # shifts start times of 'offset' groups only
```

**Formats**
- *Full time code* (IRIG-E-like): 10 pulses/s; 20/50/80 ms pulses = 0/1/marker; IRIG-B field layout (seconds, minutes, hours, day of year); 10-s frames. Gives the absolute `header - IRIG` offset. The year comes from the trace start, with a year-boundary check.
- *Minute ticks*: a pulse every 10 s and a 0.35–0.6 s pulse on the minute. Gives the error modulo 60 s only.

**Groups.** Each IRIG trace times the traces after it in the file, up to the next IRIG trace (one digitizer). Traces before the first IRIG trace form no group; `apply_irig_corrections(leading='uniform')` gives them the common correction when all groups agree.

**Status of each group** (`check_irig(tol=0.05, min_frames=3, max_spread=0.1, max_offset=86400)`):

| status | rule | `correction_s` | `candidate_correction_s` |
|---|---|---|---|
| `ok` | full code, \|offset\| ≤ tol | 0 | |
| `offset` | full code, ≥ min_frames frames within max_spread | −offset | |
| `whole_hours` | full code, offset within 1 s of a nonzero multiple of 3600 s | None | −offset |
| `unreliable` | full code otherwise, or \|offset\| > max_offset | None | |
| `mod60` | minute ticks only | None | −offset (right only if the true error was < 30 s) |
| `none` | no decodable IRIG | None | |

`whole_hours` is a time-zone error, but the IRIG alone cannot say whether the header or the time-code generator was on local time. Apply the candidate (`use_candidates=('whole_hours',)`) only with independent evidence. `correction_s` is the number of seconds to add to start times; samples are never changed.

**Validation.** Checked on 189,736 Nevado del Ruiz (OVSM, 2000–2015) and Galeras (OVSP, 2005) files, through the earlier stand-alone version of this code. On a 1,500-file sample this module reproduces that run on 2,502 of 2,507 IRIG traces. The other 5 are misread day-of-year codes; both versions class them unreliable.
