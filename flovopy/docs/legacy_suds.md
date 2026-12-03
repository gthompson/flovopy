# PC-SUDS and VDAP tools: `flovopy.legacy.suds`

| module | contents |
|---|---|
| `flovopy.legacy.suds.dmx` | validated DMX reader: `read_dmx`, `scan_dmx`, `DMXDefectError`; former `recover_dmx_prefix`, `inspect_prefix`, `compare_ascii` |
| `flovopy.legacy.suds.vdap` | VDAP DMX workflows: `read_dmx_file`, `convert_dmx_to_seisan`, `fix_legacy_vdap_id`, `snap_sampling_rate(s)`, `fix_sampling_rate`, `remove_IRIG_channel`, `discover_dmx_files`, `extract_event_id`, `detect_pretrigger_window` |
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
