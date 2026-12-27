# SEISLOG (OS9 and QNX) event files

`flovopy.seisanio.seislog` reads the raw event files written by SEISLOG acquisition
systems on OS9 (VME) and QNX computers. Before now these could only be read by
converting them with SEISAN's `os9sei` / `qnxsei`. The format comes from those two
programs and was checked on the original Montserrat Volcano Observatory (MVO)
digital-network (DSN) files, October 1996 – February 2001. On every file compared,
the reader returns exactly the samples in the SEISAN conversion.

```python
from flovopy.seisanio.seislog import read_seislog, MVO_Y2K_YEARS

f = read_seislog('9707_01_1251_00T.MVO_18_C')   # variant auto-detected (os9/qnx)
f.header['starttime'], f.header['nchan'], f.samples_per_block
f.timing()            # block-clock QC: clock_class, rate_from_blocks, rate_header, ...
st = f.to_stream()    # ObsPy Stream, timed and rated from the block clock
```

`read_os9(path)` and `read_qnx(path)` go straight to a Stream.

The module used to be `flovopy.legacy.seislog`. That name (and
`flovopy.legacy.seislog.core`) still works and gives the same objects.

## Converting to SEISAN (MiniSEED)

`seislog_to_wavfile` does what `os9sei`/`qnxsei` do, but writes MiniSEED with a
SEISAN name (`yyyy-mm-dd-hhmm-ssM.DBSTR_nnn`, in `YYYY/MM` folders) through
`flovopy.seisanio.utils.helpers.write_wavfile`:

```python
from flovopy.seisanio.seislog import seislog_to_wavfile, MVO_Y2K_YEARS, mvo_dsn_seed_id

r = seislog_to_wavfile('9707_01_1251_00T.MVO_18_C', 'WAV', 'MVO',
                       year_map=MVO_Y2K_YEARS, seed_id=mvo_dsn_seed_id, network='MV')
r['path'], r['notes'], r['unmapped']
```

- **Timing:** the reader's default (block clock). If the block clock is more than
  `max_anchor_shift_s` (60 s) from the main header, the header time is used, so
  the file name matches the source. `as_os9sei=True` uses the header rate and time,
  as SEISAN does. Blocks that cannot be placed in time are dropped.
- **Channel ids:** `seed_id(station, component)` returns a SEED id or `None`. A
  channel without one keeps its SEISLOG code, cut to 3 characters, and is listed
  in `r['unmapped']`.
- **Segments:** a channel recorded in several segments is written unmerged (gaps
  and overlaps kept). The file is then named from the header time and the number
  of distinct channels.
- **Encoding:** Steim2, or INT32 when Steim2 cannot hold the sample differences
  (over 30 bits, e.g. stale blocks next to live data). The samples are the same.
- An existing file is kept (`skip_existing=True`). `r['notes']` says which of the
  cases above applied.

The MVO DSN 1996–1999 originals from the 2004 Roxio DVD backup were converted this
way (about 44,000 files).

## Format

- **Main header:** 1024 bytes of ASCII in fixed Fortran columns. It holds the start
  time, the number of channels, the sample interval, the samples per channel, the
  byte order and word size, the digitizer unit, the block length, and 8 characters
  per channel (station + component).
- **Data blocks:** each is `rlength` bytes. Block *k* (0-based) starts at byte
  `(k + 1 + 1024 // rlength) * rlength`. That is `os9sei`'s direct-access record,
  so bytes between the header and the first block are unused.
- **Block contents:** a 64-byte ASCII block header, then the samples, interleaved
  by channel.
  - The block header begins with the block's own time, `hh:mm:ss.sss dd/mm/yy`
    (separators vary), or the same with a 4-digit year.
  - On OS9 it is followed by day-of-year and clock flags (e.g. `A SNC`); on QNX by a
    clock status (`SET` = synchronised).
- **Samples:**
  - OS9: 2- or 4-byte integers, byte order from the header (blank = big-endian VME).
  - QNX: always 4-byte little-endian, as `qnxsei` reads them.

## Timing

Each block normally holds one second of data and carries its own timestamp. The
reader keeps every block stamp.

- **Start time:** by default (`anchor='auto'`) each trace is timed from the most
  common of its block stamps, each counted back to the trace's first block. This
  ignores ±1 s jitter. `anchor='header'` times the data from the main header
  instead, as `os9sei`, `qnxsei` and SEISAN do. `'auto'` falls back to the header
  when the block clock drifts, has no stamps, or the clock time is more than 30 days from the
  header. The first trace's clock-minus-header offset is left in
  `f.anchor_shift_s`.

- **Sample rate:** by default it is samples per block ÷ the median step between
  block stamps (`sampling_rate='blocks'`). The alternatives are:
  - `'header'`: 1 / header interval, as `os9sei` writes it;
  - `'qnxsei'`: `qnxsei`'s estimate from the first and last 10 block times;
  - a number.
- **New traces:** by default (`mode='physical'`) a new trace starts only where bytes
  are missing from the file. `mode='blocks'` also splits wherever the block clock
  jumps.

Block clocks are not always trustworthy. `SeislogFile.timing()['clock_class']` is one of:

| class | meaning |
|---|---|
| `ok` | every stamp on a straight line |
| `jitter` | stamps wobble by ≤ 1 s and return (data contiguous) |
| `drift` | stamps creep in ≤ 2 s steps (e.g. a stalled block clock) |
| `jump` | larger steps: splice, lost chunk, stale buffer |
| `stale` | first readable block not at the header time |
| `partial_times` | some stamps unreadable |
| `no_times` | no readable stamps |

### Block-clock jumps need checking against other data

`mode='blocks'` trusts the stamps of every segment. On the MVO DSN a jump had
several causes, and only some of them mean the stamps are right:
- **Stale buffer:** blocks left over from an earlier recording, with their true stamps.
  They equal that recording, so they can be checked against it.
- **Date glitch:** the date field flips by whole days while the time of day carries on.
- **Clock reset:** after a restart, stamps jump to a wrong time and the data are live.
  At the stamped time they conflict with what was really recorded.

A file reader can't tell these apart by itself. The MontserratSDS project's
`verify_splices.py` checks each segment against the rest of the archive and keeps the
stamps only where the data prove them.

Fill: the recorder sometimes left the end of a file unwritten, filled with ASCII `l`
(0x6C6C6C6C) or zero bytes. Such blocks are dropped and listed in `fill_blocks`.

## Damaged files

If the block grid breaks (bytes lost mid-file, blocks of another channel count,
truncation), the reader re-synchronises on block timestamps found in the bytes.
- Whole blocks are kept.
- A remainder shorter than a block is dropped, and its size is listed in
  `dropped_piece_sizes`. A size of 64 + 4·spb·n means a whole block with n channels.
- Block indices that follow missing bytes are listed in `physical_breaks`.
- Values are never changed.

## Montserrat (MVO DSN) specifics (opt-in)

- **Sample rate:** the header interval is 0.0133 s (75.19 Hz), but every block holds
  75 samples per second of the recorder clock, so the true rate is **75.00 Hz**. The
  reader's default `sampling_rate='blocks'` gives 75.0.
- **Header times:** about 10% of DSN main headers are off by a whole second
  (mostly 2000–2001) while the block clock is right. Timed from the block clock,
  consecutive files join with no gap; timed from the header, they overlap or
  leave a 1 s gap. SEISAN conversions inherit the header error.
- **Y2K:** OS9 was not Y2K-safe. BGS put a box in the MVO Operations Room that
  subtracted exactly 8 years from the GPS time code, so OS9 stamped 2000 as 1992 and
  2001 as 1993; the 8 years were normally added back after transfer. For files still
  stamped 1992/1993, pass `year_map=MVO_Y2K_YEARS`.
- **SEED ids:** `mvo_dsn_seed_id(station, component)` maps the DSN components
  (`SBJx`→`BHx`, `S Jx`→`SHx`, `A JN`→`SHN`, `PRES`→`BDF`; network `MV`). The
  mapping was verified by identical samples in the 2015 SEISAN→SDS archive. It
  returns `None` where the mapping is not obvious (DUMM/TEST/blank stations).
- **QNX:** the MVO analogue network (ASN, 2001–2004) ran SEISLOG on QNX. Those
  originals were converted with `qnxsei` and not kept, so the QNX path is built from
  `qnxsei.for` and tested only on synthetic files.
