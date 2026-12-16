# SEISLOG (OS9 and QNX) event files

`flovopy.legacy.seislog` reads the raw event files written by SEISLOG acquisition
systems on OS9 (VME) and QNX computers. Before now these could only be read by
converting them with SEISAN's `os9sei` / `qnxsei`. The format comes from those two
programs and was checked on the original Montserrat Volcano Observatory (MVO)
digital-network (DSN) files, October 1996 – February 2001. On every file compared,
the reader returns exactly the samples in the SEISAN conversion.

```python
from flovopy.legacy.seislog import read_seislog, MVO_Y2K_YEARS

f = read_seislog('9707_01_1251_00T.MVO_18_C')   # variant auto-detected (os9/qnx)
f.header['starttime'], f.header['nchan'], f.samples_per_block
f.timing()            # block-clock QC: clock_class, rate_from_blocks, rate_header, ...
st = f.to_stream()    # ObsPy Stream, header start time, rate from the block clock
```

`read_os9(path)` and `read_qnx(path)` go straight to a Stream.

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
reader keeps every block stamp, but times the data from the main header, as
SEISAN does.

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
