"""SEED band codes for Nanometrics Centaur broadband channels.

Why
---
The Centaur names its channels with band code ``D`` whenever it samples at 250 Hz or more (``DH?`` for a
seismometer on Sensor A, ``DD?``/``DDF`` for a pressure sensor on Sensor B). In the SEED convention
(SEED 2.4 Appendix A) the band code depends on both the sample rate and the sensor's long-period corner:

    sample rate     corner period < 10 s     corner period >= 10 s (broadband)
    250-999 Hz      D                        C
     80-249 Hz      E                        H

The KSC Centaurs record broadband sensors only: Trillium Compact (120 s), infraBSU (-3 dB at about
0.035 Hz, i.e. ~28 s) and Chaparral M25. Their channels are therefore ``C??`` at 250/500 Hz and ``H??``
at 100 Hz (decision of G. Thompson, 2026-11-26). A Centaur re-configured to 100 sps still writes ``D??``
(KSC B20, 2026-04-04..06-14), so the band letter is chosen per record from its own sample rate.

How
---
Only the 3-byte channel field of each MiniSEED 2 record header changes; the data bytes are copied
untouched, so the conversion is lossless. ``rename_centaur_sds`` writes a renamed copy of a Centaur SDS
tree (non-broadband channels such as ``LH?`` and SOH are copied unchanged); a day file whose sample rate
changes is split into a ``C??`` and an ``H??`` file. ``seed_channel`` / ``rename_stream`` do the same for
traces already in memory (``stage_miniseed(..., instrument='centaur')``).

Set ``sources.centaur.seed_band_codes: false`` in a service run to keep the Centaur's own codes.
"""
from __future__ import annotations

import shutil
import struct
from collections import OrderedDict
from pathlib import Path

CENTAUR_D_PREFIXES = ("DD", "DH")    # Sensor B pressure, Sensor A seismometer (never DP?: geophones)


def seed_band(sampling_rate: float) -> str | None:
    """'C' for 250-999 Hz, 'H' for 80-249 Hz, else None (leave the code alone)."""
    if 250 <= sampling_rate < 1000:
        return "C"
    if 80 <= sampling_rate < 250:
        return "H"
    return None


def seed_channel(channel: str, sampling_rate: float) -> str:
    """SEED code for a Centaur broadband channel; any other code is returned unchanged."""
    if len(channel) != 3 or channel[:2] not in CENTAUR_D_PREFIXES:
        return channel
    band = seed_band(sampling_rate)
    return band + channel[1:] if band else channel


def rename_stream(stream):
    """Rename Centaur D?? traces of an ObsPy Stream in place (C?? / H?? by sample rate); returns it."""
    for tr in stream:
        tr.stats.channel = seed_channel(tr.stats.channel, tr.stats.sampling_rate)
    return stream


# ---------------------------------------------------------------------------
# Record-level (lossless) renaming of MiniSEED 2 files
# ---------------------------------------------------------------------------
def _byteorder(rec: bytes) -> str:
    year = struct.unpack(">H", rec[20:22])[0]
    return ">" if 1900 <= year <= 2100 else "<"


def _sample_rate(rec: bytes, bo: str) -> float:
    f, m = struct.unpack(bo + "hh", rec[32:36])
    if f == 0 or m == 0:
        return 0.0
    if f > 0 and m > 0:
        return float(f * m)
    if f > 0 > m:
        return -f / m
    if f < 0 < m:
        return -m / f
    return 1.0 / (f * m)


def _record_length(rec: bytes, bo: str) -> int | None:
    off = struct.unpack(bo + "H", rec[46:48])[0]
    for _ in range(20):
        if not off or off + 7 > len(rec):
            return None
        btype, nxt = struct.unpack(bo + "HH", rec[off:off + 4])
        if btype == 1000:
            return 2 ** rec[off + 6]
        off = nxt
    return None


def split_records(data: bytes) -> "OrderedDict[str, bytearray]":
    """{SEED channel code: records} for the bytes of one Centaur D?? MiniSEED file.

    Raises ValueError on an unparsable record (e.g. a zero-filled file) or a non-D[DH] channel.
    """
    out, pos = OrderedDict(), 0
    while pos < len(data):
        head = data[pos:pos + 512]
        if len(head) < 64:
            raise ValueError(f"truncated record at byte {pos}")
        bo = _byteorder(head)
        rl = _record_length(head, bo)
        if not rl or pos + rl > len(data):
            raise ValueError(f"unparsable record at byte {pos}")
        cha = data[pos + 15:pos + 18].decode("ascii", "replace")
        if cha[:2] not in CENTAUR_D_PREFIXES:
            raise ValueError(f"record at byte {pos} has channel {cha!r}")
        new = seed_channel(cha, _sample_rate(head, bo))
        rec = bytearray(data[pos:pos + rl])
        rec[15:18] = new.encode("ascii")
        out.setdefault(new, bytearray()).extend(rec)
        pos += rl
    return out


def _sds_parts(path: Path):
    parts = path.name.split(".")
    if len(parts) != 7:
        return None
    return parts  # net, sta, loc, cha, type, year, jday


def rename_centaur_sds(source_sds, target_sds, *, dry_run=False, verbose=True):
    """Copy a Centaur SDS tree to ``target_sds`` with D?? broadband channels renamed to C??/H??.

    Files whose channel is not D[DH]? are copied unchanged. A D?? file that cannot be parsed (e.g. all
    zero bytes) is copied unchanged and reported, so nothing is lost. ``target_sds`` must not exist or
    must be empty. Returns a summary dict.
    """
    from flovopy.sds.merge_sds_archives import discover_sds_files

    src = Path(source_sds).expanduser().resolve()
    dst = Path(target_sds).expanduser().resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError("source and target SDS must not contain one another")
    if dst.exists() and any(dst.iterdir()):
        raise FileExistsError(f"target SDS is not empty: {dst}")
    summary = {"source": str(src), "target": str(dst), "dry_run": dry_run, "renamed_files": 0,
               "copied_files": 0, "split_files": 0, "unparsable": [], "renamed_channels": {}}
    for p in discover_sds_files(src):
        rel = p.relative_to(src)
        parts = _sds_parts(p)
        if parts is None or parts[3][:2] not in CENTAUR_D_PREFIXES:
            summary["copied_files"] += 1
            if not dry_run:
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst / rel)
            continue
        try:
            pieces = split_records(p.read_bytes())
        except ValueError as exc:
            summary["unparsable"].append(f"{p}: {exc}")
            summary["copied_files"] += 1
            if not dry_run:
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst / rel)
            continue
        net, sta, loc, cha, typ, year, jday = parts
        summary["renamed_files"] += 1
        summary["split_files"] += len(pieces) > 1
        for new, blob in pieces.items():
            key = f"{cha}->{new}"
            summary["renamed_channels"][key] = summary["renamed_channels"].get(key, 0) + 1
            out = dst / year / net / sta / f"{new}.{typ}" / f"{net}.{sta}.{loc}.{new}.{typ}.{year}.{jday}"
            if out.exists():
                raise FileExistsError(f"{out} already written: two source files map to one target")
            if not dry_run:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(bytes(blob))
    if verbose:
        print(f"Centaur SEED band codes: {summary['renamed_files']} files renamed "
              f"({summary['split_files']} split by sample rate), {summary['copied_files']} copied, "
              f"{len(summary['unparsable'])} unparsable D?? files copied unchanged")
    return summary
