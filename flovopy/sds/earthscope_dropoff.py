"""Upload an SDS miniSEED archive, or other files, to the EarthScope Dropoff system.

EarthScope's batch submission system (from July 2026; it replaced miniseed2dmc)
accepts files in four categories: ``miniseed``, ``stationxml``, ``assembled``
(any non-empty files, e.g. a zipped event dataset and its README) and ``emtf``.
There is no BUD or file-layout requirement: client-side validation checks only
that each miniSEED file holds valid records (pymseed) or that StationXML
validates against the FDSN 1.2 schema. On the server, EarthScope also checks
that you have contributor permission for every network/station in the file.

Two points to keep in mind before uploading miniSEED:

- Newly submitted data replace overlapping archived data with the same
  identifiers and time span; removal is manual (help@earthscope.org).
- Quality codes are archived as submitted (no longer rewritten to "M").

The remote key of each file is ``<prefix><path relative to the SDS root>``, so
the SDS layout is kept inside your dropoff area. Uploading to an existing key
replaces that object and adds a history entry.

Dry run is the default: files are collected, filtered and validated, and a
summary is printed. Pass ``--upload`` to send them.

Command line (installed as ``flovopy-dropoff``)::

    flovopy-dropoff sds /data/SDS --net 1R --years 2016-2023 --prefix ksc/1R_2016-2023/
    flovopy-dropoff sds /data/SDS --net 1R --years 2016-2023 --prefix ksc/1R_2016-2023/ --upload
    flovopy-dropoff files KSC_1R_2016-2023.xml --category stationxml --prefix ksc/metadata/
    flovopy-dropoff files FAIR.zip README.md --category assembled --prefix 25-028/2026-12/

Uploading needs ``pip install "earthscope-sdk[dropoff]"`` (the ``earthscope``
extra of FloVoPy) and EarthScope credentials, e.g. from ``es login`` with
``earthscope-cli``.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from flovopy.sds.sds_utils import parse_sds_filename

CATEGORIES = ("miniseed", "stationxml", "assembled", "emtf")


@dataclass
class Collected:
    """Files selected for upload as (local path, remote key) pairs, and what was skipped."""
    items: list[tuple[Path, str]] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)


@dataclass
class Validated:
    """Result of client-side validation."""
    good: list[tuple[Path, str]] = field(default_factory=list)
    bad: list[tuple[Path, str, str]] = field(default_factory=list)   # (path, key, error)
    nbytes: int = 0


def _check_prefix(prefix: str) -> str:
    if not prefix.endswith("/"):
        raise ValueError("prefix must end with '/'")
    return prefix


def parse_years(text: Optional[str]) -> Optional[tuple[int, int]]:
    """'2016-2023' -> (2016, 2023); '2021' -> (2021, 2021); None -> None."""
    if not text:
        return None
    first, _, last = str(text).partition("-")
    lo, hi = int(first), int(last or first)
    if hi < lo:
        raise ValueError(f"bad year range {text!r}")
    return lo, hi


def collect_sds(
    sds_root: str | Path,
    prefix: str,
    *,
    networks: Optional[Iterable[str]] = None,
    stations: Optional[Iterable[str]] = None,
    years: Optional[tuple[int, int]] = None,
) -> Collected:
    """Select the canonical SDS day files under ``sds_root`` and map them to remote keys.

    A file is kept only if its name is ``NET.STA.LOC.CHAN.D.YEAR.DOY`` and it sits at
    ``YEAR/NET/STA/CHAN.D/`` matching its name, so a misfiled day never reaches a key
    that disagrees with its contents. Everything else is counted in ``skipped``.
    """
    root = Path(sds_root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    prefix = _check_prefix(prefix)
    nets = {n.upper() for n in networks} if networks else None
    stas = {s.upper() for s in stations} if stations else None
    out = Collected()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            out.skipped["hidden file"] += 1
            continue
        parsed = parse_sds_filename(path.name, normalize_empty_loc=False)
        if parsed is None or parsed[4].upper() != "D":
            out.skipped["not an SDS day-file name"] += 1
            continue
        net, sta, _loc, cha, typ, year, _doy = parsed
        if rel.parts[:-1] != (year, net, sta, f"{cha}.{typ}"):
            out.skipped["not at YEAR/NET/STA/CHAN.D/"] += 1
            continue
        if nets and net.upper() not in nets:
            out.skipped["other network"] += 1
            continue
        if stas and sta.upper() not in stas:
            out.skipped["other station"] += 1
            continue
        if years and not years[0] <= int(year) <= years[1]:
            out.skipped["outside years"] += 1
            continue
        out.items.append((path, prefix + rel.as_posix()))
    return out


def collect_files(paths: Sequence[str | Path], prefix: str) -> Collected:
    """Map individual files to ``<prefix><file name>``; duplicate names are refused."""
    prefix = _check_prefix(prefix)
    out = Collected()
    seen: dict[str, Path] = {}
    for p in map(Path, paths):
        if not p.is_file():
            out.skipped["not a file"] += 1
            continue
        key = prefix + p.name
        if key in seen:
            raise ValueError(f"{p} and {seen[key]} would both upload to {key}")
        seen[key] = p
        out.items.append((p, key))
    return out


def validate(items: Iterable[tuple[Path, str]], category: str) -> Validated:
    """Run EarthScope's own client-side validation (earthscope_sdk) on each file."""
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES}")
    try:
        from earthscope_sdk.client.dropoff.files import validate_one
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError('Install the EarthScope SDK: pip install "earthscope-sdk[dropoff]"') from exc
    out = Validated()
    for path, key in items:
        result = validate_one((path, key), category)
        if result.ok:
            out.good.append((path, key))
            out.nbytes += path.stat().st_size
        else:
            out.bad.append((path, key, str(result.error)))
    return out


async def upload(
    items: Sequence[tuple[Path, str]],
    category: str,
    *,
    summary_prefix: Optional[str] = None,
    client=None,
    report_every: int = 100,
):
    """Upload (path, key) pairs with resumable multipart transfers; return the SDK results.

    Re-running after an interruption resumes: parts already sent are not resent.
    Status after upload (RECEIVED ... ACCEPTED/FAILED) is printed for ``summary_prefix``.
    """
    if client is None:
        from earthscope_sdk import AsyncEarthScopeClient
        client = AsyncEarthScopeClient()
    done = 0

    def progress(status):
        nonlocal done
        if status.complete:
            done += 1
            if done % report_every == 0 or done == len(items):
                print(f"  uploaded {done}/{len(items)}", flush=True)

    results = await client.dropoff.put_objects(
        objects=[(str(p), k) for p, k in items], category=category, progress_cb=progress)
    if summary_prefix:
        summary = await client.dropoff.get_summary(category=category, prefix=summary_prefix)
        for item in summary.status_counts:
            print(f"  {item.status}: {item.count}")
    return results


def _report(col: Collected, val: Validated) -> None:
    for why, n in sorted(col.skipped.items()):
        print(f"skipped {n} file(s): {why}")
    print(f"{len(val.good)} file(s) pass client-side validation ({val.nbytes / 1e9:.3f} GB); "
          f"{len(val.bad)} fail")
    for path, _key, err in val.bad[:20]:
        print(f"  FAIL {path}: {err}")
    if len(val.bad) > 20:
        print(f"  ... and {len(val.bad) - 20} more")
    if val.good:
        print(f"first key: {val.good[0][1]}\nlast key:  {val.good[-1][1]}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="flovopy-dropoff", description=__doc__.split("\n\n")[0],
        epilog="Dry run unless --upload is given.")
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("sds", help="upload canonical SDS day files (category miniseed)")
    s.add_argument("sds_root", type=Path)
    s.add_argument("--net", action="append", help="network code to include (repeatable)")
    s.add_argument("--sta", action="append", help="station code to include (repeatable)")
    s.add_argument("--years", help="year or range, e.g. 2016-2023")
    f = sub.add_parser("files", help="upload individual files")
    f.add_argument("paths", nargs="+", type=Path)
    f.add_argument("--category", default="assembled", choices=CATEGORIES)
    for p in (s, f):
        p.add_argument("--prefix", required=True, help="remote prefix in your dropoff area; ends with '/'")
        p.add_argument("--upload", action="store_true", help="send the files (default: dry run)")
    a = ap.parse_args(argv)

    try:
        if a.mode == "sds":
            category = "miniseed"
            col = collect_sds(a.sds_root, a.prefix, networks=a.net, stations=a.sta,
                              years=parse_years(a.years))
        else:
            category = a.category
            col = collect_files(a.paths, a.prefix)
    except (ValueError, NotADirectoryError) as exc:
        ap.error(str(exc))
    val = validate(col.items, category)
    _report(col, val)
    if not a.upload:
        print("dry run: nothing uploaded (add --upload to send)")
        return 1 if val.bad else 0
    if val.bad:
        print("not uploading: fix or exclude the failing files first")
        return 1
    if not val.good:
        print("nothing to upload")
        return 1
    asyncio.run(upload(val.good, category, summary_prefix=a.prefix))
    print("Processing continues on EarthScope's side; check later with "
          f"`es dropoff get-summary --category {category} --prefix {a.prefix}`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
