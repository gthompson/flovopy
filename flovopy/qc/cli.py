"""Command-line drivers: walk an SDS archive into a feature store, then run QC tests and detectors on it.

    flovopy-features --sds /hal/data/SDS_MVO --out /raid/data/.../features --start 2018-11-01 --end 2018-11-15 \\
                     --sta 'MTB?' --cha 'H[HD]?' --workers 8
    flovopy-flags --features /raid/data/.../features --out /raid/data/.../flags --start 2018-11-01 --end 2018-11-15 \\
                  --qc all --detectors all [--config params.yaml]

``flovopy-features`` reads each SDS day file once (``YYYY/NET/STA/CHA.D/NET.STA.LOC.CHA.D.YYYY.DOY``; the archive
is only read). It writes ``<out>/<id>/<YYYY>.<DOY>.npz`` and appends to ``<out>/features.log``. Existing files
are skipped, so a stopped run can be restarted.

``flovopy-flags`` processes the interval in chunks of ``--chunk-days`` days (each module reads the history it
needs from the store). It writes ``flags_<start>_<end>.csv`` (one row per flagged interval) and
``daily_<start>_<end>.csv`` (minutes flagged per day, channel and flag). ``--config`` is a YAML or JSON file of
parameters per module, e.g.::

    qc.dead: {thresholds: {"MV.MTB*": {std: null, lp: 6, mid: 6, hp: 8}}}
    qc.noisy: {baseline: ["2018-04-01", "2018-07-01"]}
    detectors.machinery: {channels: ["MV.MTB4.00.HHZ"], reference: {"MV.MTB4.00.HHZ": "MV.MTB1.00.HHZ"}}
"""
from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import glob
import importlib
import json
import os
import sys
import time

import pandas as pd

QC = ("dead", "railed", "noisy", "spikes", "steps", "calibration")
DETECTORS = ("rain", "wind", "machinery", "thunder", "transient")


def sds_files(root, start, end, net="*", sta="*", loc="*", cha="*"):
    """SDS day files of [start, end) matching the patterns, sorted."""
    a, b = pd.Timestamp(start).normalize(), pd.Timestamp(end)
    out = []
    for year in range(a.year, (b - pd.Timedelta("1ns")).year + 1):
        for path in glob.glob(os.path.join(root, str(year), net, sta, f"{cha}.D", f"*.{year}.*")):
            parts = os.path.basename(path).split(".")
            if len(parts) != 7 or not fnmatchcase(parts[2], loc):
                continue
            day = pd.Timestamp(f"{year}-01-01") + pd.Timedelta(days=int(parts[6]) - 1)
            if a <= day < b:
                out.append(path)
    return sorted(out)


def _feature_job(args):
    from flovopy.features.bandrms import process_file
    return process_file(*args)


FEATURES_DIR = "_features/bandrms"


def default_store(sds_root: str) -> str:
    """The permanent feature store of an SDS archive: <sds_root>/_features/bandrms. Underscore folders hold
    non-waveform material in these archives (_index, _provenance), and keeping features beside the data means
    they move, mirror and get archived with it. Use --out for a scratch store (e.g. under ~/work)."""
    return os.path.join(sds_root, FEATURES_DIR)


def features_main(argv=None):
    ap = argparse.ArgumentParser(prog="flovopy-features", description=__doc__.split("\n\n")[0])
    ap.add_argument("--sds", required=True, help="SDS root (only read)")
    ap.add_argument("--out", help=f"feature store root (default: <sds>/{FEATURES_DIR}, next to the data)")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True, help="exclusive")
    for k in ("net", "sta", "loc", "cha"):
        ap.add_argument(f"--{k}", default="*", help="shell pattern")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    a.out = a.out or default_store(a.sds)
    files = sds_files(a.sds, a.start, a.end, a.net, a.sta, a.loc, a.cha)
    print(f"{len(files)} day files", flush=True)
    os.makedirs(a.out, exist_ok=True)
    jobs = [(f, a.out, a.overwrite) for f in files]
    t0 = time.time()
    n = dict(ok=0, skip=0, empty=0, ERR=0)
    with open(os.path.join(a.out, "features.log"), "a") as log:
        if a.workers > 1:
            from multiprocessing import Pool
            with Pool(a.workers) as pool:
                it = pool.imap_unordered(_feature_job, jobs, chunksize=1)
                for i, (p, r) in enumerate(it):
                    _log(log, p, r, n, i, len(jobs), t0)
        else:
            for i, j in enumerate(jobs):
                _log(log, *_feature_job(j), n, i, len(jobs), t0)
    print(f"done: {n}", flush=True)
    return 0 if n["ERR"] == 0 else 1


def _log(log, p, r, n, i, total, t0):
    log.write(f"{pd.Timestamp.now():%Y-%m-%dT%H:%M:%S}\t{p}\t{r}\n")
    log.flush()
    n[r.split()[0]] = n.get(r.split()[0], 0) + 1
    if r.startswith("ERR") or i % 50 == 0 or i == total - 1:
        print(f"{i + 1}/{total} {time.time() - t0:.0f}s {os.path.basename(p)} {r}", flush=True)


def load_config(path) -> dict:
    if not path:
        return {}
    with open(path) as f:
        if path.endswith((".yml", ".yaml")):
            import yaml
            return yaml.safe_load(f) or {}
        return json.load(f)


def run_modules(store, start, end, qc=(), detectors=(), ids=None, config=None) -> pd.DataFrame:
    """All requested modules over [start, end); returns one flag table."""
    from flovopy.detectors.base import empty_flags
    config = config or {}
    out = []
    for pkg, names in (("qc", qc), ("detectors", detectors)):
        for name in names:
            mod = importlib.import_module(f"flovopy.{pkg}.{name}")
            params = dict(config.get(f"{pkg}.{name}", {}))
            sel = params.pop("seed_ids", ids)
            t = time.time()
            f = mod.detect(store, start, end, seed_ids=sel, **params)
            print(f"  {pkg}.{name}: {len(f)} flags ({time.time() - t:.0f}s)", flush=True)
            out.append(f)
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()


def _names(s, allowed):
    if not s:
        return ()
    if s == "all":
        return allowed
    names = tuple(x.strip() for x in s.split(",") if x.strip())
    bad = [x for x in names if x not in allowed]
    if bad:
        raise SystemExit(f"unknown: {bad}; choose from {allowed}")
    return names


def flags_main(argv=None):
    from flovopy.features.store import FeatureStore
    from flovopy.detectors.base import daily_summary
    ap = argparse.ArgumentParser(prog="flovopy-flags", description="QC tests and detectors on a feature store")
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True, help="exclusive")
    ap.add_argument("--qc", default="all", help=f"comma list from {QC}, 'all' or ''")
    ap.add_argument("--detectors", default="all", help=f"comma list from {DETECTORS}, 'all' or ''")
    ap.add_argument("--ids", nargs="*", help="seed-id patterns (default: each module's own channels)")
    ap.add_argument("--config", help="YAML/JSON parameters per module")
    ap.add_argument("--chunk-days", type=int, default=7)
    a = ap.parse_args(argv)
    store = FeatureStore(a.features)
    cfg = load_config(a.config)
    qc, det = _names(a.qc, QC), _names(a.detectors, DETECTORS)
    os.makedirs(a.out, exist_ok=True)
    t, end = pd.Timestamp(a.start).normalize(), pd.Timestamp(a.end)
    allf = []
    while t < end:
        t2 = min(t + pd.Timedelta(days=a.chunk_days), end)
        print(f"{t:%Y-%m-%d} .. {t2:%Y-%m-%d}", flush=True)
        allf.append(run_modules(store, t, t2, qc, det, a.ids, cfg))
        t = t2
    F = pd.concat(allf, ignore_index=True).sort_values(["start", "seed_id", "flag"])
    tag = f"{pd.Timestamp(a.start):%Y%m%d}_{end:%Y%m%d}"
    F.to_csv(os.path.join(a.out, f"flags_{tag}.csv"), index=False, float_format="%.4g")
    D = daily_summary(F)
    D.to_csv(os.path.join(a.out, f"daily_{tag}.csv"), index=False, float_format="%.1f", date_format="%Y-%m-%d")
    print(f"{len(F)} flags -> {a.out}/flags_{tag}.csv", flush=True)
    if len(D):
        print(D.pivot_table(index=["seed_id"], columns="flag", values="minutes", aggfunc="sum").round(0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(features_main())
