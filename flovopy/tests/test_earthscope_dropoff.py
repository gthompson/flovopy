"""Tests for flovopy.sds.earthscope_dropoff (no network access; nothing is uploaded)."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from obspy import Trace, UTCDateTime

from flovopy.sds import earthscope_dropoff as dz


def _write_day(root: Path, net, sta, loc, cha, year, doy, real=False) -> Path:
    d = root / f"{year}" / net / sta / f"{cha}.D"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{net}.{sta}.{loc}.{cha}.D.{year}.{doy:03d}"
    if real:
        tr = Trace(np.arange(200, dtype=np.int32))
        tr.stats.update(dict(network=net, station=sta, location=loc, channel=cha,
                             sampling_rate=100.0, starttime=UTCDateTime(year=year, julday=doy)))
        tr.write(str(p), format="MSEED")
    else:
        p.write_bytes(b"x")
    return p


@pytest.fixture
def sds(tmp_path):
    root = tmp_path / "SDS"
    _write_day(root, "1R", "BCHH", "", "HHZ", 2016, 300)
    _write_day(root, "1R", "BCHH", "00", "HHZ", 2023, 1)
    _write_day(root, "1R", "TANK", "", "HDF", 2024, 10)
    _write_day(root, "AM", "R1234", "00", "EHZ", 2021, 5)
    (root / "README.txt").write_text("notes")
    # misfiled: 2017 file inside the 2016 tree
    misfiled = root / "2016" / "1R" / "BCHH" / "HHZ.D" / "1R.BCHH..HHZ.D.2017.001"
    misfiled.write_bytes(b"x")
    hidden = root / "2016" / "1R" / "BCHH" / "HHZ.D" / ".1R.BCHH..HHZ.D.2016.301"
    hidden.write_bytes(b"x")
    return root


def test_collect_sds_filters_and_keys(sds):
    col = dz.collect_sds(sds, "ksc/1R_2016-2023/", networks=["1r"], years=(2016, 2023))
    keys = [k for _, k in col.items]
    assert keys == [
        "ksc/1R_2016-2023/2016/1R/BCHH/HHZ.D/1R.BCHH..HHZ.D.2016.300",
        "ksc/1R_2016-2023/2023/1R/BCHH/HHZ.D/1R.BCHH.00.HHZ.D.2023.001",
    ]
    assert col.skipped["outside years"] == 1          # TANK 2024
    assert col.skipped["other network"] == 1          # AM
    assert col.skipped["not an SDS day-file name"] == 1
    assert col.skipped["not at YEAR/NET/STA/CHAN.D/"] == 1
    assert col.skipped["hidden file"] == 1


def test_collect_sds_station_filter_and_no_filters(sds):
    col = dz.collect_sds(sds, "p/", stations=["TANK"])
    assert [k for _, k in col.items] == ["p/2024/1R/TANK/HDF.D/1R.TANK..HDF.D.2024.010"]
    assert len(dz.collect_sds(sds, "p/").items) == 4


def test_prefix_and_years_rules(sds, tmp_path):
    with pytest.raises(ValueError):
        dz.collect_sds(sds, "no-trailing-slash")
    with pytest.raises(NotADirectoryError):
        dz.collect_sds(tmp_path / "missing", "p/")
    assert dz.parse_years("2016-2023") == (2016, 2023)
    assert dz.parse_years("2021") == (2021, 2021)
    assert dz.parse_years(None) is None
    with pytest.raises(ValueError):
        dz.parse_years("2023-2016")


def test_collect_files_refuses_key_collisions(tmp_path):
    a = tmp_path / "a" / "README.md"; a.parent.mkdir(); a.write_text("a")
    b = tmp_path / "b" / "README.md"; b.parent.mkdir(); b.write_text("b")
    col = dz.collect_files([a, tmp_path / "nope.zip"], "25-028/")
    assert col.items == [(a, "25-028/README.md")] and col.skipped["not a file"] == 1
    with pytest.raises(ValueError):
        dz.collect_files([a, b], "25-028/")


def test_upload_passes_pairs_and_reports(tmp_path):
    calls = {}

    class FakeDropoff:
        async def put_objects(self, objects, category, progress_cb):
            calls["objects"], calls["category"] = objects, category
            for _, key in objects:
                progress_cb(SimpleNamespace(key=key, complete=True))
            return [SimpleNamespace(key=k) for _, k in objects]

        async def get_summary(self, *, category=None, prefix=None):   # keyword-only, as in earthscope-sdk 1.11
            calls["summary_category"], calls["prefix"] = category, prefix
            return SimpleNamespace(status_counts=[SimpleNamespace(status="RECEIVED", count=2)])

    items = [(tmp_path / "f1", "p/f1"), (tmp_path / "f2", "p/f2")]
    out = asyncio.run(dz.upload(items, "miniseed", summary_prefix="p/",
                                client=SimpleNamespace(dropoff=FakeDropoff())))
    assert [r.key for r in out] == ["p/f1", "p/f2"]
    assert calls["objects"] == [(str(tmp_path / "f1"), "p/f1"), (str(tmp_path / "f2"), "p/f2")]
    assert calls["category"] == "miniseed" and calls["prefix"] == "p/"
    assert calls["summary_category"] == "miniseed"      # the SDK raises "No category provided" without it


def test_validation_with_sdk(tmp_path, capsys):
    pytest.importorskip("earthscope_sdk")
    root = tmp_path / "SDS"
    good = _write_day(root, "1R", "BCHH", "", "HHZ", 2016, 300, real=True)
    _write_day(root, "1R", "BCHH", "", "HHN", 2016, 300)       # one byte: not miniSEED
    col = dz.collect_sds(root, "p/")
    val = dz.validate(col.items, "miniseed")
    assert [p for p, _ in val.good] == [good]
    assert len(val.bad) == 1 and "HHN" in str(val.bad[0][0])
    with pytest.raises(ValueError):
        dz.validate(col.items, "bogus")
    # dry run through the CLI: reports, uploads nothing, exits 1 because of the failure
    assert dz.main(["sds", str(root), "--prefix", "p/"]) == 1
    text = capsys.readouterr().out
    assert "1 file(s) pass" in text and "dry run" in text
    assert dz.main(["sds", str(root), "--prefix", "p/", "--sta", "NONE"]) == 0
