"""Centaur D?? -> SEED C??/H?? band codes at ingest (flovopy.ingest.seedcodes)."""
from pathlib import Path

import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime, read

from flovopy.ingest.seedcodes import rename_centaur_sds, rename_stream, seed_channel, split_records

T0 = UTCDateTime(2026, 4, 4, 23, 0)


def _tr(cha, sr, start, n=5000, loc="00", seed=0):
    rng = np.random.default_rng(seed)
    return Trace(rng.integers(-2**20, 2**20, n).astype(np.int32),
                 header=dict(network="1R", station="B20", location=loc, channel=cha,
                             sampling_rate=sr, starttime=start))


def test_seed_channel():
    assert seed_channel("DD1", 500) == "CD1"
    assert seed_channel("DHZ", 250) == "CHZ"
    assert seed_channel("DDF", 100) == "HDF"
    assert seed_channel("DH1", 200) == "HH1"
    assert seed_channel("DPZ", 500) == "DPZ"       # geophone: D is right
    assert seed_channel("LHZ", 1) == "LHZ"
    assert seed_channel("HDF", 100) == "HDF"
    assert seed_channel("DD1", 1000) == "DD1"      # outside the C band range: left alone


def test_rename_stream():
    st = rename_stream(Stream([_tr("DH1", 500, T0), _tr("DD2", 100, T0), _tr("LH1", 1, T0, n=10)]))
    assert [t.stats.channel for t in st] == ["CH1", "HD2", "LH1"]


def _write_sds_file(root, st, cha="DD1"):
    p = Path(root) / "2026" / "1R" / "B20" / f"{cha}.D" / f"1R.B20.00.{cha}.D.2026.094"
    p.parent.mkdir(parents=True, exist_ok=True)
    st.write(str(p), format="MSEED", reclen=512, encoding="STEIM2")
    return p


def test_rename_centaur_sds_splits_by_rate_and_is_lossless(tmp_path):
    a = _tr("DD1", 500, T0, n=20000, seed=1)
    b = _tr("DD1", 100, a.stats.endtime + 60, n=5000, seed=2)
    src = tmp_path / "src"
    _write_sds_file(src, Stream([a, b]))
    lh = Stream([_tr("LH1", 1, T0, n=100, seed=3)])
    lhp = src / "2026" / "1R" / "B20" / "LH1.D" / "1R.B20.00.LH1.D.2026.094"
    lhp.parent.mkdir(parents=True)
    lh.write(str(lhp), format="MSEED", reclen=512, encoding="STEIM2")
    s = rename_centaur_sds(src, tmp_path / "dst", verbose=False)
    assert s["renamed_files"] == 1 and s["split_files"] == 1 and s["copied_files"] == 1
    c = read(str(tmp_path / "dst/2026/1R/B20/CD1.D/1R.B20.00.CD1.D.2026.094"))
    h = read(str(tmp_path / "dst/2026/1R/B20/HD1.D/1R.B20.00.HD1.D.2026.094"))
    assert c[0].id == "1R.B20.00.CD1" and c[0].stats.sampling_rate == 500
    assert h[0].id == "1R.B20.00.HD1" and h[0].stats.sampling_rate == 100
    np.testing.assert_array_equal(np.concatenate([t.data for t in c]), a.data)
    np.testing.assert_array_equal(np.concatenate([t.data for t in h]), b.data)
    assert (tmp_path / "dst/2026/1R/B20/LH1.D/1R.B20.00.LH1.D.2026.094").read_bytes() == lhp.read_bytes()


def test_unparsable_file_is_copied_unchanged(tmp_path):
    p = tmp_path / "src" / "2026" / "1R" / "B29" / "DHZ.D" / "1R.B29.00.DHZ.D.2026.091"
    p.parent.mkdir(parents=True)
    p.write_bytes(bytes(4096))                      # zero-filled day file
    s = rename_centaur_sds(tmp_path / "src", tmp_path / "dst", verbose=False)
    assert len(s["unparsable"]) == 1
    assert (tmp_path / "dst/2026/1R/B29/DHZ.D/1R.B29.00.DHZ.D.2026.091").read_bytes() == bytes(4096)
    with pytest.raises(ValueError):
        split_records(bytes(4096))


def test_stage_miniseed_centaur_renames(tmp_path):
    from flovopy.ingest.epic import stage_miniseed
    raw = tmp_path / "raw"
    raw.mkdir()
    Stream([_tr("DHZ", 500, T0, n=10000)]).write(str(raw / "x.mseed"), format="MSEED")
    (tmp_path / "stage").mkdir()
    (tmp_path / "stage2").mkdir()
    stage_miniseed(raw, tmp_path / "stage", instrument="centaur", dry_run=False, verbose=False)
    files = sorted((tmp_path / "stage").rglob("1R.B20.*"))
    assert files and all(".CHZ.D." in f.name for f in files)
    stage_miniseed(raw, tmp_path / "stage2", instrument="centaur", dry_run=False, verbose=False,
                   seed_band_codes=False)
    assert all(".DHZ.D." in f.name for f in (tmp_path / "stage2").rglob("1R.B20.*"))


def test_ingest_centaur_merges_seed_codes(tmp_path):
    import yaml
    from flovopy.ingest.service import ingest_centaur, new_service_run
    proj = tmp_path / "project.yaml"
    proj.write_text(yaml.safe_dump({"project_root": str(tmp_path / "proj"), "paths": {"master_sds": "SDS"}}))
    new_service_run(proj, "2026-04-05")
    src = tmp_path / "proj" / "20260405_service" / "00_download" / "Centaur"
    a = _tr("DHZ", 500, UTCDateTime(2026, 4, 4, 1), n=20000, seed=4)
    b = _tr("DHZ", 100, UTCDateTime(2026, 4, 4, 2), n=5000, seed=5)
    p = src / "2026" / "1R" / "B20" / "DHZ.D" / "1R.B20.00.DHZ.D.2026.094"
    p.parent.mkdir(parents=True)
    Stream([a, b]).write(str(p), format="MSEED", reclen=512, encoding="STEIM2")
    res = ingest_centaur(proj, "20260405_service", progress_every=0)
    master = tmp_path / "proj" / "SDS"
    names = sorted(f.name for f in master.rglob("1R.B20.*"))
    assert names == ["1R.B20.00.CHZ.D.2026.094", "1R.B20.00.HHZ.D.2026.094"], names
    assert res["seed_band_codes"]["renamed_channels"] == {"DHZ->CHZ": 1, "DHZ->HHZ": 1}
    np.testing.assert_array_equal(read(str(next(master.rglob("*.CHZ.D.*"))))[0].data, a.data)
