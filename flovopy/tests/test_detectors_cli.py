"""flovopy-features and flovopy-flags on a tiny SDS archive; lightning pickup stack."""
import numpy as np
import pandas as pd
from obspy import Trace, UTCDateTime

from flovopy.qc import cli
from flovopy.detectors import lightning

FS = 20.0


def _write_sds(root, net, sta, loc, cha, day, x):
    t = UTCDateTime(day)
    d = root / str(t.year) / net / sta / f"{cha}.D"
    d.mkdir(parents=True, exist_ok=True)
    tr = Trace(x.astype(np.int32), header=dict(network=net, station=sta, location=loc, channel=cha,
                                               sampling_rate=FS, starttime=t))
    tr.write(str(d / f"{net}.{sta}.{loc}.{cha}.D.{t.year}.{t.julday:03d}"), format="MSEED", encoding="STEIM2")


def test_features_then_flags(tmp_path, capsys):
    sds, feat, out = tmp_path / "sds", tmp_path / "feat", tmp_path / "flags"
    rng = np.random.default_rng(0)
    n = int(86400 * FS)
    for day in ("2020-01-01", "2020-01-02"):
        _write_sds(sds, "XX", "A", "00", "HHZ", day, rng.normal(0, 200, n))
        dead = rng.integers(-1, 2, n)                        # digitizer floor: +-1 count
        _write_sds(sds, "XX", "B", "00", "HHZ", day, dead)
    assert len(cli.sds_files(sds, "2020-01-01", "2020-01-03")) == 4
    assert len(cli.sds_files(sds, "2020-01-02", "2020-01-03", sta="A")) == 1
    assert cli.features_main(["--sds", str(sds), "--out", str(feat), "--start", "2020-01-01",
                              "--end", "2020-01-03", "--workers", "2"]) == 0
    assert sorted(p.name for p in (feat / "XX.A.00.HHZ").glob("*.npz")) == ["2020.001.npz", "2020.002.npz"]
    # second run skips existing files
    cli.features_main(["--sds", str(sds), "--out", str(feat), "--start", "2020-01-01", "--end", "2020-01-03"])
    assert "skip" in (feat / "features.log").read_text()
    cfg = tmp_path / "cfg.json"
    cfg.write_text('{"qc.dead": {"thresholds": {"std": 5, "lp": null, "mid": null, "hp": null}}}')
    assert cli.flags_main(["--features", str(feat), "--out", str(out), "--start", "2020-01-01",
                           "--end", "2020-01-03", "--qc", "dead,railed", "--detectors", "", "--config", str(cfg)]) == 0
    F = pd.read_csv(out / "flags_20200101_20200103.csv", parse_dates=["start", "end"])
    dead = F[F.flag == "dead"]
    assert set(dead.seed_id) == {"XX.B.00.HHZ"}
    assert (dead.end - dead.start).sum() == pd.Timedelta("2D")
    D = pd.read_csv(out / "daily_20200101_20200103.csv")
    assert D[(D.flag == "dead")].minutes.sum() == 2 * 1440


def test_pickup_stack_sees_jumps_at_onsets():
    rng = np.random.default_rng(1)
    fs = 100.0
    x = rng.normal(0, 1, int(3600 * fs))
    onsets = [UTCDateTime("2020-06-01T12:00:00") + s for s in range(100, 3400, 150)]
    for t in onsets:
        i = int((t - UTCDateTime("2020-06-01T12:00:00")) * fs)
        x[i:i + 3] += 80.0                                   # electrical pickup at the flash onset
    tr = Trace(x, header=dict(sampling_rate=fs, starttime=UTCDateTime("2020-06-01T12:00:00")))
    r = lightning.pickup_stack(tr, onsets)
    assert r["n"] == len(onsets) and r["median_ratio"] > 20 and r["frac_20x"] > 0.9 and r["control_median"] < 5
