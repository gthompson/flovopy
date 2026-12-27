"""flovopy.detectors.transient on synthetic N-waves and synthetic emergent roar (no KSC data needed)."""
import numpy as np
import pandas as pd
from obspy import Stream, Trace, UTCDateTime

from flovopy.detectors import transient as tr_

T0 = UTCDateTime("2020-06-01T00:00:00")


def _nwave(fs, T=0.15, amp=200.0):
    t = np.arange(0, T, 1 / fs)
    return amp * (1 - 2 * t / T)


def _trace(sta="A", cha="HDF", fs=100.0, dur=1800.0, booms=(), roars=(), spikes=(), seed=0, start=T0):
    """White noise (std 1) with N-wave pairs at `booms` (s), 90-s roars at `roars` (30-s build-up, 40-s hold,
    20-s decay, amplitude 20) and single impulses at `spikes`."""
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    x = rng.standard_normal(n)
    for tb in booms:
        for lag in (0.0, 0.4):                                    # a double boom, like a booster landing
            i = int((tb + lag) * fs)
            w = _nwave(fs)
            x[i:i + len(w)] += w
    for t in roars:
        e = np.interp(np.arange(n) / fs - t, [0, 30, 70, 90], [0, 20, 20, 0], left=0, right=0)
        x += e * rng.standard_normal(n)
    for t in spikes:
        i = int(t * fs)
        w = _nwave(fs, amp=400.0)
        x[i:i + len(w)] += w
    return Trace(x.astype(np.float32), header=dict(network="XX", station=sta, location="10", channel=cha,
                                                   sampling_rate=fs, starttime=start))


def test_impulsive_finds_boom_not_roar():
    tr = _trace(booms=[600.0], roars=[1000.0])
    d = tr_.detect_trace(tr, T0, search=None, noise=None, params=tr_.IMPULSIVE)
    assert len(d) >= 1
    assert np.abs(d.onset_s - 600.0).min() < 0.2                   # onset at the leading shock
    assert not ((d.onset_s > 995) & (d.onset_s < 1095)).any()      # the roar is too long to be impulsive
    assert (d.dur_s <= 6).all() and (d.kind == "impulsive").all()


def test_emergent_finds_roar_not_boom():
    tr = _trace(booms=[600.0], roars=[1000.0])
    d = tr_.detect_trace(tr, T0, search=None, noise=None, params=tr_.EMERGENT)
    assert len(d) == 1
    r = d.iloc[0]
    assert 990 <= r.onset_s <= 1015 and r.dur_s >= 15 and r.lead_ratio < 1.5


def test_impulse_inside_roar_belongs_to_it():
    st = Stream([_trace(roars=[1000.0], spikes=[1040.0], booms=[600.0])])
    picks = tr_.detect_picks(st, T0, search=None, noise=None)
    im = picks[picks.kind == "impulsive"]
    assert im[np.abs(im.onset_s - 1040) < 1].in_emergent.all()
    assert not im[np.abs(im.onset_s - 600) < 1].in_emergent.any()
    a = tr_.associate(picks, "impulsive")
    assert abs(a["time_s"] - 600) < 0.2 and a["mode"] == "arrival"


def test_associate_origin_and_arrival():
    # a source at t = 100 s; stations at 1, 3.43 and 6.86 km hear it 2.9, 10 and 20 s later
    picks = pd.DataFrame(dict(
        seed_id=["XX.A.10.HDF", "XX.B.10.HDF", "XX.C.00.HHZ", "XX.C.10.HDF", "XX.D.10.HDF"],
        station=["A", "B", "C", "C", "D"], distance_km=[1.0, 3.43, 6.86, 6.86, 2.0],
        onset_s=[102.915, 110.0, 115.0, 120.0, 400.0], env_snr=[20, 10, 8, 6, 30.0], dur_s=[30.0] * 5,
        kind="emergent", pressure=[True, True, False, True, True]))
    a = tr_.associate(picks, "emergent")
    assert a["mode"] == "origin" and a["n_stations"] == 3 and abs(a["time_s"] - 100.0) < 0.1
    assert a["stations"] == "A,B,C"                    # C by its pressure channel, not the earlier seismic pick
    b = tr_.associate(picks.assign(kind="impulsive"), "impulsive", window_s=20)
    assert b["mode"] == "arrival" and b["n_stations"] == 3 and abs(b["time_s"] - 102.915) < 1e-6


def test_archive_scan(tmp_path):
    """SDS day files -> feature store -> candidate hours -> waveform picks -> one flag per event."""
    from flovopy.features.bandrms import process_file
    from flovopy.features.store import FeatureStore
    sds, store = tmp_path / "sds", tmp_path / "features"
    for k, (sta, lag) in enumerate([("A", 0.0), ("B", 3.0)]):
        trc = _trace(sta=sta, fs=50.0, dur=3 * 3600.0, booms=[4000.0 + lag], roars=[8000.0 + lag], seed=k)
        d = sds / "2020" / "XX" / sta / "HDF.D"
        d.mkdir(parents=True)
        f = d / f"XX.{sta}.10.HDF.D.2020.153"
        trc.write(str(f), format="MSEED")
        assert process_file(str(f), str(store), False)[1] == "ok"
    fs = FeatureStore(str(store))
    a, b = pd.Timestamp("2020-06-01"), pd.Timestamp("2020-06-02")
    cand = tr_.candidates(fs, a, b)
    assert {"impulsive_candidate", "emergent_candidate"} <= set(cand.flag)
    F = tr_.detect(fs, a, b, sds_root=str(sds))
    im, em = F[F.flag == "impulsive_transient"], F[F.flag == "emergent_transient"]
    t_boom, t_roar = a + pd.Timedelta("4000s"), a + pd.Timedelta("8000s")
    assert len(im) == 1 and abs((im.start.iloc[0] - t_boom).total_seconds()) < 1
    assert im.seed_id.iloc[0] == "XX.*.*.*" and "2 stations" in im.detail.iloc[0]
    assert len(em) == 1 and abs((em.start.iloc[0] - t_roar).total_seconds()) < 15
