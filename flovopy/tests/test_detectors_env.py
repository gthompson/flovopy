"""flovopy.detectors (rain, wind, machinery, thunder) on synthetic feature stores and synthetic waveforms."""
import numpy as np
import pandas as pd
import pytest
from obspy import Trace, UTCDateTime

from flovopy.features.synthetic import synthetic_store
from flovopy.detectors import machinery, rain, thunder, wind

H = 3600.0
DAYS = pd.date_range("2020-06-01", periods=4)


def _rain_level(sid, d, f, t):
    """Quiet everywhere except a 2-h shower on day 3 (12-14 UTC) that lifts the bands above 25 Hz by 1.5 dex."""
    wet = (d == DAYS[2]) & (t >= 12 * H) & (t < 14 * H) & (f > 25)
    return 1.0 + np.where(wet, 1.5, 0.0)


@pytest.fixture(scope="module")
def rain_store(tmp_path_factory):
    return synthetic_store(tmp_path_factory.mktemp("rain"), ["XX.A.10.HDF", "XX.B.10.HDF", "XX.A.00.HHZ"], DAYS,
                           fs=250.0, level=_rain_level)


def test_rain_channel_and_network_flags(rain_store):
    f = rain.detect(rain_store, DAYS[1], DAYS[3])
    assert set(f.seed_id) == {"XX.A.10.HDF", "XX.B.10.HDF", "XX.*.*.*"}       # default channels: ?D?
    for _, r in f.iterrows():
        assert abs(r.start - (DAYS[2] + pd.Timedelta("12h"))) <= pd.Timedelta("5min")
        assert abs(r.end - (DAYS[2] + pd.Timedelta("14h"))) <= pd.Timedelta("5min")


def test_rain_calibration_against_gauge(rain_store):
    Z = rain.zscores(rain_store, DAYS[1], DAYS[3])
    rate = pd.Series(0.0, index=Z.index)
    rate[DAYS[2] + pd.Timedelta("12h"):DAYS[2] + pd.Timedelta("13h59min")] = 10.0
    c = rain.calibrate(Z["XX.A.10.HDF"], rate)
    assert c["auc"] > 0.9 and c["hit"] > 0.85 and c["false_alarm"] <= 0.01   # gauge wet = max over +-5 min


def test_rain_band_moves_down_for_low_rates():
    assert rain.band_for(250.0) == (80.0, 112.0)
    lo, hi = rain.band_for(100.0)
    assert hi == pytest.approx(45.0) and lo == pytest.approx(30.0)


def test_wind_index_flags_and_calibration(tmp_path):
    days = pd.date_range("2020-06-01", periods=6)
    gust = lambda d, t: ((d == days[4]) | (d == days[5])) & (t >= 15 * H) & (t < 21 * H)          # noqa: E731
    store = synthetic_store(tmp_path, ["XX.A.10.HDF", "XX.B.10.HDF"], days, fs=250.0,
                            level=lambda sid, d, f, t: 1.0 + np.where(gust(d, t) & (f < 2), 1.0, 0.0))
    f = wind.detect(store, days[3], days[-1] + pd.Timedelta("1D"))
    assert list(f.seed_id.unique()) == ["XX.*.*.*"]
    assert f.start.min() == days[4] + pd.Timedelta("15h") and f.end.max() == days[5] + pd.Timedelta("21h")
    assert len(f) == 2
    D = wind.index(store, days[3], days[-1] + pd.Timedelta("1D"))
    kt = 10 + 10 * D["index"]                                                   # a perfect linear anemometer
    c = wind.calibrate(D["index"], kt, windy=15, calm=12)
    assert c["kt_slope"] == pytest.approx(10, rel=0.01) and c["auc"] == pytest.approx(1.0)


def test_machinery_daytime_bursts_relative_to_reference(tmp_path):
    days = pd.date_range("2020-06-01", periods=9)
    work = lambda d, t: (d.dayofweek < 5) & (t >= 12 * H) & (t < 16 * H)        # noqa: E731
    def level(sid, d, f, t):
        loud = work(d, t) & (10 <= f) & (f <= 30)
        boost = 1.5 if sid == "XX.LOW.00.HHZ" else (1.5 if sid == "XX.BOTH.00.HHZ" else 0.0)
        return 1.0 + 0.3 * np.sin(2 * np.pi * t / 86400) + np.where(loud, boost, 0.0)
    ids = ["XX.LOW.00.HHZ", "XX.TOP.00.HHZ", "XX.BOTH.00.HHZ"]
    store = synthetic_store(tmp_path, ids, days, fs=250.0, level=level)
    ref = {"XX.LOW.00.HHZ": "XX.TOP.00.HHZ", "XX.BOTH.00.HHZ": "XX.LOW.00.HHZ"}
    f = machinery.detect(store, days[2], days[7], reference=ref)
    assert set(f.seed_id) == {"XX.LOW.00.HHZ"}                    # BOTH is as loud as its reference: not local
    weekdays = {d for d in days[2:7] if d.dayofweek < 5}
    assert {s.normalize() for s in f.start} == weekdays
    s = machinery.daily_summary(f, utc_offset_hours=-4)
    assert set(s.first_on) == {"08:00"} and (s.minutes == 240).all()


# ----------------------------------------------------------------------------------------- thunder
FS = 100.0


def _pressure(kind, seed=0, n=int(240 * FS), i0=int(120 * FS)):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1.0, n)
    t = np.arange(n - i0) / FS
    if kind == "thunder":            # crack + 8-s rumble with several pulses and a coda
        env = np.exp(-t / 4.0) * (1 + 0.8 * np.sin(2 * np.pi * 0.6 * t) ** 2)
        x[i0:] += 60 * env * rng.normal(0, 1, n - i0)
    elif kind == "boom":             # N-wave, no coda
        T = thunder.NWAVE_T
        k = int(T * FS)
        x[i0:i0 + k] += 200 * (1 - 2 * np.arange(k) / k)
    return x


def _trace(x, sta="A"):
    return Trace(x.astype(np.float32), header=dict(network="XX", station=sta, location="10", channel="HDF",
                                                   sampling_rate=FS, starttime=UTCDateTime("2020-06-01T12:00:00")))


def test_thunder_features_separate_rumble_from_boom():
    rows = []
    for kind in ("thunder", "boom"):
        x = _pressure(kind)
        r = thunder.bandpass(x, FS, 1, 40)
        f = thunder.event_features(r, FS, int(120 * FS))
        rows.append(dict(kind=kind, **f))
    d = pd.DataFrame(rows).set_index("kind")
    assert d.loc["thunder", "dur_s"] >= 3 and d.loc["thunder", "coda"] >= 0.2
    assert d.loc["boom", "nwave_cc"] >= 0.8 and d.loc["boom", "coda"] < 0.2
    tl = thunder.thunder_like(d)
    assert tl["thunder"] and not tl["boom"]


def test_thunder_process_window_pair_and_episode():
    rng = np.random.default_rng(3)
    n = int(3600 * FS)
    common = np.zeros(n)
    for k, t0 in enumerate([600, 1200, 1700, 2600]):          # four rumbles in 33 min: one episode
        i0 = int(t0 * FS)
        t = np.arange(int(30 * FS)) / FS
        common[i0:i0 + t.size] += 60 * np.exp(-t / 4.0) * rng.normal(0, 1, t.size)
    a = _trace(common + rng.normal(0, 1, n), "A")
    b = _trace(common + rng.normal(0, 1, n), "B")
    t1 = a.stats.starttime + 60
    trig = thunder.process_window(a, t1, t1 + 3300, conf=b, sensitivity=100.0, fs=FS, pad=60)
    assert len(trig) >= 4 and (trig.pair_cc > 0.8).sum() >= 4
    d, E = thunder.classify(trig)
    assert len(E) == 1 and E.n.iloc[0] >= 4
    # an incoherent second sensor fails the pair test
    c = _trace(rng.normal(0, 30, n), "C")
    trig2 = thunder.process_window(a, t1, t1 + 3300, conf=c, sensitivity=100.0, fs=FS, pad=60)
    assert not thunder.thunder_like(trig2).any()


def test_thunder_screen_on_features(tmp_path):
    hit = lambda d, t: (d == DAYS[1]) & (t >= 18 * H) & (t < 18 * H + 600) & (t % 120 == 0)   # noqa: E731
    store = synthetic_store(tmp_path, ["XX.A.10.HDF"], DAYS[:2], fs=100.0, std=10.0,
                            peak=lambda sid, d, t: np.where(hit(d, t), 500.0, 30.0))
    f = thunder.screen(store, DAYS[0], DAYS[2])
    assert list(f.start) == [DAYS[1] + pd.Timedelta("18h")] and f.score.iloc[0] == 5


def test_thunder_episodes_any_time_unit():
    """Episodes use seconds whatever the datetime64 unit (pandas 3 defaults to us)."""
    from flovopy.detectors.thunder import episodes
    for unit in ("ns", "us", "ms", "s"):
        t = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:01", "2020-01-01 00:02",
                            "2020-01-03 00:00", "2020-01-03 00:01", "2020-01-03 00:02"]).as_unit(unit)
        d = episodes(pd.DataFrame(dict(time=t, TL=True)), n=3, win=600)
        assert d.episode.tolist() == [0, 0, 0, 1, 1, 1], unit
