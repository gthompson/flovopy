"""flovopy.qc on synthetic raw counts and synthetic feature stores."""
import numpy as np
import pandas as pd
import pytest

from flovopy.features.synthetic import synthetic_store
from flovopy.qc import calibration, dead, known, noisy, railed, spikes, steps

DAYS = pd.date_range("2020-01-01", periods=3)
H = 3600.0


def _noise(n, seed=0, scale=100.0):
    return np.random.default_rng(seed).normal(0, scale, n).astype(np.int32)


# ------------------------------------------------------------------ raw-sample functions (from ksclib.qc tests)
def test_isolated_spike_found_but_loud_arrival_not():
    x = _noise(80000)
    x[45000] = 2_000_000
    sp = spikes.find_spikes(x)
    assert (45000, 45001) in sp and spikes.spike_controls_amplitude(x, sp)
    y = _noise(80000, seed=1).astype(float)
    t = np.arange(3000) / 100.0
    y[40500:43500] += 5e5 * np.sin(2 * np.pi * 8 * t) * np.exp(-t / 3)
    assert not spikes.spike_controls_amplitude(y, spikes.find_spikes(y))


def test_longest_constant_run_and_find_steps():
    x = _noise(80000) + 300_000
    x[41000:44000] = 0
    assert steps.longest_constant_run(x) == (3000, 0.0)
    y = _noise(60000, scale=10).astype(float)
    y[30000:] += 5000                                       # persistent DC step
    s = steps.find_steps(y, fs=100.0)
    assert len(s) == 1 and abs(s[0]["sample"] - 30000) <= 100 and s[0]["step"] == pytest.approx(5000, rel=0.05)
    assert steps.find_steps(_noise(60000, scale=10), fs=100.0) == []


# ------------------------------------------------------------------ feature-based tests
def test_dead_floor_and_flat(tmp_path):
    # live (level 2 = 100 counts per band) until 12:00 on day 2, then the digitizer floor (-0.5 = 0.3 count per log band)
    def level(sid, d, f, t):
        return np.where((d >= DAYS[1]) & (t >= 12 * H), -0.5, 2.0) if sid.endswith("A.00.HHZ") else np.full_like(t, 2.0)
    store = synthetic_store(tmp_path, ["XX.A.00.HHZ", "XX.B.00.HHZ"], DAYS, level=level,
                            flat=lambda sid, d, t: (sid.startswith("XX.B") & (d == DAYS[2]) & (t < H)))
    f = dead.detect(store, DAYS[0], DAYS[-1] + pd.Timedelta("1D"))
    d = f[f.flag == "dead"]
    assert set(d.seed_id) == {"XX.A.00.HHZ"}
    assert d.start.min() == DAYS[1] + pd.Timedelta("12h") and d.end.max() == DAYS[-1] + pd.Timedelta("1D")
    fl = f[f.flag == "flat"]
    assert list(fl.seed_id) == ["XX.B.00.HHZ"] and fl.start.iloc[0] == DAYS[2]
    assert dead.threshold_between(100.0, 1.0) == 10.0


def test_railed_and_clipped(tmp_path):
    fs_ = 2 ** 23
    store = synthetic_store(tmp_path, ["XX.A.00.HHZ"], DAYS[:1],
                            mean=lambda t: np.where(t >= 6 * H, 3.0e6, 1000.0),
                            absmax=lambda t: np.where((t >= 2 * H) & (t < 2 * H + 30), 0.99 * fs_, 1e4))
    f = railed.detect(store, DAYS[0], DAYS[0] + pd.Timedelta("1D"))
    r = f[f.flag == "railed"]
    assert len(r) == 1 and r.start.iloc[0] == DAYS[0] + pd.Timedelta("6h")
    c = f[f.flag == "clipped"]
    assert len(c) == 1 and c.start.iloc[0] == DAYS[0] + pd.Timedelta("2h")
    assert railed.full_scale_for("MV.X.00.HHZ", {"MV.*": 32768}) == 32768


def test_noisy_day_against_fixed_and_rolling_baseline(tmp_path):
    days = pd.date_range("2020-01-01", periods=12)
    store = synthetic_store(tmp_path, ["XX.A.00.HHZ"], days,
                            level=lambda sid, d, f, t: np.full_like(t, 3.5 if d == days[10] else 2.0))
    f = noisy.detect(store, days[8], days[-1] + pd.Timedelta("1D"))
    assert list(f.start) == [days[10]] and f.score.iloc[0] == pytest.approx(10 ** 1.5, rel=0.1)
    g = noisy.detect(store, days[8], days[-1] + pd.Timedelta("1D"), baseline=(days[0], days[5]))
    assert list(g.start) == [days[10]]


def test_spike_and_dropout_flags_from_features(tmp_path):
    store = synthetic_store(tmp_path, ["XX.A.00.HHZ"], DAYS[:1],
                            n_spikes=lambda t: np.where(t == 5 * H, 2, 0),
                            const_run=lambda t: np.where(t == 7 * H, 300, 1))
    s = spikes.detect(store, DAYS[0], DAYS[0] + pd.Timedelta("1D"))
    assert list(s.start) == [DAYS[0] + pd.Timedelta("5h")] and s.score.iloc[0] == 2
    d = steps.detect(store, DAYS[0], DAYS[0] + pd.Timedelta("1D"))
    dr = d[d.flag == "dropout"]
    assert list(dr.start) == [DAYS[0] + pd.Timedelta("7h")] and dr.score.iloc[0] == pytest.approx(3.0)


def test_dc_step_from_features(tmp_path):
    rng = np.random.default_rng(5)
    store = synthetic_store(tmp_path, ["XX.A.00.HHZ"], DAYS[:1], level=lambda f, t: np.full_like(t, 1.5),
                            mean=lambda t: np.where(t >= 10 * H, 5000.0, 0.0) + rng.normal(0, 5, t.size))
    f = steps.detect(store, DAYS[0], DAYS[0] + pd.Timedelta("1D"))
    s = f[f.flag == "dc_step"]
    assert len(s) == 1 and s.start.iloc[0] == DAYS[0] + pd.Timedelta("10h") and s.score.iloc[0] > 0


def test_gain_step_relative_to_network(tmp_path):
    days = pd.date_range("2020-01-01", periods=40)
    ids = [f"XX.S{i}.00.HHZ" for i in range(4)]
    rng = np.random.default_rng(2)
    common = {d: rng.normal(0, 0.2) for d in days}               # weather shared by all stations
    def level(sid, d, f, t):
        drop = -0.3 if (sid == "XX.S1.00.HHZ" and d >= days[25]) else 0.0
        return np.full_like(t, 1.5 + common[d] + drop)
    store = synthetic_store(tmp_path, ids, days, level=level)
    f = calibration.detect(store, days[10], days[-1] + pd.Timedelta("1D"))
    assert list(f.seed_id) == ["XX.S1.00.HHZ"]
    assert f.start.iloc[0] == days[25] and f.score.iloc[0] == pytest.approx(10 ** -0.3, rel=0.1)


def test_known_issue_table(tmp_path):
    p = tmp_path / "dq.csv"
    p.write_text("seed_id,starttime,endtime,severity,issue,found_by,date_found,evidence\n"
                 "MV.MTB3.00.HH?,2018-08-01,2019-12-01,suspect,noisy,availability.py,2026-12-24,100-700x\n")
    t = known.load(p)
    assert len(known.flags(t, "MV.MTB3.00.HHZ", "2018-09-01", "2018-09-02")) == 1
    assert len(known.flags(t, "MV.MTB1.00.HHZ", "2018-09-01", "2018-09-02")) == 0
    f = known.as_flags(t)
    assert f.flag.iloc[0] == "noisy" and f.start.iloc[0] == pd.Timestamp("2018-08-01")
