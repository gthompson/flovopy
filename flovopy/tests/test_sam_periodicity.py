import numpy as np
import pandas as pd

from flovopy.processing import sam_periodicity as sp


def _banded(n_days=26, start_day=10, band_days=6, period_h=8.0, seed=0, nsta=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", periods=n_days * 144, freq="10min")
    t = np.arange(len(idx)) / 6.0  # hours
    base = 100 * np.exp(0.3 * rng.standard_normal(len(idx)).cumsum() / 30)
    on = (t > start_day * 24) & (t < (start_day + band_days) * 24)
    band = np.where(on, 1 + 2 * np.clip(np.sin(2 * np.pi * t / period_h), 0, None) ** 3, 1)
    return {s: pd.Series(base * band * np.exp(0.2 * rng.standard_normal(len(idx))), idx)
            for s in "ABCDE"[:nsta]}


def test_nan_acf_matches_direct():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(400)
    x[rng.random(400) < 0.2] = np.nan
    r = sp.nan_acf(x, 15, minn=5)
    for k in range(16):
        a, b = x[k:], x[:len(x) - k]
        ok = np.isfinite(a) & np.isfinite(b)
        assert abs(r[k] - np.corrcoef(a[ok], b[ok])[0, 1]) < 1e-10


def test_split_transients_short_runs_only():
    x = np.r_[np.full(50, 10.0), 50, 60, np.full(50, 10.0), np.full(10, 40.0), np.full(50, 10.0)]
    level, excess, ev = sp.split_transients(x)
    assert list(np.flatnonzero(ev)) == [50, 51]  # 2-min spike is an event, 10-min step is not
    assert np.allclose(level[50:52], 10.0) and excess[50] > 0


def test_stacked_scan_finds_period_and_episode():
    bands = {k: sp.cycle_band(v) for k, v in _banded().items()}
    sc = sp.stacked_scan(bands)
    dec = sp.stack_decision(sc)
    per = dec[dec.periodic]
    assert len(per) > 10
    assert abs(per.period_h.median() - 8.0) < 0.3
    ep = sp.detect_episodes(dec.rename(columns={"acf": "acf_med"}))
    assert len(ep) == 1
    assert pd.Timestamp("2000-01-09") < ep.start[0] < pd.Timestamp("2000-01-13")


def test_pick_cycles_counts_bands():
    bands = {k: sp.cycle_band(v) for k, v in _banded().items()}
    c, w = sp.weighted_composite(bands, "2000-01-11 06:00", "2000-01-16 18:00", 8.0)
    assert set(w) == {"A", "B", "C"}
    pk = sp.pick_cycles(c, 8.0)
    assert 14 <= len(pk) <= 18
    assert abs(pk.interval_h.median() - 8.0) < 0.5


def test_remove_clock_cycle_keeps_non_clock_period():
    idx = pd.date_range("2000-01-01", periods=40 * 144, freq="10min")
    t = np.arange(len(idx)) / 6.0
    rng = np.random.default_rng(2)
    diurnal = pd.Series(np.sin(2 * np.pi * t / 24) + 0.3 * rng.standard_normal(len(t)), idx)
    assert sp.remove_clock_cycle(diurnal).std() < 0.4  # diurnal removed, noise left
    both = pd.Series(np.sin(2 * np.pi * t / 24) + np.sin(2 * np.pi * t / 9.0) + 0.3 * rng.standard_normal(len(t)), idx)
    sc = sp.periodicity_scan(sp.remove_clock_cycle(both))
    assert abs(sc.period_h.median() - 9.0) < 0.3


def test_mask_flat_and_clock_locking():
    idx = pd.date_range("2000-01-01", periods=3 * 144, freq="10min")
    rng = np.random.default_rng(3)
    s = pd.Series(50 * np.exp(0.1 * rng.standard_normal(len(idx))), idx)
    s.iloc[144:288] = 2.0  # a dead day at the floor
    m = sp.mask_flat(s, floor=3)
    assert m.iloc[160:270].isna().all() and m.iloc[:100].notna().all()
    locked = pd.date_range("2000-01-01 14:00", periods=6, freq="24h")
    assert sp.clock_locking(locked, 24) > 0.99
    drifting = pd.date_range("2000-01-01", periods=12, freq="26h")
    assert sp.clock_locking(drifting, 24) < 0.5
