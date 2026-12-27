"""Synthetic tests for flovopy.processing.orientation."""

import numpy as np
import pytest
from scipy.signal import hilbert

from obspy import Stream, Trace, UTCDateTime
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

from flovopy.processing import orientation as ori


def _wavelet(n=4000, dt=1.0, periods=(25.0, 35.0, 50.0), seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    x = sum(np.sin(2 * np.pi * t / p + rng.uniform(0, 2 * np.pi)) for p in periods)
    return x * np.exp(-0.5 * ((t - t.mean()) / (n * dt / 8)) ** 2)


def _sensor(n, e, phi, handedness=1):
    p = np.radians(phi)
    c1 = n * np.cos(p) + e * np.sin(p)
    c2 = handedness * (-n * np.sin(p) + e * np.cos(p))
    return c1, c2


def _ground_from_radial(r, baz, t=None):
    a = np.radians(baz + 180.0)
    t = np.zeros_like(r) if t is None else t
    return r * np.cos(a) - t * np.sin(a), r * np.sin(a) + t * np.cos(a)


def test_rotate_roundtrip():
    rng = np.random.default_rng(1)
    n, e = rng.normal(size=100), rng.normal(size=100)
    for h in (1, -1):
        c1, c2 = _sensor(n, e, 37.0, h)
        n2, e2 = ori.rotate_to_ne(c1, c2, 37.0, h)
        assert np.allclose(n, n2) and np.allclose(e, e2)


def test_radial_points_away_from_source():
    # event due north (baz 0): ground moving south is +radial
    r, t = ori.radial_transverse(np.array([-1.0]), np.array([0.0]), 0.0, 0.0)
    assert r[0] == pytest.approx(1.0) and t[0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("phi_true", [0.0, 23.0, 95.0, 181.0, 300.0])
@pytest.mark.parametrize("baz", [10.0, 135.0, 250.0])
def test_rayleigh_recovers_azimuth(phi_true, baz):
    r = _wavelet()
    z = np.imag(hilbert(r))                 # retrograde: Z lags R by 90 deg, so R = -H[Z]
    n, e = _ground_from_radial(r, baz)
    c1, c2 = _sensor(n, e, phi_true)
    res = ori.rayleigh_orientation(z, c1, c2, baz)
    assert abs(ori._wrap180(res["phi"] - phi_true)) < 0.5
    assert res["czr"] > 0.99
    assert res["t_over_r"] < 0.01


def test_rayleigh_with_noise_and_transverse():
    rng = np.random.default_rng(3)
    r = _wavelet(seed=3)
    z = np.imag(hilbert(r))
    # transverse (Love-like) energy uncorrelated with -H[Z]: it should not bias the azimuth.
    # Transverse energy that does correlate with -H[Z] in the window biases it (a real limitation).
    n, e = _ground_from_radial(r, 200.0, t=0.3 * z)
    c1, c2 = _sensor(n, e, 47.0)
    s = np.std(r)
    res = ori.rayleigh_orientation(z + 0.1 * s * rng.normal(size=r.size),
                                   c1 + 0.1 * s * rng.normal(size=r.size),
                                   c2 + 0.1 * s * rng.normal(size=r.size), 200.0)
    assert abs(ori._wrap180(res["phi"] - 47.0)) < 5
    assert res["czr"] > 0.8


def test_reversed_vertical_gives_180():
    r = _wavelet()
    z = np.imag(hilbert(r))
    n, e = _ground_from_radial(r, 80.0)
    c1, c2 = _sensor(n, e, 10.0)
    res = ori.rayleigh_orientation(-z, c1, c2, 80.0)
    assert abs(ori._wrap180(res["phi"] - 190.0)) < 0.5


@pytest.mark.parametrize("phi_true", [5.0, 140.0, 275.0])
def test_p_recovers_azimuth(phi_true):
    w = _wavelet(n=200, periods=(15.0, 20.0))
    baz = 300.0
    n, e = _ground_from_radial(0.4 * w, baz)       # up and away from the source, in phase with Z
    c1, c2 = _sensor(n, e, phi_true)
    res = ori.p_orientation(w, c1, c2, baz)
    assert abs(ori._wrap180(res["phi"] - phi_true)) < 0.5
    assert res["rectilinearity"] > 0.99


@pytest.mark.parametrize("phi_ref,phi_t", [(0.0, 17.0), (12.0, 350.0), (90.0, 270.0)])
def test_relative_orientation(phi_ref, phi_t):
    rng = np.random.default_rng(5)
    n = np.convolve(rng.normal(size=3000), np.hanning(40), "same")
    e = np.convolve(rng.normal(size=3000), np.hanning(40), "same")
    c1r, c2r = _sensor(n, e, phi_ref)
    lag = 3
    c1, c2 = _sensor(np.roll(n, lag), np.roll(e, lag), phi_t)
    res = ori.relative_orientation(c1r, c2r, c1, c2, max_lag=6)
    assert abs(ori._wrap180(res["delta"] - (phi_t - phi_ref))) < 0.5
    assert res["lag"] == lag
    assert res["coherence"] > 0.99


def test_relative_detects_left_handed():
    rng = np.random.default_rng(6)
    n = np.convolve(rng.normal(size=3000), np.hanning(40), "same")
    e = np.convolve(rng.normal(size=3000), np.hanning(40), "same")
    c1r, c2r = _sensor(n, e, 0.0)
    c1, c2 = _sensor(n, e, 30.0, handedness=-1)
    right = ori.relative_orientation(c1r, c2r, c1, c2)
    left = ori.relative_orientation(c1r, c2r, c1, c2, handedness=-1)
    assert left["coherence"] > 0.99 > right["coherence"] + 0.3
    assert abs(ori._wrap180(left["delta"] - 30.0)) < 0.5


def test_handedness_test_over_back_azimuths():
    rows = []
    for k, baz in enumerate([20.0, 110.0, 200.0, 290.0, 330.0]):
        r = _wavelet(seed=k)
        z = np.imag(hilbert(r))
        n, e = _ground_from_radial(r, baz)
        c1, c2 = _sensor(n, e, 60.0, handedness=-1)          # horizontals swapped
        rows.append({"baz": baz,
                     "phi_h+1": ori.rayleigh_orientation(z, c1, c2, baz, 1)["phi"],
                     "phi_h-1": ori.rayleigh_orientation(z, c1, c2, baz, -1)["phi"]})
    ht = ori.handedness_test(rows)
    assert ht["preferred"] == -1
    assert ht["std_left"] < 1.0 < ht["std_right"]


def test_vertical_polarity():
    w = _wavelet()
    assert ori.vertical_polarity(w, -w)["polarity"] == -1
    assert ori.vertical_polarity(w, np.roll(w, 2), max_lag=4)["lag"] == 2


def test_circular_mean_wraps():
    cm = ori.circular_mean([355.0, 5.0, 1.0, 359.0])
    assert abs(ori._wrap180(cm["mean"])) < 1e-6
    assert cm["std"] < 5


def test_measure_event_end_to_end():
    """A synthetic teleseismic Rayleigh arrival in a Stream, through measure_event and summarize."""
    sta_lat, sta_lon = 28.57, -80.65
    ev_lat, ev_lon, depth = -20.0, -70.0, 30.0            # Chile, about 50 deg away
    t0 = UTCDateTime(2026, 3, 1)
    dkm = gps2dist_azimuth(sta_lat, sta_lon, ev_lat, ev_lon)[0] / 1000
    # back azimuth computed the other way round (event first: 3rd value), independent of the module
    baz = gps2dist_azimuth(ev_lat, ev_lon, sta_lat, sta_lon)[2]
    dt, n = 1.0, 4 * 3600
    tt = np.arange(n) * dt
    tc = dkm / 3.7                                        # Rayleigh centre
    rng = np.random.default_rng(7)
    env = np.exp(-0.5 * ((tt - tc) / 300.0) ** 2)
    r = env * sum(np.sin(2 * np.pi * tt / p + rng.uniform(0, 6.28)) for p in (22, 30, 40, 55))
    z = np.imag(hilbert(r))
    nn, ee = _ground_from_radial(r, baz)
    c1, c2 = _sensor(nn, ee, 33.0)
    noise = 0.01 * np.std(r)
    st = Stream()
    for ch, x in (("LHZ", z), ("LH1", c1), ("LH2", c2)):
        st += Trace(x + noise * rng.normal(size=n),
                    header={"station": "SYN", "channel": ch, "starttime": t0, "delta": dt})
    ms = ori.measure_event(st, t0, ev_lat, ev_lon, depth, sta_lat, sta_lon, magnitude=7.0,
                           event_id="syn", station="SYN")
    ray = [m for m in ms if m.method == "rayleigh"]
    assert len(ray) == 4
    for m in ray:
        assert abs(ori._wrap180(m.phi - 33.0)) < 3
        assert m.czr > 0.9 and m.snr > 3
    s = ori.summarize([m.as_dict() for m in ms], method="rayleigh")
    assert abs(s["offset"] - 33.0) < 3 and s["n_events"] == 1


def _field(seed=11, n=3000):
    rng = np.random.default_rng(seed)
    k = np.hanning(40)
    return (np.convolve(rng.normal(size=n), k, "same"), np.convolve(rng.normal(size=n), k, "same"),
            np.convolve(rng.normal(size=n), k, "same"))


def _sensor_general(n, e, phi1, phi2, g1, g2):
    a1, a2 = np.radians(phi1), np.radians(phi2)
    return g1 * (n * np.cos(a1) + e * np.sin(a1)), g2 * (n * np.cos(a2) + e * np.sin(a2))


def test_relative_transfer_gains_angles_and_orthogonality():
    z, n, e = _field()
    r1, r2 = _sensor(n, e, 10.0)
    c1, c2 = _sensor_general(np.roll(n, 2), np.roll(e, 2), 25.0, 118.0, 1.3, 0.7)   # 93 deg apart
    res = ori.relative_transfer(z, r1, r2, 0.5 * np.roll(z, 2), c1, c2, max_lag=5)
    assert res["lag"] == 2
    assert res["g1"] == pytest.approx(1.3, rel=1e-3) and res["g2"] == pytest.approx(0.7, rel=1e-3)
    assert res["gz"] == pytest.approx(0.5, rel=1e-3)
    assert abs(ori._wrap180(res["d1"] - 15.0)) < 0.1 and abs(ori._wrap180(res["d2"] - 108.0)) < 0.1
    assert res["ortho"] == pytest.approx(93.0, abs=0.1)
    assert res["fit_h"] > 0.999 and res["cond"] < 3


def test_relative_transfer_swapped_horizontals():
    z, n, e = _field(12)
    r1, r2 = _sensor(n, e, 0.0)
    c1, c2 = _sensor(n, e, 40.0)
    res = ori.relative_transfer(z, r1, r2, z, c2, c1)               # channels swapped
    assert res["ortho"] == pytest.approx(-90.0, abs=0.1)


def test_network_solve_gains_and_angles():
    true = {"A": 0.1, "B": -0.3, "C": 0.2}
    pairs = [(s, r, true[s] - true[r]) for s in true for r in true if s != r]
    x = ori.network_solve(pairs)
    mean = np.mean(list(true.values()))
    for s in true:
        assert x[s] == pytest.approx(true[s] - mean, abs=1e-9)
    ang = {"A": 350.0, "B": 10.0, "C": 95.0}
    pairs = [(s, r, ori._wrap180(ang[s] - ang[r])) for s in ang for r in ang if s != r]
    x = ori.network_solve(pairs, circular=True, anchor={"A": 350.0})
    for s in ang:
        assert abs(ori._wrap180(x[s] - ang[s])) < 1e-6


def test_detect_changes_finds_step():
    rng = np.random.default_rng(4)
    t = np.arange(40)
    y = np.where(t < 25, 1.0, 1.4) + 0.03 * rng.normal(size=40)
    res = ori.detect_changes(t, y)
    assert len(res["changes"]) == 1
    assert res["changes"][0]["before"] == 25
    assert res["changes"][0]["step"] == pytest.approx(0.4, abs=0.05)
    flat = ori.detect_changes(t, 1.0 + 0.03 * rng.normal(size=40))
    assert flat["changes"] == []


def test_detect_changes_circular():
    rng = np.random.default_rng(5)
    t = np.arange(30)
    y = np.mod(np.where(t < 15, 355.0, 20.0) + 2 * rng.normal(size=30), 360)
    res = ori.detect_changes(t, y, circular=True)
    assert len(res["changes"]) == 1 and abs(res["changes"][0]["step"] - 25) < 3


def test_measure_event_back_azimuth_geometry():
    """An event due north of the station has back azimuth 0; due east, 90."""
    t0 = UTCDateTime(2026, 3, 1)
    n = 3 * 3600
    rng = np.random.default_rng(0)
    st = Stream([Trace(rng.normal(size=n), header={"channel": ch, "starttime": t0, "delta": 1.0})
                 for ch in ("LHZ", "LH1", "LH2")])
    for ev_lat, ev_lon, expect in ((30.0, 0.0, 0.0), (0.0, 30.0, 90.0)):
        ms = ori.measure_event(st, t0, ev_lat, ev_lon, 10.0, 0.0, 0.0)
        assert ms and abs(ori.wrap180(ms[0].baz - expect)) < 0.5


def test_network_solve_anchor_across_wrap():
    ang = {"A": 354.0, "B": 343.0, "C": 162.0, "D": 352.0}
    pairs = [(s, r, ori.wrap180(ang[s] - ang[r])) for s in ang for r in ang if s != r]
    x = ori.network_solve(pairs, circular=True, anchor=dict(ang))
    for s in ang:
        assert abs(ori.wrap180(x[s] - ang[s])) < 1e-6
