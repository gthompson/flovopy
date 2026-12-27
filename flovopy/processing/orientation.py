"""
flovopy.processing.orientation
------------------------------

Horizontal-component orientation of three-component seismometers from earthquakes.

Three independent estimates, each returning the azimuth (degrees clockwise from true north) of the
sensor's first horizontal component (``?H1`` / ``?HN``):

* **Rayleigh-wave polarization** (Stachnik et al. 2012; Doran & Laske 2017). For a retrograde
  fundamental-mode Rayleigh wave at the surface, the radial component (positive away from the source)
  equals the Hilbert transform of the vertical with a sign change: ``R = -H[Z]``. A fit over
  sensor azimuths maximizes the covariance of ``R`` with ``-H[Z]``; their normalized correlation ``Czr``
  at that azimuth is the quality measure.
* **P-wave particle motion** (e.g. Wang et al. 2016). In the first cycles of P, ground motion is up and
  away from the source, so ``R`` and ``Z`` are in phase; the same fit with ``Z`` as the target.
* **Relative calibration and orientation against a reference station** (:func:`relative_transfer`):
  a 2x2 least-squares fit of the station's horizontals on the reference's gives each component's gain
  and azimuth separately (so also the angle between them), plus the vertical gain ratio.
  :func:`network_solve` turns all station pairs of one event into per-station values, and
  :func:`detect_changes` finds steps in any per-event series (orientation, gain, H/V), such as an
  equipment swap or a failing sensor.
* **Relative orientation between two stations** a few km apart, which see nearly the same long-period
  wavefield. With ``w = c1 + i*c2`` (sensor frame) and ``g = N + i*E`` (ground), ``w = g * exp(-i*phi)``,
  so the rotation between two stations is the phase of ``sum(w_ref * conj(w))`` at the best lag. This
  needs no back azimuth and no vertical.

Conventions
~~~~~~~~~~~
* ``phi`` is the azimuth of component 1. Component 2 is at ``phi + 90`` for a right-handed sensor
  (``handedness=+1``, the normal case with Z up) or at ``phi - 90`` (``handedness=-1``: horizontals
  swapped, or one of them reversed).
* ``baz`` is the back azimuth (station to event). The radial direction is ``baz + 180``.
* Z is positive up. A reversed vertical makes both earthquake methods 180 degrees off; the relative
  method (horizontals only) and :func:`vertical_polarity` separate that case.

A single event cannot tell the handedness (a 1-D projection is reachable from either frame). Across
events with different back azimuths, the wrong handedness makes the estimate vary with back azimuth:
:func:`handedness_test` compares the circular spread for both choices.

References
~~~~~~~~~~
Stachnik, J. C., Sheehan, A. F., Zietlow, D. W., Yang, Z., Collins, J., & Ferris, A. (2012).
Determination of New Zealand ocean bottom seismometer orientation via Rayleigh-wave polarization.
SRL 83(4), 704-713.
Doran, A. K., & Laske, G. (2017). Ocean-bottom seismometer instrument orientations via automated
Rayleigh-wave arrival-angle measurements. BSSA 107(2), 691-708.
Wang, X., Chen, Q.-F., Li, J., & Wei, S. (2016). Seismic sensor misorientation measurement using
P-wave particle motion: an application to the NECsaids array. SRL 87(4), 901-911.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import hilbert

from obspy import Stream, UTCDateTime
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees

__all__ = [
    "rotate_to_ne",
    "radial_transverse",
    "rayleigh_orientation",
    "p_orientation",
    "relative_orientation",
    "vertical_polarity",
    "relative_transfer",
    "network_solve",
    "detect_changes",
    "circular_mean",
    "wrap180",
    "handedness_test",
    "split_components",
    "cut_window",
    "OrientationMeasurement",
    "measure_event",
    "summarize",
    "TELESEISMIC_BANDS",
    "REGIONAL_BANDS",
]

# Period bands (Hz) for the Rayleigh method.
TELESEISMIC_BANDS: Tuple[Tuple[float, float], ...] = (
    (1 / 60, 1 / 40), (1 / 50, 1 / 30), (1 / 40, 1 / 25), (1 / 30, 1 / 20))
REGIONAL_BANDS: Tuple[Tuple[float, float], ...] = (
    (1 / 40, 1 / 20), (1 / 30, 1 / 15), (1 / 25, 1 / 12), (1 / 20, 1 / 10))


# --------------------------------------------------------------------------- #
#                                 Geometry                                    #
# --------------------------------------------------------------------------- #

def rotate_to_ne(c1, c2, phi_deg: float, handedness: int = 1):
    """Ground north and east from sensor components 1 and 2, with component 1 at ``phi_deg``."""
    p = np.radians(phi_deg)
    c1 = np.asarray(c1, float)
    c2 = np.asarray(c2, float)
    n = c1 * np.cos(p) - handedness * c2 * np.sin(p)
    e = c1 * np.sin(p) + handedness * c2 * np.cos(p)
    return n, e


def radial_transverse(c1, c2, phi_deg: float, baz_deg: float, handedness: int = 1):
    """Radial (positive away from the source) and transverse (90 deg clockwise from radial)."""
    n, e = rotate_to_ne(c1, c2, phi_deg, handedness)
    a = np.radians(baz_deg + 180.0)
    r = n * np.cos(a) + e * np.sin(a)
    t = -n * np.sin(a) + e * np.cos(a)
    return r, t


def _wrap(a):
    return np.mod(a, 360.0)


def wrap180(a):
    """Angles (deg) wrapped to [-180, 180)."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


_wrap180 = wrap180


# --------------------------------------------------------------------------- #
#                       Single-station earthquake methods                     #
# --------------------------------------------------------------------------- #

def _fit_radial(c1, c2, target, baz, handedness):
    """Azimuth of component 1 that maximizes the covariance of the radial with ``target``.

    With theta = baz + 180 - phi, R = c1 cos(theta) + h c2 sin(theta), so <R, y> = |b| cos(theta - beta)
    with beta = atan2(h <c2,y>, <c1,y>): the maximum is at theta = beta. The covariance, not the
    normalized correlation, picks the angle: a linearly polarized arrival gives a normalized correlation
    of +-1 in every direction except the transverse, so that criterion cannot locate the radial.
    Returns ``(phi, czr)`` with ``czr`` the normalized correlation of R with y at ``phi``.
    """
    c1 = np.asarray(c1, float)
    c2 = np.asarray(c2, float)
    y = np.asarray(target, float)
    b1, b2 = c1 @ y, handedness * (c2 @ y)
    theta = np.arctan2(b2, b1)
    phi = float(_wrap(baz + 180.0 - np.degrees(theta)))
    r = c1 * np.cos(theta) + handedness * c2 * np.sin(theta)
    den = np.sqrt((r @ r) * (y @ y))
    czr = float((r @ y) / den) if den > 0 else 0.0
    return phi, czr


def rayleigh_orientation(z, c1, c2, baz: float, handedness: int = 1) -> Dict:
    """Azimuth of component 1 from a Rayleigh-wave window (already band-passed and cut).

    Returns ``phi`` (deg), ``czr`` (normalized correlation of R with -H[Z] at ``phi``), ``szr``
    (regression slope of R on -H[Z]: the H/V ellipticity of the arrival) and ``t_over_r``
    (transverse/radial RMS at ``phi``; small for a clean Rayleigh arrival).
    """
    z = np.asarray(z, float)
    y = -np.imag(hilbert(z))
    phi, czr = _fit_radial(c1, c2, y, baz, handedness)
    r, t = radial_transverse(c1, c2, phi, baz, handedness)
    szr = float((r @ y) / (y @ y)) if y @ y > 0 else np.nan
    t_over_r = float(np.sqrt((t @ t) / (r @ r))) if r @ r > 0 else np.nan
    return {"phi": phi, "czr": czr, "szr": szr, "t_over_r": t_over_r}


def p_orientation(z, c1, c2, baz: float, handedness: int = 1) -> Dict:
    """Azimuth of component 1 from a P-wave window (band-passed and cut around the first arrival).

    Returns ``phi``, ``czr`` (correlation of R with Z), ``rectilinearity`` (1 - lambda2/lambda1 of the
    3-D covariance) and ``incidence`` (deg from vertical, apparent).
    """
    z = np.asarray(z, float)
    phi, czr = _fit_radial(c1, c2, z, baz, handedness)
    r, _ = radial_transverse(c1, c2, phi, baz, handedness)
    cov = np.cov(np.vstack([z, np.asarray(c1, float), np.asarray(c2, float)]))
    w = np.sort(np.linalg.eigvalsh(cov))[::-1]
    rect = float(1 - w[1] / w[0]) if w[0] > 0 else np.nan
    inc = float(np.degrees(np.arctan2(np.sqrt(r @ r), np.sqrt(z @ z))))
    return {"phi": phi, "czr": czr, "rectilinearity": rect, "incidence": inc}


# --------------------------------------------------------------------------- #
#                        Station-to-station orientation                       #
# --------------------------------------------------------------------------- #

def relative_orientation(ref1, ref2, c1, c2, max_lag: int = 0, handedness: int = 1,
                         ref_handedness: int = 1) -> Dict:
    """Rotation of a station relative to a reference station that sees the same wavefield.

    Returns ``delta`` (deg): component 1 of the station points at ``phi_ref + delta``, where ``phi_ref``
    is the azimuth of the reference's component 1. ``coherence`` (0-1) is the normalized complex
    correlation at the best lag ``lag`` (samples, positive when the station lags the reference).
    """
    wr = np.asarray(ref1, float) + 1j * ref_handedness * np.asarray(ref2, float)
    wt = np.asarray(c1, float) + 1j * handedness * np.asarray(c2, float)
    n = min(len(wr), len(wt))
    wr, wt = wr[:n], wt[:n]
    best = (-1.0, 0, 0j)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = wr[: n - lag], wt[lag:]
        else:
            a, b = wr[-lag:], wt[: n + lag]
        s = np.sum(a * np.conj(b))
        den = np.sqrt(np.sum(np.abs(a) ** 2) * np.sum(np.abs(b) ** 2))
        coh = float(np.abs(s) / den) if den > 0 else 0.0
        if coh > best[0]:
            best = (coh, lag, s)
    coh, lag, s = best
    # w_ref = g e^{-i phi_ref}, w = g e^{-i phi}  ->  w_ref conj(w) = |g|^2 e^{i (phi - phi_ref)}
    delta = float(_wrap(np.degrees(np.angle(s))))
    return {"delta": delta, "coherence": coh, "lag": int(lag)}


def _shift_pair(a, b, lag):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return (a[: n - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[: n + lag])


def relative_transfer(ref_z, ref1, ref2, z, c1, c2, max_lag: int = 0) -> Dict:
    """Relative calibration and orientation of a station against a reference, from one event.

    Fits the horizontal components of the station as a linear combination of the reference's
    (``[c1; c2] = M [ref1; ref2]``, least squares, at the lag that maximizes the complex horizontal
    coherence) and the vertical as a scaled copy of the reference vertical.

    If the reference's horizontals are orthogonal with equal gains, row ``i`` of ``M`` is
    ``g_i * (cos d_i, sin d_i)``: component ``i`` of the station has gain ``g_i`` relative to the
    reference and points at ``phi_ref + d_i``. Returned:

    * ``g1``, ``g2``, ``gz``: gain ratios (station / reference) of components 1, 2 and Z;
    * ``d1``, ``d2``: azimuths of components 1 and 2 relative to the reference's component 1 (deg);
    * ``ortho``: angle from component 1 to component 2 (``d2 - d1``, wrapped to -180..180; +90 for
      a right-handed sensor, -90 for swapped or reversed horizontals);
    * ``fit_h``, ``fit_z``: variance reduction of the horizontal and vertical fits (0-1);
    * ``cond``: condition number of the reference horizontals' covariance. Above about 10 the
      wavefield is nearly linearly polarized and the gains and angles are poorly separated;
    * ``lag``: samples, positive when the station lags the reference.

    Separation between the stations must be small against the wavelength; site amplification at the
    period used ends up in the gains, so compare a station with itself through time.
    """
    ref_z, ref1, ref2 = (np.asarray(x, float) for x in (ref_z, ref1, ref2))
    z, c1, c2 = (np.asarray(x, float) for x in (z, c1, c2))
    lag = relative_orientation(ref1, ref2, c1, c2, max_lag=max_lag)["lag"]
    r1, t1 = _shift_pair(ref1, c1, lag)
    r2, t2 = _shift_pair(ref2, c2, lag)
    rz, tz = _shift_pair(ref_z, z, lag)
    X = np.vstack([r1, r2])
    Y = np.vstack([t1, t2])
    C = X @ X.T
    ev = np.linalg.eigvalsh(C)
    cond = float(np.sqrt(ev[-1] / ev[0])) if ev[0] > 0 else np.inf
    M = Y @ X.T @ np.linalg.pinv(C)
    resid = Y - M @ X
    fit_h = float(1 - np.sum(resid**2) / np.sum(Y**2)) if np.sum(Y**2) > 0 else np.nan
    g1, g2 = float(np.hypot(*M[0])), float(np.hypot(*M[1]))
    d1 = float(_wrap(np.degrees(np.arctan2(M[0, 1], M[0, 0]))))
    d2 = float(_wrap(np.degrees(np.arctan2(M[1, 1], M[1, 0]))))
    gz = float((tz @ rz) / (rz @ rz)) if rz @ rz > 0 else np.nan
    fit_z = float(1 - np.sum((tz - gz * rz) ** 2) / np.sum(tz**2)) if tz @ tz > 0 else np.nan
    return {"g1": g1, "g2": g2, "gz": gz, "d1": d1, "d2": d2, "ortho": float(_wrap180(d2 - d1)),
            "fit_h": fit_h, "fit_z": fit_z, "cond": cond, "lag": int(lag), "M": M}


def network_solve(pairs: Sequence[Tuple[str, str, float]], weights: Optional[Sequence[float]] = None,
                  circular: bool = False, anchor: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Per-station values from pairwise differences measured in one event.

    ``pairs``: ``(station, reference, value)`` with ``value = x[station] - x[reference]``: a log gain
    ratio, or an angle difference (deg) with ``circular=True``. Solves the least-squares problem for
    ``x`` with ``sum(x) = 0``, then shifts it so the stations in ``anchor`` best match the given values
    (circular mean of the offsets for angles), so a change
    at one station shows up at that station rather than at every station referenced to it.
    For angles, the differences are first wrapped relative to the anchor-free solution of a spanning
    tree, which is adequate when the true differences are well within +-180 degrees.
    """
    stas = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    idx = {s: i for i, s in enumerate(stas)}
    w = np.ones(len(pairs)) if weights is None else np.asarray(weights, float)
    vals = np.array([p[2] for p in pairs], float)
    if circular:
        # initial guess by walking the pairs, then wrap each difference near the guess
        guess = {stas[0]: 0.0}
        for _ in range(len(stas)):
            for s, r, v in pairs:
                if r in guess and s not in guess:
                    guess[s] = guess[r] + v
                elif s in guess and r not in guess:
                    guess[r] = guess[s] - v
        diff = [guess.get(s, 0.0) - guess.get(r, 0.0) for s, r, _ in pairs]
        vals = np.array([dg + _wrap180(v - dg) for dg, (_, _, v) in zip(diff, pairs)], float)
    A = np.zeros((len(pairs) + 1, len(stas)))
    for k, (s, r, _) in enumerate(pairs):
        A[k, idx[s]] = w[k]
        A[k, idx[r]] = -w[k]
    b = np.concatenate([vals * w, [0.0]])
    A[-1, :] = 1.0
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    # shift the whole solution so the anchored stations best match their anchor values (a circular
    # mean of the offsets for angles: an arithmetic mean of angles breaks across 0/360)
    anc = {s: v for s, v in (anchor or {}).items() if s in idx}
    if anc:
        offs = [v - x[idx[s]] for s, v in anc.items()]
        x = x + (circular_mean(offs)["mean"] if circular else float(np.mean(offs)))
    if circular:
        x = _wrap(x)
    return {s: float(x[idx[s]]) for s in stas}


# --------------------------------------------------------------------------- #
#                           Changes through time                              #
# --------------------------------------------------------------------------- #

def detect_changes(times, values, circular: bool = False, min_size: int = 4,
                   penalty: float = 5.0, max_changes: int = 10) -> Dict:
    """Step changes in a per-event time series by binary segmentation.

    Splits the series where the reduction in squared deviation from segment medians is largest, as
    long as it exceeds ``penalty * sigma**2 * log(n)``, with ``sigma`` a robust (MAD) estimate of the
    event-to-event scatter from first differences, and every segment keeps ``min_size`` points.
    On Gaussian series of 15-60 points, penalty 3 gives about 4% false alarms per series and finds 97%
    of mid-series steps of 2 sigma; penalty 6 gives 0.3% and 83%. The default, 5, sits between.
    ``circular=True`` treats values as angles (deg): they are unwrapped about their circular mean
    first (fine while the spread is well under +-90 deg).

    Returns ``changes`` (times between the last point before and the first point after each change),
    ``segments`` (start/end time, median, MAD-based std, n) and ``sigma``.
    """
    order = np.argsort(np.asarray(times))
    t = np.asarray(times)[order]
    y = np.asarray(values, float)[order]
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    if circular:
        m = circular_mean(y)["mean"]
        y = m + _wrap180(y - m)
    n = len(y)
    if n < 2 * min_size:
        return {"changes": [], "segments": [_segment(t, y, 0, n)] if n else [], "sigma": np.nan}
    d = np.diff(y)
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    if not np.isfinite(sigma) or sigma == 0:
        sigma = np.std(y) or 1.0
    thresh = penalty * sigma**2 * np.log(n)

    def cost(a, b):
        seg = y[a:b]
        return float(np.sum((seg - np.median(seg)) ** 2))

    bounds = [0, n]
    for _ in range(max_changes):
        best = (0.0, None)
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 2 * min_size:
                continue
            base = cost(a, b)
            for k in range(a + min_size, b - min_size + 1):
                gain = base - cost(a, k) - cost(k, b)
                if gain > best[0]:
                    best = (gain, k)
        if best[1] is None or best[0] < thresh:
            break
        bounds = sorted(bounds + [best[1]])
    segs = [_segment(t, y, a, b) for a, b in zip(bounds[:-1], bounds[1:])]
    changes = [{"after": t[k - 1], "before": t[k], "step": segs[i + 1]["median"] - segs[i]["median"]}
               for i, k in enumerate(bounds[1:-1])]
    return {"changes": changes, "segments": segs, "sigma": float(sigma)}


def _segment(t, y, a, b):
    seg = y[a:b]
    med = float(np.median(seg))
    return {"start": t[a], "end": t[b - 1], "median": med,
            "std": float(1.4826 * np.median(np.abs(seg - med))), "n": int(b - a)}


def vertical_polarity(ref_z, z, max_lag: int = 0) -> Dict:
    """Sign and peak normalized correlation of a vertical against a reference vertical."""
    a = np.asarray(ref_z, float)
    b = np.asarray(z, float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    best = (0.0, 0)
    for lag in range(-max_lag, max_lag + 1):
        x, y = (a[: n - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[: n + lag])
        den = np.sqrt((x @ x) * (y @ y))
        c = float((x @ y) / den) if den > 0 else 0.0
        if abs(c) > abs(best[0]):
            best = (c, lag)
    return {"corr": best[0], "polarity": int(np.sign(best[0])) if best[0] else 0, "lag": best[1]}


# --------------------------------------------------------------------------- #
#                                Statistics                                   #
# --------------------------------------------------------------------------- #

def circular_mean(angles_deg: Iterable[float], weights: Optional[Iterable[float]] = None,
                  axial: bool = False) -> Dict:
    """Weighted circular mean, resultant length, circular standard deviation and standard error.

    ``axial=True`` treats angles modulo 180 (doubles them first), for undirected quantities.
    """
    a = np.asarray(list(angles_deg), float)
    if a.size == 0:
        return {"mean": np.nan, "R": np.nan, "std": np.nan, "sem": np.nan, "n": 0}
    w = np.ones_like(a) if weights is None else np.asarray(list(weights), float)
    k = 2.0 if axial else 1.0
    zc = np.sum(w * np.exp(1j * np.radians(k * a))) / np.sum(w)
    R = float(np.abs(zc))
    mean = float(_wrap(np.degrees(np.angle(zc)) / k))
    std = float(np.degrees(np.sqrt(-2 * np.log(max(R, 1e-12)))) / k)
    n_eff = float(np.sum(w) ** 2 / np.sum(w**2))
    return {"mean": mean, "R": R, "std": std, "sem": std / np.sqrt(n_eff), "n": int(a.size)}


def handedness_test(measurements: Sequence[Dict]) -> Dict:
    """Which handedness makes per-event estimates consistent across back azimuths.

    ``measurements``: dicts with ``phi_h+1``, ``phi_h-1`` (the azimuth found with each handedness),
    ``baz`` and optionally ``weight``. Returns the circular std for each choice and the preferred one.
    Needs events from a spread of back azimuths (reported as ``baz_spread``, the circular std of baz).
    """
    w = [m.get("weight", 1.0) for m in measurements]
    sp = circular_mean([m["phi_h+1"] for m in measurements], w)
    sm = circular_mean([m["phi_h-1"] for m in measurements], w)
    bz = circular_mean([m["baz"] for m in measurements])
    pref = 1 if sp["std"] <= sm["std"] else -1
    return {"std_right": sp["std"], "std_left": sm["std"], "preferred": pref,
            "baz_spread": bz["std"], "n": len(measurements)}


# --------------------------------------------------------------------------- #
#                         ObsPy convenience layer                             #
# --------------------------------------------------------------------------- #

def split_components(st: Stream):
    """``(Z, H1, H2)`` traces from a 3-component stream (1/N first, 2/E second)."""
    def pick(chars):
        for c in chars:
            sel = [tr for tr in st if tr.stats.channel[-1].upper() == c]
            if sel:
                return sel[0]
        return None
    z, h1, h2 = pick("Z"), pick("1N"), pick("2E")
    if z is None or h1 is None or h2 is None:
        raise ValueError(f"need Z, 1/N and 2/E components, got {[tr.id for tr in st]}")
    return z, h1, h2


@dataclass
class OrientationMeasurement:
    station: str
    event_id: str
    method: str                       # "rayleigh" or "p"
    band: Tuple[float, float]         # Hz
    baz: float
    distance_deg: float
    magnitude: float
    phi: float                        # azimuth of component 1, right-handed
    phi_left: float                   # same, if the sensor were left-handed
    czr: float
    snr: float
    extra: Dict = field(default_factory=dict)

    def as_dict(self) -> Dict:
        d = asdict(self)
        d["fmin"], d["fmax"] = self.band
        d.pop("band")
        d.update(d.pop("extra"))
        return d


def cut_window(tr, t0, t1):
    """Samples of ``tr`` from ``t0`` to ``t1`` as floats; ``None`` if the trace doesn't cover them."""
    i0 = int(round((t0 - tr.stats.starttime) * tr.stats.sampling_rate))
    i1 = int(round((t1 - tr.stats.starttime) * tr.stats.sampling_rate))
    if i0 < 0 or i1 > tr.stats.npts or i1 - i0 < 4:
        return None
    return tr.data[i0:i1].astype(float)


def _filtered(st3, fmin, fmax):
    out = st3.copy()
    out.detrend("demean")
    out.detrend("linear")
    out.taper(0.05)
    out.filter("bandpass", freqmin=fmin, freqmax=fmax, corners=4, zerophase=True)
    return out


def measure_event(st: Stream, origin_time, event_lat: float, event_lon: float, event_depth_km: float,
                  station_lat: float, station_lon: float, magnitude: float = np.nan,
                  event_id: str = "", station: str = "",
                  rayleigh_bands: Optional[Sequence[Tuple[float, float]]] = None,
                  group_velocity: Optional[Tuple[float, float]] = None,
                  p_band: Optional[Tuple[float, float]] = None,
                  p_window: Tuple[float, float] = (-2.0, 12.0),
                  noise_window_s: float = 300.0,
                  model: str = "iasp91") -> List[OrientationMeasurement]:
    """Rayleigh (per band) and P orientation measurements for one station and one event.

    ``st`` must hold Z, 1/N and 2/E traces in ground units (velocity or displacement), sharing a
    sampling rate, covering from at least ``noise_window_s`` before P to the end of the Rayleigh window.
    Defaults depend on distance: teleseismic (>= 20 deg) bands 20-60 s and group velocities 4.5-3.0 km/s;
    regional bands 10-40 s and 4.2-2.6 km/s. The P method runs for 25-95 deg (P band 10-33 s) and for
    regional events (Pn, 5-20 s).
    """
    origin_time = UTCDateTime(origin_time)
    # back azimuth = azimuth from the station to the event: the 2nd value with the station first
    dist_m, baz, _ = gps2dist_azimuth(station_lat, station_lon, event_lat, event_lon)
    dkm = dist_m / 1000.0
    ddeg = kilometers2degrees(dkm)
    tele = ddeg >= 20.0
    bands = rayleigh_bands or (TELESEISMIC_BANDS if tele else REGIONAL_BANDS)
    vmax, vmin = group_velocity or ((4.5, 3.0) if tele else (4.2, 2.6))

    z, h1, h2 = split_components(st)
    st3 = Stream([z, h1, h2])
    t_p = _first_p(origin_time, ddeg, event_depth_km, model)
    noise = (t_p - noise_window_s - 30.0, t_p - 30.0)
    r0, r1 = origin_time + dkm / vmax, origin_time + dkm / vmin

    out: List[OrientationMeasurement] = []
    for fmin, fmax in bands:
        f = _filtered(st3, fmin, fmax)
        zz, a1, a2 = (cut_window(tr, r0, r1) for tr in f)
        nz = cut_window(f[0], *noise)
        if zz is None or a1 is None or a2 is None or nz is None:
            continue
        snr = float(np.sqrt(np.mean(zz**2) / np.mean(nz**2))) if np.mean(nz**2) > 0 else np.inf
        res = rayleigh_orientation(zz, a1, a2, baz, 1)
        resl = rayleigh_orientation(zz, a1, a2, baz, -1)
        out.append(OrientationMeasurement(station, event_id, "rayleigh", (fmin, fmax), baz, ddeg,
                                          magnitude, res["phi"], resl["phi"], res["czr"], snr,
                                          {"szr": res["szr"], "t_over_r": res["t_over_r"]}))

    pb = p_band or ((0.03, 0.1) if tele else (0.05, 0.2))
    if 25.0 <= ddeg <= 95.0 or ddeg < 20.0:
        f = _filtered(st3, *pb)
        zz, a1, a2 = (cut_window(tr, t_p + p_window[0], t_p + p_window[1]) for tr in f)
        nz = cut_window(f[0], *noise)
        if zz is not None and a1 is not None and a2 is not None and nz is not None:
            snr = float(np.sqrt(np.mean(zz**2) / np.mean(nz**2))) if np.mean(nz**2) > 0 else np.inf
            res = p_orientation(zz, a1, a2, baz, 1)
            resl = p_orientation(zz, a1, a2, baz, -1)
            out.append(OrientationMeasurement(station, event_id, "p", tuple(pb), baz, ddeg, magnitude,
                                              res["phi"], resl["phi"], res["czr"], snr,
                                              {"rectilinearity": res["rectilinearity"],
                                               "incidence": res["incidence"]}))
    return out


def _first_p(origin_time, ddeg, depth_km, model="iasp91"):
    from obspy.taup import TauPyModel
    m = _first_p.models.setdefault(model, TauPyModel(model=model))
    arr = m.get_travel_times(source_depth_in_km=max(depth_km, 0.0), distance_in_degree=ddeg,
                             phase_list=["P", "p", "Pn", "Pdiff"])
    if not arr:
        return origin_time + ddeg * 111.19 / 8.0
    return origin_time + min(a.time for a in arr)


_first_p.models = {}


def summarize(measurements: Sequence[Dict], min_czr: float = 0.7, min_snr: float = 3.0,
              method: Optional[str] = None) -> Dict:
    """Station orientation from measurement dicts (``OrientationMeasurement.as_dict()``).

    Keeps measurements with ``czr >= min_czr`` and ``snr >= min_snr``; weights by ``czr``. Per event,
    the bands are first averaged so one event counts once. Returns the circular mean of component 1,
    its std and standard error, the event count, the offset from nominal (``offset``, -180..180) and
    the handedness test.
    """
    rows = [m for m in measurements if m["czr"] >= min_czr and m["snr"] >= min_snr
            and (method is None or m["method"] == method)]
    if not rows:
        return {"n_events": 0, "n_measurements": 0}
    by_event: Dict[str, List[Dict]] = {}
    for m in rows:
        by_event.setdefault(m["event_id"], []).append(m)
    ev = []
    for eid, ms in by_event.items():
        w = [m["czr"] for m in ms]
        ev.append({"event_id": eid, "baz": ms[0]["baz"],
                   "phi_h+1": circular_mean([m["phi"] for m in ms], w)["mean"],
                   "phi_h-1": circular_mean([m["phi_left"] for m in ms], w)["mean"],
                   "weight": float(np.mean(w))})
    cm = circular_mean([e["phi_h+1"] for e in ev], [e["weight"] for e in ev])
    ht = handedness_test(ev) if len(ev) >= 3 else {}
    return {"phi": cm["mean"], "std": cm["std"], "sem": cm["sem"], "n_events": len(ev),
            "n_measurements": len(rows), "offset": float(_wrap180(cm["mean"])),
            "handedness": ht, "events": ev}
