"""Stage 1: one pass over a raw channel-day gives the 10-s features used by every detector and QC test.

Ported from BelhamLahars ``bandrms.py`` (2026-12-16), with time-domain statistics added for the QC tests.

The UTC day is cut into 10-s blocks. A block with at least 80 % real samples is demeaned, Hann-windowed and
FFT'd once; band RMS comes from summing the periodogram (Parseval), so all bands cost one FFT. Band RMS is in
the archive's units (counts for raw SDS). Blocks below 80 % coverage are NaN in every band, but their
time-domain statistics are still computed from the samples they have.

Arrays in a :class:`DayFeatures` (and in the ``.npz`` file; nbins = 8640 for 10-s blocks)

==============  ============================  =======================================================================
t0              scalar                        epoch (s) of the day start
dt, fs          scalars                       block length (s), sampling rate (Hz)
lbands          (16, 2)                       log-spaced band edges, 0.5 Hz to 0.45 fs (:func:`log_bands`)
spec            (16, nbins) float16           log10(RMS + 1e-3) in those bands
bands, rms      (nb, 2), (nb, nbins) float32  a few named bands (Belham's 1-5, 5-10, 10-25, ... Hz), RMS
cov             (nbins,) float32              fraction of the block with samples
flat            (nbins,) bool                 the block spans <= 1 count (dead sensor or constant fill)
peak            (nbins,) float32              max |x - block mean|
mean, std       (nbins,) float32              DC level and standard deviation (counts)
absmax          (nbins,) float32              max |x| (raw, not demeaned): rail and clipping tests
n_at_max        (nbins,) int32                samples equal in magnitude to absmax (a clipped block has many)
const_run       (nbins,) int32                longest run of identical consecutive samples (dropouts)
n_spikes        (nbins,) int16                isolated glitches (:func:`flovopy.qc.spikes.find_spikes`)
version         str                           feature version (:data:`VERSION`)
==============  ============================  =======================================================================

Files written by BelhamLahars ``bandrms.py`` have the first nine arrays only; the store gives NaN for the rest.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

import numpy as np

VERSION = "1"
DT = 10.0
MINCOV = 0.8
BANDS_HIGH = [(1, 5), (5, 10), (10, 25), (25, 60), (60, 110)]      # fs >= 200 Hz
BANDS_LOW = [(1, 5), (5, 10), (10, 25), (25, 45)]                  # lower rates (clipped to 0.45 fs)
STAT_FIELDS = ("mean", "std", "absmax", "n_at_max", "const_run", "n_spikes")


def log_bands(fs: float, n: int = 16, fmin: float = 0.5) -> np.ndarray:
    """(n, 2) edges of `n` log-spaced bands from `fmin` to 0.45 fs (BelhamLahars lbands_for)."""
    edges = np.geomspace(fmin, 0.45 * fs, n + 1)
    return np.c_[edges[:-1], edges[1:]]


def named_bands(fs: float) -> np.ndarray:
    b = BANDS_HIGH if fs >= 200 else BANDS_LOW
    top = 0.45 * fs
    return np.array([(lo, min(hi, top)) for lo, hi in b if lo < top], float)


def band_rms(P: np.ndarray, f: np.ndarray, bands) -> np.ndarray:
    """P: (nblk, nf) one-sided power per frequency bin, summing to the mean square. Returns (nb, nblk) RMS."""
    out = np.empty((len(bands), P.shape[0]), np.float32)
    for k, (f1, f2) in enumerate(bands):
        m = (f >= f1) & (f < f2)
        out[k] = np.sqrt(P[:, m].sum(1))
    return out


@dataclass
class DayFeatures:
    seed_id: str
    t0: float
    dt: float
    fs: float
    lbands: np.ndarray
    spec: np.ndarray
    bands: np.ndarray
    rms: np.ndarray
    cov: np.ndarray
    flat: np.ndarray
    peak: np.ndarray
    stats: dict = field(default_factory=dict)
    version: str = VERSION

    @property
    def nbins(self) -> int:
        return len(self.cov)

    def times(self):
        import pandas as pd
        return pd.Timestamp(self.t0, unit="s") + pd.to_timedelta(np.arange(self.nbins) * self.dt, unit="s")

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, seed_id=self.seed_id, t0=self.t0, dt=self.dt, fs=self.fs, lbands=self.lbands,
                            spec=self.spec, bands=self.bands, rms=self.rms, cov=self.cov, flat=self.flat,
                            peak=self.peak, version=self.version, **self.stats)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, seed_id: str | None = None) -> "DayFeatures":
        z = np.load(path)
        n = z["cov"].shape[0]
        stats = {}
        for k in STAT_FIELDS:
            stats[k] = z[k] if k in z.files else np.full(n, np.nan, np.float32)
        sid = str(z["seed_id"]) if "seed_id" in z.files else (seed_id or Path(path).parent.name)
        return cls(seed_id=sid, t0=float(z["t0"]), dt=float(z["dt"]), fs=float(z["fs"]) if "fs" in z.files else np.nan,
                   lbands=z["lbands"], spec=z["spec"], bands=z["bands"], rms=z["rms"], cov=z["cov"], flat=z["flat"],
                   peak=z["peak"], stats=stats, version=str(z["version"]) if "version" in z.files else "belham")


def _row_nanmedian(a: np.ndarray) -> np.ndarray:
    """np.nanmedian(a, axis=1), fast: rows without NaN (nearly all) use np.median, which is vectorised;
    np.nanmedian along an axis loops over rows in Python (~2 s for a 100 Hz day)."""
    out = np.full(a.shape[0], np.nan)
    gap = np.isnan(a).any(1)
    if (~gap).any():
        out[~gap] = np.median(a[~gap], axis=1)
    rows = np.flatnonzero(gap & ~np.isnan(a).all(1))
    if rows.size:
        out[rows] = np.nanmedian(a[rows], axis=1)
    return out


def _longest_runs(eq: np.ndarray) -> np.ndarray:
    """Per row of the boolean `eq` (x[i+1] == x[i]), the longest run of identical samples (= True run + 1)."""
    out = np.ones(eq.shape[0], np.int32)
    for r in np.flatnonzero(eq.any(1)):
        d = np.diff(np.r_[0, eq[r].astype(np.int8), 0])
        out[r] = int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max()) + 1
    return out


def compute_day(st, day=None, seed_id: str | None = None, dt: float = DT, mincov: float = MINCOV,
                spike_k: float = 50.0) -> DayFeatures | None:
    """Features of one channel-day from an obspy Stream (one channel; traces of another sampling rate than the
    first are dropped). `day` (anything UTCDateTime accepts) defaults to the UTC day of the first sample."""
    from obspy import UTCDateTime
    from flovopy.qc.spikes import find_spikes
    if not len(st):
        return None
    fs = float(st[0].stats.sampling_rate)
    traces = [tr for tr in st if tr.stats.sampling_rate == fs]
    seed_id = seed_id or traces[0].id
    if day is None:
        t = traces[0].stats.starttime
        day = UTCDateTime(t.year, t.month, t.day)
    day0 = UTCDateTime(day)
    day0 = UTCDateTime(day0.year, day0.month, day0.day)
    nbins = int(round(86400 / dt))
    L = int(round(dt * fs))
    if L < 4:
        raise ValueError(f"{seed_id}: {fs} Hz is too low for {dt}-s blocks")
    x = np.zeros(nbins * L, np.float64)
    m = np.zeros(nbins * L, bool)
    for tr in traces:            # place samples on the day grid (nearest sample)
        i0 = int(round((tr.stats.starttime - day0) * fs))
        a, z = max(i0, 0), min(i0 + tr.stats.npts, nbins * L)
        if z <= a:
            continue
        d = tr.data
        if np.ma.isMaskedArray(d):
            mm = ~np.ma.getmaskarray(d)[a - i0:z - i0]
            x[a:z][mm] = np.ma.getdata(d)[a - i0:z - i0][mm]
            m[a:z] |= mm
        else:
            x[a:z] = d[a - i0:z - i0]
            m[a:z] = True
    x = x.reshape(nbins, L)
    m = m.reshape(nbins, L)
    n = m.sum(1)
    cov = (n / L).astype(np.float32)
    lb = log_bands(fs)
    nb = named_bands(fs)
    rms = np.full((len(nb), nbins), np.nan, np.float32)
    spec = np.full((len(lb), nbins), np.nan, np.float16)
    stats = dict(mean=np.full(nbins, np.nan, np.float32), std=np.full(nbins, np.nan, np.float32),
                 absmax=np.full(nbins, np.nan, np.float32), n_at_max=np.zeros(nbins, np.int32),
                 const_run=np.zeros(nbins, np.int32), n_spikes=np.zeros(nbins, np.int16))
    peak = np.zeros(nbins, np.float32)
    flat = np.zeros(nbins, bool)
    have = n >= 2
    if have.any():
        xb, mb = x[have], m[have]
        mu = (xb * mb).sum(1) / mb.sum(1)
        dm = np.where(mb, xb - mu[:, None], 0.0)
        stats["mean"][have] = mu
        stats["std"][have] = np.sqrt((dm ** 2).sum(1) / mb.sum(1))
        big = np.where(mb, np.abs(xb), -1.0)
        amax = big.max(1)
        stats["absmax"][have] = amax
        stats["n_at_max"][have] = (big == amax[:, None]).sum(1)
        peak[have] = np.abs(dm).max(1)
        lo = np.where(mb, xb, np.inf).min(1)
        hi = np.where(mb, xb, -np.inf).max(1)
        flat[have] = (hi - lo) <= 1.0
        eq = (np.diff(xb, axis=1) == 0) & mb[:, 1:] & mb[:, :-1]
        stats["const_run"][have] = _longest_runs(eq)
        # spikes: only blocks with a candidate jump are searched sample by sample
        dx = np.where(mb[:, 1:] & mb[:, :-1], np.diff(xb, axis=1), np.nan)
        med = _row_nanmedian(dx)
        s = np.maximum(1.4826 * _row_nanmedian(np.abs(dx - med[:, None])), 1.0)
        cand = np.flatnonzero((np.nan_to_num(np.abs(dx)) > spike_k * s[:, None]).any(1))
        rows = np.flatnonzero(have)
        for r in cand:
            v = xb[r][mb[r]]
            stats["n_spikes"][rows[r]] = min(len(find_spikes(v, k=spike_k)), np.iinfo(np.int16).max)
    ok = cov >= mincov
    if ok.any():
        xb, mb = x[ok], m[ok]
        mu = (xb * mb).sum(1) / mb.sum(1)
        xb = np.where(mb, xb - mu[:, None], 0.0)
        w = np.hanning(L)
        X = np.fft.rfft(xb * w, axis=1)
        P = (np.abs(X) ** 2) / (np.sum(w ** 2) * L)    # sum over all bins (two-sided) = mean square
        P[:, 1:-1] *= 2                                 # one-sided
        P /= cov[ok][:, None]                           # zero-filled gaps
        f = np.fft.rfftfreq(L, 1 / fs)
        rms[:, ok] = band_rms(P, f, nb)
        spec[:, ok] = np.log10(band_rms(P, f, lb) + 1e-3).astype(np.float16)
    return DayFeatures(seed_id=seed_id, t0=float(day0.timestamp), dt=dt, fs=fs, lbands=lb, spec=spec, bands=nb,
                       rms=rms, cov=cov, flat=flat, peak=peak, stats=stats)


def sds_day_from_path(path) -> tuple[str, "object"]:
    """(seed_id, UTCDateTime day) from an SDS day-file name NET.STA.LOC.CHA.TYPE.YEAR.DOY."""
    from obspy import UTCDateTime
    b = os.path.basename(str(path)).split(".")
    if len(b) < 7:
        raise ValueError(f"not an SDS day-file name: {path}")
    return ".".join(b[:4]), UTCDateTime(year=int(b[5]), julday=int(b[6]))


def process_file(path, store_root, overwrite: bool = False) -> tuple[str, str]:
    """Features of one SDS day file, written to the store. Returns (path, status)."""
    import traceback
    from obspy import read
    from flovopy.features.store import FeatureStore
    try:
        sid, day = sds_day_from_path(path)
        out = FeatureStore(store_root).path(sid, day)
        if out.exists() and not overwrite:
            return str(path), "skip"
        st = read(str(path), format="MSEED")
        st = st.select(id=sid) or st
        feats = compute_day(st, day=day, seed_id=sid)
        if feats is None:
            return str(path), "empty"
        feats.save(out)
        return str(path), "ok"
    except Exception:
        return str(path), "ERR " + traceback.format_exc().strip().splitlines()[-1]
