"""Thunder: storm episodes of long, coherent, rumbling infrasound events.

Ported from the KSC thunder study (``studies/thunder/tlib.py``, ``detect.py``, ``classify.py``, 2026-12-18..23;
written up as ``13_thunder_paper``). Results at KSC: hours with lightning within 10 km detected 38/40, 10-20 km
15/21; quiet-hour false alarms 20/677 (3 %) on the BCHH2 array. It is a **storm** detector: per-flash detection
against GOES GLM is low (<= 5 %).

Thunder is a long (median ~6 s), multi-pulse rumble with a coda, coherent across nearby sensors and often above
15 Hz when close. Sonic booms are N-waves with no coda. Wind and single-sensor electrical noise are not coherent
between sensors. Engines and pumps put one narrow tone in the spectrum.

Two stages:

1. :func:`screen` (features only, fast, archive-wide): per pressure channel, blocks whose peak is at least
   ``crest_on`` times the hour's median block std; an hour with at least ``min_blocks`` such blocks is a
   ``thunder_candidate``. Cheap and unspecific: any impulsive source (explosions, door slams, rockfalls) passes.
2. :func:`process_window` (waveforms, for candidate hours): STA/LTA (0.1/10 s, >= 6) on the 1-40 Hz reference
   channel, confirmed on a second, physically separate sensor (ratio >= 4 within 0.15 s). Each trigger gets
   :func:`event_features`. :func:`thunder_like` then applies the KSC rule:

   ========================  ====================================================================
   pair_cc >= 0.8            coherent on two separate sensors (skipped when there is no second sensor)
   nwave_cc < 0.8            not a sonic-boom N-wave
   dur_s >= 3                envelope above 3x background for >= 3 s (crack + rumble)
   coda >= 0.2               energy 1-10 s after the peak >= 20 % of the first 0.5 s
   |peak_pa| >= 0.1 Pa       only when a sensitivity (counts/Pa) is given
   line_db < 12              no single narrow tone (engines, pumps)
   array gate (if any)       arr_cc >= 0.7 and 280 <= arr_vapp <= 420 m/s
   ========================  ====================================================================

   :func:`episodes`: >= 3 thunder-like triggers within 30 min form an episode (``thunder`` flag).
   ``close`` = hf_frac >= 0.5 (energy above 15 Hz survives: source within a few km).

Montserrat note: the MTB stations have one microphone each, so the confirming sensor must be the co-located
seismometer (``conf`` may be an ``HHZ`` id: ground-coupled thunder is coherent with the pressure) or none.
Without a second sensor the coherence test is skipped and false alarms will be higher than at KSC.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from flovopy.detectors.base import empty_flags, flags_from_mask

DETECTOR = "detectors.thunder"
RULE = dict(pair_cc=0.8, nwave_cc=0.8, dur_s=3.0, coda=0.2, peak=0.1, line_db=12.0)
ARR_GATE = dict(cc=0.7, vlo=280.0, vhi=420.0)
EPI_N, EPI_WIN = 3, 1800.0
NWAVE_T = 0.125   # SonicBAT boom N-wave duration (s)
DEFAULTS = dict(channels=("*.*.*.?D?",), crest_on=12.0, min_blocks=3, sites=None, sds_root=None, fs=100.0)


# --------------------------------------------------------------------------------------------- stage 1: screen
def screen(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    """Hours with impulsive pressure blocks (``thunder_candidate``); score = number of such blocks."""
    p = {**DEFAULTS, **params}
    out = []
    for sid in store.select(seed_ids if seed_ids is not None else list(p["channels"])):
        peak = store.series(sid, start, end, "peak")
        std = store.series(sid, start, end, "std")
        if peak is None:
            continue
        flat = store.series(sid, start, end, "flat").fillna(0).astype(bool)
        base = std.where(~flat).resample("1h").median().reindex(std.index, method="ffill")
        imp = (peak / base.replace(0, np.nan)) >= p["crest_on"]
        n = imp.resample("1h").sum()
        out.append(flags_from_mask(n >= p["min_blocks"], sid, "thunder_candidate", DETECTOR, score=n,
                                   step=pd.Timedelta("1h"), detail=f"blocks with peak >= {p['crest_on']:g} x hourly std"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()


# ------------------------------------------------------------------------------------------ waveform features
def bandpass(x, fs, f1, f2, order=4):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, [f1, min(f2, 0.45 * fs)], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def nwave_template(fs, T=NWAVE_T):
    t = np.arange(int(T * fs)) / fs
    return np.r_[np.zeros(int(0.05 * fs)), 1 - 2 * t / T, np.zeros(int(0.05 * fs))]


def envelope(x, fs, smooth=0.25):
    from scipy.signal import hilbert
    e = np.abs(hilbert(x))
    w = max(1, int(smooth * fs))
    return np.sqrt(np.convolve(e ** 2, np.ones(w) / w, mode="same"))


def line_db(seg, fs, t, f1=3.0, f2=40.0):
    """Narrow-line test: 10 log10(max R / median R) of R = PSD(0..10 s after onset) / PSD(-20..-1 s) in f1-f2 Hz.
    An engine or pump puts one tone >= 15 dB above the rest; thunder raises the whole band (< 10 dB)."""
    from scipy.signal import welch
    ev, nz = seg[(t >= 0) & (t < 10)], seg[(t >= -20) & (t < -1)]
    if len(ev) < 2 * fs or len(nz) < 2 * fs or np.isnan(ev).any() or np.isnan(nz).any():
        return np.nan
    n = int(2 * fs)
    f, Pe = welch(ev, fs, nperseg=n)
    _, Pn = welch(nz, fs, nperseg=n)
    k = (f >= f1) & (f <= min(f2, 0.45 * fs))
    R = Pe[k] / (Pn[k] + 1e-30)
    return float(10 * np.log10(R.max() / (np.median(R) + 1e-30)))


def event_features(x, fs, i0, pre=20.0, post=40.0, xlow=None, xseis=None) -> dict | None:
    """Features of a pressure event with onset at sample i0 of x (1-40 Hz band-passed, Pa or counts).
    xlow: the same channel in 0.5-1 Hz; xseis: a co-located vertical seismometer (1-40 Hz)."""
    a, b = int(i0 - pre * fs), int(i0 + post * fs)
    if a < 0 or b > len(x):
        return None
    seg = x[a:b]
    t = (np.arange(len(seg)) - pre * fs) / fs
    noise = np.nanmedian(np.abs(x[a:int(i0 - 1 * fs)])) * 1.4826 + 1e-12
    env = envelope(np.nan_to_num(seg), fs)
    nenv = np.nanmedian(env[t < -1])
    on = t >= -0.2
    pk_i = int(np.nanargmax(np.abs(np.where(on & (t < 3), seg, 0))))
    pk = float(seg[pk_i])
    apk = abs(pk)
    above = (env > 3 * nenv) & on                       # duration: envelope > 3x background, gaps < 3 s bridged
    idx = np.where(above)[0]
    dur = 0.0
    if len(idx):
        j0 = jl = idx[0]
        for j in idx[1:]:
            if (j - jl) / fs > 3.0:
                break
            jl = j
        dur = (jl - j0) / fs
    tp = t[pk_i]                                        # coda: energy 1-10 s after the peak / first 0.5 s
    e_head = np.nansum(seg[(t >= tp - .1) & (t < tp + .4)] ** 2)
    e_coda = np.nansum(seg[(t >= tp + 1) & (t < tp + 10)] ** 2)
    coda = e_coda / (e_head + 1e-20)
    e2 = envelope(np.nan_to_num(seg), fs, 0.1)          # multiplicity: separate envelope peaks within 15 s
    w = (t >= -0.2) & (t < 15)
    thr = 0.3 * np.nanmax(e2[w])
    pks = []
    for j in np.where(w)[0][1:-1]:
        if e2[j] >= thr and e2[j] >= e2[j - 1] and e2[j] > e2[j + 1]:
            if not pks or (j - pks[-1]) / fs >= 0.4:
                pks.append(j)
            elif e2[j] > e2[pks[-1]]:
                pks[-1] = j
    s2 = seg[(t >= -0.1) & (t < 1.9)]                   # first 2 s: spectral centroid, fraction above 15 Hz
    s2 = np.nan_to_num(s2 - np.nanmean(s2)) * np.hanning(len(s2))
    P = np.abs(np.fft.rfft(s2)) ** 2
    f = np.fft.rfftfreq(len(s2), 1 / fs)
    band = (f >= 1) & (f <= 40)
    fc = float(np.sum(f[band] * P[band]) / (np.sum(P[band]) + 1e-30))
    hf = float(np.sum(P[(f >= 15) & (f <= 40)]) / (np.sum(P[band]) + 1e-30))
    tpl = nwave_template(fs)                            # N-wave match around the peak
    tpl = (tpl - tpl.mean()) / np.linalg.norm(tpl - tpl.mean())
    w3 = seg[max(0, pk_i - int(.4 * fs)):pk_i + int(.4 * fs)]
    best = 0.0
    for k in range(0, len(w3) - len(tpl)):
        y = w3[k:k + len(tpl)]
        y = y - y.mean()
        ny = np.linalg.norm(y)
        if ny > 0:
            best = max(best, abs(float(np.dot(y, tpl) / ny)))
    out = dict(peak=pk, snr=apk / noise, dur_s=dur, coda=coda, nmult=len(pks), fc_hz=fc, hf_frac=hf, nwave_cc=best,
               line_db=line_db(seg, fs, t))
    if xlow is not None:
        lo = xlow[a:b]
        out["lf_ratio"] = float(np.nanmax(np.abs(lo[(t >= 0) & (t < 10)])) / (apk + 1e-12))
    if xseis is not None:
        sz = xseis[a:b]
        nz = np.nanmedian(np.abs(sz[t < -1])) * 1.4826 + 1e-15
        out["seis_snr"] = float(np.nanmax(np.abs(sz[(t >= -0.2) & (t < 3)])) / nz)
    return out


def triggers(x, fs, sta=0.1, lta=10.0, on=6.0, off=2.0, merge=2.0):
    """STA/LTA onsets (sample index, max ratio) on a filtered trace (NaN -> 0)."""
    from obspy.signal.trigger import classic_sta_lta, trigger_onset
    y = np.nan_to_num(x)
    cft = classic_sta_lta(y, int(sta * fs), int(lta * fs))
    cft[:int(lta * fs)] = 0
    out = []
    for s, e in trigger_onset(cft, on, off):
        if out and (s - out[-1][0]) / fs < merge:
            out[-1][1] = max(out[-1][1], cft[s:e + 1].max())
            continue
        out.append([int(s), float(cft[s:e + 1].max())])
    return out


def pair_coherence(r, c, fs, i0):
    """Max |normalised cc| over +-0.2 s between two 1-40 Hz traces on -0.2..+1.0 s around i0, in 2-20 Hz."""
    a, b = i0 - int(.2 * fs), i0 + int(1.0 * fs)
    L = int(.2 * fs)
    if a - L < 0 or b + L > len(r):
        return np.nan
    u = bandpass(np.nan_to_num(r[a - L:b + L]), fs, 2, 20)[L:-L]
    v0 = bandpass(np.nan_to_num(c[a - L:b + L]), fs, 2, 20)
    best = 0.0
    for lag in range(0, 2 * L + 1):
        v = v0[lag:lag + len(u)]
        best = max(best, abs(np.dot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30))
    return float(best)


def array_slowness(X, xy_m, fs, i0, win=(-0.2, 1.0), maxlag=0.15):
    """Plane-wave fit from pairwise cc lags of the (filtered) rows of X around sample i0. xy_m: (n, 2) element
    east/north coordinates (m). Returns baz (deg, direction the sound comes FROM), vapp (m/s), mean pair cc,
    rms lag residual (s)."""
    a, b = int(i0 + win[0] * fs), int(i0 + win[1] * fs)
    n = len(X)
    L = int(maxlag * fs)
    rows, lags, ccs = [], [], []
    seg = [X[k, a - L:b + L] for k in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = xy_m[j] - xy_m[i]
            if np.hypot(*d) < 2:
                continue
            u = seg[i][L:-L]
            if np.any(np.isnan(u)) or np.any(np.isnan(seg[j])):
                continue
            nu = np.linalg.norm(u)
            cc = np.array([np.dot(u, v) / (nu * np.linalg.norm(v) + 1e-30)
                           for v in (seg[j][L + lag:len(seg[j]) - L + lag] for lag in range(-L, L + 1))])
            k = int(np.argmax(cc))
            dk = 0.0
            if 0 < k < len(cc) - 1:
                den = cc[k - 1] - 2 * cc[k] + cc[k + 1]
                dk = 0.5 * (cc[k - 1] - cc[k + 1]) / den if den < 0 else 0.0
            rows.append(d)
            lags.append((k - L + dk) / fs)
            ccs.append(cc[k])
    if len(rows) < 2:
        return dict(baz=np.nan, vapp=np.nan, cc=np.nan, resid=np.nan)
    A, tau = np.array(rows), np.array(lags)
    s, *_ = np.linalg.lstsq(A, tau, rcond=None)
    smag = np.hypot(*s)
    baz = (np.degrees(np.arctan2(-s[0], -s[1])) + 360) % 360
    return dict(baz=float(baz), vapp=float(1 / smag) if smag > 0 else np.inf, cc=float(np.mean(ccs)),
                resid=float(np.sqrt(np.mean((A @ s - tau) ** 2))))


def _to_array(tr, t1, t2, fs):
    """Trace -> float array on [t1, t2) at fs (resampled if needed), NaN where missing."""
    tr = tr.copy()
    if abs(tr.stats.sampling_rate - fs) > 1e-6:
        tr.data = np.ma.filled(np.ma.asarray(tr.data, float), 0.0)
        if tr.stats.sampling_rate > fs:
            tr.filter("lowpass", freq=0.4 * fs, corners=6, zerophase=True)
        tr.resample(fs, no_filter=True)
    n = int(round((t2 - t1) * fs))
    out = np.full(n, np.nan)
    i0 = int(round((tr.stats.starttime - t1) * fs))
    d = np.ma.filled(np.ma.asarray(tr.data, float), np.nan)
    a, b = max(0, i0), min(n, i0 + len(d))
    if b > a:
        out[a:b] = d[a - i0:b - i0]
    return out


def process_window(ref, t1, t2, conf=None, seis=None, sensitivity=None, fs=100.0, pad=60.0) -> pd.DataFrame:
    """Triggers and features in [t1, t2) (obspy UTCDateTime). `ref`, `conf`, `seis`: obspy Traces covering
    [t1 - pad, t2 + pad] (conf: second pressure sensor, or a co-located seismometer; seis: vertical seismometer
    for seis_snr). `sensitivity`: counts per Pa of `ref` (gives peak_pa). One row per trigger."""
    a, b = t1 - pad, t2 + pad
    fs = min(fs, ref.stats.sampling_rate)
    X = _to_array(ref, a, b, fs)
    nan = np.isnan(X)
    r = bandpass(np.nan_to_num(X), fs, 1, min(40, 0.4 * fs))
    r[nan] = np.nan
    lo = bandpass(np.nan_to_num(X), fs, 0.5, 1.0)
    c = cft_c = z = None
    if conf is not None:
        C = _to_array(conf, a, b, fs)
        c = bandpass(np.nan_to_num(C), fs, 1, min(40, 0.4 * fs))
        c[np.isnan(C)] = np.nan
        from obspy.signal.trigger import classic_sta_lta
        cft_c = classic_sta_lta(np.nan_to_num(c), int(.1 * fs), int(10 * fs))
    if seis is not None:
        Z = _to_array(seis, a, b, fs)
        z = bandpass(np.nan_to_num(Z), fs, 1, min(40, 0.4 * fs))
        z[np.isnan(Z)] = np.nan
    rows = []
    for i0, ratio in triggers(r, fs):
        t = a + i0 / fs
        if t < t1 or t >= t2 or np.isnan(r[max(0, i0 - int(20 * fs)):i0 + int(40 * fs)]).mean() > 0.01:
            continue
        f = event_features(r, fs, i0, xlow=lo, xseis=z)
        if f is None:
            continue
        row = dict(time=pd.Timestamp(t.datetime), seed_id=ref.id, ratio=round(ratio, 1), **f)
        if c is not None:
            row["conf_ratio"] = float(cft_c[max(0, i0 - int(.15 * fs)):i0 + int(.15 * fs)].max())
            row["pair_cc"] = pair_coherence(r, c, fs, i0)
        if sensitivity:
            row["peak_pa"] = f["peak"] / sensitivity
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- stage 2: rules
def thunder_like(d: pd.DataFrame, rule=RULE, gate=ARR_GATE) -> pd.Series:
    """The KSC per-trigger rule. Tests whose feature is missing (no second sensor, no sensitivity, no array) pass."""
    ok = pd.Series(True, index=d.index)
    if "pair_cc" in d:
        ok &= ~(d.pair_cc < rule["pair_cc"])
    if "arr_cc" in d and gate and d.arr_cc.notna().any():
        ok &= (d.arr_cc >= gate["cc"]) & d.arr_vapp.between(gate["vlo"], gate["vhi"])
    if "peak_pa" in d:
        ok &= d.peak_pa.abs() >= rule["peak"]
    if "line_db" in d:
        ok &= ~(d.line_db >= rule["line_db"])
    return ok & (d.nwave_cc < rule["nwave_cc"]) & (d.dur_s >= rule["dur_s"]) & (d.coda >= rule["coda"])


def episodes(d: pd.DataFrame, n=EPI_N, win=EPI_WIN) -> pd.DataFrame:
    """Adds ``episode`` (-1 = none) to rows with TL True: chains with >= n TL inside any `win`-s window."""
    d = d.sort_values("time").reset_index(drop=True)
    d["episode"] = -1
    if not len(d) or not d.TL.any():
        return d
    t = ((pd.to_datetime(d.loc[d.TL, "time"]) - pd.Timestamp(0)) / pd.Timedelta("1s")).to_numpy(float)  # any unit
    idx = d.index[d.TL]
    keep = np.zeros(len(t), bool)
    j = 0
    for i in range(len(t)):
        while t[i] - t[j] > win:
            j += 1
        if i - j + 1 >= n:
            keep[j:i + 1] = True
    ep = np.full(len(t), -1)
    k, last = -1, -1e18
    for i in np.where(keep)[0]:
        if t[i] - last > win:
            k += 1
        ep[i] = k
        last = t[i]
    d.loc[idx, "episode"] = ep
    return d


def classify(trig: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(triggers with TL, episode, thunder, close columns; one row per episode)."""
    if not len(trig):
        return trig, pd.DataFrame(columns=["start", "end", "n", "n_close"])
    d = trig.copy()
    d["TL"] = thunder_like(d)
    d = episodes(d)
    d["thunder"] = d.episode >= 0
    d["close"] = d.thunder & (d.hf_frac >= 0.5)
    E = d[d.thunder].groupby("episode").agg(start=("time", "min"), end=("time", "max"), n=("time", "size"),
                                            n_close=("close", "sum"))
    return d, E


# ------------------------------------------------------------------------------------------------ interface
def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    """Stage 1 (``thunder_candidate`` hours). With ``sds_root`` and ``sites`` = {name: dict(ref=id, conf=id or None,
    seis=id or None, sensitivity=counts/Pa or None)}, stage 2 runs on each site's candidate hours and adds
    ``thunder`` flags (one per episode, from 60 s before its first to 60 s after its last thunder-like trigger)."""
    p = {**DEFAULTS, **params}
    cand = screen(store, start, end, seed_ids, **p)
    if not p["sds_root"] or not p["sites"]:
        return cand
    from obspy import UTCDateTime
    from obspy.clients.filesystem.sds import Client
    cl = Client(p["sds_root"])

    def get(sid, a, b):
        if not sid:
            return None
        n, s, l, c = sid.split(".")
        st = cl.get_waveforms(n, s, l, c, a, b)
        st.merge(method=1, fill_value=None)
        return st[0] if len(st) else None

    out = [cand]
    for name, site in p["sites"].items():
        hours = cand[cand.seed_id == site["ref"]]
        trig = []
        for a, b in zip(hours.start, hours.end):
            t1, t2 = UTCDateTime(a.to_pydatetime()), UTCDateTime(b.to_pydatetime())
            try:
                ref = get(site["ref"], t1 - 60, t2 + 60)
                if ref is None:
                    continue
                trig.append(process_window(ref, t1, t2, conf=get(site.get("conf"), t1 - 60, t2 + 60),
                                           seis=get(site.get("seis"), t1 - 60, t2 + 60),
                                           sensitivity=site.get("sensitivity"), fs=p["fs"]))
            except Exception as e:                                   # a gap or unreadable file: skip the hour
                print(f"thunder {name} {a}: {e}")
        trig = [t for t in trig if len(t)]
        if not trig:
            continue
        _, E = classify(pd.concat(trig, ignore_index=True))
        for r in E.itertuples():
            out.append(pd.DataFrame([dict(seed_id=site["ref"], start=r.start - pd.Timedelta("60s"),
                                          end=r.end + pd.Timedelta("60s"), flag="thunder", detector=DETECTOR,
                                          score=float(r.n), detail=f"{name}: {r.n} thunder-like triggers, "
                                                                   f"{r.n_close} close")]))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()
