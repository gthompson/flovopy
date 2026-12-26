"""Impulsive and emergent transients: short N-wave-like bursts (sonic booms, explosions) and long signals
that build up (rocket launches, jet aircraft, some lahar fronts).

Ported from KSC ``ksclib/src/ksclib/detectors.py`` (KSCRocketSeismology 836529b, 2026-12). The profile values
were chosen and checked in KSC ``07_ensemble_paper/06_launch_and_boom_detectors.ipynb`` against rocket
launches and booster-landing booms whose times are known. The profiles are named for the signal shape, not the
source: :data:`IMPULSIVE` was ``BOOM`` and :data:`EMERGENT` was ``LAUNCH``. The KSC event logic stays in ksclib:
event types, catalogue time windows, which networks to trust, and whether a detection may stand in for a
catalogue time.

Per trace (:func:`detect_trace`):

* a classic STA/LTA on the band-passed trace finds candidate triggers;
* each trigger is described by its 1-s RMS envelope: the signal-to-noise of the envelope peak, and the
  **duration** for which the envelope stays above a quarter of its peak (``dur_s``). For emergent signals this
  is measured on a running median of the envelope over the STA length, so one shock in the roar cannot cut it
  short. Impulsive bursts last about 1-3 s, emergent ones 15 s or more; the duration, not the STA/LTA ratio,
  decides the kind. An emergent signal must also build up (``lead_ratio`` < ``max_lead``): a boom followed by
  noise is long but starts at its peak;
* the onset is refined backwards from the trigger to where the envelope first rises above ``onset_k`` x the
  noise level, because a long STA triggers late on an emergent arrival. An impulsive onset is the first sample
  reaching a third of the burst's maximum.

:func:`detect_stream` runs one profile over every trace. :func:`detect_picks` runs both and marks impulsive
picks that fall inside an emergent detection on the same channel: the ignition pulse of a launch is as
impulsive as a boom at a nearby station. :func:`associate` turns several stations' picks into one event time:

* ``mode="origin"``: origin = onset - distance / c, from the largest group of stations agreeing within
  ``agree_s``; needs source-station distances (a known source such as a launch pad or a vent);
* ``mode="arrival"``: the ``window_s`` window with picks at the most stations, timed by the arrival at the
  nearest of them; for sources aloft (booms) or unlocated ones.

Pressure picks are preferred over seismic ones at a station that has both.

Archive scan (:func:`detect`, the flovopy detector interface), in the same pattern as ``detectors.thunder``:

1. candidate hours from the feature store: ``impulsive_candidate`` where a 10-s block's peak is at least
   ``crest_on`` x the hour's median block std; ``emergent_candidate`` where the band level rises at least
   ``rise_dex`` above its trailing background for at least ``rise_s``;
2. with ``sds_root``: :func:`detect_stream` on the waveforms of the candidate hours only;
3. picks within ``cluster_s`` of each other are grouped into one flag (``impulsive_transient`` /
   ``emergent_transient``): score = largest envelope SNR, detail = stations, median duration and lead ratio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import empty_flags, flags_from_mask

DETECTOR = "detectors.transient"
SOUND_SPEED = 343.0

# max_lead: emergent signals build up (KSC launches: first 3 s at a median 0.17 of the smoothed peak, 95 %
# below 1.5); an impulsive one starts at its peak (KSC landing booms: median 2.25, 95 % above 1.3); notebook 06
EMERGENT = dict(kind="emergent", band=(1.0, 20.0), sta=5.0, lta=120.0, on=3.0, off=1.5,
                min_dur_s=15.0, max_dur_s=np.inf, onset_k=4.0, min_env_snr=4.0, max_lead=1.5)
IMPULSIVE = dict(kind="impulsive", band=(1.0, 40.0), sta=0.1, lta=10.0, on=8.0, off=2.0,
                 min_dur_s=0.0, max_dur_s=6.0, onset_k=4.0, min_env_snr=8.0, max_lead=np.inf)
PROFILES = {"emergent": EMERGENT, "impulsive": IMPULSIVE}
PICK_COLUMNS = ["onset_s", "trigger_s", "ratio_max", "env_snr", "dur_s", "peak", "lead_ratio", "kind"]

SCAN_RUN_S = {"impulsive": 60.0, "emergent": 600.0}    # max_run_s for archive scans (see detect_trace)
DEFAULTS = dict(channels=("*.*.*.?D?", "*.*.*.?H?"), kinds=("impulsive", "emergent"),
                crest_on=12.0, rise_dex=0.5, rise_s=30.0, bg_minutes=30, bg_q=0.2,
                sds_root=None, pad_s=None, cluster_s=None, min_stations=1, params=None)


def _impulsive(p) -> bool:
    """Profiles with a short STA time onsets at the leading shock (KSC's ``boom`` kind included)."""
    return p["kind"] in ("impulsive", "boom") or (p["kind"] not in ("emergent", "launch") and p["sta"] <= 1.0)


def _bandpassed(tr, band):
    t = tr.copy()
    t.data = np.asarray(t.data, dtype=float)
    t.detrend("demean").taper(0.01)
    fs = t.stats.sampling_rate
    t.filter("bandpass", freqmin=band[0], freqmax=min(band[1], 0.45 * fs), corners=4, zerophase=False)
    return t


def rms_envelope(x, fs, win_s=1.0):
    """Centred running RMS over `win_s` seconds."""
    w = max(int(win_s * fs), 1)
    return np.sqrt(np.convolve(np.asarray(x, float) ** 2, np.ones(w) / w, "same"))


def median_envelope(env, fs, win_s):
    """Running median of an envelope over `win_s` s (computed at 10 Hz, interpolated back)."""
    from scipy.ndimage import median_filter
    step = max(int(fs / 10), 1)
    e = env[::step]
    m = median_filter(e, size=max(int(win_s * fs / step), 1), mode="nearest")
    return np.interp(np.arange(len(env)), np.arange(len(e)) * step, m)


def _run_start(e, k, thr, chunk=1024, limit=None):
    """First index of the run of samples above `thr` that ends at `k` (k itself if e[k-1] <= thr): the same as
    stepping back from k while e[i - 1] > thr. Searches back in growing chunks, so the cost is set by the run's
    length, not by the trace's."""
    stop = 0 if limit is None else max(k - limit, 0)
    hi = k
    while hi > stop:
        lo = max(hi - chunk, stop)
        below = np.flatnonzero(e[lo:hi] <= thr)
        if len(below):
            return int(lo + below[-1] + 1)
        hi, chunk = lo, chunk * 2
    return stop


def _run_end(e, k, thr, chunk=1024, limit=None):
    """Last index of the run of samples above `thr` that starts at `k` (stepping forward while e[i + 1] > thr)."""
    n = len(e) if limit is None else min(len(e), k + limit + 1)
    lo = k + 1
    while lo < n:
        hi = min(lo + chunk, n)
        below = np.flatnonzero(e[lo:hi] <= thr)
        if len(below):
            return int(lo + below[0] - 1)
        lo, chunk = hi, chunk * 2
    return n - 1


def _first_peak_lag(seg, fs):
    """Lag (s) from the start of `seg` to its first sample reaching a third of its absolute maximum."""
    if not len(seg):
        return 0.0
    a = np.abs(seg)
    i = int(np.argmax(a >= a.max() / 3))
    return i / fs


def is_pressure(seed_id: str) -> bool:
    cha = seed_id.split(".")[-1]
    return len(cha) == 3 and cha[1] == "D"


def detect_trace(tr, t0, search=(-300.0, 300.0), noise=(-600.0, -300.0), params=EMERGENT) -> pd.DataFrame:
    """Triggers of one trace in `search` (s relative to `t0`; None = the whole trace) that pass the profile's
    tests.

    Columns: onset_s (refined), trigger_s, ratio_max, env_snr, dur_s, peak (filtered amplitude), lead_ratio,
    kind. The noise level is the median 1-s RMS in `noise`. If fewer than 60 s of that window are clear of the
    trace edges, it is taken over the trace outside `search`, then over the whole trace. The median ignores a
    short event even when the event is inside.
    """
    from obspy import UTCDateTime
    from obspy.signal.trigger import classic_sta_lta, trigger_onset
    p = params
    search = (-np.inf, np.inf) if search is None else search
    noise = (np.inf, np.inf) if noise is None else noise
    t = _bandpassed(tr, p["band"])
    fs = t.stats.sampling_rate
    ns, nl = int(p["sta"] * fs), int(p["lta"] * fs)
    x = t.data
    if len(x) < 2 * nl or not np.any(x):
        return pd.DataFrame(columns=PICK_COLUMNS)
    tt = t.times(reftime=UTCDateTime(t0))
    cft = classic_sta_lta(x, ns, nl)
    cft[:nl] = 0
    cft = np.where((tt >= search[0]) & (tt <= search[1]), cft, 0)
    env = rms_envelope(x, fs)
    envd = median_envelope(env, fs, p["sta"]) if p["sta"] > 1.0 else env
    edge = max(p["lta"], 20.0)
    clear = (tt >= tt[0] + edge) & (tt <= tt[-1] - edge)
    nm = clear & (tt >= noise[0]) & (tt < noise[1])
    if nm.sum() < 60 * fs:
        nm = clear & ((tt < search[0]) | (tt > search[1]))
    if nm.sum() < 60 * fs:
        nm = clear
    nz = float(np.median(env[nm])) if nm.any() else float(np.median(env))
    if nz <= 0:
        return pd.DataFrame(columns=PICK_COLUMNS)
    # max_run_s (optional): how far the duration and onset searches may run from the peak. Without it (KSC) they
    # run to the trace ends, which costs hours of samples per trigger on long, noisy traces. Archive scans set it
    # above max_dur_s / min_dur_s, so it changes no keep-or-drop decision, only far-back onsets and peaks.
    lim = int(p["max_run_s"] * fs) if p.get("max_run_s") else None
    rows = []
    for a, b in trigger_onset(cft, p["on"], p["off"]):
        # envelope peak from the trigger to 2 STA lengths after it ends
        b2 = min(b + 2 * ns + int(fs), len(x) - 1)
        k = a + int(np.argmax(env[a:b2 + 1]))
        pk = env[k]
        # duration above a quarter of the peak, contiguous around the peak (on the smoothed envelope for
        # emergent profiles, so one shock in the roar cannot set the peak and cut the duration short)
        ed = env if p["sta"] <= 1.0 else envd
        kd = a + int(np.argmax(ed[a:b2 + 1]))
        thr = max(ed[kd] / 4, 2 * nz)
        lo = _run_start(ed, kd, thr, limit=lim)
        hi = _run_end(ed, kd, thr, limit=lim)
        dur = (hi - lo) / fs
        if pk / nz < p["min_env_snr"] or not p["min_dur_s"] <= dur <= p["max_dur_s"]:
            continue                      # fails the tests below anyway; skip the onset search
        # onset: walk back from the peak to where the envelope first exceeds onset_k x noise
        j = _run_start(env, k, p["onset_k"] * nz, limit=lim)
        if _impulsive(p):
            # the leading shock: first sample after j reaching a third of the burst's maximum
            onset = tt[j] + _first_peak_lag(x[j:min(k + int(fs), len(x))], fs)
        else:
            onset = tt[j] - 0.5           # the 1-s RMS is centred: the arrival is half a window earlier
        # build-up: the 1-s envelope in the first 3 s after the onset against the smoothed envelope's peak
        lead = float(env[j:min(j + int(3 * fs), len(env))].max() / ed[kd]) if ed[kd] > 0 else np.nan
        rows.append(dict(onset_s=float(onset), trigger_s=float(tt[a]), ratio_max=float(cft[a:b + 1].max()),
                         env_snr=float(pk / nz), dur_s=float(dur), peak=float(np.abs(x[lo:hi + 1]).max()),
                         lead_ratio=lead, kind=p["kind"]))
    d = pd.DataFrame(rows, columns=PICK_COLUMNS)
    return d[(d.env_snr >= p["min_env_snr"]) & (d.dur_s >= p["min_dur_s"]) & (d.dur_s <= p["max_dur_s"])
             & ~(d.lead_ratio > p.get("max_lead", np.inf))]


def detect_stream(st, t0, distances: dict | None = None, kind="emergent", search=(-300.0, 300.0),
                  noise=(-600.0, -300.0), params=None) -> pd.DataFrame:
    """All triggers of one profile on every trace of `st`; `distances` maps station -> km (optional)."""
    p = params or PROFILES[kind]
    distances = distances or {}
    out = []
    for tr in st:
        d = detect_trace(tr, t0, search, noise, p)
        if len(d):
            d.insert(0, "seed_id", tr.id)
            d.insert(1, "station", tr.stats.station)
            d.insert(2, "distance_km", distances.get(tr.stats.station, np.nan))
            out.append(d)
    if not out:
        return pd.DataFrame(columns=["seed_id", "station", "distance_km"] + PICK_COLUMNS + ["pressure"])
    d = pd.concat(out, ignore_index=True)
    d["pressure"] = d.seed_id.map(is_pressure)
    return d


def detect_picks(st, t0, distances: dict | None = None, search=(-300.0, 300.0), noise=(-600.0, -300.0),
                 guard_s=5.0, emergent=EMERGENT, impulsive=IMPULSIVE) -> pd.DataFrame:
    """Emergent and impulsive picks on every channel. An impulsive pick inside an emergent detection on the same
    channel (from ``guard_s`` before its onset to ``guard_s`` after its envelope ends) belongs to it (KSC: a
    launch's ignition or crackle, not a boom): it is kept with ``in_emergent=True`` and ignored by
    :func:`associate`."""
    em = detect_stream(st, t0, distances, search=search, noise=noise, params=emergent)
    im = detect_stream(st, t0, distances, search=search, noise=noise, params=impulsive)
    im["in_emergent"] = inside_emergent(im, em, guard_s)
    em["in_emergent"] = False
    return pd.concat([d for d in (em, im) if len(d)], ignore_index=True) if len(em) or len(im) else im


def inside_emergent(im: pd.DataFrame, em: pd.DataFrame, guard_s=5.0) -> np.ndarray:
    """For each impulsive pick: whether it falls inside an emergent pick of the same channel (+- `guard_s`)."""
    out = np.zeros(len(im), bool)
    for i, (sid, t) in enumerate(zip(im.seed_id, im.onset_s)):
        e = em[em.seed_id == sid]
        out[i] = bool(((t >= e.onset_s - guard_s) & (t <= e.onset_s + e.dur_s + guard_s)).any())
    return out


def _per_station(picks):
    """Per station: its pressure channels if it has a pick on one, else its seismic channels (a seismic-only
    station is not dropped because another station has a pressure pick)."""
    has_p = picks.groupby("station").pressure.transform("any")
    return picks[picks.pressure.astype(bool) | ~has_p.astype(bool)]


def associate(picks: pd.DataFrame, kind="emergent", mode=None, c=SOUND_SPEED, agree_s=3.0, window_s=15.0,
              origin_window=None, trusted_networks=()) -> dict:
    """Event time (s relative to t0) from per-channel picks of one `kind`; {} if none.

    `mode` "origin" (default for emergent): origin = onset - r/c (r from ``distance_km``), the largest group of
    stations agreeing within `agree_s`; groups are ranked by stations of `trusted_networks`, then those with
    pressure, then all stations, then pressure stations, then the strongest pick (KSC ranking; the user's rule
    of 2026-11-28 there, with network 1R trusted). Within the group, each station's earliest origin, and their median.
    `mode` "arrival" (default otherwise): the `window_s` window with picks at the most stations (then the
    strongest pick); the event time is the arrival at the nearest station (or the earliest, without distances).
    """
    if picks is None or picks.empty:
        return {}
    picks = picks[picks.kind == kind]
    for col in ("in_emergent", "in_launch"):
        if col in picks:
            picks = picks[~picks[col].astype(bool)]
    if picks.empty:
        return {}
    mode = mode or ("origin" if kind in ("emergent", "launch") else "arrival")
    g = _per_station(picks).reset_index(drop=True)
    trusted_networks = set(trusted_networks)
    if mode == "origin":
        g = g.assign(origin_s=g.onset_s - g.distance_km.astype(float) * 1000.0 / c)
        g = g[np.isfinite(g.origin_s)]
        if origin_window is not None:
            g = g[(g.origin_s >= origin_window[0]) & (g.origin_s <= origin_window[1])]
        g = g.reset_index(drop=True)
        if g.empty:
            return {}
        x = g.origin_s.to_numpy()
        groups = [np.abs(x - xi) <= agree_s for xi in x]
        trusted = g.seed_id.str.split(".").str[0].isin(trusted_networks)
        pres = g.pressure.astype(bool)
        best = max(groups, key=lambda m: (g.station[m & trusted].nunique(), g.station[m & trusted & pres].nunique(),
                                          g.station[m].nunique(), g.station[m & pres].nunique(),
                                          g.env_snr[m].max(), m.sum()))
        sel = g[best]
        per = sel.sort_values("origin_s").groupby("station").first()
        t = float(np.median(per.origin_s))
        net = per.seed_id.str.split(".").str[0]
        tr_ = per[net.isin(trusted_networks)]
        return dict(kind=kind, mode="origin", time_s=t, n_stations=int(len(per)), n_channels=int(len(sel)),
                    mad_s=float(np.median(np.abs(per.origin_s - t))) if len(per) > 1 else np.nan,
                    nearest_km=float(per.distance_km.min()),
                    nearest_trusted_km=float(tr_.distance_km.min()) if len(tr_) else np.nan,
                    env_snr=float(sel.env_snr.max()), dur_s=float(sel.dur_s.median()),
                    stations=",".join(per.index), networks=",".join(sorted(set(net))),
                    basis="pressure" if per.pressure.astype(bool).any() else "seismic")
    x = g.onset_s.to_numpy()
    groups = [(x >= xi) & (x <= xi + window_s) for xi in x]
    best = max(groups, key=lambda m: (g.station[m].nunique(), g.env_snr[m].max()))
    sel = g[best].sort_values("env_snr", ascending=False).groupby("station").first().reset_index()
    near = sel.sort_values(["distance_km", "onset_s"]).iloc[0]
    return dict(kind=kind, mode="arrival", time_s=float(near.onset_s), n_stations=int(len(sel)),
                n_channels=int(g[g.station.isin(sel.station)].shape[0]),
                spread_s=float(sel.onset_s.max() - sel.onset_s.min()), nearest_km=float(near.distance_km),
                env_snr=float(sel.env_snr.max()), dur_s=float(sel.dur_s.median()),
                stations=",".join(sel.station))


# --------------------------------------------------------------------------------------------- archive scan
def candidates(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    """Stage 1 from the feature store: ``impulsive_candidate`` hours (score = blocks with peak >= ``crest_on`` x
    the hour's median block std) and ``emergent_candidate`` hours (score = longest rise in s of the band level
    by at least ``rise_dex`` over its trailing ``bg_minutes`` ``bg_q`` quantile)."""
    p = {**DEFAULTS, **params}
    prof = {**PROFILES, **(p["params"] or {})}
    out = []
    for sid in store.select(seed_ids if seed_ids is not None else list(p["channels"])):
        if "impulsive" in p["kinds"]:
            peak = store.series(sid, start, end, "peak")
            std = store.series(sid, start, end, "std")
            if peak is not None and std is not None and std.notna().any():
                flat = store.series(sid, start, end, "flat").fillna(0).astype(bool)
                base = std.where(~flat).resample("1h").median().reindex(std.index, method="ffill")
                n = ((peak / base.replace(0, np.nan)) >= p["crest_on"]).resample("1h").sum()
                out.append(flags_from_mask(n >= 1, sid, "impulsive_candidate", DETECTOR, score=n,
                                           step=pd.Timedelta("1h"),
                                           detail=f"blocks with peak >= {p['crest_on']:g} x hourly std"))
        if "emergent" in p["kinds"]:
            x = store.band_level(sid, start, end, *prof["emergent"]["band"])
            if x is not None and x.notna().sum() > 2 * p["bg_minutes"] * 6:
                w = int(p["bg_minutes"] * 6)
                bg = x.rolling(w, min_periods=w // 2).quantile(p["bg_q"]).shift(1)
                up = (x - bg) >= p["rise_dex"]
                run = up.groupby((~up).cumsum()).cumsum() * 10.0          # seconds of the current rise
                longest = run.resample("1h").max()
                out.append(flags_from_mask(longest >= p["rise_s"], sid, "emergent_candidate", DETECTOR,
                                           score=longest, step=pd.Timedelta("1h"),
                                           detail=f"band level >= {p['rise_dex']:g} dex over background (s)"))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()


def _windows(cand: pd.DataFrame, kind: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Candidate hours of one kind on any channel, merged into contiguous windows."""
    c = cand[cand.flag == f"{kind}_candidate"].sort_values("start")
    out = []
    for a, b in zip(c.start, c.end):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def cluster(picks: pd.DataFrame, gap_s: float) -> list[pd.DataFrame]:
    """Picks (sorted by onset) split wherever consecutive onsets are more than `gap_s` apart."""
    if picks.empty:
        return []
    p = picks.sort_values("onset_s").reset_index(drop=True)
    k = (p.onset_s.diff() > gap_s).cumsum()
    return [g for _, g in p.groupby(k)]


def detect(store, start, end, seed_ids=None, **params) -> pd.DataFrame:
    """Stage 1 (candidate hours). With ``sds_root``, stage 2 reads the waveforms of each candidate window (plus
    ``pad_s``, default the profile's LTA + 60 s, on both sides), runs :func:`detect_picks`, and adds one
    ``impulsive_transient`` / ``emergent_transient`` flag per cluster of picks (``cluster_s``, default 15 s for
    impulsive and 120 s for emergent) seen at ``min_stations`` or more stations. The flag's seed_id is the
    channel for one station, else ``NET.*.*.*``."""
    p = {**DEFAULTS, **params}
    prof = {**PROFILES, **(p["params"] or {})}
    cand = candidates(store, start, end, seed_ids, **p)
    if not p["sds_root"] or cand.empty:
        return cand
    from obspy import Stream, UTCDateTime
    from obspy.clients.filesystem.sds import Client
    cl = Client(p["sds_root"])
    ids = sorted(set(store.select(seed_ids if seed_ids is not None else list(p["channels"]))))
    out = [cand]
    prof = {k: {"max_run_s": SCAN_RUN_S.get(k), **v} for k, v in prof.items()}
    for kind in p["kinds"]:
        pr = prof[kind]
        pad = p["pad_s"] if p["pad_s"] is not None else pr["lta"] + 60.0
        gap = p["cluster_s"] if p["cluster_s"] is not None else (15.0 if kind == "impulsive" else 120.0)
        for a, b in _windows(cand, kind):
            t1, t2 = UTCDateTime(a.to_pydatetime()), UTCDateTime(b.to_pydatetime())
            st = Stream()
            for sid in ids:
                n, s, l, ch = sid.split(".")
                try:
                    st += cl.get_waveforms(n, s, l, ch, t1 - pad, t2 + pad)
                except Exception as e:                       # unreadable file: skip the channel
                    print(f"transient {sid} {a}: {e}")
            st.merge(method=1, fill_value=0)
            if not len(st):
                continue
            picks = detect_stream(st, t1, None, search=(0.0, t2 - t1), noise=None, params=pr)
            if kind == "impulsive" and len(picks):        # impulsive picks inside emergent signals belong to them
                em = detect_stream(st, t1, None, search=(0.0, t2 - t1), noise=None, params=prof["emergent"])
                picks = picks[~inside_emergent(picks, em)]
            for g in cluster(picks, gap):
                g = _per_station(g)
                stas = sorted(g.station.unique())
                if len(stas) < p["min_stations"]:
                    continue
                t0 = pd.Timestamp(t1.datetime)
                sid = g.seed_id.iloc[0] if len(stas) == 1 else g.seed_id.iloc[0].split(".")[0] + ".*.*.*"
                out.append(pd.DataFrame([dict(
                    seed_id=sid, start=t0 + pd.to_timedelta(g.onset_s.min(), "s"),
                    end=t0 + pd.to_timedelta((g.onset_s + g.dur_s).max(), "s"),
                    flag=f"{kind}_transient", detector=DETECTOR, score=float(g.env_snr.max()),
                    detail=f"{len(stas)} stations ({','.join(stas)}), dur {g.dur_s.median():.1f} s, "
                           f"lead {g.lead_ratio.median():.2f}")]))
    out = [o for o in out if len(o)]
    return pd.concat(out, ignore_index=True) if out else empty_flags()
