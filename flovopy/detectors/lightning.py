"""Lightning: ground truth from GOES GLM, and a test for electrical pickup of lightning in the waveforms.

Ported from the KSC thunder study (``studies/thunder/glm.py`` and ``emspikes.py``, 2026-12-21/23).

* :func:`glm_flashes`: Geostationary Lightning Mapper (GLM-L2-LCFA) flashes within ``rmax_km`` of a point, from
  the public NOAA Open Data buckets on AWS (anonymous HTTPS). GOES-16 (GOES-East) to 2025-04-06, then GOES-19.
  Montserrat and KSC are both in the GOES-East view. Downloaded ``.nc`` files are untrusted data: they go to a
  scratch directory, are read as data only (netCDF4, optional dependency) and deleted. GLM is a storm-scale
  reference: its flashes are dense and coarse (~8-14 km pixels), so it cannot check single strokes.
* :func:`pickup_stack`: electrical pickup gives a jump in the data at a flash onset (lag 0), while thunder
  arrives distance / 0.34 s later. The test is a superposed-epoch stack of |high-passed data| on flash onsets,
  each flash window normalised by its own -2..-0.5 s median. Time-shifted controls give the chance level.

KSC MERLIN C-G strokes (~60 m) are the better ground truth there, but are downloaded by hand (CAPTCHA), and
they do not cover Montserrat.
"""
from __future__ import annotations

import os
import re
import tempfile
import threading
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

GLM_COLUMNS = ["t_first", "t_last", "lat", "lon", "dist_km", "baz", "energy_J", "area_m2"]
_NC_LOCK = threading.Lock()       # netCDF4/HDF5 is not thread-safe; downloads stay parallel


def _bucket(t: pd.Timestamp) -> str:
    return "noaa-goes19" if t >= pd.Timestamp("2025-04-07") else "noaa-goes16"


def _keys(t: pd.Timestamp):
    b = _bucket(t)
    prefix = f"GLM-L2-LCFA/{t.year}/{t.dayofyear:03d}/{t.hour:02d}/"
    url = f"https://{b}.s3.amazonaws.com/?list-type=2&prefix={prefix}"
    out, tok = [], None
    while True:
        u = url + (f"&continuation-token={urllib.parse.quote(tok)}" if tok else "")
        x = urllib.request.urlopen(u, timeout=60).read().decode()
        out += re.findall(r"<Key>([^<]+\.nc)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            break
        tok = m.group(1)
    return b, out


def _one(args):
    import netCDF4
    b, k, lat0, lon0, rmax, tmp = args
    fn = os.path.join(tmp, os.path.basename(k))
    try:
        urllib.request.urlretrieve(f"https://{b}.s3.amazonaws.com/{k}", fn)
        with _NC_LOCK, netCDF4.Dataset(fn) as d:
            lat = d["flash_lat"][:].astype(float)
            lon = d["flash_lon"][:].astype(float)
            if lat.size == 0:
                return None
            v = d["flash_time_offset_of_first_event"]
            t0 = netCDF4.num2date(v[:], v.units, only_use_cftime_datetimes=False)
            v2 = d["flash_time_offset_of_last_event"]
            t1 = netCDF4.num2date(v2[:], v2.units, only_use_cftime_datetimes=False)
            e = d["flash_energy"][:].astype(float)
            ar = d["flash_area"][:].astype(float)
        dx = (lon - lon0) * 111.195 * np.cos(np.radians(lat0))
        dy = (lat - lat0) * 111.195
        r = np.hypot(dx, dy)
        keep = r <= rmax
        if not keep.any():
            return None
        return pd.DataFrame(dict(t_first=pd.to_datetime([str(x) for x in np.asarray(t0)[keep]]),
                                 t_last=pd.to_datetime([str(x) for x in np.asarray(t1)[keep]]),
                                 lat=lat[keep], lon=lon[keep], dist_km=r[keep],
                                 baz=(np.degrees(np.arctan2(dx[keep], dy[keep])) + 360) % 360,
                                 energy_J=e[keep], area_m2=ar[keep]))
    except Exception as ex:                                   # one bad file must not stop the hour
        print("GLM", k, ex)
        return None
    finally:
        if os.path.exists(fn):
            os.remove(fn)


def glm_flashes(start, hours: int, lat0: float, lon0: float, rmax_km: float = 60.0, cache_dir=None,
                threads: int = 16) -> pd.DataFrame:
    """GLM flashes within `rmax_km` of (lat0, lon0) in [start, start + hours). Cached as TSV per request in
    `cache_dir` (if given)."""
    import concurrent.futures as cf
    t = pd.Timestamp(start).floor("h")
    fn = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        fn = os.path.join(cache_dir, f"glm_{t:%Y%m%d%H}_{hours}h_{lat0:.3f}_{lon0:.3f}_{rmax_km:g}km.tsv")
        if os.path.exists(fn):
            return pd.read_csv(fn, sep="\t", parse_dates=["t_first", "t_last"])
    tmp = tempfile.mkdtemp(prefix="glm_nc_")
    ks = []
    for h in range(hours):
        b, k = _keys(t + pd.Timedelta(hours=h))
        ks += [(b, x, lat0, lon0, rmax_km, tmp) for x in k]
    with cf.ThreadPoolExecutor(threads) as ex:
        parts = [p for p in ex.map(_one, ks) if p is not None]
    try:
        os.rmdir(tmp)
    except OSError:
        pass
    d = pd.concat(parts).sort_values("t_first") if parts else pd.DataFrame(columns=GLM_COLUMNS)
    if fn:
        d.to_csv(fn, sep="\t", index=False, float_format="%.5g")
    return d


def pickup_stack(tr, onsets, highpass: float = 5.0, pre: float = 2.0, post: float = 2.0,
                 controls=(-37.0, 53.0, 91.0)) -> dict:
    """Superposed-epoch test for electrical pickup at flash onsets (KSC emspikes.stack).

    tr: obspy Trace (raw or calibrated); onsets: flash onset times (anything UTCDateTime accepts).
    Each window is |high-passed data| / its own median over -2..-0.5 s. Returns the median ratio at |lag| < 0.1 s,
    the fractions of flashes above 20x and 50x there, and the same median for windows shifted by `controls` s."""
    from obspy import UTCDateTime
    x = tr.copy()
    x.data = np.ma.filled(np.ma.asarray(x.data, float), 0.0)
    x.detrend("demean")
    x.filter("highpass", freq=highpass, corners=4, zerophase=True)
    fs = x.stats.sampling_rate
    y = np.abs(x.data)

    def ratios(shift):
        out = []
        for t in onsets:
            i = int(round((UTCDateTime(t) + shift - x.stats.starttime) * fs))
            a, b = i - int(pre * fs), i + int(post * fs)
            if a < 0 or b > len(y):
                continue
            w = y[a:b]
            lag = (np.arange(len(w)) - pre * fs) / fs
            ref = np.median(w[(lag >= -2) & (lag < -0.5)])
            if ref > 0:
                out.append(w[np.abs(lag) < 0.1].max() / ref)
        return np.array(out)

    r = ratios(0.0)
    ctl = [ratios(s) for s in controls]
    return dict(n=len(r), median_ratio=float(np.median(r)) if len(r) else np.nan,
                frac_20x=float((r > 20).mean()) if len(r) else np.nan,
                frac_50x=float((r > 50).mean()) if len(r) else np.nan,
                control_median=float(np.median(np.concatenate(ctl))) if any(len(c) for c in ctl) else np.nan)
