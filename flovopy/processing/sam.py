# =============================================================================
# Standard library
# =============================================================================
import os
import glob
import fnmatch
import math
import struct
import re
import warnings
import copy
#import argparse

# =============================================================================
# Scientific Python stack
# =============================================================================
import numpy as np
import pandas as pd

# =============================================================================
# Plotting
# =============================================================================
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# =============================================================================
# ObsPy
# =============================================================================
from obspy.core import Stream, Trace, UTCDateTime
#from obspy.clients.fdsn import Client
from obspy.geodetics.base import gps2dist_azimuth

# =============================================================================
# flovopy core utilities
# =============================================================================
from flovopy.core.trace_utils import sanitize_stream
from flovopy.legacy.suds.vdap import fix_legacy_vdap_id  

# =============================================================================
# flovopy physics (magnitude & energy conversions)
# =============================================================================
from flovopy.core.physics import (
    magnitude2Eseismic, Eseismic2magnitude, # magnitude & energy conversions
    geom_spread_amp, inelastic_amp, total_amp_correction, # amplitude corrections
    geom_spread_energy, inelastic_energy, total_energy_correction, # energy corrections
)

class SAM:

    def __init__(self, dataframes=None, stream=None, sampling_interval=60.0,
                 filter=(0.5, 18.0), bands=None, corners=4, despike=False,
                 verbose=False, align="utc"):
        """Compute UTC-aligned, NaN-aware window metrics from waveform samples.

        ``rms`` is population STD of signed samples (demeaned RMS).
        Other base amplitude metrics operate on absolute values.
        ``coverage`` is the fraction of observed, finite samples in a window.
        ``align='start'`` anchors windows at each trace start, useful for events.
        Filtering operates on contiguous finite runs, never across data gaps.
        """
        self.dataframes = {}
        if isinstance(dataframes, dict):
            self.dataframes = {k: v.copy(deep=True) for k, v in dataframes.items()
                               if isinstance(v, pd.DataFrame)}
            if self.dataframes:
                return
        if stream is None:
            return
        if not isinstance(stream, Stream):
            raise TypeError("stream must be an ObsPy Stream")
        if sampling_interval < 1:
            raise ValueError("sampling_interval must be at least 1 second")
        if align not in ("utc", "start"):
            raise ValueError("align must be 'utc' or 'start'")
        if bands is None:
            bands = {'VLP': (0.02, 0.2), 'LP': (0.5, 4.), 'VT': (4., 18.)}
        if filter is not None and not (0 < filter[0] < filter[1]):
            raise ValueError("filter must be (positive_low, higher_high) or None")
        for name, limits in bands.items():
            if not (0 < limits[0] < limits[1]):
                raise ValueError(f"Invalid frequency band {name}: {limits}")
        self._validate_units(stream)
        for tr in stream:
            fs = float(tr.stats.sampling_rate)
            if fs <= 0:
                raise ValueError(f"{tr.id}: invalid sampling rate {fs}")
            if fs * sampling_interval < 1:
                raise ValueError(f"{tr.id}: sampling interval shorter than a sample")
            raw = np.ma.asarray(tr.data, dtype=float)
            x = np.asarray(raw.filled(np.nan), dtype=float).copy()
            x[~np.isfinite(x)] = np.nan
            observed = np.isfinite(x)
            if not observed.any():
                continue
            if despike:
                raise NotImplementedError("despike with gap-aware metrics requires an explicit preprocessing step")
            # Use a stable reference; preserve the observed mask for coverage.
            x = x - np.nanmean(x)
            start = float(tr.stats.starttime.timestamp)
            period = float(sampling_interval)
            anchor = 0.0 if align == 'utc' else start
            indices = np.floor((start + np.arange(len(x)) / fs - anchor) / period + 1e-10).astype(np.int64)
            first, last = int(indices.min()), int(indices.max())
            nwin = last - first + 1
            if nwin > 10_000_000:
                raise ValueError(f"{tr.id}: unreasonable number of windows")
            bins = indices - first
            timestamps = anchor + (first + np.arange(nwin)) * period
            expected = fs * period
            if not np.isclose(expected, round(expected), rtol=0, atol=1e-6):
                raise ValueError(f"{tr.id}: window duration * sampling rate must be integer")
            expected = int(round(expected))
            valid_counts = np.bincount(bins[observed], minlength=nwin)
            # Partial windows count unobserved samples as missing.
            coverage = np.minimum(valid_counts / expected, 1.0)
            df = pd.DataFrame({'time': timestamps, 'coverage': coverage})
            primary = self._filter_valid_runs(x, fs, filter, corners, tr.id, verbose)
            self._window_statistics(df, primary, bins, nwin)
            for name, limits in bands.items():
                if filter is not None and tuple(limits) == tuple(filter):
                    band_data = primary
                else:
                    band_data = self._filter_valid_runs(x, fs, limits, corners, tr.id, verbose)
                df[name] = self._window_abs_mean(band_data, bins, nwin)
            if 'LP' in df and 'VT' in df:
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = np.log2(df['VT'] / df['LP'])
                df['fratio'] = ratio.replace([np.inf, -np.inf], np.nan)
            if tr.id in self.dataframes:
                # Multiple segments may overlap; do not silently overwrite.
                raise ValueError(f"{tr.id}: multiple traces with same ID; merge/resolve overlaps before SAM calculation")
            self.dataframes[tr.id] = df

    def _validate_units(self, stream):
        expected = {'VSAM': {'M/S'}, 'DSAM': {'M'}, 'VSEM': {'M/S'}}.get(type(self).__name__)
        for tr in stream:
            unit = str(tr.stats.get('units', '')).strip().upper()
            if expected is not None and unit not in expected:
                raise ValueError(f"{type(self).__name__} requires calibrated units {sorted(expected)}; "
                                 f"trace {tr.id} has units={unit or '<missing>'}. "
                                 "Floating-point dtype or channel code cannot establish physical units.")
            if type(self).__name__ == 'RSAM' and unit not in ('', 'COUNTS', 'COUNT'):
                raise ValueError(f"RSAM expects counts for {tr.id}, got {unit}")

    @staticmethod
    def _filter_valid_runs(x, fs, band, corners, trace_id, verbose):
        if band is None:
            return x.copy()
        lo, hi = map(float, band)
        out = np.full(x.shape, np.nan)
        if hi >= fs / 2:
            warnings.warn(f"{trace_id}: band {lo}-{hi} Hz exceeds Nyquist {fs/2:g}; returning NaN", RuntimeWarning)
            return out
        from scipy.signal import butter, sosfiltfilt
        sos = butter(corners, (lo, hi), btype='bandpass', fs=fs, output='sos')
        good = np.isfinite(x)
        boundaries = np.diff(np.r_[False, good, False].astype(np.int8))
        starts, ends = np.where(boundaries == 1)[0], np.where(boundaries == -1)[0]
        # filtfilt requires sufficient samples; reject runs shorter than
        # several cycles of the lowest frequency, to avoid misleading VLP.
        min_len = max(int(np.ceil(3 * fs / lo)), 3 * (2 * len(sos) + 1))
        for a, b in zip(starts, ends):
            if b - a < min_len:
                continue
            try:
                out[a:b] = sosfiltfilt(sos, x[a:b])
            except ValueError as exc:
                if verbose:
                    warnings.warn(f"{trace_id}: filter failed on {a}:{b}: {exc}", RuntimeWarning)
        return out

    @staticmethod
    def _window_abs_mean(x, bins, nwin):
        valid = np.isfinite(x)
        count = np.bincount(bins[valid], minlength=nwin)
        total = np.bincount(bins[valid], weights=np.abs(x[valid]), minlength=nwin)
        return np.divide(total, count, out=np.full(nwin, np.nan), where=count > 0)

    @staticmethod
    def _window_statistics(df, x, bins, nwin):
        good = np.isfinite(x)
        counts = np.bincount(bins[good], minlength=nwin)
        sums = np.bincount(bins[good], weights=x[good], minlength=nwin)
        sums2 = np.bincount(bins[good], weights=x[good] ** 2, minlength=nwin)
        mean_signed = np.divide(sums, counts, out=np.zeros(nwin), where=counts > 0)
        variance = np.maximum(np.divide(sums2, counts, out=np.zeros(nwin), where=counts > 0) - mean_signed**2, 0)
        df['rms'] = np.where(counts > 0, np.sqrt(variance), np.nan)
        df['mean'] = SAM._window_abs_mean(x, bins, nwin)
        minimum = np.full(nwin, np.nan)
        maximum = np.full(nwin, np.nan)
        median = np.full(nwin, np.nan)
        present_bins = bins[good]
        values = np.abs(x[good])
        if len(values):
            # bins are monotonically ordered in a Trace; split once rather
            # than scanning the entire waveform for each window.
            cuts = np.flatnonzero(np.diff(present_bins)) + 1
            for group_bins, group_values in zip(np.split(present_bins, cuts),
                                                np.split(values, cuts)):
                j = int(group_bins[0])
                minimum[j] = np.min(group_values)
                maximum[j] = np.max(group_values)
                median[j] = np.median(group_values)
        df['min'], df['max'], df['median'] = minimum, maximum, median

    def filter_by_coverage(self, min_coverage=0.8, inplace=False, drop=False):
        """Mask low-coverage metric values (or drop rows), retaining coverage."""
        if not 0 <= min_coverage <= 1:
            raise ValueError("min_coverage must be between 0 and 1")
        target = self if inplace else self.copy()
        for key, df in list(target.dataframes.items()):
            if 'coverage' not in df:
                raise ValueError(f"{key}: coverage unavailable in legacy SAM dataframe")
            bad = df['coverage'].isna() | (df['coverage'] < min_coverage)
            if drop:
                target.dataframes[key] = df.loc[~bad].reset_index(drop=True)
            else:
                cols = [c for c in df.columns if c not in ('time', 'date', 'coverage')]
                df.loc[bad, cols] = np.nan
        return target

    def copy(self):
        ''' make a full copy of an SAM object and return it '''
        selfcopy = self.__class__(stream=Stream())
        selfcopy.dataframes = {k: v.copy(deep=True) for k, v in self.dataframes.items()}
        return selfcopy

    def downsample(self, new_sampling_interval=3600, inplace=False):
        """
        Downsample SAM/RSAM metrics to a coarser interval in seconds.

        Assumes dataframe has:
        - 'time' column in Unix epoch seconds
        - optional 'date' column
        - one or more numeric metric columns (e.g. 'mean')
        """
        if new_sampling_interval <= 0:
            raise ValueError("new_sampling_interval must be positive")

        result = {} if not inplace else self.dataframes

        for tid, df in self.dataframes.items():
            d = df.copy()

            # Build proper datetime column from Unix epoch seconds
            if 'time' not in d.columns:
                raise ValueError(f"{tid}: dataframe has no 'time' column")

            d['date'] = pd.to_datetime(d['time'], unit='s')

            if len(d) < 2:
                if inplace:
                    self.dataframes[tid] = d
                else:
                    result[tid] = d
                continue

            # Select only numeric metric columns, but exclude time itself
            metric_cols = [c for c in d.select_dtypes(include='number').columns if c != 'time']

            if not metric_cols:
                raise ValueError(f"{tid}: no numeric metric columns found to downsample")

            # Set datetime index and resample
            tmp = d.set_index('date')[metric_cols]
            agg = tmp.resample(f"{int(new_sampling_interval)}s").mean()

            # Drop empty bins
            agg = agg.dropna(how='all')

            # Rebuild Unix epoch seconds and datetime column
            d2 = agg.reset_index()
            d2['time'] = d2['date'].astype('int64') / 1e9

            # Put columns in expected order
            ordered = ['time'] + [c for c in df.columns if c not in ('time', 'date') and c in d2.columns] + ['date']
            d2 = d2[ordered]

            if inplace:
                self.dataframes[tid] = d2
            else:
                result[tid] = d2

        if inplace:
            self.sampling_interval = float(new_sampling_interval)
            return self
        else:
            return self.__class__(dataframes=result, sampling_interval=float(new_sampling_interval))
            
    def drop(self, id):
        if id in self.__get_trace_ids():
            del self.dataframes[id]

    def ffm(self):
        # To do. 1/RSAM plots and work out where intersect y-axis.
        pass

    def get_distance_km(self, inventory, source, use_elevation: bool = True):
        """
        Return per-SEED 3D distances (km) from `source` to each station in self.dataframes.

        source: {'lat': float, 'lon': float, 'elev': float_m}
        use_elevation: if True, sqrt( R_horiz^2 + dz^2 ); else horizontal distance only.
        """
        def _normalize_lon(lon: float) -> float:
            if lon is None or not np.isfinite(lon):
                return lon
            return ((float(lon) + 180.0) % 360.0) - 180.0  # [-180, 180]

        distance_km: dict[str, float] = {}
        coordinates: dict[str, dict] = {}

        # Source
        try:
            src_lat  = float(source.get('lat',  source.get('latitude')))
            src_lon  = float(source.get('lon',  source.get('longitude')))
        except Exception:
            raise ValueError("Source must contain 'lat' and 'lon' (degrees).")
        src_lon = _normalize_lon(src_lon)
        src_elev_m = float(source.get('elev', source.get('elevation', 0.0)) or 0.0)

        for seed_id in self.dataframes:
            # coordinates from inventory
            try:
                coord = inventory.get_coordinates(seed_id)
            except Exception:
                continue
            if not coord:
                continue

            sta_lat = coord.get('latitude')
            sta_lon = coord.get('longitude')
            sta_elev_m = coord.get('elevation', 0.0)

            if sta_lat is None or sta_lon is None:
                continue
            if not (np.isfinite(sta_lat) and np.isfinite(sta_lon)):
                continue

            sta_lat = float(sta_lat)
            sta_lon = float(sta_lon)

            # --- MV guard: Montserrat stations must be west of Greenwich.
            # If StationXML accidentally has positive longitudes, flip them.
            if seed_id.startswith('MV') and sta_lon > 0:
                sta_lon = -sta_lon

            # Normalize to [-180, 180] regardless
            sta_lon = _normalize_lon(sta_lon)
            sta_elev_m = float(sta_elev_m if sta_elev_m is not None else 0.0)

            # Save normalized/cleaned coords
            coord_norm = dict(coord)
            coord_norm['latitude']  = sta_lat
            coord_norm['longitude'] = sta_lon
            coord_norm['elevation'] = sta_elev_m
            coordinates[seed_id] = coord_norm

            # Horizontal great-circle distance (meters)
            horiz_m, _, _ = gps2dist_azimuth(src_lat, src_lon, sta_lat, sta_lon)

            # 3D or 2D
            if use_elevation:
                dz = src_elev_m - sta_elev_m  # meters
                dist_m = float(np.hypot(horiz_m, dz))
            else:
                dist_m = float(horiz_m)

            distance_km[seed_id] = dist_m / 1000.0

        return distance_km, coordinates
    

    @staticmethod
    def _apply_clip(x, clip=None):
        """
        Apply explicit hard clipping only.
        """
        import numpy as np

        x = np.asarray(x, dtype=float).copy()

        if clip is None:
            return x, {'mode': None, 'changed': False}

        if isinstance(clip, (int, float)):
            lo, hi = -float(clip), float(clip)
            x2 = np.clip(x, lo, hi)
            return x2, {'mode': 'scalar', 'changed': np.any(x2 != x), 'clip': (lo, hi)}

        if isinstance(clip, (list, tuple)) and len(clip) == 2:
            lo, hi = float(clip[0]), float(clip[1])
            x2 = np.clip(x, lo, hi)
            return x2, {'mode': 'tuple', 'changed': np.any(x2 != x), 'clip': (lo, hi)}

        raise ValueError("clip must be None, scalar, or (lo, hi)")
    
    @classmethod
    def _apply_despike(cls, x, despike=None, **kwargs):
        """
        Apply despiking to a 1-D array.

        Parameters
        ----------
        x : array-like
            Input data.
        despike : None, bool, str, or dict
            Supported values:
            - None / False : do nothing
            - True / 'rolling_mad' : use rolling MAD despiker
            - 'global_mad' : use global MAD despiker
            - dict : must include key 'method'

        Returns
        -------
        x_out : np.ndarray
        info : dict
        """
        if despike is None or despike is False:
            return x, {'mode': None, 'changed': False}

        if despike is True:
            x_out, info = cls._despike_array(x, **kwargs)
            info['mode'] = 'rolling_mad'
            return x_out, info

        if isinstance(despike, str):
            mode = despike.lower()

            if mode == 'rolling_mad':
                x_out, info = cls._despike_array(x, **kwargs)
                info['mode'] = 'rolling_mad'
                return x_out, info

            if mode == 'global_mad':
                x_out, info = cls._despike_array_global_mad(x, **kwargs)
                info['mode'] = 'global_mad'
                return x_out, info

            raise ValueError("despike must be None, True, 'rolling_mad', 'global_mad', or dict")

        if isinstance(despike, dict):
            params = despike.copy()
            mode = params.pop('method', 'rolling_mad').lower()

            if mode == 'rolling_mad':
                x_out, info = cls._despike_array(x, **params)
                info['mode'] = 'rolling_mad'
                return x_out, info

            if mode == 'global_mad':
                x_out, info = cls._despike_array_global_mad(x, **params)
                info['mode'] = 'global_mad'
                return x_out, info

            raise ValueError("despike['method'] must be 'rolling_mad' or 'global_mad'")

        raise ValueError("despike must be None, True, str, or dict")

    @staticmethod
    def _despike_array(x, z=6.0, window=9, max_run=2,
                    fill_method='interp', mad_floor=1e-12):
        """
        Despike a 1-D array using a rolling median + rolling MAD.
        """
        import numpy as np
        import pandas as pd

        x = np.asarray(x, dtype=float).copy()

        if x.ndim != 1:
            raise ValueError("x must be 1-D")

        if x.size < max(window, 5):
            return x, {'changed': False, 'n_bad': 0, 'reason': 'too_short'}

        if window % 2 == 0:
            window += 1

        s = pd.Series(x)

        med = s.rolling(window=window, center=True, min_periods=3).median()
        abs_dev = (s - med).abs()
        mad = abs_dev.rolling(window=window, center=True, min_periods=3).median()
        mad = mad.bfill().ffill().clip(lower=mad_floor)

        with np.errstate(divide='ignore', invalid='ignore'):
            mz = 0.6745 * abs_dev / mad

        bad = np.asarray((mz > z).fillna(False), dtype=bool).copy()
        bad = bad & np.isfinite(x)

        # Do not replace long runs; they may be real signal
        if max_run is not None and max_run > 0 and np.any(bad):
            runs = []
            start = None
            for i, flag in enumerate(bad):
                if flag and start is None:
                    start = i
                elif not flag and start is not None:
                    runs.append((start, i))
                    start = None
            if start is not None:
                runs.append((start, len(bad)))

            for i0, i1 in runs:
                if (i1 - i0) > max_run:
                    bad[i0:i1] = False

        if not np.any(bad):
            return x, {'changed': False, 'n_bad': 0}

        x_out = x.copy()

        if fill_method == 'interp':
            good = (~bad) & np.isfinite(x)
            if np.sum(good) >= 2:
                x_out[bad] = np.interp(
                    np.flatnonzero(bad),
                    np.flatnonzero(good),
                    x[good]
                )
            elif np.sum(good) == 1:
                x_out[bad] = x[good][0]
            else:
                x_out[:] = np.nanmedian(x)

        elif fill_method == 'median':
            medv = np.asarray(med, dtype=float)
            x_out[bad] = medv[bad]

        else:
            raise ValueError("fill_method must be 'interp' or 'median'")

        return x_out, {
            'changed': True,
            'n_bad': int(np.sum(bad)),
            'fraction_bad': float(np.mean(bad)),
            'z': z,
            'window': window,
            'max_run': max_run,
            'fill_method': fill_method,
        }
    
    def __len__(self):
        return len(self.dataframes)
    
    '''
    def plot(self, metrics=['mean'], kind='stream', logy=False, equal_scale=False, outfile=None, ylims=None, trim_to_data=False):
        """Plot a SAM object.

        Parameters
        ----------
        metrics : str or list, default 'mean'
            Columns to plot from each SAM DataFrame. Special value 'bands'
            auto-detects a band set among:
            - PRI, SEC, HI   (storm seismic)
            - TC, MB, TH     (storm infrasound)
            - VLP, LP, VT    (classic volcano)
            If LP and VT are present anywhere, 'fratio' is appended too.
        kind : {'stream','line','scatter'}, default 'stream'
            'stream' → convert each metric to an ObsPy.Stream and call .plot()
            'line'   → pandas line plot (metrics on one axes)
            'scatter'→ two stacked scatter subplots (for 2 metrics)
        logy : bool, default False
            Log-scale y-axis (only for kind != 'stream').
        equal_scale : bool, default False
            If True, same y-limits for all Stream plots (kind='stream').
        outfile : str or None
            If provided, figures are written to disk. For kind='stream',
            the metric name is appended before '.png' unless already present.
        ylims : (low, high) or None
            Optional clipping bounds applied before plotting (non-stream).
        trim_to_data : bool, default False
            If True, trim x-axis to the time range that actual has non-NaN data for at least one SEED id. Otherwise, use the full time range of the DataFrame(s).
        """
        
        self.__remove_empty()

        if isinstance(metrics, str):
            metrics = [metrics]

        if metrics == ['bands']:
            all_cols = set()
            for df in self.dataframes.values():
                all_cols.update(df.columns)

            candidates = [
                ['PRI', 'SEC', 'HI'],
                ['TC', 'MB', 'TH'],
                ['VLP', 'LP', 'VT'],
            ]
            chosen = None
            for triad in candidates:
                if set(triad).issubset(all_cols):
                    chosen = triad
                    break

            if not chosen:
                print('no frequency bands data present')
                return

            metrics = chosen
            
        if trim_to_data:
            valid_times = []

            for df in self.dataframes.values():
                if df is None or len(df) == 0 or 'time' not in df.columns:
                    continue

                present_metrics = [m for m in metrics if m in df.columns]
                if not present_metrics:
                    continue

                # True where at least one requested metric has real data.
                mask = df[present_metrics].notna().any(axis=1)

                if mask.any():
                    valid_times.extend(df.loc[mask, 'time'].values)

            if not valid_times:
                print('no non-NaN data found across requested metrics')
                return

            tmin = np.nanmin(valid_times)
            tmax = np.nanmax(valid_times)

            print(f"Trimming plot time range to data: {pd.to_datetime(tmin, unit='s')} to {pd.to_datetime(tmax, unit='s')}")

            for key, df in list(self.dataframes.items()):
                if df is None or len(df) == 0 or 'time' not in df.columns:
                    continue

                self.dataframes[key] = df[
                    (df['time'] >= tmin) &
                    (df['time'] <= tmax)
                ].copy()

            self.__remove_empty()

            

        if kind == 'stream':
            for m in metrics:
                print('METRIC:', m)
                st = self.to_stream(metric=m, ylims=ylims)
                if outfile:
                    if m not in outfile:
                        this_outfile = outfile.replace('.png', f"_{m}.png")
                        st.plot(equal_scale=equal_scale, outfile=this_outfile)
                    else:
                        st.plot(equal_scale=equal_scale, outfile=outfile)
                else:
                    st.plot(equal_scale=equal_scale)
            return

        for key, df in self.dataframes.items():
            this_df = df.copy()
            this_df['time'] = pd.to_datetime(this_df['time'], unit='s', errors='coerce')

            if isinstance(ylims, (list, tuple)) and len(ylims) == 2:
                lo, hi = ylims
                for m in metrics:
                    if m in this_df.columns:
                        this_df[m] = this_df[m].clip(lower=lo, upper=hi)

            missing = [m for m in metrics if m not in this_df.columns]
            if missing:
                print(f"{key}: missing columns: {', '.join(missing)}")
                continue

            if kind == 'line':
                ax = this_df.plot(x='time', y=metrics, kind='line', title=key, logy=logy, rot=45)
            elif kind == 'scatter':
                if len(metrics) < 2:
                    print(f"{key}: scatter requires at least 2 metrics")
                    continue
                fh, ax = plt.subplots(nrows=min(2, len(metrics)), ncols=1, sharex=True, sharey=False)
                if not isinstance(ax, (list, tuple, np.ndarray)):
                    ax = [ax]
                for i, m in enumerate(metrics[:len(ax)]):
                    this_df.plot(x='time', y=m, kind='scatter', ax=ax[i], title=key, logy=logy, rot=45)
            else:
                print(f"Unknown kind='{kind}'")
                continue

            if outfile:
                suffix = "_bands.png" if set(['PRI','SEC','HI']).issubset(metrics) or set(['VLP','LP','VT']).issubset(metrics) or set(['TC','MB','TH']).issubset(metrics) else "_metrics.png"
                this_outfile = outfile.replace('.png', suffix)
                plt.savefig(this_outfile)
            else:
                plt.show()

            plt.close('all')
    '''      
    def plot(
        self,
        metrics=['mean'],
        kind='stream',
        logy=False,
        equal_scale=False,
        outfile=None,
        ylims=None,
        trim_to_data=False,
    ):
        """Plot a SAM object.

        Parameters
        ----------
        metrics : str or list, default 'mean'
            Columns to plot from each SAM DataFrame. Special value 'bands'
            auto-detects a band set among:
            - PRI, SEC, HI   (storm seismic)
            - TC, MB, TH     (storm infrasound)
            - VLP, LP, VT    (classic volcano)
            If LP and VT are present anywhere, 'fratio' is appended too.
        kind : {'stream','line','scatter'}, default 'stream'
            'stream' → convert each metric to an ObsPy.Stream and call .plot()
            'line'   → pandas line plot (metrics on one axes)
            'scatter'→ two stacked scatter subplots (for 2 metrics)
        logy : bool, default False
            Log-scale y-axis (only for kind != 'stream').
        equal_scale : bool, default False
            If True, same y-limits for all Stream plots (kind='stream').
        outfile : str or None
            If provided, figures are written to disk. For kind='stream',
            the metric name is appended before '.png' unless already present.
        ylims : (low, high) or None
            Optional clipping bounds applied before plotting.
        trim_to_data : bool, default False
            If True, trim the plot x-axis to the first and last time where at
            least one requested metric has non-NaN data in at least one SEED id.
            This does not modify the incoming SAM/RSAM object.
        """

        self.__remove_empty()

        if isinstance(metrics, str):
            metrics = [metrics]

        if metrics == ['bands']:
            all_cols = set()
            for df in self.dataframes.values():
                if df is not None and len(df):
                    all_cols.update(df.columns)

            candidates = [
                ['PRI', 'SEC', 'HI'],
                ['TC', 'MB', 'TH'],
                ['VLP', 'LP', 'VT'],
            ]

            chosen = None
            for triad in candidates:
                if set(triad).issubset(all_cols):
                    chosen = triad
                    break

            if not chosen:
                print('no frequency bands data present')
                return

            metrics = chosen

            if {'LP', 'VT'}.issubset(all_cols) and 'fratio' in all_cols:
                metrics = metrics + ['fratio']

        # ------------------------------------------------------------------
        # Determine optional plotting time limits without modifying self.
        # ------------------------------------------------------------------
        trim_tmin = None
        trim_tmax = None

        if trim_to_data:
            valid_times = []

            for df in self.dataframes.values():
                if df is None or len(df) == 0 or 'time' not in df.columns:
                    continue

                present_metrics = [m for m in metrics if m in df.columns]
                if not present_metrics:
                    continue

                # True where at least one requested metric has real data.
                mask = df[present_metrics].notna().any(axis=1)

                if mask.any():
                    valid_times.extend(df.loc[mask, 'time'].values)

            if not valid_times:
                print('no non-NaN data found across requested metrics')
                return

            trim_tmin = float(np.nanmin(valid_times))
            trim_tmax = float(np.nanmax(valid_times))

            print(
                "Trimming plot time range to data: "
                f"{pd.to_datetime(trim_tmin, unit='s')} to "
                f"{pd.to_datetime(trim_tmax, unit='s')}"
            )

        # ------------------------------------------------------------------
        # Stream plotting: trim only the local Stream object.
        # ------------------------------------------------------------------
        if kind == 'stream':
            for m in metrics:
                print('METRIC:', m)

                # Warn but continue if metric is absent everywhere.
                has_metric = any(
                    df is not None and len(df) and m in df.columns
                    for df in self.dataframes.values()
                )
                if not has_metric:
                    print(f"metric '{m}' not found in any dataframe")
                    continue

                st = self.to_stream(metric=m, ylims=ylims)

                if trim_to_data and trim_tmin is not None and trim_tmax is not None:
                    st.trim(
                        UTCDateTime(trim_tmin),
                        UTCDateTime(trim_tmax)
                    )

                if outfile:
                    if m not in outfile:
                        this_outfile = outfile.replace('.png', f"_{m}.png")
                        st.plot(equal_scale=equal_scale, outfile=this_outfile)
                    else:
                        st.plot(equal_scale=equal_scale, outfile=outfile)
                else:
                    st.plot(equal_scale=equal_scale)

            return

        # ------------------------------------------------------------------
        # Pandas plotting: trim only local dataframe copies.
        # ------------------------------------------------------------------
        for key, df in self.dataframes.items():
            if df is None or len(df) == 0:
                continue

            this_df = df.copy()

            if 'time' not in this_df.columns:
                print(f"{key}: missing time column")
                continue

            this_df['time'] = pd.to_datetime(
                this_df['time'],
                unit='s',
                errors='coerce'
            )

            if trim_to_data and trim_tmin is not None and trim_tmax is not None:
                trim_start = pd.to_datetime(trim_tmin, unit='s')
                trim_end = pd.to_datetime(trim_tmax, unit='s')
                this_df = this_df[
                    (this_df['time'] >= trim_start) &
                    (this_df['time'] <= trim_end)
                ].copy()

            if len(this_df) == 0:
                print(f"{key}: no data in trimmed plotting range")
                continue

            missing = [m for m in metrics if m not in this_df.columns]
            if missing:
                print(f"{key}: missing columns: {', '.join(missing)}")
                continue

            # Drop rows where all requested metrics are NaN.
            this_df = this_df.dropna(subset=metrics, how='all')
            if len(this_df) == 0:
                print(f"{key}: all requested metrics are NaN")
                continue

            if isinstance(ylims, (list, tuple)) and len(ylims) == 2:
                lo, hi = ylims
                for m in metrics:
                    this_df[m] = this_df[m].clip(lower=lo, upper=hi)

            if kind == 'line':
                ax = this_df.plot(
                    x='time',
                    y=metrics,
                    kind='line',
                    title=key,
                    logy=logy,
                    rot=45,
                )
                fig = ax.get_figure()

            elif kind == 'scatter':
                if len(metrics) < 2:
                    print(f"{key}: scatter requires at least 2 metrics")
                    continue

                nplots = min(2, len(metrics))
                fig, ax = plt.subplots(
                    nrows=nplots,
                    ncols=1,
                    sharex=True,
                    sharey=False,
                )

                if not isinstance(ax, (list, tuple, np.ndarray)):
                    ax = [ax]

                for i, m in enumerate(metrics[:nplots]):
                    this_df.plot(
                        x='time',
                        y=m,
                        kind='scatter',
                        ax=ax[i],
                        title=key if i == 0 else None,
                        logy=logy,
                        rot=45,
                    )

            else:
                print(f"Unknown kind='{kind}'")
                continue

            fig.tight_layout()

            if outfile:
                band_sets = [
                    {'PRI', 'SEC', 'HI'},
                    {'VLP', 'LP', 'VT'},
                    {'TC', 'MB', 'TH'},
                ]

                is_band_plot = any(s.issubset(set(metrics)) for s in band_sets)
                suffix = "_bands.png" if is_band_plot else "_metrics.png"

                stem = outfile.replace('.png', '')
                safe_key = (
                    key.replace('.', '_')
                    .replace('/', '_')
                    .replace(':', '_')
                )
                this_outfile = f"{stem}_{safe_key}{suffix}"

                fig.savefig(this_outfile)
            else:
                plt.show()

            plt.close('all')            

    @classmethod
    def read(classref, startt, endt, SAM_DIR, trace_ids=None, network='*',
            sampling_interval=60, ext='pickle', verbose=False):
        """
        Read one or many SAM files from SAM_DIR over [startt, endt) and return a SAM object.

        Parameters
        ----------
        startt, endt : obspy.UTCDateTime
            Start and end times (UTC). End is treated as exclusive.
        SAM_DIR : str
            Base output directory that contains RSAM/ or VSAM subfolders.
        trace_ids : list[str], optional
            Explicit list of trace IDs to load.
        network : str, default '*'
            Network filter when discovering trace IDs.
        sampling_interval : int, default 60
            SAM sampling interval in seconds.
        ext : {'pickle','csv'}, default 'pickle'
            File format to read.
        verbose : bool, default False
            Print diagnostics.

        Returns
        -------
        classref
            A SAM/RSAM/VSAM instance with `dataframes` populated.

        Notes
        -----
        - Input files are assumed to store `time` as Unix epoch seconds.
        - Output dataframes are regularized to an exact grid at `sampling_interval`
          and preserve `time` as Unix epoch seconds.
        - Missing rows introduced by regularization contain NaNs in metric columns.
        """
        dataframes = {}

        startt = UTCDateTime(startt)
        endt = UTCDateTime(endt)

        if endt <= startt:
            raise ValueError("endt must be later than startt")

        if not trace_ids:
            found_ids = set()
            subdir = classref.__name__.upper()

            for year in range(startt.year, endt.year + 1):
                pattern = os.path.join(
                    str(SAM_DIR),
                    subdir,
                    network,
                    f"{subdir}_*_{year}_{int(sampling_interval)}s.{ext}",
                )
                samfiles = glob.glob(pattern)

                if verbose and not samfiles:
                    print(f"No files found matching {pattern}")

                for path in samfiles:
                    base = os.path.basename(path)
                    parts = base.split("_")
                    if len(parts) >= 4:
                        found_ids.add(parts[-3])

            trace_ids = sorted(found_ids)

            if verbose and not trace_ids:
                print("No trace IDs discovered for the requested range.")
        else:
            trace_ids = list(trace_ids)

        start_epoch = float(startt.timestamp)
        end_epoch = float(endt.timestamp)

        for tid in trace_ids:
            yearly_frames = []

            for year in range(startt.year, endt.year + 1):
                samfile = classref.get_filename(
                    SAM_DIR,
                    tid,
                    year,
                    sampling_interval,
                    ext,
                )

                if not os.path.isfile(samfile):
                    if verbose:
                        print(f"Cannot find {samfile}")
                    continue

                if verbose:
                    print(f"Reading {samfile}")

                if ext == "csv":
                    df = pd.read_csv(samfile, index_col=False)
                elif ext == "pickle":
                    df = pd.read_pickle(samfile)
                else:
                    raise ValueError(f"Unsupported ext {ext!r}. Use 'pickle' or 'csv'.")

                if df is None or len(df) == 0:
                    continue

                df = df.copy()

                if "std" in df.columns and "rms" not in df.columns:
                    df.rename(columns={"std": "rms"}, inplace=True)

                if "time" not in df.columns:
                    if verbose:
                        print(f"Skipping {samfile}: no 'time' column")
                    continue

                df["time"] = pd.to_numeric(df["time"], errors="coerce")
                df = df.dropna(subset=["time"])

                if len(df) == 0:
                    continue

                df = df.sort_values("time")
                df = df[~df["time"].duplicated(keep="first")]

                mask = (df["time"] >= start_epoch) & (df["time"] < end_epoch)
                subset_df = df.loc[mask].copy()

                if len(subset_df) == 0:
                    continue

                yearly_frames.append(subset_df)

            if len(yearly_frames) == 0:
                continue

            if len(yearly_frames) == 1:
                df_tid = yearly_frames[0].copy()
            else:
                df_tid = pd.concat(yearly_frames, ignore_index=True)

            df_tid = df_tid.sort_values("time")
            df_tid = df_tid[~df_tid["time"].duplicated(keep="first")]
            
            # added this block on June 8, 2026
            df_tid["time"] = pd.to_numeric(df_tid["time"], errors="coerce")
            df_tid = df_tid.dropna(subset=["time"])
            # Snap epoch times to exact sampling grid to avoid millisecond drift
            df_tid["time"] = (
                (df_tid["time"] / sampling_interval).round() * sampling_interval
            )
            df_tid = df_tid.sort_values("time")
            df_tid = df_tid.drop_duplicates(subset=["time"], keep="last")
            df_tid = df_tid.reset_index(drop=True)        
            # end of block added on June 8, 2026    

            df_tid = classref._regularize_dataframe_time(
                df_tid,
                sampling_interval,
                time_col="time",
            )

            dataframes[tid] = df_tid

        return classref(dataframes=dataframes)

    @classmethod
    def missing_days(
        classref,
        startt,
        endt,
        SAM_DIR,
        trace_ids=None,
        network="*",
        sampling_interval=60,
        ext="pickle",
        require_full_day=False,
        tol=0.05,
        verbose=False,
    ):
        """
        Return per-trace lists of *missing* UTC days in [startt, endt), based on FINAL
        per-year RSAM/VSAM files. This **wraps `read()`** to avoid code duplication.

        Coverage rule:
          - require_full_day=False → a day is covered if it has ≥ 1 sample.
          - require_full_day=True  → a day is covered if it has ≥ (1 - tol) * floor(86400/Δ) samples.

        Parameters
        ----------
        startt, endt : obspy.UTCDateTime
            Time window; end is **exclusive**. Days are midnight UTC boundaries.
        SAM_DIR : str
            Base output dir that contains RSAM/ or VSAM (chosen by subclass).
        trace_ids : list[str], optional
            Explicit SEED IDs to consider. If omitted, IDs are discovered by `read()`.
            If provided and some IDs are missing from the loaded object, those IDs
            are treated as **completely missing** in the interval.
        network : str, default '*'
            Network filter when discovering IDs (ignored if `trace_ids` provided).
        sampling_interval : int, default 60
            SAM Δ in seconds (used for expected-per-day).
        ext : {'pickle','csv'}, default 'pickle'
            File format of final files.
        require_full_day : bool, default False
            Enforce near-full-day coverage (see `tol`).
        tol : float, default 0.05
            Shortfall tolerance when `require_full_day=True`.
        verbose : bool, default False
            Print diagnostics.

        Returns
        -------
        dict[str, list[UTCDateTime]]
            Mapping: trace_id → list of missing-day UTC midnights in [startt, endt).
        """
        # Build the day list once
        start_ts = pd.to_datetime(startt.datetime, utc=True)
        end_ts   = pd.to_datetime(endt.datetime,   utc=True)
        all_days = pd.date_range(
            start=start_ts.floor("D"),
            end=end_ts.floor("D"),
            freq="D",
            inclusive="left",
        )
        day_keys = [d.strftime("%Y-%m-%d") for d in all_days]

        if not day_keys:
            return {}

        # Expected samples per full day for this Δ
        exp_per_day = int(math.floor(86400.0 / float(sampling_interval)))
        threshold   = (1.0 - float(tol)) * exp_per_day if require_full_day else 1

        # Reuse the existing loader — no duplication
        loaded = classref.read(
            startt=startt, endt=endt, SAM_DIR=SAM_DIR,
            trace_ids=trace_ids, network=network,
            sampling_interval=int(sampling_interval),
            ext=ext, verbose=verbose,
        )

        # Which IDs are we evaluating?
        loaded_ids = set(loaded.dataframes.keys())
        requested_ids = set(trace_ids) if trace_ids else loaded_ids
        all_ids = sorted(requested_ids.union(loaded_ids))

        missing_by_id = {}

        for tid in all_ids:
            # If an explicitly requested ID didn't load at all, everything is missing
            if tid not in loaded_ids:
                missing_by_id[tid] = [
                    UTCDateTime(pd.Timestamp(k).to_pydatetime().replace(tzinfo=None))
                    for k in day_keys
                ]
                if verbose:
                    print(f"[missing_days] {tid}: no data loaded → {len(day_keys)} missing days")
                continue

            df = loaded.dataframes[tid]
            if df.empty:
                # No samples in the window ⇒ all days are missing
                missing_by_id[tid] = [
                    UTCDateTime(pd.Timestamp(k).to_pydatetime().replace(tzinfo=None))
                    for k in day_keys
                ]
                if verbose:
                    print(f"[missing_days] {tid}: empty frame → {len(day_keys)} missing days")
                continue

            # Count samples per UTC day
            ts = pd.to_datetime(df["time"], unit="s", utc=True)
            # ts is a Series of pandas Timestamps
            # Use the datetime accessor; fall back to .dt.normalize() for older pandas.
            try:
                days = ts.dt.floor("D")
            except AttributeError:  # very old pandas
                days = ts.dt.normalize()
            per_day_counts = days.value_counts()

            # Covered if day in counts and meets threshold
            covered = {
                pd.Timestamp(d).strftime("%Y-%m-%d")
                for d, n in per_day_counts.items() if n >= threshold
            }
            remaining = [k for k in day_keys if k not in covered]

            missing_by_id[tid] = [
                UTCDateTime(pd.Timestamp(k).to_pydatetime().replace(tzinfo=None))
                for k in remaining
            ]

            if verbose:
                print(f"[missing_days] {tid}: covered={len(covered)}  missing={len(remaining)}")

        return missing_by_id

    def select(self, network=None, station=None, location=None, channel=None,
               sampling_interval=None, npts=None, component=None, id=None,
               inventory=None):
        """
        Return new SAM object only with DataFrames that match the given
        criteria (e.g. all DataFrames with ``channel="BHZ"``).

        Alternatively, DataFrames can be selected based on the content of an
        :class:`~obspy.core.inventory.inventory.Inventory` object: DataFrame will
        be selected if the inventory contains a matching channel active at the
        DataFrame start time.

        based on obspy.Stream.select()

        .. rubric:: Examples

        >>> samObj2 = samObj.select(station="R*")
        >>> samObj2 = samObj.select(id="BW.RJOB..EHZ")
        >>> samObj2 = samObj.select(component="Z")
        >>> samObj2 = samObj.select(network="CZ")
        >>> samObj2 = samObj.select(inventory=inv)
    
        All keyword arguments except for ``component`` are tested directly
        against the respective entry in the :class:`~obspy.core.trace.Stats`
        dictionary.

        If a string for ``component`` is given (should be a single letter) it
        is tested against the last letter of the ``Trace.stats.channel`` entry.

        Alternatively, ``channel`` may have the last one or two letters
        wildcarded (e.g. ``channel="EH*"``) to select all components with a
        common band/instrument code.

        All other selection criteria that accept strings (network, station,
        location) may also contain Unix style wildcards (``*``, ``?``, ...).
        """
        if inventory is None:
            dataframes = self.dataframes
        else:
            trace_ids = []
            start_dates = []
            end_dates = []
            for net in inventory.networks:
                for sta in net.stations:
                    for chan in sta.channels:
                        id = '.'.join((net.code, sta.code,
                                       chan.location_code, chan.code))
                        trace_ids.append(id)
                        start_dates.append(chan.start_date)
                        end_dates.append(chan.end_date)
            dataframes = {}
            for thisid, thisdf in self.dataframes.items():
                idx = 0
                while True:
                    try:
                        idx = trace_ids.index(thisid, idx)
                        start_date = start_dates[idx]
                        end_date = end_dates[idx]
                        idx += 1
                        if start_date is not None and\
                                self.__get_starttime(thisdf) < start_date:
                            continue
                        if end_date is not None and\
                                self.__get_endtime(thisdf) > end_date:
                            continue
                        dataframes[thisid]=thisdf
                    except ValueError:
                        break
        dataframes_after_inventory_filter = dataframes

        # make given component letter uppercase (if e.g. "z" is given)
        if component is not None and channel is not None:
            component = component.upper()
            channel = channel.upper()
            if (channel[-1:] not in "?*" and component not in "?*" and
                    component != channel[-1:]):
                msg = "Selection criteria for channel and component are " + \
                      "mutually exclusive!"
                raise ValueError(msg)

        # For st.select(id=) without wildcards, use a quicker comparison mode:
        quick_check = False
        quick_check_possible = (id is not None
                                #and sampling_rate is None and npts is None
                                and network is None and station is None
                                and location is None and channel is None
                                and component is None)
        if quick_check_possible:
            no_wildcards = not any(['?' in id or '*' in id or '[' in id])
            if no_wildcards:
                quick_check = True
                [net, sta, loc, chan] = id.upper().split('.')

        dataframes = {}
        for thisid, thisdf in dataframes_after_inventory_filter.items():
            [thisnet, thissta, thisloc, thischan] = thisid.upper().split('.')
            if quick_check:
                if (thisnet.upper() == net
                        and thissta.upper() == sta
                        and thisloc.upper() == loc
                        and thischan.upper() == chan):
                    dataframes[thisid]=thisdf
                continue
            # skip trace if any given criterion is not matched
            if id and not fnmatch.fnmatch(thisid.upper(), id.upper()):
                continue
            if network is not None:
                if not fnmatch.fnmatch(thisnet.upper(),
                                       network.upper()):
                    continue
            if station is not None:
                if not fnmatch.fnmatch(thissta.upper(),
                                       station.upper()):
                    continue
            if location is not None:
                if not fnmatch.fnmatch(thisloc.upper(),
                                       location.upper()):
                    continue
            if channel is not None:
                if not fnmatch.fnmatch(thischan.upper(),
                                       channel.upper()):
                    continue
            if sampling_interval is not None:
                if float(sampling_interval) != self.get_sampling_interval(thisdf):
                    continue
            if npts is not None and int(npts) != self.__get_npts(thisdf):
                continue
            if component is not None:
                if not fnmatch.fnmatch(thischan[-1].upper(),
                                       component.upper()):
                    continue
            dataframes[thisid]=thisdf
        return self.__class__(dataframes=dataframes)       
    

    def to_stream(self, metric='mean', ylims=None, fill_missing=True, use_masked=True):
        """
        Convert one metric column from each SAM dataframe into an ObsPy Stream.

        Parameters
        ----------
        metric : str
            Column name to extract from each dataframe.
        ylims : tuple/list or None
            Optional lower/upper clipping limits applied to the selected metric.
        fill_missing : bool
            If True, reindex each dataframe onto a complete regular time grid,
            inserting NaNs for missing rows.
        use_masked : bool
            If True, convert NaNs to a masked array before creating the Trace.

        Returns
        -------
        obspy.Stream
            One Trace per dataframe.
        """
        st = Stream()

        for key, df in self.dataframes.items():
            if df is None or len(df) == 0:
                continue
            if metric not in df.columns:
                continue
            if 'time' not in df.columns:
                continue

            work = df.copy()
            dt = float(self.get_sampling_interval(work))

            if not np.isfinite(dt) or dt <= 0:
                continue

            # Keep time as epoch seconds internally
            work['time'] = pd.to_numeric(work['time'], errors='coerce')
            work = work.dropna(subset=['time']).sort_values('time')
            work = work[~work['time'].duplicated(keep='first')].reset_index(drop=True)

            if len(work) == 0:
                continue

            if fill_missing:
                try:
                    work = self._regularize_dataframe_time(work, dt, time_col='time')
                except Exception:
                    continue

            data_series = pd.to_numeric(work[metric], errors='coerce')

            if isinstance(ylims, (list, tuple)) and len(ylims) == 2:
                data_series = data_series.clip(lower=ylims[0], upper=ylims[1])

            data = np.asarray(data_series, dtype=float)

            if np.all(np.isnan(data)):
                continue

            if use_masked:
                data = np.ma.masked_invalid(data)

            tr = Trace(data=data)
            tr.stats.delta = dt
            tr.stats.starttime = UTCDateTime(float(work.iloc[0]['time']))
            tr.id = key

            st.append(tr)

        return st
    
    def select_ids(self, ids):
        """
        Return a new object containing only the requested SEED ids.
        """
        ids_set = set(ids)
        selected = {k: v for k, v in self.dataframes.items() if k in ids_set}
        return self.__class__(dataframes=selected)

    def trim(self, starttime=None, endtime=None, pad=False, keep_empty=False, fill_value=None):
        ''' trim SAM object based on starttime and endtime. Both must be of type obspy.UTCDateTime 

            based on obspy.Stream.trim()

            keep_empty=True will retain dataframes that are either blank, or full of NaN's or 0's.
                       Default: False
            
            Note:
            - pad option and fill_value option not yet implemented
        '''
        if pad:
            print('pad option not yet supported')
            return
        if fill_value:
            print('fill_value option not yet supported')
            return
        if not starttime or not endtime:
            print('starttime and endtime required as ObsPy.UTCDateTime')
            return
        for id in self.dataframes:
            df = self.dataframes[id]
            mask = (df['time']  >= starttime.timestamp ) & (df['time'] <= endtime.timestamp )
            self.dataframes[id] = df.loc[mask]
        if not keep_empty:
            self.__remove_empty()
            
    def write(self, SAM_DIR, ext='pickle', overwrite=False, verbose=False):
        """
        Write SAM object to CSV or Pickle files (one per net.sta.loc.chan per year).

        Parameters
        ----------
        SAM_DIR : str or Path
            Base SAM directory.
        ext : {'csv', 'pickle'}
            Output format.
        overwrite : bool
            If True, replace any existing yearly file with the new dataframe for that year.
            If False, merge with existing file on disk.
        verbose : bool
            Print diagnostics.
        """
        if ext not in {"csv", "pickle"}:
            raise ValueError("ext must be 'csv' or 'pickle'")

        for seed_id, df in self.dataframes.items():
            if df is None or df.empty:
                continue

            if "time" not in df.columns:
                if verbose:
                    print(f"Skipping {seed_id}: no 'time' column")
                continue

            # ------------------------------------------------------------------
            # Normalize incoming dataframe
            # ------------------------------------------------------------------
            work = df.copy()

            work["time"] = pd.to_numeric(work["time"], errors="coerce")
            work = work.dropna(subset=["time"])

            if work.empty:
                continue

            # standardize column naming if needed
            if "std" in work.columns and "rms" not in work.columns:
                work = work.rename(columns={"std": "rms"})

            work = work.sort_values("time")
            work = work.drop_duplicates(subset=["time"], keep="last")
            work = work.reset_index(drop=True)

            # ------------------------------------------------------------------
            # Split by year, because a single dataframe may span multiple years
            # ------------------------------------------------------------------
            years = pd.to_datetime(work["time"], unit="s").dt.year

            for yyyy, year_df in work.groupby(years):
                year_df = year_df.copy()
                year_df = year_df.sort_values("time")
                year_df = year_df.drop_duplicates(subset=["time"], keep="last")
                year_df = year_df.reset_index(drop=True)

                if year_df.empty:
                    continue

                dt = self.get_sampling_interval(year_df)
                samfile = self.get_filename(SAM_DIR, seed_id, int(yyyy), dt, ext)
                samdir = os.path.dirname(samfile)

                if not os.path.isdir(samdir):
                    os.makedirs(samdir, exist_ok=True)

                # --------------------------------------------------------------
                # Overwrite mode: just write normalized yearly dataframe
                # --------------------------------------------------------------
                if overwrite or not os.path.isfile(samfile):
                    if verbose:
                        action = "Overwriting" if os.path.isfile(samfile) else "Writing"
                        print(f"{action} {samfile}")

                    if ext == "csv":
                        year_df.to_csv(samfile, index=False)
                    else:
                        year_df.to_pickle(samfile)
                    continue

                # --------------------------------------------------------------
                # Merge with existing file
                # --------------------------------------------------------------
                try:
                    if ext == "csv":
                        original_df = pd.read_csv(samfile)
                    else:
                        original_df = pd.read_pickle(samfile)
                except Exception as e:
                    if verbose:
                        print(f"Failed to read existing {samfile}: {e}")
                        print("Writing incoming dataframe only.")
                    original_df = pd.DataFrame(columns=year_df.columns)

                # Normalize existing dataframe
                if not original_df.empty:
                    if "time" not in original_df.columns:
                        if verbose:
                            print(f"Existing file {samfile} has no 'time' column; replacing it.")
                        original_df = pd.DataFrame(columns=year_df.columns)
                    else:
                        original_df = original_df.copy()
                        original_df["time"] = pd.to_numeric(original_df["time"], errors="coerce")
                        original_df = original_df.dropna(subset=["time"])

                        if "std" in original_df.columns and "rms" not in original_df.columns:
                            original_df = original_df.rename(columns={"std": "rms"})

                        original_df = original_df.sort_values("time")
                        original_df = original_df.drop_duplicates(subset=["time"], keep="last")
                        original_df = original_df.reset_index(drop=True)

                # Merge: keep new rows on duplicate timestamps
                combined_df = pd.concat([original_df, year_df], ignore_index=True, sort=False)
                combined_df = combined_df.sort_values("time")
                combined_df = combined_df.drop_duplicates(subset=["time"], keep="last")
                combined_df = combined_df.reset_index(drop=True)

                if verbose:
                    print(
                        f"Modifying {samfile} "
                        f"(existing={len(original_df)}, incoming={len(year_df)}, final={len(combined_df)})"
                    )

                if ext == "csv":
                    combined_df.to_csv(samfile, index=False)
                else:
                    combined_df.to_pickle(samfile)

    @staticmethod
    def check_units(st):
        good_st = st
        #print('SAM')
        return good_st
    
    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='RSAM'):
        network = id.split('.')[0]
        return os.path.join(SAM_DIR, name, network, '%s_%s_%4d_%ds.%s' % (name, id, year, sampling_interval, ext))

    @staticmethod
    def __get_npts(df):
        ''' return the number of rows of an SAM dataframe'''
        return len(df)

    @staticmethod
    def get_sampling_interval(df):
        """
        Return the median sampling interval in seconds.

        Assumes df['time'] stores Unix epoch seconds.
        """
        if df is None or df.empty or 'time' not in df.columns:
            return np.nan

        t = pd.to_numeric(df['time'], errors='coerce').dropna().to_numpy(dtype=float)

        if t.size < 2:
            return np.nan

        t = np.unique(np.sort(t))
        if t.size < 2:
            return np.nan

        diffs = np.diff(t)
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]

        if diffs.size == 0:
            return np.nan

        return float(np.median(diffs))

   
    
    def __get_trace_ids(self):
        return [id for id in self.dataframes]

            
    def __remove_empty(self):
        ''' remove empty dataframes from an SAM object - these are net.sta.loc.chan for which there are no non-zero data '''
        dfs_dict = self.dataframes.copy()
        for id in self.dataframes:
            df = self.dataframes[id]
            metrics = self.get_metrics(df=df)
            for metric in metrics:
                # Only check numeric columns
                if pd.api.types.is_numeric_dtype(df[metric]):
                    if (df[metric] == 0).all() or pd.isna(df[metric]).all():
                        dfs_dict[id] = dfs_dict[id].drop(columns=[metric])
            if len(df) == 0:
                del dfs_dict[id]
        self.dataframes = dfs_dict

    @staticmethod
    def _is_regular_time_dataframe(df, dt, time_col="time", tol=1e-6):
        """
        Return True if dataframe is already on a complete regular grid.

        Assumes `time_col` contains Unix epoch seconds.
        """
        if df is None or len(df) == 0:
            return True

        if time_col not in df.columns:
            return False

        t = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float)

        if np.any(~np.isfinite(t)):
            return False

        if len(t) == 1:
            return True

        # Must be strictly increasing with no duplicates
        dtimes = np.diff(t)
        if np.any(dtimes <= 0):
            return False

        # Must all match requested dt in seconds
        if not np.allclose(dtimes, float(dt), atol=tol, rtol=0.0):
            return False

        # Row count must match first/last implied span
        expected_n = int(round((t[-1] - t[0]) / float(dt))) + 1
        return len(df) == expected_n

    @staticmethod
    def _regularize_dataframe_time(df, dt, time_col="time", force=False):
        """
        Regularize dataframe onto a complete uniform time grid.

        Parameters
        ----------
        df : pandas.DataFrame
            Input dataframe with `time_col` in Unix epoch seconds.
        dt : float
            Sampling interval in seconds.
        time_col : str
            Name of time column.
        force : bool
            If False, return immediately when the dataframe is already regular.

        Returns
        -------
        pandas.DataFrame
            Regularized dataframe with `time_col` preserved as Unix epoch seconds.
        """
        if df is None or len(df) == 0:
            return df

        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"dt must be positive finite seconds, got {dt!r}")

        if not force and SAM._is_regular_time_dataframe(df, dt, time_col=time_col):
            print(
                f"Dataframe with {len(df)} rows is already on a regular "
                f"{dt:.3g} s grid based on column '{time_col}'"
            )
            return df

        print(
            f"Regularizing dataframe with {len(df)} rows onto a "
            f"{dt:.3g} s grid based on column '{time_col}'"
        )

        work = df.copy()

        if time_col not in work.columns:
            raise KeyError(f"Missing required time column: {time_col}")

        # Keep time internally as epoch seconds
        work[time_col] = pd.to_numeric(work[time_col], errors="coerce")
        work = work.dropna(subset=[time_col])

        if len(work) == 0:
            return work

        work = work.sort_values(time_col)
        work = work[~work[time_col].duplicated(keep="first")]

        if len(work) <= 1:
            return work.reset_index(drop=True)

        t0 = float(work[time_col].iloc[0])
        t1 = float(work[time_col].iloc[-1])

        # Build exact epoch-second grid
        n = int(round((t1 - t0) / dt)) + 1
        full_time = t0 + np.arange(n, dtype=float) * dt

        work = (
            work.set_index(time_col)
            .reindex(full_time)
            .rename_axis(time_col)
            .reset_index()
        )

        # Ensure plain float epoch seconds
        work[time_col] = pd.to_numeric(work[time_col], errors="coerce").astype(float)

        return work

    @staticmethod
    def reshape_trace_data(x, sampling_rate, sampling_interval):
        ''' reshape data vector from 1-D to 2-D to support vectorized loop for SAM computation '''
        # reshape the data vector into an array, so we can take matplotlib.pyplot.xticks(fontsize= )advantage of np.mean()
        s = np.size(x) # find the size of the data vector
        nc = int(sampling_rate * sampling_interval) # number of columns
        nr = int(s / nc) # number of rows
        x = x[0:nr*nc] # cut off any trailing samples
        y = x.reshape((nr, nc))
        return y
        
    def get_seed_ids(self):
        seed_ids = list(self.dataframes.keys())
        return seed_ids

    def get_metrics(self, df=None):
        if isinstance(df, pd.DataFrame):
            cols = df.columns
        else:
            seed_ids = self.get_seed_ids()
            cols = self.dataframes[seed_ids[0]].columns
        return [c for c in cols if c not in ("time", "date", "coverage", "fratio")]

    def __str__(self):
        lines = [f"{self.__class__.__name__} object:"]

        def safe(label, func):
            """Evaluate a property or method without breaking __str__."""
            try:
                value = func()
                lines.append(f"{label}: {value}")
            except Exception as e:
                lines.append(f"{label}: <ERROR: {type(e).__name__}: {e}>")

        # Basic properties
        safe("SEED ids", lambda: self.get_seed_ids())
        safe("Number of SEED ids", lambda: len(self))
        safe("Start time", lambda: self.starttime)
        safe("End time", lambda: self.endtime)
        safe("Duration (s)", lambda: self.duration)
        safe("Sampling interval (s)", lambda: self.sampling_interval)
        safe("Metrics", lambda: ", ".join(self.metrics))

        # Dataframes
        try:
            dataframes = self.dataframes

            if not dataframes:
                lines.append("Dataframes: <empty>")
            else:
                for trid, df in dataframes.items():
                    try:
                        if df is None:
                            lines.append(f"{trid}: <None>")
                            continue

                        if df.empty:
                            lines.append(f"{trid}: <empty dataframe>")
                            continue

                        lines.append(
                            f"{trid}: {len(df)} rows, "
                            f"{len(df.columns)} columns "
                            f"{list(df.columns)}"
                        )

                        if "median" in df.columns:
                            av = df["median"].median()
                            lines.append(f"  median={av:.3g}")

                        elif "mean" in df.columns:
                            av = df["mean"].mean()
                            lines.append(f"  mean={av:.3g}")

                        elif "energy" in df.columns:
                            av = df["energy"].sum()
                            lines.append(f"  energy={av:.3g}")

                    except Exception as e:
                        lines.append(
                            f"{trid}: <ERROR: {type(e).__name__}: {e}>"
                        )

        except Exception as e:
            lines.append(
                f"Dataframes: <ERROR: {type(e).__name__}: {e}>"
            )

        return "\n".join(lines)
    
    def __len__(self):
        return len(self.dataframes)
    
    @property
    def size(self):
        """
        Summary size information for this SAM object.

        Returns
        -------
        dict
            {
                "n_seed_ids": int,
                "max_rows": int,
                "n_columns": int,
            }
        """
        if not self.dataframes:
            return {
                "n_seed_ids": 0,
                "max_rows": 0,
                "n_columns": 0,
            }

        nonempty = [
            df for df in self.dataframes.values()
            if df is not None
        ]

        if not nonempty:
            return {
                "n_seed_ids": len(self.dataframes),
                "max_rows": 0,
                "n_columns": 0,
            }

        max_rows = max(len(df) for df in nonempty)

        # assume all SAM dataframes should have the same schema;
        # use the dataframe with the most columns just in case
        n_columns = max(len(df.columns) for df in nonempty)

        return {
            "n_seed_ids": len(self.dataframes),
            "max_rows": max_rows,
            "n_columns": n_columns,
        }
    
    @property
    def sampling_interval(self):
        """
        Return the representative sampling interval in seconds.

        Chooses the dataframe with the largest number of rows, since that is
        usually the most reliable / most complete member of the collection.
        """
        best_df = None
        best_n = 0

        for df in self.dataframes.values():
            if df is None or df.empty:
                continue
            if "time" not in df.columns:
                continue

            n = len(df)
            if n > best_n:
                best_df = df
                best_n = n

        if best_df is None:
            return None

        dt = self.get_sampling_interval(best_df)
        return None if not np.isfinite(dt) else float(dt)

    @staticmethod
    def __get_valid_times(df, non_null=False, metric="mean"):
        """
        Extract valid timestamps from an SAM dataframe.

        Parameters
        ----------
        df : pandas.DataFrame
            SAM dataframe containing 'time' (Unix epoch seconds)
            or 'date' (datetime).

        non_null : bool, default False
            If True, retain only timestamps for which the specified
            metric has a finite value.

        metric : str, default 'mean'
            Metric column used when non_null=True.

        Returns
        -------
        numpy.ndarray
            Valid Unix epoch timestamps as float64.

        Notes
        -----
        - NaN and infinite timestamps are always excluded.
        - When non_null=True, NaN and infinite metric values are excluded.
        - Zero is considered a valid measurement.
        - The dataframe is not modified.
        """
        if df is None or df.empty:
            return np.array([], dtype=float)

        if "time" in df.columns:
            times = pd.to_numeric(
                df["time"], errors="coerce"
            ).to_numpy(dtype=float)

        elif "date" in df.columns:
            dates = pd.to_datetime(
                df["date"], errors="coerce", utc=True
            )
            times = dates.astype("int64").to_numpy(dtype=float) / 1e9
            times[dates.isna().to_numpy()] = np.nan

        else:
            return np.array([], dtype=float)

        valid = np.isfinite(times)

        if non_null:
            if metric not in df.columns:
                return np.array([], dtype=float)

            values = pd.to_numeric(
                df[metric], errors="coerce"
            ).to_numpy(dtype=float)

            valid &= np.isfinite(values)

        return times[valid]


    @staticmethod
    def __get_starttime(df, non_null=False, metric="mean"):
        """
        Return the earliest timestamp in an SAM dataframe.

        Parameters
        ----------
        df : pandas.DataFrame
            SAM dataframe.

        non_null : bool, default False
            If True, consider only rows with finite values
            in the specified metric.

        metric : str, default 'mean'
            Metric used to determine valid measurements.

        Returns
        -------
        obspy.UTCDateTime or None
        """
        times = SAM.__get_valid_times(
            df, non_null=non_null, metric=metric
        )

        if times.size == 0:
            return None

        return UTCDateTime(float(np.min(times)))


    @staticmethod
    def __get_endtime(df, non_null=False, metric="mean"):
        """
        Return the latest sample timestamp in an SAM dataframe.

        Does not add the sampling interval.

        Parameters
        ----------
        df : pandas.DataFrame
            SAM dataframe.

        non_null : bool, default False
            If True, consider only rows with finite values
            in the specified metric.

        metric : str, default 'mean'
            Metric used to determine valid measurements.

        Returns
        -------
        obspy.UTCDateTime or None
        """
        times = SAM.__get_valid_times(
            df, non_null=non_null, metric=metric
        )

        if times.size == 0:
            return None

        return UTCDateTime(float(np.max(times)))


    def get_starttime(self, non_null=False, metric="mean"):
        """
        Return the earliest start time across all SAM dataframes.

        Parameters
        ----------
        non_null : bool, default False
            If True, consider only finite values of `metric`.

        metric : str, default 'mean'
            Metric used to determine valid measurements.

        Returns
        -------
        obspy.UTCDateTime or None

        Examples
        --------
        >>> sam.get_starttime()
        >>> sam.get_starttime(non_null=True)
        >>> sam.get_starttime(non_null=True, metric="rms")
        """
        starts = []

        for df in self.dataframes.values():
            t = self.__get_starttime(
                df,
                non_null=non_null,
                metric=metric,
            )

            if t is not None:
                starts.append(t)

        return min(starts) if starts else None


    def get_endtime(self, non_null=False, metric="mean",
                    exclusive=True):
        """
        Return the latest end time across all SAM dataframes.

        Parameters
        ----------
        non_null : bool, default False
            If True, consider only finite values of `metric`.

        metric : str, default 'mean'
            Metric used to determine valid measurements.

        exclusive : bool, default True
            If True, return the end of the final sampling interval:

                last_sample_time + sampling_interval

            If False, return the timestamp of the final sample.

        Returns
        -------
        obspy.UTCDateTime or None

        Examples
        --------
        >>> sam.get_endtime()
        >>> sam.get_endtime(non_null=True)
        >>> sam.get_endtime(non_null=True, exclusive=False)
        """
        ends = []

        for df in self.dataframes.values():

            t = self.__get_endtime(
                df,
                non_null=non_null,
                metric=metric,
            )

            if t is None:
                continue

            if exclusive:
                dt = self.get_sampling_interval(df)

                if np.isfinite(dt) and dt > 0:
                    t += float(dt)

            ends.append(t)

        return max(ends) if ends else None


    def get_duration(self, non_null=False, metric="mean"):
        """
        Return the duration of the combined SAM object in seconds.

        Duration spans the earliest start and latest exclusive end
        across all dataframes.

        Parameters
        ----------
        non_null : bool, default False
            If True, use the extent of finite measurements.

        metric : str, default 'mean'
            Metric used to determine valid measurements.

        Returns
        -------
        float or None

        Notes
        -----
        This is the elapsed time span, not the cumulative duration
        of valid measurements. Internal gaps are included.
        """
        start = self.get_starttime(
            non_null=non_null,
            metric=metric,
        )

        end = self.get_endtime(
            non_null=non_null,
            metric=metric,
        )

        if start is None or end is None:
            return None

        return float(end - start)


    @property
    def starttime(self):
        """
        Earliest timestamp across all dataframes.

        Includes rows containing missing metric values.
        """
        return self.get_starttime(non_null=False)


    @property
    def endtime(self):
        """
        Latest exclusive end time across all dataframes.

        Includes rows containing missing metric values.
        """
        return self.get_endtime(non_null=False)


    @property
    def duration(self):
        """
        Total elapsed time span in seconds, including missing data.
        """
        return self.get_duration(non_null=False)


    def trim_to_data(
        self,
        metric="mean",
        per_station=False,
        inplace=False,
        drop_empty=True,
    ):
        """
        Trim leading and trailing intervals containing no valid data.

        Internal gaps are preserved.

        Parameters
        ----------
        metric : str, default 'mean'
            Metric used to identify valid measurements.

        per_station : bool, default False
            If False, trim all dataframes to the common network-wide
            interval containing valid measurements.

            If True, trim each dataframe independently to its
            own first and last valid measurement.

        inplace : bool, default False
            If True, modify the existing object.

            If False, return a new object.

        drop_empty : bool, default True
            If True, remove dataframes containing no finite values
            in the selected metric.

        Returns
        -------
        SAM or subclass
            Trimmed object.

        Notes
        -----
        - Missing values within the retained interval are preserved.
        - Zero is treated as a valid measurement.
        - The first and last valid samples are included.
        - The sampling interval is not changed.
        """
        if not per_station:
            global_start = self.get_starttime(
                non_null=True,
                metric=metric,
            )

            global_end = self.get_endtime(
                non_null=True,
                metric=metric,
                exclusive=False,
            )

            if global_start is None or global_end is None:
                global_tmin = None
                global_tmax = None
            else:
                global_tmin = float(global_start.timestamp)
                global_tmax = float(global_end.timestamp)

        new_dataframes = {}

        for seed_id, df in self.dataframes.items():

            if df is None or df.empty:
                if not drop_empty and df is not None:
                    new_dataframes[seed_id] = df.copy()
                continue

            if metric not in df.columns:
                if not drop_empty:
                    new_dataframes[seed_id] = df.copy()
                continue

            if "time" not in df.columns:
                if not drop_empty:
                    new_dataframes[seed_id] = df.copy()
                continue

            times = pd.to_numeric(
                df["time"], errors="coerce"
            ).to_numpy(dtype=float)

            values = pd.to_numeric(
                df[metric], errors="coerce"
            ).to_numpy(dtype=float)

            valid = np.isfinite(times) & np.isfinite(values)

            if not valid.any():
                if not drop_empty:
                    new_dataframes[seed_id] = df.copy()
                continue

            if per_station:
                tmin = float(np.min(times[valid]))
                tmax = float(np.max(times[valid]))

            else:
                if global_tmin is None:
                    if not drop_empty:
                        new_dataframes[seed_id] = df.copy()
                    continue

                tmin = global_tmin
                tmax = global_tmax

            mask = (
                np.isfinite(times)
                & (times >= tmin)
                & (times <= tmax)
            )

            trimmed = (
                df.loc[mask]
                .copy()
                .reset_index(drop=True)
            )

            if not trimmed.empty or not drop_empty:
                new_dataframes[seed_id] = trimmed

        if inplace:
            self.dataframes = new_dataframes
            return self

        return self.__class__(
            dataframes=new_dataframes,
            sampling_interval=self.sampling_interval,
        )
    
    @property
    def seed_ids(self):
        """Return the list of SEED IDs in this SAM object."""
        return self.get_seed_ids()
    
    @property
    def metrics(self):
        """Return the list of metric columns in the first non-empty dataframe."""
        for df in self.dataframes.values():
            if df is not None and not df.empty:
                return self.get_metrics(df)
        return []   
    
    @staticmethod
    def _peak_from_dataframe(
        df: pd.DataFrame,
        metric: str,
    ) -> dict:
        """
        Return peak time and amplitude for a given metric.

        Assumes df['time'] is Unix epoch seconds.

        Returns
        -------
        dict
            Keys:
            - peak_time_epoch : float
            - peak_time       : pandas.Timestamp
            - peak_amplitude  : float
            - metric          : str
            - n_rows          : int
        """
        if df is None or len(df) == 0:
            return {
                "peak_time_epoch": np.nan,
                "peak_time": pd.NaT,
                "peak_amplitude": np.nan,
                "metric": metric,
                "n_rows": 0,
            }

        if metric not in df.columns:
            raise KeyError(f"Metric '{metric}' not found in dataframe columns: {df.columns.tolist()}")

        if "time" not in df.columns:
            raise KeyError("Dataframe must contain a 'time' column (epoch seconds).")

        # Clean inputs
        t = pd.to_numeric(df["time"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(df[metric], errors="coerce").to_numpy(dtype=float)

        valid = np.isfinite(t) & np.isfinite(y)

        if not np.any(valid):
            return {
                "peak_time_epoch": np.nan,
                "peak_time": pd.NaT,
                "peak_amplitude": np.nan,
                "metric": metric,
                "n_rows": len(df),
            }

        t = t[valid]
        y = y[valid]

        i = np.argmax(y)
        peak_epoch = float(t[i])

        return {
            "peak_time_epoch": peak_epoch,
            "peak_time": pd.to_datetime(peak_epoch, unit="s", utc=True),
            "peak_amplitude": float(y[i]),
            "metric": metric,
            "n_rows": len(df),
        }

    def get_peak(
        self,
        seed_id: str,
        metric: str,
    ) -> dict:
        """
        Get peak RSAM value for a single seed ID and metric.

        Parameters
        ----------
        seed_id : str
        metric : str
            Column name (e.g. "mean", "median", "max")

        Returns
        -------
        dict
        """
        if seed_id not in self.dataframes:
            raise KeyError(f"{seed_id} not found in RSAM dataframes.")

        out = self._peak_from_dataframe(self.dataframes[seed_id], metric)
        out["seed_id"] = seed_id
        return out

    def get_peak_dataframe(
        self,
        metric: str,
    ) -> pd.DataFrame:
        """
        Build a dataframe of peak RSAM values for all seed IDs.

        Parameters
        ----------
        metric : str
            Column to compute peak from.

        Returns
        -------
        pandas.DataFrame
            Columns:
            - seed_id
            - peak_time_epoch
            - peak_time
            - peak_amplitude
            - metric
            - n_rows
        """
        rows = []

        for seed_id, df in self.dataframes.items():
            try:
                row = self._peak_from_dataframe(df, metric)
                row["seed_id"] = seed_id
            except Exception as e:
                row = {
                    "seed_id": seed_id,
                    "peak_time_epoch": np.nan,
                    "peak_time": pd.NaT,
                    "peak_amplitude": np.nan,
                    "metric": metric,
                    "n_rows": 0 if df is None else len(df),
                    "error": str(e),
                }
            rows.append(row)

        out = pd.DataFrame(rows)

        if "peak_time" in out.columns:
            out["peak_time"] = pd.to_datetime(out["peak_time"], errors="coerce", utc=True)
            out = out.sort_values(["peak_time", "seed_id"], na_position="last").reset_index(drop=True)

        return out
    
class RSAM(SAM):
        
    @staticmethod
    def check_units(st):
        #print('RSAM')
        good_st = Stream()
        for tr in st:
            if 'units' in tr.stats:
                u = tr.stats['units'].upper()
                if u == 'COUNTS':
                    good_st.append(tr)
            else: # for RSAM, ok if no units
                tr.stats.units = 'Counts'
                good_st.append(tr)
        return good_st
        
    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='RSAM'):
        return SAM.get_filename(SAM_DIR, id, year, sampling_interval, ext, name=name)

    '''
    @classmethod
    def readRSAMbinary(cls, SAM_DIR=None, station=None, stime=None, etime=None,
                    filepath=None, sampling_interval=60, verbose=False,
                    convert_legacy_ids_using_this_network=None,
                    fill_missing_with=0.0):
        """
        Read RSAM binary file(s) and return an RSAM object.

        Either:
        - provide `filepath`, `stime`, and `etime` to read a single file, or
        - provide `SAM_DIR`, `station`, `stime`, and `etime` to read from structured archive.

        `station` may be a string or list.

        Parameters
        ----------
        fill_missing_with : float or None
            Value used to replace missing RSAM samples. Use 0.0 to replace NaNs
            with zero, or None to preserve NaNs.
        """

        def _sanitize_rsam_values(values, missing_sentinel=-998.0, fill_value=0.0):
            data = np.asarray(values, dtype=np.float32)

            # Legacy missing-value marker
            data[data == missing_sentinel] = np.nan

            # Catch actual NaNs/Infs that may already exist in the binary file
            data[~np.isfinite(data)] = np.nan

            # Optionally replace all missing values
            if fill_value is not None:
                data = np.nan_to_num(
                    data,
                    nan=fill_value,
                    posinf=fill_value,
                    neginf=fill_value
                )

            return data

        def read_single_file(filepath, stime, etime):
            if not os.path.isfile(filepath):
                raise FileNotFoundError(f"File not found: {filepath}")
            if verbose:
                print(f"Reading {filepath}")

            records_per_day = int(86400 / sampling_interval)
            values = []

            with open(filepath, "rb") as f:
                f.seek(4 * records_per_day)  # skip first day?
                while True:
                    bytes_read = f.read(4)
                    if len(bytes_read) < 4:
                        break
                    v = struct.unpack("f", bytes_read)[0]
                    values.append(v)

            data = _sanitize_rsam_values(values, fill_value=fill_missing_with)
            tr = Trace(data=data)

            filename = os.path.basename(filepath)
            station_code = ''.join(filter(str.isalpha, filename))

            match = re.search(r'(\d{2,4})', filename)
            if match:
                ystr = match.group(1)
                year = int(ystr) if len(ystr) == 4 else (
                    2000 + int(ystr) if int(ystr) < 50 else 1900 + int(ystr)
                )
            else:
                raise ValueError("No year found in filename")

            tr.stats.starttime = UTCDateTime(year, 1, 1)
            tr.stats.station = station_code
            tr.stats.delta = sampling_interval

            tr.trim(stime, etime, pad=False)

            if convert_legacy_ids_using_this_network and not tr.stats.network:
                #fix_trace_id(tr, legacy=True, netcode=convert_legacy_ids_using_this_network)
                fix_legacy_vdap_id(tr, network=convert_legacy_ids_using_this_network, add_T=False)
            return tr

        def read_structured_file(station, year):
            file_path = os.path.join(SAM_DIR, f"{station}{year}.DAT")
            if not os.path.isfile(file_path):
                if verbose:
                    print(f"{file_path} not found")
                return None

            days = 366 if year % 4 == 0 else 365
            records = days * int(86400 / sampling_interval)
            values = []

            with open(file_path, "rb") as f:
                f.seek(4 * int(86400 / sampling_interval))  # skip first day?
                for _ in range(records):
                    bytes_read = f.read(4)
                    if len(bytes_read) < 4:
                        break
                    v = struct.unpack("f", bytes_read)[0]
                    values.append(v)

            data = _sanitize_rsam_values(values, fill_value=fill_missing_with)
            tr = Trace(data=data)

            tr.stats.starttime = UTCDateTime(year, 1, 1)
            tr.stats.station = station
            tr.stats.delta = sampling_interval

            tr.trim(stime, etime, pad=False)

            if convert_legacy_ids_using_this_network and not tr.stats.network:
                #fix_trace_id(tr, legacy=True, netcode=convert_legacy_ids_using_this_network)
                fix_legacy_vdap_id(tr, network=convert_legacy_ids_using_this_network)  
            return tr

        if filepath:
            tr = read_single_file(filepath, stime, etime)
            return cls(stream=Stream([tr]), sampling_interval=sampling_interval)

        if isinstance(station, list):
            traces = []
            for sta in station:
                try:
                    obj = cls.readRSAMbinary(
                        SAM_DIR=SAM_DIR,
                        station=sta,
                        stime=stime,
                        etime=etime,
                        sampling_interval=sampling_interval,
                        verbose=verbose,
                        convert_legacy_ids_using_this_network=convert_legacy_ids_using_this_network,
                        fill_missing_with=fill_missing_with
                    )
                    if obj and len(obj) > 0:
                        sta_stream = obj.to_stream()
                        if len(sta_stream) > 0:
                            tr = sta_stream[0]
                            if np.any(np.isfinite(tr.data)) and np.any(tr.data != 0):
                                traces.append(tr)
                except Exception as e:
                    print(f"Error reading station {sta}: {e}")
            return cls(stream=Stream(traces), sampling_interval=sampling_interval)

        if isinstance(station, str):
            traces = []
            for year in range(stime.year, etime.year + 1):
                tr = read_structured_file(station, year)
                if tr is not None:
                    traces.append(tr)

            if traces:
                stream = Stream(traces).merge(method=0, fill_value=fill_missing_with)
                return cls(stream=stream, sampling_interval=sampling_interval)

        raise ValueError("Invalid arguments provided to readRSAMbinary.")    
    '''
    
    @classmethod
    def readRSAMbinary(
        cls,
        SAM_DIR=None,
        station=None,
        stime=None,
        etime=None,
        filepath=None,
        sampling_interval=600,
        verbose=False,
        convert_legacy_ids_using_this_network=None,
        fill_missing_with=None,
        skip_first_day=True,
        byteorder="native",
    ):
        """
        Read legacy VDAP RSAM binary files into an RSAM object.

        Archived RSAM values are preserved directly. They are NOT
        passed through SAM's waveform-processing constructor.

        Parameters
        ----------
        SAM_DIR : str or Path, optional
            Directory containing legacy RSAM files.

        station : str or list[str], optional
            Station code(s) for structured archive reading.

        stime, etime : obspy.UTCDateTime, optional
            Requested time interval. Inclusive endpoints.

        filepath : str or Path, optional
            Read one legacy RSAM file directly.

        sampling_interval : float
            RSAM sampling interval in seconds.
            Typically 60 or 600 seconds. Default 600.

        verbose : bool
            Print file-reading diagnostics.

        convert_legacy_ids_using_this_network : str, optional
            Network code for legacy SEED-ID conversion.

        fill_missing_with : float or None
            Replacement for missing values.
            None preserves NaNs (recommended).

        skip_first_day : bool
            Skip the first day's records. Default True,
            matching the original legacy reader.

        byteorder : {'native', 'little', 'big'}
            Binary float32 byte order.

        Returns
        -------
        RSAM
            RSAM object containing dataframes with columns:
            time, mean.

        Notes
        -----
        Legacy files may contain 366 days of records even for
        non-leap years, with the first day representing padding.

        The time axis is assumed to begin at January 1 after
        skipping the first day. This convention should be
        verified against the original archive documentation.
        """

        import os
        import re
        import numpy as np
        import pandas as pd

        from pathlib import Path
        from obspy import UTCDateTime

        if sampling_interval <= 0:
            raise ValueError("sampling_interval must be positive")

        records_per_day = 86400 / sampling_interval

        if not float(records_per_day).is_integer():
            raise ValueError(
                "sampling_interval must divide 86400 exactly"
            )

        records_per_day = int(records_per_day)

        dtype_map = {
            "native": "=f4",
            "little": "<f4",
            "big": ">f4",
        }

        if byteorder not in dtype_map:
            raise ValueError(
                "byteorder must be 'native', 'little', or 'big'"
            )

        dtype = np.dtype(dtype_map[byteorder])

        if stime is not None:
            stime = UTCDateTime(stime)

        if etime is not None:
            etime = UTCDateTime(etime)

        if stime is not None and etime is not None:
            if etime < stime:
                raise ValueError("etime must not precede stime")

        def parse_filename(path):
            """
            Parse legacy names such as PPOZ91.DAT.
            """
            name = Path(path).stem.upper()

            match = re.fullmatch(
                r"([A-Z0-9]+?)(\d{2}|\d{4})",
                name
            )

            if not match:
                raise ValueError(
                    f"Cannot parse station/year from {path}"
                )

            station_code = match.group(1)
            year_text = match.group(2)

            if len(year_text) == 2:
                yy = int(year_text)
                year = 2000 + yy if yy < 50 else 1900 + yy
            else:
                year = int(year_text)

            return station_code, year

        def make_trace_id(station_code):
            """
            Construct a stable legacy trace ID.

            Preserve the original four-character station/component
            identifier unless explicit legacy conversion is requested.
            """
            if convert_legacy_ids_using_this_network:
                from obspy import Trace

                tr = Trace(data=np.empty(0, dtype=np.float32))
                tr.stats.station = station_code

                fix_legacy_vdap_id(
                    tr,
                    network=convert_legacy_ids_using_this_network,
                    add_T=False,
                )

                return tr.id

            return f"..{station_code}."

        def read_file(path):
            path = Path(path)

            if not path.is_file():
                raise FileNotFoundError(path)

            station_code, year = parse_filename(path)

            if verbose:
                print(f"Reading {path}")

            # Read the complete binary file.
            values = np.fromfile(path, dtype=dtype)

            if skip_first_day:
                if len(values) <= records_per_day:
                    raise ValueError(
                        f"{path.name}: file too short to skip first day"
                    )

                values = values[records_per_day:]

            # Convert to native float32 and sanitize missing values.
            data = values.astype(np.float32, copy=True)

            data[data == -998.0] = np.nan
            data[~np.isfinite(data)] = np.nan

            # Time axis begins January 1 after optional padding.
            start = UTCDateTime(year, 1, 1)

            times = (
                start.timestamp
                + np.arange(len(data), dtype=np.float64)
                * sampling_interval
            )

            # Restrict to the calendar year. This also handles
            # annual files with additional trailing padding.
            year_end = UTCDateTime(year + 1, 1, 1)

            mask = times < year_end.timestamp

            if stime is not None:
                mask &= times >= stime.timestamp

            if etime is not None:
                mask &= times <= etime.timestamp

            times = times[mask]
            data = data[mask]

            if fill_missing_with is not None:
                data = np.nan_to_num(
                    data,
                    nan=fill_missing_with,
                    posinf=fill_missing_with,
                    neginf=fill_missing_with,
                )

            df = pd.DataFrame({
                "time": times,
                "mean": data,
            })

            trace_id = make_trace_id(station_code)

            if verbose:
                finite = np.isfinite(data)

                print(
                    f"  Station: {station_code}\n"
                    f"  Year: {year}\n"
                    f"  Interval: {sampling_interval} s\n"
                    f"  Samples: {len(data)}\n"
                    f"  Finite: {finite.sum()}\n"
                    f"  Missing: {(~finite).sum()}"
                )

            return trace_id, df

        # -----------------------------------------------------
        # Determine which files to read.
        # -----------------------------------------------------

        if filepath is not None:

            paths = [Path(filepath)]

        else:

            if SAM_DIR is None:
                raise ValueError(
                    "Provide filepath or SAM_DIR"
                )

            if station is None:
                raise ValueError(
                    "Provide station when using SAM_DIR"
                )

            if stime is None or etime is None:
                raise ValueError(
                    "stime and etime are required for "
                    "structured archive reading"
                )

            if isinstance(station, str):
                stations = [station]
            else:
                stations = list(station)

            paths = []

            for sta in stations:
                for year in range(
                    stime.year,
                    etime.year + 1
                ):
                    # Support both 2-digit and 4-digit years.
                    candidates = [
                        Path(SAM_DIR) / f"{sta}{year % 100:02d}.DAT",
                        Path(SAM_DIR) / f"{sta}{year}.DAT",
                    ]

                    for candidate in candidates:
                        if candidate.is_file():
                            paths.append(candidate)
                            break

        # -----------------------------------------------------
        # Read and combine dataframes.
        # -----------------------------------------------------

        dataframes = {}

        for path in paths:

            try:
                trace_id, df = read_file(path)

                if trace_id in dataframes:
                    dataframes[trace_id] = pd.concat(
                        [dataframes[trace_id], df],
                        ignore_index=True,
                    )
                else:
                    dataframes[trace_id] = df

            except Exception as exc:
                if filepath is not None:
                    raise

                if verbose:
                    print(
                        f"Error reading {path}: "
                        f"{type(exc).__name__}: {exc}"
                    )

        # Sort, remove duplicate timestamps, and reset index.
        for trace_id, df in dataframes.items():

            df = (
                df.sort_values("time")
                .drop_duplicates(
                    subset="time",
                    keep="last",
                )
                .reset_index(drop=True)
            )

            dataframes[trace_id] = df

        # IMPORTANT:
        # Construct directly from existing RSAM dataframes.
        # Do not pass RSAM samples through SAM(stream=...).
        return cls(
            dataframes=dataframes,
            sampling_interval=sampling_interval,
        )

########################################################################################################################

class VSAM(SAM):
    # Before calling, make sure tr.stats.units is fixed to correct units.

    @staticmethod
    def check_units(st):
        for tr in st:
            if str(tr.stats.get('units', '')).strip().upper() != 'M/S':
                raise ValueError(f"VSAM requires calibrated velocity in m/s for {tr.id}; "
                                 f"got {tr.stats.get('units', '<missing>')}. "
                                 "Channel codes and floating-point dtype do not establish physical units.")
        return st

    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='VSAM'):
        return SAM.get_filename(SAM_DIR, id, year, sampling_interval, ext, name=name)

    @staticmethod
    def compute_geometrical_spreading_correction(this_distance_km, chan, surfaceWaves=False, wavespeed_kms=3.0, peakf=2.0):
        return geom_spread_amp(this_distance_km, chan=chan, surface_waves=surfaceWaves,
                            wavespeed_kms=wavespeed_kms, peakf_hz=peakf, out_dtype="float32")

    @staticmethod
    def compute_inelastic_attenuation_correction(this_distance_km, peakf, wavespeed_kms, Q):
        return inelastic_amp(this_distance_km, peakf_hz=peakf, wavespeed_kms=wavespeed_kms, Q=Q, out_dtype="float32")

    def compute_total_amp_correction(self, dist_km, chan, *, surfaceWaves, wavespeed_kms, peakf, Q, out_dtype="float32"):
        return total_amp_correction(dist_km, chan=chan, surface_waves=surfaceWaves,
                                    wavespeed_kms=wavespeed_kms, peakf_hz=peakf, Q=Q, out_dtype=out_dtype)
      
    def reduce(self, inventory, source, surfaceWaves=False, Q=None, wavespeed_kms=None, fixpeakf=None):
        warnings.warn("Reduced amplitudes depend on propagation, attenuation and source assumptions; verify before scientific interpretation.", UserWarning, stacklevel=2)
        # if the original Trace objects had coordinates attached, add a method in SAM to save those
        # in self.inventory. And add to SAM __init___ the possibility to pass an inventory object.
        
        #print(self)
        # Otherwise, need to pass an inventory here.
        if not wavespeed_kms:
            if surfaceWaves:
                wavespeed_kms=2 # km/s
            else:
                wavespeed_kms=3 # km/s
        
        # Need to pass a source too, which should be a dict with name, lat, lon, elev.
        #print(f'SCAFFOLD: {inventory}')
        distance_km, coordinates = self.get_distance_km(inventory, source)

        corrected_dataframes = {}
        for seed_id, df0 in self.dataframes.items():
            if not seed_id in distance_km:
                continue
            df = df0.copy()
            this_distance_km = distance_km[seed_id]
            ratio = df['VT'].sum()/df['LP'].sum()
            if fixpeakf:
                peakf = fixpeakf
            else:
                peakf = np.sqrt(ratio) * 4
            net, sta, loc, chan = seed_id.split('.')    
            g_amp = self.compute_geometrical_spreading_correction(this_distance_km, chan,
                                                                surfaceWaves=surfaceWaves,
                                                                wavespeed_kms=wavespeed_kms, peakf=peakf)
            iac  = self.compute_inelastic_attenuation_correction(this_distance_km, peakf, wavespeed_kms, Q)

            for col in df.columns:
                if col in self.get_metrics():
                    # VLP uses a different peakf:
                    if col == 'VLP':
                        g_amp_vlp = self.compute_geometrical_spreading_correction(this_distance_km, chan,
                                                                                surfaceWaves=surfaceWaves,
                                                                                wavespeed_kms=wavespeed_kms, peakf=0.06)
                        iac_vlp   = self.compute_inelastic_attenuation_correction(this_distance_km, 0.06, wavespeed_kms, Q)
                        df[col] = df[col] * g_amp_vlp * iac_vlp * 1e7
                    else:
                        df[col] = df[col] * g_amp * iac * 1e7                  
            corrected_dataframes[seed_id] = df
        return corrected_dataframes
    
    def compute_reduced_velocity(self, inventory, source, surfaceWaves=False, Q=None, wavespeed_kms=None, peakf=None):
        corrected_dataframes = self.reduce(inventory, source, surfaceWaves=surfaceWaves, Q=Q, wavespeed_kms=wavespeed_kms, fixpeakf=peakf)
        if surfaceWaves:
            return VRS(dataframes=corrected_dataframes)
        else:
            return VR(dataframes=corrected_dataframes)
        

class DSAM(VSAM):
    
    @staticmethod
    def check_units(st):
        for tr in st:
            if str(tr.stats.get('units', '')).strip().upper() != 'M':
                raise ValueError(f"DSAM requires calibrated displacement in m for {tr.id}; "
                                 f"got {tr.stats.get('units', '<missing>')}. "
                                 "Channel codes and floating-point dtype do not establish physical units.")
        return st

    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='DSAM'):
        return SAM.get_filename(SAM_DIR, id, year, sampling_interval, ext, name=name)

    def compute_reduced_displacement(self, inventory, source, surfaceWaves=False, Q=None, wavespeed_kms=2.0, peakf=None):
        corrected_dataframes = self.reduce(inventory, source, surfaceWaves=surfaceWaves, Q=Q, wavespeed_kms=wavespeed_kms, fixpeakf=peakf)
        if surfaceWaves:
            return DRS(dataframes=corrected_dataframes)
        else:
            return DR(dataframes=corrected_dataframes)



class VSEM(VSAM):

    def __init__(self, dataframes=None, stream=None, sampling_interval=60.0,
                 filter=(0.5, 18.0), bands=None, corners=4, verbose=False,
                 align="utc"):
        """Integrated squared velocity per UTC-aligned window (m²/s).

        ``energy`` and named band columns are integrals of v² dt, not joules.
        All windows are retained; ``coverage`` describes observed input data.
        Invalid/filtered-out samples never contribute zero energy silently.
        """
        self.dataframes = {}
        if isinstance(dataframes, dict):
            self.dataframes = {k: v.copy(deep=True) for k, v in dataframes.items()
                               if isinstance(v, pd.DataFrame)}
            if self.dataframes:
                return
        if stream is None:
            return
        if not isinstance(stream, Stream):
            raise TypeError("stream must be an ObsPy Stream")
        if sampling_interval < 1:
            raise ValueError("sampling_interval must be at least 1 second")
        if align not in ("utc", "start"):
            raise ValueError("align must be 'utc' or 'start'")
        if bands is None:
            bands = {'VLP': (0.02, 0.2), 'LP': (0.5, 4.), 'VT': (4., 18.)}
        if filter is not None and not (0 < filter[0] < filter[1]):
            raise ValueError("filter must be (positive_low, higher_high) or None")
        for name, limits in bands.items():
            if not (0 < limits[0] < limits[1]):
                raise ValueError(f"Invalid frequency band {name}: {limits}")
        self._validate_units(stream)
        for tr in stream:
            fs = float(tr.stats.sampling_rate)
            if fs <= 0:
                raise ValueError(f"{tr.id}: invalid sampling rate {fs}")
            expected = fs * sampling_interval
            if not np.isclose(expected, round(expected), rtol=0, atol=1e-6):
                raise ValueError(f"{tr.id}: window duration * sampling rate must be integer")
            expected = int(round(expected))
            raw = np.ma.asarray(tr.data, dtype=float)
            x = np.asarray(raw.filled(np.nan), dtype=float).copy()
            x[~np.isfinite(x)] = np.nan
            if not np.isfinite(x).any():
                continue
            #x -= np.nanmean(x)
            start = float(tr.stats.starttime.timestamp)
            period = float(sampling_interval)
            anchor = 0.0 if align == 'utc' else start
            indices = np.floor((start + np.arange(len(x)) / fs - anchor) / period + 1e-10).astype(np.int64)
            first, last = int(indices.min()), int(indices.max())
            nwin = last - first + 1
            if nwin > 10_000_000:
                raise ValueError(f"{tr.id}: unreasonable number of windows")
            bins = indices - first
            timestamps = anchor + (first + np.arange(nwin)) * period
            observed = np.isfinite(x)
            counts = np.bincount(bins[observed], minlength=nwin)
            df = pd.DataFrame({'time': timestamps, 'coverage': np.minimum(counts / expected, 1.0)})
            def integrated_energy(band):
                y = self._filter_valid_runs(x, fs, band, corners, tr.id, verbose)
                good = np.isfinite(y)
                count = np.bincount(bins[good], minlength=nwin)
                total = np.bincount(bins[good], weights=np.square(y[good]), minlength=nwin) / fs
                return np.where(count > 0, total, np.nan)
            df['energy'] = integrated_energy(filter)
            for name, limits in bands.items():
                df[name] = integrated_energy(limits)
            if 'LP' in df and 'VT' in df:
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = np.log2(df['VT'] / df['LP'])
                df['fratio'] = ratio.replace([np.inf, -np.inf], np.nan)
            if tr.id in self.dataframes:
                raise ValueError(f"{tr.id}: multiple traces with same ID; resolve overlaps before VSEM calculation")
            self.dataframes[tr.id] = df

    @staticmethod
    def check_units(st):
        for tr in st:
            if str(tr.stats.get('units', '')).upper() != 'M/S':
                raise ValueError(f"VSEM requires calibrated velocity m/s for {tr.id}; "
                                 f"got {tr.stats.get('units', '<missing>')}")
        return st

    def reduce(self, inventory, source, Q=None, wavespeed_kms=None, fixpeakf=None,
            model="body", rho_earth=2500.0, return_joules=False, verbose=True):
        """
        Apply source-energy correction to VSEM dataframe metrics.

        If return_joules=False:
            returns path-corrected energies

        If return_joules=True:
            also multiplies by 2*pi*rho*c to estimate source energy in J
        """
        warnings.warn("Reduced energy depends on density, wavespeed, geometry and attenuation; validate the physical model.", UserWarning, stacklevel=2)
        if not wavespeed_kms:
            wavespeed_kms = 3.0  # km/s

        c_earth = wavespeed_kms * 1000.0  # m/s

        # source should be a dict with name, lat, lon, elev
        distance_km, coordinates = self.get_distance_km(inventory, source)

        corrected_dataframes = {}
        metrics = self.get_metrics()

        for seed_id, df0 in self.dataframes.items():
            if seed_id not in distance_km:
                continue

            df = df0.copy()
            this_distance_km = distance_km[seed_id]

            # crude representative peak frequency
            try:
                ratio = df['VT'].sum() / df['LP'].sum()
                peakf = fixpeakf if fixpeakf is not None else np.sqrt(ratio) * 4.0
            except Exception:
                ratio = np.nan
                peakf = fixpeakf if fixpeakf is not None else 4.0

            net, sta, loc, chan = seed_id.split('.')

            if verbose:
                print(f"Reducing {seed_id}: distance={this_distance_km:.1f} km, ratio={ratio:.3g}, peakf={peakf:.3g} Hz")

            # full energy correction (Boatwright-style spreading + attenuation)
            energy_correction = total_energy_correction(
                np.array(this_distance_km),
                chan=chan,
                surface_waves=(model == "surface"),
                wavespeed_kms=wavespeed_kms,
                peakf_hz=peakf,
                Q=Q,
            ) * 1e6  # km^2 -> m^2

            # separate correction for VLP
            energy_correction_vlp = total_energy_correction(
                np.array(this_distance_km),
                chan=chan,
                surface_waves=(model == "surface"),
                wavespeed_kms=wavespeed_kms,
                peakf_hz=0.06,
                Q=Q,
            ) * 1e6  # km^2 -> m^2

            # optional final conversion to source energy in joules
            source_scale = 2.0 * np.pi * rho_earth * c_earth if return_joules else 1.0

            if verbose:
                print(f"  Energy correction: {float(energy_correction):.3e}")
                if return_joules:
                    print(f"  Source scale 2πρc: {source_scale:.3e}")

            for col in df.columns:
                if col in metrics:
                    if col == 'VLP':
                        df[col] = df[col] * float(energy_correction_vlp) * source_scale
                    else:
                        df[col] = df[col] * float(energy_correction) * source_scale

            corrected_dataframes[seed_id] = df

        return corrected_dataframes


    def compute_reduced_energy(self, inventory, source, Q=None, wavespeed_kms=None,
                            fixpeakf=None, model="body", rho_earth=2500.0, verbose=True):
        """
        Compute reduced/source energy from VSEM metrics and return as ER.
        """
        corrected_dataframes = self.reduce(
            inventory,
            source,
            Q=Q,
            wavespeed_kms=wavespeed_kms,
            fixpeakf=fixpeakf,
            model=model,
            rho_earth=rho_earth,
            return_joules=True,
            verbose=verbose,
        )
        return ER(dataframes=corrected_dataframes)

    @staticmethod
    def Eseismic_correction(dist_m, *, chan=None, surfaceWaves=False, wavespeed_kms=3.0, peakf=2.0):
        # Your code called this with meters; convert to km.
        return geom_spread_energy(np.asarray(dist_m, float) / 1000.0, chan=chan,
                                surface_waves=surfaceWaves, wavespeed_kms=wavespeed_kms,
                                peakf_hz=peakf, out_dtype="float32")

    @staticmethod
    def Eacoustic_correction(dist_m, c=340, rho=1.2):
        # If you prefer the simple geometric version for acoustics too, you could alias to geom_spread_energy.
        # Keeping your original formula would make absolute scaling sensitive to rho/c units.
        r = np.asarray(dist_m, float)
        return (2.0 * np.pi * (r ** 2)) / (rho * c)

    @staticmethod
    def compute_inelastic_attenuation_energy(this_distance_km, peakf, wavespeed_kms, Q):
        return inelastic_energy(this_distance_km, peakf_hz=peakf, wavespeed_kms=wavespeed_kms, Q=Q, out_dtype="float32")

    def compute_total_energy_correction(self, dist_km, chan, *, surfaceWaves, wavespeed_kms, peakf, Q, legacy_body=False):
        return total_energy_correction(dist_km, chan=chan, surface_waves=surfaceWaves, wavespeed_kms=wavespeed_kms,
                                    peakf_hz=peakf, Q=Q, out_dtype="float32", legacy_body=legacy_body)

    def downsample(self, new_sampling_interval=3600, inplace=False):
        """Coarsen energy integrals by SUM (not mean), coverage by mean.

        Assumes nonoverlapping, regularly spaced source windows. Frequency
        ratios are recomputed from the coarsened LP and VT energies.
        """
        if new_sampling_interval < 1:
            raise ValueError("new_sampling_interval must be at least one second")
        result = {}
        for seed_id, df in self.dataframes.items():
            if df.empty:
                result[seed_id] = df.copy(deep=True)
                continue
            if 'time' not in df:
                raise ValueError(f"{seed_id}: missing time column")
            if len(df) > 1:
                old = float(np.median(np.diff(np.sort(df['time'].to_numpy(dtype=float)))))
                if new_sampling_interval < old or not np.isclose(new_sampling_interval / old,
                                                               round(new_sampling_interval / old)):
                    raise ValueError("new_sampling_interval must be an integer multiple of existing window size")
            tmp = df.copy(deep=True)
            tmp['date'] = pd.to_datetime(tmp['time'], unit='s', utc=True)
            tmp = tmp.set_index('date')
            sums = [c for c in tmp.select_dtypes(include='number').columns
                    if c not in ('time', 'coverage', 'fratio')]
            aggregation = {c: (lambda x: x.sum(min_count=1)) for c in sums}
            if 'coverage' in tmp:
                aggregation['coverage'] = 'mean'
            out = tmp.resample(f'{int(new_sampling_interval)}s').agg(aggregation)
            if 'LP' in out and 'VT' in out:
                with np.errstate(divide='ignore', invalid='ignore'):
                    out['fratio'] = np.log2(out['VT'] / out['LP'])
                out['fratio'] = out['fratio'].replace([np.inf, -np.inf], np.nan)
            out = out.reset_index()
            out['time'] = out['date'].astype('int64') / 1e9
            result[seed_id] = out[['time'] + [c for c in out if c not in ('time', 'date')] + ['date']]
        if inplace:
            self.dataframes = result
            return self
        return self.__class__(dataframes=result)

    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='VSEM'):
        return SAM.get_filename(SAM_DIR, id, year, sampling_interval, ext, name=name)
	    
	    

class DR(SAM):
    def __init__(self, dataframes=None):
 
        self.dataframes = {} 

        if isinstance(dataframes, dict):
            good_dataframes = {}
            for id, df in dataframes.items():
                if isinstance(df, pd.DataFrame):
                    good_dataframes[id]=df
            if len(good_dataframes)>0:
                self.dataframes = good_dataframes
                #print('dataframes found. ignoring other arguments.')
                return
            else:
                pass
                #print('no valid dataframes found')
    
    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='DR'):
        return SAM.get_filename(SAM_DIR, id, year, sampling_interval, ext, name=name)
	    
    def linearplot(st, equal_scale=False, percentile=None, linestyle='-'):
    	hf = st.plot(handle=True, equal_scale=equal_scale, linestyle=linestyle) #, method='full'); # standard ObsPy plot
    	# change the y-axis so it starts at 0
    	allAxes = hf.get_axes()
    	ylimupper = [ax.get_ylim()[1] for ax in allAxes]
    	print(ylimupper)
    	if percentile:
        	ylimupper = np.array([np.percentile(tr.data, percentile) for tr in st])*1.1
    	# if equal_scale True, we set to maximum scale
    	print(ylimupper)
    	ymax=max(ylimupper)
    	for i, ax in enumerate(allAxes):
            if equal_scale==True:
            	ax.set_ylim([0, ymax])
            else:
            	ax.set_ylim([0, ylimupper[i]])  

    def iceweb_plot(self, metric='median', equal_scale=False, type='log', percentile=None, linestyle='-', outfile=None):
        measurement = self.__class__.__name__
        if measurement[1]=='R':
            if measurement[0]=='D':
                units = f"(cm\N{SUPERSCRIPT TWO})"
            elif measurement[0]=='V':
                units = f"(cm\N{SUPERSCRIPT TWO}/s)"
            subscript = "{%s}" % measurement[1:]
            
            measurement = f"${measurement[0]}_{subscript}$"
        st = self.to_stream(metric=metric)
        for tr in st:
            tr.data = np.where(tr.data==0, np.nan, tr.data)
        if type=='linear':
            linearplot(st, equal_scale=equal_scale, percentile=percentile, linestyle=linestyle)
        elif type=='log':

            plt.rcParams["figure.figsize"] = (10,6)
            fig, ax = plt.subplots()
            for tr in st:  
                t = [this_t.datetime for this_t in tr.times("utcdatetime") ]     
                ax.semilogy(t, tr.data, linestyle, label='%s' % tr.id) #, alpha=0.03) 1e7 is conversion from amplitude in m at 1000 m to cm^2
            ax.format_xdata = mdates.DateFormatter('%H')
            ax.legend()
            plt.xticks(rotation=90)
            plt.ylim((0.2, 100)) # IceWeb plots went from 0.05-30
            plt.yticks([0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0], \
                ['0.2', '0.5', '1', '2', '5', '10', '20', '50', '100'])
            #plt.ylabel(r'$D_{RS}$ ($cm^{2}$)')
            #plt.xlabel(r'UTC / each point is max $D_{RS}$ in %d minute window' % (st[0].stats.delta/60))
            #plt.title('Reduced Displacement (%s)\n%s to %s' % (r'$D_{RS}$', t[0].strftime('%d-%b-%Y %H:%M:%S UTC'), t[-1].strftime('%d-%b-%Y %H:%M:%S UTC')))
            plt.ylabel(measurement + units)
            plt.xlabel(r'UTC / each point is max %s in %d minute window' % (measurement, st[0].stats.delta/60))
            plt.title('Reduced Displacement (%s)\n%s to %s' % (measurement, t[0].strftime('%d-%b-%Y %H:%M:%S UTC'), t[-1].strftime('%d-%b-%Y %H:%M:%S UTC')))            
            plt.xticks(fontsize=6)
            if outfile:
            	plt.savefig(outfile)
            else:
            	plt.show()
     
    def max(self, metric='rms'):
        lod = []
        #print(type(self))
        if metric=='rms' and not 'rms' in self.get_metrics():
            metric='std'
        allmax = []
        classname = self.__class__.__name__
        for seed_id in self.dataframes:
            df = self.dataframes[seed_id]
            thismax = df[metric].max()
            if thismax == 0 or np.isnan(thismax):
                continue
            #print(f"{seed_id}: {thismax:.1e} m at 1 km" )
            #maxes[seed_id] = thismax
            allmax.append(thismax)
            thisDict = {'seed_id': seed_id, classname:np.round(thismax,2)}
            lod.append(thisDict)
        allmax = np.array(sorted(allmax))
        medianMax = np.median(allmax) 
        #print(f"Network: {medianMax:.1e} m at 1 km" )   
        networkMax = np.round(medianMax,2)
        thisDict = {'seed_id':'Network', classname:networkMax}
        lod.append(thisDict)
        df = pd.DataFrame(lod)
        #display(df)
        return networkMax

    def show_percentiles(self, metric):
        st = self.to_stream(metric=metric)
        #fig, ax = plt.subplots(len(st), 1)
        for idx,tr in enumerate(st):
            if tr.id.split('.')[-1][-1]!='Z':
                continue
            y = tr.data #.sort()
            p = [p for p in range(101)]
            h = np.percentile(y, p)
            #ax[idx].plot(p[1:], np.diff(h))
            #ax[idx].set_title(f'percentiles for {tr.id}')
            plt.figure()
            plt.semilogy(p[1:], np.diff(h))
            plt.title(f'percentiles for {tr.id}')
                    
    def examine_spread(self, low_percentile=50, high_percentile=98):
        medians = {}
        station_corrections = {}
        metrics = self.get_metrics()
        print(metrics)
        for bad_metric in ['min', 'max', 'fratio']:
            if bad_metric in metrics:
                metrics.remove(bad_metric)       
        seed_ids = self.get_seed_ids()
        for metric in metrics: 
            st = self.to_stream(metric=metric)
            medians[metric] = {}
            station_corrections[metric] = {}
            m_array = []
            for tr in st:
                y = np.where( (tr.data>np.percentile(tr.data, low_percentile)) & (tr.data<np.percentile(tr.data, high_percentile)), tr.data, np.nan)
                m = np.nanmedian(y)
                medians[metric][tr.id] =m 
                m_array.append(y)
            m_array=np.array(m_array)
            medians[metric]['network_median'] = np.nanmedian(m_array)
            s_array = []
            for tr in st:
                s = medians[metric]['network_median']/medians[metric][tr.id]
                station_corrections[metric][tr.id] = s
                s_array.append(s)
            
            s_array = np.array(s_array)
            for idx, element in enumerate(s_array):
                if element < 0.1 or element > 10.0:
                    s_array[idx]=np.nan
                if element < 1.0:
                    s_array[idx]=1.0/element     
            station_corrections[metric]['network_std'] = np.nanstd(s_array)
 
            print('\nmetric: ', metric)
            for seed_id in seed_ids:
                print(f"{seed_id}, median: {medians[metric][seed_id]:.3e}, station correction: {station_corrections[metric][seed_id]:.3f}")
            print(f"network: median: {medians[metric]['network_median']:.03e}, station correction std: {station_corrections[metric]['network_std']:.03e}") 
        return medians, station_corrections
                
    def apply_station_corrections(self, station_corrections):
        for seed_id in self.dataframes:
            df = self.dataframes[seed_id]
            for metric in self.get_metrics():
                if metric in station_corrections:
                    if seed_id in station_corrections[metric]: 
                        df[metric] = df[metric] * station_corrections[metric][seed_id]
                    
                      
    def compute_average_dataframe(self, average='mean'):
        ''' 
        Average a SAM object across the whole network of seed_ids
        This is primarily a tool for then making iceweb_plot's with just one representative trace
        It is particularly designed to be used after running examine_spread and apply_station_corrections
        '''
        df = pd.DataFrame()
        dataframes = self.dataframes
        for metric in self.get_metrics():
            st = self.to_stream(metric)
            df['time'] = self.dataframes[st[0].id]['time']
            all_data_arrays = []
            for tr in st:
                all_data_arrays.append(tr.data)
            #twoDarray = np.stac

            if average=='mean':
                df[metric] = pd.Series(np.nanmean(y,axis=1))  
            elif average=='median':
                df[metric] = pd.Series(np.nanmedian(y,axis=1))
            net, sta, loc, chan = st[0].id.split('.')
            average_id = '.'.join(net, 'AVRGE', loc, chan)
            dataframes[average_id] = df
        return self.__class__(dataframes=dataframes)  
            
        
class DRS(DR):
    
    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='DRS'):
        return SAM.get_filename(SAM_DIR, id, year, sampling_interval, ext, name=name)
	    
class VR(DR):
    
    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='VR'):
        return SAM.get_filename(SAM_DIR, id, year, sampling_interval, ext, name=name)
	    
class VRS(DR):
    
    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='VRS'):
        return SAM.get_filename(SAM_DIR, id, year, sampling_interval, ext, name=name)   
	    	    
class ER(DR):

    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='ER'):
        return SAM.get_filename(SAM_DIR, id, year, sampling_interval, ext, name=name)   
       
    def sum_energy(self, startt=None, endt=None, metric='energy', a=-3.2, b=2/3, verbose=True): #, inventory, source):
        st = self.to_stream(metric)
        if startt and endt:
            st.trim(starttime=startt, endtime=endt)
        #r_km, coords = self.get_distance_km(inventory, source)
        lod = []
        allE = []
        allM = []
        for tr in st:
            
            #r = r_km[tr.id] * 1000.0
            e = np.nansum(tr.data)
            if e==0:
                continue
            m = np.round(energy2magnitude(e, a=a, b=b),2)
            allE.append(e)
            allM.append(m)
            print(f"{tr.id}: Joules: {e:.2e}, Magnitude: {m:.1f}")
            thisDict = {'seed_id':tr.id, 'Energy':e, 'EMag':m}
            lod.append(thisDict)

        medianE = np.median(allE)
        medianM = np.round(np.median(allM),2)
        print(f"Network: Joules: {medianE:.2e}, Magnitude: {medianM:.1f}")
        thisDict = {'seed_id':'Network', 'Energy':medianE, 'EMag':medianM}
        lod.append(thisDict)
        df = pd.DataFrame(lod)  
        return medianE, medianM
    
    @staticmethod
    def get_filename(SAM_DIR, id, year, sampling_interval, ext, name='ER'):
	    return os.path.join(SAM_DIR,'%s_%s_%4d_%ds.%s' % (name, id, year, sampling_interval, ext))	   

def magnitude2energy(ME, a: float = -3.2, b: float = 2/3):
    """
    Wrapper that prefers the canonical core implementation when b == 2/3.
    Vectorized: always returns an ndarray (even for scalar inputs).
    """
    ME = np.asarray(ME, dtype=float)
    if np.isclose(b, 2/3):
        # core uses: E = 10^(1.5 * ME + correction), where correction = 3.7 (default)
        # Our 'a' relates as: a = -correction  ⇒ correction = -a
        return np.asarray(magnitude2Eseismic(ME, correction=-a), dtype=float)
    # generic (a, b) form
    return np.power(10.0, (ME - a) / b, dtype=float)

def energy2magnitude(E, a: float = -3.2, b: float = 2/3):
    """
    Wrapper that prefers the canonical core implementation when b == 2/3.
    Vectorized: always returns an ndarray (even for scalar inputs).
    """
    E = np.asarray(E, dtype=float)
    if np.isclose(b, 2/3):
        # core uses: ME = (1/1.5) * log10(E) - correction  with correction = 3.7 (default)
        # Our 'a' relates as: a = -correction
        return np.asarray(Eseismic2magnitude(E, correction=-a), dtype=float)

    out = np.full_like(E, np.nan, dtype=float)
    valid = E > 0
    out[valid] = b * np.log10(E[valid]) + a
    return out

'''

def parse_args():
    parser = argparse.ArgumentParser(
        description="Download Z/N/E components from IRIS/EarthScope FDSN and compute RSAM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Data/service
    parser.add_argument("--service", default="IRIS",
                        help="FDSN service name or base URL.")
    parser.add_argument("--network", default="IU",
                        help="FDSN network code (e.g., IU, II, IC).")
    parser.add_argument("--station", default="DWPF",
                        help="Station code (e.g., ANMO).")
    parser.add_argument("--location", default="*",
                        help="Location code (use '*' for any).")

    # Time range (defaults form a canned example)
    parser.add_argument("--startdate", default="2011-03-10",
                        help="Start ISO UTC: YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS.")
    parser.add_argument("--enddate", default="2011-03-15",
                        help="End ISO UTC (not inclusive of the last day's end).")

    # RSAM settings
    parser.add_argument("--sampling_interval", type=float, default=60.0,
                        help="RSAM sampling interval (s).")
    parser.add_argument("--minfreq", type=float, default=0.5,
                        help="Bandpass low-cut for RSAM (Hz).")
    parser.add_argument("--maxfreq", type=float, default=18.0,
                        help="Bandpass high-cut for RSAM (Hz).")
    parser.add_argument("--corners", type=int, default=4,
                        help="IIR filter corners for bandpass.")

    # I/O
    parser.add_argument("--sam_dir", default="SAM_OUT",
                        help="Output directory root for SAM/RSAM archive.")
    parser.add_argument("--ext", choices=["pickle", "csv"], default="pickle",
                        help="Output format for RSAM files.")

    # Misc
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose logging.")
    return parser.parse_args()


def _build_channel_csv():
    # Try these in priority order; request explicit Z/N/E
    families = ["HH?", "BH?", "EH?", "LH?"]
    chans = []
    for fam in families:
        chans += [fam.replace("?", c) for c in ("Z", "N", "E")]
    return ",".join(chans)


def _process_day(client, args, day_start, day_end):
    channel_csv = _build_channel_csv()

    if args.verbose:
        print(f"\n=== {day_start.isoformat()} to {day_end.isoformat()} ===")

    # Fetch waveforms
    try:
        st_all = client.get_waveforms(
            network=args.network,
            station=args.station,
            location=args.location,
            channel=channel_csv,
            starttime=day_start,
            endtime=day_end,
            attach_response=False,
        )
    except Exception as e:
        if args.verbose:
            print(f"Waveform request failed for {day_start.date}: {e}")
        return

    if len(st_all) == 0:
        if args.verbose:
            print("No data returned for this day.")
        return

    # Merge segments; keep Z/N/E only
    try:
        st_all.merge(method=1, fill_value=None)
    except Exception as e:
        if args.verbose:
            print(f"Merge warning: {e}")

    st_clean = Stream([tr for tr in st_all if tr.stats.channel[-1] in ("Z", "N", "E")])
    if len(st_clean) == 0:
        if args.verbose:
            print("No Z/N/E components found after filtering.")
        return

    # Compute and write RSAM
    try:
        rsamObject = RSAM(
            stream=st_clean,
            sampling_interval=args.sampling_interval,
            filter=[args.minfreq, args.maxfreq],
            corners=args.corners,
            verbose=args.verbose,
        )
        if len(rsamObject) > 0:
            rsamObject.write(SAM_DIR=args.sam_dir, ext=args.ext, overwrite=False, verbose=args.verbose)
            if args.verbose:
                print("RSAM written.")
        else:
            if args.verbose:
                print("RSAM object is empty; nothing to write.")
    except Exception as e:
        print(f"RSAM/write failed for {day_start.date}: {e}")


def main():
    args = parse_args()
    client = Client(args.service)

    # Parse to UTCDateTime (accepts date-only or full ISO)
    start_utc = UTCDateTime(args.startdate)
    end_utc = UTCDateTime(args.enddate)

    day = start_utc
    one_day = 24 * 3600
    while day < end_utc:
        day_start = day
        day_end = min(day_start + one_day, end_utc)
        _process_day(client, args, day_start, day_end)
        day += one_day

    if args.verbose:
        print("\nDone.")


if __name__ == "__main__":
    main()

'''
