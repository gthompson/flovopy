import os
import uuid
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.dates import date2num

from obspy import Stream, Trace, UTCDateTime
from obspy.signal.trigger import coincidence_trigger, classic_sta_lta, trigger_onset
from obspy.core.event import (
    Catalog, Event, Origin, OriginUncertainty, Amplitude, Comment,
    CreationInfo, ResourceIdentifier #, WaveformStreamID
)

from flovopy.processing.sam import RSAM

def decompose_sam(sam_obj, metric='mean', trigger_type='classicstalta', sta=1200, lta=7200, thresh_on=1.8,
                  thresh_off=1.0, min_trigs=3, outfile=None, quakeml_path=None, extra_plots=True,
                  require_complete=True, min_coverage=0.5, skip_station_suffix='L'):
    """Split SAM into transient events, tremor (extended) triggers and swarm triggers.

    Parameters beyond the STA/LTA settings:
    - outfile: save the 5-panel figure here. The extra figures (timeline, intervals, correlations) go next to it
      as ``<stem>_timeline.png`` etc. and all figures are closed. With outfile None they are shown instead.
    - quakeml_path: where to write the QuakeML of all events. Default: ``sam_events.xml`` next to outfile, or in
      the current directory when outfile is None.
    - extra_plots: make the timeline, inter-event-interval and correlation figures.
    - require_complete, min_coverage, skip_station_suffix: passed to sanitize_stream. With
      require_complete=False, stations that cover at least min_coverage of the window are kept even if they
      start late or end early.
    Returns the obspy Catalog (None if no station survives sanitizing).
    """
    raw_st = sam_obj.to_stream(metric=metric)
    sampling_interval = raw_st[0].stats.delta
    startt = min(tr.stats.starttime for tr in raw_st)
    endt = max(tr.stats.endtime for tr in raw_st)

    try:
        sanitized_st = sanitize_stream(raw_st, require_complete=require_complete, min_coverage=min_coverage,
                                       skip_station_suffix=skip_station_suffix)
    except Exception as e:
        print(f"Error during sanitization: {e}")
        return
    if len(sanitized_st) == 0:
        print(f"No data found after sanitization for {startt} to {endt}")
        return

    extended_st, transient_catalog = despike_and_extract_events(sanitized_st)

    extended_triggers = coincidence_trigger(
        trigger_type=trigger_type,
        stream=extended_st,
        thr_on=thresh_on,
        thr_off=thresh_off,
        sta=sta,
        lta=lta,
        thr_coincidence_sum=min((len(sanitized_st), min_trigs)),
        details=True
    )
    for trig in extended_triggers:
        trig['endtime'] = trig['time'] + trig['duration']

    transient_st = sanitized_st.copy()
    for tr in transient_st:
        match = extended_st.select(id=tr.id)
        if len(match) > 0:
            tr.data -= match[0].data

    transient_triggers = coincidence_trigger(
        stream=transient_st,
        trigger_type=trigger_type,
        thr_on=thresh_on,
        thr_off=thresh_off,
        sta=sta,
        lta=lta,
        thr_coincidence_sum=min((len(transient_st), min_trigs)),
        details=True
    )
    for trig in transient_triggers:
        trig['endtime'] = trig['time'] + trig['duration']

    transient_catalog = sorted(transient_catalog, key=lambda e: e['time'])
    time_bins, counts, energy = sliding_counts_energy(transient_catalog, window_sec=3600, step_sec=60)

    swarm_triggers = []
    nlta = int(lta / sampling_interval)
    on_off = []
    if len(energy) > nlta:
        energy_tr = Trace(data=np.asarray(energy, dtype=np.float64))
        energy_tr.stats.starttime = time_bins[0]
        energy_tr.stats.delta = 60.0
        cft = classic_sta_lta(energy_tr.data, int(sta / sampling_interval), nlta)
        on_off = trigger_onset(cft, thresh_on, thresh_off)
    for onset, offset in on_off:
        t_on = energy_tr.stats.starttime + onset * energy_tr.stats.delta
        t_off = energy_tr.stats.starttime + offset * energy_tr.stats.delta
        swarm_triggers.append({"time": t_on, "endtime": t_off, "duration": t_off - t_on})

    time_floats = _mpl_times(time_bins)

    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)

    geom_rsam = compute_geometric_mean_trace(sanitized_st)
    axes[0].fill_between(geom_rsam.times("matplotlib"), geom_rsam.data, color='lightblue')
    axes[0].set_ylabel("Raw RSAM")
    axes[0].set_title("Geometric Mean - Raw RSAM")

    geom_transient = compute_geometric_mean_trace(transient_st)
    axes[1].fill_between(geom_transient.times("matplotlib"), geom_transient.data, color='orange')
    for trig in transient_triggers:
        axes[1].axvline(date2num(trig['time'].datetime), color='r', linestyle='--', lw=1)
        axes[1].axvline(date2num(trig['endtime'].datetime), color='g', linestyle='--', lw=1)
    axes[1].set_ylabel("Transient")
    axes[1].set_title("Geometric Mean - Transient Stream")

    geom_extended = compute_geometric_mean_trace(extended_st)
    axes[2].fill_between(geom_extended.times("matplotlib"), geom_extended.data, color='gray')
    for trig in extended_triggers:
        axes[2].axvline(date2num(trig['time'].datetime), color='r', linestyle='--', lw=1)
        axes[2].axvline(date2num(trig['endtime'].datetime), color='g', linestyle='--', lw=1)
    axes[2].set_ylabel("Tremor")
    axes[2].set_title("Geometric Mean - Extended Stream")

    axes[3].fill_between(time_floats, counts, color='skyblue')
    axes[3].set_ylabel("Count")
    axes[3].set_title("Sliding Hourly Transient Counts")

    axes[4].fill_between(time_floats, energy, color='salmon')
    for trig in swarm_triggers:
        axes[4].axvline(date2num(trig['time'].datetime), color='r', linestyle='--', lw=1)
        axes[4].axvline(date2num(trig['endtime'].datetime), color='g', linestyle='--', lw=1)
    axes[4].set_ylabel("Energy")
    axes[4].set_title("Sliding Hourly Transient Energy")
    axes[4].xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%H:%M'))

    plt.tight_layout()
    _finish(fig, outfile)

    if quakeml_path is None:
        quakeml_path = Path(outfile).with_name("sam_events.xml") if outfile else Path("sam_events.xml")
    cat = save_sam_events_to_quakeml(
        transient_catalog=transient_catalog,
        extended_triggers=extended_triggers,
        swarm_triggers=swarm_triggers,
        output_path=str(quakeml_path),
        stream=sanitized_st
    )

    if extra_plots:
        stem = (lambda tag: str(Path(outfile).with_name(f"{Path(outfile).stem}_{tag}.png"))) if outfile \
            else (lambda tag: None)
        _finish(plot_sam_event_summary(transient_catalog, extended_triggers, swarm_triggers, rsam_trace=geom_rsam,
                                       show=False), stem("timeline"))
        _finish(plot_inter_event_intervals(transient_catalog, extended_triggers, swarm_triggers, show=False),
                stem("intervals"))
        df = build_event_dataframe(transient_catalog, extended_triggers, swarm_triggers)
        for tag, f in zip(("correlations", "scatter"), analyze_event_correlations(df, show=False)):
            _finish(f, stem(tag))

    return cat


def _mpl_times(times):
    """UTCDateTimes -> matplotlib date numbers, in one vectorised call."""
    if len(times) == 0:
        return np.zeros(0)
    return date2num(np.array([t.datetime for t in times], dtype="datetime64[us]"))


def _finish(fig, outfile):
    """Save fig to outfile and close it, or show it when outfile is None."""
    if fig is None:
        return
    if outfile:
        fig.savefig(outfile)
        plt.close(fig)
    else:
        plt.show()

def sliding_counts_energy(transient_catalog, window_sec=3600, step_sec=60):
    """Count and summed squared max_amplitude of transient events in sliding windows.

    Bins start at the first event and step by ``step_sec`` up to the last event; each counts events with
    ``t0 <= time < min(t0 + window_sec, t_last)`` (so, as in the original loop, the last event is never counted).
    Returns (list of UTCDateTime bin starts, counts array, energy array). Vectorised with searchsorted on a
    cumulative sum; same result as the original loop over bins x events.
    """
    if not transient_catalog:
        return [], np.zeros(0, dtype=int), np.zeros(0)
    t = np.array([float(e['time']) for e in transient_catalog])
    a2 = np.array([float(e.get('max_amplitude') or 0) ** 2 for e in transient_catalog])
    order = np.argsort(t, kind="stable")
    t, a2 = t[order], a2[order]
    t_min, t_max = t[0], t[-1]
    nbins = int(np.floor((t_max - t_min) / step_sec)) + 1
    t0 = t_min + step_sec * np.arange(nbins)
    t1 = np.minimum(t0 + window_sec, t_max)
    i0 = np.searchsorted(t, t0, side="left")
    i1 = np.searchsorted(t, t1, side="left")
    i1 = np.maximum(i1, i0)
    cum = np.concatenate(([0.0], np.cumsum(a2)))
    counts = i1 - i0
    energy = cum[i1] - cum[i0]
    t_first = transient_catalog[order[0]]['time']
    time_bins = [t_first + step_sec * k for k in range(nbins)]
    return time_bins, counts, energy


def sanitize_stream(st, expected_sampling_rate=1 / 60.0, require_complete=True, min_coverage=0.5,
                    skip_station_suffix='L'):
    """Clean SAM traces for decompose_sam: flat runs of 60+ samples and low-diversity stretches become NaN
    (shorter flat runs are interpolated), the trace is cut to its first..last valid sample and interior gaps
    are interpolated.

    A station is dropped when its code ends in ``skip_station_suffix`` (None keeps all), when the cut trace is
    shorter than ``min_coverage`` of the window, or, with ``require_complete`` (the default, as before), when it
    starts after or ends before the window. With require_complete=False traces may differ in start and length.
    """
    st_clean = Stream()
    for tr in st:
        if skip_station_suffix and tr.stats.station.endswith(skip_station_suffix):
            continue
        tr.stats.sampling_rate = expected_sampling_rate
        tr.data = np.nan_to_num(np.array(tr.data, dtype=np.float64), nan=0.0)
        st_clean.append(tr)

    startt = min(tr.stats.starttime for tr in st)
    endt = max(tr.stats.endtime for tr in st)
    st_clean.trim(starttime=startt, endtime=endt, pad=True, fill_value=0.0)
    num_samples = st_clean[0].stats.npts

    for tr in st_clean:
        data = tr.data

        # Remove flat-line segments
        diffs = np.diff(data)
        flat = np.append(diffs == 0, False)
        start = None
        for i, is_flat in enumerate(flat):
            if is_flat and start is None:
                start = i
            elif not is_flat and start is not None:
                if i - start >= 60:
                    data[start:i] = np.nan
                elif start > 0 and i < len(data):
                    data[start:i] = np.interp(
                        np.arange(start, i), [start - 1, i], [data[start - 1], data[i]]
                    )
                start = None

        # Remove low-diversity segments
        noise_indices = set()
        win_len = 20
        step = 10

        for i in range(0, len(data) - win_len + 1, step):
            window = data[i:i + win_len]
            valid = window[np.isfinite(window)]
            if len(valid) > 0 and len(np.unique(np.round(valid, 0))) <= 4:
                noise_indices.update(range(i, min(i + win_len, len(data))))

        if noise_indices:
            print(f"{tr.id} has low diversity — flagging.")
            data[list(noise_indices)] = np.nan

        if np.isnan(data).all():
            print(f"{tr.id} is completely NaN — skipping.")
            st_clean.remove(tr)
            continue

        valid = np.where((~np.isnan(data)) & (data != 0))[0]
        if len(valid) == 0:
            st_clean.remove(tr)
            continue
        tr.data = data[valid[0]:valid[-1] + 1]
        tr.stats.starttime += valid[0] * tr.stats.delta

        if len(tr.data) < int(num_samples * min_coverage):
            print(f"{tr.id} has too few points — skipping.")
            st_clean.remove(tr)
            continue

        bad = ~np.isfinite(tr.data) | (tr.data == 0)
        if np.any(bad):
            valid_idx = np.where(~bad)[0]
            tr.data = np.interp(np.arange(len(tr.data)), valid_idx, tr.data[valid_idx])

    for tr in (st_clean if require_complete else []):
        if tr.stats.starttime > startt or tr.stats.endtime < endt:
            print(f"{tr.id} incomplete — skipping.")
            st_clean.remove(tr)

    return st_clean


def _running_median_std(data, window):
    """Median and population std of data[i-window : i+window+1], with reflect padding (as np.pad 'reflect')."""
    w = 2 * window + 1
    padded = np.pad(data, window, mode="reflect")
    med = np.empty(len(data))
    std = np.empty(len(data))
    chunk = max(1, 4_000_000 // w)  # bound memory to ~32 MB per block
    for i0 in range(0, len(data), chunk):
        i1 = min(len(data), i0 + chunk)
        win = np.lib.stride_tricks.sliding_window_view(padded[i0:i1 + w - 1], w)
        med[i0:i1] = np.median(win, axis=1)
        std[i0:i1] = np.std(win, axis=1)
    return med, std


def _short_runs(mask, max_len):
    """(start, end) index pairs of True runs in mask of length 1..max_len. A run still open at the end of the
    array is not returned (it has no end), matching the original loop."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    if len(ends) and ends[-1] == len(mask):  # open at the end
        starts, ends = starts[:-1], ends[:-1]
    keep = (ends - starts) <= max_len
    return list(zip(starts[keep].tolist(), ends[keep].tolist()))


def despike_and_extract_events(st, window=9, z_thresh=1.2, max_len=3):
    """Split each SAM trace into a continuous ("extended") level and short transient events.

    A sample is a spike when it exceeds the running median by more than ``z_thresh`` running standard deviations,
    both over ``2*window+1`` samples. Runs of 1..``max_len`` spike samples are events: they are replaced by linear
    interpolation in the returned stream and grouped across stations (onsets within 60 s, at least 2 stations) into
    the returned catalog. Vectorised; gives the same result as the original per-sample loop.
    """
    st_clean = Stream()
    spike_times = defaultdict(list)

    for tr in st:
        data = tr.data.astype(np.float64)
        median, std = _running_median_std(data, window)
        spike_mask = (data - median) > z_thresh * std
        regions = _short_runs(spike_mask, max_len)

        for start, end in regions:
            spike_times[tr.id].append((tr.stats.starttime + start * tr.stats.delta, end - start))
        if regions:
            full_mask = np.zeros(len(data), dtype=bool)
            for start, end in regions:
                full_mask[start:end] = True
            good_idx = np.where(~full_mask)[0]
            data = np.interp(np.arange(len(data)), good_idx, data[good_idx])

        tr_clean = tr.copy()
        tr_clean.data = data
        st_clean.append(tr_clean)

    catalog = []
    all_spikes = [(t, dur, sta) for sta, spikes in spike_times.items() for t, dur in spikes]
    all_spikes.sort()
    used = set()

    for i, (t1, dur1, sta1) in enumerate(all_spikes):
        if i in used:
            continue
        group = [(t1, dur1, sta1)]
        used.add(i)
        for j in range(i + 1, len(all_spikes)):
            t2, dur2, sta2 = all_spikes[j]
            if abs(t2 - t1) <= 60:
                group.append((t2, dur2, sta2))
                used.add(j)
            else:
                break
        if len(group) >= 2:
            t0 = min(t for t, _, _ in group)
            dmax = max(d for _, d, _ in group)
            amps = []
            for t_evt, dur_evt, sta in group:
                tr_match = st.select(id=sta)[0]
                idx = int((t_evt - tr_match.stats.starttime) / tr_match.stats.delta)
                amp_vals = tr_match.data[idx:idx + dur_evt]
                if len(amp_vals):
                    amps.append(np.max(amp_vals))
            catalog.append({
                'time': t0,
                'duration_minutes': dmax,
                'nstations': len(group),
                'stations': [s for _, _, s in group],
                'max_amplitude': max(amps) if amps else None,
                'median_amplitude': np.median(amps) if amps else None
            })

    return st_clean, catalog


def compute_geometric_mean_trace(st, trace_id="GEOMEAN"):
    """Geometric mean across traces (values <= 0 count as 1e-10). Traces with the same delta but different
    start or length are placed on a common grid and averaged over the traces present at each sample."""
    tr0 = st[0]
    t0 = min(tr.stats.starttime for tr in st)
    offs = [int(round((tr.stats.starttime - t0) / tr0.stats.delta)) for tr in st]
    n = max(o + len(tr.data) for o, tr in zip(offs, st))
    logs = np.full((len(st), n), np.nan)
    for k, (o, tr) in enumerate(zip(offs, st)):
        d = np.asarray(tr.data, dtype=np.float64)
        logs[k, o:o + len(d)] = np.log(np.where(d <= 0, 1e-10, d))
    with np.errstate(invalid="ignore"):
        geom_mean = np.exp(np.nanmean(logs, axis=0)) if np.isnan(logs).any() else np.exp(np.mean(logs, axis=0))
    tr0 = tr0.copy()
    tr0.stats.starttime = t0
    net, sta, loc, cha = tr0.id.split('.')
    return Trace(
        data=geom_mean.astype(np.float32),
        header={
            'network': net, 'station': trace_id, 'location': '', 'channel': '',
            'starttime': tr0.stats.starttime, 'delta': tr0.stats.delta,
            'sampling_rate': tr0.stats.sampling_rate, 'npts': len(geom_mean)
        }
    )




def _create_event(origin_time, author, event_id_prefix, max_amp=0.0, duration=None, station_count=None, stream_slice=None, amp_method=None):
    event_id = str(uuid.uuid4())
    origin = Origin(
        time=origin_time,
        origin_uncertainty=OriginUncertainty(),
        creation_info=CreationInfo(author=author)
    )
    event = Event(
        resource_id=ResourceIdentifier(f"smi:local/sam/{event_id_prefix}/{event_id}"),
        origins=[origin],
        creation_info=CreationInfo(author=author)
    )

    if stream_slice is not None:
        max_amp = max((np.max(tr.data) for tr in stream_slice if len(tr.data)), default=0.0)

    amplitude = Amplitude(
        generic_amplitude=max_amp,
        type="maximum",
        unit="other",
        category="point",
        method_id=ResourceIdentifier(amp_method)
    )
    event.amplitudes.append(amplitude)

    if duration is not None:
        event.comments.append(Comment(text=f"Duration: {duration:.1f} seconds"))
    if station_count is not None:
        event.comments.append(Comment(text=f"Stations: {station_count}"))

    return event


def save_sam_events_to_quakeml(transient_catalog, extended_triggers, swarm_triggers,
                               output_path, stream=None, waveform_output_dir=None):
    """
    Combines events from transient, extended, and swarm detections into a QuakeML file.

    Parameters:
    - transient_catalog: List of dicts with 'time', 'max_amplitude', 'duration_minutes', 'nstations'
    - extended_triggers: List of dicts with 'time', 'endtime'
    - swarm_triggers: List of dicts with 'time', 'endtime'
    - output_path: Path to save the QuakeML file
    - stream: Optional ObsPy Stream to compute amplitude for extended events
    - waveform_output_dir: (not yet implemented)
    """
    cat = Catalog()

    # --- 1. Transient Events ---
    for evt in transient_catalog:
        duration_sec = evt.get('duration_minutes', 0) * 60
        event = _create_event(
            origin_time=evt['time'],
            author="SAM Transient",
            event_id_prefix="transient",
            max_amp=evt.get('max_amplitude', 0.0),
            duration=duration_sec,
            station_count=evt.get('nstations'),
            amp_method="smi:local/sam/amplitude/transient"
        )
        cat.events.append(event)

    # --- 2. Extended Events ---
    for trig in extended_triggers:
        slice_ = stream.slice(trig['time'], trig['endtime']) if stream else None
        duration_sec = (trig['endtime'] - trig['time']) if 'endtime' in trig else 0
        event = _create_event(
            origin_time=trig['time'],
            author="SAM Tremor",
            event_id_prefix="tremor",
            stream_slice=slice_,
            duration=duration_sec,
            amp_method="smi:local/sam/amplitude/tremor"
        )
        cat.events.append(event)

    # --- 3. Swarm Events ---
    for trig in swarm_triggers:
        duration_sec = (trig['endtime'] - trig['time']) if 'endtime' in trig else 0
        event = _create_event(
            origin_time=trig['time'],
            author="SAM Swarm",
            event_id_prefix="swarm",
            duration=duration_sec,
            amp_method="smi:local/sam/amplitude/swarm"
        )
        cat.events.append(event)

    # --- Save ---
    cat.write(output_path, format="QUAKEML")
    print(f"[✓] Wrote {len(cat.events)} SAM events to {output_path}")
    return cat

def plot_sam_event_summary(transient_catalog, extended_triggers, swarm_triggers, rsam_trace=None, figsize=(12, 6),
                           show=True):
    """
    Plots a summary timeline of SAM-detected events.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if rsam_trace is not None:
        t = rsam_trace.times("matplotlib")
        ax.plot(t, rsam_trace.data, color='lightgray', lw=1.0, label="RSAM")

    def label_once(label, label_set):
        return label if label not in label_set else ""

    labels = set()

    if transient_catalog:  # one scatter call, not one plot call per event
        t = _mpl_times([evt['time'] for evt in transient_catalog])
        amp = np.array([evt.get('max_amplitude') or 0.0 for evt in transient_catalog], dtype=float)
        ax.plot(t, amp, 'o', color='orange', markersize=4, linestyle='none', label='Transient')
        labels.add('Transient')

    for trig in extended_triggers:
        t0, t1 = map(lambda x: date2num(x.datetime), (trig['time'], trig['endtime']))
        ax.axvspan(t0, t1, color='gray', alpha=0.4, label=label_once('Extended', labels))
        labels.add('Extended')

    for trig in swarm_triggers:
        t0, t1 = map(lambda x: date2num(x.datetime), (trig['time'], trig['endtime']))
        ax.axvspan(t0, t1, color='red', alpha=0.3, label=label_once('Swarm', labels))
        labels.add('Swarm')

    ax.set(title="SAM Event Timeline", ylabel="Amplitude (arbitrary units)", xlabel="Time (UTC)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%H:%M'))
    ax.grid(True)
    ax.legend(loc='upper left')
    plt.tight_layout()
    if show:
        plt.show()
    return fig

def plot_inter_event_intervals(transient_catalog, extended_triggers, swarm_triggers, show=True):
    def compute_intervals(times):
        return [(t2 - t1) for t1, t2 in zip(times[:-1], times[1:])], times[1:]

    """
    def plot_intervals(ax, times, label, color, unit='minute', logscale=True, window=3):
        intervals_sec, times_mid = compute_intervals(times)
        df = pd.DataFrame({'time': [t.datetime for t in times_mid], 'interval': intervals_sec})
        df['smoothed'] = df['interval'].rolling(window=window, min_periods=1).mean()
        if unit == 'hour':
            df[['interval', 'smoothed']] /= 3600
        elif unit == 'minute':
            df[['interval', 'smoothed']] /= 60

        ax.plot(df['time'], df['interval'], 'o:', label=f'{label} intervals', color=color, alpha=0.5, linewidth=0.2)
        ax.plot(df['time'], df['smoothed'], '-', label=f'{label} (rolling avg)', color=color, linewidth=2)
        if logscale:
            ax.set_yscale('log')
    """

    def plot_intervals(ax, times, label, color, amplitudes=None, unit='minute', logscale=True, window=3):
        # Compute inter-event intervals and midpoints
        intervals_sec, times_mid = compute_intervals(times)
        df = pd.DataFrame({'time': [t.datetime for t in times_mid], 'interval': intervals_sec})

        # Rolling average
        df['smoothed'] = df['interval'].rolling(window=window, min_periods=1).mean()

        # Convert units
        if unit == 'hour':
            df[['interval', 'smoothed']] /= 3600
        elif unit == 'minute':
            df[['interval', 'smoothed']] /= 60

        # Marker sizes scaled by amplitude (if provided)
        if amplitudes is not None and len(amplitudes) >= len(df):
            amp_array = np.array(amplitudes[1:])  # align with diff() result
            size = np.interp(amp_array, (amp_array.min(), amp_array.max() + 1e-10), (4, 20)) ** 2
        else:
            size = 16  # constant marker size fallback

        # Plot raw and smoothed interval series
        ax.scatter(df['time'], df['interval'], s=size, color=color, alpha=0.5, edgecolors='k', label=f"{label} intervals")
        ax.plot(df['time'], df['smoothed'], '-', color=color, linewidth=2, label=f"{label} (rolling avg)")

        if logscale:
            ax.set_yscale('log')

    # Preprocess event times and amplitudes
    transient_times = sorted([e['time'] for e in transient_catalog])
    transient_amps = [e.get('max_amplitude', 0.0) or 0.0 for e in transient_catalog]

    extended_times = sorted([e['time'] + 0.5 * (e['endtime'] - e['time']) for e in extended_triggers])
    extended_amps = [
        max(tr['endtime'] - tr['time'], 0.1) for tr in extended_triggers  # or replace with amplitudes if available
    ]

    swarm_times = sorted([e['time'] + 0.5 * (e['endtime'] - e['time']) for e in swarm_triggers])
    swarm_amps = [
        max(tr['endtime'] - tr['time'], 0.1) for tr in swarm_triggers  # or replace with amplitudes if available
    ]

    # Plot
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    plot_intervals(ax[0], extended_times, "Extended", "gray", amplitudes=extended_amps, unit='hour', logscale=False)
    plot_intervals(ax[0], swarm_times, "Swarm", "red", amplitudes=swarm_amps, unit='hour', logscale=False)
    ax[0].set_ylabel("Interval (hours)")
    ax[0].set_title("Inter-event Intervals: Extended + Swarm")
    ax[0].legend()
    ax[0].grid(True)

    plot_intervals(ax[1], transient_times, "Transient", "orange", amplitudes=transient_amps, unit='minute', logscale=False, window=10)
    ax[1].set_ylabel("Interval (minutes)")
    ax[1].set_title("Inter-event Intervals: Transient")
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%H:%M'))
    ax[1].legend()
    ax[1].grid(True)

    plt.xlabel("Time (UTC)")
    plt.tight_layout()
    if show:
        plt.show()
    return fig



def build_event_dataframe(transient_catalog, extended_triggers, swarm_triggers):
    """
    Returns a unified DataFrame for all event types, with:
    - event_type
    - time
    - duration (s)
    - max_amplitude
    - energy (if amplitude available)
    - inter_event_interval (optional, computed later)
    """
    rows = []

    for e in transient_catalog:
        amp = e.get('max_amplitude', 0.0) or 0.0
        dur = e.get('duration_minutes', 0.0) * 60.0
        energy = amp**2 if amp else None
        rows.append({
            'event_type': 'transient',
            'time': e['time'].datetime,
            'duration': dur,
            'amplitude': amp,
            'energy': energy
        })

    for e in extended_triggers:
        amp = e.get('max_amplitude', np.nan)
        dur = (e['endtime'] - e['time'])
        energy = amp**2 if not np.isnan(amp) else None
        rows.append({
            'event_type': 'extended',
            'time': (e['time'] + 0.5 * dur).datetime,
            'duration': dur,
            'amplitude': amp,
            'energy': energy
        })

    for e in swarm_triggers:
        dur = (e['endtime'] - e['time'])
        rows.append({
            'event_type': 'swarm',
            'time': (e['time'] + 0.5 * dur).datetime,
            'duration': dur,
            'amplitude': np.nan,
            'energy': np.nan
        })

    df = pd.DataFrame(rows)
    df.sort_values('time', inplace=True)
    df['interval'] = df['time'].diff().dt.total_seconds()
    return df.reset_index(drop=True)  

def analyze_event_correlations(df, show=True):
    """Print the correlation matrix of duration, amplitude, energy and interval, and plot it as a heatmap and a
    scatter matrix (matplotlib only). Returns (heatmap figure, scatter figure); None for either if there is
    too little data."""
    numeric_df = df[['duration', 'amplitude', 'energy', 'interval']].apply(pd.to_numeric, errors='coerce').dropna()
    if len(numeric_df) < 3:
        print("Too few complete events for correlations.")
        return None, None
    corr = numeric_df.corr()
    print("\nCorrelation Matrix:\n", corr.round(3))

    fig1, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(j, i, "" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=9)
    fig1.colorbar(im, ax=ax)
    ax.set_title("Correlation Matrix of Event Metrics")
    fig1.tight_layout()

    axes = pd.plotting.scatter_matrix(numeric_df, figsize=(8, 8), diagonal='hist', alpha=0.6)
    fig2 = axes[0, 0].figure
    fig2.suptitle("Scatter Matrix of Duration, Amplitude, Energy, Interval")
    if show:
        plt.show()
    return fig1, fig2


if __name__ == "__main__":
    dropbox_path = os.path.expanduser('~/Dropbox')
    BINARY_DIR = Path(dropbox_path) / 'DATA' / 'Montserrat' / 'RSAM_1'

    start_date = UTCDateTime(1996, 7, 27)
    end_date = UTCDateTime(1996,8,12)
    STA_SECONDS, LTA_SECONDS = 1200, 7200
    expanded_start = start_date - LTA_SECONDS
    expanded_end = end_date + LTA_SECONDS

    files = list(BINARY_DIR.glob(f'M???{start_date.year}.DAT'))
    stations = sorted(set(p.name[:4] for p in files))
    print(f"Processing {len(stations)} stations: {stations}")

    rsamObj = RSAM.readRSAMbinary(str(BINARY_DIR), stations, expanded_start, expanded_end, verbose=False, convert_legacy_ids_using_this_network='MV')
    if len(rsamObj) > 0:
        cat = decompose_sam(rsamObj, metric='mean', sta=STA_SECONDS, lta=LTA_SECONDS, outfile=None)