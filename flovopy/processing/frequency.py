"""Offline waveform frequency measurements."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.signal import detrend, hilbert, butter, sosfilt, sosfiltfilt, welch


@dataclass(frozen=True)
class InstantaneousFrequencySettings:
    """Seconds relative to sample zero. Legacy smoothing bridges masked centres."""

    reference_start_s: float = 0.0
    reference_end_s: float = 5.0
    hilbert_edge_s: float = 1.0
    hilbert_envelope_floor_fraction: float = 0.1
    hilbert_smooth_s: float = 0.25
    legacy_smoothing: bool = False

    def __post_init__(self):
        if not (
            np.isfinite(
                [
                    self.reference_start_s,
                    self.reference_end_s,
                    self.hilbert_edge_s,
                    self.hilbert_smooth_s,
                ]
            ).all()
            and self.reference_start_s < self.reference_end_s
            and self.hilbert_edge_s >= 0
            and self.hilbert_smooth_s >= 0
            and 0 < self.hilbert_envelope_floor_fraction <= 1
        ):
            raise ValueError("Invalid instantaneous frequency settings")


def _runs(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def instantaneous_frequency(x, fs, settings=None):
    """Hilbert analytic phase and first-difference IF on finite contiguous runs.

    Each run is linearly detrended; no bandpass, interpolation or gap filling.
    IF time lies halfway between the two samples used by its phase difference.
    FFT Hilbert is OFFLINE/nonlocal. One-second edge exclusions are heuristic,
    not a guarantee of freedom from end effects. Signed raw IF is retained.
    """
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sampling rate")
    data = np.array(np.ma.asarray(x, dtype=float).filled(np.nan), copy=True)
    columns = [
        "time_trace_s",
        "envelope_counts",
        "phase_midpoint_rad",
        "instantaneous_hz_raw",
        "instantaneous_hz_valid",
        "instantaneous_hz_smoothed",
        "edge_excluded",
        "low_envelope",
        "nonpositive_or_nonfinite_frequency",
        "envelope_floor_counts",
    ]
    pieces = list(
        _analytic_runs(data, fs, settings or InstantaneousFrequencySettings(), False)
    )
    return (
        pd.concat(pieces, ignore_index=True)
        if pieces
        else pd.DataFrame(
            {
                c: pd.Series(
                    dtype=(
                        bool
                        if c
                        in [
                            "edge_excluded",
                            "low_envelope",
                            "nonpositive_or_nonfinite_frequency",
                        ]
                        else float
                    )
                )
                for c in columns
            }
        )
    )


def _analytic_runs(data, fs, cfg, compact):
    for a, b in _runs(np.isfinite(data)):
        if b - a < 4:
            continue
        y = detrend(data[a:b], type="linear")
        z = hilbert(y)
        phase = np.unwrap(np.angle(z))
        envelope = np.abs(z)
        times = (np.arange(a, b - 1) + 0.5) / fs
        raw = np.diff(phase) * fs / (2 * np.pi)
        mid_envelope = (envelope[:-1] + envelope[1:]) / 2
        ref = mid_envelope[
            (times >= cfg.reference_start_s) & (times < cfg.reference_end_s)
        ]
        ref = ref[np.isfinite(ref) & (ref > 0)]
        scale = float(np.median(ref)) if len(ref) else float(np.median(mid_envelope))
        floor = cfg.hilbert_envelope_floor_fraction * scale
        # Requiring BOTH endpoints avoids trusting a derivative across a node.
        low = np.minimum(envelope[:-1], envelope[1:]) <= max(
            floor, np.finfo(float).tiny
        )
        edge = ((times - a / fs) < cfg.hilbert_edge_s) | (
            ((b - 1) / fs - times) < cfg.hilbert_edge_s
        )
        bad = (raw <= 0) | ~np.isfinite(raw)
        valid = ~(
            low | edge | ~np.isfinite(raw)
        )  # signed estimates remain in summaries
        if compact:
            yield times, mid_envelope, raw, valid
            continue
        measured = np.where(valid, raw, np.nan)
        smooth = measured.copy()
        width = max(1, int(round(cfg.hilbert_smooth_s * fs)))
        if width % 2 == 0:
            width += 1
        if cfg.hilbert_smooth_s > 0 and width > 1:
            spans = [(0, len(valid))] if cfg.legacy_smoothing else _runs(valid)
            for i, j in spans:
                smooth[i:j] = (
                    pd.Series(measured[i:j])
                    .rolling(
                        width,
                        center=True,
                        min_periods=max(1, int(np.ceil(width * 0.5))),
                    )
                    .median()
                    .to_numpy(copy=True)
                )
            smooth[~valid] = (
                np.nan
            )  # no estimate at an unreliable centre; no gap crossing
        frame = pd.DataFrame(
            dict(
                time_trace_s=times,
                envelope_counts=mid_envelope,
                phase_midpoint_rad=(phase[:-1] + phase[1:]) / 2,
                instantaneous_hz_raw=raw,
                instantaneous_hz_valid=measured,
                instantaneous_hz_smoothed=smooth,
                edge_excluded=edge,
                low_envelope=low,
                nonpositive_or_nonfinite_frequency=bad,
                envelope_floor_counts=floor,
            )
        )
        yield frame


@dataclass(frozen=True)
class NoisePSD:
    """One-sided Hann Welch density in waveform units squared per Hz."""

    fs: float
    nperseg: int
    density: np.ndarray

    @property
    def frequencies(self):
        return np.fft.rfftfreq(self.nperseg, 1 / self.fs)


def _array(x):
    data = np.ma.asarray(x, dtype=float).filled(np.nan)
    if data.ndim != 1:
        raise ValueError("Expected one waveform")
    return data


def _density(x, fs, n):
    """Pool by number of complete segments, restarting overlap at each gap."""
    total = None
    count = 0
    for a, b in _runs(np.isfinite(x)):
        if b - a < n:
            continue
        _, p = welch(
            x[a:b],
            fs,
            window="hann",
            nperseg=n,
            noverlap=n // 2,
            detrend="linear",
            scaling="density",
        )
        weight = 1 + (b - a - n) // (n - n // 2)
        total = (
            p if total is None else total + (p - total) * (weight / (count + weight))
        )
        count += weight
    return total


def estimate_noise_psd(x, fs, *, seg_s=2.0):
    """Estimate a reusable reference from finite runs at the given sample rate."""
    if (
        not np.isfinite([fs, seg_s]).all()
        or min(fs, seg_s) <= 0
        or round(fs * seg_s) < 3
    ):
        raise ValueError("Invalid Welch sampling or duration")
    n = round(fs * seg_s)
    p = _density(_array(x), fs, n)
    if p is None:
        raise ValueError("No complete noise segment")
    return NoisePSD(fs, n, p)


def _filter(x, fs, band, mode):
    if mode is None:
        return x
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    # Four bandpass sections, no poles or zeros at the origin.
    pad = 3 * (2 * len(sos) + 1)
    minimum = max(3 * int(fs / band[0]), pad if mode == "zero-phase" else 0)
    y = np.full(x.shape, np.nan)
    for a, b in _runs(np.isfinite(x)):
        if b - a <= minimum:
            continue
        if mode == "causal":
            y[a:b] = sosfilt(sos, x[a:b])
        else:
            y[a:b] = sosfiltfilt(sos, x[a:b] - x[a:b].mean(), padlen=pad)
    return y


def _if_arrays(x, fs, band, mode, cfg, policy):
    y = _filter(x, fs, band, mode)
    values = np.full(len(y), np.nan)
    weights = np.zeros(len(y))
    negative = np.full(len(y), np.nan)
    for times, env, raw, valid in _analytic_runs(y, fs, cfg, True):
        i = round(times[0] * fs - 0.5)
        span = slice(i, i + len(raw))
        negative[span] = raw < 0
        if policy == "positive":
            valid &= raw > 0
        values[span] = np.where(valid, raw, np.nan)
        weights[span] = env**2
    return values, weights, negative


class IncompatibleBandError(ValueError):
    """Requested band exceeds a trace's usable frequency limit."""


def frequency_track(
    tr,
    t_ref=None,
    t_start=None,
    t_end=None,
    *,
    band,
    noise=None,
    noise_waveform=None,
    noise_psd=None,
    win_s=4.0,
    step_s=1.0,
    seg_s=None,
    hilbert=True,
    edge_s=1.0,
    floor_fraction=0.1,
    filter_mode="zero-phase",
    if_policy="signed",
    max_fraction=0.4,
    min_snr=None,
):
    """Measure complete scheduled windows relative to t_ref (default trace start).

    Supply at most one noise interval, same-rate waveform or NoisePSD.
    Filtering applies to IF only. Quality flags retain estimates for inspection.
    """
    fs = float(tr.stats.sampling_rate)
    lo, hi = band
    if not (
        np.isfinite([fs, lo, hi, max_fraction]).all()
        and fs > 0
        and 0 < lo < hi
        and 0 < max_fraction < 0.5
    ):
        raise ValueError("Invalid band, sampling rate or maximum fraction")
    if hi > max_fraction * fs:
        raise IncompatibleBandError(
            f"{tr.id}: {hi} Hz exceeds {max_fraction*fs:g} Hz at {fs:g} sps"
        )
    if filter_mode not in (None, "causal", "zero-phase") or if_policy not in (
        "signed",
        "positive",
    ):
        raise ValueError("Unknown filter mode or IF policy")
    if sum(v is not None for v in (noise, noise_waveform, noise_psd)) > 1:
        raise ValueError("Supply only one noise reference")
    if min_snr is not None and (not np.isfinite(min_snr) or min_snr < 0):
        raise ValueError("Invalid minimum SNR")
    if t_ref is None:
        t_ref = tr.stats.starttime
    offset = float(tr.stats.starttime - t_ref)
    start = offset if t_start is None else float(t_start)
    end = offset + len(tr.data) / fs if t_end is None else float(t_end)
    seg_s = win_s / 2 if seg_s is None else seg_s
    if not (
        np.isfinite([start, end, win_s, step_s, seg_s]).all()
        and start <= end
        and step_s > 0
        and 0 < seg_s <= win_s
        and seg_s * fs >= 3
    ):
        raise ValueError("Invalid window or segment timing")
    if noise is not None and not (np.isfinite(noise).all() and noise[0] < noise[1]):
        raise ValueError("Invalid noise interval")
    n = round(seg_s * fs)
    f = np.fft.rfftfreq(n, 1 / fs)
    use = (f >= lo) & (f <= hi)
    if not use.any():
        raise IncompatibleBandError("No Welch bin in band")
    # Include the right endpoint for KSC FFT context, never in a PSD window.
    first = min(start, noise[0]) if noise is not None else start
    last = max(end, noise[1]) if noise is not None else end
    left = max(0, int(np.floor((first - offset) * fs + 0.5)))
    right = max(0, int(np.floor((last - offset) * fs + 0.5)) + 1)
    x = _array(tr.data[left:right])
    origin = offset + left / fs

    def bounds(begin, finish, midpoint=0.0):
        # Snap floating point roundoff at grid boundaries before ceiling.
        def position(time):
            sample = (time - origin) * fs - midpoint
            return max(0, int(np.ceil(sample - 1e-8)))

        return position(begin), position(finish)

    ref_s = 5.0
    source = "none"
    pn = None
    if noise is not None:
        source = "interval"
        a, b = bounds(*noise)
        pn = _density(x[a:b], fs, n)
        if noise[0] <= start:
            ref_s = max(ref_s, noise[1] - noise[0])
    elif noise_waveform is not None:
        source = "waveform"
        pn = _density(_array(noise_waveform), fs, n)
    elif noise_psd is not None:
        source = "psd"
        pn = np.asarray(noise_psd.density, float)
        if (
            noise_psd.fs != fs
            or noise_psd.nperseg != n
            or pn.shape != f.shape
            or not np.isfinite(pn).all()
            or (pn < 0).any()
        ):
            raise ValueError("Incompatible noise PSD")
    if pn is not None:
        pn = pn[use]
    if hilbert:
        cfg = InstantaneousFrequencySettings(0, ref_s, edge_s, floor_fraction, 0)
        values, weights, negative = _if_arrays(
            x, fs, (lo, hi), filter_mode, cfg, if_policy
        )

    metrics = ["centroid_hz", "dominant_hz", "snr_power", "snr_excess"]
    if hilbert:
        metrics += [
            "if_median_hz",
            "if_q10_hz",
            "if_q90_hz",
            "if_weighted_hz",
            "if_valid_fraction",
            "if_negative_fraction",
        ]
    rows = []
    for index in range(
        max(0, int(np.floor((end - start - win_s + 1e-9) / step_s)) + 1)
    ):
        w = start + index * step_s
        stop = w + win_s
        a, b = bounds(w, stop)
        block = x[a:b]
        expected = max(1, round(win_s * fs))
        available = np.isfinite(block).sum()
        row = dict.fromkeys(metrics, np.nan)
        row.update(
            window_start_s=w,
            window_end_s=stop,
            t_s=w + win_s / 2,
            available_fraction=min(1.0, available / expected),
        )
        flags = []
        if pn is None:
            flags.append("no_noise" if source == "none" else "missing_noise")
        if available < 0.9 * win_s * fs:
            flags.append("insufficient_data")
        else:
            p = _density(block, fs, n)
            if p is None:
                flags.append("no_segment")
            else:
                power = p[use]
                if pn is not None:
                    ratio = power.sum() / max(pn.sum(), 1e-300)
                    row.update(snr_power=ratio, snr_excess=ratio - 1)
                    if pn.sum() == 0:
                        flags.append("zero_noise")
                    elif min_snr is not None and ratio < min_snr:
                        flags.append("low_snr")
                    power = np.clip(power - pn, 0, None)
                if power.sum() > 0:
                    row.update(
                        centroid_hz=np.sum(f[use] * power) / power.sum(),
                        dominant_hz=f[use][power.argmax()],
                    )
                else:
                    flags.append("no_power")
        if hilbert:
            i, j = bounds(w, stop, 0.5)
            valid = np.isfinite(values[i:j])
            v = values[i:j][valid]
            neg = negative[i:j]
            row["if_valid_fraction"] = min(1.0, len(v) / expected)
            if np.isfinite(neg).any():
                row["if_negative_fraction"] = np.nanmean(neg)
            if len(v):
                q10, median, q90 = np.quantile(v, [0.1, 0.5, 0.9])
                wt = weights[i:j][valid]
                row.update(
                    if_q10_hz=q10,
                    if_median_hz=median,
                    if_q90_hz=q90,
                    if_weighted_hz=np.sum(v * wt) / wt.sum(),
                )
            else:
                flags.append("no_valid_if")
        row["quality_flags"] = tuple(flags)
        row["exclusion_reasons"] = tuple(
            flag for flag in flags if flag != "no_noise" or min_snr is not None
        )
        rows.append(row)
    result = pd.DataFrame(
        rows,
        columns=[
            "window_start_s",
            "window_end_s",
            "t_s",
            *metrics,
            "available_fraction",
            "quality_flags",
            "exclusion_reasons",
        ],
    )
    result.attrs.update(
        band=(lo, hi),
        fs=fs,
        t_ref=str(t_ref),
        t_start=start,
        t_end=end,
        win_s=win_s,
        step_s=step_s,
        seg_s=seg_s,
        filter_mode=filter_mode,
        if_policy=if_policy,
        max_fraction=max_fraction,
        min_snr=min_snr,
        noise_source=source,
        noise_interval=None if noise is None else tuple(noise),
        hilbert=hilbert,
        edge_s=edge_s,
        floor_fraction=floor_fraction,
        reference_end_s=ref_s,
    )
    return result
