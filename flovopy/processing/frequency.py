"""Offline waveform frequency measurements."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.signal import detrend, hilbert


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
