# Frequency analysis

Use a track to compare spectral power and instantaneous frequency (IF)
over time. For a single narrow-band oscillation the estimates should usually
agree. For several components or broadband noise the median IF can follow
quiet intervals and cancellation can produce negative phase velocities.

## API and examples

```python
from flovopy.processing.frequency import (
    frequency_track, instantaneous_frequency, InstantaneousFrequencySettings,
    estimate_noise_psd, NoisePSD, IncompatibleBandError,
)

# Volcanic earthquake with 20 seconds of pre-event recording
quake = frequency_track(tr, origin_time, 0, 60, band=(1, 18),
                        noise=(-20, 0), min_snr=3)
accepted = quake[quake.exclusion_reasons.map(len) == 0]

# Continuous tremor with a separate quiet recording in the same units
ref = estimate_noise_psd(quiet.data, quiet.stats.sampling_rate, seg_s=10)
tremor = frequency_track(continuous, band=(0.5, 8), win_s=20, step_s=5,
                         noise_psd=ref, hilbert=False)

# Rocket seismo-acoustic recording, at least 100 samples/s
launch = frequency_track(sensor, liftoff, -10, 300, band=(1, 40),
                         noise=(-330, -30), win_s=4, step_s=1)
samples = instantaneous_frequency(sensor.data, sensor.stats.sampling_rate,
                                  InstantaneousFrequencySettings(hilbert_smooth_s=0))
```

Choose the band based on instrument response, Nyquist margin and the
phenomenon. Keep it fixed across stations. The upper bound may equal
`max_fraction * fs` (default 0.4, configurable strictly between 0 and 0.5).
An excessive upper bound or no Welch bin raises IncompatibleBandError.
EnhancedTrace exposes `instantaneous_frequency(settings=None)` and
`frequency_track(*, band, **kwargs)`. EnhancedStream exposes the latter
and returns frames keyed by (zero-based position, SEED ID). Check
`frame.attrs.get("error")` for incompatible bands. Other invalid arguments
raise errors. No merge, interpolation, resampling or metadata writes occur.

```python
frequency_track(tr, t_ref=None, t_start=None, t_end=None, *, band,
                noise=None, noise_waveform=None, noise_psd=None,
                win_s=4., step_s=1., seg_s=None, hilbert=True,
                edge_s=1., floor_fraction=.1, filter_mode="zero-phase",
                if_policy="signed", max_fraction=.4, min_snr=None)
estimate_noise_psd(x, fs, *, seg_s=2.)
instantaneous_frequency(x, fs, settings=None)
```

Times are seconds from an ObsPy UTCDateTime (default trace start).
The default interval covers the trace through one sample past its last
timestamp. Only complete scheduled windows appear. Each includes its left
boundary and excludes its right. The signal slice includes the nearest
end sample for FFT context where available. Results depend on slice limits.
DataFrame attrs record the requested band, reference, sample rate, timing,
noise source and settings. Save these separately for CSV.

## Window columns and quality

| Columns | Meaning |
|---|---|
| window_start_s, window_end_s, t_s | Start, exclusive end and centre |
| centroid_hz, dominant_hz | Sum of frequency times power divided by total power, and first maximum bin |
| snr_power, snr_excess | Observed/noise band power R, and R − 1 before bin clipping, both linear |
| if_median_hz, if_q10_hz, if_q90_hz | Median and 10th and 90th percentiles of screened unsmoothed IF |
| if_weighted_hz | Sum of squared midpoint envelope times IF divided by sum of squared midpoint envelope |
| if_valid_fraction, available_fraction | Accepted IF or finite waveform count divided by rounded nominal window samples, capped at one |
| if_negative_fraction | Fraction below zero among raw computed derivatives, before screening |
| quality_flags, exclusion_reasons | Tuples of diagnostic codes and reasons to omit a window from joint analysis |

IF columns are absent when hilbert=False. Review flags before aggregating.
Estimates remain visible when only one measurement fails. An empty tuple
means no flags. `no_noise` means no reference requested and excludes only
when min_snr is set. All other codes are exclusion reasons.

* `missing_noise` means no complete reference segment. Both missing cases
  leave ratios undefined and use observed power.
* `zero_noise` marks zero reference band power. Disregard ratios in this
  case. The legacy denominator floor is 1e-300. `low_snr` means R < min_snr.
* `insufficient_data` means less than 90% waveform coverage.
  `no_segment` means no complete contiguous Welch segment.
  `no_power` means no remaining positive spectral power.
* `no_valid_if` means no accepted derivative, including short filtered runs.

## Spectra and noise

Welch uses the original waveform, a periodic Hann taper, linear detrending,
half overlap rounded down and one-sided density in input units squared/Hz.
Segment duration defaults to half the window. Each finite run restarts
segmentation. Average run spectra by complete segment count. Use inclusive
band bins on the common uniform grid, so bin width cancels in ratios.

Supply one interval in reference seconds, one same-rate 1-D array via
noise_waveform, or a NoisePSD(fs, nperseg, density) from the estimator.
Use identical calibration, units and sampling. A PSD must match the exact
rate and segment size. A bare array cannot carry these checks. For mixed
rates use a time interval or compute separate references. Subtract noise
binwise and clip negative residuals to zero for centroid and peak only.
Clipping biases residual power upward near the noise floor and can shift
the centroid. R − 1 may legitimately be negative.

## Phase and filtering

Only track IF uses the optional fourth-order Butterworth bandpass.
Use Python None for unfiltered IF (then out-of-band energy contributes),
"causal" for forward SOS filtering from rest, or "zero-phase" for
demeaned forward-backward filtering. Each finite run must exceed
3 × floor(fs / low_Hz) samples for either filter and 27 samples for
forward-backward padding. Gaps never connect. The FFT Hilbert transform
remains nonlocal even with a causal filter. Edge masks are heuristic.

Standalone samples use unfiltered finite runs of at least four samples.
After linear detrending, unwrap the analytic phase and multiply successive
differences by fs/(2π). time_trace_s labels half-sample midpoints.
envelope_counts and phase_midpoint_rad average adjacent endpoints.
The historical counts suffix denotes the input amplitude units.
instantaneous_hz_raw retains signs. instantaneous_hz_valid excludes
nonfinite values, edge_excluded and low_envelope. The diagnostic
nonpositive_or_nonfinite_frequency does not itself reject negative IF.
Track if_policy="positive" additionally requires IF > 0.

InstantaneousFrequencySettings defaults to reference_start_s=0,
reference_end_s=5, hilbert_edge_s=1, hilbert_envelope_floor_fraction=0.1,
hilbert_smooth_s=0.25 and legacy_smoothing=False. Either endpoint at or
below the floor fails. envelope_floor_counts uses the fraction times the
median positive midpoint envelope in the reference, falling back to the
run median. For tracks the first five seconds of the analysis piece extend
to the noise duration if longer and starting no later than the analysis.
Independent noise only affects spectra. instantaneous_hz_smoothed uses a
centred odd rolling median within valid runs with at least half support.
The pretrigger wrapper keeps legacy smoothing across masked centres.

For analytic z = A exp(iφ), Im(conj(z) z′) = A²φ′. Parseval therefore
relates the energy-weighted phase rate divided by 2π to the normalized
first spectral moment of z under matched integration and boundary conditions.
Finite differences, masking, tapering, smoothing, filtering, positive-only
selection, finite windows and noise subtraction can all break exact agreement.

Tracks allocate linear-sized working arrays and FFT workspace, without a
sample DataFrame. A 330 s, 2000 Hz synthetic trace produced 327 windows in
1.06 s with 68 MiB peak traced allocations, or 0.93 s and 11 MiB without IF.
These are single local runs. Splitting long recordings changes FFT edges.
