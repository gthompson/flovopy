# Signal detectors and channel-health QC over an SDS archive

`flovopy.features`, `flovopy.qc` and `flovopy.detectors` turn a whole SDS archive into a table of flagged
intervals. The table covers channel health (dead, flat, railed, clipped, noisy, spikes, dropouts, DC steps, gain
steps) and environmental or cultural signals (rain, wind, machinery, thunder, impulsive and emergent transients). Each method was ported from a
project where it was tested against ground truth:

| Module | Flags | Origin | Validation there |
|---|---|---|---|
| `features.bandrms` | (10-s features) | BelhamLahars `bandrms.py` | identical spectra to the Belham archive |
| `qc.dead` | dead, flat | KSC `kscrockets/reports/floor.py`; Belham `availability.py` | 2026 KSC dead Centaur inputs; MTB2 after Aug 2019, MTB3 2020 |
| `qc.railed` | railed, clipped, plateau | Belham `availability.py`; KSC `ksclib/qc.py` | MTB masses at the stop; BCHH.62 CD7 2020 |
| `qc.noisy` | noisy | Belham `availability.noisy_days` | MTB3 HHZ from Aug 2018 (100-700x) |
| `qc.spikes` | spike | KSC `ksclib/qc.py` `find_spikes` | BCHH.62 CD7 Feb-May 2020 |
| `qc.steps` | dropout, dc_step | KSC `ksclib/qc.py` `longest_constant_run`; KSC calibration changepoints | BCHH.62 CD6 2020-11-05 |
| `qc.calibration` | gain_step | KSC `kscrockets/calibration.py` changepoints | KSC launch residuals |
| `qc.known` | (curated table) | KSC `ksclib/data_quality.py` | |
| `detectors.rain` | rain | Belham `rain/band_proxy.py`, `flow_detector.rain_flags` | SGH disdrometer: AUC 0.87 (MTB3 HDF 80-112 Hz) |
| `detectors.wind` | wind | Belham `rain/wind_detector.py` | TRPG METAR: AUC 0.97, 2.2 kt RMS |
| `detectors.machinery` | machinery | Belham `rain/machinery_detector.py` | MTB4 sand mining; MBGH tracks it |
| `detectors.thunder` | thunder_candidate, thunder | KSC `studies/thunder/` (13_thunder_paper) | GLM / METAR: 38/40 storm hours within 10 km, 3 % false hours |
| `detectors.lightning` | (GLM, pickup test) | KSC `studies/thunder/glm.py`, `emspikes.py` | |
| `detectors.transient` | impulsive_candidate, emergent_candidate, impulsive_transient, emergent_transient | KSC `ksclib/detectors.py` (launch and boom detectors) | KSC ensemble notebook 06: launch origins and landing booms with known times |

## Two stages

1. **Features** (`flovopy-features`): one pass over each SDS day file. Each UTC day is cut into 10-s blocks.
   For each block it stores:
   - the RMS in 16 log-spaced bands from 0.5 Hz to 0.45 fs (one FFT per block);
   - coverage, flat, peak, mean (DC), std, max |x|;
   - samples at max |x|, the longest constant run, and the spike count.

   Output: `<store>/<NET.STA.LOC.CHA>/<YYYY>.<DOY>.npz`, about 0.3-0.5 MB per channel-day. At 250 sps one
   channel-day takes 5-25 s, depending on how fast the archive disk is. The SDS archive is only read.
   BelhamLahars band-RMS archives can be read as they are; their missing statistics load as NaN.
2. **Flags** (`flovopy-flags`): every module works on the store alone, with the same interface:

```python
flags = module.detect(store, start, end, seed_ids=None, **params)   # -> pandas.DataFrame
```

Columns: `seed_id` (or `NET.*.*.*` for network-level flags), `start`, `end` (exclusive), `flag`, `detector`,
`score`, `detail`. A module that needs history (a 48-h background, a 7-day floor, a 60-day noise baseline, 30 days
of gain history) reads it from the store. `flovopy.detectors.base.to_grid(flags, start, end, "1min")` gives a
per-minute boolean matrix; `daily_summary(flags)` gives minutes per day, channel and flag.

Thunder has an optional third stage. It reads waveforms only for candidate hours (`sds_root` and `sites`
parameters; see the module docstring).

## Running it over an archive

```bash
flovopy-features --sds /raid/data/SDS_MVO --start 2018-11-01 --end 2018-11-16 \
                 --net MV --cha 'H[HD]?' --workers 8
flovopy-flags --features /raid/data/SDS_MVO/_features/bandrms --out $FLAGS --start 2018-11-01 --end 2018-11-16 --qc all --detectors all \
              --config montserrat.yaml
```

**Where features live.** The permanent store of an archive is `<SDS root>/_features/bandrms`, the default
for `--out`. Keeping it beside the data means it is mirrored and archived along with it. A store for a
trial or an active project can go under `~/work` (`--out`). It is derived data and can be rebuilt from the
waveforms (about 25 s per 100-sps channel-day per core), so it does not need the archive's sha256 index or
provenance records.

Without installation, use `python -m flovopy.qc.cli ...` (features) with `PYTHONPATH` set to the checkout.
`flovopy-flags` is `python -c "from flovopy.qc.cli import flags_main; flags_main()" ...`.

Parameters per module go in a YAML or JSON file (keys `qc.<name>` / `detectors.<name>`; `seed_ids` restricts the
channels). Every default is in the module's `DEFAULTS` dict. Example for the Montserrat MTB array:

```yaml
qc.dead:                                                          # counts in 0.5-1 / 1-5 / 5-40 Hz
  thresholds:
    "MV.MTB?.10.HDF": {std: null, lp: 2.0, mid: 3.0, hp: null}    # Centaur + infraBSU
    "MV.MTB?.00.HH?": {std: null, lp: 5.0, mid: 5.0, hp: 2.5}     # Centaur + Trillium Compact
qc.noisy:
  baseline: ["2018-04-01", "2018-07-01"]                          # BelhamLahars reference quarter
detectors.machinery:
  seed_ids: ["MV.MTB4.00.HHZ"]
  reference: {"MV.MTB4.00.HHZ": "MV.MTB1.00.HHZ"}
  use_rain: true
detectors.rain:
  z_on: 6.0           # the default; see "Calibration" below
```

`flovopy/research/mvo/detectors/montserrat_demo.yaml` is the configuration used for the SDS_MVO demo.

## What each test means, and its limits

- **dead / flat**: the window's band levels are all below digitizer-floor thresholds. The defaults are
  Nanometrics Centaur levels in counts, measured on the Belham array (dead MTB2 after 2019-08-08 against
  the quietest live windows). Infrasound (`?D?`) uses only the 0.5-1 and 1-5 Hz bands, as a dead infraBSU
  input is as loud at 5-40 Hz as a quiet live one. Other digitizers need their own levels: set them per
  seed-id pattern, or take the geometric midpoint of a known-good and a known-dead period
  (`qc.dead.threshold_between`). A flat window has most 10-s blocks spanning one count or less.
- **railed**: the window median |DC| is at least 0.24 of full scale (Belham: 2e6 counts). **clipped**:
  a block reaches 98 % of full scale. Full scale defaults to 2**23; give it per pattern for 16-bit or older
  digitizers. **plateau** is a heuristic for an unknown full scale: many samples at the block maximum in a
  loud block.
- **noisy**: the day's median 1-5 Hz RMS is at least 10 times the baseline. The baseline is a fixed
  reference period (recommended), or by default a rolling median of the preceding 60 days, which slowly
  adopts a persistent noise problem.
- **spike**: the per-block count of isolated glitches (jump > 50 robust steps that comes back within 5
  samples). `qc.spikes.spike_controls_amplitude` tells whether a spike sets an event's amplitude.
- **dropout**: a constant run of at least 1 s inside live data. **dc_step**: a significant, persistent
  change of the 1-min DC level, at least 5 times the typical block std, with at least half of it within two
  minutes (ramps and slow drift do not count). Mass re-centring and digitizer
  resets look like this, and Gem overflows are repaired by `flovopy.ingest.gem_overflow`.
- **gain_step**: a median step of at least 0.15 dex (x1.41, |z| >= 4) in the daily 10th percentile of
  0.5-2 Hz noise relative to the other channels of the same kind (leave-one-out). It is the KSC
  changepoint rule, run on continuous noise instead of launch amplitudes. A real change of site noise
  also triggers it, so check each step.
- **rain**: robust z of the 1-min 80-112 Hz infrasound level after removing a 48-h 20th-percentile
  background and the daily cycle. Wet when the 5-min running median exceeds `z_on` (6.0, from the Belham
  calibration: a 0.5 % false-alarm rate, catching 17-29 % of minutes with at least 2 mm/h). On channels
  below ~180 sps, the band moves down to the top of the channel's range. Dead channel-days are dropped
  first: a 25 Hz+ level that hardly varies all day (p95/p5 < 1.5, BelhamLahars `day_qc`).
- **wind**: hourly median-over-microphones of the 0.5-0.7 Hz infrasound level, minus half its
  hour-of-day median. A network flag; the score is the estimated speed in knots (TRPG calibration: AUC
  0.95 for >= 18 kt against <= 12 kt, 2.2 kt RMS). Dead channel-days are dropped first, as for rain.
- **machinery**: the 10-30 Hz level more than 10x its 7-day 10th-percentile floor for at least 20 min.
  Optionally it must be 5x more local than at a reference station and not wet.
  `detectors.machinery.daily_summary` reports local start and end times and the weekday.
- **thunder_candidate** (features): hours with at least 3 blocks whose peak is 12 times the hourly
  median std. Any impulsive source passes. **thunder** (waveforms) applies the KSC trigger-feature rules
  and the 3-in-30-min episode rule. With a single microphone (MTB), the coherence test needs the
  co-located seismometer as the second sensor, or it is skipped.
- **impulsive_transient / emergent_transient**: the KSC boom and launch detectors, renamed for the signal
  shape. An STA/LTA trigger is kept by its envelope: an impulsive pick lasts at most 6 s (1-40 Hz, envelope
  SNR >= 8), an emergent one at least 15 s and builds up (1-20 Hz, SNR >= 4, lead ratio < 1.5). An impulsive
  pick inside an emergent one on the same channel is part of it. Candidate hours come from the features: a
  block peak 12x the hourly std (impulsive), or the 1-20 Hz level 0.5 dex above its 30-min background for
  30 s (emergent). Only those hours are read and picked. Picks within 15 s (impulsive) or 120 s (emergent)
  form one flag. Rain, wind gusts and nearby traffic also make transients, so require `min_stations` >= 2
  on an array. For event times, `associate` gives a source origin (`mode="origin"`, with distances) or a
  network arrival (`mode="arrival"`). With KSC's `LAUNCH`/`BOOM` parameters and `trusted_networks={"1R"}`,
  the ported code reproduces ksclib's picks and associations exactly; checked on synthetic events on
  2026-12-26.
  **Not calibrated for archive scans.** On the Belham array (4 microphones, `min_stations=2`) it flagged about
  300-400 impulsive and 110-150 emergent transients a day (6 and 12 Nov 2018). Most impulsive flags have a
  lead ratio near 0.1, so they build up: they are not boom-like (KSC booms: 95 % above 1.3). They are more
  likely rain bursts, rockfalls or other local events. Treat the flags as candidates until the thresholds
  are tuned against events of known type.

## Calibration (Montserrat, Belham array, 2018-2019)

`python -m flovopy.research.mvo.detectors.calibrate_belham out.json` re-derives the rain threshold and the wind
calibration from the Belham band-RMS archive, the SGH disdrometer and TRPG METAR (about 15 min on newton).
The results are the defaults of `detectors.rain` (`z_on` 6.0) and `detectors.wind` (threshold 0.134,
kt = 6.42 W + 12.68). Details, and the dead-channel levels, are in
[detectors_calibration_belham.md](detectors_calibration_belham.md).

## Not ported (yet)

- BelhamLahars `rain/residual_detector.py`: a rain-noise model that needs a gauge, giving residuals.
- `rain/flow_detector.py`: rain-blind lahar/flow detection at 10-30 Hz.
- The lahar detector itself (`detect.py`): that is the lahar project's own science.
- KSC event-based relative calibration (needs located sources) and SOH-based health (mass positions, power,
  GPS) from `kscrockets/reports/health_*`. They are Centaur-SOH-specific and could follow as `qc.soh`.
- Array back-azimuth for thunder (`array_slowness` is ported; wiring it into `detect` needs element
  coordinates per site).
