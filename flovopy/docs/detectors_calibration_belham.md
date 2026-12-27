# Detector calibration on the Belham valley array (Montserrat, MTB1-4), 2018-2019

Run on newton on 2026-12-24 with `python -m flovopy.research.mvo.detectors.calibrate_belham`. It reads the
BelhamLahars band-RMS archive (`/raid/data/Montserrat/BelhamLahars/bandrms`, written from `/hal/data/SDS_MVO`) and
these reference records:

- **Rain**: SGH Thies LPM laser disdrometer (St Andrews), 1-min rain rate, 2018-04-01 to 2019-03-29,
  about 1.3 km from the array (`disdrometer/lpm_sgh_1min.csv`).
- **Wind**: TRPG (John A. Osborne airport) METAR from the Iowa Environmental Mesonet. The airport is
  about 6 km NE of the array and reports only about 10-22 UTC (`wind/trpg_metar.csv`).

Unlike BelhamLahars, no clock corrections are applied (MTB2 was off by up to 318 s in Nov 2018 - Mar 2019; the
other stations by a few s) and no noisy-day exclusions are made; dead channel-days are dropped in both.

## Rain (`detectors.rain`, infrasound 80-112 Hz)

z threshold = 99.5th percentile of gauge-dry minutes (no rain >= 0.1 mm/h within 2 h). Wet = >= 2 mm/h (maximum
over +-5 min). Hit = fraction of wet minutes above the threshold.

| channel | z_on | AUC wet vs dry | hit | false alarm |
|---|---|---|---|---|
| MV.MTB1.10.HDF | 34.1 | 0.69 | 0.02 | 0.004 |
| MV.MTB2.10.HDF | 9.5 | 0.64 | 0.10 | 0.005 |
| MV.MTB3.10.HDF | 5.5 | **0.87** | 0.29 | 0.003 |
| MV.MTB4.10.HDF | 8.6 | 0.62 | 0.06 | 0.005 |
| median of MTB1-4 | 6.5 | 0.74 | 0.17 | 0.005 |

BelhamLahars `band_proxy.py` gave AUC 0.87 for MTB3 and about 0.75 for the others, so the port reproduces
it. The default `z_on` is 6.0. At a 0.5 % false-alarm rate only 17-29 % of rainy minutes are flagged:
heavy, steady rain is caught, light rain is not. Lower `z_on` for more hits and more false alarms.

## Wind (`detectors.wind`, infrasound 0.5-0.7 Hz, median over MTB1-4)

Hours without rain (gauge where it has data, else the network rain z), 2018-03-29 to 2019-12-31, n = 6030 METAR
hours.

| threshold (W) | kt = a W + b | AUC >= 18 kt vs <= 12 kt | RMS error | windy hours detected |
|---|---|---|---|---|
| 0.134 | a = 6.42, b = 12.68 | **0.95** | **2.2 kt** | 0.85 |

BelhamLahars `wind_detector.py` gave AUC 0.97 and 2.2 kt RMS. These values are the module defaults.

## Dead channels (`qc.dead`)

The thresholds are the geometric midpoint between the dead level and the quietest live level (1st
percentile of 10-min windows). The dead level comes from MTB2 after 2019-08-08, which kept recording with
the sensors dead. The live levels come from MTB1-4 in Jun-Jul 2019 and Nov 2018. Levels are in counts, in
the 0.5-1 / 1-5 / 5-40 Hz bands:

| | dead | quietest live | threshold |
|---|---|---|---|
| infraBSU (HDF) | 1.1 / 2.3 / 5.3 | 3.5 / 3.7 / 6.0 | 2.0 / 3.0 / none (hp does not separate) |
| Trillium Compact (HHZ) | 1.2 / 2.0 / 0.8 | 21 / 14 / 7.3 | 5 / 5 / 2.5 |

These are the module defaults for `?D?` and other channels. They hold for Nanometrics Centaurs; other
digitizers need their own values.
