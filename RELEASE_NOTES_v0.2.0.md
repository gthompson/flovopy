# FLOVOpy v0.2.0

FLOVOpy (Florida Virtual Volcano Observatory tools for Python) is a set of ObsPy-based tools for volcano seismology and for recovering legacy seismic data. This release is the version used to build the Pinatubo 1991 seismic archive (Pinatubo1991SeismicData, https://github.com/gthompson/Pinatubo1991SeismicData). The archive is available at https://doi.org/10.7914/seq1-hh72 and can be downloaded from https://data.earthscope.org/archive/assembled/25-028/.

## Changes since v0.1.0-amos6

Legacy data recovery (`flovopy.legacy`)
- DMX: a validated reader, with optional resynchronisation.
- PC-SUDS: a Python DEMUX for multiplexed WVI/WVZ files, with optional recovery of blocks whose headers were overwritten (timing inferred) and a sample-range check.
- IRIG: decodes recorded IRIG channels and corrects digitizer clocks.
- SUDS/VDAP and HYPO71 code moved into `flovopy.legacy`; the old import paths still work and give a warning.
- Fixes to the SEISAN export, made while building the Pinatubo archive.

MiniSEED and SDS
- SDS writes are lossless by default: integer data, gaps skipped, STEIM2.
- Digital counts stay int32, and integer-valued float data is written as int32 STEIM2.
- `ingest.miniseed` can optionally save source segments that lose an overlap.
- Gem 16-bit overflows are detected, masked and repaired (`ingest.gem_overflow`).
- SEED band codes for Centaur broadband channels are set by sample rate.
- RT130 state-of-health files (stream 0) are read without rt2ms.

Station metadata and databases
- CSS3.0: a pure-Python flat-file writer with wfdisc and station relations; the sensor and instrument relations are the authoritative calibration.
- Chaparral M25 sensitivity corrected to 0.4 V/Pa, and Centaur input range no longer defaulted.

Data delivery
- `flovopy-dropoff`: uploads SDS archives and files to EarthScope Dropoff (dry run by default).

Packaging
- MIT licence, CITATION.cff and Zenodo metadata; package metadata now in `pyproject.toml`.
- Tests: 318 passed, 2 skipped (they need `earthscope-sdk` and an MVO S-file).
