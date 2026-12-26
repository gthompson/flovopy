"""Channel-health tests on stage-1 features: dead, railed, noisy, spikes, steps, calibration, known issues.

Each module has ``DEFAULTS`` and ``detect(store, start, end, seed_ids=None, **params)`` returning the flag table
of :mod:`flovopy.detectors.base`. See docs/detectors.md.
"""
QC_TESTS = ("dead", "railed", "noisy", "spikes", "steps", "calibration")
