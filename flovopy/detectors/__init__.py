"""Environmental and cultural signal detectors on stage-1 features: rain, wind, machinery, thunder, lightning,
impulsive and emergent transients.

Each module has ``DEFAULTS`` and ``detect(store, start, end, seed_ids=None, **params)`` returning the flag table
of :mod:`flovopy.detectors.base`. See docs/detectors.md.
"""
DETECTORS = ("rain", "wind", "machinery", "thunder", "transient")
