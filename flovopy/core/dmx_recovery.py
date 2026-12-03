"""Deprecated: moved to :mod:`flovopy.legacy.dmx`.

``recover_dmx_prefix``, ``inspect_prefix`` and ``compare_ascii`` keep their
signatures and return values; new code should use ``flovopy.legacy.dmx.read_dmx``.
"""
import warnings

from flovopy.legacy.dmx import compare_ascii, inspect_prefix, recover_dmx_prefix  # noqa: F401

warnings.warn('flovopy.core.dmx_recovery is deprecated; use flovopy.legacy.dmx',
              DeprecationWarning, stacklevel=2)


def read_empty():
    from obspy import Stream
    return Stream()
