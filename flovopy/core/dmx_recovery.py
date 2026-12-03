"""Deprecated alias: moved to flovopy.legacy.suds.dmx.

recover_dmx_prefix, inspect_prefix and compare_ascii keep their signatures and
return values; new code should use flovopy.legacy.suds.read_dmx(path, mode=...).
"""
import warnings

from flovopy.legacy.suds.dmx import compare_ascii, inspect_prefix, recover_dmx_prefix  # noqa: F401

warnings.warn('flovopy.core.dmx_recovery has moved to flovopy.legacy.suds.dmx '
              '(recover_dmx_prefix(path) == read_dmx(path, mode="prefix"))',
              FutureWarning, stacklevel=2)


def read_empty():
    from obspy import Stream
    return Stream()
