"""Moved to :mod:`flovopy.seisanio.seislog`; this name re-exports it unchanged.

SEISLOG is the format SEISAN's ``os9sei``/``qnxsei`` convert from, so the reader
now lives in seisanio, next to the SEISAN writer.  ``flovopy.legacy.seislog`` and
``flovopy.legacy.seislog.core`` keep working.  See docs/seisanio_seislog.md.
"""
import sys

from flovopy.seisanio import seislog as core
from flovopy.seisanio.seislog import (SeislogError, SeislogFile, is_seislog, parse_block_header,
                                      read_header, read_os9, read_qnx, read_seislog, seislog_to_wavfile)

sys.modules[__name__ + '.core'] = core

__all__ = ['SeislogError', 'SeislogFile', 'is_seislog', 'parse_block_header', 'read_header',
           'read_os9', 'read_qnx', 'read_seislog', 'seislog_to_wavfile']
