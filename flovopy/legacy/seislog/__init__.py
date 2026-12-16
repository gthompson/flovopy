"""SEISLOG event files from OS9 (VME) and QNX acquisition computers.

- read_seislog: decode a file into a :class:`SeislogFile` (data, main header, every
  block's own timestamp, damage report); ``.timing()`` classifies the block clock,
  ``.to_stream()`` returns an ObsPy Stream
- read_os9 / read_qnx: straight to a Stream
- MVO_Y2K_YEARS, mvo_dsn_seed_id: Montserrat-specific helpers (opt-in)

See docs/legacy_seislog.md.
"""
from .core import (MVO_DSN_CHANNELS, MVO_Y2K_YEARS, SeislogError, SeislogFile, is_seislog,
                   mvo_dsn_seed_id, parse_block_header, read_header, read_os9, read_qnx,
                   read_seislog)

__all__ = ['MVO_DSN_CHANNELS', 'MVO_Y2K_YEARS', 'SeislogError', 'SeislogFile', 'is_seislog',
           'mvo_dsn_seed_id', 'parse_block_header', 'read_header', 'read_os9', 'read_qnx',
           'read_seislog']
