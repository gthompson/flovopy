"""One entry point for SUDS-era event files: work out the format, then read it.

==========  =======================================  =========================
format      file                                     reader
==========  =======================================  =========================
``dmx``     demultiplexed PC-SUDS (.DMX)             :func:`.dmx.read_dmx`
``mux``     multiplexed PC-SUDS (.WVM, .WVI, .WVZ)   :func:`.mux.read_mux`
``wva``     older, non-SUDS multiplexed (.WVA)       :func:`.wva.read_wva`
==========  =======================================  =========================

The extension is the first clue, but the contents decide: a renamed file is read as
what it is. In a PC-SUDS file the first waveform structure settles it (id 7, trace
descriptor: ``dmx``; id 6, MUXDATA: ``mux``); a WVA file has its own header. The
extension is used alone only when the contents do not say, e.g. for a file damaged
before its first waveform structure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from obspy import Stream

from .dmx import read_dmx
from .mux import MUXDATA_ID, TAG, _check_tag, _read_bytes, read_mux
from .wva import _head, read_wva

__all__ = ['detect_format', 'read_suds', 'read_suds_file', 'UnknownFormatError', 'EXTENSIONS']

EXTENSIONS = {'.dmx': 'dmx', '.wvm': 'mux', '.wvi': 'mux', '.wvz': 'mux', '.wva': 'wva'}
TRACE_ID = 7
MODES = ('strict', 'prefix', 'resync')


class UnknownFormatError(ValueError):
    """Neither the contents nor the extension identify a supported format."""


def _format_from_contents(blob):
    if _head(blob) is not None:
        return 'wva'
    if blob[:1] != b'S':
        return None
    machine, pos = blob[1:2], 0
    while pos < len(blob):
        # The id is trusted only if the whole structure is valid, except that the
        # waveform structure itself may run past the end of a truncated file.
        tag, reason = _check_tag(blob, pos, machine)
        if reason == 'structure_exceeds_file':
            tag = TAG.unpack_from(blob, pos)
        elif reason:
            return None
        if tag[2] in (MUXDATA_ID, TRACE_ID):
            return 'mux' if tag[2] == MUXDATA_ID else 'dmx'
        if reason:
            return None
        pos += TAG.size + tag[3] + tag[4]
    return None


def _detect(path):
    """Return (format, basis, format suggested by the extension)."""
    path = Path(path)
    by_name = EXTENSIONS.get(path.suffix.lower())
    found = _format_from_contents(_read_bytes(path)[0])
    if found:
        return found, 'contents', by_name
    if by_name:
        return by_name, 'extension', by_name
    raise UnknownFormatError('%s: not a recognised DMX, multiplexed SUDS or WVA file' % path.name)


def detect_format(path):
    """Return ``'dmx'``, ``'mux'`` or ``'wva'``; raise :class:`UnknownFormatError` otherwise."""
    return _detect(path)[0]


def read_suds(path, *, mode='strict', **kwargs):
    """Read a DMX, multiplexed SUDS or WVA file. Returns (Stream, report).

    The Stream is exactly what the format's own reader returns (raw samples, times
    and ids as stored). ``mode`` is ``strict``, ``prefix`` or ``resync``. WVA files
    have nothing to resynchronise on, so for them ``resync`` acts as ``prefix``.
    Other keyword arguments go to the format's reader.

    The report is that reader's, plus ``format``, ``format_basis`` (``contents`` or
    ``extension``) and ``extension_mismatch`` (True if the extension names another
    format).
    """
    if mode not in MODES:
        raise ValueError('mode must be one of %s' % (MODES,))
    fmt, basis, by_name = _detect(path)
    if fmt == 'wva' and mode == 'resync':
        mode = 'prefix'
    # Looked up here, not in a module-level table, so the readers can be replaced.
    reader = {'dmx': read_dmx, 'mux': read_mux, 'wva': read_wva}[fmt]
    stream, report = reader(path, mode=mode, **kwargs)
    report.update(format=fmt, format_basis=basis,
                  extension_mismatch=by_name is not None and by_name != fmt)
    return stream, report


def read_suds_file(path, fix=True, defaultnet=''):
    """Read any supported file with the legacy VDAP fixes; returns a Stream.

    Calls :func:`.vdap.read_dmx_file` or :func:`.vdap.read_wvm_file` and gives WVA
    files the same treatment: with ``fix``, an empty or ``unk`` network becomes
    ``defaultnet`` and 2048 is subtracted, as int32. ``stats.vdap_original_id`` is
    set, so it can be the ``reader`` of ``convert_dmx_to_seisan``. As in those
    readers, damaged files give what can be recovered and unreadable or
    unrecognised files give an empty Stream.
    """
    from .vdap import read_dmx_file, read_wvm_file
    try:
        fmt = detect_format(path)
    except (OSError, UnknownFormatError) as exc:
        print(f'Failed to read file: {path} | {exc}')
        return Stream()
    if fmt == 'dmx':
        return read_dmx_file(path, fix=fix, defaultnet=defaultnet)
    if fmt == 'mux':
        return read_wvm_file(path, fix=fix, defaultnet=defaultnet)
    try:
        st, report = read_wva(path, mode='prefix')
    except ValueError as exc:
        print(f'Failed to read WVA file: {path} | {exc}')
        return Stream()
    for tr in st:
        tr.stats.vdap_original_id = tr.id
        if report['partial']:
            tr.stats.wva_recovery = {'trailing_bytes': report['trailing_bytes']}
        if fix:
            if tr.stats.network.strip().lower() in ('', 'unk'):
                tr.stats.network = defaultnet
            tr.data = tr.data.astype(np.int32) - 2048
    return st
