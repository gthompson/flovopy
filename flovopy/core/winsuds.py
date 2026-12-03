"""Deprecated alias: moved to flovopy.legacy.suds.winsuds (names unchanged)."""
import sys
import warnings

from flovopy.legacy.suds import winsuds as _winsuds

warnings.warn('flovopy.core.winsuds has moved to flovopy.legacy.suds.winsuds',
              FutureWarning, stacklevel=2)
sys.modules[__name__] = _winsuds   # the old name is the same module object (patching still works)
