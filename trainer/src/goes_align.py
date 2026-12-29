"""Shared GOES-to-MRMS geostationary alignment re-export for `trainer/src/` (`Wave 2c` `#7` / `R8`).

Loads the single canonical pure-NumPy implementation from `collector/goes_align.py` so collector
(including future SatDump HRIT ingest) and trainer never drift on ABI projection math.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SHARED_PATH = Path(__file__).resolve().parents[2] / "collector" / "goes_align.py"
_SPEC = importlib.util.spec_from_file_location("_wm_shared_goes_align", _SHARED_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load shared goes_align module at {_SHARED_PATH}")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

DEFAULT_GOES_EAST_PROJ_ATTRS = _MOD.DEFAULT_GOES_EAST_PROJ_ATTRS
GoesAlignmentLUT = _MOD.GoesAlignmentLUT
build_goes_alignment_lut = _MOD.build_goes_alignment_lut
extract_proj_attrs = _MOD.extract_proj_attrs
latlon_to_abi_xy = _MOD.latlon_to_abi_xy
latlon_to_abi_xy_arrays = _MOD.latlon_to_abi_xy_arrays
target_latlon_axes = _MOD.target_latlon_axes
