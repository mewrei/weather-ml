"""ABI signed-int16 `_FillValue=-1` packing regressions. Run: `pytest trainer/tests`.

Does not import xarray: the array/attr helper is the live collector path used by
`extract_crop_payload_from_dataset`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "collector"))

import hrit_ingest as hi  # noqa: E402


def test_signed_int16_fill_minus_one_does_not_overflow_and_round_trips():
    # 40000 stored as int16 is negative; fill -1 is uint16 65535.
    signed = np.array([[28000, -1, 40000 - 65536], [7, -1, 12345]], dtype=np.int16)
    packed, scale, offset, fill = hi.pack_abi_integer_band(
        signed,
        scale_factor=np.float32(0.005),
        add_offset=np.float32(100.0),
        fill_value=np.int16(-1),
        unsigned=hi.abi_attr_is_unsigned({"_Unsigned": "true"}),
    )
    assert packed.dtype == np.uint16
    assert int(fill) == 65535
    assert packed[0, 1] == 65535
    assert packed[0, 2] == 40000
    unpacked = hi.unpack_goes_npz(
        {
            "bands_packed": np.stack([packed] * 7, axis=0),
            "band_scales": np.full(7, scale, dtype=np.float32),
            "band_offsets": np.full(7, offset, dtype=np.float32),
            "band_fill_values": np.full(7, fill, dtype=np.uint16),
        }
    )
    expect = signed.view(np.uint16).astype(np.float32) * np.float32(0.005) + np.float32(100.0)
    assert np.isnan(unpacked[0, 0, 1]) and np.isnan(unpacked[0, 1, 1])
    assert abs(float(unpacked[0, 0, 0]) - float(expect[0, 0])) < 1e-4
    assert abs(float(unpacked[0, 0, 2]) - float(expect[0, 2])) < 1e-4
    assert abs(float(unpacked[0, 1, 0]) - float(expect[1, 0])) < 1e-4
    assert abs(float(unpacked[0, 1, 2]) - float(expect[1, 2])) < 1e-4


def test_fill_value_to_uint16_accepts_python_and_numpy_minus_one():
    assert int(hi.fill_value_to_uint16(-1, dtype=np.dtype("int16"), unsigned=True)) == 65535
    assert int(hi.fill_value_to_uint16(np.int16(-1), dtype=np.dtype("int16"), unsigned=True)) == 65535
    assert int(hi.fill_value_to_uint16(np.uint16(65535))) == 65535
