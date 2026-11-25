"""Centaur input range must be stated (1 or 40 Vpp); Chaparral M25 is 0.4 V/Pa."""
import math

import pytest

from flovopy.stationmetadata.build import centaur_input_range
from flovopy.stationmetadata.sensors import ChaparralM25


@pytest.mark.parametrize("vpp, expected", [(40, 40.0), (1, 1.0), ("40", 40.0), (1.0, 1.0)])
def test_valid_input_ranges(vpp, expected):
    assert centaur_input_range({"vpp": vpp}) == expected


@pytest.mark.parametrize("vpp", [None, "", math.nan, 20, 2])
def test_blank_or_unexpected_input_range_is_an_error(vpp):
    with pytest.raises(ValueError):
        centaur_input_range({"vpp": vpp})


def test_missing_column_is_an_error():
    with pytest.raises(ValueError):
        centaur_input_range({})


def test_chaparral_low_gain_sensitivity():
    assert ChaparralM25() == 0.4
