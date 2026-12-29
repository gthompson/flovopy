"""STATION0.HYP minutes are F5.3: '1644613' is 16 deg 44.613 min, not 44613 min or 44 min 61.3 s."""
import pytest

from flovopy.legacy.hypo71.station0 import parse_station0_line, station0_minutes


def test_minutes_forms():
    assert station0_minutes("44613") == pytest.approx(44.613)
    assert station0_minutes(" 9609") == pytest.approx(9.609)
    assert station0_minutes("44.53") == pytest.approx(44.53)


def test_dsn_line_implied_decimal():
    r = parse_station0_line("  MBBE1644613N 62 9609W 102")
    assert r["latitude"] == pytest.approx(16 + 44.613 / 60)
    assert r["longitude"] == pytest.approx(-(62 + 9.609 / 60))
    assert r["elevation_m"] == 102


def test_both_forms_of_one_site_agree():
    # MVO writes Windy Hill both ways: MBWH '1644531' and MWHZ '1644.53'
    a = parse_station0_line("  MBWH1644531N 6211456W 407")
    b = parse_station0_line("  MWHZ1644.53N 6211.45W 407")
    assert abs(a["latitude"] - b["latitude"]) < 2e-4  # ~20 m
    assert abs(a["longitude"] - b["longitude"]) < 2e-4


def test_parse_station0hyp_file(tmp_path):
    from flovopy.seisanio.utils.parsing import parse_station0hyp
    f = tmp_path / "STATION0.HYP"
    f.write_text("  MBBE1644613N 62 9609W 102\n  MWHZ1644.53N 6211.45W 407\n")
    df = parse_station0hyp(str(f))
    assert df.lat.iloc[0] == pytest.approx(16 + 44.613 / 60)
    assert df.lon.iloc[0] == pytest.approx(-(62 + 9.609 / 60))
    assert df.lat.iloc[1] == pytest.approx(16 + 44.53 / 60)
