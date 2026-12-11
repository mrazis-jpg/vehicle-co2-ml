"""Run with:  python -m pytest -q   (after python src/train_evaluate.py)"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import split_transmission  # noqa: E402
from predict import main, predict_one  # noqa: E402

GOOD = {"make": "Toyota", "vehicle_class": "SUV - SMALL", "engine_l": 2.5, "cylinders": 4,
        "transmission": "AV", "fuel_type": "X"}


def test_valid_prediction_is_plausible():
    out = predict_one(GOOD)
    assert 120 < out["co2_g_km"] < 260
    assert out["interval_90"][0] < out["co2_g_km"] < out["interval_90"][1]
    assert out["warnings"] == []


def test_bigger_engine_predicts_more_co2():
    small = predict_one(GOOD)["co2_g_km"]
    big = predict_one({**GOOD, "engine_l": 5.0, "cylinders": 8})["co2_g_km"]
    assert big > small


@pytest.mark.parametrize("bad, msg", [
    ({"engine_l": None}, "Missing"),
    ({"engine_l": "big"}, "must be numbers"),
    ({"engine_l": 20}, "outside supported range"),
    ({"cylinders": 1}, "outside supported range"),
    ({"fuel_type": "ELECTRIC"}, "fuel_type must be one of"),
    ({"transmission": "XYZ"}, "Unrecognised transmission"),
    ({"transmission": "A12"}, "gears"),
])
def test_invalid_inputs_raise_clear_errors(bad, msg):
    with pytest.raises(ValueError, match=msg):
        predict_one({**GOOD, **bad})


def test_unknown_make_warns_but_still_predicts():
    out = predict_one({**GOOD, "make": "RIVIAN-ICE"})
    assert any("not seen in training" in w for w in out["warnings"])
    assert out["co2_g_km"] > 0


def test_transmission_parsing():
    assert split_transmission("as8") == ("AS", 8)
    assert split_transmission("AV") == ("AV", 0)
    assert split_transmission("M6") == ("M", 6)


def test_cli_returns_error_code_on_bad_input(capsys):
    code = main(["--make", "FORD", "--vehicle-class", "COMPACT", "--engine-l", "-1",
                 "--cylinders", "4", "--transmission", "A6", "--fuel-type", "X"])
    assert code == 1
    assert "outside supported range" in capsys.readouterr().err


def test_csv_batch_skips_bad_rows(tmp_path, capsys):
    p = tmp_path / "fleet.csv"
    p.write_text("make,vehicle_class,engine_l,cylinders,transmission,fuel_type\n"
                 "HONDA,COMPACT,1.5,4,AV7,X\n"
                 "HONDA,COMPACT,,4,AV7,X\n")
    assert main(["--csv", str(p)]) == 0
    out = capsys.readouterr().out
    assert '"co2_g_km"' in out and '"error"' in out
