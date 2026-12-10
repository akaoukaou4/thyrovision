"""App tests: no server is started, no real data."""

import pytest

from thyrovision.app import (
    NOTICE,
    build_app,
    build_description,
    parse_temperature,
)
from thyrovision.inference import load_model


def test_notice_says_not_a_diagnostic_tool():
    assert "not a diagnostic tool" in NOTICE


def test_description_without_checkpoint_says_random_weights():
    text = build_description(checkpoint_loaded=False, temperature=None)
    assert "RANDOM" in text
    assert "not calibrated" in text


def test_description_with_checkpoint_and_no_temperature_is_uncalibrated():
    text = build_description(checkpoint_loaded=True, temperature=None)
    assert "RANDOM" not in text
    assert "not calibrated" in text


def test_description_with_temperature_names_it():
    text = build_description(checkpoint_loaded=True, temperature=1.5)
    assert "T = 1.5" in text
    assert "not calibrated" not in text


def test_parse_temperature():
    assert parse_temperature(None) is None
    assert parse_temperature("  ") is None
    assert parse_temperature("1.25") == 1.25


@pytest.mark.parametrize("bad", ["0", "-1", "abc", "nan", "inf"])
def test_parse_temperature_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        parse_temperature(bad)


def test_app_builds_without_starting_a_server():
    app = build_app(load_model("efficientnet_b0"), checkpoint_loaded=False)
    assert hasattr(app, "launch")
