"""App tests: no server is started, no real data."""

import pytest

from thyrovision.app import (
    NOTICE,
    build_app,
    build_description,
    check_settings,
    decide,
    format_result,
    parse_temperature,
    parse_threshold,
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


def test_parse_threshold():
    assert parse_threshold(None) is None
    assert parse_threshold("  ") is None
    assert parse_threshold("0.3546711395830167") == 0.3546711395830167


@pytest.mark.parametrize("bad", ["0", "1", "-0.1", "1.5", "abc", "nan", "inf"])
def test_parse_threshold_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        parse_threshold(bad)


def test_threshold_needs_checkpoint_and_temperature():
    with pytest.raises(SystemExit, match="needs THYROVISION_CHECKPOINT"):
        check_settings(None, 0.7, 0.35)
    with pytest.raises(SystemExit, match="needs THYROVISION_TEMPERATURE"):
        check_settings("/models/model.pt", None, 0.35)
    check_settings("/models/model.pt", 0.7, 0.35)
    check_settings("/models/model.pt", None, None)


def test_decision_uses_the_threshold_not_fifty_percent():
    # 49% is below 50% but above the evaluation threshold 0.3547.
    assert decide(0.49, 0.3546711395830167) == "malignant"
    assert decide(0.20, 0.3546711395830167) == "benign"
    assert decide(0.35, 0.35) == "malignant"  # at the threshold: positive
    assert decide(0.99, None) is None


def test_result_card_shows_decision_percentages_and_marker():
    html = format_result(0.486, 0.3546711395830167)
    assert '<div class="tv-head">malignant</div>' in html
    assert "48.6%" in html
    assert "51.4%" in html
    assert "tv-mark" in html
    assert "decision threshold 0.355" in html
    assert "0.131 above the threshold" in html


def test_result_card_without_threshold_has_no_decision_and_no_marker():
    html = format_result(0.49, None)
    assert "tv-head" not in html.split("</style>")[1]
    assert "tv-mark" not in html.split("</style>")[1]
    assert "49.0%" in html
    assert "No threshold" in html


def test_description_says_when_no_threshold_is_set():
    assert "No decision threshold" in build_description(True, 0.7)
    assert "No decision threshold" not in build_description(True, 0.7, 0.35)


def test_app_builds_with_a_threshold():
    app = build_app(
        load_model("efficientnet_b0"),
        checkpoint_loaded=False,
        temperature=0.7,
        threshold=0.35,
    )
    assert hasattr(app, "launch")
