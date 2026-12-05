import ast
from pathlib import Path

import numpy as np
import pytest

from thyrovision import postprocess
from thyrovision.postprocess import aggregate_by_patient, apply_temperature


def test_mean_per_patient():
    ids, means = aggregate_by_patient(
        ["b", "a", "b", "a", "a"], [0.2, 0.9, 0.4, 0.3, 0.6]
    )
    assert ids == ["a", "b"]
    assert means == pytest.approx([0.6, 0.3])


def test_ids_sorted_ascending_whatever_the_input_order():
    ids, means = aggregate_by_patient(["p3", "p1", "p2"], [0.3, 0.1, 0.2])
    assert ids == ["p1", "p2", "p3"]
    assert means == pytest.approx([0.1, 0.2, 0.3])


def test_single_image_patient_keeps_its_probability():
    ids, means = aggregate_by_patient(["only"], [0.77])
    assert ids == ["only"]
    assert means == pytest.approx([0.77])


def test_ids_stay_strings():
    ids, _ = aggregate_by_patient(["10", "9"], [0.5, 0.5])
    assert ids == ["10", "9"]  # string order, never cast to numbers


def test_aggregate_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        aggregate_by_patient(["a", "b"], [0.5])


def test_aggregate_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        aggregate_by_patient([], [])


def test_aggregate_non_finite_raises():
    with pytest.raises(ValueError, match="finite"):
        aggregate_by_patient(["a"], [float("nan")])


def test_temperature_one_is_identity():
    p = np.array([0.1, 0.5, 0.9])
    assert apply_temperature(p, 1.0) == pytest.approx(p)


def test_temperature_above_one_moves_toward_half():
    assert apply_temperature([0.9], 2.0)[0] == pytest.approx(0.75)


def test_temperature_below_one_moves_away_from_half():
    assert apply_temperature([0.75], 0.5)[0] == pytest.approx(0.9)


def test_temperature_clips_extreme_probabilities():
    out = apply_temperature([0.0, 1.0], 1.0)
    assert np.all(np.isfinite(out))
    assert out == pytest.approx([1e-6, 1 - 1e-6], abs=1e-12)


def test_temperature_preserves_order_and_input():
    p = np.array([0.2, 0.4, 0.8])
    original = p.copy()
    out = apply_temperature(p, 3.0)
    assert np.all(np.diff(out) > 0)
    assert np.array_equal(p, original)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_temperature_must_be_positive(bad):
    with pytest.raises(ValueError, match="positive"):
        apply_temperature([0.5], bad)


def test_imports_only_standard_library_and_numpy():
    tree = ast.parse(Path(postprocess.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert roots <= {"__future__", "collections", "numpy"}
