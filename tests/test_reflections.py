import pytest

from src.core.reflections import (
    load_reflection_coefficient,
    source_reflection_coefficient
)


def test_matched_load():
    assert load_reflection_coefficient(50, 50) == pytest.approx(0)


def test_open_circuit_load():
    assert load_reflection_coefficient(float("inf"), 50) == pytest.approx(1)


def test_short_circuit_load():
    assert load_reflection_coefficient(0, 50) == pytest.approx(-1)


def test_mismatched_load():
    assert load_reflection_coefficient(100, 50) == pytest.approx(1 / 3)


def test_matched_source():
    assert source_reflection_coefficient(50, 50) == pytest.approx(0)


def test_open_circuit_source():
    assert source_reflection_coefficient(float("inf"), 50) == pytest.approx(1)


def test_short_circuit_source():
    assert source_reflection_coefficient(0, 50) == pytest.approx(-1)


def test_invalid_load_impedance():
    with pytest.raises(ValueError):
        load_reflection_coefficient(-10, 50)


def test_invalid_source_impedance():
    with pytest.raises(ValueError):
        source_reflection_coefficient(-10, 50)


def test_invalid_characteristic_impedance():
    with pytest.raises(ValueError):
        load_reflection_coefficient(50, 0)
