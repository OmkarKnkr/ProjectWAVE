
import math
import pytest

from src.core.analysis import (
    calculate_vswr,
    calculate_return_loss,
    calculate_reflected_voltage,
    calculate_load_voltage
)


# VSWR tests

def test_vswr_matched_line():
    assert calculate_vswr(0) == pytest.approx(1)


def test_vswr_partial_reflection():
    assert calculate_vswr(1 / 3) == pytest.approx(2)


def test_vswr_total_reflection():
    assert calculate_vswr(1) == math.inf


def test_vswr_negative_reflection():
    assert calculate_vswr(-0.5) == pytest.approx(3)


# Return loss tests

def test_return_loss_matched_line():
    assert calculate_return_loss(0) == math.inf


def test_return_loss_partial_reflection():
    assert calculate_return_loss(0.1) == pytest.approx(20)


def test_return_loss_total_reflection():
    assert calculate_return_loss(1) == pytest.approx(0)


# Reflected voltage tests

def test_reflected_voltage_positive():
    assert calculate_reflected_voltage(2, 0.5) == pytest.approx(1)


def test_reflected_voltage_negative():
    assert calculate_reflected_voltage(2, -0.5) == pytest.approx(-1)


# Load voltage tests

def test_load_voltage_matched():
    assert calculate_load_voltage(2, 0) == pytest.approx(2)


def test_load_voltage_open_circuit():
    assert calculate_load_voltage(2, 1) == pytest.approx(4)


def test_load_voltage_short_circuit():
    assert calculate_load_voltage(2, -1) == pytest.approx(0)


# Invalid input tests

def test_vswr_invalid_reflection():
    with pytest.raises(ValueError):
        calculate_vswr(1.5)


def test_return_loss_invalid_reflection():
    with pytest.raises(ValueError):
        calculate_return_loss(1.5)


def test_reflected_voltage_invalid_reflection():
    with pytest.raises(ValueError):
        calculate_reflected_voltage(2, 1.5)


def test_load_voltage_invalid_reflection():
    with pytest.raises(ValueError):
        calculate_load_voltage(2, 1.5)


def test_reflected_voltage_non_finite_input():
    with pytest.raises(ValueError):
        calculate_reflected_voltage(math.inf, 0.5)


def test_load_voltage_non_finite_input():
    with pytest.raises(ValueError):
        calculate_load_voltage(2, math.nan)
