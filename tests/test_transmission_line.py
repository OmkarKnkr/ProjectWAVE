import pytest

from src.core.transmission_line import TransmissionLine


def test_characteristic_impedance():
    line = TransmissionLine(
        length=10,
        inductance=250e-9,
        capacitance=100e-12
    )

    assert line.characteristic_impedance() == pytest.approx(50)


def test_propagation_velocity():
    line = TransmissionLine(
        length=10,
        inductance=250e-9,
        capacitance=100e-12
    )

    assert line.propagation_velocity() == pytest.approx(2e8)


def test_propagation_delay():
    line = TransmissionLine(
        length=10,
        inductance=250e-9,
        capacitance=100e-12
    )

    assert line.propagation_delay() == pytest.approx(50e-9)


def test_invalid_length():
    with pytest.raises(ValueError):
        TransmissionLine(
            length=0,
            inductance=250e-9,
            capacitance=100e-12
        )


def test_invalid_inductance():
    with pytest.raises(ValueError):
        TransmissionLine(
            length=10,
            inductance=0,
            capacitance=100e-12
        )


def test_invalid_capacitance():
    with pytest.raises(ValueError):
        TransmissionLine(
            length=10,
            inductance=250e-9,
            capacitance=0
        )
