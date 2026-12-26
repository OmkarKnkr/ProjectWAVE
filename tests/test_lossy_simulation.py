import numpy as np
import pytest

from src.core.transmission_line import TransmissionLine
from src.core.simulation import TransmissionLineSimulation


@pytest.fixture
def simulation():

    line = TransmissionLine(
        length=1.0,
        inductance=250e-9,
        capacitance=100e-12
    )

    sim = TransmissionLineSimulation(
        line=line,
        spatial_points=11,
        time_steps=500,
        time_step=0.1e-9
    )

    sim.create_grid()

    return sim


def test_lossy_propagation_output_shape(simulation):

    voltage = simulation.generate_lossy_propagation(
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12
    )

    assert voltage.shape == (500, 11)


def test_lossy_propagation_returns_finite_values(simulation):

    voltage = simulation.generate_lossy_propagation(
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12
    )

    assert np.all(np.isfinite(voltage))


def test_lossy_propagation_zero_distance_matches_input(simulation):

    voltage = simulation.generate_lossy_propagation(
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12
    )

    input_signal = voltage[:, 0]

    expected_signal = np.exp(
        -0.5 * ((simulation.t - 10e-9) / 3e-9) ** 2
    )

    np.testing.assert_allclose(
        input_signal,
        expected_signal,
        atol=1e-10
    )


def test_lossy_propagation_attenuates_signal(simulation):

    voltage = simulation.generate_lossy_propagation(
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12
    )

    input_peak = np.max(np.abs(voltage[:, 0]))
    output_peak = np.max(np.abs(voltage[:, -1]))

    assert output_peak < input_peak

def test_lossy_propagation_has_expected_delay(simulation):

    voltage = simulation.generate_lossy_propagation(
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12
    )

    input_peak_index = np.argmax(voltage[:, 0])
    output_peak_index = np.argmax(voltage[:, -1])

    measured_delay = (
        output_peak_index - input_peak_index
    ) * simulation.time_step

    expected_delay = 5e-9

    assert measured_delay == pytest.approx(
        expected_delay,
        abs=simulation.time_step
    )