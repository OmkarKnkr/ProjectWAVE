import numpy as np
import pytest

from src.core.transmission_line import TransmissionLine
from src.core.simulation import TransmissionLineSimulation


def create_simulation(time_steps=101):
    line = TransmissionLine(
        length=10,
        inductance=250e-9,
        capacitance=100e-12
    )

    simulation = TransmissionLineSimulation(
        line=line,
        spatial_points=11,
        time_steps=time_steps,
        time_step=1e-9
    )

    simulation.create_grid()
    return simulation


# Initialisation tests

def test_valid_initialisation():
    simulation = create_simulation()

    assert simulation.spatial_points == 11
    assert simulation.time_steps == 101
    assert simulation.time_step == pytest.approx(1e-9)


def test_invalid_spatial_points():
    line = TransmissionLine(10, 250e-9, 100e-12)

    with pytest.raises(ValueError):
        TransmissionLineSimulation(line, 1, 101, 1e-9)


def test_invalid_time_steps():
    line = TransmissionLine(10, 250e-9, 100e-12)

    with pytest.raises(ValueError):
        TransmissionLineSimulation(line, 11, 0, 1e-9)


def test_invalid_time_step():
    line = TransmissionLine(10, 250e-9, 100e-12)

    with pytest.raises(ValueError):
        TransmissionLineSimulation(line, 11, 101, 0)


# Grid generation tests

def test_spatial_grid():
    simulation = create_simulation()

    assert len(simulation.x) == 11
    assert simulation.x[0] == pytest.approx(0)
    assert simulation.x[-1] == pytest.approx(10)


def test_time_grid():
    simulation = create_simulation()

    assert len(simulation.t) == 101
    assert simulation.t[0] == pytest.approx(0)
    assert simulation.t[-1] == pytest.approx(100e-9)


def test_voltage_array_shape():
    simulation = create_simulation()

    assert simulation.voltage.shape == (101, 11)
    assert np.all(simulation.voltage == 0)


# Incident wave tests

def test_incident_wave_shape():
    simulation = create_simulation()

    wave = simulation.generate_incident_wave()

    assert wave.shape == (101, 11)


def test_incident_wave_peak():
    simulation = create_simulation()

    wave = simulation.generate_incident_wave(
        amplitude=2,
        pulse_center=10e-9,
        pulse_width=3e-9
    )

    assert wave[10, 0] == pytest.approx(2)


def test_incident_wave_propagation_delay():
    simulation = create_simulation()

    wave = simulation.generate_incident_wave(
        amplitude=2,
        pulse_center=10e-9,
        pulse_width=3e-9
    )

    # The pulse reaches the far end after 50 ns.
    assert wave[60, -1] == pytest.approx(2)


def test_incident_wave_invalid_width():
    simulation = create_simulation()

    with pytest.raises(ValueError):
        simulation.generate_incident_wave(pulse_width=0)


def test_incident_wave_non_finite_amplitude():
    simulation = create_simulation()

    with pytest.raises(ValueError):
        simulation.generate_incident_wave(amplitude=np.inf)


# Reflected wave tests

def test_reflected_wave_shape():
    simulation = create_simulation(time_steps=151)
    simulation.generate_incident_wave()

    reflected = simulation.generate_reflected_wave(0.5)

    assert reflected.shape == (151, 11)


def test_zero_reflection():
    simulation = create_simulation(time_steps=151)
    simulation.generate_incident_wave()

    reflected = simulation.generate_reflected_wave(0)

    assert np.allclose(reflected, 0)


def test_positive_reflection():
    simulation = create_simulation(time_steps=151)
    simulation.generate_incident_wave(
        amplitude=2,
        pulse_center=10e-9,
        pulse_width=3e-9
    )

    reflected = simulation.generate_reflected_wave(0.5)

    # Reflected pulse reaches the source after 100 ns.
    assert reflected[110, 0] == pytest.approx(1)


def test_negative_reflection():
    simulation = create_simulation(time_steps=151)
    simulation.generate_incident_wave(
        amplitude=2,
        pulse_center=10e-9,
        pulse_width=3e-9
    )

    reflected = simulation.generate_reflected_wave(-1)

    # A short circuit produces an inverted reflected wave.
    assert reflected[110, 0] == pytest.approx(-2)


def test_reflected_wave_invalid_coefficient():
    simulation = create_simulation(time_steps=151)
    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_reflected_wave(1.5)


def test_reflected_wave_non_finite_coefficient():
    simulation = create_simulation(time_steps=151)
    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_reflected_wave(np.inf)


# Total voltage tests

def test_total_voltage_calculation():
    simulation = create_simulation(time_steps=151)

    simulation.generate_incident_wave()
    simulation.generate_reflected_wave(0.5)

    total = simulation.calculate_total_voltage()

    assert np.allclose(
        total,
        simulation.incident_voltage + simulation.reflected_voltage
    )


def test_total_voltage_shape():
    simulation = create_simulation(time_steps=151)

    simulation.generate_incident_wave()
    simulation.generate_reflected_wave(0.5)

    total = simulation.calculate_total_voltage()

    assert total.shape == (151, 11)

# Multiple reflection tests

def test_multiple_reflections_shape():
    simulation = create_simulation(time_steps=151)

    simulation.generate_incident_wave()

    voltage = simulation.generate_multiple_reflections(
        load_reflection_coefficient=0.5,
        source_reflection_coefficient=0.5,
        max_reflections=5
    )

    assert voltage.shape == (151, 11)

def test_zero_load_reflection():
    simulation = create_simulation(time_steps=151)

    incident = simulation.generate_incident_wave().copy()

    voltage = simulation.generate_multiple_reflections(
        load_reflection_coefficient=0,
        source_reflection_coefficient=0.5,
        max_reflections=5
    )

    assert np.allclose(voltage, incident)

def test_zero_source_reflection():
    simulation = create_simulation(time_steps=151)

    simulation.generate_incident_wave()

    voltage = simulation.generate_multiple_reflections(
        load_reflection_coefficient=0.5,
        source_reflection_coefficient=0,
        max_reflections=5
    )

    expected = simulation.generate_incident_wave() + simulation.generate_reflected_wave(0.5)

    assert np.allclose(voltage, expected)

def test_negative_load_reflection():
    simulation = create_simulation(time_steps=151)

    simulation.generate_incident_wave()

    voltage = simulation.generate_multiple_reflections(
        load_reflection_coefficient=-1,
        source_reflection_coefficient=0,
        max_reflections=5
    )

    expected = (
        simulation.generate_incident_wave()
        + simulation.generate_reflected_wave(-1)
    )

    assert np.allclose(voltage, expected)

def test_positive_load_reflection():
    simulation = create_simulation(time_steps=151)

    simulation.generate_incident_wave()

    voltage = simulation.generate_multiple_reflections(
        load_reflection_coefficient=0.5,
        source_reflection_coefficient=0,
        max_reflections=5
    )

    expected = (
        simulation.generate_incident_wave()
        + simulation.generate_reflected_wave(0.5)
    )

    assert np.allclose(voltage, expected)

def test_no_reflections():
    simulation = create_simulation(time_steps=151)

    incident = simulation.generate_incident_wave().copy()

    voltage = simulation.generate_multiple_reflections(
        load_reflection_coefficient=0,
        source_reflection_coefficient=0,
        max_reflections=5
    )

    assert np.allclose(voltage, incident)

def test_multiple_bounces():
    simulation = create_simulation(time_steps=151)

    simulation.generate_incident_wave()

    voltage = simulation.generate_multiple_reflections(
        load_reflection_coefficient=0.5,
        source_reflection_coefficient=0.5,
        max_reflections=2
    )

    x_index = 5
    time_index = 135  # 135 ns

    expected = (
        0.5 * 0.5
        * np.exp(-0.5 * ((135e-9 - 10e-9 - (2 * 10 + 5) / 2e8) / 3e-9) ** 2)
    )

    assert np.isclose(
        voltage[time_index, x_index],
        expected,
        atol=1e-6
    )

def test_zero_max_reflections():
    simulation = create_simulation(time_steps=151)

    incident = simulation.generate_incident_wave().copy()

    voltage = simulation.generate_multiple_reflections(
        load_reflection_coefficient=0.5,
        source_reflection_coefficient=0.5,
        max_reflections=0
    )

    assert np.allclose(voltage, incident)

def test_invalid_load_reflection():
    simulation = create_simulation()

    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_multiple_reflections(
            load_reflection_coefficient=1.5,
            source_reflection_coefficient=0.5,
            max_reflections=5
        )

def test_invalid_source_reflection():
    simulation = create_simulation()

    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_multiple_reflections(
            load_reflection_coefficient=0.5,
            source_reflection_coefficient=1.5,
            max_reflections=5
        )

def test_nan_load_reflection():
    simulation = create_simulation()

    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_multiple_reflections(
            load_reflection_coefficient=float("nan"),
            source_reflection_coefficient=0.5,
            max_reflections=5
        )

def test_infinite_source_reflection():
    simulation = create_simulation()

    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_multiple_reflections(
            load_reflection_coefficient=0.5,
            source_reflection_coefficient=float("inf"),
            max_reflections=5
        )

def test_negative_max_reflections():
    simulation = create_simulation()

    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_multiple_reflections(
            load_reflection_coefficient=0.5,
            source_reflection_coefficient=0.5,
            max_reflections=-1
        )

def test_non_integer_max_reflections():
    simulation = create_simulation()

    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_multiple_reflections(
            load_reflection_coefficient=0.5,
            source_reflection_coefficient=0.5,
            max_reflections=2.5
        )

def test_boolean_max_reflections():
    simulation = create_simulation()

    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_multiple_reflections(
            load_reflection_coefficient=0.5,
            source_reflection_coefficient=0.5,
            max_reflections=True
        )

def test_zero_amplitude_incident_wave():
    simulation = create_simulation()

    voltage = simulation.generate_incident_wave(amplitude=0)

    assert np.allclose(voltage, 0)

def test_negative_amplitude_incident_wave():
    simulation = create_simulation()

    positive = simulation.generate_incident_wave(amplitude=1).copy()
    negative = simulation.generate_incident_wave(amplitude=-1)

    assert np.allclose(negative, -positive)

@pytest.mark.parametrize("amplitude", [
    float("nan"),
    float("inf"),
    float("-inf")
])

def test_invalid_pulse_amplitude(amplitude):
    simulation = create_simulation()

    with pytest.raises(ValueError):
        simulation.generate_incident_wave(amplitude=amplitude)


@pytest.mark.parametrize("pulse_center", [
    float("nan"),
    float("inf"),
    float("-inf")
])

def test_invalid_pulse_center(pulse_center):
    simulation = create_simulation()

    with pytest.raises(ValueError):
        simulation.generate_incident_wave(pulse_center=pulse_center)


@pytest.mark.parametrize("pulse_width", [
    0,
    -1e-9,
    float("nan"),
    float("inf"),
    float("-inf")
])

def test_invalid_pulse_width(pulse_width):
    simulation = create_simulation()

    with pytest.raises(ValueError):
        simulation.generate_incident_wave(pulse_width=pulse_width)

@pytest.mark.parametrize("reflection_coefficient", [
    1.5,
    -1.5,
    float("nan"),
    float("inf"),
    float("-inf")
])
def test_invalid_reflected_wave_coefficient(reflection_coefficient):
    simulation = create_simulation()

    simulation.generate_incident_wave()

    with pytest.raises(ValueError):
        simulation.generate_reflected_wave(reflection_coefficient)

def test_zero_reflection_coefficient():
    simulation = create_simulation()

    simulation.generate_incident_wave()

    reflected = simulation.generate_reflected_wave(0)

    assert np.allclose(reflected, 0)

def test_negative_reflection_coefficient():
    simulation = create_simulation()

    simulation.generate_incident_wave()

    positive = simulation.generate_reflected_wave(1).copy()
    negative = simulation.generate_reflected_wave(-1)

    assert np.allclose(negative, -positive)


def test_complete_simulation_pipeline():
    simulation = create_simulation(time_steps=151)

    simulation.generate_incident_wave()

    simulation.generate_reflected_wave(-1)

    total_voltage = simulation.calculate_total_voltage()

    assert total_voltage.shape == (151, 11)
    assert np.all(np.isfinite(total_voltage))
    assert np.allclose(
        total_voltage,
        simulation.incident_voltage + simulation.reflected_voltage
    )
