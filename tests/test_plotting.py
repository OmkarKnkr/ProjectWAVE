import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.visualization.plotting import (
    plot_voltage_profile,
    plot_voltage_heatmap
)
from test_simulation import create_simulation
from src.visualization.plotting import plot_lossy_propagation
from src.visualization.plotting import plot_frequency_domain_response
from src.visualization.plotting import plot_impulse_response
def test_voltage_profile_plot():
    simulation = create_simulation()

    simulation.generate_incident_wave()
    simulation.generate_reflected_wave(-1)
    simulation.calculate_total_voltage()

    plot_voltage_profile(simulation, 10)

    assert len(plt.gcf().axes) == 1

    plt.close("all")


def test_voltage_heatmap_plot():
    simulation = create_simulation()

    simulation.generate_incident_wave()
    simulation.generate_reflected_wave(-1)
    simulation.calculate_total_voltage()

    plot_voltage_heatmap(simulation)

    assert len(plt.gcf().axes) == 2

    plt.close("all")


def test_voltage_profile_invalid_time_index():
    simulation = create_simulation()

    simulation.generate_incident_wave()
    simulation.generate_reflected_wave(-1)
    simulation.calculate_total_voltage()

    with pytest.raises(IndexError):
        plot_voltage_profile(simulation, 200)

    plt.close("all")


def test_plot_lossy_propagation_creates_figure():

    input_signal = np.zeros(100)
    input_signal[20] = 1.0

    output_signal = np.zeros(400)
    output_signal[30] = 0.8

    fig, ax = plot_lossy_propagation(
        input_signal,
        output_signal,
        time_step=1e-9
    )

    assert fig is not None
    assert ax is not None
    assert len(ax.lines) == 2

    assert ax.get_xlabel() == "Time (ns)"
    assert ax.get_ylabel() == "Voltage (V)"

    plt.close(fig)


def test_plot_lossy_propagation_rejects_mismatched_lengths():

    input_signal = np.zeros(100)
    output_signal = np.zeros(50)

    with np.testing.assert_raises(ValueError):
        plot_lossy_propagation(
            input_signal,
            output_signal,
            time_step=1e-9
        )


def test_plot_lossy_propagation_rejects_invalid_time_step():

    input_signal = np.zeros(100)
    output_signal = np.zeros(400)

    with np.testing.assert_raises(ValueError):
        plot_lossy_propagation(
            input_signal,
            output_signal,
            time_step=0
        )


def test_plot_lossy_propagation_marks_peaks():

    input_signal = np.zeros(100)
    input_signal[20] = 1.0

    output_signal = np.zeros(400)
    output_signal[30] = 0.8

    fig, ax = plot_lossy_propagation(
        input_signal,
        output_signal,
        time_step=1e-9
    )

    assert len(ax.collections) == 2

    input_peak = ax.collections[0].get_offsets()[0]
    output_peak = ax.collections[1].get_offsets()[0]

    assert input_peak[0] == pytest.approx(20.0)
    assert output_peak[0] == pytest.approx(30.0)

    plt.close(fig)


def test_plot_lossy_propagation_calculates_attenuation():

    input_signal = np.zeros(100)
    input_signal[20] = 1.0

    output_signal = np.zeros(400)
    output_signal[30] = 0.5

    fig, ax = plot_lossy_propagation(
        input_signal,
        output_signal,
        time_step=1e-9
    )

    expected_attenuation = 20 * np.log10(2)

    assert f"{expected_attenuation:.2f} dB" in ax.get_title()

    plt.close(fig)


def test_plot_lossy_propagation_handles_zero_input():

    input_signal = np.zeros(100)
    output_signal = np.zeros(400)

    fig, ax = plot_lossy_propagation(
        input_signal,
        output_signal,
        time_step=1e-9
    )

    assert "N/A" in ax.get_title()

    plt.close(fig)


def test_frequency_domain_response_creates_four_plots():

    fig, axes = plot_frequency_domain_response(
        time_step=0.1e-9,
        time_steps=1024,
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12,
        distance=5
    )

    assert fig is not None
    assert axes.shape == (2, 2)

    for ax in axes.flat:
        assert len(ax.lines) == 1
        assert ax.get_xscale() == "log"

    plt.close(fig)


def test_frequency_domain_response_rejects_invalid_time_step():

    with pytest.raises(ValueError):
        plot_frequency_domain_response(
            time_step=0,
            time_steps=1024,
            resistance=10,
            inductance=250e-9,
            conductance=1e-6,
            capacitance=100e-12,
            distance=5
        )


def test_frequency_domain_response_rejects_invalid_distance():

    with pytest.raises(ValueError):
        plot_frequency_domain_response(
            time_step=0.1e-9,
            time_steps=1024,
            resistance=10,
            inductance=250e-9,
            conductance=1e-6,
            capacitance=100e-12,
            distance=-1
        )


def test_frequency_domain_response_rejects_invalid_time_steps():

    with pytest.raises(ValueError):
        plot_frequency_domain_response(
            time_step=0.1e-9,
            time_steps=1,
            resistance=10,
            inductance=250e-9,
            conductance=1e-6,
            capacitance=100e-12,
            distance=5
        )

def test_plot_impulse_response():

    impulse = np.zeros(1024)
    impulse[0] = 1.0
    impulse[50] = 0.5
    impulse[100] = 0.01

    transfer = np.fft.rfft(impulse)

    fig, ax = plot_impulse_response(
        transfer,
        time_step=1e-9,
        tolerance=1e-2
    )

    assert fig is not None
    assert ax is not None

    assert len(ax.lines) == 4

    assert "Estimated Duration" in ax.get_title()

    plt.close(fig)