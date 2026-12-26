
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

