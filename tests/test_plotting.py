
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
