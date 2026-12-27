
import matplotlib.pyplot as plt

from src.visualization.plotting import plot_frequency_domain_response


fig, axes = plot_frequency_domain_response(
    time_step=0.1e-9,
    time_steps=8192,
    resistance=10,
    inductance=250e-9,
    conductance=1e-6,
    capacitance=100e-12,
    distance=5
)

plt.show()
