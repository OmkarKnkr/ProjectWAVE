
import numpy as np
import matplotlib.pyplot as plt

from src.core.frequency_domain import (
    calculate_propagation_constant,
    propagate_signal
)


# --------------------------------------------------
# Experiment 1: Frequency-dependent attenuation
# --------------------------------------------------

frequencies = np.linspace(1e6, 1e9, 1000)

inductance = 250e-9
capacitance = 100e-12
conductance = 1e-6

resistance_values = [5, 10, 20]

fig1, ax1 = plt.subplots(figsize=(10, 5))

for resistance in resistance_values:

    _, attenuation, _ = calculate_propagation_constant(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    attenuation_db = 8.686 * attenuation

    ax1.plot(
        frequencies / 1e6,
        attenuation_db,
        label=f"R = {resistance} Ω/m"
    )

ax1.set_title("Frequency-dependent Attenuation")
ax1.set_xlabel("Frequency (MHz)")
ax1.set_ylabel("Attenuation (dB/m)")
ax1.grid(True, alpha=0.3)
ax1.legend()

fig1.tight_layout()
fig1.savefig("attenuation_vs_frequency.png", dpi=150)


# --------------------------------------------------
# Experiment 2: Pulse distortion with distance
# --------------------------------------------------

time_step = 0.05e-9
number_of_samples = 400

time = np.arange(number_of_samples) * time_step

pulse_center = 5e-9
pulse_width = 0.5e-9

input_signal = np.exp(
    -((time - pulse_center) ** 2) / (2 * pulse_width ** 2)
)

distances = [1, 3, 5]

fig2, ax2 = plt.subplots(figsize=(10, 5))

# Plot original pulse
padded_input = np.pad(
    input_signal,
    (0, number_of_samples * 8 - number_of_samples)
)

output_time = np.arange(len(padded_input)) * time_step

ax2.plot(
    output_time * 1e9,
    padded_input,
    label="Input",
    linewidth=2
)

for distance in distances:

    output_signal = propagate_signal(
        input_signal,
        time_step,
        resistance=10,
        inductance=inductance,
        conductance=conductance,
        capacitance=capacitance,
        distance=distance,
        padding_factor=8
    )

    ax2.plot(
        output_time * 1e9,
        output_signal,
        label=f"Output — {distance} m"
    )

ax2.set_title("Pulse Distortion with Transmission Line Length")
ax2.set_xlabel("Time (ns)")
ax2.set_ylabel("Voltage (V)")
ax2.grid(True, alpha=0.3)
ax2.legend()

fig2.tight_layout()
fig2.savefig("pulse_distortion_vs_distance.png", dpi=150)

plt.show()
