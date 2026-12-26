
import numpy as np
import matplotlib.pyplot as plt

from src.core.frequency_domain import propagate_signal
from src.visualization.plotting import plot_lossy_propagation


# Simulation parameters
time_step = 0.1e-9
number_of_samples = 500

time = np.arange(number_of_samples) * time_step

# Generate a Gaussian input pulse
pulse_center = 15e-9
pulse_width = 2e-9

input_signal = np.exp(
    -((time - pulse_center) ** 2) / (2 * pulse_width ** 2)
)

# Transmission line parameters
inductance = 250e-9
capacitance = 100e-12
distance = 1

# Case 1: Lossless line
lossless_output = propagate_signal(
    input_signal,
    time_step,
    resistance=0,
    inductance=inductance,
    conductance=0,
    capacitance=capacitance,
    distance=distance
)

# Case 2: Lossy line
lossy_output = propagate_signal(
    input_signal,
    time_step,
    resistance=10,
    inductance=inductance,
    conductance=1e-6,
    capacitance=capacitance,
    distance=distance
)

# Pad the input for plotting
padded_input = np.pad(
    input_signal,
    (0, len(lossy_output) - len(input_signal))
)

# Calculate time axis
output_time = np.arange(len(lossy_output)) * time_step

# Compare peak amplitudes
input_peak = np.max(np.abs(input_signal))
lossless_peak = np.max(np.abs(lossless_output))
lossy_peak = np.max(np.abs(lossy_output))

print("----- SIGNAL PROPAGATION RESULTS -----")
print(f"Input peak amplitude:    {input_peak:.6f}")
print(f"Lossless output peak:    {lossless_peak:.6f}")
print(f"Lossy output peak:       {lossy_peak:.6f}")

print()
print(f"Input peak time:         {time[np.argmax(input_signal)] * 1e9:.3f} ns")
print(f"Lossless peak time:      {output_time[np.argmax(lossless_output)] * 1e9:.3f} ns")
print(f"Lossy peak time:         {output_time[np.argmax(lossy_output)] * 1e9:.3f} ns")

# Plot input against lossy output
fig, ax = plot_lossy_propagation(
    input_signal,
    lossy_output,
    time_step
)

ax.set_title("Gaussian Pulse — Lossy Transmission Line")
fig.savefig("lossy_propagation.png", dpi=150)

# Plot all three signals
fig2, ax2 = plt.subplots(figsize=(10, 5))

ax2.plot(output_time * 1e9, padded_input, label="Input")
ax2.plot(output_time * 1e9, lossless_output, label="Lossless Output")
ax2.plot(output_time * 1e9, lossy_output, label="Lossy Output")

ax2.set_title("Lossless vs Lossy Transmission Line")
ax2.set_xlabel("Time (ns)")
ax2.set_ylabel("Voltage (V)")
ax2.grid(True, alpha=0.3)
ax2.legend()

fig2.tight_layout()
fig2.savefig("lossless_vs_lossy.png", dpi=150)

plt.show()
