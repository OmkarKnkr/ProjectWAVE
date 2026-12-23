import matplotlib.pyplot as plt
import numpy as np

def plot_voltage_profile(simulation, time_index):

    voltage = simulation.voltage[time_index, :]
    position = simulation.x

    time_ns = simulation.t[time_index] * 1e9

    plt.figure(figsize=(10, 5))

    plt.plot(position, voltage, linewidth=2)

    plt.xlabel("Position along transmission line (m)")
    plt.ylabel("Voltage (V)")

    plt.title(f"Voltage Distribution at t = {time_ns:.1f} ns")

    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_voltage_heatmap(simulation):

    position = simulation.x
    time_ns = simulation.t * 1e9
    voltage = simulation.voltage

    # Symmetric colour limits for positive and negative voltage
    voltage_limit = np.max(np.abs(voltage))

    plt.figure(figsize=(12, 6))

    plt.pcolormesh(
        position,
        time_ns,
        voltage,
        shading="auto",
        cmap="RdBu_r",
        vmin=-voltage_limit,
        vmax=voltage_limit
    )

    plt.colorbar(label="Voltage (V)")

    plt.xlabel("Position along transmission line (m)")
    plt.ylabel("Time (ns)")

    plt.title("Transmission Line Voltage Propagation")

    plt.tight_layout()
    plt.show()
