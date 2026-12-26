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


def plot_lossy_propagation(
    input_signal,
    output_signal,
    time_step
):

    import numpy as np
    import matplotlib.pyplot as plt

    input_signal = np.asarray(input_signal)
    output_signal = np.asarray(output_signal)

    if input_signal.ndim != 1 or output_signal.ndim != 1:
        raise ValueError("Signals must be one-dimensional.")

    if len(input_signal) == 0 or len(output_signal) == 0:
        raise ValueError("Signals cannot be empty.")

    if len(output_signal) < len(input_signal):
        raise ValueError("Output signal must be at least as long as input signal.")

    if not np.all(np.isfinite(input_signal)) or not np.all(np.isfinite(output_signal)):
        raise ValueError("Signal values must be finite.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be positive and finite.")

    # Pad the input signal to match the output length.
    padded_input = np.pad(
        input_signal,
        (0, len(output_signal) - len(input_signal))
    )

    # Convert the time axis to nanoseconds.
    time = np.arange(len(output_signal)) * time_step * 1e9

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        time,
        padded_input,
        label="Input Signal",
        linewidth=2
    )

    ax.plot(
        time,
        output_signal,
        label="Propagated Output",
        linewidth=2
    )

    ax.set_title("Lossy Transmission Line — Signal Propagation")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Voltage (V)")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return fig, ax

