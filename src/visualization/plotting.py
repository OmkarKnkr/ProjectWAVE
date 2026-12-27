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

    # Find absolute peak amplitudes and their locations.
    input_peak_index = np.argmax(np.abs(input_signal))
    output_peak_index = np.argmax(np.abs(output_signal))

    input_peak = np.abs(input_signal[input_peak_index])
    output_peak = np.abs(output_signal[output_peak_index])

    input_peak_time = input_peak_index * time_step * 1e9
    output_peak_time = output_peak_index * time_step * 1e9

    # Calculate peak attenuation.
    if input_peak > 0:
        attenuation_db = 20 * np.log10(
            input_peak / max(output_peak, np.finfo(float).tiny)
        )
        attenuation_label = f"{attenuation_db:.2f} dB"
    else:
        attenuation_label = "N/A"

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        time,
        padded_input,
        label=f"Input Signal (Peak: {input_peak:.3f} V)",
        linewidth=2
    )

    ax.plot(
        time,
        output_signal,
        label=f"Output Signal (Peak: {output_peak:.3f} V)",
        linewidth=2
    )

    # Mark the input and output peaks.
    ax.scatter(
        input_peak_time,
        input_signal[input_peak_index],
        marker="o",
        zorder=3
    )

    ax.scatter(
        output_peak_time,
        output_signal[output_peak_index],
        marker="o",
        zorder=3
    )

    ax.set_title(
        f"Lossy Transmission Line — Signal Propagation\n"
        f"Peak Attenuation: {attenuation_label}"
    )

    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Voltage (V)")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return fig, ax


def plot_frequency_domain_response(
    time_step,
    time_steps,
    resistance,
    inductance,
    conductance,
    capacitance,
    distance
):

    from src.core.frequency_domain import (
        calculate_propagation_constant,
        calculate_characteristic_impedance,
        calculate_propagation_transfer_function
    )

    if not isinstance(time_steps, (int, np.integer)) or isinstance(time_steps, (bool, np.bool_)) or time_steps < 2:
        raise ValueError("Time steps must be an integer of at least 2.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be positive and finite.")

    if not np.isfinite(distance) or distance < 0:
        raise ValueError("Distance must be non-negative and finite.")

    # Generate non-negative frequency bins.
    frequencies = np.fft.rfftfreq(
        time_steps,
        d=time_step
    )

    # Calculate propagation constant.
    gamma, alpha, beta = calculate_propagation_constant(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    # Calculate characteristic impedance.
    characteristic_impedance = calculate_characteristic_impedance(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    # Calculate propagation transfer function.
    transfer_function = calculate_propagation_transfer_function(
        gamma,
        distance
    )

    # Exclude DC for logarithmic frequency plotting.
    positive_frequency = frequencies > 0

    frequency_mhz = frequencies[positive_frequency] / 1e6

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9)
    )

    # Attenuation constant.
    axes[0, 0].semilogx(
        frequency_mhz,
        alpha[positive_frequency]
    )

    axes[0, 0].set_title("Attenuation Constant")
    axes[0, 0].set_xlabel("Frequency (MHz)")
    axes[0, 0].set_ylabel("Attenuation (Np/m)")
    axes[0, 0].grid(True, which="both", alpha=0.3)

    # Phase constant.
    axes[0, 1].semilogx(
        frequency_mhz,
        beta[positive_frequency]
    )

    axes[0, 1].set_title("Phase Constant")
    axes[0, 1].set_xlabel("Frequency (MHz)")
    axes[0, 1].set_ylabel("Phase Constant (rad/m)")
    axes[0, 1].grid(True, which="both", alpha=0.3)

    # Characteristic impedance magnitude.
    axes[1, 0].semilogx(
        frequency_mhz,
        np.abs(characteristic_impedance[positive_frequency])
    )

    axes[1, 0].set_title("Characteristic Impedance")
    axes[1, 0].set_xlabel("Frequency (MHz)")
    axes[1, 0].set_ylabel("Impedance Magnitude (Ohms)")
    axes[1, 0].grid(True, which="both", alpha=0.3)

    # Transfer function magnitude.
    axes[1, 1].semilogx(
        frequency_mhz,
        np.abs(transfer_function[positive_frequency])
    )

    axes[1, 1].set_title("Transfer Function Magnitude")
    axes[1, 1].set_xlabel("Frequency (MHz)")
    axes[1, 1].set_ylabel("|H(f)|")
    axes[1, 1].grid(True, which="both", alpha=0.3)

    fig.suptitle(
        f"Frequency-Domain Transmission Line Response ({distance:g} m)",
        fontsize=14
    )

    fig.tight_layout()

    return fig, axes


def plot_impulse_response(
    transfer_function,
    time_step,
    tolerance=1e-4
):
    """
    Plot the impulse response reconstructed from a transfer function.

    Parameters
    ----------
    transfer_function : array-like
        One-sided real FFT transfer function.
    time_step : float
        Sampling interval in seconds.
    tolerance : float
        Relative amplitude threshold, between 0 and 1.

    Returns
    -------
    fig, ax
        Matplotlib figure and axis.
    """

    from src.core.frequency_domain import (
        estimate_impulse_response_duration_amplitude
    )

    transfer_function = np.asarray(transfer_function)

    # Recover the impulse response.
    impulse_response = np.fft.irfft(transfer_function)

    magnitude = np.abs(impulse_response)

    peak_amplitude = np.max(magnitude)

    # Estimate the significant response duration.
    duration = estimate_impulse_response_duration_amplitude(
        transfer_function,
        time_step,
        tolerance
    )

    # Generate time axis in nanoseconds.
    time_ns = np.arange(len(impulse_response)) * time_step * 1e9

    threshold = peak_amplitude * tolerance

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(
        time_ns,
        magnitude,
        linewidth=1.5,
        label="Impulse Response"
    )

    ax.axhline(
        threshold,
        linestyle="--",
        label=f"Threshold ({tolerance:g})"
    )

    if peak_amplitude > 0:

        significant_indices = np.where(
            magnitude > threshold
        )[0]

        first_index = significant_indices[0]
        last_index = significant_indices[-1]

        ax.axvline(
            time_ns[first_index],
            linestyle=":",
            label="Response Start"
        )

        ax.axvline(
            time_ns[last_index],
            linestyle=":",
            label="Response End"
        )

    ax.set_title(
        f"Impulse Response\n"
        f"Peak: {peak_amplitude:.4g} | "
        f"Estimated Duration: {duration * 1e9:.3f} ns"
    )

    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Amplitude")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return fig, ax
