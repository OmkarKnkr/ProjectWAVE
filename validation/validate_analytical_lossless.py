
import numpy as np
import matplotlib.pyplot as plt

from src.core.frequency_domain import propagate_signal


# Transmission-line parameters
RESISTANCE = 0.0
CONDUCTANCE = 0.0

INDUCTANCE = 250e-9
CAPACITANCE = 100e-12

LINE_LENGTH = 1.0

# Signal parameters
TIME_STEP = 0.05e-9
NUM_SAMPLES = 1000

PULSE_CENTER = 10e-9
PULSE_WIDTH = 1e-9

PADDING_FACTOR = 4


def main():

    # Time axis
    time = np.arange(NUM_SAMPLES) * TIME_STEP

    # Generate Gaussian input pulse
    input_signal = np.exp(
        -((time - PULSE_CENTER) ** 2)
        / (2 * PULSE_WIDTH ** 2)
    )

    # Theoretical propagation velocity
    velocity = 1 / np.sqrt(
        INDUCTANCE * CAPACITANCE
    )

    # Theoretical propagation delay
    theoretical_delay = LINE_LENGTH / velocity

    # Propagate using Project WAVE
    output_signal = propagate_signal(
        signal=input_signal,
        time_step=TIME_STEP,
        resistance=RESISTANCE,
        inductance=INDUCTANCE,
        conductance=CONDUCTANCE,
        capacitance=CAPACITANCE,
        distance=LINE_LENGTH,
        padding_factor=PADDING_FACTOR,
    )

    # Output time axis
    output_time = (
        np.arange(len(output_signal)) * TIME_STEP
    )

    # Independent analytical reference:
    # Gaussian pulse delayed by the theoretical delay
    expected_signal = np.exp(
        -(
            (output_time - theoretical_delay - PULSE_CENTER) ** 2
        ) / (2 * PULSE_WIDTH ** 2)
    )

    # Numerical comparison
    error = output_signal - expected_signal

    max_error = np.max(np.abs(error))

    rms_error = np.sqrt(
        np.mean(error ** 2)
    )

    # Peak measurements
    input_peak_time = time[np.argmax(input_signal)]

    output_peak_time = (
        output_time[np.argmax(output_signal)]
    )

    measured_delay = (
        output_peak_time - input_peak_time
    )

    print("\nLOSSLESS PROPAGATION VALIDATION")
    print("=" * 55)

    print(f"Theoretical velocity : {velocity:.4e} m/s")
    print(
        f"Theoretical delay   : "
        f"{theoretical_delay * 1e9:.6f} ns"
    )

    print(
        f"Measured delay      : "
        f"{measured_delay * 1e9:.6f} ns"
    )

    print(
        f"Delay error         : "
        f"{abs(measured_delay - theoretical_delay) * 1e12:.6f} ps"
    )

    print(f"Maximum error       : {max_error:.8e}")
    print(f"RMS error            : {rms_error:.8e}")

    print("\nPEAK AMPLITUDES")
    print(f"Input peak          : {np.max(input_signal):.8f}")
    print(f"Output peak         : {np.max(output_signal):.8f}")
    print(f"Expected peak       : {np.max(expected_signal):.8f}")

    # Plot input, simulated output and analytical reference
    plt.figure(figsize=(11, 6))

    plt.plot(
        time * 1e9,
        input_signal,
        label="Input signal",
    )

    plt.plot(
        output_time * 1e9,
        output_signal,
        "--",
        label="Project WAVE output",
    )

    plt.plot(
        output_time * 1e9,
        expected_signal,
        ":",
        linewidth=2,
        label="Analytical reference",
    )

    plt.xlabel("Time (ns)")
    plt.ylabel("Amplitude")
    plt.title("Lossless Transmission-Line Validation")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
