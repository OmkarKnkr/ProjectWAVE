
import numpy as np
import matplotlib.pyplot as plt

from src.core.frequency_domain import propagate_signal


# Transmission-line parameters
RESISTANCE = 10.0
CONDUCTANCE = 1e-6

INDUCTANCE = 250e-9
CAPACITANCE = 100e-12

LINE_LENGTH = 1.0

# Signal parameters
TIME_STEP = 0.05e-9
NUM_SAMPLES = 1000

PULSE_CENTER = 10e-9
PULSE_WIDTH = 1e-9

PADDING_FACTOR = 4


def calculate_analytical_reference(signal):

    # Independently construct the frequency-domain reference
    fft_length = len(signal) * PADDING_FACTOR

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=TIME_STEP,
    )

    omega = 2 * np.pi * frequencies

    # RLGC propagation constant
    gamma = np.sqrt(
        (RESISTANCE + 1j * omega * INDUCTANCE)
        * (CONDUCTANCE + 1j * omega * CAPACITANCE)
    )

    # Select the physically appropriate square-root branch
    gamma = np.where(
        np.real(gamma) < 0,
        -gamma,
        gamma,
    )

    # Transmission-line transfer function
    transfer_function = np.exp(
        -gamma * LINE_LENGTH
    )

    # Apply transfer function to input spectrum
    padded_signal = np.zeros(fft_length)
    padded_signal[:len(signal)] = signal

    input_spectrum = np.fft.rfft(padded_signal)

    output_spectrum = (
        input_spectrum * transfer_function
    )

    reference_output = np.fft.irfft(
        output_spectrum,
        n=fft_length,
    )

    return reference_output, frequencies, transfer_function


def main():

    # Generate input Gaussian pulse
    time = np.arange(NUM_SAMPLES) * TIME_STEP

    input_signal = np.exp(
        -((time - PULSE_CENTER) ** 2)
        / (2 * PULSE_WIDTH ** 2)
    )

    # Project WAVE simulation
    simulated_output = propagate_signal(
        signal=input_signal,
        time_step=TIME_STEP,
        resistance=RESISTANCE,
        inductance=INDUCTANCE,
        conductance=CONDUCTANCE,
        capacitance=CAPACITANCE,
        distance=LINE_LENGTH,
        padding_factor=PADDING_FACTOR,
    )

    # Independent analytical reference
    reference_output, frequencies, transfer_function = (
        calculate_analytical_reference(input_signal)
    )

    output_time = (
        np.arange(len(simulated_output)) * TIME_STEP
    )

    # Numerical comparison
    error = simulated_output - reference_output

    max_error = np.max(np.abs(error))

    rms_error = np.sqrt(
        np.mean(error ** 2)
    )

    # Peak measurements
    input_peak = np.max(input_signal)

    simulated_peak = np.max(simulated_output)
    reference_peak = np.max(reference_output)

    simulated_peak_time = output_time[
        np.argmax(simulated_output)
    ]

    reference_peak_time = output_time[
        np.argmax(reference_output)
    ]

    input_peak_time = time[
        np.argmax(input_signal)
    ]

    simulated_delay = (
        simulated_peak_time - input_peak_time
    )

    # Peak attenuation
    attenuation_db = 20 * np.log10(
        simulated_peak / input_peak
    )

    # Transfer-function measurements at the pulse's
    # approximate centre frequency
    centre_frequency = 1 / (2 * np.pi * PULSE_WIDTH)

    centre_index = np.argmin(
        np.abs(frequencies - centre_frequency)
    )

    centre_transfer = transfer_function[centre_index]

    print("\nLOSSY PROPAGATION VALIDATION")
    print("=" * 60)

    print("\nTRANSMISSION-LINE PARAMETERS")
    print(f"Resistance          : {RESISTANCE} ohm/m")
    print(f"Conductance         : {CONDUCTANCE} S/m")
    print(f"Inductance          : {INDUCTANCE:.4e} H/m")
    print(f"Capacitance         : {CAPACITANCE:.4e} F/m")
    print(f"Line length         : {LINE_LENGTH} m")

    print("\nFREQUENCY-DOMAIN REFERENCE")
    print(f"Pulse centre frequency : {centre_frequency / 1e6:.6f} MHz")
    print(f"|H(f)|                 : {abs(centre_transfer):.8f}")
    print(f"Phase of H(f)          : {np.angle(centre_transfer, deg=True):.6f} degrees")

    print("\nWAVEFORM COMPARISON")
    print(f"Maximum absolute error : {max_error:.8e}")
    print(f"RMS error              : {rms_error:.8e}")

    print("\nPEAK MEASUREMENTS")
    print(f"Input peak             : {input_peak:.8f}")
    print(f"Simulated output peak  : {simulated_peak:.8f}")
    print(f"Reference output peak  : {reference_peak:.8f}")

    print(f"Simulated peak time    : {simulated_peak_time * 1e9:.6f} ns")
    print(f"Reference peak time    : {reference_peak_time * 1e9:.6f} ns")

    print(f"Measured peak delay    : {simulated_delay * 1e9:.6f} ns")
    print(f"Peak attenuation      : {attenuation_db:.6f} dB")

    # Plot waveform comparison
    plt.figure(figsize=(11, 6))

    plt.plot(
        time * 1e9,
        input_signal,
        label="Input signal",
    )

    plt.plot(
        output_time * 1e9,
        simulated_output,
        "--",
        label="Project WAVE output",
    )

    plt.plot(
        output_time * 1e9,
        reference_output,
        ":",
        linewidth=2,
        label="Analytical reference",
    )

    plt.xlabel("Time (ns)")
    plt.ylabel("Amplitude")
    plt.title("Lossy Transmission-Line Propagation Validation")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
