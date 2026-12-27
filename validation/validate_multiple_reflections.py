
import numpy as np

from src.core.frequency_domain import simulate_lossy_reflections


# Lossless transmission-line parameters
RESISTANCE = 0.0
CONDUCTANCE = 0.0

INDUCTANCE = 250e-9
CAPACITANCE = 100e-12

LINE_LENGTH = 1.0

LOAD_IMPEDANCE = 100.0
SOURCE_IMPEDANCE = 25.0

# Signal parameters
TIME_STEP = 0.05e-9
NUM_SAMPLES = 1000

PULSE_CENTER = 10e-9
PULSE_WIDTH = 1e-9

MAX_REFLECTIONS = 4
PADDING_FACTOR = 8


def main():

    time = np.arange(NUM_SAMPLES) * TIME_STEP

    input_signal = np.exp(
        -((time - PULSE_CENTER) ** 2)
        / (2 * PULSE_WIDTH ** 2)
    )

    result = simulate_lossy_reflections(
        signal=input_signal,
        time_step=TIME_STEP,
        resistance=RESISTANCE,
        inductance=INDUCTANCE,
        conductance=CONDUCTANCE,
        capacitance=CAPACITANCE,
        line_length=LINE_LENGTH,
        load_impedance=LOAD_IMPEDANCE,
        source_impedance=SOURCE_IMPEDANCE,
        max_reflections=MAX_REFLECTIONS,
        padding_factor=PADDING_FACTOR,
    )

    load_reflections = result["load_reflections"]
    source_reflections = result["source_reflections"]

    velocity = 1 / np.sqrt(INDUCTANCE * CAPACITANCE)
    one_way_delay = LINE_LENGTH / velocity
    round_trip_delay = 2 * one_way_delay

    gamma_load = (
        (LOAD_IMPEDANCE - 50.0)
        / (LOAD_IMPEDANCE + 50.0)
    )

    gamma_source = (
        (SOURCE_IMPEDANCE - 50.0)
        / (SOURCE_IMPEDANCE + 50.0)
    )

    print("\nMULTIPLE REFLECTION VALIDATION")
    print("=" * 60)

    print(f"\nOne-way propagation delay : {one_way_delay * 1e9:.6f} ns")
    print(f"Round-trip delay          : {round_trip_delay * 1e9:.6f} ns")

    print(f"\nTheoretical Gamma_L       : {gamma_load:.6f}")
    print(f"Theoretical Gamma_S       : {gamma_source:.6f}")
    print(f"Round-trip multiplier     : {gamma_load * gamma_source:.6f}")

    print("\nREFLECTION PEAK AMPLITUDES")
    print("-" * 60)

    for i, reflected_signal in enumerate(load_reflections):

        measured_peak = np.max(np.abs(reflected_signal))

        expected_peak = (
            abs(gamma_load)
            * abs(gamma_load * gamma_source) ** i
        )

        print(
            f"Load reflection {i + 1}: "
            f"Measured = {measured_peak:.8f}, "
            f"Expected = {expected_peak:.8f}"
        )

    print("\nSOURCE REFLECTION PEAK AMPLITUDES")
    print("-" * 60)

    for i, reflected_signal in enumerate(source_reflections):

        measured_peak = np.max(np.abs(reflected_signal))

        expected_peak = (
            abs(gamma_load)
            * abs(gamma_load * gamma_source) ** i
            * abs(gamma_source)
        )

        print(
            f"Source reflection {i + 1}: "
            f"Measured = {measured_peak:.8f}, "
            f"Expected = {expected_peak:.8f}"
        )

    print("\nFFT length:", result["fft_length"])


if __name__ == "__main__":
    main()
