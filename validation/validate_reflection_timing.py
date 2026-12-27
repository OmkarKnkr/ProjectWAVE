
import numpy as np

from src.core.frequency_domain import simulate_lossy_reflections


RESISTANCE = 0.0
CONDUCTANCE = 0.0

INDUCTANCE = 250e-9
CAPACITANCE = 100e-12

LINE_LENGTH = 1.0

LOAD_IMPEDANCE = 100.0
SOURCE_IMPEDANCE = 25.0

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

    print("\nREFLECTION TIMING AND POLARITY VALIDATION")
    print("=" * 65)

    all_passed = True

    for i in range(MAX_REFLECTIONS):

        # Load reflection
        load_signal = load_reflections[i]

        load_index = np.argmax(np.abs(load_signal))
        load_peak = load_signal[load_index]
        load_time = load_index * TIME_STEP

        expected_load_time = (
            PULSE_CENTER
            + (2 * i + 1) * one_way_delay
        )

        expected_load_peak = (
            (1 / 3) * (-1 / 9) ** i
        )

        load_passed = (
            np.isclose(load_time, expected_load_time, atol=TIME_STEP)
            and np.isclose(load_peak, expected_load_peak, atol=1e-10)
        )

        print(f"\nLoad reflection {i + 1}")
        print(f"Measured time   : {load_time * 1e9:.4f} ns")
        print(f"Expected time   : {expected_load_time * 1e9:.4f} ns")
        print(f"Measured peak   : {load_peak:.8f}")
        print(f"Expected peak   : {expected_load_peak:.8f}")
        print(f"Result          : {'PASSED' if load_passed else 'FAILED'}")

        all_passed &= load_passed

        # Source reflection
        source_signal = source_reflections[i]

        source_index = np.argmax(np.abs(source_signal))
        source_peak = source_signal[source_index]
        source_time = source_index * TIME_STEP

        expected_source_time = (
            PULSE_CENTER
            + (2 * i + 2) * one_way_delay
        )

        expected_source_peak = (
            (-1 / 9) ** (i + 1)
        )

        source_passed = (
            np.isclose(source_time, expected_source_time, atol=TIME_STEP)
            and np.isclose(source_peak, expected_source_peak, atol=1e-10)
        )

        print(f"\nSource reflection {i + 1}")
        print(f"Measured time   : {source_time * 1e9:.4f} ns")
        print(f"Expected time   : {expected_source_time * 1e9:.4f} ns")
        print(f"Measured peak   : {source_peak:.8f}")
        print(f"Expected peak   : {expected_source_peak:.8f}")
        print(f"Result          : {'PASSED' if source_passed else 'FAILED'}")

        all_passed &= source_passed

    print("\n" + "=" * 65)
    print("OVERALL RESULT:", "PASSED" if all_passed else "FAILED")


if __name__ == "__main__":
    main()
