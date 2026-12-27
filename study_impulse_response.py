
import numpy as np
import matplotlib.pyplot as plt

from src.core.frequency_domain import (
    calculate_propagation_constant,
    calculate_propagation_transfer_function,
)


# Physical parameters
RESISTANCE = 50

INDUCTANCE = 250e-9
CONDUCTANCE = 1e-6
CAPACITANCE = 100e-12

LINE_LENGTH = 5.0

# FFT configuration
FFT_LENGTH = 524288
TIME_STEP = 0.025e-9

# Resolvable cutoff frequencies
CUTOFF_FREQUENCIES = [
    100e3,
    250e3,
    500e3,
    1e6,
]

TRANSITION_RATIO = 0.25

# Analysis interval
START_TIME_NS = 25
END_TIME_NS = 3000


def smooth_highpass(frequencies, cutoff):

    lower = cutoff * (1 - TRANSITION_RATIO)
    upper = cutoff * (1 + TRANSITION_RATIO)

    mask = np.zeros_like(frequencies)

    mask[frequencies >= upper] = 1.0

    transition = (
        (frequencies > lower)
        & (frequencies < upper)
    )

    x = (
        frequencies[transition] - lower
    ) / (upper - lower)

    mask[transition] = (
        0.5 - 0.5 * np.cos(np.pi * x)
    )

    return mask


def main():

    frequencies = np.fft.rfftfreq(
        FFT_LENGTH,
        d=TIME_STEP,
    )

    gamma, alpha, beta = calculate_propagation_constant(
        frequencies,
        RESISTANCE,
        INDUCTANCE,
        CONDUCTANCE,
        CAPACITANCE,
    )

    transfer_function = calculate_propagation_transfer_function(
        gamma,
        LINE_LENGTH,
    )

    # Original impulse response
    original = np.fft.irfft(
        transfer_function,
        n=FFT_LENGTH,
    ) / TIME_STEP

    # Explicitly remove the DC contribution
    dc_contribution = (
        transfer_function[0].real
        / (FFT_LENGTH * TIME_STEP)
    )

    original_without_dc = original - dc_contribution

    filtered_responses = {}

    print("\nNON-DC LOW-FREQUENCY CONTRIBUTION STUDY")
    print("=" * 75)

    print(f"Resistance: {RESISTANCE} ohm/m")
    print(f"FFT length: {FFT_LENGTH}")
    print(f"Time step: {TIME_STEP * 1e9} ns")
    print(f"Frequency resolution: {frequencies[1]:.4f} Hz")
    print(f"DC contribution: {dc_contribution:.8e}")

    print("\nCutoff frequency-bin information:")

    for cutoff in CUTOFF_FREQUENCIES:

        mask = smooth_highpass(
            frequencies,
            cutoff,
        )

        filtered_spectrum = (
            transfer_function * mask
        )

        filtered = np.fft.irfft(
            filtered_spectrum,
            n=FFT_LENGTH,
        ) / TIME_STEP

        # Remove DC from the filtered response as well
        filtered_without_dc = (
            filtered - dc_contribution * mask[0]
        )

        filtered_responses[cutoff] = filtered_without_dc

        removed_bins = np.flatnonzero(mask < 1)

        print(f"\nCutoff: {cutoff:.0f} Hz")
        print(f"Bins affected: {removed_bins}")
        print(f"Mask at first nonzero bin: {mask[1]:.6f}")
        print(f"Mask at second nonzero bin: {mask[2]:.6f}")

    # Analysis interval
    start_index = int(
        round(START_TIME_NS / (TIME_STEP * 1e9))
    )

    end_index = int(
        round(END_TIME_NS / (TIME_STEP * 1e9))
    ) + 1

    time_ns = (
        np.arange(start_index, end_index)
        * TIME_STEP * 1e9
    )

    original_section = original_without_dc[
        start_index:end_index
    ]

    print("\nCOMPARISON AGAINST ORIGINAL WITHOUT DC")
    print("=" * 75)

    print(
        f"{'Cutoff':<15}"
        f"{'Mean abs diff':<22}"
        f"{'Max abs diff':<22}"
        f"{'Difference RMS':<22}"
    )

    for cutoff, filtered in filtered_responses.items():

        section = filtered[start_index:end_index]

        difference = original_section - section

        print(
            f"{cutoff:<15.1e}"
            f"{np.mean(np.abs(difference)):<22.8e}"
            f"{np.max(np.abs(difference)):<22.8e}"
            f"{np.sqrt(np.mean(difference**2)):<22.8e}"
        )

    # Plot signed responses
    plt.figure(figsize=(12, 6))

    plt.plot(
        time_ns,
        original_section,
        label="Original without DC",
        linewidth=2,
    )

    for cutoff, filtered in filtered_responses.items():

        plt.plot(
            time_ns,
            filtered[start_index:end_index],
            label=f"Cutoff = {cutoff:.0f} Hz",
        )

    plt.xlabel("Time (ns)")
    plt.ylabel("Signed impulse response")
    plt.title("Non-DC Low-Frequency Contribution")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Plot absolute differences
    plt.figure(figsize=(12, 6))

    for cutoff, filtered in filtered_responses.items():

        difference = (
            original_section
            - filtered[start_index:end_index]
        )

        plt.plot(
            time_ns,
            np.abs(difference),
            label=f"Cutoff = {cutoff:.0f} Hz",
        )

    plt.xlabel("Time (ns)")
    plt.ylabel("Absolute difference")
    plt.title("Contribution Removed by Each Cutoff")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    # Time-region comparison
    print("\nTIME-REGION COMPARISON")
    print("=" * 85)

    regions = {
        "Main impulse (25-100 ns)": (25, 100),
        "Early tail (100-500 ns)": (100, 500),
        "Late tail (500-3000 ns)": (500, 3000),
    }

    for name, (start_ns, end_ns) in regions.items():

        i1 = int(round(start_ns / (TIME_STEP * 1e9)))
        i2 = int(round(end_ns / (TIME_STEP * 1e9)))

        reference = original_without_dc[i1:i2]

        print(f"\n{name}")

        for cutoff, filtered in filtered_responses.items():

            difference = reference - filtered[i1:i2]

            rms = np.sqrt(np.mean(difference**2))

            print(
                f"  {cutoff / 1e3:7.0f} kHz: "
                f"RMS difference = {rms:.8e}"
            )

    plt.show()


if __name__ == "__main__":
    main()
