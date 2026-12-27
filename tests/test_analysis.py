import math
import pytest
import numpy as np

from src.core.analysis import (
    calculate_vswr,
    calculate_return_loss,
    calculate_reflected_voltage,
    calculate_load_voltage
)
from src.core.analysis import estimate_signal_duration
# VSWR tests

def test_vswr_matched_line():
    assert calculate_vswr(0) == pytest.approx(1)


def test_vswr_partial_reflection():
    assert calculate_vswr(1 / 3) == pytest.approx(2)


def test_vswr_total_reflection():
    assert calculate_vswr(1) == math.inf


def test_vswr_negative_reflection():
    assert calculate_vswr(-0.5) == pytest.approx(3)


# Return loss tests

def test_return_loss_matched_line():
    assert calculate_return_loss(0) == math.inf


def test_return_loss_partial_reflection():
    assert calculate_return_loss(0.1) == pytest.approx(20)


def test_return_loss_total_reflection():
    assert calculate_return_loss(1) == pytest.approx(0)


# Reflected voltage tests

def test_reflected_voltage_positive():
    assert calculate_reflected_voltage(2, 0.5) == pytest.approx(1)


def test_reflected_voltage_negative():
    assert calculate_reflected_voltage(2, -0.5) == pytest.approx(-1)


# Load voltage tests

def test_load_voltage_matched():
    assert calculate_load_voltage(2, 0) == pytest.approx(2)


def test_load_voltage_open_circuit():
    assert calculate_load_voltage(2, 1) == pytest.approx(4)


def test_load_voltage_short_circuit():
    assert calculate_load_voltage(2, -1) == pytest.approx(0)


# Invalid input tests

def test_vswr_invalid_reflection():
    with pytest.raises(ValueError):
        calculate_vswr(1.5)


def test_return_loss_invalid_reflection():
    with pytest.raises(ValueError):
        calculate_return_loss(1.5)


def test_reflected_voltage_invalid_reflection():
    with pytest.raises(ValueError):
        calculate_reflected_voltage(2, 1.5)


def test_load_voltage_invalid_reflection():
    with pytest.raises(ValueError):
        calculate_load_voltage(2, 1.5)


def test_reflected_voltage_non_finite_input():
    with pytest.raises(ValueError):
        calculate_reflected_voltage(math.inf, 0.5)


def test_load_voltage_non_finite_input():
    with pytest.raises(ValueError):
        calculate_load_voltage(2, math.nan)


def test_estimate_signal_duration():
    from src.core.analysis import estimate_signal_duration

    signal = np.array([0, 0, 1, 2, 3, 2, 1, 0, 0])
    duration = estimate_signal_duration(signal, 1e-9)

    assert duration == 4e-9


def test_estimate_signal_duration_with_threshold():
    from src.core.analysis import estimate_signal_duration

    signal = np.array([0, 0.001, 0.1, 1.0, 0.1, 0.001, 0])
    duration = estimate_signal_duration(
        signal, 1e-9, tolerance=1e-2
    )

    assert duration == 2e-9


def test_estimate_signal_duration_zero_signal():
    from src.core.analysis import estimate_signal_duration

    signal = np.zeros(100)

    assert estimate_signal_duration(signal, 1e-9) == 0.0


def test_estimate_signal_duration_invalid_input():
    from src.core.analysis import estimate_signal_duration

    with pytest.raises(ValueError):
        estimate_signal_duration([], 1e-9)

    with pytest.raises(ValueError):
        estimate_signal_duration([1, 2, 3], 0)

    with pytest.raises(ValueError):
        estimate_signal_duration([1, 2, 3], 1e-9, tolerance=1.0)


def test_estimate_gaussian_signal_duration():
    from src.core.analysis import estimate_signal_duration

    dt = 0.1e-9
    time = np.arange(1000) * dt

    widths = [1e-9, 2e-9, 5e-9]

    durations = []

    for width in widths:
        signal = np.exp(
            -0.5 * ((time - 50e-9) / width) ** 2
        )

        duration = estimate_signal_duration(
            signal, dt, tolerance=1e-4
        )

        durations.append(duration)

    assert durations[0] < durations[1] < durations[2]


def test_estimate_gaussian_duration_sampling_intervals():
    from src.core.analysis import estimate_signal_duration

    widths = [2e-9]
    sampling_intervals = [0.1e-9, 0.05e-9, 0.025e-9]

    durations = []

    for dt in sampling_intervals:
        time = np.arange(4000) * dt

        signal = np.exp(
            -0.5 * ((time - 50e-9) / widths[0]) ** 2
        )

        duration = estimate_signal_duration(
            signal, dt, tolerance=1e-4
        )

        durations.append(duration)

    assert max(durations) - min(durations) <= 0.2e-9


def test_estimate_delayed_gaussian_signal_duration():
    from src.core.analysis import estimate_signal_duration

    dt = 0.1e-9
    time = np.arange(2000) * dt

    signal = np.exp(
        -0.5 * ((time - 100e-9) / 2e-9) ** 2
    )

    duration = estimate_signal_duration(
        signal, dt, tolerance=1e-4
    )

    expected_duration = 17.0e-9

    assert abs(duration - expected_duration) <= 0.2e-9


def test_estimate_gaussian_duration_amplitude_scaling():
    from src.core.analysis import estimate_signal_duration

    dt = 0.1e-9
    time = np.arange(1000) * dt

    signal = np.exp(
        -0.5 * ((time - 50e-9) / 2e-9) ** 2
    )

    original_duration = estimate_signal_duration(
        signal, dt
    )

    scaled_duration = estimate_signal_duration(
        5.0 * signal, dt
    )

    assert original_duration == scaled_duration


def test_signal_duration_dc_offset_diagnostic():
    time_step = 0.1e-9
    time = np.arange(500) * time_step

    gaussian = np.exp(
        -0.5 * ((time - 15e-9) / 2e-9) ** 2
    )

    test_signals = [
        ("Original Gaussian", gaussian),
        ("Gaussian + 0.001 DC", gaussian + 0.001),
        ("Gaussian + 0.01 DC", gaussian + 0.01),
        ("Gaussian + 0.1 DC", gaussian + 0.1),
        ("Constant DC", np.full_like(gaussian, 0.1))
    ]

    tolerance = 1e-4

    print("\nDC offset duration diagnostic")

    for name, signal in test_signals:
        duration = estimate_signal_duration(
            signal=signal,
            time_step=time_step,
            tolerance=tolerance
        )

        print(
            f"\n{name}"
            f"\nPeak amplitude: {np.max(np.abs(signal)):.6f}"
            f"\nEstimated duration: {duration * 1e9:.2f} ns"
        )


def test_signal_duration_varying_baseline_diagnostic():
    time_step = 0.1e-9
    time = np.arange(500) * time_step

    gaussian = np.exp(
        -0.5 * ((time - 15e-9) / 2e-9) ** 2
    )

    constant_baseline = 0.1 * np.ones_like(time)

    varying_baseline = (
        0.1 + 0.05 * (time / time[-1])
    )

    test_signals = [
        ("No baseline", gaussian),
        ("Constant baseline", gaussian + constant_baseline),
        ("Slowly varying baseline", gaussian + varying_baseline),
        ("Slowly varying baseline only", varying_baseline)
    ]

    tolerance = 1e-4

    print("\nVarying baseline diagnostic")

    for name, signal in test_signals:
        duration = estimate_signal_duration(
            signal=signal,
            time_step=time_step,
            tolerance=tolerance
        )

        print(
            f"\n{name}"
            f"\nPeak amplitude: {np.max(np.abs(signal)):.6f}"
            f"\nEstimated duration: {duration * 1e9:.2f} ns"
        )


def test_signal_duration_with_constant_baseline():
    time_step = 0.1e-9
    time = np.arange(500) * time_step

    gaussian = np.exp(
        -0.5 * ((time - 15e-9) / 2e-9) ** 2
    )

    baseline = 0.1
    offset_signal = gaussian + baseline

    original_duration = estimate_signal_duration(
        gaussian, time_step
    )

    corrected_duration = estimate_signal_duration(
        offset_signal,
        time_step,
        baseline=baseline
    )

    assert np.isclose(
        corrected_duration,
        original_duration
    )


def test_signal_duration_with_varying_baseline():
    time_step = 0.1e-9
    time = np.arange(500) * time_step

    gaussian = np.exp(
        -0.5 * ((time - 15e-9) / 2e-9) ** 2
    )

    baseline = 0.1 + 0.05 * (time / time[-1])

    offset_signal = gaussian + baseline

    original_duration = estimate_signal_duration(
        gaussian, time_step
    )

    corrected_duration = estimate_signal_duration(
        offset_signal,
        time_step,
        baseline=baseline
    )

    assert np.isclose(
        corrected_duration,
        original_duration
    )


def test_signal_duration_with_zero_baseline():
    time_step = 0.1e-9
    time = np.arange(500) * time_step

    gaussian = np.exp(
        -0.5 * ((time - 15e-9) / 2e-9) ** 2
    )

    original_duration = estimate_signal_duration(
        gaussian, time_step
    )

    corrected_duration = estimate_signal_duration(
        gaussian,
        time_step,
        baseline=0.0
    )

    assert np.isclose(
        corrected_duration,
        original_duration
    )


def test_signal_duration_rejects_mismatched_baseline_shape():
    signal = np.ones(100)
    baseline = np.ones(50)

    with pytest.raises(ValueError, match="match signal shape"):
        estimate_signal_duration(
            signal,
            time_step=0.1,
            baseline=baseline
        )


def test_signal_duration_rejects_2d_baseline():
    signal = np.ones(100)
    baseline = np.ones((10, 10))

    with pytest.raises(ValueError, match="scalar or 1D"):
        estimate_signal_duration(
            signal,
            time_step=0.1,
            baseline=baseline
        )


def test_signal_duration_rejects_non_finite_baseline():
    signal = np.ones(100)

    invalid_baselines = [
        np.nan,
        np.inf,
        -np.inf,
        np.array([0.1, 0.2, np.nan] + [0.1] * 97)
    ]

    for baseline in invalid_baselines:
        with pytest.raises(ValueError, match="finite real"):
            estimate_signal_duration(
                signal,
                time_step=0.1,
                baseline=baseline
            )


def test_signal_duration_rejects_complex_baseline():
    signal = np.ones(100)
    baseline = 0.1 + 0.2j

    with pytest.raises(ValueError, match="finite real"):
        estimate_signal_duration(
            signal,
            time_step=0.1,
            baseline=baseline
        )
