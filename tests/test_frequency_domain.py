import numpy as np
import pytest

from src.core.frequency_domain import generate_frequency_bins
from src.core.frequency_domain import calculate_characteristic_impedance
from src.core.frequency_domain import calculate_propagation_transfer_function
from src.core.frequency_domain import propagate_signal
from src.core.frequency_domain import calculate_propagation_constant
from src.core.frequency_domain import calculate_load_reflection
from src.core.frequency_domain import analyze_signal_propagation
from src.core.frequency_domain import (
    calculate_characteristic_impedance,
    calculate_load_reflection,
    calculate_source_reflection,
    reflect_signal
)

def test_generate_frequency_bins():

    frequencies = generate_frequency_bins(
        time_steps=8,
        time_step=1e-9
    )

    expected = np.fft.fftfreq(8, d=1e-9)

    assert np.allclose(frequencies, expected)


def test_frequency_bins_start_at_zero():

    frequencies = generate_frequency_bins(8, 1e-9)

    assert frequencies[0] == 0


def test_frequency_bins_contain_positive_and_negative_values():

    frequencies = generate_frequency_bins(8, 1e-9)

    assert np.any(frequencies > 0)
    assert np.any(frequencies < 0)


@pytest.mark.parametrize("time_steps", [0, 1, -1])
def test_invalid_time_steps(time_steps):

    with pytest.raises(ValueError):
        generate_frequency_bins(time_steps, 1e-9)


@pytest.mark.parametrize("time_step", [0, -1, np.inf, np.nan])
def test_invalid_time_step(time_step):

    with pytest.raises(ValueError):
        generate_frequency_bins(8, time_step)


from src.core.frequency_domain import calculate_propagation_constant


def test_propagation_constant_components():

    frequencies = np.array([1e6, 10e6, 100e6])

    gamma, alpha, beta = calculate_propagation_constant(
        frequencies,
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12
    )

    assert np.all(np.isfinite(gamma))
    assert np.all(alpha >= 0)
    assert np.all(beta >= 0)

    assert np.allclose(alpha, gamma.real)
    assert np.allclose(beta, gamma.imag)


def test_lossless_propagation_constant():

    frequencies = np.array([1e6, 10e6, 100e6])

    gamma, alpha, beta = calculate_propagation_constant(
        frequencies,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12
    )

    expected_beta = (
        2 * np.pi * frequencies
        * np.sqrt(250e-9 * 100e-12)
    )

    assert np.allclose(alpha, 0)
    assert np.allclose(beta, expected_beta)


def test_zero_frequency_propagation_constant():

    gamma, alpha, beta = calculate_propagation_constant(
        np.array([0]),
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12
    )

    assert gamma[0] == pytest.approx(np.sqrt(10 * 1e-6))
    assert alpha[0] == pytest.approx(np.sqrt(10 * 1e-6))
    assert beta[0] == pytest.approx(0)


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("resistance", -1),
        ("conductance", -1),
        ("inductance", 0),
        ("capacitance", 0),
        ("resistance", np.inf),
        ("conductance", np.nan)
    ]
)
def test_invalid_line_parameters(parameter, value):

    parameters = {
        "resistance": 10,
        "inductance": 250e-9,
        "conductance": 1e-6,
        "capacitance": 100e-12
    }

    parameters[parameter] = value

    with pytest.raises(ValueError):
        calculate_propagation_constant(
            np.array([1e6]),
            **parameters
        )


@pytest.mark.parametrize(
    "frequencies",
    [
        np.array([np.inf]),
        np.array([np.nan]),
        np.array([1e6 + 1j])
    ]
)
def test_invalid_frequencies(frequencies):

    with pytest.raises(ValueError):
        calculate_propagation_constant(
            frequencies,
            10,
            250e-9,
            1e-6,
            100e-12
        )


def test_characteristic_impedance_is_finite_for_nonzero_frequencies():

    frequencies = np.array([1e6, 10e6, 100e6])

    impedance = calculate_characteristic_impedance(
        frequencies,
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12
    )

    assert np.all(np.isfinite(impedance))


def test_lossless_characteristic_impedance():

    frequencies = np.array([1e6, 10e6, 100e6])

    inductance = 250e-9
    capacitance = 100e-12

    impedance = calculate_characteristic_impedance(
        frequencies,
        resistance=0,
        inductance=inductance,
        conductance=0,
        capacitance=capacitance
    )

    expected = np.sqrt(inductance / capacitance)

    np.testing.assert_allclose(
        impedance,
        expected
    )


def test_characteristic_impedance_at_dc_with_conductance():

    impedance = calculate_characteristic_impedance(
        np.array([0.0]),
        resistance=10,
        inductance=250e-9,
        conductance=1e-3,
        capacitance=100e-12
    )

    np.testing.assert_allclose(
        impedance[0],
        np.sqrt(10 / 1e-3)
    )


def test_lossless_characteristic_impedance_at_dc():

    impedance = calculate_characteristic_impedance(
        np.array([0.0]),
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12
    )

    np.testing.assert_allclose(
        impedance[0],
        np.sqrt(250e-9 / 100e-12)
    )


def test_characteristic_impedance_at_dc_is_unbounded_when_g_is_zero():

    impedance = calculate_characteristic_impedance(
        np.array([0.0]),
        resistance=10,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12
    )

    assert np.isinf(impedance[0].real)


def test_characteristic_impedance_has_conjugate_symmetry():

    frequencies = np.array([-10e6, 10e6])

    impedance = calculate_characteristic_impedance(
        frequencies,
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12
    )

    np.testing.assert_allclose(
        impedance[0],
        np.conjugate(impedance[1])
    )


def test_propagation_transfer_function():

    propagation_constant = np.array([
        0.1 + 1j,
        0.2 + 2j,
        0.3 + 3j
    ])

    distance = 2

    transfer_function = calculate_propagation_transfer_function(
        propagation_constant,
        distance
    )

    expected = np.exp(-propagation_constant * distance)

    np.testing.assert_allclose(
        transfer_function,
        expected
    )


def test_transfer_function_has_attenuation():

    propagation_constant = np.array([0.5 + 1j])

    transfer_function = calculate_propagation_transfer_function(
        propagation_constant,
        distance=2
    )

    assert np.isclose(
        abs(transfer_function[0]),
        np.exp(-1)
    )


def test_transfer_function_has_phase_shift():

    propagation_constant = np.array([0.1 + 2j])

    transfer_function = calculate_propagation_transfer_function(
        propagation_constant,
        distance=3
    )

    expected_phase = np.angle(np.exp(-6j))

    assert np.isclose(
        np.angle(transfer_function[0]),
        expected_phase
    )


def test_zero_distance_transfer_function():

    propagation_constant = np.array([
        0.1 + 1j,
        0.2 + 2j
    ])

    transfer_function = calculate_propagation_transfer_function(
        propagation_constant,
        distance=0
    )

    np.testing.assert_allclose(
        transfer_function,
        np.ones(2, dtype=complex)
    )


def test_transfer_function_rejects_negative_distance():

    with np.testing.assert_raises(ValueError):
        calculate_propagation_transfer_function(
            np.array([0.1 + 1j]),
            distance=-1
        )


def test_transfer_function_rejects_non_finite_distance():

    for distance in [np.inf, np.nan]:

        with np.testing.assert_raises(ValueError):
            calculate_propagation_transfer_function(
                np.array([0.1 + 1j]),
                distance=distance
            )


def test_transfer_function_rejects_non_finite_propagation_constant():

    with np.testing.assert_raises(ValueError):
        calculate_propagation_transfer_function(
            np.array([0.1 + np.inf * 1j]),
            distance=1
        )


def test_propagate_signal_returns_padded_output():

    signal = np.zeros(100)
    signal[20] = 1.0

    output = propagate_signal(
        signal,
        time_step=1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        distance=1
    )

    assert len(output) == 400


def test_propagate_signal_at_zero_distance():

    signal = np.zeros(100)
    signal[20] = 1.0

    output = propagate_signal(
        signal,
        time_step=1e-9,
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12,
        distance=0
    )

    expected = np.pad(signal, (0, 300))

    np.testing.assert_allclose(
        output,
        expected,
        atol=1e-12
    )


def test_lossless_signal_propagation():

    signal = np.zeros(200)
    signal[20] = 1.0

    time_step = 1e-9
    inductance = 250e-9
    capacitance = 100e-12
    distance = 1

    output = propagate_signal(
        signal,
        time_step,
        resistance=0,
        inductance=inductance,
        conductance=0,
        capacitance=capacitance,
        distance=distance
    )

    velocity = 1 / np.sqrt(inductance * capacitance)
    delay = distance / velocity
    expected_delay_samples = round(delay / time_step)

    peak_index = np.argmax(output)

    assert peak_index == 20 + expected_delay_samples


def test_propagate_signal_returns_real_values():

    signal = np.zeros(100)
    signal[20] = 1.0

    output = propagate_signal(
        signal,
        time_step=1e-9,
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12,
        distance=1
    )

    assert np.isrealobj(output)


def test_propagate_signal_rejects_invalid_signal():

    with np.testing.assert_raises(ValueError):
        propagate_signal(
            np.array([[1, 2], [3, 4]]),
            1e-9, 10, 250e-9, 1e-6, 100e-12, 1
        )


def test_propagate_signal_rejects_invalid_padding_factor():

    signal = np.zeros(100)

    with np.testing.assert_raises(ValueError):
        propagate_signal(
            signal,
            1e-9, 10, 250e-9, 1e-6, 100e-12, 1,
            padding_factor=0
        )

def test_matched_load_reflection():

    frequencies = np.array([1e6, 10e6, 100e6])

    characteristic_impedance = calculate_characteristic_impedance(
        frequencies,
        0,
        250e-9,
        0,
        100e-12
    )

    load_impedance = np.sqrt(250e-9 / 100e-12)

    reflection = calculate_load_reflection(
        frequencies,
        load_impedance,
        0,
        250e-9,
        0,
        100e-12
    )

    np.testing.assert_allclose(reflection, 0, atol=1e-10)


def test_open_circuit_reflection():

    frequencies = np.array([1e6, 10e6, 100e6])

    reflection = calculate_load_reflection(
        frequencies,
        np.inf,
        10,
        250e-9,
        1e-6,
        100e-12
    )

    np.testing.assert_allclose(reflection, 1)


def test_short_circuit_reflection():

    frequencies = np.array([1e6, 10e6, 100e6])

    reflection = calculate_load_reflection(
        frequencies,
        0,
        10,
        250e-9,
        1e-6,
        100e-12
    )

    np.testing.assert_allclose(reflection, -1)


def test_frequency_dependent_reflection_is_complex():

    frequencies = np.array([1e6, 10e6, 100e6])

    reflection = calculate_load_reflection(
        frequencies,
        100,
        10,
        250e-9,
        1e-6,
        100e-12
    )

    assert np.iscomplexobj(reflection)
    assert np.all(np.isfinite(reflection))


def test_frequency_dependent_reflection_invalid_impedance():

    frequencies = np.array([1e6, 10e6])

    with pytest.raises(ValueError):

        calculate_load_reflection(
            frequencies,
            -50,
            10,
            250e-9,
            1e-6,
            100e-12
        )

def test_reflect_signal_matched_load():

    signal = np.zeros(100)
    signal[20] = 1.0

    padding_factor = 4
    fft_length = len(signal) * padding_factor

    reflection = np.zeros(fft_length // 2 + 1)

    output = reflect_signal(
        signal,
        1e-9,
        reflection,
        padding_factor
    )

    np.testing.assert_allclose(output, 0, atol=1e-12)


def test_reflect_signal_open_circuit():

    signal = np.zeros(100)
    signal[20] = 1.0

    padding_factor = 4
    fft_length = len(signal) * padding_factor

    reflection = np.ones(fft_length // 2 + 1)

    output = reflect_signal(
        signal,
        1e-9,
        reflection,
        padding_factor
    )

    np.testing.assert_allclose(
        output[:len(signal)],
        signal,
        atol=1e-12
    )


def test_reflect_signal_short_circuit():

    signal = np.zeros(100)
    signal[20] = 1.0

    padding_factor = 4
    fft_length = len(signal) * padding_factor

    reflection = -np.ones(fft_length // 2 + 1)

    output = reflect_signal(
        signal,
        1e-9,
        reflection,
        padding_factor
    )

    np.testing.assert_allclose(
        output[:len(signal)],
        -signal,
        atol=1e-12
    )


def test_reflect_signal_invalid_dimensions():

    signal = np.zeros(100)

    with pytest.raises(ValueError):

        reflect_signal(
            signal,
            1e-9,
            np.ones(10)
        )


def test_reflect_signal_rejects_non_finite_coefficients():

    signal = np.zeros(100)
    reflection = np.ones(201)
    reflection[10] = np.nan

    with pytest.raises(ValueError):

        reflect_signal(
            signal,
            1e-9,
            reflection
        )


def test_load_reflection_at_source_matched_load():
    from src.core.frequency_domain import calculate_load_reflection_at_source

    signal = np.zeros(100)
    signal[20] = 1.0

    result = calculate_load_reflection_at_source(
        signal, 1e-9,
        0, 250e-9, 0, 100e-12,
        1, 50
    )

    np.testing.assert_allclose(result, 0, atol=1e-12)


def test_load_reflection_at_source_open_circuit():
    from src.core.frequency_domain import calculate_load_reflection_at_source

    signal = np.zeros(100)
    signal[20] = 1.0

    result = calculate_load_reflection_at_source(
        signal, 1e-9,
        0, 250e-9, 0, 100e-12,
        1, np.inf
    )

    assert np.max(np.abs(result)) > 0


def test_load_reflection_at_source_short_circuit():
    from src.core.frequency_domain import calculate_load_reflection_at_source

    signal = np.zeros(100)
    signal[20] = 1.0

    result = calculate_load_reflection_at_source(
        signal, 1e-9,
        0, 250e-9, 0, 100e-12,
        1, 0
    )

    assert np.max(np.abs(result)) > 0


def test_load_reflection_at_source_invalid_line_length():
    from src.core.frequency_domain import calculate_load_reflection_at_source

    signal = np.zeros(100)

    with pytest.raises(ValueError):
        calculate_load_reflection_at_source(
            signal, 1e-9,
            0, 250e-9, 0, 100e-12,
            -1, 50
        )


def test_load_reflection_at_source_round_trip_delay():
    from src.core.frequency_domain import calculate_load_reflection_at_source

    time_step = 0.1e-9
    signal = np.zeros(500)
    signal[100] = 1.0

    result = calculate_load_reflection_at_source(
        signal,
        time_step,
        0,
        250e-9,
        0,
        100e-12,
        1,
        100
    )

    peak_index = np.argmax(np.abs(result))
    peak_time = peak_index * time_step

    expected_delay = 10e-9

    assert abs(peak_time - (10e-9 + expected_delay)) <= time_step


def test_source_reflection_matched_source():
    from src.core.frequency_domain import calculate_source_reflection_signal

    signal = np.zeros(100)
    signal[20] = 1.0

    result = calculate_source_reflection_signal(
        signal, 1e-9,
        0, 250e-9, 0, 100e-12,
        50
    )

    np.testing.assert_allclose(result, 0, atol=1e-12)


def test_source_reflection_open_source():
    from src.core.frequency_domain import calculate_source_reflection_signal

    signal = np.zeros(100)
    signal[20] = 1.0

    result = calculate_source_reflection_signal(
        signal, 1e-9,
        0, 250e-9, 0, 100e-12,
        np.inf
    )

    expected = np.zeros(len(result))
    expected[:len(signal)] = signal

    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_source_reflection_short_source():
    from src.core.frequency_domain import calculate_source_reflection_signal

    signal = np.zeros(100)
    signal[20] = 1.0

    result = calculate_source_reflection_signal(
        signal, 1e-9,
        0, 250e-9, 0, 100e-12,
        0
    )

    expected = np.zeros(len(result))
    expected[:len(signal)] = -signal

    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_propagate_reflected_signal_matches_regular_propagation():
    from src.core.frequency_domain import propagate_reflected_signal

    signal = np.zeros(100)
    signal[20] = 1.0

    result = propagate_reflected_signal(
        signal, 0.1e-9,
        0, 250e-9, 0, 100e-12,
        1
    )

    expected = propagate_signal(
        signal, 0.1e-9,
        0, 250e-9, 0, 100e-12,
        1
    )

    np.testing.assert_allclose(result, expected)


def test_propagate_reflected_signal_has_expected_delay():
    from src.core.frequency_domain import propagate_reflected_signal

    time_step = 0.1e-9
    signal = np.zeros(500)
    signal[100] = 1.0

    result = propagate_reflected_signal(
        signal, time_step,
        0, 250e-9, 0, 100e-12,
        1
    )

    peak_index = np.argmax(np.abs(result))
    peak_time = peak_index * time_step

    expected_time = 10e-9 + 5e-9

    assert abs(peak_time - expected_time) <= time_step


def test_simulate_lossy_reflections_matched_terminations():
    from src.core.frequency_domain import simulate_lossy_reflections

    signal = np.zeros(100)
    signal[20] = 1.0

    result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        line_length=1,
        load_impedance=50,
        source_impedance=50,
        max_reflections=3
    )

    assert len(result["load_reflections"]) == 3
    assert len(result["source_reflections"]) == 3

    for wave in result["load_reflections"]:
        np.testing.assert_allclose(wave, 0, atol=1e-12)

    for wave in result["source_reflections"]:
        np.testing.assert_allclose(wave, 0, atol=1e-12)

    assert result["fft_length"] == 1024

def test_simulate_lossy_reflections_round_trip_delay():
    from src.core.frequency_domain import simulate_lossy_reflections

    signal = np.zeros(100)
    signal[20] = 1.0

    result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        line_length=1,
        load_impedance=100,
        source_impedance=50,
        max_reflections=1,
        padding_factor=8
    )

    reflected_wave = result["load_reflections"][0]

    peak_index = np.argmax(np.abs(reflected_wave))

    assert peak_index == 70

def test_simulate_lossy_reflections_amplitude():
    from src.core.frequency_domain import simulate_lossy_reflections

    signal = np.zeros(100)
    signal[20] = 1.0

    result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        line_length=1,
        load_impedance=100,
        source_impedance=50,
        max_reflections=3,
        padding_factor=8
    )

    first_load_reflection = result["load_reflections"][0]

    assert np.max(np.abs(first_load_reflection)) == pytest.approx(
        1 / 3,
        abs=1e-10
    )

    for wave in result["source_reflections"]:
        np.testing.assert_allclose(wave, 0, atol=1e-10)

    for wave in result["load_reflections"][1:]:
        np.testing.assert_allclose(wave, 0, atol=1e-10)

def test_simulate_lossy_reflections_repeated_amplitudes():
    from src.core.frequency_domain import simulate_lossy_reflections

    signal = np.zeros(100)
    signal[20] = 1.0

    result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        line_length=1,
        load_impedance=100,
        source_impedance=100,
        max_reflections=3,
        padding_factor=8
    )

    expected_amplitudes = [
        1 / 3,
        1 / 27,
        1 / 243
    ]

    for wave, expected in zip(
        result["load_reflections"],
        expected_amplitudes
    ):
        assert np.max(np.abs(wave)) == pytest.approx(
            expected,
            abs=1e-10
        )
def test_simulate_lossy_reflections_attenuation():
    from src.core.frequency_domain import simulate_lossy_reflections

    signal = np.zeros(100)
    signal[20] = 1.0

    result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12,
        line_length=1,
        load_impedance=100,
        source_impedance=100,
        max_reflections=3,
        padding_factor=8
    )

    amplitudes = [
        np.max(np.abs(wave))
        for wave in result["load_reflections"]
    ]

    # Every successive load reflection should be smaller.
    assert amplitudes[0] > amplitudes[1]
    assert amplitudes[1] > amplitudes[2]

    # Lossy propagation should reduce the first reflection
    # compared with the corresponding lossless case.
    lossless_result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        line_length=1,
        load_impedance=100,
        source_impedance=100,
        max_reflections=3,
        padding_factor=8
    )

    lossless_amplitude = np.max(
        np.abs(lossless_result["load_reflections"][0])
    )

    assert amplitudes[0] < lossless_amplitude

def test_simulate_lossy_reflections_window_duration():
    from src.core.frequency_domain import simulate_lossy_reflections

    signal = np.zeros(100)
    signal[20] = 1.0

    result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        line_length=1,
        load_impedance=100,
        source_impedance=100,
        max_reflections=3,
        padding_factor=8
    )

    simulation_duration = (
        result["fft_length"] * result["time_step"]
    )

    expected_minimum_duration = (
        len(signal) * 0.1e-9
        + 3 * 2 * 1 / (2e8)
    )

    assert simulation_duration > expected_minimum_duration

def test_simulate_lossy_reflections_automatic_padding():
    from src.core.frequency_domain import simulate_lossy_reflections

    signal = np.zeros(100)
    signal[20] = 1.0

    result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        line_length=1,
        load_impedance=100,
        source_impedance=100,
        max_reflections=3,
        padding_factor=1
    )

    assert result["fft_length"] >= 401
    assert result["fft_length"] & (result["fft_length"] - 1) == 0

def test_simulate_lossy_reflections_no_early_wraparound():
    from src.core.frequency_domain import simulate_lossy_reflections

    signal = np.zeros(100)
    signal[20] = 1.0

    result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        line_length=1,
        load_impedance=100,
        source_impedance=100,
        max_reflections=3,
        padding_factor=1
    )

    first_reflection = result["load_reflections"][0]

    # The first load reflection cannot arrive before the
    # one-way propagation delay of 5 ns (50 samples).
    assert np.allclose(
        first_reflection[:70],
        0,
        atol=1e-10
    )

def test_simulate_lossy_reflections_preserves_late_waveform():
    from src.core.frequency_domain import simulate_lossy_reflections

    signal = np.zeros(200)
    signal[150] = 1.0

    result = simulate_lossy_reflections(
        signal=signal,
        time_step=0.1e-9,
        resistance=0,
        inductance=250e-9,
        conductance=0,
        capacitance=100e-12,
        line_length=1,
        load_impedance=100,
        source_impedance=100,
        max_reflections=3,
        padding_factor=1
    )

    first_reflection = result["load_reflections"][0]

    # Input impulse at sample 150.
    # One-way delay is 50 samples.
    # Expected arrival is sample 200.
    peak_index = np.argmax(np.abs(first_reflection))

    assert peak_index == 200

    # No significant reflected energy should appear
    # before the expected arrival.
    np.testing.assert_allclose(
        first_reflection[:200],
        0,
        atol=1e-10
    )

def test_estimate_impulse_response_duration_identity():
    from src.core.frequency_domain import estimate_impulse_response_duration

    transfer_function = np.ones(5, dtype=complex)

    duration = estimate_impulse_response_duration(
        transfer_function,
        time_step=1e-9
    )

    assert duration == pytest.approx(1e-9)


def test_estimate_impulse_response_duration_rejects_invalid_tolerance():
    from src.core.frequency_domain import estimate_impulse_response_duration

    transfer_function = np.ones(5, dtype=complex)

    with pytest.raises(ValueError):
        estimate_impulse_response_duration(
            transfer_function,
            time_step=1e-9,
            tolerance=0
        )

def test_estimate_impulse_response_duration_delayed_impulse():
    from src.core.frequency_domain import estimate_impulse_response_duration

    fft_length = 64
    delay_samples = 10

    impulse_response = np.zeros(fft_length)
    impulse_response[delay_samples] = 1.0

    transfer_function = np.fft.rfft(impulse_response)

    duration = estimate_impulse_response_duration(
        transfer_function,
        time_step=1e-9
    )

    assert duration == pytest.approx(
        (delay_samples + 1) * 1e-9
    )

def test_estimate_impulse_response_duration_multiple_taps():
    from src.core.frequency_domain import estimate_impulse_response_duration

    impulse_response = np.zeros(64)
    impulse_response[0] = 1.0
    impulse_response[5] = 0.5
    impulse_response[12] = 0.25

    transfer_function = np.fft.rfft(impulse_response)

    duration = estimate_impulse_response_duration(
        transfer_function,
        time_step=1e-9
    )

    assert duration == pytest.approx(13e-9)

def test_estimate_impulse_response_duration_respects_tolerance():
    from src.core.frequency_domain import estimate_impulse_response_duration

    impulse_response = np.zeros(64)
    impulse_response[0] = 1.0
    impulse_response[5] = 0.1
    impulse_response[12] = 0.01

    transfer_function = np.fft.rfft(impulse_response)

    strict_duration = estimate_impulse_response_duration(
        transfer_function,
        time_step=1e-9,
        tolerance=1e-5
    )

    relaxed_duration = estimate_impulse_response_duration(
        transfer_function,
        time_step=1e-9,
        tolerance=5e-3
    )

    assert strict_duration >= relaxed_duration
    assert strict_duration == pytest.approx(13e-9)
    assert relaxed_duration == pytest.approx(6e-9)

def test_estimate_impulse_response_duration_lossy_transmission_line():
    from src.core.frequency_domain import (
        generate_frequency_bins,
        calculate_propagation_constant,
        calculate_propagation_transfer_function,
        estimate_impulse_response_duration,
    )

    fft_length = 1024
    time_step = 1e-10
    line_length = 1.0

    frequencies = generate_frequency_bins(
        fft_length,
        time_step
    )

    gamma, _, _ = calculate_propagation_constant(
        frequencies,
        resistance=10,
        inductance=250e-9,
        conductance=1e-6,
        capacitance=100e-12
    )

    transfer_function = calculate_propagation_transfer_function(
        gamma[:fft_length // 2 + 1],
        line_length
    )
    
    duration = estimate_impulse_response_duration(
        transfer_function,
        time_step=time_step,
        tolerance=1e-6
    )

    assert duration > 0
    assert duration <= fft_length * time_step




def test_estimate_impulse_response_duration_fft_convergence():
    from src.core.frequency_domain import (
        calculate_propagation_constant,
        calculate_propagation_transfer_function,
        estimate_impulse_response_duration,
    )

    time_step = 1e-10
    line_length = 5.0

    fft_lengths = [32768, 65536]

    for fft_length in fft_lengths:
        frequencies = np.fft.rfftfreq(
            fft_length,
            d=time_step
        )

        gamma, _, _ = calculate_propagation_constant(
            frequencies,
            resistance=10,
            inductance=250e-9,
            conductance=1e-6,
            capacitance=100e-12
        )

        transfer_function = calculate_propagation_transfer_function(
            gamma,
            line_length
        )

        impulse_response = np.fft.irfft(
            transfer_function,
            n=fft_length
        )

        print(f"\n{'=' * 60}")
        print(f"FFT length: {fft_length}")
        print(
            f"Window duration: "
            f"{fft_length * time_step * 1e9:.1f} ns"
        )

        # Compare the impulse-response envelope at identical
        # physical times for each FFT window.
        window_size = round(100e-9 / time_step)

        print("\nImpulse response envelope:")

        for time_ns in [100, 200, 400, 800, 1200]:

            index = round(time_ns * 1e-9 / time_step)

            if index >= fft_length:
                continue

            start = max(0, index - window_size // 2)
            end = min(
                fft_length,
                index + window_size // 2
            )

            window_peak = np.max(
                np.abs(impulse_response[start:end])
            )

            print(
                f"Envelope near {time_ns:4d} ns: "
                f"{window_peak:.8e}"
            )
        duration = estimate_impulse_response_duration(
            transfer_function,
            time_step=time_step,
            tolerance=1e-6
        )

        print(f"\nEstimated duration: {duration * 1e9:.3f} ns")
        print(
            f"First sample: {impulse_response[0]:.6e}"
        )
        print(
            f"Last sample: {impulse_response[-1]:.6e}"
        )

        assert duration > 0
        assert duration <= fft_length * time_step


def test_impulse_response_amplitude_threshold():
    from src.core.frequency_domain import (
        calculate_propagation_constant,
        calculate_propagation_transfer_function,
    )

    time_step = 1e-10
    line_length = 5.0

    fft_length = 2097152
    threshold = 1e-4

    bandwidths = [
        1e9,    # 1 GHz
        2e9,    # 2 GHz
        3e9,    # 3 GHz
        4e9,    # 4 GHz
        5e9,    # 5 GHz
    ]

    line_configurations = [
        (5, 0),
        (5, 1e-4),
        (50, 0),
        (50, 1e-4),
    ]

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    nyquist_frequency = 1 / (2 * time_step)

    print("\n" + "=" * 85)
    print(f"Line length: {line_length} m")
    print(f"Time step: {time_step * 1e9:.3f} ns")
    print(f"FFT length: {fft_length}")
    print(f"Nyquist frequency: {nyquist_frequency / 1e9:.2f} GHz")
    print(f"Threshold: {threshold:.0e}")

    for resistance, conductance in line_configurations:

        print("\n" + "=" * 85)
        print(f"Resistance: {resistance} ohm/m")
        print(f"Conductance: {conductance:.1e} S/m")

        for bandwidth in bandwidths:

            gamma, _, _ = calculate_propagation_constant(
                frequencies,
                resistance=resistance,
                inductance=250e-9,
                conductance=conductance,
                capacitance=100e-12
            )

            transfer_function = calculate_propagation_transfer_function(
                gamma,
                line_length
            )

            # Remove frequency components above the selected bandwidth.
            filtered_transfer_function = transfer_function.copy()

            filtered_transfer_function[
                frequencies > bandwidth
            ] = 0

            impulse_response = np.fft.irfft(
                filtered_transfer_function,
                n=fft_length
            )

            peak_amplitude = np.max(
                np.abs(impulse_response)
            )

            threshold_amplitude = (
                peak_amplitude * threshold
            )

            significant_indices = np.where(
                np.abs(impulse_response) > threshold_amplitude
            )[0]

            if len(significant_indices) == 0:
                duration = 0.0
                last_index = None
            else:
                last_index = significant_indices[-1]

                duration = (
                    (last_index + 1) * time_step
                )

            expected_delay = line_length / np.sqrt(
                250e-9 * 100e-12
            )

            expected_delay_samples = int(
                round(expected_delay / time_step)
            )

            pre_arrival_response = impulse_response[
                :expected_delay_samples
            ]

            pre_arrival_peak = np.max(
                np.abs(pre_arrival_response)
            )

            pre_arrival_ratio = (
                pre_arrival_peak / peak_amplitude
            )

            print("\n" + "-" * 70)
            print(f"Bandwidth: {bandwidth / 1e9:.1f} GHz")
            print(f"Peak amplitude: {peak_amplitude:.10f}")
            print(f"Estimated duration: {duration * 1e9:.2f} ns")
            print(
                f"Pre-arrival / main peak: "
                f"{pre_arrival_ratio * 100:.8f}%"
            )

            if last_index is not None:
                print(f"Last significant sample: {last_index}")


def test_propagation_causality_diagnostic():
    import numpy as np

    time_step = 0.1e-9
    line_length = 5.0

    resistance_values = [5.0, 50.0]
    conductance_values = [0.0, 1e-4]

    inductance = 250e-9
    capacitance = 100e-12

    fft_length = 2097152

    propagation_velocity = 1 / np.sqrt(inductance * capacitance)
    expected_delay = line_length / propagation_velocity
    expected_delay_samples = round(expected_delay / time_step)

    frequencies = np.fft.rfftfreq(fft_length, d=time_step)

    gamma, _, _ = calculate_propagation_constant(
        frequencies,
        0,
        inductance,
        0,
        capacitance
    )

    print(f"\nExpected propagation delay: {expected_delay * 1e9:.2f} ns")
    print(f"Expected arrival sample: {expected_delay_samples}")

    for resistance in resistance_values:
        for conductance in conductance_values:

            gamma, _, _ = calculate_propagation_constant(
                frequencies,
                resistance,
                inductance,
                conductance,
                capacitance
            )

            transfer_function = calculate_propagation_transfer_function(
                gamma,
                line_length
            )

            impulse_response = np.fft.irfft(
                transfer_function,
                n=fft_length
            )

            magnitude = np.abs(impulse_response)

            peak_index = np.argmax(magnitude)
            peak_amplitude = magnitude[peak_index]

            pre_arrival = magnitude[:expected_delay_samples]
            post_arrival = magnitude[expected_delay_samples:]

            pre_arrival_peak = np.max(pre_arrival)
            pre_arrival_rms = np.sqrt(np.mean(pre_arrival**2))
            post_arrival_rms = np.sqrt(np.mean(post_arrival**2))

            print(
                f"\nR = {resistance} ohm/m, "
                f"G = {conductance} S/m"
            )

            print(
                f"Main peak time: "
                f"{peak_index * time_step * 1e9:.2f} ns"
            )

            print(
                f"Main peak amplitude: {peak_amplitude:.10f}"
            )

            print(
                f"Pre-arrival peak/main: "
                f"{pre_arrival_peak / peak_amplitude:.10e}"
            )

            print(
                f"Pre-arrival RMS/post-arrival RMS: "
                f"{pre_arrival_rms / post_arrival_rms:.10e}"
            )

            print(
                f"Post-arrival peak/main: "
                f"{np.max(post_arrival) / peak_amplitude:.10f}"
            )

            # Inspect individual samples before expected arrival.
            print("\nPre-arrival samples (normalized):")

            for index in [0, 50, 100, 150, 200, 225, 240, 249]:
                print(
                    f"{index * time_step * 1e9:8.2f} ns : "
                    f"{magnitude[index] / peak_amplitude if peak_amplitude else 0:.10e}"
                )

def test_plot_propagation_impulse_response():
    import matplotlib.pyplot as plt

    from src.core.frequency_domain import (
        calculate_propagation_constant,
        calculate_propagation_transfer_function,
    )

    time_step = 1e-10
    fft_length = 2097152
    line_length = 5.0

    inductance = 250e-9
    capacitance = 100e-12

    configurations = [
        (5, 0),
        (5, 1e-4),
        (50, 0),
        (50, 1e-4),
    ]

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    time = np.arange(fft_length) * time_step * 1e9

    fig, axes = plt.subplots(2, 1, figsize=(12, 9))

    for resistance, conductance in configurations:

        gamma, _, _ = calculate_propagation_constant(
            frequencies,
            resistance=resistance,
            inductance=inductance,
            conductance=conductance,
            capacitance=capacitance
        )

        transfer_function = calculate_propagation_transfer_function(
            gamma,
            line_length
        )

        impulse_response = np.fft.irfft(
            transfer_function,
            n=fft_length
        )

        magnitude = np.abs(impulse_response)
        
        normalized = magnitude / np.max(magnitude)

        label = f"R={resistance} ohm/m, G={conductance:.0e} S/m"

        # Full response: 0 to 50 ns
        axes[0].plot(
            time,
            normalized,
            label=label
        )

        # Zoom around expected arrival: 20 to 30 ns
        axes[1].plot(
            time,
            normalized,
            label=label
        )

    axes[0].set_xlim(0, 50)
    axes[0].set_ylim(bottom=0)
    axes[0].set_title("Propagation impulse response (0–50 ns)")
    axes[0].set_xlabel("Time (ns)")
    axes[0].set_ylabel("Normalized magnitude")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_xlim(20, 30)
    axes[1].set_ylim(bottom=0)
    axes[1].set_title("Impulse response around expected arrival (20–30 ns)")
    axes[1].set_xlabel("Time (ns)")
    axes[1].set_ylabel("Normalized magnitude")
    axes[1].grid(True)
    axes[1].legend()

    fig.tight_layout()
    plt.show()

def test_high_frequency_propagation_constant_diagnostic():
    import numpy as np

    inductance = 250e-9
    capacitance = 100e-12
    conductance = 0.0

    resistance_values = [5.0, 50.0]

    frequencies = np.array([
        1e6,
        10e6,
        100e6,
        500e6,
        1e9,
        2e9,
        3e9,
        4e9,
        5e9,
        10e9,
        20e9,
        50e9,
        100e9
    ])

    print("\nHIGH-FREQUENCY PROPAGATION CONSTANT DIAGNOSTIC")
    print("=" * 75)

    for resistance in resistance_values:

        gamma, alpha, beta = calculate_propagation_constant(
            frequencies,
            resistance,
            inductance,
            conductance,
            capacitance
        )

        print(f"\nResistance: {resistance} ohm/m")
        print(
            f"{'Frequency (GHz)':>16}"
            f"{'Alpha (Np/m)':>18}"
            f"{'Beta (rad/m)':>18}"
            f"{'Phase velocity (m/s)':>24}"
        )

        for i, frequency in enumerate(frequencies):

            phase_velocity = (
                2 * np.pi * frequency / beta[i]
                if beta[i] != 0 else 0
            )

            print(
                f"{frequency / 1e9:16.3f}"
                f"{alpha[i]:18.6e}"
                f"{beta[i]:18.6e}"
                f"{phase_velocity:24.6e}"
            )

def test_transfer_function_frequency_diagnostic():
    import numpy as np

    inductance = 250e-9
    capacitance = 100e-12
    conductance = 0.0
    line_length = 5.0

    resistance_values = [5.0, 50.0]

    frequencies = np.logspace(6, 10, 500)

    print("\nTRANSFER FUNCTION FREQUENCY DIAGNOSTIC")
    print("=" * 75)

    for resistance in resistance_values:

        gamma, _, _ = calculate_propagation_constant(
            frequencies,
            resistance,
            inductance,
            conductance,
            capacitance
        )

        transfer_function = calculate_propagation_transfer_function(
            gamma,
            line_length
        )

        magnitude = np.abs(transfer_function)
        phase = np.unwrap(np.angle(transfer_function))

        print(f"\nResistance: {resistance} ohm/m")

        print(
            f"{'Frequency (GHz)':>16}"
            f"{'Magnitude':>18}"
            f"{'Phase (rad)':>18}"
        )

        for frequency in [
            1e6, 1e7, 1e8, 1e9, 2e9, 5e9, 1e10
        ]:

            index = np.argmin(np.abs(frequencies - frequency))

            print(
                f"{frequencies[index] / 1e9:16.6f}"
                f"{magnitude[index]:18.8e}"
                f"{phase[index]:18.8e}"
            )

def test_group_delay_diagnostic():
    import numpy as np

    inductance = 250e-9
    capacitance = 100e-12
    conductance = 0.0
    line_length = 5.0

    resistance_values = [5.0, 50.0]

    frequencies = np.linspace(1e6, 5e9, 100000)
    omega = 2 * np.pi * frequencies

    expected_delay = line_length * np.sqrt(
        inductance * capacitance
    )

    print("\nGROUP DELAY DIAGNOSTIC")
    print("=" * 70)
    print(f"Expected high-frequency delay: {expected_delay * 1e9:.4f} ns")

    for resistance in resistance_values:

        gamma, _, _ = calculate_propagation_constant(
            frequencies,
            resistance,
            inductance,
            conductance,
            capacitance
        )

        transfer_function = calculate_propagation_transfer_function(
            gamma,
            line_length
        )

        phase = np.unwrap(np.angle(transfer_function))

        group_delay = -np.gradient(phase, omega)

        print(f"\nResistance: {resistance} ohm/m")

        for frequency in [
            10e6,
            100e6,
            500e6,
            1e9,
            2e9,
            3e9,
            4e9,
            5e9
        ]:

            index = np.argmin(np.abs(frequencies - frequency))

            print(
                f"{frequencies[index] / 1e9:8.3f} GHz : "
                f"{group_delay[index] * 1e9:12.6f} ns"
            )


def test_impulse_response_ideal_comparison():
    import numpy as np

    time_step = 0.1e-9
    fft_length = 2097152

    line_length = 5.0
    inductance = 250e-9
    capacitance = 100e-12

    resistance_values = [5.0, 50.0]
    conductance_values = [0.0, 1e-4]

    expected_delay = line_length * np.sqrt(
        inductance * capacitance
    )
    expected_sample = round(expected_delay / time_step)

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    print("\nIMPULSE RESPONSE VS IDEAL DELAYED IMPULSE")
    print("=" * 75)
    print(f"Expected delay: {expected_delay * 1e9:.2f} ns")
    print(f"Expected sample: {expected_sample}")

    for resistance in resistance_values:
        for conductance in conductance_values:

            gamma, _, _ = calculate_propagation_constant(
                frequencies,
                resistance,
                inductance,
                conductance,
                capacitance
            )

            transfer_function = calculate_propagation_transfer_function(
                gamma,
                line_length
            )

            impulse_response = np.fft.irfft(
                transfer_function,
                n=fft_length
            )

            magnitude = np.abs(impulse_response)

            peak_index = np.argmax(magnitude)
            peak_amplitude = magnitude[peak_index]

            # Construct an ideal discrete impulse at the expected delay.
            ideal_response = np.zeros(fft_length)
            ideal_response[expected_sample] = peak_amplitude

            # Compare energy before and after the expected arrival.
            pre_arrival_energy = np.sum(
                impulse_response[:expected_sample] ** 2
            )

            total_energy = np.sum(impulse_response ** 2)

            pre_arrival_energy_ratio = (
                pre_arrival_energy / total_energy
                if total_energy > 0 else 0
            )

            post_arrival_energy = np.sum(
                impulse_response[expected_sample:] ** 2
            )

            print(
                f"\nR = {resistance} ohm/m, "
                f"G = {conductance} S/m"
            )

            print(
                f"Actual peak time: "
                f"{peak_index * time_step * 1e9:.2f} ns"
            )

            print(
                f"Actual peak amplitude: "
                f"{peak_amplitude:.10e}"
            )

            print(
                f"Pre-arrival energy / total energy: "
                f"{pre_arrival_energy_ratio:.10e}"
            )

            print(
                f"Post-arrival energy: "
                f"{post_arrival_energy:.10e}"
            )

            print("\nResponse near expected arrival:")

            for offset in [-5, -2, -1, 0, 1, 2, 5]:
                index = expected_sample + offset

                actual = impulse_response[index]
                ideal = ideal_response[index]

                print(
                    f"{index * time_step * 1e9:8.2f} ns | "
                    f"Actual: {actual: .10e} | "
                    f"Ideal: {ideal: .10e}"
                )


def test_prearrival_energy_sampling_convergence():
    import numpy as np

    line_length = 5.0
    inductance = 250e-9
    capacitance = 100e-12

    resistance_values = [5.0, 50.0]
    conductance_values = [0.0, 1e-4]

    sampling_intervals = [0.1e-9, 0.05e-9, 0.025e-9]

    observation_window = 209715.2e-9

    expected_delay = line_length * np.sqrt(
        inductance * capacitance
    )

    print("\nPRE-ARRIVAL ENERGY SAMPLING CONVERGENCE")
    print("=" * 85)
    print(f"Expected propagation delay: {expected_delay * 1e9:.2f} ns")

    for resistance in resistance_values:
        for conductance in conductance_values:

            print(
                f"\nR = {resistance} ohm/m, "
                f"G = {conductance} S/m"
            )

            print(
                f"{'dt (ns)':>12}"
                f"{'FFT length':>16}"
                f"{'Pre-arrival energy ratio':>28}"
                f"{'Pre-arrival peak ratio':>26}"
            )

            for time_step in sampling_intervals:

                fft_length = int(round(
                    observation_window / time_step
                ))

                frequencies = np.fft.rfftfreq(
                    fft_length,
                    d=time_step
                )

                gamma, _, _ = calculate_propagation_constant(
                    frequencies,
                    resistance,
                    inductance,
                    conductance,
                    capacitance
                )

                transfer_function = calculate_propagation_transfer_function(
                    gamma,
                    line_length
                )

                impulse_response = np.fft.irfft(
                    transfer_function,
                    n=fft_length
                )

                magnitude = np.abs(impulse_response)

                expected_sample = round(
                    expected_delay / time_step
                )

                peak_amplitude = np.max(magnitude)

                pre_arrival = impulse_response[:expected_sample]

                pre_arrival_energy = np.sum(pre_arrival ** 2)
                total_energy = np.sum(impulse_response ** 2)

                energy_ratio = (
                    pre_arrival_energy / total_energy
                    if total_energy > 0 else 0
                )

                peak_ratio = (
                    np.max(np.abs(pre_arrival)) / peak_amplitude
                    if peak_amplitude > 0 else 0
                )

                print(
                    f"{time_step * 1e9:12.3f}"
                    f"{fft_length:16d}"
                    f"{energy_ratio:28.10e}"
                    f"{peak_ratio:26.10e}"
                )


def test_ideal_delay_vs_rlgc_impulse_response():
    import numpy as np

    time_step = 0.1e-9
    fft_length = 2097152

    line_length = 5.0
    inductance = 250e-9
    capacitance = 100e-12

    resistance_values = [5.0, 50.0]
    conductance_values = [0.0, 1e-4]

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    omega = 2 * np.pi * frequencies

    expected_delay = line_length * np.sqrt(
        inductance * capacitance
    )

    expected_sample = round(expected_delay / time_step)

    characteristic_impedance = np.sqrt(
        inductance / capacitance
    )

    print("\nIDEAL DELAY VS RLGC IMPULSE RESPONSE")
    print("=" * 85)
    print(f"Expected delay: {expected_delay * 1e9:.2f} ns")
    print(f"Expected sample: {expected_sample}")

    for resistance in resistance_values:
        for conductance in conductance_values:

            # Actual RLGC transfer function
            gamma, _, _ = calculate_propagation_constant(
                frequencies,
                resistance,
                inductance,
                conductance,
                capacitance
            )

            actual_transfer = calculate_propagation_transfer_function(
                gamma,
                line_length
            )

            actual_response = np.fft.irfft(
                actual_transfer,
                n=fft_length
            )

            # High-frequency attenuation approximation
            alpha_high_frequency = (
                resistance / characteristic_impedance
                + conductance * characteristic_impedance
            ) / 2

            attenuation = np.exp(
                -alpha_high_frequency * line_length
            )

            # Ideal constant attenuation and propagation delay
            ideal_transfer = attenuation * np.exp(
                -1j * omega * expected_delay
            )

            ideal_response = np.fft.irfft(
                ideal_transfer,
                n=fft_length
            )

            # Compare pre-arrival response
            actual_peak = np.max(np.abs(actual_response))
            ideal_peak = np.max(np.abs(ideal_response))

            actual_prearrival = actual_response[:expected_sample]
            ideal_prearrival = ideal_response[:expected_sample]

            actual_total_energy = np.sum(actual_response ** 2)
            ideal_total_energy = np.sum(ideal_response ** 2)

            actual_prearrival_energy_ratio = (
                np.sum(actual_prearrival ** 2) / actual_total_energy
            )

            ideal_prearrival_energy_ratio = (
                np.sum(ideal_prearrival ** 2) / ideal_total_energy
            )

            actual_prearrival_peak_ratio = (
                np.max(np.abs(actual_prearrival)) / actual_peak
            )

            ideal_prearrival_peak_ratio = (
                np.max(np.abs(ideal_prearrival)) / ideal_peak
            )

            print(
                f"\nR = {resistance} ohm/m, "
                f"G = {conductance} S/m"
            )

            print(
                f"High-frequency attenuation: {attenuation:.10f}"
            )

            print(
                f"Actual RLGC pre-arrival peak ratio: "
                f"{actual_prearrival_peak_ratio:.10e}"
            )

            print(
                f"Ideal pre-arrival peak ratio: "
                f"{ideal_prearrival_peak_ratio:.10e}"
            )

            print(
                f"Actual RLGC pre-arrival energy ratio: "
                f"{actual_prearrival_energy_ratio:.10e}"
            )

            print(
                f"Ideal pre-arrival energy ratio: "
                f"{ideal_prearrival_energy_ratio:.10e}"
            )

            print(
                f"Ideal peak time: "
                f"{np.argmax(np.abs(ideal_response)) * time_step * 1e9:.2f} ns"
            )


def test_attenuation_vs_dispersion_diagnostic():
    import numpy as np

    time_step = 0.1e-9
    fft_length = 2097152

    line_length = 5.0
    inductance = 250e-9
    capacitance = 100e-12

    resistance_values = [5.0, 50.0]
    conductance_values = [0.0, 1e-4]

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    omega = 2 * np.pi * frequencies

    expected_delay = line_length * np.sqrt(
        inductance * capacitance
    )

    expected_sample = round(expected_delay / time_step)

    characteristic_impedance = np.sqrt(
        inductance / capacitance
    )

    print("\nATTENUATION VS DISPERSION DIAGNOSTIC")
    print("=" * 90)
    print(f"Expected delay: {expected_delay * 1e9:.2f} ns")

    for resistance in resistance_values:
        for conductance in conductance_values:

            gamma, alpha, beta = calculate_propagation_constant(
                frequencies,
                resistance,
                inductance,
                conductance,
                capacitance
            )

            # 1. Full RLGC response
            full_transfer = np.exp(-gamma * line_length)

            # 2. Constant high-frequency attenuation,
            #    frequency-dependent phase
            alpha_high = (
                resistance / characteristic_impedance
                + conductance * characteristic_impedance
            ) / 2

            constant_attenuation_transfer = (
                np.exp(-alpha_high * line_length)
                * np.exp(-1j * beta * line_length)
            )

            # 3. Frequency-dependent attenuation,
            #    ideal linear phase delay
            constant_delay_transfer = (
                np.exp(-alpha * line_length)
                * np.exp(-1j * omega * expected_delay)
            )

            transfer_functions = {
                "Full RLGC": full_transfer,
                "Constant attenuation": constant_attenuation_transfer,
                "Constant delay": constant_delay_transfer
            }

            print(
                f"\nR = {resistance} ohm/m, "
                f"G = {conductance} S/m"
            )

            print(
                f"{'Model':<25}"
                f"{'Pre-arrival peak ratio':>25}"
                f"{'Pre-arrival energy ratio':>30}"
            )

            for name, transfer in transfer_functions.items():

                impulse_response = np.fft.irfft(
                    transfer,
                    n=fft_length
                )

                magnitude = np.abs(impulse_response)

                peak_amplitude = np.max(magnitude)

                pre_arrival = impulse_response[:expected_sample]

                total_energy = np.sum(impulse_response ** 2)
                pre_arrival_energy = np.sum(pre_arrival ** 2)

                peak_ratio = (
                    np.max(np.abs(pre_arrival)) / peak_amplitude
                    if peak_amplitude > 0 else 0
                )

                energy_ratio = (
                    pre_arrival_energy / total_energy
                    if total_energy > 0 else 0
                )

                print(
                    f"{name:<25}"
                    f"{peak_ratio:25.10e}"
                    f"{energy_ratio:30.10e}"
                )



def test_rlgc_magnitude_phase_consistency_diagnostic():
    import numpy as np

    time_step = 0.1e-9

    fft_lengths = [
        524288,
        1048576,
        2097152,
        4194304
    ]

    line_length = 5.0
    inductance = 250e-9
    capacitance = 100e-12

    resistance = 50.0
    conductance = 0.0

    expected_delay = line_length * np.sqrt(
        inductance * capacitance
    )

    print("\nRLGC FFT-SIZE CONVERGENCE")
    print("=" * 85)

    print(f"Line length: {line_length} m")
    print(f"Resistance: {resistance} ohm/m")
    print(f"Conductance: {conductance} S/m")
    print(f"Removed delay: {expected_delay * 1e9:.2f} ns")

    print(
        f"\n{'FFT length':<18}"
        f"{'RMS error (rad)':<25}"
        f"{'Maximum error (rad)':<25}"
    )

    for fft_length in fft_lengths:

        frequencies = np.fft.rfftfreq(
            fft_length,
            d=time_step
        )

        omega = 2 * np.pi * frequencies

        gamma, alpha, beta = calculate_propagation_constant(
            frequencies,
            resistance,
            inductance,
            conductance,
            capacitance
        )

        transfer = np.exp(-gamma * line_length)

        residual_transfer = transfer * np.exp(
            1j * omega * expected_delay
        )

        log_magnitude = np.log(
            np.maximum(np.abs(residual_transfer), 1e-300)
        )

        full_log_magnitude = np.concatenate((
            log_magnitude,
            log_magnitude[-2:0:-1]
        ))

        real_cepstrum = np.fft.ifft(
            full_log_magnitude
        ).real

        minimum_phase_cepstrum = np.zeros_like(
            real_cepstrum
        )

        minimum_phase_cepstrum[0] = real_cepstrum[0]

        minimum_phase_cepstrum[1:fft_length // 2] = (
            2 * real_cepstrum[1:fft_length // 2]
        )

        minimum_phase_cepstrum[fft_length // 2] = (
            real_cepstrum[fft_length // 2]
        )

        minimum_phase_log_spectrum = np.fft.fft(
            minimum_phase_cepstrum
        )

        reconstructed_transfer = np.exp(
            minimum_phase_log_spectrum[:fft_length // 2 + 1]
        )

        actual_phase = np.unwrap(
            np.angle(residual_transfer)
        )

        reconstructed_phase = np.unwrap(
            np.angle(reconstructed_transfer)
        )

        phase_difference = (
            actual_phase - reconstructed_phase
        )

        phase_difference -= phase_difference[0]

        comparison_indices = np.where(
            (frequencies >= 1e6)
            & (frequencies <= 2e9)
        )[0]

        selected_errors = phase_difference[
            comparison_indices
        ]

        rms_error = np.sqrt(
            np.mean(selected_errors ** 2)
        )

        max_error = np.max(
            np.abs(selected_errors)
        )

        print(
            f"{fft_length:<18}"
            f"{rms_error:<25.6e}"
            f"{max_error:<25.6e}"
        )

        assert np.isfinite(rms_error)
        assert np.isfinite(max_error)


def test_cepstrum_vs_hilbert_phase_diagnostic():
    import numpy as np

    time_step = 0.1e-9
    fft_length = 2097152

    line_length = 5.0
    inductance = 250e-9
    capacitance = 100e-12

    resistance = 50.0
    conductance = 0.0

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    omega = 2 * np.pi * frequencies

    gamma, alpha, beta = calculate_propagation_constant(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    transfer = np.exp(-gamma * line_length)

    expected_delay = line_length * np.sqrt(
        inductance * capacitance
    )

    residual_transfer = transfer * np.exp(
        1j * omega * expected_delay
    )

    log_magnitude = np.log(
        np.maximum(np.abs(residual_transfer), 1e-300)
    )

    # Method A: Real cepstrum
    full_log_magnitude = np.concatenate((
        log_magnitude,
        log_magnitude[-2:0:-1]
    ))

    real_cepstrum = np.fft.ifft(
        full_log_magnitude
    ).real

    minimum_phase_cepstrum = np.zeros_like(
        real_cepstrum
    )

    minimum_phase_cepstrum[0] = real_cepstrum[0]

    minimum_phase_cepstrum[1:fft_length // 2] = (
        2 * real_cepstrum[1:fft_length // 2]
    )

    minimum_phase_cepstrum[fft_length // 2] = (
        real_cepstrum[fft_length // 2]
    )

    cepstral_log_spectrum = np.fft.fft(
        minimum_phase_cepstrum
    )

    cepstral_phase = np.unwrap(
        np.angle(
            np.exp(
                cepstral_log_spectrum[:fft_length // 2 + 1]
            )
        )
    )

    # Method B: Direct discrete Hilbert transform
    # of the full even log-magnitude spectrum.
    hilbert_spectrum = np.fft.fft(
        full_log_magnitude
    )

    hilbert_multiplier = np.zeros(fft_length)

    hilbert_multiplier[1:fft_length // 2] = 1
    hilbert_multiplier[fft_length // 2 + 1:] = -1

    hilbert_log_magnitude = np.fft.ifft(
        hilbert_spectrum * hilbert_multiplier
    )

    hilbert_phase = -hilbert_log_magnitude.imag[
        :fft_length // 2 + 1
    ]

    actual_phase = np.unwrap(
        np.angle(residual_transfer)
    )

    # Remove constant phase offsets.
    cepstral_phase -= cepstral_phase[0]
    hilbert_phase -= hilbert_phase[0]
    actual_phase -= actual_phase[0]

    comparison_indices = np.where(
        (frequencies >= 1e6)
        & (frequencies <= 2e9)
    )[0]

    def calculate_error(reference, estimate):
        difference = (
            reference[comparison_indices]
            - estimate[comparison_indices]
        )

        return (
            np.sqrt(np.mean(difference ** 2)),
            np.max(np.abs(difference))
        )

    cepstrum_vs_hilbert = calculate_error(
        cepstral_phase,
        hilbert_phase
    )

    actual_vs_cepstrum = calculate_error(
        actual_phase,
        cepstral_phase
    )

    actual_vs_hilbert = calculate_error(
        actual_phase,
        hilbert_phase
    )

    print("\nCEPSTRUM VS HILBERT PHASE DIAGNOSTIC")
    print("=" * 75)

    print(f"R = {resistance} ohm/m")
    print(f"G = {conductance} S/m")
    print(f"Line length = {line_length} m")
    print("Comparison range: 1 MHz to 2 GHz")

    print("\nComparison                  RMS error       Maximum error")

    print(
        f"Cepstrum vs Hilbert       "
        f"{cepstrum_vs_hilbert[0]:.6e}    "
        f"{cepstrum_vs_hilbert[1]:.6e}"
    )

    print(
        f"Actual vs Cepstrum        "
        f"{actual_vs_cepstrum[0]:.6e}    "
        f"{actual_vs_cepstrum[1]:.6e}"
    )

    print(
        f"Actual vs Hilbert         "
        f"{actual_vs_hilbert[0]:.6e}    "
        f"{actual_vs_hilbert[1]:.6e}"
    )

    assert np.all(np.isfinite(hilbert_phase))


def test_rlgc_residual_phase_frequency_diagnostic():
    import numpy as np

    time_step = 0.1e-9
    fft_length = 2097152

    line_length = 5.0
    inductance = 250e-9
    capacitance = 100e-12

    resistance = 50.0
    conductance = 0.0

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    omega = 2 * np.pi * frequencies

    gamma, alpha, beta = calculate_propagation_constant(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    transfer = np.exp(-gamma * line_length)

    expected_delay = line_length * np.sqrt(
        inductance * capacitance
    )

    residual_transfer = transfer * np.exp(
        1j * omega * expected_delay
    )

    log_magnitude = np.log(
        np.maximum(np.abs(residual_transfer), 1e-300)
    )

    full_log_magnitude = np.concatenate((
        log_magnitude,
        log_magnitude[-2:0:-1]
    ))

    real_cepstrum = np.fft.ifft(
        full_log_magnitude
    ).real

    minimum_phase_cepstrum = np.zeros_like(
        real_cepstrum
    )

    minimum_phase_cepstrum[0] = real_cepstrum[0]

    minimum_phase_cepstrum[1:fft_length // 2] = (
        2 * real_cepstrum[1:fft_length // 2]
    )

    minimum_phase_cepstrum[fft_length // 2] = (
        real_cepstrum[fft_length // 2]
    )

    reconstructed_log_spectrum = np.fft.fft(
        minimum_phase_cepstrum
    )

    reconstructed_transfer = np.exp(
        reconstructed_log_spectrum[:fft_length // 2 + 1]
    )

    actual_phase = np.unwrap(
        np.angle(residual_transfer)
    )

    reconstructed_phase = np.unwrap(
        np.angle(reconstructed_transfer)
    )

    phase_difference = (
        actual_phase - reconstructed_phase
    )

    phase_difference -= phase_difference[0]

    selected_frequencies = [
        1e6,
        10e6,
        50e6,
        100e6,
        250e6,
        500e6,
        750e6,
        1e9,
        1.5e9,
        2e9
    ]

    print("\nRLGC RESIDUAL PHASE DIAGNOSTIC")
    print("=" * 65)

    print(f"R = {resistance} ohm/m")
    print(f"G = {conductance} S/m")
    print(f"Line length = {line_length} m")

    print(
        f"\n{'Frequency (MHz)':<22}"
        f"{'Phase difference (rad)':<25}"
    )

    for target_frequency in selected_frequencies:

        index = np.argmin(
            np.abs(frequencies - target_frequency)
        )

        print(
            f"{frequencies[index] / 1e6:<22.3f}"
            f"{phase_difference[index]:<25.10e}"
        )

    assert np.all(np.isfinite(phase_difference))



def test_rlgc_residual_phase_linear_fit_diagnostic():
    import numpy as np

    time_step = 0.1e-9

    fft_lengths = [
        524288,
        1048576,
        2097152,
        4194304
    ]

    line_length = 5.0
    inductance = 250e-9
    capacitance = 100e-12

    resistance = 50.0
    conductance = 0.0

    print("\nRLGC RESIDUAL PHASE CONVERGENCE")
    print("=" * 75)

    for fft_length in fft_lengths:

        frequencies = np.fft.rfftfreq(
            fft_length,
            d=time_step
        )

        omega = 2 * np.pi * frequencies

        gamma, alpha, beta = calculate_propagation_constant(
            frequencies,
            resistance,
            inductance,
            conductance,
            capacitance
        )

        transfer = np.exp(-gamma * line_length)

        expected_delay = line_length * np.sqrt(
            inductance * capacitance
        )

        residual_transfer = transfer * np.exp(
            1j * omega * expected_delay
        )

        # Calculate the real cepstrum.
        log_magnitude = np.log(
            np.maximum(np.abs(residual_transfer), 1e-300)
        )

        full_log_magnitude = np.concatenate((
            log_magnitude,
            log_magnitude[-2:0:-1]
        ))

        real_cepstrum = np.fft.ifft(
            full_log_magnitude
        ).real

        # Construct the minimum-phase cepstrum.
        minimum_phase_cepstrum = np.zeros_like(
            real_cepstrum
        )

        minimum_phase_cepstrum[0] = real_cepstrum[0]

        minimum_phase_cepstrum[1:fft_length // 2] = (
            2 * real_cepstrum[1:fft_length // 2]
        )

        minimum_phase_cepstrum[fft_length // 2] = (
            real_cepstrum[fft_length // 2]
        )

        # Reconstruct the minimum-phase transfer function.
        reconstructed_log_spectrum = np.fft.fft(
            minimum_phase_cepstrum
        )

        reconstructed_transfer = np.exp(
            reconstructed_log_spectrum[:fft_length // 2 + 1]
        )

        # Compare actual and reconstructed residual phase.
        actual_phase = np.unwrap(
            np.angle(residual_transfer)
        )

        reconstructed_phase = np.unwrap(
            np.angle(reconstructed_transfer)
        )

        phase_difference = (
            actual_phase - reconstructed_phase
        )

        phase_difference -= phase_difference[0]

        # Fit from 100 MHz to 2 GHz.
        mask = (
            (frequencies >= 100e6)
            & (frequencies <= 2e9)
        )

        fit_frequencies = frequencies[mask]
        fit_phase = phase_difference[mask]

        slope, intercept = np.polyfit(
            fit_frequencies,
            fit_phase,
            1
        )

        fitted_phase = (
            slope * fit_frequencies + intercept
        )

        # Calculate nonlinear phase error.
        nonlinear_phase = fit_phase - fitted_phase

        nonlinear_rms = np.sqrt(
            np.mean(nonlinear_phase ** 2)
        )

        nonlinear_max = np.max(
            np.abs(nonlinear_phase)
        )

        # Calculate R-squared.
        ss_res = np.sum(nonlinear_phase ** 2)

        ss_tot = np.sum(
            (fit_phase - np.mean(fit_phase)) ** 2
        )

        r_squared = 1 - ss_res / ss_tot

        # Convert phase slope into equivalent delay.
        equivalent_delay = -slope / (2 * np.pi)

        print(f"\nFFT length: {fft_length}")
        print("-" * 65)

        print(
            f"Equivalent delay: "
            f"{equivalent_delay * 1e12:.9f} ps"
        )

        print(
            f"R-squared: "
            f"{r_squared:.12f}"
        )

        print(
            f"RMS nonlinear error: "
            f"{nonlinear_rms:.12e} rad"
        )

        print(
            f"Maximum nonlinear error: "
            f"{nonlinear_max:.12e} rad"
        )

        assert np.isfinite(r_squared)
        assert np.isfinite(equivalent_delay)
        assert np.isfinite(nonlinear_rms)
        assert np.isfinite(nonlinear_max)


def test_rlgc_minimum_phase_bandwidth_convergence_diagnostic():
    import numpy as np

    time_step = 0.1e-9
    fft_length = 2097152

    line_length = 5.0
    inductance = 250e-9
    capacitance = 100e-12

    resistance = 50.0
    conductance = 0.0

    bandwidths = [
        0.5e9,
        1e9,
        2e9,
        3e9,
        4e9
    ]

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    omega = 2 * np.pi * frequencies

    gamma, alpha, beta = calculate_propagation_constant(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    transfer = np.exp(-gamma * line_length)

    expected_delay = line_length * np.sqrt(
        inductance * capacitance
    )

    residual_transfer = transfer * np.exp(
        1j * omega * expected_delay
    )

    frequency_resolution = frequencies[1] - frequencies[0]

    print("\nMINIMUM-PHASE BANDWIDTH CONVERGENCE")
    print("=" * 75)

    for bandwidth in bandwidths:

        # Select the available frequency bins up to this bandwidth.
        last_index = np.searchsorted(
            frequencies,
            bandwidth,
            side="right"
        ) - 1

        selected_frequencies = frequencies[:last_index + 1]

        selected_transfer = residual_transfer[:last_index + 1]

        # Construct an even-length spectrum from the selected
        # one-sided frequency response.
        effective_fft_length = 2 * last_index

        log_magnitude = np.log(
            np.maximum(np.abs(selected_transfer), 1e-300)
        )

        full_log_magnitude = np.concatenate((
            log_magnitude,
            log_magnitude[-2:0:-1]
        ))

        real_cepstrum = np.fft.ifft(
            full_log_magnitude
        ).real

        # Construct minimum-phase cepstrum.
        minimum_phase_cepstrum = np.zeros_like(
            real_cepstrum
        )

        minimum_phase_cepstrum[0] = real_cepstrum[0]

        minimum_phase_cepstrum[1:last_index] = (
            2 * real_cepstrum[1:last_index]
        )

        minimum_phase_cepstrum[last_index] = (
            real_cepstrum[last_index]
        )

        # Reconstruct the minimum-phase transfer function.
        reconstructed_log_spectrum = np.fft.fft(
            minimum_phase_cepstrum
        )

        reconstructed_transfer = np.exp(
            reconstructed_log_spectrum[:last_index + 1]
        )

        # Compare actual and reconstructed residual phase.
        actual_phase = np.unwrap(
            np.angle(selected_transfer)
        )

        reconstructed_phase = np.unwrap(
            np.angle(reconstructed_transfer)
        )

        phase_difference = (
            actual_phase - reconstructed_phase
        )

        phase_difference -= phase_difference[0]

        # Fit only from 100 MHz to the selected bandwidth.
        mask = (
            (selected_frequencies >= 100e6)
            & (selected_frequencies <= selected_frequencies[-1])
        )

        fit_frequencies = selected_frequencies[mask]
        fit_phase = phase_difference[mask]

        slope, intercept = np.polyfit(
            fit_frequencies,
            fit_phase,
            1
        )

        fitted_phase = (
            slope * fit_frequencies + intercept
        )

        nonlinear_phase = fit_phase - fitted_phase

        nonlinear_rms = np.sqrt(
            np.mean(nonlinear_phase ** 2)
        )

        nonlinear_max = np.max(
            np.abs(nonlinear_phase)
        )

        ss_res = np.sum(nonlinear_phase ** 2)

        ss_tot = np.sum(
            (fit_phase - np.mean(fit_phase)) ** 2
        )

        r_squared = 1 - ss_res / ss_tot

        equivalent_delay = -slope / (2 * np.pi)

        print(f"\nRequested bandwidth: {bandwidth / 1e9:.1f} GHz")
        print(f"Actual bandwidth: {selected_frequencies[-1] / 1e9:.6f} GHz")
        print(f"Effective FFT length: {effective_fft_length}")
        print("-" * 65)

        print(
            f"Equivalent delay: "
            f"{equivalent_delay * 1e12:.9f} ps"
        )

        print(f"R-squared: {r_squared:.12f}")

        print(
            f"RMS nonlinear error: "
            f"{nonlinear_rms:.12e} rad"
        )

        print(
            f"Maximum nonlinear error: "
            f"{nonlinear_max:.12e} rad"
        )

        assert len(fit_frequencies) > 10
        assert np.isfinite(r_squared)
        assert np.isfinite(equivalent_delay)
        assert np.isfinite(nonlinear_rms)
        assert np.isfinite(nonlinear_max)




def test_input_pulse_width_vs_output_duration_diagnostic():
    import numpy as np

    time_step = 0.1e-9

    fft_lengths = [
        1048576,
        2097152,
        4194304
    ]

    line_length = 5.0

    resistance = 50.0
    inductance = 250e-9
    conductance = 1e-6
    capacitance = 100e-12

    pulse_widths = [
        1e-9,
        2e-9,
        5e-9,
        10e-9
    ]

    pulse_center = 50e-9
    threshold = 1e-4

    nominal_delay = line_length * np.sqrt(
        inductance * capacitance
    )

    print("\nINPUT PULSE WIDTH VS OUTPUT DURATION")
    print("=" * 85)

    print(f"Line length: {line_length} m")
    print(f"Resistance: {resistance} ohm/m")
    print(f"Nominal propagation delay: {nominal_delay * 1e9:.2f} ns")
    print(f"Amplitude threshold: {threshold}")

    for fft_length in fft_lengths:

        time = np.arange(fft_length) * time_step

        frequencies = np.fft.rfftfreq(
            fft_length,
            d=time_step
        )

        gamma, alpha, beta = calculate_propagation_constant(
            frequencies,
            resistance,
            inductance,
            conductance,
            capacitance
        )

        transfer = calculate_propagation_transfer_function(
            gamma,
            line_length
        )

        print("\n" + "=" * 85)
        print(f"FFT LENGTH: {fft_length}")
        print(f"Observation window: {fft_length * time_step * 1e6:.3f} us")
        print("=" * 85)

        for pulse_width in pulse_widths:

            input_signal = np.exp(
                -0.5 * (
                    (time - pulse_center) / pulse_width
                ) ** 2
            )

            output_signal = np.fft.irfft(
                np.fft.rfft(input_signal) * transfer,
                n=fft_length
            )

            input_magnitude = np.abs(input_signal)
            output_magnitude = np.abs(output_signal)

            input_peak = np.max(input_magnitude)
            output_peak = np.max(output_magnitude)

            input_indices = np.where(
                input_magnitude > input_peak * threshold
            )[0]

            output_indices = np.where(
                output_magnitude > output_peak * threshold
            )[0]

            input_start = input_indices[0] * time_step
            input_end = input_indices[-1] * time_step

            output_start = output_indices[0] * time_step
            output_end = output_indices[-1] * time_step

            input_duration = input_end - input_start
            output_duration = output_end - output_start

            print(
                f"\nGaussian width: {pulse_width * 1e9:.2f} ns"
            )

            print(
                f"  Input duration:       {input_duration * 1e9:.2f} ns"
            )

            print(
                f"  Output duration:      {output_duration * 1e9:.2f} ns"
            )

            print(
                f"  Output start:         {output_start * 1e9:.2f} ns"
            )

            print(
                f"  Output end:           {output_end * 1e9:.2f} ns"
            )

            print(
                f"  Duration increase:    "
                f"{(output_duration - input_duration) * 1e9:.2f} ns"
            )

            print("  Tail inspection:")

            for target_time in [
                100e-9,
                500e-9,
                1e-6,
                2e-6,
                5e-6,
                10e-6,
                20e-6
            ]:

                index = round(target_time / time_step)

                if index < fft_length:

                    relative_amplitude = (
                        output_magnitude[index] / output_peak
                        if output_peak > 0 else 0
                    )

                    print(
                        f"    {target_time * 1e9:10.2f} ns : "
                        f"{relative_amplitude:.12e}"
                    )

            assert output_peak > 0
            assert output_indices[-1] < fft_length - 1


def test_frequency_domain_vs_impulse_response_convolution_diagnostic():
    import numpy as np

    time_step = 0.1e-9
    fft_length = 2097152

    line_length = 5.0

    resistance = 50.0
    inductance = 250e-9
    conductance = 1e-6
    capacitance = 100e-12

    pulse_width = 2e-9
    pulse_center = 50e-9

    time = np.arange(fft_length) * time_step

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    gamma, alpha, beta = calculate_propagation_constant(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    transfer = calculate_propagation_transfer_function(
        gamma,
        line_length
    )

    # Generate Gaussian input pulse.
    input_signal = np.exp(
        -0.5 * (
            (time - pulse_center) / pulse_width
        ) ** 2
    )

    # Method 1: Frequency-domain propagation.
    frequency_output = np.fft.irfft(
        np.fft.rfft(input_signal) * transfer,
        n=fft_length
    )

    # Generate channel impulse response.
    impulse_response = np.fft.irfft(
        transfer,
        n=fft_length
    )

    # Method 2: Time-domain convolution using FFT.
    convolution_output = np.fft.irfft(
        np.fft.rfft(input_signal)
        * np.fft.rfft(impulse_response),
        n=fft_length
    )

    # Compare both outputs.
    difference = frequency_output - convolution_output

    max_difference = np.max(np.abs(difference))

    reference_peak = np.max(np.abs(frequency_output))

    normalized_error = (
        max_difference / reference_peak
        if reference_peak > 0 else 0
    )

    rms_difference = np.sqrt(
        np.mean(difference ** 2)
    )

    normalized_rms_error = (
        rms_difference / reference_peak
        if reference_peak > 0 else 0
    )

    frequency_peak_index = np.argmax(
        np.abs(frequency_output)
    )

    convolution_peak_index = np.argmax(
        np.abs(convolution_output)
    )

    frequency_peak_time = (
        frequency_peak_index * time_step
    )

    convolution_peak_time = (
        convolution_peak_index * time_step
    )

    print("\nFREQUENCY DOMAIN VS IMPULSE RESPONSE CONVOLUTION")
    print("=" * 65)

    print(f"FFT length: {fft_length}")
    print(f"Line length: {line_length} m")
    print(f"Resistance: {resistance} ohm/m")
    print(f"Gaussian width: {pulse_width * 1e9:.2f} ns")

    print("\nPeak comparison:")
    print(
        f"Frequency-domain peak: "
        f"{frequency_output[frequency_peak_index]:.12e}"
    )
    print(
        f"Convolution peak:      "
        f"{convolution_output[convolution_peak_index]:.12e}"
    )

    print("\nPeak timing:")
    print(
        f"Frequency-domain: {frequency_peak_time * 1e9:.2f} ns"
    )
    print(
        f"Convolution:      {convolution_peak_time * 1e9:.2f} ns"
    )

    print("\nNumerical comparison:")
    print(f"Maximum difference:       {max_difference:.12e}")
    print(f"Normalized maximum error: {normalized_error:.12e}")
    print(f"Normalized RMS error:     {normalized_rms_error:.12e}")

    assert normalized_error < 1e-10


def test_estimate_impulse_response_duration_amplitude():
    from src.core.frequency_domain import (
        estimate_impulse_response_duration_amplitude
    )

    time_step = 1e-9
    fft_length = 1024

    # Create an impulse at sample zero.
    impulse = np.zeros(fft_length)
    impulse[0] = 1.0

    transfer = np.fft.rfft(impulse)

    duration = estimate_impulse_response_duration_amplitude(
        transfer,
        time_step
    )

    assert duration == time_step


def test_estimate_impulse_response_duration_amplitude_delayed():
    from src.core.frequency_domain import (
        estimate_impulse_response_duration_amplitude
    )

    time_step = 1e-9
    fft_length = 1024

    impulse = np.zeros(fft_length)
    impulse[100] = 1.0

    transfer = np.fft.rfft(impulse)

    duration = estimate_impulse_response_duration_amplitude(
        transfer,
        time_step
    )

    assert duration == 101 * time_step


def test_estimate_impulse_response_duration_amplitude_multiple_taps():
    from src.core.frequency_domain import (
        estimate_impulse_response_duration_amplitude
    )

    time_step = 1e-9
    fft_length = 1024

    impulse = np.zeros(fft_length)

    impulse[10] = 1.0
    impulse[50] = 0.5
    impulse[100] = 1e-3

    transfer = np.fft.rfft(impulse)

    duration = estimate_impulse_response_duration_amplitude(
        transfer,
        time_step,
        tolerance=1e-4
    )

    assert duration == 101 * time_step


def test_estimate_impulse_response_duration_amplitude_threshold():
    from src.core.frequency_domain import (
        estimate_impulse_response_duration_amplitude
    )

    time_step = 1e-9
    fft_length = 1024

    impulse = np.zeros(fft_length)

    impulse[10] = 1.0
    impulse[50] = 0.01
    impulse[100] = 0.001

    transfer = np.fft.rfft(impulse)

    duration = estimate_impulse_response_duration_amplitude(
        transfer,
        time_step,
        tolerance=1e-2
    )

    assert duration == 51 * time_step


def test_estimate_impulse_response_duration_amplitude_zero_response():
    from src.core.frequency_domain import (
        estimate_impulse_response_duration_amplitude
    )

    transfer = np.zeros(513, dtype=complex)

    duration = estimate_impulse_response_duration_amplitude(
        transfer,
        1e-9
    )

    assert duration == 0.0


def test_estimate_impulse_response_duration_amplitude_invalid_tolerance():
    from src.core.frequency_domain import (
        estimate_impulse_response_duration_amplitude
    )

    transfer = np.ones(513, dtype=complex)

    with pytest.raises(ValueError):
        estimate_impulse_response_duration_amplitude(
            transfer,
            1e-9,
            tolerance=0
        )

    with pytest.raises(ValueError):
        estimate_impulse_response_duration_amplitude(
            transfer,
            1e-9,
            tolerance=1.0
        )


def test_amplitude_duration_rlgc_validation_diagnostic():
    from src.core.frequency_domain import (
        calculate_propagation_constant,
        calculate_propagation_transfer_function,
        estimate_impulse_response_duration_amplitude
    )

    time_step = 0.1e-9

    fft_lengths = [
        524288,
        1048576,
        2097152,
        4194304
    ]

    line_lengths = [1.0, 5.0, 10.0]

    resistances = [5.0, 10.0, 20.0, 50.0]

    inductance = 250e-9
    capacitance = 100e-12
    conductance = 1e-6

    tolerance = 1e-4

    print("\nRLGC IMPULSE RESPONSE DURATION VALIDATION")
    print("=" * 75)

    for resistance in resistances:

        for line_length in line_lengths:

            print(
                f"\nResistance: {resistance:.1f} ohm/m | "
                f"Line length: {line_length:.1f} m"
            )

            durations = []

            for fft_length in fft_lengths:

                frequencies = np.fft.rfftfreq(
                    fft_length,
                    d=time_step
                )

                gamma, alpha, beta = calculate_propagation_constant(
                    frequencies,
                    resistance,
                    inductance,
                    conductance,
                    capacitance
                )

                transfer = calculate_propagation_transfer_function(
                    gamma,
                    line_length
                )

                duration = estimate_impulse_response_duration_amplitude(
                    transfer,
                    time_step,
                    tolerance
                )

                durations.append(duration)

                print(
                    f"  FFT {fft_length:>9}: "
                    f"{duration * 1e9:10.2f} ns"
                )

            relative_change = (
                abs(durations[-1] - durations[-2])
                / durations[-1]
                if durations[-1] > 0 else 0
            )

            print(
                f"  Final FFT-size change: "
                f"{relative_change * 100:.4f}%"
            )

def test_amplitude_duration_sampling_resolution_diagnostic():
    from src.core.frequency_domain import (
        calculate_propagation_constant,
        calculate_propagation_transfer_function,
        estimate_impulse_response_duration_amplitude
    )

    inductance = 250e-9
    capacitance = 100e-12
    conductance = 1e-6

    sampling_intervals = [0.1e-9, 0.05e-9, 0.025e-9]

    # Keep the physical observation window constant.
    observation_window = 2097152 * 0.1e-9

    threshold = 1e-4

    test_cases = [
        (10.0, 5.0),
        (50.0, 10.0)
    ]

    print("\nAMPLITUDE DURATION SAMPLING-RESOLUTION VALIDATION")
    print("=" * 75)

    for resistance, line_length in test_cases:

        durations = []

        print(
            f"\nResistance: {resistance} ohm/m | "
            f"Line length: {line_length} m"
        )

        for dt in sampling_intervals:

            fft_length = round(observation_window / dt)

            frequencies = np.fft.rfftfreq(
                fft_length,
                d=dt
            )

            gamma, _, _ = calculate_propagation_constant(
                frequencies,
                resistance,
                inductance,
                conductance,
                capacitance
            )

            transfer_function = calculate_propagation_transfer_function(
                gamma,
                line_length
            )

            duration = estimate_impulse_response_duration_amplitude(
                transfer_function,
                dt,
                tolerance=threshold
            )

            durations.append(duration)

            print(
                f"  dt={dt * 1e9:6.3f} ns | "
                f"FFT={fft_length:9d} | "
                f"Duration={duration * 1e9:10.2f} ns"
            )

        change = abs(durations[-1] - durations[-2])

        relative_change = (
            change / durations[-1] * 100
            if durations[-1] != 0 else 0
        )

        print(
            f"  Final sampling-resolution change: "
            f"{relative_change:.4f}%"
        )

def test_gaussian_pulse_sampling_resolution_diagnostic():
    from src.core.frequency_domain import (
        calculate_propagation_constant,
        calculate_propagation_transfer_function
    )

    inductance = 250e-9
    capacitance = 100e-12
    conductance = 1e-6

    sampling_intervals = [0.1e-9, 0.05e-9, 0.025e-9]

    observation_window = 2097152 * 0.1e-9

    pulse_center = 50e-9
    pulse_width = 2e-9
    threshold = 1e-4

    test_cases = [
        (10.0, 5.0),
        (50.0, 10.0)
    ]

    print("\nGAUSSIAN PULSE SAMPLING-RESOLUTION VALIDATION")
    print("=" * 75)

    for resistance, line_length in test_cases:

        print(
            f"\nResistance: {resistance} ohm/m | "
            f"Line length: {line_length} m"
        )

        for dt in sampling_intervals:

            fft_length = round(observation_window / dt)

            time = np.arange(fft_length) * dt

            input_signal = np.exp(
                -0.5 * ((time - pulse_center) / pulse_width) ** 2
            )

            frequencies = np.fft.rfftfreq(
                fft_length,
                d=dt
            )

            gamma, _, _ = calculate_propagation_constant(
                frequencies,
                resistance,
                inductance,
                conductance,
                capacitance
            )

            transfer_function = calculate_propagation_transfer_function(
                gamma,
                line_length
            )

            input_spectrum = np.fft.rfft(input_signal)

            output_signal = np.fft.irfft(
                input_spectrum * transfer_function,
                n=fft_length
            )

            input_peak = np.max(np.abs(input_signal))
            output_peak = np.max(np.abs(output_signal))

            input_indices = np.where(
                np.abs(input_signal) > input_peak * threshold
            )[0]

            output_indices = np.where(
                np.abs(output_signal) > output_peak * threshold
            )[0]

            input_start = input_indices[0] * dt
            input_end = input_indices[-1] * dt

            output_start = output_indices[0] * dt
            output_end = output_indices[-1] * dt

            input_duration = input_end - input_start
            output_duration = output_end - output_start

            print(
                f"\n  dt: {dt * 1e9:.3f} ns | "
                f"FFT: {fft_length}"
            )

            print(
                f"  Input duration:  {input_duration * 1e9:.2f} ns"
            )

            print(
                f"  Output duration: {output_duration * 1e9:.2f} ns"
            )

            print(
                f"  Output start:    {output_start * 1e9:.2f} ns"
            )

            print(
                f"  Output end:      {output_end * 1e9:.2f} ns"
            )

            print(
                f"  Output peak:     {output_peak:.8f}"
            )

def test_gaussian_output_tail_and_wraparound_diagnostic():
    from src.core.frequency_domain import (
        calculate_propagation_constant,
        calculate_propagation_transfer_function
    )

    inductance = 250e-9
    capacitance = 100e-12
    conductance = 1e-6

    dt = 0.1e-9
    fft_length = 2097152

    observation_window = fft_length * dt

    pulse_center = 50e-9
    pulse_width = 2e-9

    test_cases = [
        (10.0, 5.0),
        (50.0, 10.0)
    ]

    print("\nGAUSSIAN OUTPUT TAIL AND WRAPAROUND VALIDATION")
    print("=" * 75)

    time = np.arange(fft_length) * dt

    input_signal = np.exp(
        -0.5 * ((time - pulse_center) / pulse_width) ** 2
    )

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=dt
    )

    for resistance, line_length in test_cases:

        gamma, _, _ = calculate_propagation_constant(
            frequencies,
            resistance,
            inductance,
            conductance,
            capacitance
        )

        transfer_function = calculate_propagation_transfer_function(
            gamma,
            line_length
        )

        output_signal = np.fft.irfft(
            np.fft.rfft(input_signal) * transfer_function,
            n=fft_length
        )

        peak = np.max(np.abs(output_signal))

        first_region = output_signal[:fft_length // 100]
        last_region = output_signal[-(fft_length // 100):]
        last_ten_percent = output_signal[-(fft_length // 10):]

        first_max = np.max(np.abs(first_region))
        last_max = np.max(np.abs(last_region))
        last_ten_max = np.max(np.abs(last_ten_percent))

        print(
            f"\nResistance: {resistance} ohm/m | "
            f"Line length: {line_length} m"
        )

        print(f"Observation window: {observation_window * 1e6:.3f} us")
        print(f"Output peak: {peak:.10e}")

        print(
            f"First 1% maximum / peak: "
            f"{first_max / peak:.10e}"
        )

        print(
            f"Last 1% maximum / peak: "
            f"{last_max / peak:.10e}"
        )

        print(
            f"Last 10% maximum / peak: "
            f"{last_ten_max / peak:.10e}"
        )

        print("\nOutput amplitude near the end:")

        for percentage in [50, 75, 90, 95, 99, 99.9, 100]:

            index = min(
                int((percentage / 100) * (fft_length - 1)),
                fft_length - 1
            )

            print(
                f"  {percentage:5.1f}% "
                f"({time[index] * 1e6:10.3f} us): "
                f"{output_signal[index]: .10e}"
            )

        print("\nOutput amplitude near the beginning:")

        for sample_time in [0, 10, 20, 40, 60]:

            index = round(sample_time * 1e-9 / dt)

            print(
                f"  {sample_time:5.1f} ns: "
                f"{output_signal[index]: .10e}"
            )


def test_analyze_signal_propagation_returns_waveform_and_duration():
    from src.core.frequency_domain import analyze_signal_propagation

    dt = 0.1e-9
    time = np.arange(500) * dt

    signal = np.exp(
        -0.5 * ((time - 15e-9) / 2e-9) ** 2
    )

    output_signal, output_duration = analyze_signal_propagation(
        signal=signal,
        time_step=dt,
        R=10,
        L=250e-9,
        G=1e-6,
        C=100e-12,
        distance=5
    )

    assert output_signal.ndim == 1
    assert len(output_signal) >= len(signal)
    assert output_duration > 0


def test_analyze_signal_propagation_matches_direct_estimate():
    from src.core.frequency_domain import analyze_signal_propagation
    from src.core.analysis import estimate_signal_duration

    dt = 0.1e-9
    time = np.arange(500) * dt

    signal = np.exp(
        -0.5 * ((time - 15e-9) / 2e-9) ** 2
    )

    output_signal, output_duration = analyze_signal_propagation(
        signal, dt, 10, 250e-9, 1e-6, 100e-12, 5
    )

    expected_duration = estimate_signal_duration(
        output_signal, dt
    )

    assert output_duration == expected_duration


def test_analyze_signal_propagation_zero_distance():
    from src.core.frequency_domain import analyze_signal_propagation

    dt = 0.1e-9
    signal = np.array([0, 1, 2, 1, 0], dtype=float)

    output_signal, output_duration = analyze_signal_propagation(
        signal, dt, 10, 250e-9, 1e-6, 100e-12, 0
    )

    assert np.allclose(output_signal[:len(signal)], signal)
    assert output_duration == 2 * dt






def test_signal_duration_vs_line_parameters_diagnostic():
    from src.core.frequency_domain import analyze_signal_propagation
    from src.core.analysis import estimate_signal_duration

    time_step = 0.1e-9

    observation_windows = [
        51.2e-6,
        102.4e-6,
        204.8e-6
    ]

    inductance = 250e-9
    capacitance = 100e-12
    conductance = 1e-6

    tolerance = 1e-4

    test_cases = [
        (20, 10),
        (50, 5)
    ]

    for resistance, length in test_cases:

        print(
            f"\n{'=' * 65}"
            f"\nR = {resistance} ohm/m | Length = {length} m"
            f"\n{'=' * 65}"
        )

        for observation_window in observation_windows:

            sample_count = round(observation_window / time_step)
            time = np.arange(sample_count) * time_step

            # Gaussian pulse
            gaussian = np.exp(
                -0.5 * ((time - 15e-9) / 2e-9) ** 2
            )

            # Rectangular pulse
            rectangular = np.zeros(sample_count)
            rectangular[
                (time >= 13e-9) & (time <= 17e-9)
            ] = 1.0

            # Damped sinusoidal burst
            burst_start = 13e-9
            burst_duration = 10e-9
            burst_frequency = 500e6
            decay_time = 3e-9

            burst = np.zeros(sample_count)

            burst_mask = (
                (time >= burst_start) &
                (time <= burst_start + burst_duration)
            )

            burst_time = time[burst_mask] - burst_start

            burst[burst_mask] = (
                np.exp(-burst_time / decay_time) *
                np.sin(2 * np.pi * burst_frequency * burst_time)
            )

            waveforms = [
                ("Gaussian", gaussian),
                ("Rectangular", rectangular),
                ("Damped sinusoidal", burst)
            ]

            print(
                f"\nObservation window: "
                f"{observation_window * 1e6:.1f} us"
            )

            for waveform_name, signal in waveforms:

                input_duration = estimate_signal_duration(
                    signal,
                    time_step,
                    tolerance=tolerance
                )

                output_signal, output_duration = analyze_signal_propagation(
                    signal=signal,
                    time_step=time_step,
                    R=resistance,
                    L=inductance,
                    G=conductance,
                    C=capacitance,
                    distance=length,
                    tolerance=tolerance,
                    padding_factor=1
                )

                print(
                    f"\n  Waveform: {waveform_name}"
                    f"\n  Input duration:  {input_duration * 1e9:.2f} ns"
                    f"\n  Output duration: {output_duration * 1e9:.2f} ns"
                    f"\n  Output peak:     "
                    f"{np.max(np.abs(output_signal)):.8f}"
                )


def test_analyze_signal_propagation_with_constant_baseline():
    time_step = 0.1e-9
    time = np.arange(500) * time_step

    signal = np.exp(-0.5 * ((time - 15e-9) / 2e-9) ** 2)
    signal_with_baseline = signal + 0.1

    _, duration_without_correction = analyze_signal_propagation(
        signal=signal_with_baseline,
        time_step=time_step,
        R=0,
        L=250e-9,
        G=0,
        C=100e-12,
        distance=0,
        padding_factor=1
    )

    _, duration_with_correction = analyze_signal_propagation(
        signal=signal_with_baseline,
        time_step=time_step,
        R=0,
        L=250e-9,
        G=0,
        C=100e-12,
        distance=0,
        padding_factor=1,
        baseline=0.1
    )

    assert duration_with_correction < duration_without_correction
    assert duration_with_correction == pytest.approx(17e-9)


def test_analyze_signal_propagation_with_varying_baseline():
    time_step = 0.1e-9
    time = np.arange(500) * time_step

    baseline = 0.05 + 0.001 * np.arange(500)
    signal = np.exp(-0.5 * ((time - 15e-9) / 2e-9) ** 2)
    signal_with_baseline = signal + baseline

    _, duration = analyze_signal_propagation(
        signal=signal_with_baseline,
        time_step=time_step,
        R=0,
        L=250e-9,
        G=0,
        C=100e-12,
        distance=0,
        padding_factor=1,
        baseline=baseline
    )

    assert duration == pytest.approx(17e-9)
