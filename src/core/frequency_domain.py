
import numpy as np


def generate_frequency_bins(time_steps, time_step):

    if time_steps < 2:
        raise ValueError("Time steps must be at least 2.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be positive and finite.")

    frequencies = np.fft.fftfreq(
        time_steps,
        d=time_step
    )

    return frequencies


def calculate_propagation_constant(
    frequencies,
    resistance,
    inductance,
    conductance,
    capacitance
):

    parameters = [
        resistance,
        inductance,
        conductance,
        capacitance
    ]

    if not all(np.isfinite(value) for value in parameters):
        raise ValueError("Line parameters must be finite.")

    if resistance < 0 or conductance < 0:
        raise ValueError("Resistance and conductance cannot be negative.")

    if inductance <= 0 or capacitance <= 0:
        raise ValueError("Inductance and capacitance must be positive.")

    frequencies = np.asarray(frequencies)

    if not np.all(np.isfinite(frequencies)):
        raise ValueError("Frequencies must be finite.")

    if np.iscomplexobj(frequencies):
        raise ValueError("Frequencies must be real.")

    omega = 2 * np.pi * frequencies

    series_impedance = (
        resistance + 1j * omega * inductance
    )

    shunt_admittance = (
        conductance + 1j * omega * capacitance
    )

    propagation_constant = np.sqrt(
        series_impedance * shunt_admittance
    )

    # Ensure non-negative attenuation
    propagation_constant = np.where(
        propagation_constant.real < 0,
        -propagation_constant,
        propagation_constant
    )

    attenuation_constant = propagation_constant.real
    phase_constant = propagation_constant.imag

    return (
        propagation_constant,
        attenuation_constant,
        phase_constant
    )

def calculate_characteristic_impedance(
    frequencies,
    resistance,
    inductance,
    conductance,
    capacitance
):

    parameters = [
        resistance,
        inductance,
        conductance,
        capacitance
    ]

    if not all(np.isfinite(value) for value in parameters):
        raise ValueError("Line parameters must be finite.")

    if resistance < 0 or conductance < 0:
        raise ValueError("Resistance and conductance cannot be negative.")

    if inductance <= 0 or capacitance <= 0:
        raise ValueError("Inductance and capacitance must be positive.")

    frequencies = np.asarray(frequencies)

    if not np.all(np.isfinite(frequencies)):
        raise ValueError("Frequencies must be finite.")

    if np.iscomplexobj(frequencies):
        raise ValueError("Frequencies must be real.")

    omega = 2 * np.pi * frequencies

    series_impedance = (
        resistance + 1j * omega * inductance
    )

    shunt_admittance = (
        conductance + 1j * omega * capacitance
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        characteristic_impedance = np.sqrt(
            series_impedance / shunt_admittance
        )

    # Select the physical square-root branch.
    characteristic_impedance = np.where(
        characteristic_impedance.real < 0,
        -characteristic_impedance,
        characteristic_impedance
    )

    # Handle the DC frequency explicitly.
    dc_indices = frequencies == 0

    if conductance > 0:
        characteristic_impedance = np.where(
            dc_indices,
            np.sqrt(resistance / conductance),
            characteristic_impedance
        )

    elif resistance == 0:
        # Lossless line: use the continuous limiting value.
        characteristic_impedance = np.where(
            dc_indices,
            np.sqrt(inductance / capacitance),
            characteristic_impedance
        )

    else:
        # R > 0 and G = 0: the DC impedance is unbounded.
        characteristic_impedance = np.where(
            dc_indices,
            complex(np.inf, 0),
            characteristic_impedance
        )

    return characteristic_impedance


def calculate_propagation_transfer_function(
    propagation_constant,
    distance
):

    if not np.isfinite(distance) or distance < 0:
        raise ValueError("Distance must be finite and non-negative.")

    propagation_constant = np.asarray(propagation_constant)

    if not np.all(np.isfinite(propagation_constant)):
        raise ValueError("Propagation constant values must be finite.")

    transfer_function = np.exp(
        -propagation_constant * distance
    )

    return transfer_function


def propagate_signal(
    signal,
    time_step,
    resistance,
    inductance,
    conductance,
    capacitance,
    distance,
    padding_factor=4
):

    signal = np.asarray(signal)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least 2 samples.")

    if np.iscomplexobj(signal):
        raise ValueError("Input signal must be real-valued.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal values must be finite.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be positive and finite.")

    if not isinstance(padding_factor, (int, np.integer)):
        raise ValueError("Padding factor must be an integer.")

    if padding_factor < 1:
        raise ValueError("Padding factor must be at least 1.")

    if not np.isfinite(distance) or distance < 0:
        raise ValueError("Distance must be finite and non-negative.")

    # Zero-pad the signal to reduce circular wraparound.
    fft_length = len(signal) * padding_factor

    padded_signal = np.pad(
        signal,
        (0, fft_length - len(signal))
    )

    # Generate the non-negative frequency bins.
    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    # Calculate the propagation constant.
    propagation_constant, _, _ = calculate_propagation_constant(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    # Calculate the propagation transfer function.
    transfer_function = calculate_propagation_transfer_function(
        propagation_constant,
        distance
    )

    # Transform the signal into the frequency domain.
    input_spectrum = np.fft.rfft(padded_signal)

    # Apply the transfer function.
    output_spectrum = input_spectrum * transfer_function

    # Reconstruct the propagated time-domain signal.
    output_signal = np.fft.irfft(
        output_spectrum,
        n=fft_length
    )

    return output_signal

def calculate_frequency_dependent_reflection(
    frequencies,
    termination_impedance,
    resistance,
    inductance,
    conductance,
    capacitance
):

    if np.isnan(termination_impedance) or termination_impedance < 0:
        raise ValueError("Termination impedance must be non-negative.")

    characteristic_impedance = calculate_characteristic_impedance(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    if np.isinf(termination_impedance):
        return np.ones_like(characteristic_impedance)

    reflection_coefficient = (
        termination_impedance - characteristic_impedance
    ) / (
        termination_impedance + characteristic_impedance
    )

    return reflection_coefficient


def calculate_load_reflection(
    frequencies,
    load_impedance,
    resistance,
    inductance,
    conductance,
    capacitance
):

    return calculate_frequency_dependent_reflection(
        frequencies,
        load_impedance,
        resistance,
        inductance,
        conductance,
        capacitance
    )


def calculate_source_reflection(
    frequencies,
    source_impedance,
    resistance,
    inductance,
    conductance,
    capacitance
):

    return calculate_frequency_dependent_reflection(
        frequencies,
        source_impedance,
        resistance,
        inductance,
        conductance,
        capacitance
    )

def reflect_signal(
    signal,
    time_step,
    reflection_coefficient,
    padding_factor=4
):

    signal = np.asarray(signal)
    reflection_coefficient = np.asarray(reflection_coefficient)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least 2 samples.")

    if np.iscomplexobj(signal):
        raise ValueError("Input signal must be real-valued.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal values must be finite.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be positive and finite.")

    if not isinstance(padding_factor, (int, np.integer)):
        raise ValueError("Padding factor must be an integer.")

    if padding_factor < 1:
        raise ValueError("Padding factor must be at least 1.")

    fft_length = len(signal) * padding_factor

    padded_signal = np.pad(
        signal,
        (0, fft_length - len(signal))
    )

    expected_bins = fft_length // 2 + 1

    if reflection_coefficient.shape != (expected_bins,):
        raise ValueError("Reflection coefficient has incorrect dimensions.")

    if not np.all(np.isfinite(reflection_coefficient)):
        raise ValueError("Reflection coefficient values must be finite.")

    input_spectrum = np.fft.rfft(padded_signal)

    reflected_spectrum = (
        input_spectrum * reflection_coefficient
    )

    reflected_signal = np.fft.irfft(
        reflected_spectrum,
        n=fft_length
    )

    return reflected_signal


def calculate_load_reflection_at_source(
    signal,
    time_step,
    resistance,
    inductance,
    conductance,
    capacitance,
    line_length,
    load_impedance,
    padding_factor=4
):
    """
    Calculate the load-reflected signal returning to the source.

    The signal undergoes forward propagation, load reflection,
    and reverse propagation along the transmission line.

    Returns the reflected signal over the padded time window.
    """

    signal = np.asarray(signal)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least two samples.")

    if not np.isrealobj(signal) or not np.all(np.isfinite(signal)):
        raise ValueError("Signal must contain finite real values.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be positive and finite.")

    if not isinstance(padding_factor, (int, np.integer)) or isinstance(padding_factor, (bool, np.bool_)) or padding_factor < 1:
        raise ValueError("Padding factor must be an integer greater than or equal to 1.")

    if not np.isfinite(line_length) or line_length <= 0:
        raise ValueError("Line length must be positive and finite.")

    # Zero-pad the signal to provide room for the reflected waveform.
    fft_length = len(signal) * padding_factor
    padded_signal = np.zeros(fft_length)
    padded_signal[:len(signal)] = signal

    # Calculate the frequency bins.
    frequencies = np.fft.rfftfreq(fft_length, time_step)

    # Calculate the propagation constant.
    gamma, _, _ = calculate_propagation_constant(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    # Calculate the frequency-dependent load reflection coefficient.
    reflection_coefficient = calculate_frequency_dependent_reflection(
        frequencies,
        load_impedance,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    # Calculate the round-trip propagation transfer function.
    round_trip_transfer = calculate_propagation_transfer_function(
        gamma,
        2 * line_length
    )

    # Apply load reflection and round-trip propagation in the frequency domain.
    signal_spectrum = np.fft.rfft(padded_signal)

    reflected_spectrum = (
        signal_spectrum
        * reflection_coefficient
        * round_trip_transfer
    )

    # Convert the reflected signal back into the time domain.
    reflected_signal = np.fft.irfft(
        reflected_spectrum,
        n=fft_length
    )

    return reflected_signal


def calculate_source_reflection_signal(
    signal,
    time_step,
    resistance,
    inductance,
    conductance,
    capacitance,
    source_impedance,
    padding_factor=4
):
    """
    Calculate the signal reflected by the source termination.

    The input signal represents a wave arriving at the source.
    The output represents the portion reflected back into the line.
    """

    signal = np.asarray(signal)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least two samples.")

    if not np.isrealobj(signal) or not np.all(np.isfinite(signal)):
        raise ValueError("Signal must contain finite real values.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be positive and finite.")

    if not isinstance(padding_factor, (int, np.integer)) or isinstance(padding_factor, (bool, np.bool_)) or padding_factor < 1:
        raise ValueError("Padding factor must be an integer greater than or equal to 1.")

    # Zero-pad the signal.
    fft_length = len(signal) * padding_factor
    padded_signal = np.zeros(fft_length)
    padded_signal[:len(signal)] = signal

    # Calculate the frequency bins.
    frequencies = np.fft.rfftfreq(fft_length, time_step)

    # Calculate the source reflection coefficient.
    source_reflection = calculate_frequency_dependent_reflection(
        frequencies,
        source_impedance,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    # Apply the frequency-dependent source reflection.
    reflected_signal = reflect_signal(
        padded_signal,
        time_step,
        source_reflection,
        padding_factor=1
    )

    return reflected_signal


def propagate_reflected_signal(
    signal,
    time_step,
    resistance,
    inductance,
    conductance,
    capacitance,
    line_length,
    padding_factor=4
):
    """
    Propagate a reflected signal through the transmission line.

    The input signal is a wave leaving the source and travelling
    towards the load.
    """

    return propagate_signal(
        signal,
        time_step,
        resistance,
        inductance,
        conductance,
        capacitance,
        line_length,
        padding_factor
    )


def simulate_lossy_reflections(
    signal,
    time_step,
    resistance,
    inductance,
    conductance,
    capacitance,
    line_length,
    load_impedance,
    source_impedance,
    max_reflections=5,
    padding_factor=8
):
    """
    Simulate repeated reflections on a lossy transmission line.

    Uses one fixed FFT window for all propagation and reflection
    operations to preserve frequency-bin and time alignment.

    max_reflections specifies the number of load reflections
    to simulate. Each load reflection is followed by a source
    reflection.
    """

    signal = np.asarray(signal)

    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError("Signal must be a 1D array with at least 2 samples.")

    if not np.isrealobj(signal) or not np.all(np.isfinite(signal)):
        raise ValueError("Signal must contain finite real values.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be positive and finite.")

    if not np.isfinite(line_length) or line_length <= 0:
        raise ValueError("Line length must be positive and finite.")

    if not isinstance(max_reflections, (int, np.integer)) or isinstance(max_reflections, (bool, np.bool_)) or max_reflections < 0:
        raise ValueError("Maximum reflections must be a non-negative integer.")

    if not isinstance(padding_factor, (int, np.integer)) or isinstance(padding_factor, (bool, np.bool_)) or padding_factor < 1:
        raise ValueError("Padding factor must be an integer greater than or equal to 1.")

    # Estimate the propagation velocity.
    propagation_velocity = 1 / np.sqrt(
        inductance * capacitance
    )

    # Estimate the time required for the latest source reflection
    # to return after max_reflections round trips.
    maximum_reflection_delay = (
        2 * max_reflections * line_length
        / propagation_velocity
    )

    # Include the input signal duration.
    required_duration = (
        len(signal) * time_step
        + maximum_reflection_delay
    )

    required_samples = int(
        np.ceil(required_duration / time_step)
    ) + 1

    # Retain the requested padding as a minimum.
    minimum_fft_length = len(signal) * padding_factor

    # Use the next power of two for efficient FFT processing.
    target_length = max(
        minimum_fft_length,
        required_samples
    )

    fft_length = 1 << (target_length - 1).bit_length()

    padded_signal = np.zeros(fft_length)
    padded_signal[:len(signal)] = signal

    frequencies = np.fft.rfftfreq(
        fft_length,
        d=time_step
    )

    # Calculate the propagation constant and transfer function.
    gamma, _, _ = calculate_propagation_constant(
        frequencies,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    propagation_transfer = calculate_propagation_transfer_function(
        gamma,
        line_length
    )

    # Calculate frequency-dependent boundary reflection coefficients.
    load_reflection = calculate_load_reflection(
        frequencies,
        load_impedance,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    source_reflection = calculate_source_reflection(
        frequencies,
        source_impedance,
        resistance,
        inductance,
        conductance,
        capacitance
    )

    # Begin with the incident wave leaving the source.
    current_spectrum = np.fft.rfft(padded_signal)

    load_reflections = []
    source_reflections = []

    for _ in range(max_reflections):

        # Propagate from source to load.
        incident_at_load = (
            current_spectrum * propagation_transfer
        )

        # Reflect at the load.
        reflected_at_load = (
            incident_at_load * load_reflection
        )

        # Propagate from load back to source.
        arrived_at_source = (
            reflected_at_load * propagation_transfer
        )

        # Reflect at the source.
        reflected_at_source = (
            arrived_at_source * source_reflection
        )

        # Store the individual reflected waveforms.
        load_reflections.append(
            np.fft.irfft(reflected_at_load, n=fft_length)
        )

        source_reflections.append(
            np.fft.irfft(reflected_at_source, n=fft_length)
        )

        # The source-reflected wave becomes the next outgoing wave.
        current_spectrum = reflected_at_source

    return {
        "load_reflections": load_reflections,
        "source_reflections": source_reflections,
        "time_step": time_step,
        "fft_length": fft_length
    }

def estimate_impulse_response_duration(
    transfer_function,
    time_step,
    tolerance=1e-6
):
    """
    Estimate the significant duration of an impulse response.

    The duration is determined by finding when the remaining
    impulse-response energy falls below the specified tolerance.
    """

    transfer_function = np.asarray(transfer_function)

    if transfer_function.ndim != 1 or len(transfer_function) < 2:
        raise ValueError(
            "Transfer function must be a 1D array with at least 2 samples."
        )

    if not np.all(np.isfinite(transfer_function)):
        raise ValueError(
            "Transfer function must contain finite values."
        )

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError(
            "Time step must be positive and finite."
        )

    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError(
            "Tolerance must be between 0 and 1."
        )

    impulse_response = np.fft.irfft(transfer_function)

    energy = np.abs(impulse_response) ** 2
    total_energy = np.sum(energy)

    if total_energy == 0:
        return 0.0

    remaining_energy = np.cumsum(energy[::-1])[::-1]
    remaining_energy_ratio = remaining_energy / total_energy

    significant_indices = np.where(
        remaining_energy_ratio > tolerance
    )[0]

    if len(significant_indices) == 0:
        return 0.0

    last_significant_index = significant_indices[-1]

    return (last_significant_index + 1) * time_step


def estimate_impulse_response_duration_amplitude(
    transfer_function,
    time_step,
    tolerance=1e-4
):
    """
    Estimate impulse response duration using a relative amplitude threshold.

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
    float
        Estimated impulse response duration in seconds.
    """

    transfer_function = np.asarray(transfer_function)

    if transfer_function.ndim != 1:
        raise ValueError("Transfer function must be one-dimensional.")

    if len(transfer_function) < 2:
        raise ValueError("Transfer function must contain at least two samples.")

    if not np.all(np.isfinite(transfer_function)):
        raise ValueError("Transfer function must contain finite values.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be finite and positive.")

    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("Tolerance must be between 0 and 1.")

    # Recover the impulse response.
    impulse_response = np.fft.irfft(transfer_function)

    magnitude = np.abs(impulse_response)

    peak_amplitude = np.max(magnitude)

    # Handle a zero-valued impulse response.
    if peak_amplitude == 0:
        return 0.0

    # Find samples exceeding the relative amplitude threshold.
    threshold = peak_amplitude * tolerance

    significant_indices = np.where(
        magnitude > threshold
    )[0]

    if len(significant_indices) == 0:
        return 0.0

    last_significant_index = significant_indices[-1]

    # Convert the final significant sample index into duration.
    duration = (last_significant_index + 1) * time_step

    return duration




def analyze_signal_propagation(
    signal,
    time_step,
    R,
    L,
    G,
    C,
    distance,
    tolerance=1e-4,
    padding_factor=8,
    baseline=None
):
    """
    Propagate a signal through a transmission line and estimate
    its effective duration.

    Parameters
    ----------
    signal : array-like
        Input time-domain signal.
    time_step : float
        Time interval between consecutive samples, in seconds.
    R : float
        Series resistance per unit length, in ohms per metre.
    L : float
        Series inductance per unit length, in henries per metre.
    G : float
        Shunt conductance per unit length, in siemens per metre.
    C : float
        Shunt capacitance per unit length, in farads per metre.
    distance : float
        Propagation distance along the transmission line, in metres.
    tolerance : float, optional
        Relative amplitude threshold used for estimating signal
        duration. Defaults to 1e-4.
    padding_factor : int, optional
        Zero-padding factor used during frequency-domain propagation.
        Defaults to 8.
    baseline : float or array-like, optional
        Baseline of the output signal to subtract before estimating
        its duration. Can be a scalar or a 1D array matching the
        output signal shape. Defaults to None.

    Returns
    -------
    output_signal : numpy.ndarray
        Propagated time-domain signal.
    output_duration : float
        Estimated effective signal duration, in seconds.

    Notes
    -----
    The duration is estimated using a relative amplitude threshold.
    It represents the effective duration of the propagated waveform,
    not necessarily its exact physical duration.
    """

    from src.core.analysis import estimate_signal_duration

    output_signal = propagate_signal(
        signal=signal,
        time_step=time_step,
        resistance=R,
        inductance=L,
        conductance=G,
        capacitance=C,
        distance=distance,
        padding_factor=padding_factor
    )

    output_duration = estimate_signal_duration(
        output_signal,
        time_step,
        tolerance=tolerance,
        baseline=baseline
    )

    return output_signal, output_duration
