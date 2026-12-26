import math
import numpy as np

def calculate_vswr(reflection_coefficient):
    if not math.isfinite(reflection_coefficient):
        raise ValueError("Reflection coefficient must be finite.")
    
    if abs(reflection_coefficient) == 1:
        return math.inf

    elif abs(reflection_coefficient) > 1:
        raise ValueError("Reflection coefficient magnitude cannot exceed 1.")

    return (1 + abs(reflection_coefficient)) / (1 - abs(reflection_coefficient))

def calculate_return_loss(reflection_coefficient):
    if not math.isfinite(reflection_coefficient):
        raise ValueError("Reflection coefficient must be finite.")

    if abs(reflection_coefficient) == 0:
        return math.inf

    elif abs(reflection_coefficient) == 1:
        return 0.0

    elif abs(reflection_coefficient) > 1:
        raise ValueError("Reflection coefficient magnitude cannot exceed 1.")

    return -20 * math.log10(abs(reflection_coefficient))

def calculate_reflected_voltage(incident_voltage, reflection_coefficient):

    if not math.isfinite(incident_voltage):
        raise ValueError("Incident voltage must be finite.")

    if not math.isfinite(reflection_coefficient):
        raise ValueError("Reflection coefficient must be finite.")

    if abs(reflection_coefficient) > 1:
        raise ValueError("Reflection coefficient magnitude cannot exceed 1.")

    return incident_voltage * reflection_coefficient

def calculate_load_voltage(incident_voltage, reflection_coefficient):

    if not math.isfinite(incident_voltage):
        raise ValueError("Incident voltage must be finite.")

    if not math.isfinite(reflection_coefficient):
        raise ValueError("Reflection coefficient must be finite.")

    if abs(reflection_coefficient) > 1:
        raise ValueError("Reflection coefficient magnitude cannot exceed 1.")

    return incident_voltage * (1 + reflection_coefficient)


def estimate_signal_duration(signal, time_step, tolerance=1e-4):
    """
    Estimate the effective duration of a signal using a relative
    amplitude threshold.

    Parameters
    ----------
    signal : array_like
        One-dimensional real-valued input signal.
    time_step : float
        Time interval between consecutive samples, in seconds.
    tolerance : float
        Relative amplitude threshold with respect to the signal peak.

    Returns
    -------
    float
        Effective signal duration in seconds.
    """

    signal = np.asarray(signal)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Signal must be a non-empty one-dimensional array.")

    if not np.isrealobj(signal) or not np.all(np.isfinite(signal)):
        raise ValueError("Signal must contain finite real values.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be finite and positive.")

    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("Tolerance must be between 0 and 1.")

    amplitude = np.abs(signal)
    peak_amplitude = np.max(amplitude)

    if peak_amplitude == 0:
        return 0.0

    significant_indices = np.flatnonzero(
        amplitude > peak_amplitude * tolerance
    )

    first_index = significant_indices[0]
    last_index = significant_indices[-1]

    duration = (last_index - first_index) * time_step

    return duration
