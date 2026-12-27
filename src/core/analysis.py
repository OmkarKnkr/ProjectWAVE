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

def estimate_signal_duration(
    signal,
    time_step,
    tolerance=1e-4,
    baseline=None
):
    signal = np.asarray(signal)

    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Signal must be a non-empty 1D array.")

    if not np.isrealobj(signal) or not np.all(np.isfinite(signal)):
        raise ValueError("Signal must contain finite real values.")

    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("Time step must be finite and positive.")

    if not np.isfinite(tolerance) or not 0 < tolerance < 1:
        raise ValueError("Tolerance must be between 0 and 1.")

    if baseline is not None:
        baseline = np.asarray(baseline)

        if not np.isrealobj(baseline) or not np.all(np.isfinite(baseline)):
            raise ValueError("Baseline must contain finite real values.")

        if baseline.ndim > 1:
            raise ValueError("Baseline must be a scalar or 1D array.")

        if baseline.ndim == 1 and baseline.shape != signal.shape:
            raise ValueError("Baseline array must match signal shape.")

        signal = signal - baseline

    magnitude = np.abs(signal)

    peak_amplitude = np.max(magnitude)

    if peak_amplitude == 0:
        return 0.0

    threshold = peak_amplitude * tolerance

    significant_indices = np.where(magnitude > threshold)[0]

    if significant_indices.size == 0:
        return 0.0

    first_index = significant_indices[0]
    last_index = significant_indices[-1]

    return (last_index - first_index) * time_step
