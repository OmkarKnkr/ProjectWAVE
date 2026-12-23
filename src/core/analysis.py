import math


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