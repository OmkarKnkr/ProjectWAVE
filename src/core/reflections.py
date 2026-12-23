
import math


def load_reflection_coefficient(load_impedance, characteristic_impedance):
    """
    Calculate the voltage reflection coefficient at the load.
    """

    if characteristic_impedance <= 0:
        raise ValueError("Characteristic impedance must be positive.")

    if load_impedance < 0:
        raise ValueError("Load impedance cannot be negative.")

    if math.isinf(load_impedance):
        return 1.0

    return (
        (load_impedance - characteristic_impedance)
        / (load_impedance + characteristic_impedance)
    )


def source_reflection_coefficient(source_impedance, characteristic_impedance):
    """
    Calculate the voltage reflection coefficient at the source.
    """

    if characteristic_impedance <= 0:
        raise ValueError("Characteristic impedance must be positive.")

    if source_impedance < 0:
        raise ValueError("Source impedance cannot be negative.")

    if math.isinf(source_impedance):
        return 1.0

    return (
        (source_impedance - characteristic_impedance)
        / (source_impedance + characteristic_impedance)
    )
