
import math


class TransmissionLine:
    """
    Represents an ideal, lossless transmission line.

    Parameters:
        length: Physical length of the line in metres.
        inductance: Inductance per unit length in H/m.
        capacitance: Capacitance per unit length in F/m.
    """

    def __init__(self, length, inductance, capacitance):

        if length <= 0:
            raise ValueError("Length must be positive.")

        if inductance <= 0 or capacitance <= 0:
            raise ValueError("Inductance and capacitance must be positive.")

        self.length = length
        self.inductance = inductance
        self.capacitance = capacitance

    def characteristic_impedance(self):
        """Calculate characteristic impedance in ohms."""

        return math.sqrt(self.inductance / self.capacitance)

    def propagation_velocity(self):
        """Calculate propagation velocity in metres per second."""

        return 1 / math.sqrt(self.inductance * self.capacitance)

    def propagation_delay(self):
        """Calculate one-way propagation delay in seconds."""

        return self.length / self.propagation_velocity()
