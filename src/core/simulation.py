import numpy as np
from src.core.frequency_domain import propagate_signal

class TransmissionLineSimulation:

    def __init__(self, line, spatial_points, time_steps, time_step):

        if spatial_points < 2:
            raise ValueError("Spatial points must be at least 2.")

        if time_steps < 1:
            raise ValueError("Time steps must be at least 1.")

        if time_step <= 0:
            raise ValueError("Time step must be positive.")

        self.line = line
        self.spatial_points = spatial_points
        self.time_steps = time_steps
        self.time_step = time_step

    def create_grid(self):

        self.x = np.linspace(
            0,
            self.line.length,
            self.spatial_points
        )

        self.t = np.arange(
            self.time_steps
        ) * self.time_step

        self.voltage = np.zeros(
       (self.time_steps, self.spatial_points)
        )

        return self.x, self.t


    def generate_incident_wave(
        self,
        amplitude=1.0,
        pulse_center=10e-9,
        pulse_width=3e-9
    ):

        if not np.isfinite(amplitude) or not np.isfinite(pulse_center):
            raise ValueError("Pulse parameters must be finite.")

        if not np.isfinite(pulse_width) or pulse_width <= 0:
            raise ValueError("Pulse width must be positive and finite.")

        self.pulse_amplitude = amplitude
        self.pulse_center = pulse_center
        self.pulse_width = pulse_width

        vp = self.line.propagation_velocity()

        delayed_time = (
            self.t[:, np.newaxis]
            - self.x[np.newaxis, :] / vp
        )

        self.incident_voltage = amplitude * np.exp(
            -0.5 * ((delayed_time - pulse_center) / pulse_width) ** 2
        )

        return self.incident_voltage


    def generate_reflected_wave(
        self,
        reflection_coefficient
    ):

        if not np.isfinite(reflection_coefficient):
            raise ValueError("Reflection coefficient must be finite.")

        if abs(reflection_coefficient) > 1:
            raise ValueError("Reflection coefficient magnitude cannot exceed 1.")

        amplitude = self.pulse_amplitude
        pulse_center = self.pulse_center
        pulse_width = self.pulse_width

        vp = self.line.propagation_velocity()

        delayed_time = (
            self.t[:, np.newaxis]
            - (2 * self.line.length - self.x[np.newaxis, :]) / vp
        )

        self.reflected_voltage = reflection_coefficient * amplitude * np.exp(
            -0.5 * ((delayed_time - pulse_center) / pulse_width) ** 2
        )

        return self.reflected_voltage


    def calculate_total_voltage(self):

        self.voltage = self.incident_voltage + self.reflected_voltage

        return self.voltage

    def generate_multiple_reflections(
        self,
        load_reflection_coefficient,
        source_reflection_coefficient,
        max_reflections=5
    ):
        if not np.isfinite(load_reflection_coefficient):
            raise ValueError("Load reflection coefficient must be finite.")

        if abs(load_reflection_coefficient) > 1:
            raise ValueError("Load reflection coefficient magnitude cannot exceed 1.")

        if not np.isfinite(source_reflection_coefficient):
            raise ValueError("Source reflection coefficient must be finite.")

        if abs(source_reflection_coefficient) > 1:
            raise ValueError("Source reflection coefficient magnitude cannot exceed 1.")

        if not isinstance(max_reflections, int) or isinstance(max_reflections, bool):
            raise ValueError("Maximum reflections must be an integer.")

        if max_reflections < 0:
            raise ValueError("Maximum reflections cannot be negative.")
        
        vp = self.line.propagation_velocity()
        length = self.line.length

        total_voltage = np.zeros(
            (self.time_steps, self.spatial_points)
        )

        amplitude = self.pulse_amplitude

        for wave_number in range(max_reflections + 1):

            if wave_number % 2 == 0:

                # Wave travels towards the load
                pulse_time = self.pulse_center + (
                    wave_number * length + self.x
                ) / vp

            else:

                # Wave travels towards the source
                pulse_time = self.pulse_center + (
                    (wave_number + 1) * length - self.x
                ) / vp

            wave = amplitude * np.exp(
                -0.5 * (
                    (self.t[:, np.newaxis] - pulse_time[np.newaxis, :])
                    / self.pulse_width
                ) ** 2
            )

            total_voltage += wave

            if wave_number % 2 == 0:
                amplitude *= load_reflection_coefficient
            else:
                amplitude *= source_reflection_coefficient

        self.voltage = total_voltage

        return total_voltage

    def generate_lossy_propagation(
        self,
        resistance,
        inductance,
        conductance,
        capacitance,
        amplitude=1.0,
        pulse_center=10e-9,
        pulse_width=3e-9,
        padding_factor=4
    ):

        if not np.isfinite(amplitude) or not np.isfinite(pulse_center):
            raise ValueError("Pulse parameters must be finite.")

        if not np.isfinite(pulse_width) or pulse_width <= 0:
            raise ValueError("Pulse width must be positive and finite.")

        # Generate the input Gaussian pulse.
        input_signal = amplitude * np.exp(
            -0.5 * ((self.t - pulse_center) / pulse_width) ** 2
        )

        # Create the voltage matrix.
        self.voltage = np.zeros(
            (self.time_steps, self.spatial_points)
        )

        # Propagate the signal to each spatial position.
        for index, position in enumerate(self.x):

            propagated_signal = propagate_signal(
                input_signal,
                self.time_step,
                resistance,
                inductance,
                conductance,
                capacitance,
                position,
                padding_factor
            )

            # Store the portion corresponding to the simulation time window.
            self.voltage[:, index] = propagated_signal[:self.time_steps]

        self.incident_voltage = self.voltage

        return self.voltage
