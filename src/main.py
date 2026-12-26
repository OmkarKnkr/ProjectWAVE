from src.core.transmission_line import TransmissionLine
from src.core.reflections import (
    load_reflection_coefficient,
    source_reflection_coefficient
)
from src.core.simulation import TransmissionLineSimulation

from src.visualization.plotting import (
    plot_voltage_profile,
    plot_voltage_heatmap
)

from src.visualization.interactive import launch_interactive_simulator
import numpy as np
# --------------------------------------------------
# 1. Define the transmission line
# --------------------------------------------------

line = TransmissionLine(
    length=10,
    inductance=250e-9,
    capacitance=100e-12
)


# --------------------------------------------------
# 2. Configure the simulation
# --------------------------------------------------

simulation = TransmissionLineSimulation(
    line=line,
    spatial_points=101,
    time_steps=250,
    time_step=1e-9
)

simulation.create_grid()


# --------------------------------------------------
# 3. Generate the incident pulse
# --------------------------------------------------

simulation.generate_incident_wave(
    amplitude=2.0,
    pulse_center=10e-9,
    pulse_width=3e-9
)


# --------------------------------------------------
# 4. Define source and load
# --------------------------------------------------

source_impedance = 25
load_impedance = 100

gamma_load = load_reflection_coefficient(
    load_impedance,
    line.characteristic_impedance()
)

gamma_source = source_reflection_coefficient(
    source_impedance,
    line.characteristic_impedance()
)


# --------------------------------------------------
# 5. Display transmission line parameters
# --------------------------------------------------

print("\nTransmission Line Parameters:")
print("Characteristic impedance:", line.characteristic_impedance(), "ohms")
print("Propagation velocity:", line.propagation_velocity(), "m/s")
print("One-way propagation delay:", line.propagation_delay(), "s")

print("\nReflection Coefficients:")
print("Load:", gamma_load)
print("Source:", gamma_source)


# --------------------------------------------------
# 6. Simulate multiple reflections
# --------------------------------------------------

multiple_voltage = simulation.generate_multiple_reflections(
    load_reflection_coefficient=gamma_load,
    source_reflection_coefficient=gamma_source,
    max_reflections=5
)


# --------------------------------------------------
# 7. Display simulation results
# --------------------------------------------------

print("\nMultiple Reflection Test:")
print("Voltage at 180 ns, 6 m:", multiple_voltage[180, 60])

print("\nBoundary Condition Test:")
print("Maximum voltage at load:", max(abs(multiple_voltage[:, -1])))
print("Load reflection coefficient:", gamma_load)


# --------------------------------------------------
# 8. Generate visualisations
# --------------------------------------------------

plot_voltage_profile(simulation, 180)

plot_voltage_heatmap(simulation)

launch_interactive_simulator()
# --------------------------------------------------
# 9. Simulate lossy transmission line propagation
# --------------------------------------------------

lossy_simulation = TransmissionLineSimulation(
    line=line,
    spatial_points=101,
    time_steps=500,
    time_step=1e-9
)

lossy_simulation.create_grid()

lossy_voltage = lossy_simulation.generate_lossy_propagation(
    resistance=10,
    inductance=250e-9,
    conductance=1e-6,
    capacitance=100e-12,
    amplitude=2.0,
    pulse_center=10e-9,
    pulse_width=3e-9,
    padding_factor=4
)

print("\nLossy Transmission Line:")
print("Maximum input voltage:", np.max(np.abs(lossy_voltage[:, 0])))
print("Maximum output voltage:", np.max(np.abs(lossy_voltage[:, -1])))

plot_voltage_heatmap(lossy_simulation)