
import numpy as np

from src.core.frequency_domain import (
    calculate_frequency_dependent_reflection,
)

# Lossless transmission-line parameters
RESISTANCE = 0.0
CONDUCTANCE = 0.0

INDUCTANCE = 250e-9
CAPACITANCE = 100e-12

# Calculate characteristic impedance
Z0 = np.sqrt(INDUCTANCE / CAPACITANCE)

# Matched load
LOAD_IMPEDANCE = Z0

# Frequency range
frequencies = np.linspace(0, 1e9, 1000)

# Calculate reflection coefficient
reflection = calculate_frequency_dependent_reflection(
    frequencies=frequencies,
    termination_impedance=LOAD_IMPEDANCE,
    resistance=RESISTANCE,
    inductance=INDUCTANCE,
    conductance=CONDUCTANCE,
    capacitance=CAPACITANCE,
)

print("\nMATCHED TERMINATION VALIDATION")
print("=" * 55)

print(f"\nCharacteristic impedance : {Z0:.4f} ohms")
print(f"Load impedance           : {LOAD_IMPEDANCE:.4f} ohms")

print("\nREFLECTION MEASUREMENTS")
print(f"Maximum |Gamma|          : {np.max(np.abs(reflection)):.12e}")
print(f"Mean |Gamma|             : {np.mean(np.abs(reflection)):.12e}")

print("\nEXPECTED RESULT")
print("Reflection coefficient  : 0")

if np.allclose(reflection, 0.0, atol=1e-12):
    print("\nRESULT: PASSED")
else:
    print("\nRESULT: FAILED")
