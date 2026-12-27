
import numpy as np

from src.core.frequency_domain import (
    calculate_frequency_dependent_reflection,
)

# Lossless transmission-line parameters
RESISTANCE = 0.0
CONDUCTANCE = 0.0

INDUCTANCE = 250e-9
CAPACITANCE = 100e-12

# Termination
LOAD_IMPEDANCE = 100.0

# Characteristic impedance
Z0 = np.sqrt(INDUCTANCE / CAPACITANCE)

# Frequency range
frequencies = np.linspace(0, 1e9, 1000)

# Project WAVE calculation
reflection = calculate_frequency_dependent_reflection(
    frequencies=frequencies,
    termination_impedance=LOAD_IMPEDANCE,
    resistance=RESISTANCE,
    inductance=INDUCTANCE,
    conductance=CONDUCTANCE,
    capacitance=CAPACITANCE,
)

# Independent theoretical calculation
expected_reflection = (
    (LOAD_IMPEDANCE - Z0)
    / (LOAD_IMPEDANCE + Z0)
)

error = np.abs(reflection - expected_reflection)

print("\nLOAD REFLECTION VALIDATION")
print("=" * 55)

print(f"\nCharacteristic impedance : {Z0:.4f} ohms")
print(f"Load impedance           : {LOAD_IMPEDANCE:.4f} ohms")

print("\nREFLECTION COEFFICIENT")
print(f"Theoretical Gamma        : {expected_reflection:.12f}")
print(f"Calculated Gamma         : {reflection[0].real:.12f}")
print(f"Maximum absolute error   : {np.max(error):.12e}")

if np.allclose(
    reflection,
    expected_reflection,
    atol=1e-12,
):
    print("\nRESULT: PASSED")
else:
    print("\nRESULT: FAILED")
