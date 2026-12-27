
import numpy as np

from src.core.frequency_domain import (
    calculate_propagation_constant,
    calculate_characteristic_impedance,
    calculate_propagation_transfer_function,
)


# Transmission-line parameters
R = 10.0
G = 1e-6

L = 250e-9
C = 100e-12

DISTANCE = 1.0

# Frequency sweep
frequencies = np.linspace(0, 1e9, 1000)


def analytical_reference(frequencies):

    omega = 2 * np.pi * frequencies

    # Independent RLGC equations
    gamma = np.sqrt(
        (R + 1j * omega * L)
        * (G + 1j * omega * C)
    )

    # Select physically appropriate square-root branch
    gamma = np.where(
        np.real(gamma) < 0,
        -gamma,
        gamma,
    )

    alpha = np.real(gamma)
    beta = np.imag(gamma)

    # Characteristic impedance
    z0 = np.sqrt(
        (R + 1j * omega * L)
        / (G + 1j * omega * C)
    )

    z0 = np.where(
        np.real(z0) < 0,
        -z0,
        z0,
    )

    # Explicit DC handling
    z0[0] = np.sqrt(R / G)

    # Transfer function
    transfer_function = np.exp(
        -gamma * DISTANCE
    )

    return gamma, alpha, beta, z0, transfer_function


def main():

    # Project WAVE calculations
    gamma, alpha, beta = calculate_propagation_constant(
        frequencies=frequencies,
        resistance=R,
        inductance=L,
        conductance=G,
        capacitance=C,
    )

    z0 = calculate_characteristic_impedance(
        frequencies=frequencies,
        resistance=R,
        inductance=L,
        conductance=G,
        capacitance=C,
    )

    transfer_function = calculate_propagation_transfer_function(
        propagation_constant=gamma,
        distance=DISTANCE,
    )

    # Independent analytical reference
    (
        ref_gamma,
        ref_alpha,
        ref_beta,
        ref_z0,
        ref_transfer,
    ) = analytical_reference(frequencies)

    # Numerical errors
    alpha_error = np.max(np.abs(alpha - ref_alpha))
    beta_error = np.max(np.abs(beta - ref_beta))

    z0_error = np.max(np.abs(z0 - ref_z0))

    transfer_error = np.max(
        np.abs(transfer_function - ref_transfer)
    )

    print("\nFREQUENCY-DOMAIN VALIDATION")
    print("=" * 65)

    print("\nFREQUENCY SWEEP")
    print(f"Start frequency : {frequencies[0] / 1e6:.3f} MHz")
    print(f"End frequency   : {frequencies[-1] / 1e6:.3f} MHz")
    print(f"Number of points: {len(frequencies)}")

    print("\nMAXIMUM ABSOLUTE ERRORS")
    print(f"Attenuation alpha : {alpha_error:.12e} Np/m")
    print(f"Phase beta        : {beta_error:.12e} rad/m")
    print(f"Characteristic Z0 : {z0_error:.12e} ohms")
    print(f"Transfer function : {transfer_error:.12e}")

    # Inspect a representative frequency
    index = np.argmin(
        np.abs(frequencies - 500e6)
    )

    print("\nRESULT AT 500 MHz")
    print(f"Alpha             : {alpha[index]:.8f} Np/m")
    print(f"Beta              : {beta[index]:.8f} rad/m")
    print(f"Z0 magnitude      : {abs(z0[index]):.8f} ohms")
    print(f"Z0 phase          : {np.angle(z0[index], deg=True):.8f} degrees")
    print(f"|H(f)|            : {abs(transfer_function[index]):.8f}")
    print(f"Phase of H(f)     : {np.angle(transfer_function[index], deg=True):.8f} degrees")

    passed = all(
        np.allclose(actual, expected, rtol=1e-12, atol=1e-12)
        for actual, expected in [
            (alpha, ref_alpha),
            (beta, ref_beta),
            (z0, ref_z0),
            (transfer_function, ref_transfer),
        ]
    )

    print("\n" + "=" * 65)
    print("OVERALL RESULT:", "PASSED" if passed else "FAILED")


if __name__ == "__main__":
    main()
