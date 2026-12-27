# Project WAVE
### Wave Analysis and Visualisation Environment

Project WAVE is a Python-based transmission-line simulation and visualisation tool designed to explore wave propagation, reflections, and multiple-reflection phenomena on transmission lines.

The project aims to provide an interactive environment for understanding transmission-line behaviour by modelling voltage waveforms and visualising their propagation along a line over time.

Built using Python, NumPy, and Matplotlib, WAVE combines fundamental transmission-line theory with interactive simulation, frequency-domain analysis, and visualisation.

## Features

- **Transmission Line Modelling:** Define transmission-line parameters such as length, resistance, inductance, conductance, and capacitance.
- **Characteristic Parameters:** Calculate characteristic impedance, propagation velocity, and propagation delay.
- **Reflection Analysis:** Calculate load and source reflection coefficients for different termination impedances.
- **Multiple Reflections:** Simulate successive wave reflections between the source and load.
- **Lossy Transmission Lines:** Model signal propagation with frequency-dependent attenuation and phase behaviour.
- **Frequency-Domain Analysis:** Calculate propagation constants, characteristic impedance, and propagation transfer functions across frequency.
- **Signal Propagation:** Propagate time-domain signals through lossy transmission lines using frequency-domain methods.
- **Signal Duration Estimation:** Estimate the effective duration of propagated signals using relative amplitude thresholds.
- **Baseline Correction:** Support constant and time-varying baseline correction during signal-duration estimation.
- **Propagation Analysis:** Combine signal propagation and output-duration estimation in a single analysis function.
- **Voltage Visualisation:** Generate voltage-versus-position heatmaps to observe wave propagation over time.
- **Interactive Simulation:** Adjust transmission-line parameters, source/load impedances, and pulse characteristics through an interactive interface.
- **Live Updates:** Re-run simulations and visualise the effects of parameter changes.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/OmkarKnkr/ProjectWAVE.git
cd ProjectWAVE
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux/macOS:**
```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

To launch the transmission-line simulator, run the following command from the project root:

```bash
python -m src.main
```

The interactive interface allows you to modify simulation parameters, update the simulation, and observe voltage-wave propagation and reflections along the transmission line.

The project also includes frequency-domain functions for analysing propagation through lossy transmission lines.

## Running Tests

Project WAVE uses `pytest` for automated unit testing.

To run the complete test suite from the project root:

```bash
python -m pytest -v
```

The current implementation has **235 passing tests**.

## Project Structure

```text
ProjectWAVE/
├── src/
│   ├── core/
│   │   ├── transmission_line.py
│   │   ├── reflections.py
│   │   ├── simulation.py
│   │   ├── analysis.py
│   │   └── frequency_domain.py
│   │
│   ├── visualization/
│   │   ├── plotting.py
│   │   └── interactive.py
│   │
│   └── main.py
│
├── tests/
├── assets/
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

### Core Modules

- `transmission_line.py` – Defines transmission-line parameters and calculates characteristic properties.
- `reflections.py` – Calculates source and load reflection coefficients.
- `simulation.py` – Handles wave generation, propagation, and multiple-reflection simulation.
- `analysis.py` – Provides transmission-line analysis functions, including signal-duration estimation and baseline correction.
- `frequency_domain.py` – Implements frequency-domain propagation, transfer functions, lossy reflection analysis, and signal propagation analysis.

### Visualization Modules

- `plotting.py` – Generates voltage profiles and heatmaps for signal visualisation.
- `interactive.py` – Provides the interactive simulation interface.

## Roadmap

- [x] Ideal, lossless transmission-line modelling
- [x] Characteristic impedance and propagation calculations
- [x] Load and source reflection analysis
- [x] Multiple-reflection simulation
- [x] Voltage heatmap visualisation
- [x] Interactive simulation controls
- [x] Lossy transmission-line propagation
- [x] Frequency-domain analysis
- [x] Frequency-dependent propagation modelling
- [x] Signal-duration estimation
- [x] Baseline correction for signal-duration estimation
- [x] Automated unit testing
- [ ] Improved waveform and signal configuration
- [ ] Additional visualisation and analysis tools

## Simulation Preview

![Project WAVE Interactive Simulator](assets/project-wave-demo.png)

## License

This project is licensed under the [MIT License](LICENSE).

You are free to use, modify, and distribute this software in accordance with the terms of the license.