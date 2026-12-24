# Project WAVE
### Wave Analysis and Visualisation Environment

Project WAVE is a Python-based transmission-line simulation and visualisation tool designed to explore wave propagation, reflections, and multiple-reflection phenomena on transmission lines.

The project aims to provide an interactive environment for understanding transmission-line behaviour by modelling voltage waveforms and visualising their propagation along a line over time.

Built using Python, NumPy, and Matplotlib, WAVE combines fundamental transmission-line theory with interactive simulation and visualisation.

## Features

- **Transmission Line Modelling:** Define transmission-line parameters such as length, inductance, and capacitance.
- **Characteristic Parameters:** Calculate characteristic impedance, propagation velocity, and propagation delay.
- **Reflection Analysis:** Calculate load and source reflection coefficients for different termination impedances.
- **Multiple Reflections:** Simulate successive wave reflections between the source and load.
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

To launch the interactive transmission-line simulator, navigate to the `src` directory and run:

```bash
cd src
python main.py
```

The interactive interface allows you to modify simulation parameters, update the simulation, and observe voltage-wave propagation and reflections along the transmission line.

## Project Structure

```text
ProjectWAVE/
├── src/
│   ├── core/
│   │   ├── transmission_line.py
│   │   ├── reflections.py
│   │   ├── simulation.py
│   │   └── analysis.py
│   │
│   ├── visualization/
│   │   ├── plotting.py
│   │   └── interactive.py
│   │
│   └── main.py
│
├── tests/
├── requirements.txt
├── README.md
└── .gitignore
```

### Core Modules

- `transmission_line.py` – Defines transmission-line parameters and calculates characteristic properties.
- `reflections.py` – Calculates source and load reflection coefficients.
- `simulation.py` – Handles wave generation, propagation, and multiple-reflection simulation.
- `analysis.py` – Provides additional transmission-line analysis functions.

### Visualization Modules

- `plotting.py` – Generates voltage profiles and heatmaps.
- `interactive.py` – Provides the interactive simulation interface.

## Roadmap

- [x] Ideal, lossless transmission-line modelling
- [x] Characteristic impedance and propagation calculations
- [x] Load and source reflection analysis
- [x] Multiple-reflection simulation
- [x] Voltage heatmap visualisation
- [x] Interactive simulation controls
- [x] Automated unit testing
- [ ] Support for lossy transmission lines
- [ ] Frequency-domain analysis
- [ ] Improved waveform and signal configuration
- [ ] Additional visualisation and analysis tools

## Simulation Preview

![Project WAVE Interactive Simulator](assets/project-wave-demo.png)

## License

This project is licensed under the [MIT License](LICENSE).

You are free to use, modify, and distribute this software in accordance with the terms of the license.