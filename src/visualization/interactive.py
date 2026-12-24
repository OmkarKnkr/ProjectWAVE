import matplotlib.pyplot as plt
import numpy as np
import math

from matplotlib.widgets import Slider, Button, TextBox

from src.core.transmission_line import TransmissionLine
from src.core.reflections import (
    load_reflection_coefficient,
    source_reflection_coefficient
)
from src.core.simulation import TransmissionLineSimulation


def launch_interactive_simulator():

    # --------------------------------------------------
    # 1. Initial parameters
    # --------------------------------------------------

    inductance = 250e-9
    capacitance = 100e-12

    line_length = 10

    source_impedance = 25
    load_impedance = 100

    pulse_amplitude = 2.0
    pulse_center = 10.0
    pulse_width = 3.0

    time_step = 1e-9
    spatial_points = 101
    max_reflections = 5

    # --------------------------------------------------
    # 2. Simulation generator
    # --------------------------------------------------

    def run_simulation():

        line = TransmissionLine(
            length=length_slider.val,
            inductance=inductance,
            capacitance=capacitance
        )

        # Calculate required simulation duration.
        # Include time for the final generated reflection
        # to travel back towards the source.

        required_duration = (
            pulse_center_slider.val * 1e-9
            + (max_reflections + 1) * line.propagation_delay()
            + 5 * pulse_width_slider.val * 1e-9
        )

        duration = max(250e-9, required_duration)

        time_steps = math.ceil(duration / time_step) + 1

        simulation = TransmissionLineSimulation(
            line=line,
            spatial_points=spatial_points,
            time_steps=time_steps,
            time_step=time_step
        )

        simulation.create_grid()

        simulation.generate_incident_wave(
            amplitude=amplitude_slider.val,
            pulse_center=pulse_center_slider.val * 1e-9,
            pulse_width=pulse_width_slider.val * 1e-9
        )

        gamma_load = load_reflection_coefficient(
            load_slider.val,
            line.characteristic_impedance()
        )

        gamma_source = source_reflection_coefficient(
            source_slider.val,
            line.characteristic_impedance()
        )

        voltage = simulation.generate_multiple_reflections(
            gamma_load,
            gamma_source,
            max_reflections=max_reflections
        )

        return line, simulation, voltage, gamma_load, gamma_source

    # --------------------------------------------------
    # 3. Create figure
    # --------------------------------------------------

    fig, ax = plt.subplots(figsize=(13, 10))

    plt.subplots_adjust(
        left=0.10,
        right=0.84,
        top=0.91,
        bottom=0.55
    )

    # --------------------------------------------------
    # 4. Control creation helper
    # --------------------------------------------------

    def create_control(label, y_position, minimum, maximum, initial):

        slider_axis = plt.axes(
            [0.22, y_position, 0.52, 0.025]
        )

        slider = Slider(
            slider_axis,
            label,
            minimum,
            maximum,
            valinit=initial
        )

        text_axis = plt.axes(
            [0.82, y_position - 0.01, 0.12, 0.045]
        )

        text_box = TextBox(
            text_axis,
            "",
            initial=str(initial)
        )

        def update_text(value):
            text_box.set_val(f"{value:.2f}")

        slider.on_changed(update_text)

        def submit_text(value):

            try:
                number = float(value)

                if not np.isfinite(number):
                    raise ValueError

                number = np.clip(number, minimum, maximum)

                slider.set_val(number)

            except ValueError:

                text_box.set_val(f"{slider.val:.2f}")

        text_box.on_submit(submit_text)

        return slider, text_box

    # --------------------------------------------------
    # 5. Create controls
    # --------------------------------------------------

    source_slider, source_text = create_control(
        "Source Z (Ω)", 0.46, 0, 150, source_impedance
    )

    load_slider, load_text = create_control(
        "Load Z (Ω)", 0.40, 0, 200, load_impedance
    )

    amplitude_slider, amplitude_text = create_control(
        "Amplitude (V)", 0.34, -5, 5, pulse_amplitude
    )

    pulse_center_slider, center_text = create_control(
        "Pulse centre (ns)", 0.28, 0, 100, pulse_center
    )

    pulse_width_slider, width_text = create_control(
        "Pulse width (ns)", 0.22, 0.5, 20, pulse_width
    )

    length_slider, length_text = create_control(
        "Line length (m)", 0.16, 1, 50, line_length
    )

    # --------------------------------------------------
    # 6. Update button
    # --------------------------------------------------

    button_axis = plt.axes(
        [0.38, 0.055, 0.25, 0.055]
    )

    update_button = Button(
        button_axis,
        "Update Simulation"
    )


    # --------------------------------------------------
    # 7. Draw or redraw heatmap
    # --------------------------------------------------

    colorbar = None
    heatmap = None

    def update_simulation(event):

        nonlocal colorbar, heatmap

        line, simulation, voltage, gamma_load, gamma_source = (
            run_simulation()
        )

        # Remove only the previous heatmap
        if heatmap is not None:
            heatmap.remove()

        # Calculate colour limits
        voltage_limit = max(
            np.max(np.abs(voltage)),
            1e-12
        )

        # Draw the updated heatmap
        heatmap = ax.pcolormesh(
            simulation.x,
            simulation.t * 1e9,
            voltage,
            shading="auto",
            cmap="RdBu_r",
            vmin=-voltage_limit,
            vmax=voltage_limit
        )

        # Create colour bar only once
        if colorbar is None:
            colorbar = fig.colorbar(heatmap, ax=ax)
            colorbar.set_label("Voltage (V)")

        else:
            colorbar.update_normal(heatmap)

        # Update labels
        ax.set_xlabel("Position along transmission line (m)")
        ax.set_ylabel("Time (ns)")

        # Mathematical notation with proper subscripts
        ax.set_title(
            rf"Project WAVE | "
            rf"$\Gamma_L = {gamma_load:.3f}$ | "
            rf"$\Gamma_S = {gamma_source:.3f}$"
        )
        # Adjust axes to the current simulation dimensions
        ax.set_xlim(0, line.length)
        ax.set_ylim(0, simulation.t[-1] * 1e9)
        
        fig.canvas.draw_idle()

        print("\nSimulation Updated")
        print("Line length:", line.length, "m")
        print("One-way delay:", line.propagation_delay() * 1e9, "ns")
        print("Simulation duration:", simulation.t[-1] * 1e9, "ns")
        print("Time steps:", simulation.time_steps)

    update_button.on_clicked(update_simulation)

    # --------------------------------------------------
    # 8. Initial simulation
    # --------------------------------------------------

    update_simulation(None)

    # --------------------------------------------------
    # 9. Launch interface
    # --------------------------------------------------

    plt.show()

    return {
        "figure": fig,
        "axis": ax,
        "update_button": update_button,
        "update_simulation": update_simulation,

        "sliders": {
            "source": source_slider,
            "load": load_slider,
            "amplitude": amplitude_slider,
            "pulse_center": pulse_center_slider,
            "pulse_width": pulse_width_slider,
            "length": length_slider
        },

        "textboxes": {
            "source": source_text,
            "load": load_text,
            "amplitude": amplitude_text,
            "pulse_center": center_text,
            "pulse_width": width_text,
            "length": length_text
        }
    }

