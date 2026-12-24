import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from unittest.mock import patch

from src.visualization.interactive import launch_interactive_simulator


def test_interactive_simulator_launches():

    with patch("matplotlib.pyplot.show"):
        launch_interactive_simulator()

    assert len(plt.get_fignums()) > 0

    plt.close("all")



def test_interactive_simulator_initial_heatmap():

    with patch("matplotlib.pyplot.show"):
        launch_interactive_simulator()

    fig = plt.gcf()

    # Main heatmap should contain one collection
    assert len(fig.axes[0].collections) == 1

    # Colourbar should exist
    assert any(
        axis.get_ylabel() == "Voltage (V)"
        for axis in fig.axes
    )

    plt.close("all")


def test_update_button_refreshes_heatmap():

    with patch("matplotlib.pyplot.show"):
        gui = launch_interactive_simulator()

    fig = gui["figure"]
    ax = gui["axis"]
    update_button = gui["update_button"]
    update_simulation = gui["update_simulation"]

    original_heatmap = ax.collections[0]

    # Trigger the update callback
    update_simulation(None)

    # Heatmap should be replaced, not duplicated
    assert len(ax.collections) == 1
    assert ax.collections[0] is not original_heatmap

    # Colourbar should not be duplicated
    assert len(fig.axes) == 15

    plt.close("all")

def test_slider_updates_textbox():

    with patch("matplotlib.pyplot.show"):
        gui = launch_interactive_simulator()

    slider = gui["sliders"]["source"]
    text_box = gui["textboxes"]["source"]

    # Change slider value
    slider.set_val(75)

    # Textbox should reflect the new value
    assert text_box.text == "75.00"

    plt.close("all")

def test_textbox_updates_slider():

    with patch("matplotlib.pyplot.show"):
        gui = launch_interactive_simulator()

    slider = gui["sliders"]["source"]
    text_box = gui["textboxes"]["source"]

    # Enter a new value
    text_box.set_val("80")

    # Submit the entered value
    text_box._observers.process("submit", "80")

    assert slider.val == 80

    plt.close("all")

def test_textbox_clips_out_of_range_value():

    with patch("matplotlib.pyplot.show"):
        gui = launch_interactive_simulator()

    slider = gui["sliders"]["source"]
    text_box = gui["textboxes"]["source"]

    text_box.set_val("200")
    text_box._observers.process("submit", "200")

    assert slider.val == 150

    plt.close("all")


def test_textbox_rejects_invalid_value():

    with patch("matplotlib.pyplot.show"):
        gui = launch_interactive_simulator()

    slider = gui["sliders"]["source"]
    text_box = gui["textboxes"]["source"]

    text_box.set_val("hello")
    text_box._observers.process("submit", "hello")

    assert text_box.text == f"{slider.val:.2f}"

    plt.close("all")
