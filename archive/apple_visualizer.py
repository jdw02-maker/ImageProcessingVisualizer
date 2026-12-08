
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.widgets import Slider, Button, RadioButtons
from skimage import io
from pathlib import Path

from filters import (
    apply_gabor,
    apply_gaussian,
    apply_sobel,
    apply_sharpen
)


# STEP 1: Load the apple image
image_path = Path(__file__).parent / "apple.jpg"
image = io.imread(image_path)


# STEP 2: Create the application window
fig = plt.figure(figsize=(12, 6.5))

fig.canvas.manager.set_window_title(
    "Apple Image Filter Visualizer"
)

fig.suptitle(
    "Interactive Image Processing Visualizer",
    fontsize=17
)


# STEP 3: Create equal-sized image panels
original_ax = fig.add_axes([0.23, 0.32, 0.31, 0.56])
filtered_ax = fig.add_axes([0.58, 0.32, 0.31, 0.56])
colorbar_ax = fig.add_axes([0.91, 0.38, 0.015, 0.44])

original_ax.imshow(image)
original_ax.set_title("Original Apple")
original_ax.axis("off")

initial_result = apply_gabor(image)

gabor_max = max(initial_result.max(), 1e-8)

filtered_image = filtered_ax.imshow(
    initial_result,
    cmap="gray",
    vmin=0,
    vmax=gabor_max
)

filtered_ax.set_title("Gabor Response")
filtered_ax.axis("off")

colorbar = fig.colorbar(
    filtered_image,
    cax=colorbar_ax
)

colorbar.set_label("Response magnitude")


# STEP 4: Create filter selection buttons
filter_ax = fig.add_axes([0.025, 0.48, 0.17, 0.30])

filter_ax.set_title("Select Filter")

filter_buttons = RadioButtons(
    filter_ax,
    ("Gabor", "Gaussian", "Sobel", "Sharpen")
)


# STEP 5: Create slider locations
slider1_ax = fig.add_axes([0.32, 0.19, 0.48, 0.035])
slider2_ax = fig.add_axes([0.32, 0.12, 0.48, 0.035])

sliders = []


# STEP 6: Update the filtered image
def update_image(value=None):

    selected = filter_buttons.value_selected

    if selected == "Gabor":

        result = apply_gabor(
            image,
            frequency=sliders[1].val,
            angle=sliders[0].val
        )

        filtered_image.set_clim(0, gabor_max)
        colorbar.set_label("Response magnitude")

    elif selected == "Gaussian":

        result = apply_gaussian(
            image,
            sigma=sliders[0].val
        )

        filtered_image.set_clim(0, 1)
        colorbar.set_label("Pixel intensity")

    elif selected == "Sobel":

        result = apply_sobel(
            image,
            threshold=sliders[0].val
        )

        filtered_image.set_clim(0, 1)
        colorbar.set_label("Edge magnitude")

    elif selected == "Sharpen":

        result = apply_sharpen(
            image,
            radius=sliders[0].val,
            amount=sliders[1].val
        )

        filtered_image.set_clim(0, 1)
        colorbar.set_label("Pixel intensity")

    filtered_image.set_data(result)

    filtered_ax.set_title(
        selected + " Response"
    )

    fig.canvas.draw_idle()


# STEP 7: Create sliders for each filter
def create_sliders(selected):

    # Remove previous slider connections
    for slider in sliders:
        slider.disconnect_events()

    sliders.clear()

    slider1_ax.clear()
    slider2_ax.clear()

    slider1_ax.set_visible(True)
    slider2_ax.set_visible(True)

    if selected == "Gabor":

        sliders.append(
            Slider(
                slider1_ax,
                "Orientation (deg)",
                0, 180,
                valinit=45,
                valstep=5
            )
        )

        sliders.append(
            Slider(
                slider2_ax,
                "Frequency (cyc/px)",
                0.05, 0.40,
                valinit=0.15,
                valstep=0.01
            )
        )

    elif selected == "Gaussian":

        sliders.append(
            Slider(
                slider1_ax,
                "Sigma",
                0.5, 10,
                valinit=2,
                valstep=0.5
            )
        )

        slider2_ax.set_visible(False)

    elif selected == "Sobel":

        sliders.append(
            Slider(
                slider1_ax,
                "Threshold",
                0, 0.30,
                valinit=0.05,
                valstep=0.01
            )
        )

        slider2_ax.set_visible(False)

    elif selected == "Sharpen":

        sliders.append(
            Slider(
                slider1_ax,
                "Radius",
                0.5, 5,
                valinit=1,
                valstep=0.5
            )
        )

        sliders.append(
            Slider(
                slider2_ax,
                "Amount",
                0, 3,
                valinit=1,
                valstep=0.1
            )
        )

    for slider in sliders:
        slider.on_changed(update_image)

    update_image()


# STEP 8: Connect filter selection
filter_buttons.on_clicked(create_sliders)


# STEP 9: Create reset button
reset_ax = fig.add_axes([0.84, 0.045, 0.12, 0.05])

reset_button = Button(
    reset_ax,
    "Reset"
)


def reset(event):

    for slider in sliders:
        slider.reset()


reset_button.on_clicked(reset)


# STEP 10: Initialize the application
create_sliders("Gabor")

plt.show()
