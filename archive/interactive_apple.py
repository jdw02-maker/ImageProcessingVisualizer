
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from skimage import io, color, filters
from pathlib import Path

# STEP 1: Load the apple image
image_path = Path(__file__).parent / "apple.jpg"
image = io.imread(image_path)

# STEP 2: Convert the image to grayscale
gray = color.rgb2gray(image[:, :, :3])

# STEP 3: Create a reusable Gabor filter function
def apply_gabor(frequency, angle):

    real, imaginary = filters.gabor(
        gray,
        frequency=frequency,
        theta=np.deg2rad(angle)
    )

    return np.hypot(real, imaginary)


# STEP 4: Set initial filter parameters
initial_frequency = 0.15
initial_angle = 45

result = apply_gabor(
    initial_frequency,
    initial_angle
)

# STEP 5: Create the visualization window
fig, axes = plt.subplots(1, 2, figsize=(11, 7))

fig.canvas.manager.set_window_title(
    "Interactive Apple Visualizer"
)

fig.suptitle("Interactive Gabor Filter")

plt.subplots_adjust(bottom=0.30)

# Display the original image
axes[0].imshow(image)
axes[0].set_title("Original Apple")
axes[0].axis("off")

# Display the filtered image
display_max = max(result.max(), 1e-8)

filtered = axes[1].imshow(
    result,
    cmap="gray",
    vmin=0,
    vmax=display_max
)

axes[1].set_title("Gabor Response")
axes[1].axis("off")

fig.colorbar(
    filtered,
    ax=axes[1],
    label="Response magnitude",
    fraction=0.046
)

# STEP 6: Create slider locations
angle_ax = plt.axes([0.20, 0.19, 0.60, 0.03])
frequency_ax = plt.axes([0.20, 0.12, 0.60, 0.03])

# STEP 7: Create the sliders
angle_slider = Slider(
    angle_ax,
    "Orientation",
    0,
    180,
    valinit=initial_angle,
    valstep=5,
    valfmt="%0.0f°"
)

frequency_slider = Slider(
    frequency_ax,
    "Frequency",
    0.05,
    0.40,
    valinit=initial_frequency,
    valstep=0.01,
    valfmt="%0.2f"
)

# STEP 8: Update the filtered image
def update(value):

    new_result = apply_gabor(
        frequency_slider.val,
        angle_slider.val
    )

    filtered.set_data(new_result)

    fig.canvas.draw_idle()


# Connect the sliders to the update function
angle_slider.on_changed(update)
frequency_slider.on_changed(update)

# STEP 9: Create a reset button
reset_ax = plt.axes([0.80, 0.035, 0.12, 0.045])

reset_button = Button(reset_ax, "Reset")

def reset(event):
    angle_slider.reset()
    frequency_slider.reset()

reset_button.on_clicked(reset)

# STEP 10: Display the application
plt.show()

