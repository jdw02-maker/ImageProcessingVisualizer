
import vtk
import numpy as np
from pathlib import Path
from tkinter import Tk, filedialog, messagebox
from skimage import io, img_as_ubyte
from vtk.util.numpy_support import numpy_to_vtk

# Import our reusable filter functions
from image_filters import (
    apply_gabor,
    apply_gaussian,
    apply_sobel,
    apply_sharpen
)


# STEP 1: Load an image (Apple is the default)
project_folder = Path(__file__).resolve().parent

def load_image(path):
    array = io.imread(path)
    # Convert grayscale and RGBA images to RGB for the existing filters.
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] in (3, 4):
        array = array[:, :, :3]
    else:
        raise ValueError("Please choose a grayscale, RGB or RGBA image.")
    return img_as_ubyte(array)

image_path = project_folder / "apple.jpg"
image = load_image(image_path)


# STEP 2: Store the current filter and parameters
current_filter = "Gabor"

defaults = {
    "angle": 45,
    "frequency": 0.15,
    "sigma": 2.0,
    "radius": 1.0,
    "amount": 1.0,
    "sobel_sigma": 0.0,
    "threshold": 0.1
}

parameters = defaults.copy()


# STEP 3: Prepare filtered images for display
def prepare_display(array, normalize=False):

    array = np.asarray(array, dtype=float)

    if normalize:
        maximum = array.max()

        if maximum > 0:
            array = array / maximum

    array = np.clip(array, 0, 1)

    return img_as_ubyte(array)


# STEP 4: Convert NumPy arrays into VTK images
def numpy_to_image(array):

    array = np.flipud(array)
    array = np.ascontiguousarray(array)

    height, width = array.shape[:2]

    if array.ndim == 3:
        components = array.shape[2]
    else:
        components = 1

    vtk_array = numpy_to_vtk(
        array.reshape(-1, components),
        deep=True,
        array_type=vtk.VTK_UNSIGNED_CHAR
    )

    vtk_image = vtk.vtkImageData()
    vtk_image.SetDimensions(width, height, 1)
    vtk_image.GetPointData().SetScalars(vtk_array)

    return vtk_image



# STEP 5: Apply the currently selected filter
def calculate_filter():

    if current_filter == "Gabor":

        result = apply_gabor(
            image,
            frequency=parameters["frequency"],
            angle=parameters["angle"]
        )

        return prepare_display(result, normalize=True)

    elif current_filter == "Gaussian":

        result = apply_gaussian(
            image,
            sigma=parameters["sigma"]
        )

        return prepare_display(result)

    elif current_filter == "Sobel":

        result = apply_sobel(
            image,
            sigma=parameters["sobel_sigma"],
            threshold=parameters["threshold"]
        )

        return prepare_display(result)

    elif current_filter == "Sharpen":

        result = apply_sharpen(
            image,
            radius=parameters["radius"],
            amount=parameters["amount"]
        )

        return prepare_display(result)



# STEP 6: Create the initial VTK images
original_vtk = numpy_to_image(
    img_as_ubyte(image[:, :, :3])
)

filtered_vtk = numpy_to_image(
    calculate_filter()
)


# STEP 7: Create image actors
original_actor = vtk.vtkImageActor()
original_actor.SetInputData(original_vtk)

filtered_actor = vtk.vtkImageActor()
filtered_actor.SetInputData(filtered_vtk)

# Use a consistent display range
filtered_actor.GetProperty().SetColorWindow(255)
filtered_actor.GetProperty().SetColorLevel(127.5)


# STEP 8: Create image renderers
left_renderer = vtk.vtkRenderer()
left_renderer.SetViewport(0, 0.30, 0.5, 1)
left_renderer.SetBackground(0.15, 0.15, 0.15)
left_renderer.AddActor(original_actor)

right_renderer = vtk.vtkRenderer()
right_renderer.SetViewport(0.5, 0.30, 1, 1)
right_renderer.SetBackground(0.15, 0.15, 0.15)
right_renderer.AddActor(filtered_actor)


# STEP 9: Create the controls renderer
controls_renderer = vtk.vtkRenderer()
controls_renderer.SetViewport(0, 0, 1, 0.30)
controls_renderer.SetBackground(0.10, 0.10, 0.10)


# STEP 10: Create reusable text actors
def add_text(renderer, title, x, y, font_size):

    text = vtk.vtkTextActor()
    text.SetInput(title)
    text.SetTextScaleModeToNone()

    text.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    text.SetPosition(x, y)

    properties = text.GetTextProperty()
    properties.SetFontSize(font_size)
    properties.SetColor(1, 1, 1)
    properties.SetJustificationToCentered()
    properties.SetVerticalJustificationToTop()

    renderer.AddViewProp(text)

    return text


original_title = add_text(
    left_renderer,
    "Original: " + image_path.stem,
    0.5, 0.95, 32
)

filtered_title = add_text(
    right_renderer,
    "Gabor Response",
    0.5, 0.95, 32
)

instructions = add_text(
    controls_renderer,
    "Select a Filter or Open Image (O)",
    0.5, 0.98, 18
)

status_text = add_text(
    controls_renderer,
    "Selected Filter: Gabor",
    0.5, 0.62, 20
)


# STEP 11: Create the application window
window = vtk.vtkRenderWindow()
window.SetWindowName("VTK Multifilter Image Visualizer")
window.SetSize(1200, 800)
window.StereoRenderOff()

window.AddRenderer(left_renderer)
window.AddRenderer(right_renderer)
window.AddRenderer(controls_renderer)


# STEP 12: Enable interaction
interactor = vtk.vtkRenderWindowInteractor()
interactor.SetRenderWindow(window)

style = vtk.vtkInteractorStyleImage()
interactor.SetInteractorStyle(style)

# Prevent default VTK keyboard shortcuts
def disable_default_char(obj, event):
    pass

style.AddObserver("CharEvent", disable_default_char)


# STEP 13: Configure shared cameras
left_renderer.GetActiveCamera().ParallelProjectionOn()
left_renderer.ResetCamera()
left_renderer.GetActiveCamera().Zoom(0.85)

right_renderer.SetActiveCamera(
    left_renderer.GetActiveCamera()
)

right_renderer.ResetCameraClippingRange()


# STEP 14: Create a reusable slider function
def create_slider(title, minimum, maximum,
                  initial, y_position, label_format):

    representation = vtk.vtkSliderRepresentation2D()

    representation.SetTitleText(title)
    representation.SetMinimumValue(minimum)
    representation.SetMaximumValue(maximum)
    representation.SetValue(initial)
    representation.SetLabelFormat(label_format)

    # Slider position
    representation.GetPoint1Coordinate().SetCoordinateSystemToNormalizedDisplay()
    representation.GetPoint1Coordinate().SetValue(
        0.20, y_position
    )

    representation.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
    representation.GetPoint2Coordinate().SetValue(
        0.80, y_position
    )

    # Slider appearance
    representation.SetSliderLength(0.025)
    representation.SetSliderWidth(0.045)
    representation.SetTubeWidth(0.012)
    representation.SetEndCapLength(0.015)
    representation.SetTitleHeight(0.045)
    representation.SetLabelHeight(0.040)

    representation.GetTitleProperty().SetColor(1, 1, 1)
    representation.GetLabelProperty().SetColor(1, 1, 1)
    representation.GetSliderProperty().SetColor(0.3, 0.7, 1)
    representation.GetTubeProperty().SetColor(0.5, 0.5, 0.5)

    # Create the interactive widget
    widget = vtk.vtkSliderWidget()
    widget.SetInteractor(interactor)
    widget.SetRepresentation(representation)
    widget.SetCurrentRenderer(controls_renderer)
    widget.SetAnimationModeToAnimate()

    return widget


# STEP 15: Create sliders for all filter parameters
angle_slider = create_slider(
    "Orientation (degrees)",
    0, 180,
    parameters["angle"],
    0.14, "%.0f"
)

frequency_slider = create_slider(
    "Frequency (cycles/pixel)",
    0.05, 0.40,
    parameters["frequency"],
    0.045, "%.2f"
)

sigma_slider = create_slider(
    "Sigma (pixels)",
    0.5, 10,
    parameters["sigma"],
    0.14, "%.1f"
)

radius_slider = create_slider(
    "Radius (pixels)",
    0.5, 5,
    parameters["radius"],
    0.14, "%.1f"
)

amount_slider = create_slider(
    "Sharpening Amount",
    0, 4,
    parameters["amount"],
    0.045, "%.1f"
)

sobel_sigma_slider = create_slider(
    "Pre-smoothing (pixels)",
    0, 5,
    parameters["sobel_sigma"],
    0.14, "%.1f"
)

threshold_slider = create_slider(
    "Edge Threshold",
    0, 1,
    parameters["threshold"],
    0.045, "%.2f"
)

# STEP 16: Store all sliders in a dictionary
sliders = {
    "angle": angle_slider,
    "frequency": frequency_slider,
    "sigma": sigma_slider,
    "radius": radius_slider,
    "amount": amount_slider,
    "sobel_sigma": sobel_sigma_slider,
    "threshold": threshold_slider
}


# STEP 17: Refresh the filtered image
def refresh_image():

    new_filtered = calculate_filter()

    new_vtk_image = numpy_to_image(
        new_filtered
    )

    filtered_actor.SetInputData(new_vtk_image)

    filtered_title.SetInput(
        current_filter + " Response"
    )

    window.Render()


# STEP 17B: Open a different image and refresh both displays
def open_image():
    global image, image_path

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        selected = filedialog.askopenfilename(
            parent=root,
            title="Choose an image",
            initialdir=str(image_path.parent),
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                       ("All files", "*.*")]
        )
        if not selected:
            return

        # Keep the old image if the new image cannot be loaded or filtered.
        old_image = image
        try:
            image = load_image(selected)
            new_original = numpy_to_image(image)
            new_filtered = numpy_to_image(calculate_filter())
        except Exception as exc:
            image = old_image
            messagebox.showerror("Image error", str(exc), parent=root)
            return

        image_path = Path(selected)
        original_actor.SetInputData(new_original)
        filtered_actor.SetInputData(new_filtered)
        original_title.SetInput("Original: " + image_path.stem)
        filtered_title.SetInput(current_filter + " Response")

        # Refit the shared camera to the new image dimensions.
        left_renderer.ResetCamera()
        left_renderer.GetActiveCamera().Zoom(0.85)
        right_renderer.ResetCameraClippingRange()
        window.Render()
    finally:
        root.destroy()


# STEP 18: Respond to slider adjustments
def update_filter(obj, event):

    for name, slider in sliders.items():

        parameters[name] = (
            slider.GetRepresentation().GetValue()
        )

    refresh_image()


# Connect each slider to the callback
for slider in sliders.values():

    slider.AddObserver(
        "InteractionEvent",
        update_filter
    )


# STEP 19: Show only the relevant sliders
def update_controls():

    # Hide all sliders
    for slider in sliders.values():
        slider.EnabledOff()

    # Enable relevant sliders
    if current_filter == "Gabor":

        angle_slider.EnabledOn()
        frequency_slider.EnabledOn()

    elif current_filter == "Gaussian":

        sigma_slider.EnabledOn()

    elif current_filter == "Sobel":

        sobel_sigma_slider.EnabledOn()
        threshold_slider.EnabledOn()

    elif current_filter == "Sharpen":

        radius_slider.EnabledOn()
        amount_slider.EnabledOn()

    status_text.SetInput(
        "Selected Filter: " + current_filter
    )

    window.Render()


# STEP 20: Reset all filter parameters
def reset_parameters():

    parameters.update(defaults)

    for name, slider in sliders.items():

        slider.GetRepresentation().SetValue(
            parameters[name]
        )

    refresh_image()


# STEP 21: Handle keyboard input
def keyboard_callback(obj, event):

    global current_filter

    key = obj.GetKeySym().lower()

    if key == "1":
        current_filter = "Gabor"

    elif key == "2":
        current_filter = "Gaussian"

    elif key == "3":
        current_filter = "Sobel"

    elif key == "4":
        current_filter = "Sharpen"

    elif key == "o":
        open_image()
        return

    elif key == "r":

        reset_parameters()
        return

    else:
        return

    update_controls()
    refresh_image()
    update_button_colors()

interactor.AddObserver(
    "KeyPressEvent",
    keyboard_callback
)


# STEP 21B: Create clickable filter buttons

filter_buttons = {}

button_positions = {
    "Open Image": 0.10,
    "Gabor": 0.28,
    "Gaussian": 0.43,
    "Sobel": 0.58,
    "Sharpen": 0.73,
    "Reset": 0.90
}


def create_filter_button(name, x):

    button = add_text(
        controls_renderer,
        name,
        x, 0.82, 20
    )

    properties = button.GetTextProperty()

    properties.SetBold(True)
    properties.SetBackgroundColor(0.25, 0.25, 0.25)
    properties.SetBackgroundOpacity(1.0)
    properties.SetFrame(True)
    properties.SetFrameColor(0.5, 0.5, 0.5)

    return button


# Create all six buttons
for name, position in button_positions.items():

    filter_buttons[name] = create_filter_button(
        name,
        position
    )


# Highlight the selected filter
def update_button_colors():

    for name, button in filter_buttons.items():

        properties = button.GetTextProperty()

        if name == current_filter:

            properties.SetBackgroundColor(
                0.15, 0.40, 0.65
            )

        else:

            properties.SetBackgroundColor(
                0.25, 0.25, 0.25
            )

    window.Render()


# Respond to mouse clicks
def mouse_callback(obj, event):

    global current_filter

    x, y = interactor.GetEventPosition()

    # Check whether the mouse clicked a button
    for name, button in filter_buttons.items():

        bounds = [0.0, 0.0, 0.0, 0.0]

        button.GetBoundingBox(
            controls_renderer,
            bounds
        )

        position = (
            button.GetPositionCoordinate()
            .GetComputedDisplayValue(
                controls_renderer
            )
        )

        left = position[0] + bounds[0]
        right = position[0] + bounds[1]

        bottom = position[1] + bounds[2]
        top = position[1] + bounds[3]

        if left <= x <= right and bottom <= y <= top:

            if name == "Open Image":
                open_image()
                return

            if name == "Reset":

                reset_parameters()

            else:

                current_filter = name

                update_controls()
                refresh_image()

            update_button_colors()

            return

    # Preserve normal mouse interaction
    obj.OnLeftButtonDown()


style.AddObserver(
    "LeftButtonPressEvent",
    mouse_callback
)

# STEP 22: Start the application
window.Render()
interactor.Initialize()

update_controls()
update_button_colors()

window.Render()
interactor.Start()
