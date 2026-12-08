
import vtk
import numpy as np
import math
from pathlib import Path
from tkinter import Tk, filedialog, messagebox
from skimage import io, img_as_ubyte
from vtk.util.numpy_support import numpy_to_vtk


# INTERFACE THEME
THEME = {
    "image_background": (0.082, 0.098, 0.122),
    "controls_background": (0.125, 0.149, 0.184),
    "button_inactive": (0.204, 0.239, 0.286),
    "button_active": (0.145, 0.388, 0.651),
    "button_border": (0.32, 0.37, 0.44),
    "text_primary": (0.949, 0.957, 0.973),
    "text_secondary": (0.65, 0.70, 0.77),
    "accent": (0.376, 0.647, 0.980),
    "slider_track": (0.28, 0.33, 0.40),
    "controls_background": (0.082, 0.098, 0.122),
    "panel_background": (0.125, 0.149, 0.184),
}


# Import our reusable filter functions
from image_filters import (
    apply_gabor,
    apply_gaussian,
    apply_sobel,
    apply_sharpen
)


# STEP 1: Define and load available images

project_folder = Path(__file__).resolve().parent

preset_images = {
    "Apple": project_folder / "apple.jpg",
    "Tree": project_folder / "tree.jpg",
    "Pikachu": project_folder / "pikachu.jpg"
}

current_image = "Apple"


def load_image(path):

    array = io.imread(path)

    # Convert grayscale images to RGB
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)

    # Handle RGB and RGBA images
    elif array.ndim == 3 and array.shape[2] in (3, 4):
        array = array[:, :, :3]

    else:
        raise ValueError("Unsupported image format.")

    return img_as_ubyte(array)


# Load the default image
image_path = preset_images[current_image]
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


# Information about each filter
filter_descriptions = {
    "Gabor": "Detects directional textures and spatial frequencies.",
    "Gaussian": "Smooths images and reduces high-frequency noise.",
    "Sobel": "Detects boundaries through intensity gradients.",
    "Sharpen": "Enhances fine details using unsharp masking."
}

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

    array = np.asarray(array)

    # Convert pixel values to unsigned 8-bit integers
    if array.dtype != np.uint8:
        array = img_as_ubyte(np.clip(array, 0, 1))

    # Convert grayscale images to three-channel RGB
    if array.ndim == 2:
        array = np.repeat(
            array[:, :, None], 3, axis=2
        )

    elif array.ndim == 3 and array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)

    elif array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]

    # Verify that the image is RGB
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Unsupported image shape.")

    # Correct image orientation for VTK
    array = np.flipud(array)
    array = np.ascontiguousarray(array)

    height, width = array.shape[:2]

    # Group RGB values for every pixel
    pixels = array.reshape(-1, 3)

    # Convert NumPy data into VTK data
    vtk_array = numpy_to_vtk(
        num_array=pixels,
        deep=True,
        array_type=vtk.VTK_UNSIGNED_CHAR
    )

    # Create the VTK image
    vtk_image = vtk.vtkImageData()
    vtk_image.SetDimensions(width, height, 1)
    vtk_image.GetPointData().SetScalars(vtk_array)
    vtk_image.Modified()

    # Debugging information
    print("Array shape:", array.shape)
    print("Pixel range:", array.min(), array.max())
    print("Components:", vtk_array.GetNumberOfComponents())
    print("VTK tuples:", vtk_array.GetNumberOfTuples())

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

original_vtk = numpy_to_image(image)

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
left_renderer.SetViewport(0, 0.40, 0.5, 1)
left_renderer.SetBackground(*THEME["image_background"])
left_renderer.AddActor(original_actor)

right_renderer = vtk.vtkRenderer()
right_renderer.SetViewport(0.5, 0.40, 1, 1)
right_renderer.SetBackground(*THEME["image_background"])
right_renderer.AddActor(filtered_actor)


# STEP 8B: Create grayscale intensity legend

gray_lookup = vtk.vtkLookupTable()

gray_lookup.SetNumberOfTableValues(256)
gray_lookup.SetTableRange(0.0, 1.0)

gray_lookup.Build()

# Assign grayscale colors from black to white
for i in range(256):

    intensity = i / 255.0

    gray_lookup.SetTableValue(
        i,
        intensity,
        intensity,
        intensity,
        1.0
    )


# Create the intensity legend
scalar_bar = vtk.vtkScalarBarActor()

scalar_bar.SetLookupTable(gray_lookup)
scalar_bar.SetTitle("Response")
scalar_bar.SetNumberOfLabels(3)
scalar_bar.SetLabelFormat("%.1f")

scalar_bar.SetOrientationToVertical()

# Position the legend beside the filtered image
scalar_bar.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()

scalar_bar.SetPosition(0.85, 0.30)
scalar_bar.SetWidth(0.10)
scalar_bar.SetHeight(0.40)
scalar_bar.SetBarRatio(0.25)

# Add spacing around legend text
scalar_bar.SetVerticalTitleSeparation(10)
scalar_bar.SetTextPad(5)

# Style the legend text
scalar_bar.UnconstrainedFontSizeOn()
scalar_bar.GetTitleTextProperty().SetFontSize(13)
scalar_bar.GetTitleTextProperty().SetColor(
    *THEME["text_primary"]
)

scalar_bar.GetLabelTextProperty().SetFontSize(12)
scalar_bar.GetLabelTextProperty().SetColor(
    *THEME["text_secondary"]
)

scalar_bar.GetTitleTextProperty().SetBold(False)
scalar_bar.GetTitleTextProperty().SetItalic(False)

scalar_bar.GetLabelTextProperty().SetBold(False)
scalar_bar.GetLabelTextProperty().SetItalic(False)

right_renderer.AddViewProp(scalar_bar)

# STEP 9: Create the controls renderer
controls_renderer = vtk.vtkRenderer()
controls_renderer.SetViewport(0, 0, 1, 0.40)
controls_renderer.SetBackground(*THEME["controls_background"])


# STEP 9B: Create reusable rounded rectangles
def create_rounded_rectangle(
    renderer, x, y, width, height, color,
    radius_x=0.009, radius_y=0.035
):

    points = vtk.vtkPoints()

    # Define the four rounded corners
    corners = [
        (x + width - radius_x,
         y + radius_y, -90, 0),

        (x + width - radius_x,
         y + height - radius_y, 0, 90),

        (x + radius_x,
         y + height - radius_y, 90, 180),

        (x + radius_x,
         y + radius_y, 180, 270)
    ]

    # Generate smooth curved corners
    for cx, cy, start, end in corners:

        for i in range(13):

            angle = math.radians(
                start + (end - start) * i / 12
            )

            px = cx + radius_x * math.cos(angle)
            py = cy + radius_y * math.sin(angle)

            points.InsertNextPoint(px, py, 0)

    polygon = vtk.vtkPolygon()

    polygon.GetPointIds().SetNumberOfIds(
        points.GetNumberOfPoints()
    )

    for i in range(points.GetNumberOfPoints()):
        polygon.GetPointIds().SetId(i, i)

    cells = vtk.vtkCellArray()
    cells.InsertNextCell(polygon)

    geometry = vtk.vtkPolyData()
    geometry.SetPoints(points)
    geometry.SetPolys(cells)

    coordinate = vtk.vtkCoordinate()
    coordinate.SetCoordinateSystemToNormalizedViewport()

    mapper = vtk.vtkPolyDataMapper2D()
    mapper.SetInputData(geometry)
    mapper.SetTransformCoordinate(coordinate)

    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)

    renderer.AddViewProp(actor)

    return actor

# Create the main control panel
control_panel = create_rounded_rectangle(
    controls_renderer,
    0.015,
    0.015,
    0.97,
    0.98,
    THEME["panel_background"],
    radius_x=0.012,
    radius_y=0.045
)

# STEP 10: Create reusable text actors
def add_text(renderer, title, x, y, font_size):

    text = vtk.vtkTextActor()
    text.SetInput(title)
    text.SetTextScaleModeToNone()

    text.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    text.SetPosition(x, y)

    properties = text.GetTextProperty()

    properties.SetFontFamilyToArial()
    properties.SetFontSize(font_size)
    properties.SetColor(*THEME["text_primary"])

    properties.SetBold(False)
    properties.SetItalic(False)
    properties.SetShadow(False)

    properties.SetJustificationToCentered()
    properties.SetVerticalJustificationToTop()

    renderer.AddViewProp(text)

    return text


original_title = add_text(
    left_renderer,
    "Original: " + current_image,
    0.5, 0.98, 24
)

filtered_title = add_text(
    right_renderer,
    "Gabor Response",
    0.5, 0.98, 24
)

# Style the image titles
for heading in (original_title, filtered_title):

    heading.GetTextProperty().SetBold(True)
    heading.GetTextProperty().SetFontSize(22)
    
# Display image information
original_info = add_text(
    left_renderer,
    "",
    0.5, 0.055, 14
)

filtered_info = add_text(
    right_renderer,
    "",
    0.5, 0.055, 14
)

original_info.GetTextProperty().SetColor(
    *THEME["text_secondary"]
)

filtered_info.GetTextProperty().SetColor(
    *THEME["text_secondary"]
)


# Step 1: Image selection instructions
image_instructions = add_text(
    controls_renderer,
    "Step 1: Choose a picture",
    0.5, 0.98, 16
)

# Step 2: Filter selection instructions
instructions = add_text(
    controls_renderer,
    "Step 2: Choose a filter",
    0.5, 0.76, 16
)


# Create the filter explanation heading
description_heading = add_text(
    controls_renderer,
    "How this works:",
    0.5, 0.53, 15
)

description_heading.GetTextProperty().SetColor(
    *THEME["accent"]
)

description_heading.GetTextProperty().SetBold(True)

description_heading.GetTextProperty().SetJustificationToLeft()


# Create the dynamic filter description
status_text = add_text(
    controls_renderer,
    filter_descriptions[current_filter],
    0.5, 0.53, 15
)

status_text.GetTextProperty().SetColor(
    *THEME["text_secondary"]
)

status_text.GetTextProperty().SetJustificationToLeft()


# Step 3: Slider instructions
slider_instructions = add_text(
    controls_renderer,
    "Step 3: Adjust the sliders and have fun!",
    0.38, 0.44, 16
)

slider_instructions.GetTextProperty().SetColor(
    *THEME["text_primary"]
)


# Style the instructional headings
for heading in (
    image_instructions,
    instructions,
    slider_instructions
):
    heading.GetTextProperty().SetBold(True)
    heading.GetTextProperty().SetFontSize(16)
    heading.GetTextProperty().SetColor(
        *THEME["text_primary"]
    )

# Step 4: Save instructions
save_instructions = add_text(
    controls_renderer,
    "Step 4: Save your results",
    0.85, 0.44, 16
)

save_instructions.GetTextProperty().SetBold(True)

# Keyboard shortcut reminder
save_hint = add_text(
    controls_renderer,
    "Shortcut: S",
    0.85, 0.14, 12
)

save_hint.GetTextProperty().SetColor(
    *THEME["text_secondary"]
)

# STEP 11: Create the application window
window = vtk.vtkRenderWindow()
window.SetWindowName("Image Processing Studio")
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

def fit_images_to_view():

    height, width = image.shape[:2]

    camera = left_renderer.GetActiveCamera()

    camera.ParallelProjectionOn()

    # Calculate the available viewport dimensions
    window_width, window_height = window.GetSize()

    viewport_width = max(window_width * 0.5, 1)
    viewport_height = max(window_height * 0.60, 1)

    viewport_aspect = viewport_width / viewport_height

    # Calculate the scale needed to fit the image
    height_scale = height / 2
    width_scale = width / (2 * viewport_aspect)

    # Center the camera on the image
    center_x = (width - 1) / 2
    center_y = (height - 1) / 2

    camera.SetFocalPoint(center_x, center_y, 0)
    camera.SetPosition(center_x, center_y, 1000)
    camera.SetViewUp(0, 1, 0)

    # Fit the image with additional spacing
    camera.SetParallelScale(
        max(height_scale, width_scale) * 1.35
    )

    # Share the camera between both images
    right_renderer.SetActiveCamera(camera)

    left_renderer.ResetCameraClippingRange()
    right_renderer.ResetCameraClippingRange()


fit_images_to_view()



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
        0.10, y_position
    )

    representation.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
    representation.GetPoint2Coordinate().SetValue(
        0.66, y_position
    )

   
    # Modern slider dimensions
    representation.SetSliderLength(0.018)
    representation.SetSliderWidth(0.045)
    representation.SetTubeWidth(0.015)
    representation.SetEndCapLength(0.0)
    representation.SetEndCapWidth(0.0)

    representation.SetTitleHeight(0.045)
    representation.SetLabelHeight(0.040)

    representation.GetTitleProperty().SetColor(
        *THEME["text_primary"]
    )

    representation.GetLabelProperty().SetColor(
        *THEME["text_primary"]
    )

    representation.GetSliderProperty().SetColor(
        *THEME["accent"]
    )

    representation.GetTubeProperty().SetColor(
        *THEME["slider_track"]
    )

    representation.GetCapProperty().SetColor(
        *THEME["text_secondary"]
    )

    representation.GetSelectedProperty().SetColor(
        *THEME["button_active"]
    )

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
    0.12, "%.0f"
)

frequency_slider = create_slider(
    "Frequency (cycles/pixel)",
    0.05, 0.40,
    parameters["frequency"],
    0.05, "%.2f"
)

sigma_slider = create_slider(
    "Sigma (pixels)",
    0.5, 10,
    parameters["sigma"],
    0.12, "%.1f"
)

radius_slider = create_slider(
    "Radius (pixels)",
    0.5, 5,
    parameters["radius"],
    0.12, "%.1f"
)

amount_slider = create_slider(
    "Sharpening Amount",
    0, 4,
    parameters["amount"],
    0.05, "%.1f"
)

sobel_sigma_slider = create_slider(
    "Pre-smoothing (pixels)",
    0, 5,
    parameters["sobel_sigma"],
    0.12, "%.1f"
)

threshold_slider = create_slider(
    "Edge Threshold",
    0, 1,
    parameters["threshold"],
    0.05, "%.2f"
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



# Update image dimensions and color information
def update_image_info():

    height, width = image.shape[:2]

    original_mode = (
        "RGB" if image.ndim == 3 else "Grayscale"
    )

    original_info.SetInput(
        f"{width} x {height} pixels | {original_mode}"
    )

    # Determine the scientific output mode
    filtered_mode = (
        "Grayscale"
        if current_filter in ("Gabor", "Sobel")
        else "RGB"
    )

    filtered_info.SetInput(
        f"{width} x {height} pixels | {filtered_mode}"
    )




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

    update_image_info()

    window.Render()


# Update the intensity legend
def update_intensity_legend():

    if current_filter == "Gabor":

        scalar_bar.SetTitle("Relative")
        scalar_bar.SetVisibility(True)

    elif current_filter == "Sobel":

        scalar_bar.SetTitle("Edge")
        scalar_bar.SetVisibility(True)

    else:

        scalar_bar.SetVisibility(False)



# STEP 17B: Switch between images

def select_image(path, name):

    global image, image_path, current_image

    old_image = image

    try:
        image = load_image(path)

        new_original = numpy_to_image(image)

        new_filtered = numpy_to_image(
            calculate_filter()
        )

    except Exception as exc:

        image = old_image

        messagebox.showerror(
            "Image Error",
            str(exc)
        )

        return

    image_path = Path(path)
    current_image = name

    original_actor.SetInputData(new_original)
    filtered_actor.SetInputData(new_filtered)

    original_title.SetInput(
        "Original: " + current_image
    )

    filtered_title.SetInput(
        current_filter + " Response"
    )

        # Adjust camera for different image dimensions
    fit_images_to_view()

    # Update image dimensions and color information
    update_image_info()

    # Highlight the selected image button
    update_button_colors()

    # Redraw the application
    window.Render()

    # STEP 17C: Upload a custom image

def upload_image():

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:

        selected = filedialog.askopenfilename(
            parent=root,
            title="Choose an image",
            initialdir=str(project_folder),
            filetypes=[
                ("Image files",
                 "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("All files", "*.*")
            ]
        )

        if selected:

            select_image(
                selected,
                Path(selected).stem
            )

    finally:

        root.destroy()



# STEP 17D: Save the processed image
def save_processed_image():

    print("Opening save dialog...")

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:

        # Generate a suggested filename
        image_name = Path(image_path).stem

        default_filename = (
            f"{image_name}_{current_filter.lower()}.png"
        )

        # Ask the user where to save the image
        save_path = filedialog.asksaveasfilename(
            parent=root,
            title="Save Processed Image",
            initialfile=default_filename,
            initialdir=str(Path.home()),
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg"),
                ("TIFF Image", "*.tiff")
            ]
        )

        # Stop if the user cancels
        if not save_path:
            return

        # Calculate the current filtered result
        output = calculate_filter()

        # Store grayscale responses as grayscale images
        if current_filter in ("Gabor", "Sobel"):

            if output.ndim == 3:
                output = output[:, :, 0]

        # Save the processed image
        io.imsave(
            save_path,
            output,
            check_contrast=False
        )

        print("Image saved:", save_path)

        # Confirm successful export
        messagebox.showinfo(
            "Image Saved",
            f"Your processed image was saved to:\n\n{save_path}",
            parent=root
        )

    except Exception as error:

        print("Save Error:", error)

        messagebox.showerror(
            "Save Error",
            str(error),
            parent=root
        )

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


# Center the explanation above Step 3
def update_description_layout():

    heading_size = [0.0, 0.0]
    description_size = [0.0, 0.0]

    description_heading.GetSize(
        controls_renderer,
        heading_size
    )

    status_text.GetSize(
        controls_renderer,
        description_size
    )

    viewport_width = controls_renderer.GetSize()[0]

    if viewport_width <= 0:
        return

    gap = 8

    total_width = (
        heading_size[0]
        + gap
        + description_size[0]
    )

    # Align with Step 3 and the sliders
    start_x = (viewport_width * 0.38) - (total_width / 2)

    description_heading.SetPosition(
        start_x / viewport_width,
        0.53
    )

    status_text.SetPosition(
        (start_x + heading_size[0] + gap)
        / viewport_width,
        0.53
    )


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

        # Update and center the filter explanation
    status_text.SetInput(
        filter_descriptions[current_filter]
    )

    update_description_layout()

    # Update the intensity legend
    update_intensity_legend()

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

    # Save processed image using the S key
    if key == "s":
        save_processed_image()
        return

    print("Key pressed:", key)


    if key == "1":
        current_filter = "Gabor"

    elif key == "2":
        current_filter = "Gaussian"

    elif key == "3":
        current_filter = "Sobel"

    elif key == "4":
        current_filter = "Sharpen"

    elif key == "r":
        reset_parameters()
        return

    elif key == "a":
        select_image(preset_images["Apple"], "Apple")
        return

    elif key == "t":
        select_image(preset_images["Tree"], "Tree")
        return

    elif key == "p":
        select_image(preset_images["Pikachu"], "Pikachu")
        return

    elif key == "o":
        upload_image()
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



# STEP 21B: Create modern clickable image and filter buttons

image_buttons = {}
filter_buttons = {}

# Define image button positions
image_button_positions = {
    "Apple": 0.14,
    "Tree": 0.38,
    "Pikachu": 0.62,
    "Upload Image": 0.86
}

# Define filter button positions
filter_button_positions = {
    "Gabor": 0.12,
    "Gaussian": 0.31,
    "Sobel": 0.50,
    "Sharpen": 0.69,
    "Reset": 0.88
}


# Create a reusable modern button
def create_button(name, x, y):

    # Set consistent button widths
    if name in image_button_positions:
        width = 0.22
    else:
        width = 0.17

    height = 0.095

    left = x - width / 2
    bottom = y - height

    # Create rounded button background
    background = create_rounded_rectangle(
        controls_renderer,
        left,
        bottom,
        width,
        height,
        THEME["button_inactive"]
    )

    # Create centered button text
    label = add_text(
        controls_renderer,
        name,
        x,
        bottom + height / 2,
        16
    )

    properties = label.GetTextProperty()

    properties.SetBold(True)
    properties.SetBackgroundOpacity(0.0)
    properties.SetFrame(False)
    properties.SetVerticalJustificationToCentered()

    # Draw text above the background
    label.SetLayerNumber(1)

    # Store button components and clickable boundaries
    return {
        "background": background,
        "label": label,
        "bounds": (
            left,
            bottom,
            left + width,
            bottom + height
        )
    }


# Create image selection buttons
for name, position in image_button_positions.items():

    image_buttons[name] = create_button(
        name,
        position,
        0.88
    )


# Create filter selection buttons
for name, position in filter_button_positions.items():

    filter_buttons[name] = create_button(
        name,
        position,
        0.65
    )

# Create the save image button
save_button = create_button(
    "Save Image",
    0.85,
    0.31
)

# Give the save button a blue background
save_button["background"].GetProperty().SetColor(
    *THEME["button_active"]
)


# Highlight the selected image and filter
def update_button_colors():

    # Update image button colors
    for name, button in image_buttons.items():

        selected = (
            name in preset_images
            and image_path == preset_images[name]
        ) or (
            name == "Upload Image"
            and image_path not in preset_images.values()
        )

        color = (
            THEME["button_active"]
            if selected
            else THEME["button_inactive"]
        )

        button["background"].GetProperty().SetColor(
            *color
        )

    # Update filter button colors
    for name, button in filter_buttons.items():

        color = (
            THEME["button_active"]
            if name == current_filter
            else THEME["button_inactive"]
        )

        button["background"].GetProperty().SetColor(
            *color
        )

    window.Render()


# Determine whether a button was clicked
def button_clicked(button, x, y):

    origin_x, origin_y = controls_renderer.GetOrigin()

    width, height = controls_renderer.GetSize()

    if width <= 0 or height <= 0:
        return False

    # Convert mouse position to viewport coordinates
    nx = (x - origin_x) / width
    ny = (y - origin_y) / height

    # Retrieve button boundaries
    left, bottom, right, top = button["bounds"]

    # Check whether the mouse is inside the button
    return (
        left <= nx <= right
        and bottom <= ny <= top
    )


# Respond to mouse clicks
def mouse_callback(obj, event):

    global current_filter

    x, y = interactor.GetEventPosition()

    # Check whether the save button was clicked
    if button_clicked(save_button, x, y):

        save_processed_image()

        return

    # Check image selection buttons
    for name, button in image_buttons.items():

        if button_clicked(button, x, y):

            if name == "Upload Image":

                upload_image()

            else:

                select_image(
                    preset_images[name],
                    name
                )

            return

    # Check filter selection buttons
    for name, button in filter_buttons.items():

        if button_clicked(button, x, y):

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


# Connect mouse clicks to the callback
style.AddObserver(
    "LeftButtonPressEvent",
    mouse_callback
)


# STEP 22: Start the application
window.Render()
interactor.Initialize()

update_controls()
update_button_colors()
update_image_info()

window.Render()

# Keep the filter explanation centered when resizing
def resize_description(obj, event):
    update_description_layout()

window.AddObserver(
    "WindowResizeEvent",
    resize_description
)
interactor.Start()
