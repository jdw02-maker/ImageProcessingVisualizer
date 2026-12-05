
import vtk
import numpy as np
from pathlib import Path
from skimage import io, color, filters, img_as_ubyte
from vtk.util.numpy_support import numpy_to_vtk


# STEP 1: Load the original image
image_path = Path(__file__).parent / "apple.jpg"
image = io.imread(image_path)

gray = color.rgb2gray(image[:, :, :3])


# STEP 2: Create a reusable Gabor function
def apply_gabor(frequency, angle):

    real, imaginary = filters.gabor(
        gray,
        frequency=frequency,
        theta=np.deg2rad(angle)
    )

    response = np.hypot(real, imaginary)

    maximum = response.max()

    if maximum > 0:
        response = response / maximum

    return img_as_ubyte(response)


# STEP 3: Convert NumPy arrays into VTK images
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


# STEP 4: Set initial filter parameters
initial_frequency = 0.15
initial_angle = 45

original_vtk = numpy_to_image(
    img_as_ubyte(image[:, :, :3])
)

filtered_vtk = numpy_to_image(
    apply_gabor(initial_frequency, initial_angle)
)


# STEP 5: Create image actors
original_actor = vtk.vtkImageActor()
original_actor.SetInputData(original_vtk)

filtered_actor = vtk.vtkImageActor()
filtered_actor.SetInputData(filtered_vtk)


# STEP 6: Create image renderers
left_renderer = vtk.vtkRenderer()
left_renderer.SetViewport(0, 0.25, 0.5, 1)
left_renderer.SetBackground(0.15, 0.15, 0.15)
left_renderer.AddActor(original_actor)

right_renderer = vtk.vtkRenderer()
right_renderer.SetViewport(0.5, 0.25, 1, 1)
right_renderer.SetBackground(0.15, 0.15, 0.15)
right_renderer.AddActor(filtered_actor)


# STEP 7: Create a renderer for the controls
controls_renderer = vtk.vtkRenderer()
controls_renderer.SetViewport(0, 0, 1, 0.25)
controls_renderer.SetBackground(0.10, 0.10, 0.10)


# STEP 8: Add image titles
def add_title(renderer, title):

    text = vtk.vtkTextActor()
    text.SetInput(title)

    text.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    text.SetPosition(0.5, 0.95)

    properties = text.GetTextProperty()
    properties.SetFontSize(32)
    properties.SetColor(1, 1, 1)
    properties.SetJustificationToCentered()
    properties.SetVerticalJustificationToTop()

    renderer.AddViewProp(text)


add_title(left_renderer, "Original Apple")
add_title(right_renderer, "Gabor Response")


# STEP 9: Create the application window
window = vtk.vtkRenderWindow()
window.SetWindowName("Interactive VTK Image Visualizer")
window.SetSize(1200, 800)

window.AddRenderer(left_renderer)
window.AddRenderer(right_renderer)
window.AddRenderer(controls_renderer)


# STEP 10: Enable interaction
interactor = vtk.vtkRenderWindowInteractor()
interactor.SetRenderWindow(window)

style = vtk.vtkInteractorStyleImage()
interactor.SetInteractorStyle(style)


# STEP 11: Configure shared cameras
left_renderer.GetActiveCamera().ParallelProjectionOn()
left_renderer.ResetCamera()
left_renderer.GetActiveCamera().Zoom(0.85)

right_renderer.SetActiveCamera(
    left_renderer.GetActiveCamera()
)

right_renderer.ResetCameraClippingRange()


# STEP 12: Create a reusable slider function
def create_slider(title, minimum, maximum,
                  initial, y_position, label_format):

    representation = vtk.vtkSliderRepresentation2D()

    representation.SetTitleText(title)
    representation.SetMinimumValue(minimum)
    representation.SetMaximumValue(maximum)
    representation.SetValue(initial)
    representation.SetLabelFormat(label_format)

    # Position the slider
    representation.GetPoint1Coordinate().SetCoordinateSystemToNormalizedDisplay()
    representation.GetPoint1Coordinate().SetValue(
        0.20, y_position
    )

    representation.GetPoint2Coordinate().SetCoordinateSystemToNormalizedDisplay()
    representation.GetPoint2Coordinate().SetValue(
        0.80, y_position
    )

    # Style the slider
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


# STEP 13: Create the orientation slider
angle_slider = create_slider(
    "Orientation (degrees)",
    0,
    180,
    initial_angle,
    0.16,
    "%.0f"
)


# STEP 14: Create the frequency slider
frequency_slider = create_slider(
    "Frequency (cycles/pixel)",
    0.05,
    0.40,
    initial_frequency,
    0.065,
    "%.2f"
)


# STEP 15: Create the callback function
def update_filter(obj, event):

    angle = angle_slider.GetRepresentation().GetValue()

    frequency = frequency_slider.GetRepresentation().GetValue()

    # Recalculate the Gabor response
    new_filtered = apply_gabor(frequency, angle)

    # Convert the new image to VTK
    new_vtk_image = numpy_to_image(new_filtered)

    # Replace the filtered image
    filtered_actor.SetInputData(new_vtk_image)

    # Refresh the window
    window.Render()


# STEP 16: Connect sliders to the callback
angle_slider.AddObserver(
    "EndInteractionEvent",
    update_filter
)

frequency_slider.AddObserver(
    "EndInteractionEvent",
    update_filter
)


# STEP 17: Start the application
window.Render()
interactor.Initialize()

angle_slider.EnabledOn()
frequency_slider.EnabledOn()

window.Render()
interactor.Start()
