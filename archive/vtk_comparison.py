
import vtk
import numpy as np
from pathlib import Path
from skimage import io, color, filters, img_as_ubyte
from vtk.util.numpy_support import numpy_to_vtk


# STEP 1: Load the apple image
image_path = Path(__file__).parent / "apple.jpg"
image = io.imread(image_path)

# Convert to grayscale for filtering
gray = color.rgb2gray(image[:, :, :3])


# STEP 2: Apply the Gabor filter
frequency = 0.15
angle = 45

real, imaginary = filters.gabor(
    gray,
    frequency=frequency,
    theta=np.deg2rad(angle)
)

response = np.hypot(real, imaginary)

# Normalize the response for display
maximum = response.max()

if maximum > 0:
    response = response / maximum

filtered = img_as_ubyte(response)


# STEP 3: Convert NumPy images into VTK images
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


# STEP 4: Convert both images
original_vtk = numpy_to_image(
    img_as_ubyte(image[:, :, :3])
)

filtered_vtk = numpy_to_image(filtered)


# STEP 5: Create image actors
original_actor = vtk.vtkImageActor()
original_actor.SetInputData(original_vtk)

filtered_actor = vtk.vtkImageActor()
filtered_actor.SetInputData(filtered_vtk)


# STEP 6: Create two renderers
left_renderer = vtk.vtkRenderer()
left_renderer.SetViewport(0, 0, 0.5, 1)
left_renderer.SetBackground(0.15, 0.15, 0.15)
left_renderer.AddActor(original_actor)

right_renderer = vtk.vtkRenderer()
right_renderer.SetViewport(0.5, 0, 1, 1)
right_renderer.SetBackground(0.15, 0.15, 0.15)
right_renderer.AddActor(filtered_actor)


# STEP 7: Create image titles
def add_title(renderer, title):

    text = vtk.vtkTextActor()
    text.SetInput(title)

    text.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
    text.SetPosition(0.5, 0.95)

    properties = text.GetTextProperty()
    properties.SetFontSize(22)
    properties.SetColor(1, 1, 1)
    properties.SetJustificationToCentered()
    properties.SetVerticalJustificationToTop()

    renderer.AddViewProp(text)


add_title(left_renderer, "Original Apple")
add_title(right_renderer, "Gabor Response")


# STEP 8: Create the application window
window = vtk.vtkRenderWindow()
window.SetWindowName("VTK Image Processing Visualizer")
window.SetSize(1200, 700)

window.AddRenderer(left_renderer)
window.AddRenderer(right_renderer)


# STEP 9: Enable interaction
interactor = vtk.vtkRenderWindowInteractor()
interactor.SetRenderWindow(window)

style = vtk.vtkInteractorStyleImage()
interactor.SetInteractorStyle(style)


# STEP 10: Configure cameras
left_renderer.GetActiveCamera().ParallelProjectionOn()
left_renderer.ResetCamera()
left_renderer.GetActiveCamera().Zoom(0.85)

# Share the camera for synchronized navigation
right_renderer.SetActiveCamera(
    left_renderer.GetActiveCamera()
)

right_renderer.ResetCameraClippingRange()


# STEP 11: Display the application
window.Render()
interactor.Initialize()
interactor.Start()
