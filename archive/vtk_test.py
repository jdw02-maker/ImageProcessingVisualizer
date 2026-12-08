
import vtk
from pathlib import Path

# STEP 1: Locate the apple image
image_path = Path(__file__).parent / "apple.jpg"

# STEP 2: Read the image
reader = vtk.vtkJPEGReader()
reader.SetFileName(str(image_path))
reader.Update()

# STEP 3: Create an image actor
actor = vtk.vtkImageActor()
actor.GetMapper().SetInputConnection(
    reader.GetOutputPort()
)

# STEP 4: Create a renderer
renderer = vtk.vtkRenderer()
renderer.AddActor(actor)
renderer.SetBackground(0.15, 0.15, 0.15)

# STEP 5: Create the application window
window = vtk.vtkRenderWindow()
window.AddRenderer(renderer)
window.SetSize(800, 600)
window.SetWindowName("My First VTK Visualizer")

# STEP 6: Enable interaction
interactor = vtk.vtkRenderWindowInteractor()
interactor.SetRenderWindow(window)

style = vtk.vtkInteractorStyleImage()
interactor.SetInteractorStyle(style)

# STEP 7: Position the camera
renderer.GetActiveCamera().ParallelProjectionOn()
renderer.ResetCamera()

# STEP 8: Display the visualization
window.Render()
interactor.Initialize()
interactor.Start()
