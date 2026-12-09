
# Image Processing Studio

### Interactive Image Processing and Scientific Visualization

A Python-based interactive image processing application that enables users to explore fundamental filtering algorithms through real-time parameter manipulation and side-by-side visualization.

Developed as a graduate-level final project for the Principles of Visualization course at Old Dominion University.

![Application Preview](screenshots/application_preview.png)

## Table of Contents

- [Project Overview](#project-overview)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Image Processing Algorithms](#image-processing-algorithms)
- [Visualization Design Principles](#visualization-design-principles)
- [Software Architecture](#software-architecture)
- [Installation](#installation)
- [User Guide](#user-guide)
- [Testing and Validation](#testing-and-validation)
- [Potential Applications](#potential-applications)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Contributors](#contributors)
- [References](#references)

## Project Overview

Image Processing Studio provides an interactive environment for investigating how image processing algorithms influence spatial detail, texture, intensity, and edge information.

Traditional image processing exercises often require users to manually modify parameters in code and rerun individual scripts. This application integrates four fundamental filtering techniques into a unified graphical interface, allowing users to observe the effects of parameter changes interactively.

The application combines computational image processing with scientific visualization to make mathematical filtering concepts more accessible and visually interpretable.

## Project Objectives

- Develop an interactive visualization application using VTK.
- Implement four fundamental image processing algorithms.
- Enable real-time exploration of adjustable filter parameters.
- Facilitate direct comparison between original and processed images.
- Apply effective visualization and user interface design principles.
- Support custom image input and processed image export.
- Provide an accessible educational environment for image processing exploration.

## Key Features

- Side-by-side original and processed image visualization
- Four interactive image processing filters
- Seven adjustable filter parameters
- Real-time visual feedback
- Three built-in preset images
- Custom image upload
- Dynamic image dimensions and color format metadata
- Grayscale intensity legends
- Context-sensitive filter descriptions
- Interactive buttons and keyboard shortcuts
- Parameter reset functionality
- Adaptive image scaling
- PNG, JPEG, and TIFF image export

## Image Processing Algorithms

### 1. Gabor Filter

The Gabor filter combines a sinusoidal wave with a Gaussian envelope to emphasize specific spatial frequencies and directional image structures.

It is particularly useful for texture analysis, directional feature detection, and spatial frequency exploration.

#### Mathematical Foundation

A two-dimensional real Gabor kernel can be expressed as:

$$
g(x,y)=
\exp\left(-\frac{x'^2+\gamma^2y'^2}{2\sigma^2}\right)
\cos\left(2\pi\frac{x'}{\lambda}+\psi\right)
$$

The rotated coordinates are defined as:

$$
x'=x\cos\theta+y\sin\theta
$$

$$
y'=-x\sin\theta+y\cos\theta
$$

The application calculates the magnitude of the complex Gabor response:

$$
R=\sqrt{R_{\mathrm{real}}^2+R_{\mathrm{imag}}^2}
$$

The response is normalized for grayscale visualization.

#### Adjustable Parameters

| Parameter | Range | Function |
|---|---|---|
| Orientation | 0–180 degrees | Controls directional sensitivity |
| Frequency | 0.05–0.40 cycles/pixel | Controls the spatial scale of detected structures |

Frequency and wavelength are inversely related:

$$
f=\frac{1}{\lambda}
$$

Other Gabor kernel parameters are handled internally by the filtering implementation rather than exposed as interactive controls.

![Gabor Filter Demonstration](screenshots/gabor_demo.png)

### 2. Gaussian Filter

Gaussian filtering smooths an image using a Gaussian-weighted neighborhood operation. It reduces high-frequency detail and can help suppress image noise.

#### Mathematical Foundation

The two-dimensional Gaussian kernel is defined as:

$$
G(x,y)=\frac{1}{2\pi\sigma^2}
\exp\left(-\frac{x^2+y^2}{2\sigma^2}\right)
$$

The filtered image is obtained through convolution:

$$
I_{\mathrm{filtered}}=I*G
$$

#### Adjustable Parameters

| Parameter | Range | Function |
|---|---|---|
| Sigma | 0.5–10 pixels | Controls the extent of smoothing |

Increasing sigma produces greater smoothing and reduces fine spatial detail.

![Gaussian Filter Demonstration](screenshots/gaussian_demo.png)

### 3. Sobel Filter

The Sobel operator estimates spatial intensity gradients to emphasize image boundaries and edges.

The implementation includes optional Gaussian pre-smoothing and thresholding to control the displayed edge response.

#### Mathematical Foundation

Horizontal and vertical gradients are estimated using convolution kernels:

$$
G_x=I*K_x
$$

$$
G_y=I*K_y
$$

The gradient magnitude is proportional to:

$$
M\propto\sqrt{G_x^2+G_y^2}
$$

Thresholding suppresses gradient responses below a selected intensity value.

#### Adjustable Parameters

| Parameter | Range | Function |
|---|---|---|
| Pre-smoothing sigma | 0–5 pixels | Reduces noise and fine details before edge detection |
| Threshold | 0–1 | Suppresses weaker edge responses |

![Sobel Filter Demonstration](screenshots/sobel_demo.png)

### 4. Sharpen Filter

Image sharpening is implemented using unsharp masking, which enhances local contrast by adding extracted spatial details back to the original image.

#### Mathematical Foundation

A Gaussian-smoothed image is calculated:

$$
I_{\mathrm{blurred}}=I*G_{\sigma}
$$

Spatial details are extracted:

$$
D=I-I_{\mathrm{blurred}}
$$

The sharpened image is calculated as:

$$
I_{\mathrm{sharp}}=I+\alpha D
$$

The resulting intensity values are clipped to the valid image intensity range.

#### Adjustable Parameters

| Parameter | Range | Function |
|---|---|---|
| Radius | 0.5–5 pixels | Controls the Gaussian smoothing scale |
| Amount | 0–4 | Controls the strength of detail enhancement |

![Sharpen Filter Demonstration](screenshots/sharpen_demo.png)

## Visualization Design Principles

The application incorporates principles of scientific visualization, visual perception, and human-computer interaction.

| Principle | Application |
|---|---|
| Comparative visualization | Side-by-side original and processed images |
| Spatial consistency | Synchronized viewing and consistent image alignment |
| Visual encoding | Grayscale intensity represents filter response magnitude |
| Interactive exploration | Adjustable sliders provide immediate visual feedback |
| Affordance | Buttons and sliders communicate available interactions |
| Visual hierarchy | Typography, color, and spacing organize interface elements |
| Learnability | Numbered instructions and dynamic filter descriptions |
| Feedback | Active selections are highlighted |
| User control | Reset functionality supports repeatable exploration |
| Consistency | A unified interface is maintained across all filters |

The interface uses a dark background, consistent typography, and blue accent colors to distinguish active controls from inactive elements.

## Software Architecture

The application separates image processing operations from graphical interface functionality.

| Technology | Responsibility |
|---|---|
| Python | Application development |
| VTK | Image rendering and interactive visualization |
| NumPy | Numerical calculations and image arrays |
| scikit-image | Image filtering and image input/output |
| Tkinter | Image upload and save dialogs |

### Processing Workflow

```mermaid
flowchart TD
    A[Select or Upload Image] --> B[Load Image Array]
    B --> C[Select Filter]
    C --> D[Adjust Parameters]
    D --> E[Apply Image Processing Algorithm]
    E --> F[Prepare Display Intensities]
    F --> G[Convert NumPy Array to VTK Image]
    G --> H[Render Processed Image]
    H --> I[Compare Images]
    I --> D
    I --> J[Export Processed Image]
```

### Repository Structure

```text
ImageProcessingVisualizer/
│
├── vtk_gui.py
├── image_filters.py
├── apple.jpg
├── tree.jpg
├── pikachu.jpg
├── requirements.txt
├── README.md
├── .gitignore
├── .gitattributes
│
├── screenshots/
│   ├── application_preview.png
│   ├── gabor_demo.png
│   ├── gaussian_demo.png
│   ├── sobel_demo.png
│   └── sharpen_demo.png
│
└── archive/
    └── Earlier development prototypes
```

- `vtk_gui.py`: Main application, rendering, interface controls, and image export.
- `image_filters.py`: Image preparation and filtering algorithms.
- `screenshots/`: Application demonstrations.
- `archive/`: Earlier development and testing prototypes.

## Installation

### Requirements

- Python 3.12 recommended
- VTK
- NumPy
- scikit-image
- Tkinter

### Windows Setup

Clone or download the repository and open a terminal in the project directory.

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch the application:

```powershell
.\.venv\Scripts\python.exe vtk_gui.py
```

## User Guide

1. Select a preset image or upload a custom image.
2. Select an image processing filter.
3. Adjust the available filter parameters.
4. Observe changes in the processed image.
5. Compare the original and processed images.
6. Export the processed image if desired.

Select Reset to restore the default filter parameters.

### Keyboard Shortcuts

| Key | Action |
|---|---|
| 1 | Gabor filter |
| 2 | Gaussian filter |
| 3 | Sobel filter |
| 4 | Sharpen filter |
| A | Apple image |
| T | Tree image |
| P | Pikachu image |
| O | Upload custom image |
| R | Reset parameters |
| S | Save processed image |

### Image Export

Processed images can be exported in the following formats:

- PNG
- JPEG
- TIFF

Exported images retain the processed image's pixel dimensions and represent its display intensities.

## Testing and Validation

The application underwent manual functional, usability, and stability testing.

### Comprehensive Testing Results

| Testing Category | Passed | Total |
|---|---:|---:|
| Image selection and upload | 9 | 9 |
| Filter functionality | 10 | 10 |
| Scientific visualization | 9 | 9 |
| Interface and usability | 8 | 8 |
| Image export | 9 | 9 |
| Stability and reliability | 6 | 6 |
| **Total** | **51** | **51** |

**Manual test pass rate: 100%**

### Regression Testing

Following repository organization, eight additional regression tests were conducted to verify that the final application remained functional.

All eight regression tests passed.

Testing included application startup, preset image selection, all four filters, custom image upload, and processed image export.

These results demonstrate successful operation under the tested conditions and do not constitute formal quantitative algorithm validation.


### Clean Environment Reproducibility Testing

A separate Python 3.12.10 virtual environment was created to verify that the application could be installed and executed independently using the documented requirements.txt file.

| Test | Result |
|---|---|
| Dependency installation | Pass |
| Dependency compatibility | Pass |
| Application startup | Pass |
| Preset image selection | Pass |
| Gabor filtering | Pass |
| Gaussian filtering | Pass |
| Sobel filtering | Pass |
| Sharpen filtering | Pass |
| Custom image upload | Pass |
| Processed image export | Pass |

All 10 reproducibility tests passed.

### Overall Testing Summary

| Testing Phase | Passed | Total |
|---|---:|---:|
| Comprehensive application testing | 51 | 51 |
| Post-organization regression testing | 8 | 8 |
| Clean environment reproducibility testing | 10 | 10 |
| **Total** | **69** | **69** |

**Overall manual test pass rate: 100%**

These results demonstrate application functionality, stability, usability, and installation reproducibility under the tested conditions.

## Potential Applications

Image Processing Studio provides an educational platform for exploring image processing techniques relevant to:

- Biomedical imaging
- Cell microscopy
- Histological image analysis
- Biomaterial surface characterization
- Texture analysis
- Computer vision
- Digital photography

For biomedical imaging, Gaussian smoothing can assist with noise reduction, Sobel filtering can emphasize boundaries, and Gabor filtering can highlight directional structures and textures.

The application is intended for educational exploration rather than clinical diagnosis.

## Limitations

- Processing is limited to two-dimensional images.
- Large images may require additional processing time.
- Image filtering is performed on the CPU.
- Only selected filter parameters are exposed to users.
- Exported images represent display intensities rather than raw quantitative filter responses.
- Gabor response normalization may limit quantitative comparisons across parameter settings.
- The application has not undergone clinical or quantitative algorithm validation.

## Future Improvements

- Additional Gabor kernel parameters
- Multi-orientation Gabor filter banks
- Interactive intensity histograms
- Quantitative image analysis
- Image segmentation algorithms
- Region-of-interest selection
- Batch image processing
- GPU-accelerated processing
- Three-dimensional biomedical image visualization

## Contributors

- Jazmyne Walker
- Catherine Chonai
- Jaida Merritt 


## Image Credits

- Apple image: (https://www.pinterest.com/pin/776800635750808514/)
- Tree image: (https://stockcake.com/i/serene-willow-tree_595523_343263)
<img width="680" height="53" alt="image" src="https://github.com/user-attachments/assets/2f491c9c-2dcb-4763-8a4e-683aae9598fb" />

- Pikachu image: (https://pokemon-ash-pikachu-stronger-normal-best-battles-moments-listscreenrant.com//)
<img width="1019" height="53" alt="image" src="https://github.com/user-attachments/assets/b165eabe-1fe1-476d-8668-1ca15e67d5cf" />


Preset images are used for educational image processing demonstrations.

## References

1. Visualization Toolkit. https://vtk.org/
2. VTK Documentation. https://docs.vtk.org/
3. scikit-image Documentation. https://scikit-image.org/docs/stable/
4. NumPy Documentation. https://numpy.org/doc/
5. Python Documentation. https://docs.python.org/3/

## Acknowledgments

Developed as part of the Principles of Visualization graduate course at Old Dominion University.
