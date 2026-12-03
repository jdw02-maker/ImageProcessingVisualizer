
import numpy as np
from skimage import color, filters, img_as_float


# Convert an image to grayscale
def to_gray(image):
    image = img_as_float(image)

    if image.ndim == 3:
        return color.rgb2gray(image[:, :, :3])

    return image


# FILTER 1: Gabor
def apply_gabor(image, frequency=0.15, angle=45):

    gray = to_gray(image)

    real, imaginary = filters.gabor(
        gray,
        frequency=frequency,
        theta=np.deg2rad(angle)
    )

    return np.hypot(real, imaginary)


# FILTER 2: Gaussian
def apply_gaussian(image, sigma=2):

    gray = to_gray(image)

    return filters.gaussian(
        gray,
        sigma=sigma
    )


# FILTER 3: Sobel
def apply_sobel(image, threshold=0.05):

    gray = to_gray(image)

    edges = filters.sobel(gray)

    return np.where(
        edges >= threshold,
        edges,
        0
    )


# FILTER 4: Unsharp masking
def apply_sharpen(image, radius=1, amount=1):

    gray = to_gray(image)

    return filters.unsharp_mask(
        gray,
        radius=radius,
        amount=amount
    )
