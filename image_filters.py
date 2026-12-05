
import numpy as np
from skimage import color, filters, img_as_float


# STEP 1: Prepare an image for processing
def prepare_image(image):

    image = img_as_float(image)

    if image.ndim == 3:
        return color.rgb2gray(image[:, :, :3])

    return image


# STEP 2: Gabor filter
def apply_gabor(image, frequency=0.15, angle=45):

    gray = prepare_image(image)

    real, imaginary = filters.gabor(
        gray,
        frequency=frequency,
        theta=np.deg2rad(angle)
    )

    response = np.hypot(real, imaginary)

    return response


# STEP 3: Gaussian filter
def apply_gaussian(image, sigma=2.0):

    gray = prepare_image(image)

    return filters.gaussian(
        gray,
        sigma=sigma
    )


# STEP 4: Sobel filter
def apply_sobel(image, sigma=0.0, threshold=0.1):

    gray = prepare_image(image)

    # Reduce noise before detecting edges
    if sigma > 0:
        gray = filters.gaussian(gray, sigma=sigma)

    # Detect edges
    response = filters.sobel(gray)

    # Remove weak edge responses
    response = np.where(
        response >= threshold,
        response,
        0
    )

    return response


# STEP 5: Sharpen filter
def apply_sharpen(image, radius=1.0, amount=1.0):

    gray = prepare_image(image)

    return filters.unsharp_mask(
        gray,
        radius=radius,
        amount=amount
    )
