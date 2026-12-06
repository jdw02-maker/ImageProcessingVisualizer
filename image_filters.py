
import numpy as np
from skimage import color, filters, img_as_float


# STEP 1: Prepare an image for processing
def prepare_image(image, grayscale=True):

    image = img_as_float(image)

    # Remove alpha channel if present
    if image.ndim == 3:
        image = image[:, :, :3]

    # Convert to grayscale only when requested
    if grayscale and image.ndim == 3:
        image = color.rgb2gray(image)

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

    prepared = prepare_image(
        image,
        grayscale=False
    )

    return filters.gaussian(
        prepared,
        sigma=sigma,
        channel_axis=-1 if prepared.ndim == 3 else None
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

    # Prepare the original image
    prepared = prepare_image(
        image,
        grayscale=False
    )

    # Create a blurred version
    blurred = filters.gaussian(
        prepared,
        sigma=radius,
        channel_axis=-1 if prepared.ndim == 3 else None,
        preserve_range=True
    )

    # Extract fine details
    details = prepared - blurred

    # Add enhanced details to the original
    response = prepared + amount * details

    # Keep pixel intensities within the valid range
    return np.clip(response, 0.0, 1.0)
