
from skimage import io, color, filters, img_as_float
import matplotlib.pyplot as plt
import numpy as np

# 1. Load the apple image
image = io.imread("apple.jpg")

# 2. Convert the image to grayscale
gray = color.rgb2gray(image[:, :, :3])

# 3. Apply a Gabor filter
real, imaginary = filters.gabor(
    gray,
    frequency=0.15,
    theta=np.deg2rad(45)
)

# 4. Calculate the Gabor response magnitude
gabor_image = np.hypot(real, imaginary)

# 5. Display both images
fig, axes = plt.subplots(1, 2)

axes[0].imshow(image)
axes[0].set_title("Original Apple")

axes[1].imshow(gabor_image, cmap="gray")
axes[1].set_title("Gabor Filter")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()
