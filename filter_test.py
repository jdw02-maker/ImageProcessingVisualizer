
import matplotlib.pyplot as plt
from pathlib import Path
from skimage import io

from image_filters import (
    apply_gabor,
    apply_gaussian,
    apply_sobel,
    apply_sharpen
)


# STEP 1: Load the apple
image_path = Path(__file__).parent / "apple.jpg"

image = io.imread(image_path)


# STEP 2: Apply all four filters
gabor = apply_gabor(
    image,
    frequency=0.15,
    angle=45
)

gaussian = apply_gaussian(
    image,
    sigma=3
)

sobel = apply_sobel(image)

sharpen = apply_sharpen(
    image,
    radius=2,
    amount=2
)


# STEP 3: Create a comparison figure
fig, axes = plt.subplots(
    1, 5,
    figsize=(16, 5)
)

fig.suptitle(
    "Image Filter Comparison",
    fontsize=20
)


# STEP 4: Display the images
results = [
    ("Original", image),
    ("Gabor", gabor),
    ("Gaussian", gaussian),
    ("Sobel", sobel),
    ("Sharpen", sharpen)
]

for ax, (title, result) in zip(axes, results):

    if result.ndim == 2:
        ax.imshow(result, cmap="gray")
    else:
        ax.imshow(result)

    ax.set_title(title, fontsize=14)
    ax.axis("off")


plt.tight_layout()
plt.show()
