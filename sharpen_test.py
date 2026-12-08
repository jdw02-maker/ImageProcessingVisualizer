import numpy as np
from skimage import io, img_as_ubyte
from pathlib import Path
from image_filters import apply_sharpen

# Load the Pikachu image
folder = Path(__file__).resolve().parent
image = io.imread(folder / "pikachu.jpg")

# Apply sharpening
result = apply_sharpen(
    image,
    radius=1.0,
    amount=2.0
)

# Inspect the calculated image
print("Original shape:", image.shape)
print("Sharpened shape:", result.shape)
print("Minimum:", result.min())
print("Maximum:", result.max())
print("Mean:", result.mean())
print("Invalid values:", np.isnan(result).sum())

# Save the sharpened image
io.imsave(
    folder / "sharpen_result.png",
    img_as_ubyte(np.clip(result, 0, 1))
)