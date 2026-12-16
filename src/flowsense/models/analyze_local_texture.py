
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load the original clean image
image_path = Path(
    "data/synthetic/repeated_density/"
    "seed_0/density_150/frame_1.png"
)

image = cv2.imread(
    str(image_path),
    cv2.IMREAD_GRAYSCALE
)

if image is None:
    raise FileNotFoundError(image_path)

image = image.astype(np.float32)

# Calculate local mean and local squared mean
window_size = 21

local_mean = cv2.blur(
    image, (window_size, window_size)
)

local_squared_mean = cv2.blur(
    image**2, (window_size, window_size)
)

# Local variance = E[X²] - E[X]²
local_variance = np.maximum(
    local_squared_mean - local_mean**2,
    0
)

# Visualize
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original Particle Image")

im = axes[1].imshow(
    local_variance,
    cmap="viridis"
)
axes[1].set_title("Local Image Variance")

plt.colorbar(im, ax=axes[1], label="Local variance")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    "data/processed/local_texture_map.png",
    dpi=200
)

plt.show()

print("Mean local variance:", np.mean(local_variance))
print("Median local variance:", np.median(local_variance))
print("90th percentile:", np.percentile(local_variance, 90))
