
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load generated images
frame1 = cv2.imread(
    "data/synthetic/frame_1.png",
    cv2.IMREAD_GRAYSCALE
)

frame2 = cv2.imread(
    "data/synthetic/frame_2.png",
    cv2.IMREAD_GRAYSCALE
)

if frame1 is None or frame2 is None:
    raise FileNotFoundError("PIV images not found.")

# Divide image into 16 x 16 pixel blocks
block_size = 16

def calculate_coverage(image):

    height, width = image.shape

    coverage = []

    for y in range(0, height, block_size):
        row = []

        for x in range(0, width, block_size):

            block = image[
                y:y + block_size,
                x:x + block_size
            ]

            # Mean pixel intensity
            row.append(np.mean(block))

        coverage.append(row)

    return np.array(coverage)


coverage1 = calculate_coverage(frame1)
coverage2 = calculate_coverage(frame2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

im1 = axes[0].imshow(coverage1, cmap="viridis")
axes[0].set_title("Frame 1: Particle Coverage")
fig.colorbar(im1, ax=axes[0])

im2 = axes[1].imshow(coverage2, cmap="viridis")
axes[1].set_title("Frame 2: Particle Coverage")
fig.colorbar(im2, ax=axes[1])

plt.tight_layout()
plt.savefig(
    "data/processed/particle_coverage.png",
    dpi=200
)
plt.show()

print("Frame 1 mean intensity:", np.mean(frame1))
print("Frame 2 mean intensity:", np.mean(frame2))

# Compare boundary and interior intensity
boundary = np.zeros(frame1.shape, dtype=bool)
boundary[:20, :] = True
boundary[-20:, :] = True
boundary[:, :20] = True
boundary[:, -20:] = True

interior = ~boundary

print("Frame 1 boundary intensity:", np.mean(frame1[boundary]))
print("Frame 1 interior intensity:", np.mean(frame1[interior]))
print("Frame 2 boundary intensity:", np.mean(frame2[boundary]))
print("Frame 2 interior intensity:", np.mean(frame2[interior]))
