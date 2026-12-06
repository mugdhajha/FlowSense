
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# --------------------------------------------------
# 1. LOAD CLEAN IMAGES
# --------------------------------------------------

input_dir = Path("data/synthetic")

frame_1 = plt.imread(input_dir / "frame_1_clean.png")
frame_2 = plt.imread(input_dir / "frame_2_clean.png")

# Convert images to grayscale intensity values (0-255)
if frame_1.ndim == 3:
    frame_1 = frame_1[..., :3].mean(axis=2) * 255

if frame_2.ndim == 3:
    frame_2 = frame_2[..., :3].mean(axis=2) * 255

frame_1 = frame_1.astype(np.float32)
frame_2 = frame_2.astype(np.float32)


# --------------------------------------------------
# 2. DEFINE NOISE LEVELS
# --------------------------------------------------

noise_levels = [0, 1.5, 5, 10, 20]

background_mean = 3

rng = np.random.default_rng(42)


# --------------------------------------------------
# 3. ADD NOISE TO IMAGES
# --------------------------------------------------

for noise_std in noise_levels:

    # Generate independent noise for the two frames
    noise_1 = rng.normal(
        background_mean, noise_std, frame_1.shape
    )

    noise_2 = rng.normal(
        background_mean, noise_std, frame_2.shape
    )

    noisy_frame_1 = np.clip(
        frame_1 + noise_1, 0, 255
    ).astype(np.uint8)

    noisy_frame_2 = np.clip(
        frame_2 + noise_2, 0, 255
    ).astype(np.uint8)

    # Create a separate folder for each noise condition
    output_dir = input_dir / f"noise_{noise_std}"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.imsave(
        output_dir / "frame_1.png",
        noisy_frame_1,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    plt.imsave(
        output_dir / "frame_2.png",
        noisy_frame_2,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    print(f"Generated images for noise std = {noise_std}")


print("\nAll noise conditions generated successfully!")
