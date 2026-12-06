
import cv2
import numpy as np
from pathlib import Path


# ----------------------------------------
# 1. LOAD CLEAN PARTICLE IMAGES
# ----------------------------------------

input_dir = Path("data/synthetic")

frame_1 = cv2.imread(
    str(input_dir / "frame_1_clean.png"),
    cv2.IMREAD_GRAYSCALE
)

frame_2 = cv2.imread(
    str(input_dir / "frame_2_clean.png"),
    cv2.IMREAD_GRAYSCALE
)

if frame_1 is None or frame_2 is None:
    raise FileNotFoundError("Clean images not found.")

frame_1 = frame_1.astype(np.float32)
frame_2 = frame_2.astype(np.float32)


# ----------------------------------------
# 2. DEFINE EXPERIMENT CONDITIONS
# ----------------------------------------

noise_levels = [0, 1.5, 5, 10, 20]

num_seeds = 10

background_mean = 3

output_root = input_dir / "repeated_noise"


# ----------------------------------------
# 3. GENERATE REPEATED NOISE CONDITIONS
# ----------------------------------------

for seed in range(num_seeds):

    # Each seed gets a different noise realization
    rng = np.random.default_rng(seed)

    # Generate standard normal noise patterns
    # These same patterns will be reused across
    # all noise levels for this seed.

    standard_noise_1 = rng.normal(
        0, 1, frame_1.shape
    )

    standard_noise_2 = rng.normal(
        0, 1, frame_2.shape
    )

    for noise_std in noise_levels:

        # Scale the same noise patterns
        # to create different noise intensities.

        noise_1 = (
            background_mean +
            noise_std * standard_noise_1
        )

        noise_2 = (
            background_mean +
            noise_std * standard_noise_2
        )

        noisy_frame_1 = np.clip(
            frame_1 + noise_1, 0, 255
        ).astype(np.uint8)

        noisy_frame_2 = np.clip(
            frame_2 + noise_2, 0, 255
        ).astype(np.uint8)

        # Create output directory
        output_dir = (
            output_root /
            f"seed_{seed}" /
            f"noise_{noise_std}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(
            str(output_dir / "frame_1.png"),
            noisy_frame_1
        )

        cv2.imwrite(
            str(output_dir / "frame_2.png"),
            noisy_frame_2
        )

        print(
            f"Seed {seed} | Noise {noise_std} generated"
        )


print("\nAll repeated noise conditions generated!")
print("Total seeds:", num_seeds)
print("Noise levels:", noise_levels)
print("Total evaluations:", num_seeds * len(noise_levels))
