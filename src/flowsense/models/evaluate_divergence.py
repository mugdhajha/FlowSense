
import cv2
import numpy as np

from pathlib import Path


# --------------------------------------------------
# 1. EXPERIMENT SETTINGS
# --------------------------------------------------

data_dir = Path("data/synthetic/repeated_density")

seed = 0
particle_count = 900

x_min, x_max = -3, 8
y_min, y_max = -3, 3

frame_interval = 0.1


# --------------------------------------------------
# 2. LOAD PIV IMAGE PAIR
# --------------------------------------------------

condition_dir = (
    data_dir /
    f"seed_{seed}" /
    f"density_{particle_count}"
)

frame1 = cv2.imread(
    str(condition_dir / "frame_1.png"),
    cv2.IMREAD_GRAYSCALE
)

frame2 = cv2.imread(
    str(condition_dir / "frame_2.png"),
    cv2.IMREAD_GRAYSCALE
)

if frame1 is None or frame2 is None:
    raise FileNotFoundError(
        f"Could not load images from {condition_dir}"
    )

height, width = frame1.shape

print("Image dimensions:", width, "x", height)


# --------------------------------------------------
# 3. CONVERT PIXELS TO PHYSICAL GRID SPACING
# --------------------------------------------------

dx = (x_max - x_min) / (width - 1)
dy = (y_max - y_min) / (height - 1)

print("Physical dx:", dx)
print("Physical dy:", dy)


# --------------------------------------------------
# 4. COMPUTE FARNEBACK OPTICAL FLOW
# --------------------------------------------------

flow = cv2.calcOpticalFlowFarneback(
    frame1,
    frame2,
    None,
    pyr_scale=0.5,
    levels=4,
    winsize=21,
    iterations=5,
    poly_n=7,
    poly_sigma=1.5,
    flags=0
)


# --------------------------------------------------
# 5. CONVERT IMAGE MOTION TO VELOCITY
# --------------------------------------------------

pixels_per_unit_x = 1 / dx
pixels_per_unit_y = 1 / dy

u_pred = flow[..., 0] / (
    pixels_per_unit_x * frame_interval
)

v_pred = -flow[..., 1] / (
    pixels_per_unit_y * frame_interval
)


# --------------------------------------------------
# 6. CREATE PHYSICAL COORDINATE GRID
# --------------------------------------------------

x_coordinates = np.linspace(
    x_min, x_max, width
)

y_coordinates = np.linspace(
    y_max, y_min, height
)

XX, YY = np.meshgrid(
    x_coordinates,
    y_coordinates
)

inside_cylinder = (
    XX**2 + YY**2 < 0.5**2
)


# --------------------------------------------------
# 7. CALCULATE VELOCITY GRADIENTS
# --------------------------------------------------

# Image rows run from top to bottom.
# Physical y runs from bottom to top.
# Therefore, the row derivative needs a sign change.

du_dy = -np.gradient(
    u_pred, dy, axis=0
)

dv_dx = np.gradient(
    v_pred, dx, axis=1
)

du_dx = np.gradient(
    u_pred, dx, axis=1
)

dv_dy = -np.gradient(
    v_pred, dy, axis=0
)


# --------------------------------------------------
# 8. CALCULATE DIVERGENCE
# --------------------------------------------------

divergence = du_dx + dv_dy


# --------------------------------------------------
# 9. EXCLUDE CYLINDER AND INVALID VALUES
# --------------------------------------------------

valid_mask = (
    (~inside_cylinder) &
    np.isfinite(divergence)
)

divergence_valid = divergence[valid_mask]


# --------------------------------------------------
# 10. DIVERGENCE STATISTICS
# --------------------------------------------------

mean_abs_divergence = np.mean(
    np.abs(divergence_valid)
)

rms_divergence = np.sqrt(
    np.mean(divergence_valid**2)
)

max_abs_divergence = np.max(
    np.abs(divergence_valid)
)

print("\n--- DIVERGENCE ANALYSIS ---")

print("Mean absolute divergence:",
      mean_abs_divergence)

print("RMS divergence:",
      rms_divergence)

print("Maximum absolute divergence:",
      max_abs_divergence)

print("Valid pixels:",
      np.sum(valid_mask))


# --------------------------------------------------
# 11. GROUND-TRUTH DIVERGENCE COMPARISON
# --------------------------------------------------

from scipy.interpolate import RegularGridInterpolator

truth = np.load("data/processed/potential_flow.npz")

u_grid = truth["u"]
v_grid = truth["v"]

X = truth["X"]
Y = truth["Y"]

x_grid = X[0, :]
y_grid = Y[:, 0]

u_interp = RegularGridInterpolator(
    (y_grid, x_grid),
    u_grid,
    bounds_error=False,
    fill_value=np.nan
)

v_interp = RegularGridInterpolator(
    (y_grid, x_grid),
    v_grid,
    bounds_error=False,
    fill_value=np.nan
)

points = np.column_stack((
    YY.ravel(),
    XX.ravel()
))

u_true = u_interp(points).reshape(height, width)
v_true = v_interp(points).reshape(height, width)


# Calculate ground-truth divergence

du_true_dx = np.gradient(
    u_true, dx, axis=1
)

dv_true_dy = -np.gradient(
    v_true, dy, axis=0
)

divergence_true = du_true_dx + dv_true_dy


# Exclude cylinder and a small surrounding region.
# Also exclude image edges.

distance_from_cylinder = np.sqrt(XX**2 + YY**2)

evaluation_mask = (
    (distance_from_cylinder > 0.65) &
    (distance_from_cylinder < 2.5) &
    (XX > x_min + 0.1) &
    (XX < x_max - 0.1) &
    (YY > y_min + 0.1) &
    (YY < y_max - 0.1) &
    np.isfinite(divergence) &
    np.isfinite(divergence_true)
)


def divergence_statistics(field, mask):

    values = field[mask]

    return {
        "mean_abs": np.mean(np.abs(values)),
        "rms": np.sqrt(np.mean(values**2)),
        "maximum": np.max(np.abs(values))
    }


pred_stats = divergence_statistics(
    divergence, evaluation_mask
)

true_stats = divergence_statistics(
    divergence_true, evaluation_mask
)

print("\n--- CONTROLLED DIVERGENCE COMPARISON ---")

print("Evaluation pixels:", np.sum(evaluation_mask))

print("\nOptical-flow prediction:")
print(pred_stats)

print("\nGround truth:")
print(true_stats)


# --------------------------------------------------
# 12. DIVERGENCE DISTRIBUTION
# --------------------------------------------------

values = np.abs(divergence[evaluation_mask])

print("\n--- DIVERGENCE PERCENTILES ---")

for percentile in [50, 75, 90, 95, 99, 99.9]:
    print(
        f"{percentile}th percentile:",
        np.percentile(values, percentile)
    )


# --------------------------------------------------
# 13. VISUALIZE DIVERGENCE
# --------------------------------------------------

import matplotlib.pyplot as plt

divergence_map = np.full(
    divergence.shape, np.nan
)

divergence_map[evaluation_mask] = divergence[
    evaluation_mask
]

limit = np.percentile(values, 99)

plt.figure(figsize=(12, 5))

plt.imshow(
    divergence_map,
    extent=[x_min, x_max, y_min, y_max],
    origin="upper",
    cmap="coolwarm",
    vmin=-limit,
    vmax=limit
)

plt.colorbar(label="Divergence (1/s)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Optical-Flow Divergence — Seed 0, 900 Particles")

plt.gca().add_patch(
    plt.Circle((0, 0), 0.5, color="black")
)

plt.tight_layout()

plt.savefig(
    "data/processed/divergence_seed0_density900.png",
    dpi=200
)

plt.show()
