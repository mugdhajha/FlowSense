
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator


# --------------------------------------------------
# 1. EXPERIMENT SETTINGS
# --------------------------------------------------

seed = 0
particle_count = 150
noise_levels = [0, 10]

data_dir = (
    Path("data/synthetic/repeated_density")
    / f"seed_{seed}"
    / f"density_{particle_count}"
)

x_min, x_max = -3, 8
y_min, y_max = -3, 3
frame_interval = 0.1


# --------------------------------------------------
# 2. LOAD PARTICLE IMAGES
# --------------------------------------------------

frame1 = cv2.imread(
    str(data_dir / "frame_1.png"),
    cv2.IMREAD_GRAYSCALE
)

frame2 = cv2.imread(
    str(data_dir / "frame_2.png"),
    cv2.IMREAD_GRAYSCALE
)

if frame1 is None or frame2 is None:
    raise FileNotFoundError(data_dir)

height, width = frame1.shape


# --------------------------------------------------
# 3. REPRODUCE THE ORIGINAL NOISE PATTERNS
# --------------------------------------------------

rng = np.random.default_rng(seed)

noise_frame1 = rng.normal(
    0, 1, size=(height, width)
)

noise_frame2 = rng.normal(
    0, 1, size=(height, width)
)


def add_gaussian_noise(image, sigma, noise):

    noisy_image = (
        image.astype(np.float32)
        + 3
        + sigma * noise
    )

    noisy_image = np.clip(
        noisy_image, 0, 255
    )

    return noisy_image.astype(np.uint8)


# --------------------------------------------------
# 4. LOAD GROUND-TRUTH VELOCITY
# --------------------------------------------------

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


# --------------------------------------------------
# 5. CREATE IMAGE COORDINATES
# --------------------------------------------------

pixels_per_unit_x = (
    (width - 1) / (x_max - x_min)
)

pixels_per_unit_y = (
    (height - 1) / (y_max - y_min)
)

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

points = np.column_stack((
    YY.ravel(),
    XX.ravel()
))

u_true = u_interp(points).reshape(height, width)
v_true = v_interp(points).reshape(height, width)


# --------------------------------------------------
# 6. CREATE CYLINDER MASK
# --------------------------------------------------

inside_cylinder = (
    XX**2 + YY**2 < 0.5**2
)

valid_mask = (
    np.isfinite(u_true)
    & np.isfinite(v_true)
    & (~inside_cylinder)
)


# --------------------------------------------------
# 7. COMPUTE OPTICAL FLOW AND ERROR MAPS
# --------------------------------------------------

results = {}

for sigma in noise_levels:

    noisy_frame1 = add_gaussian_noise(
        frame1, sigma, noise_frame1
    )

    noisy_frame2 = add_gaussian_noise(
        frame2, sigma, noise_frame2
    )

    flow = cv2.calcOpticalFlowFarneback(
        noisy_frame1,
        noisy_frame2,
        None,
        pyr_scale=0.5,
        levels=4,
        winsize=21,
        iterations=5,
        poly_n=7,
        poly_sigma=1.5,
        flags=0
    )

    u_pred = flow[..., 0] / (
        pixels_per_unit_x * frame_interval
    )

    v_pred = -flow[..., 1] / (
        pixels_per_unit_y * frame_interval
    )

    error_u = np.abs(u_pred - u_true)
    error_v = np.abs(v_pred - v_true)

    error_u[~valid_mask] = np.nan
    error_v[~valid_mask] = np.nan

    results[sigma] = {
        "u_pred": u_pred,
        "v_pred": v_pred,
        "error_u": error_u,
        "error_v": error_v
    }

    print(f"\nNoise sigma = {sigma}")
    print("Horizontal MAE:", np.nanmean(error_u))
    print("Vertical MAE:", np.nanmean(error_v))


# --------------------------------------------------
# 8. COMPARE SPATIAL HORIZONTAL ERRORS
# --------------------------------------------------

error_0 = results[0]["error_u"]
error_10 = results[10]["error_u"]

difference = error_10 - error_0


# --------------------------------------------------
# 10. RELATE LOCAL TEXTURE TO ERROR CHANGE
# --------------------------------------------------

from scipy.stats import spearmanr

# Calculate local variance from the clean first frame
clean_image = frame1.astype(np.float32)

window_size = 21

local_mean = cv2.blur(
    clean_image,
    (window_size, window_size)
)

local_squared_mean = cv2.blur(
    clean_image**2,
    (window_size, window_size)
)

local_variance = np.maximum(
    local_squared_mean - local_mean**2,
    0
)

# Extract valid pixels
texture_values = local_variance[valid_mask]
error_changes = difference[valid_mask]

# Spearman correlation:
# Does error change systematically with local texture?
correlation, p_value = spearmanr(
    texture_values,
    error_changes
)

print("\n========== TEXTURE-ERROR RELATIONSHIP ==========")

print("Spearman correlation:", correlation)
print("P-value:", p_value)

# Divide pixels into texture quantile groups

# --------------------------------------------------
# TEXTURE GROUP ANALYSIS — HANDLES ZERO VARIANCE
# --------------------------------------------------

zero_texture = texture_values == 0
positive_texture = texture_values > 0

def report_group(name, group_mask):

    group_errors = error_changes[group_mask]

    if len(group_errors) == 0:
        print(f"\n{name}: No pixels")
        return

    print(f"\n{name}")
    print("Pixel count:", len(group_errors))

    print(
        "Mean error change:",
        np.mean(group_errors)
    )

    print(
        "Median error change:",
        np.median(group_errors)
    )

    print(
        "Pixels improved (%):",
        np.mean(group_errors < 0) * 100
    )


print("\n========== REVISED TEXTURE GROUPS ==========")

# Group 1: Exactly zero local variance
report_group(
    "Zero-texture pixels",
    zero_texture
)

# Divide positive variance pixels into four groups
positive_values = texture_values[positive_texture]
positive_errors = error_changes[positive_texture]

positive_thresholds = np.quantile(
    positive_values,
    [0, 0.25, 0.50, 0.75, 1.0]
)

for i in range(4):

    lower = positive_thresholds[i]
    upper = positive_thresholds[i + 1]

    if i == 3:
        group_mask = (
            positive_texture
            & (texture_values >= lower)
            & (texture_values <= upper)
        )
    else:
        group_mask = (
            positive_texture
            & (texture_values >= lower)
            & (texture_values < upper)
        )

    report_group(
        f"Positive texture quartile {i+1}",
        group_mask
    )

print("\nPositive texture thresholds:")
for i, threshold in enumerate(positive_thresholds):
    print(f"Q{i}: {threshold:.4f}")


common_max = max(
    np.nanpercentile(error_0, 99),
    np.nanpercentile(error_10, 99)
)

difference_limit = np.nanpercentile(
    np.abs(difference), 99
)

fig, axes = plt.subplots(
    1, 3, figsize=(19, 5)
)

im0 = axes[0].imshow(
    error_0,
    cmap="viridis",
    origin="upper",
    vmin=0,
    vmax=common_max,
    extent=[x_min, x_max, y_min, y_max]
)

axes[0].set_title("Horizontal Error: σ = 0")

im1 = axes[1].imshow(
    error_10,
    cmap="viridis",
    origin="upper",
    vmin=0,
    vmax=common_max,
    extent=[x_min, x_max, y_min, y_max]
)

axes[1].set_title("Horizontal Error: σ = 10")

im2 = axes[2].imshow(
    difference,
    cmap="coolwarm",
    origin="upper",
    vmin=-difference_limit,
    vmax=difference_limit,
    extent=[x_min, x_max, y_min, y_max]
)

axes[2].set_title("Error Difference: σ10 − σ0")

for ax in axes:
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")

plt.colorbar(
    im0, ax=axes[:2],
    label="Absolute horizontal velocity error"
)

plt.colorbar(
    im2, ax=axes[2],
    label="Change in absolute error"
)

plt.tight_layout()

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "noise_spatial_error_diagnostic.png",
    dpi=200
)

plt.show()


# --------------------------------------------------
# 9. FINAL INTERPRETATION NUMBERS
# --------------------------------------------------

improved = np.sum(
    (difference < 0) & valid_mask
)

worsened = np.sum(
    (difference > 0) & valid_mask
)

unchanged = np.sum(
    (difference == 0) & valid_mask
)

total = np.sum(valid_mask)

print("\n========== SPATIAL DIAGNOSTICS ==========")

print("Pixels with reduced error:", improved)
print("Pixels with increased error:", worsened)
print("Pixels with unchanged error:", unchanged)

print("Percentage improved:", improved / total * 100)
print("Percentage worsened:", worsened / total * 100)

print("\nDiagnostic completed!")
