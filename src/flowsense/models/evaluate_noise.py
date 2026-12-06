
import cv2
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.interpolate import RegularGridInterpolator


# --------------------------------------------------
# 1. DEFINE EXPERIMENT SETTINGS
# --------------------------------------------------

data_dir = Path("data/synthetic")
output_dir = Path("data/processed")

output_dir.mkdir(parents=True, exist_ok=True)

noise_levels = [0, 1.5, 5, 10, 20]

x_min, x_max = -3, 8
y_min, y_max = -3, 3

# --------------------------------------------------
# 2. LOAD GROUND-TRUTH VELOCITY FIELD
# --------------------------------------------------

truth = np.load("data/processed/potential_flow.npz")

u_true_grid = truth["u"]
v_true_grid = truth["v"]

X_true = truth["X"]
Y_true = truth["Y"]

x_grid = X_true[0, :]
y_grid = Y_true[:, 0]

u_interp = RegularGridInterpolator(
    (y_grid, x_grid),
    u_true_grid,
    bounds_error=False,
    fill_value=np.nan
)

v_interp = RegularGridInterpolator(
    (y_grid, x_grid),
    v_true_grid,
    bounds_error=False,
    fill_value=np.nan
)

# Load actual frame interval from ground truth
particle_data = np.load(
    data_dir / "particle_ground_truth.npz"
)

frame_interval = float(particle_data["dt"])


# --------------------------------------------------
# 3. LOAD ONE IMAGE PAIR TO DEFINE GRID DIMENSIONS
# --------------------------------------------------

first_frame = cv2.imread(
    str(data_dir / "noise_0" / "frame_1.png"),
    cv2.IMREAD_GRAYSCALE
)

if first_frame is None:
    raise FileNotFoundError("Could not load baseline image.")

height, width = first_frame.shape

pixels_per_unit_x = (width - 1) / (x_max - x_min)
pixels_per_unit_y = (height - 1) / (y_max - y_min)

x_coordinates = np.linspace(x_min, x_max, width)
y_coordinates = np.linspace(y_max, y_min, height)

XX, YY = np.meshgrid(
    x_coordinates,
    y_coordinates
)


# --------------------------------------------------
# 4. INTERPOLATE GROUND TRUTH ON IMAGE GRID
# --------------------------------------------------

points = np.column_stack((
    YY.ravel(),
    XX.ravel()
))

u_true = u_interp(points).reshape(height, width)
v_true = v_interp(points).reshape(height, width)


# --------------------------------------------------
# 5. DEFINE FIXED EVALUATION REGIONS
# --------------------------------------------------

inside_cylinder = XX**2 + YY**2 < 0.5**2

yy, xx = np.indices((height, width))

boundary_distance = np.minimum.reduce([
    xx,
    width - 1 - xx,
    yy,
    height - 1 - yy
])

boundary_mask = boundary_distance < 20
interior_mask = boundary_distance >= 20

cylinder_region = (
    (XX**2 + YY**2 > 0.5**2) &
    (XX**2 + YY**2 < 1.5**2)
)

far_field = (
    (XX > 3.0) &
    (XX < 6.0) &
    (np.abs(YY) > 1.5)
)


# --------------------------------------------------
# 6. EVALUATE EACH NOISE CONDITION
# --------------------------------------------------

results = []

for noise_std in noise_levels:

    print("\n" + "=" * 45)
    print(f"EVALUATING NOISE LEVEL: {noise_std}")
    print("=" * 45)

    condition_dir = data_dir / f"noise_{noise_std}"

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
            f"Could not load images for noise level {noise_std}"
        )

    # --------------------------------------------------
    # 6A. COMPUTE OPTICAL FLOW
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

    flow_x = flow[..., 0]
    flow_y = flow[..., 1]

    # Convert pixel displacement to physical velocity
    u_pred = flow_x / (
        pixels_per_unit_x * frame_interval
    )

    v_pred = -flow_y / (
        pixels_per_unit_y * frame_interval
    )

    # --------------------------------------------------
    # 6B. CALCULATE VALID PIXEL MASK
    # --------------------------------------------------

    valid_mask = (
        np.isfinite(u_pred) &
        np.isfinite(v_pred) &
        np.isfinite(u_true) &
        np.isfinite(v_true) &
        (~inside_cylinder)
    )

    # --------------------------------------------------
    # 6C. OVERALL ERRORS
    # --------------------------------------------------

    mae_u = np.mean(
        np.abs(u_pred[valid_mask] - u_true[valid_mask])
    )

    mae_v = np.mean(
        np.abs(v_pred[valid_mask] - v_true[valid_mask])
    )

    # --------------------------------------------------
    # 6D. REGION-WISE ERRORS
    # --------------------------------------------------

    def region_mae(region):

        mask = valid_mask & region

        if np.sum(mask) == 0:
            return np.nan, np.nan

        error_u = np.mean(
            np.abs(u_pred[mask] - u_true[mask])
        )

        error_v = np.mean(
            np.abs(v_pred[mask] - v_true[mask])
        )

        return error_u, error_v

    boundary_u, boundary_v = region_mae(boundary_mask)

    interior_u, interior_v = region_mae(interior_mask)

    cylinder_u, cylinder_v = region_mae(cylinder_region)

    # --------------------------------------------------
    # 6E. FAR-FIELD DIAGNOSTICS
    # --------------------------------------------------

    far_mask = (
        far_field &
        valid_mask
    )

    if np.sum(far_mask) > 0:

        far_u = np.mean(u_pred[far_mask])
        far_v = np.mean(v_pred[far_mask])

        far_speed = np.mean(
            np.sqrt(
                u_pred[far_mask]**2 +
                v_pred[far_mask]**2
            )
        )

    else:
        far_u = np.nan
        far_v = np.nan
        far_speed = np.nan

    # --------------------------------------------------
    # 6F. STORE RESULTS
    # --------------------------------------------------

    result = {
        "noise_std": noise_std,
        "mae_u": mae_u,
        "mae_v": mae_v,
        "boundary_u": boundary_u,
        "boundary_v": boundary_v,
        "interior_u": interior_u,
        "interior_v": interior_v,
        "cylinder_u": cylinder_u,
        "cylinder_v": cylinder_v,
        "far_u": far_u,
        "far_v": far_v,
        "far_speed": far_speed,
        "valid_pixels": np.sum(valid_mask)
    }

    results.append(result)

    print("Overall horizontal MAE:", mae_u)
    print("Overall vertical MAE:", mae_v)

    print("Boundary horizontal MAE:", boundary_u)
    print("Interior horizontal MAE:", interior_u)

    print("Cylinder horizontal MAE:", cylinder_u)
    print("Far-field horizontal velocity:", far_u)

    print("Valid pixels:", np.sum(valid_mask))


# --------------------------------------------------
# 7. SAVE RESULTS AS CSV
# --------------------------------------------------

csv_path = output_dir / "noise_robustness_results.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# 8. PLOT NOISE VS RECONSTRUCTION ERROR
# --------------------------------------------------

noise = [r["noise_std"] for r in results]

horizontal_mae = [r["mae_u"] for r in results]
vertical_mae = [r["mae_v"] for r in results]

boundary_mae = [r["boundary_u"] for r in results]
interior_mae = [r["interior_u"] for r in results]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(
    noise,
    horizontal_mae,
    marker="o",
    label="Horizontal MAE"
)

axes[0].plot(
    noise,
    vertical_mae,
    marker="s",
    label="Vertical MAE"
)

axes[0].set_title("Noise vs Overall Reconstruction Error")
axes[0].set_xlabel("Noise standard deviation")
axes[0].set_ylabel("Mean Absolute Error")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(
    noise,
    boundary_mae,
    marker="o",
    label="Boundary MAE"
)

axes[1].plot(
    noise,
    interior_mae,
    marker="s",
    label="Interior MAE"
)

axes[1].set_title("Noise vs Regional Reconstruction Error")
axes[1].set_xlabel("Noise standard deviation")
axes[1].set_ylabel("Horizontal Velocity MAE")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    output_dir / "noise_robustness_plot.png",
    dpi=200
)

plt.show()

print("\nNoise robustness evaluation completed!")
print("CSV saved at:", csv_path)
print("Plot saved at:", output_dir / "noise_robustness_plot.png")
