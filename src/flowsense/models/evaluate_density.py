
import cv2
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.interpolate import RegularGridInterpolator


# --------------------------------------------------
# 1. EXPERIMENT SETTINGS
# --------------------------------------------------

data_dir = Path("data/synthetic")
output_dir = Path("data/processed")

output_dir.mkdir(parents=True, exist_ok=True)

particle_counts = [150, 300, 600, 900]

x_min, x_max = -3, 8
y_min, y_max = -3, 3

# --------------------------------------------------
# 2. LOAD GROUND-TRUTH VELOCITY FIELD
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
# 3. DEFINE IMAGE GRID
# --------------------------------------------------

first_frame = cv2.imread(
    str(data_dir / "density_150" / "frame_1.png"),
    cv2.IMREAD_GRAYSCALE
)

if first_frame is None:
    raise FileNotFoundError("Density images not found.")

height, width = first_frame.shape

pixels_per_unit_x = (width - 1) / (x_max - x_min)
pixels_per_unit_y = (height - 1) / (y_max - y_min)

frame_interval = 0.1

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
# 5. DEFINE EVALUATION REGIONS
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
# 6. EVALUATE EACH PARTICLE DENSITY
# --------------------------------------------------

results = []

for count in particle_counts:

    print("\n" + "=" * 45)
    print(f"EVALUATING DENSITY: {count}")
    print("=" * 45)

    condition_dir = data_dir / f"density_{count}"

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
            f"Missing images for density {count}"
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

    u_pred = flow_x / (
        pixels_per_unit_x * frame_interval
    )

    v_pred = -flow_y / (
        pixels_per_unit_y * frame_interval
    )

    # --------------------------------------------------
    # 6B. VALID PIXEL MASK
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
    # 6D. REGIONAL ERRORS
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

    far_mask = far_field & valid_mask

    far_u = np.mean(u_pred[far_mask])
    far_v = np.mean(v_pred[far_mask])

    far_speed = np.mean(
        np.sqrt(
            u_pred[far_mask]**2 +
            v_pred[far_mask]**2
        )
    )

    # --------------------------------------------------
    # 6F. ACTUAL PARTICLE COUNTS
    # --------------------------------------------------

    particle_data = np.load(
        condition_dir / "particle_ground_truth.npz"
    )

    initial_count = len(particle_data["x_initial"])
    surviving_count = len(particle_data["x_final"])

    result = {
        "requested_particles": count,
        "actual_initial_particles": initial_count,
        "surviving_particles": surviving_count,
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

    print("Actual initial particles:", initial_count)
    print("Surviving particles:", surviving_count)
    print("Horizontal MAE:", mae_u)
    print("Vertical MAE:", mae_v)
    print("Boundary horizontal MAE:", boundary_u)
    print("Interior horizontal MAE:", interior_u)
    print("Cylinder horizontal MAE:", cylinder_u)
    print("Far-field horizontal velocity:", far_u)
    print("Valid pixels:", np.sum(valid_mask))


# --------------------------------------------------
# 7. SAVE RESULTS TO CSV
# --------------------------------------------------

csv_path = output_dir / "density_results.csv"

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# 8. PLOT DENSITY VS RECONSTRUCTION ERROR
# --------------------------------------------------

actual_counts = [
    r["actual_initial_particles"] for r in results
]

horizontal_mae = [r["mae_u"] for r in results]
vertical_mae = [r["mae_v"] for r in results]

boundary_mae = [r["boundary_u"] for r in results]
interior_mae = [r["interior_u"] for r in results]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(
    actual_counts,
    horizontal_mae,
    marker="o",
    label="Horizontal MAE"
)

axes[0].plot(
    actual_counts,
    vertical_mae,
    marker="s",
    label="Vertical MAE"
)

axes[0].set_title("Particle Density vs Overall Error")
axes[0].set_xlabel("Actual initial particle count")
axes[0].set_ylabel("Mean Absolute Error")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(
    actual_counts,
    boundary_mae,
    marker="o",
    label="Boundary MAE"
)

axes[1].plot(
    actual_counts,
    interior_mae,
    marker="s",
    label="Interior MAE"
)

axes[1].set_title("Particle Density vs Regional Error")
axes[1].set_xlabel("Actual initial particle count")
axes[1].set_ylabel("Horizontal Velocity MAE")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    output_dir / "density_robustness_plot.png",
    dpi=200
)

plt.show()

print("\nDensity evaluation completed!")
print("CSV:", csv_path)
print("Plot:", output_dir / "density_robustness_plot.png")
