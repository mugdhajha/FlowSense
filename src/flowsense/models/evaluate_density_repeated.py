
import cv2
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.interpolate import RegularGridInterpolator


# --------------------------------------------------
# 1. EXPERIMENT SETTINGS
# --------------------------------------------------

data_dir = Path("data/synthetic/repeated_density")
output_dir = Path("data/processed")

output_dir.mkdir(parents=True, exist_ok=True)

particle_counts = [150, 300, 600, 900]
seeds = range(10)

x_min, x_max = -3, 8
y_min, y_max = -3, 3

frame_interval = 0.1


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

first_frame_path = (
    data_dir / "seed_0" / "density_150" / "frame_1.png"
)

first_frame = cv2.imread(
    str(first_frame_path),
    cv2.IMREAD_GRAYSCALE
)

if first_frame is None:
    raise FileNotFoundError(
        f"Could not load: {first_frame_path}"
    )

height, width = first_frame.shape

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
# 6. REGIONAL MAE FUNCTION
# --------------------------------------------------

def region_mae(u_pred, v_pred, valid_mask, region):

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


# --------------------------------------------------
# 7. EVALUATE ALL 40 DATASETS
# --------------------------------------------------

individual_results = []

for seed in seeds:

    for count in particle_counts:

        print("\n" + "=" * 50)
        print(f"SEED: {seed} | DENSITY: {count}")
        print("=" * 50)

        condition_dir = (
            data_dir /
            f"seed_{seed}" /
            f"density_{count}"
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
                f"Missing images: {condition_dir}"
            )

        # ------------------------------------------
        # 7A. COMPUTE FARNEBACK OPTICAL FLOW
        # ------------------------------------------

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

        # ------------------------------------------
        # 7B. VALID PIXEL MASK
        # ------------------------------------------

        valid_mask = (
            np.isfinite(u_pred) &
            np.isfinite(v_pred) &
            np.isfinite(u_true) &
            np.isfinite(v_true) &
            (~inside_cylinder)
        )

        # ------------------------------------------
        # 7C. OVERALL ERRORS
        # ------------------------------------------

        mae_u = np.mean(
            np.abs(u_pred[valid_mask] - u_true[valid_mask])
        )

        mae_v = np.mean(
            np.abs(v_pred[valid_mask] - v_true[valid_mask])
        )

        # ------------------------------------------
        # 7D. REGIONAL ERRORS
        # ------------------------------------------

        boundary_u, boundary_v = region_mae(
            u_pred, v_pred, valid_mask, boundary_mask
        )

        interior_u, interior_v = region_mae(
            u_pred, v_pred, valid_mask, interior_mask
        )

        cylinder_u, cylinder_v = region_mae(
            u_pred, v_pred, valid_mask, cylinder_region
        )

        # ------------------------------------------
        # 7E. FAR-FIELD DIAGNOSTICS
        # ------------------------------------------

        far_mask = far_field & valid_mask

        far_u = np.mean(u_pred[far_mask])
        far_v = np.mean(v_pred[far_mask])

        far_speed = np.mean(
            np.sqrt(
                u_pred[far_mask]**2 +
                v_pred[far_mask]**2
            )
        )

        # ------------------------------------------
        # 7F. PARTICLE COUNTS
        # ------------------------------------------

        particle_data = np.load(
            condition_dir / "particle_ground_truth.npz"
        )

        initial_count = int(
            particle_data["initial_count"]
        )

        surviving_count = int(
            particle_data["surviving_count"]
        )

        particle_data.close()

        # ------------------------------------------
        # 7G. STORE RESULTS
        # ------------------------------------------

        result = {
            "seed": seed,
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

        individual_results.append(result)

        print("Initial particles:", initial_count)
        print("Surviving particles:", surviving_count)
        print("Horizontal MAE:", mae_u)
        print("Vertical MAE:", mae_v)
        print("Boundary horizontal MAE:", boundary_u)
        print("Interior horizontal MAE:", interior_u)
        print("Cylinder horizontal MAE:", cylinder_u)
        print("Far-field horizontal velocity:", far_u)


# --------------------------------------------------
# 8. SAVE INDIVIDUAL RESULTS
# --------------------------------------------------

individual_csv = (
    output_dir / "density_repeated_individual_results.csv"
)

with open(individual_csv, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=individual_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(individual_results)


# --------------------------------------------------
# 9. CALCULATE MEAN AND STANDARD DEVIATION
# --------------------------------------------------

metrics = [
    "mae_u",
    "mae_v",
    "boundary_u",
    "boundary_v",
    "interior_u",
    "interior_v",
    "cylinder_u",
    "cylinder_v",
    "far_u",
    "far_v",
    "far_speed"
]

summary_results = []

for count in particle_counts:

    condition_results = [
        result for result in individual_results
        if result["requested_particles"] == count
    ]

    summary = {
        "requested_particles": count,
        "actual_initial_particles_mean": np.mean([
            r["actual_initial_particles"]
            for r in condition_results
        ]),
        "surviving_particles_mean": np.mean([
            r["surviving_particles"]
            for r in condition_results
        ])
    }

    for metric in metrics:

        values = np.array([
            r[metric] for r in condition_results
        ])

        summary[f"{metric}_mean"] = np.mean(values)
        summary[f"{metric}_std"] = np.std(
            values, ddof=1
        )

    summary_results.append(summary)


# --------------------------------------------------
# 10. SAVE SUMMARY RESULTS
# --------------------------------------------------

summary_csv = (
    output_dir / "density_repeated_summary.csv"
)

with open(summary_csv, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary_results)


# --------------------------------------------------
# 11. PRINT SUMMARY
# --------------------------------------------------

print("\n\n")
print("=" * 65)
print("REPEATED PARTICLE-DENSITY EXPERIMENT: SUMMARY")
print("=" * 65)

for result in summary_results:

    print(
        f"\nDensity: {result['requested_particles']}"
    )

    for metric in metrics:

        mean = result[f"{metric}_mean"]
        std = result[f"{metric}_std"]

        print(
            f"{metric}: {mean:.6f} ± {std:.6f}"
        )


# --------------------------------------------------
# 12. PLOT MEAN ± STANDARD DEVIATION
# --------------------------------------------------

counts = np.array(particle_counts)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Overall errors
for metric, label in [
    ("mae_u", "Horizontal MAE"),
    ("mae_v", "Vertical MAE")
]:

    means = np.array([
        r[f"{metric}_mean"] for r in summary_results
    ])

    stds = np.array([
        r[f"{metric}_std"] for r in summary_results
    ])

    axes[0].errorbar(
        counts,
        means,
        yerr=stds,
        marker="o",
        capsize=4,
        label=label
    )

axes[0].set_title("Particle Density vs Overall Error")
axes[0].set_xlabel("Particle count")
axes[0].set_ylabel("Mean Absolute Error")
axes[0].legend()
axes[0].grid(True)

# Regional horizontal errors
for metric, label in [
    ("boundary_u", "Boundary MAE"),
    ("interior_u", "Interior MAE"),
    ("cylinder_u", "Cylinder MAE")
]:

    means = np.array([
        r[f"{metric}_mean"] for r in summary_results
    ])

    stds = np.array([
        r[f"{metric}_std"] for r in summary_results
    ])

    axes[1].errorbar(
        counts,
        means,
        yerr=stds,
        marker="o",
        capsize=4,
        label=label
    )

axes[1].set_title("Particle Density vs Regional Error")
axes[1].set_xlabel("Particle count")
axes[1].set_ylabel("Horizontal Velocity MAE")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plot_path = (
    output_dir / "density_repeated_robustness_plot.png"
)

plt.savefig(plot_path, dpi=200)

plt.show()


print("\nRepeated density evaluation completed!")
print("Individual results:", individual_csv)
print("Summary results:", summary_csv)
print("Plot:", plot_path)
