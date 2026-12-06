
import cv2
import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.interpolate import RegularGridInterpolator


# --------------------------------------------------
# 1. EXPERIMENT SETTINGS
# --------------------------------------------------

data_dir = Path("data/synthetic/repeated_noise")
output_dir = Path("data/processed")

output_dir.mkdir(parents=True, exist_ok=True)

noise_levels = [0, 1.5, 5, 10, 20]
num_seeds = 10

x_min, x_max = -3, 8
y_min, y_max = -3, 3


# --------------------------------------------------
# 2. LOAD GROUND TRUTH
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

particle_data = np.load(
    "data/synthetic/particle_ground_truth.npz"
)

frame_interval = float(particle_data["dt"])


# --------------------------------------------------
# 3. DEFINE IMAGE GRID
# --------------------------------------------------

first_frame = cv2.imread(
    str(
        data_dir /
        "seed_0" /
        "noise_0" /
        "frame_1.png"
    ),
    cv2.IMREAD_GRAYSCALE
)

if first_frame is None:
    raise FileNotFoundError(
        "Repeated noise images not found. Run add_noise_repeated.py first."
    )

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
# 4. INTERPOLATE GROUND TRUTH
# --------------------------------------------------

points = np.column_stack((
    YY.ravel(),
    XX.ravel()
))

u_true = u_interp(points).reshape(height, width)
v_true = v_interp(points).reshape(height, width)


# --------------------------------------------------
# 5. DEFINE FIXED REGIONS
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


# --------------------------------------------------
# 6. EVALUATE ALL SEEDS AND NOISE LEVELS
# --------------------------------------------------

all_results = []

for seed in range(num_seeds):

    for noise_std in noise_levels:

        print(
            f"\nEvaluating seed {seed}, noise {noise_std}"
        )

        condition_dir = (
            data_dir /
            f"seed_{seed}" /
            f"noise_{noise_std}"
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
                f"Missing images: seed {seed}, noise {noise_std}"
            )

        # Compute dense optical flow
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

        # Convert pixel displacement to velocity
        u_pred = flow[..., 0] / (
            pixels_per_unit_x * frame_interval
        )

        v_pred = -flow[..., 1] / (
            pixels_per_unit_y * frame_interval
        )

        # Valid comparison pixels
        valid_mask = (
            np.isfinite(u_pred) &
            np.isfinite(v_pred) &
            np.isfinite(u_true) &
            np.isfinite(v_true) &
            (~inside_cylinder)
        )

        # Overall errors
        mae_u = np.mean(
            np.abs(u_pred[valid_mask] - u_true[valid_mask])
        )

        mae_v = np.mean(
            np.abs(v_pred[valid_mask] - v_true[valid_mask])
        )

        # Regional error function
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

        all_results.append({
            "seed": seed,
            "noise_std": noise_std,
            "mae_u": mae_u,
            "mae_v": mae_v,
            "boundary_u": boundary_u,
            "boundary_v": boundary_v,
            "interior_u": interior_u,
            "interior_v": interior_v,
            "cylinder_u": cylinder_u,
            "cylinder_v": cylinder_v,
            "valid_pixels": np.sum(valid_mask)
        })

        print("Horizontal MAE:", mae_u)
        print("Vertical MAE:", mae_v)


# --------------------------------------------------
# 7. SAVE INDIVIDUAL SEED RESULTS
# --------------------------------------------------

individual_path = (
    output_dir / "noise_repeated_individual_results.csv"
)

with open(individual_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=all_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(all_results)


# --------------------------------------------------
# 8. CALCULATE MEAN AND STANDARD DEVIATION
# --------------------------------------------------

metrics = [
    "mae_u",
    "mae_v",
    "boundary_u",
    "boundary_v",
    "interior_u",
    "interior_v",
    "cylinder_u",
    "cylinder_v"
]

summary = []

for noise_std in noise_levels:

    selected = [
        r for r in all_results
        if r["noise_std"] == noise_std
    ]

    row = {"noise_std": noise_std}

    for metric in metrics:

        values = np.array([
            r[metric] for r in selected
        ])

        row[f"{metric}_mean"] = np.mean(values)
        row[f"{metric}_std"] = np.std(
            values, ddof=1
        )

    summary.append(row)


# --------------------------------------------------
# 9. SAVE SUMMARY RESULTS
# --------------------------------------------------

summary_path = (
    output_dir / "noise_repeated_summary.csv"
)

with open(summary_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary)


# --------------------------------------------------
# 10. PRINT SUMMARY
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========")

for row in summary:

    print(f"\nNoise standard deviation: {row['noise_std']}")

    print(
        "Horizontal MAE:",
        row["mae_u_mean"],
        "+/-",
        row["mae_u_std"]
    )

    print(
        "Vertical MAE:",
        row["mae_v_mean"],
        "+/-",
        row["mae_v_std"]
    )

    print(
        "Boundary MAE:",
        row["boundary_u_mean"],
        "+/-",
        row["boundary_u_std"]
    )

    print(
        "Interior MAE:",
        row["interior_u_mean"],
        "+/-",
        row["interior_u_std"]
    )

    print(
        "Cylinder MAE:",
        row["cylinder_u_mean"],
        "+/-",
        row["cylinder_u_std"]
    )


# --------------------------------------------------
# 11. PLOT MEAN ERROR WITH ERROR BARS
# --------------------------------------------------

noise = [r["noise_std"] for r in summary]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Overall error
axes[0].errorbar(
    noise,
    [r["mae_u_mean"] for r in summary],
    yerr=[r["mae_u_std"] for r in summary],
    marker="o",
    capsize=5,
    label="Horizontal MAE"
)

axes[0].errorbar(
    noise,
    [r["mae_v_mean"] for r in summary],
    yerr=[r["mae_v_std"] for r in summary],
    marker="s",
    capsize=5,
    label="Vertical MAE"
)

axes[0].set_title("Noise vs Overall Reconstruction Error")
axes[0].set_xlabel("Noise standard deviation")
axes[0].set_ylabel("Mean Absolute Error")
axes[0].legend()
axes[0].grid(True)

# Regional horizontal error
axes[1].errorbar(
    noise,
    [r["boundary_u_mean"] for r in summary],
    yerr=[r["boundary_u_std"] for r in summary],
    marker="o",
    capsize=5,
    label="Boundary MAE"
)

axes[1].errorbar(
    noise,
    [r["interior_u_mean"] for r in summary],
    yerr=[r["interior_u_std"] for r in summary],
    marker="s",
    capsize=5,
    label="Interior MAE"
)

axes[1].set_title("Noise vs Regional Error")
axes[1].set_xlabel("Noise standard deviation")
axes[1].set_ylabel("Horizontal Velocity MAE")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    output_dir / "noise_repeated_plot.png",
    dpi=200
)

plt.show()


print("\nRepeated noise evaluation completed!")
print("Individual results:", individual_path)
print("Summary results:", summary_path)
print("Plot:", output_dir / "noise_repeated_plot.png")
