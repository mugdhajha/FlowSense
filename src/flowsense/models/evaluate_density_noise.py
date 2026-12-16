
import cv2
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

from pathlib import Path


# --------------------------------------------------
# 1. LOAD ONE CLEAN PARTICLE IMAGE
# --------------------------------------------------

image_path = Path(
    "data/synthetic/repeated_density/seed_0/density_150/frame_1.png"
)

clean_image = cv2.imread(
    str(image_path),
    cv2.IMREAD_GRAYSCALE
)

if clean_image is None:
    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )

print("Original image shape:", clean_image.shape)
print("Original image mean intensity:", np.mean(clean_image))


# --------------------------------------------------
# 2. GENERATE STANDARDIZED NOISE
# --------------------------------------------------

rng = np.random.default_rng(42)

# Generate one standard normal noise pattern
base_noise = rng.normal(
    loc=0,
    scale=1,
    size=clean_image.shape
)


# --------------------------------------------------
# 3. ADD GAUSSIAN NOISE
# --------------------------------------------------

def add_gaussian_noise(image, noise_std, base_noise):

    background_mean = 3

    noisy_image = (
        image.astype(np.float32)
        + background_mean
        + noise_std * base_noise
    )

    noisy_image = np.clip(
        noisy_image,
        0,
        255
    )

    return noisy_image.astype(np.uint8)




# --------------------------------------------------
# 4. EXPERIMENT SETTINGS
# --------------------------------------------------

data_dir = Path("data/synthetic/repeated_density")
output_dir = Path("data/processed")

output_dir.mkdir(parents=True, exist_ok=True)

particle_counts = [150, 300, 600, 900]
noise_levels = [0, 5, 10]
seeds = range(10)

x_min, x_max = -3, 8
y_min, y_max = -3, 3

frame_interval = 0.1


# --------------------------------------------------
# 5. LOAD GROUND-TRUTH VELOCITY FIELD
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
# 6. DEFINE IMAGE GRID
# --------------------------------------------------

first_frame_path = (
    data_dir / "seed_0" / "density_150" / "frame_1.png"
)

first_frame = cv2.imread(
    str(first_frame_path),
    cv2.IMREAD_GRAYSCALE
)

if first_frame is None:
    raise FileNotFoundError(first_frame_path)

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
# 7. INTERPOLATE GROUND TRUTH
# --------------------------------------------------

points = np.column_stack((
    YY.ravel(),
    XX.ravel()
))

u_true = u_interp(points).reshape(height, width)
v_true = v_interp(points).reshape(height, width)


# --------------------------------------------------
# 8. DEFINE EVALUATION REGIONS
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
# 9. REGIONAL MAE FUNCTION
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
# 10. EVALUATE ALL DENSITY-NOISE CONDITIONS
# --------------------------------------------------

individual_results = []

for seed in seeds:

    print(f"\n{'='*55}")
    print(f"EVALUATING SEED: {seed}")
    print(f"{'='*55}")

    # Paired noise patterns for this seed
    rng = np.random.default_rng(seed)

    noise_frame_1 = rng.normal(
        0, 1, size=(height, width)
    )

    noise_frame_2 = rng.normal(
        0, 1, size=(height, width)
    )

    for count in particle_counts:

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
            raise FileNotFoundError(condition_dir)

        # Particle counts from ground truth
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

        for sigma in noise_levels:

            # --------------------------------------
            # 10A. ADD PAIRED GAUSSIAN NOISE
            # --------------------------------------

            noisy_frame1 = add_gaussian_noise(
                frame1,
                sigma,
                noise_frame_1
            )

            noisy_frame2 = add_gaussian_noise(
                frame2,
                sigma,
                noise_frame_2
            )

            # --------------------------------------
            # 10B. COMPUTE FARNEBACK OPTICAL FLOW
            # --------------------------------------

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

            flow_x = flow[..., 0]
            flow_y = flow[..., 1]

            u_pred = flow_x / (
                pixels_per_unit_x * frame_interval
            )

            v_pred = -flow_y / (
                pixels_per_unit_y * frame_interval
            )

            # --------------------------------------
            # 10C. VALID PIXEL MASK
            # --------------------------------------

            valid_mask = (
                np.isfinite(u_pred) &
                np.isfinite(v_pred) &
                np.isfinite(u_true) &
                np.isfinite(v_true) &
                (~inside_cylinder)
            )

            # --------------------------------------
            # 10D. OVERALL ERRORS
            # --------------------------------------

            mae_u = np.mean(
                np.abs(
                    u_pred[valid_mask] -
                    u_true[valid_mask]
                )
            )

            mae_v = np.mean(
                np.abs(
                    v_pred[valid_mask] -
                    v_true[valid_mask]
                )
            )

            # --------------------------------------
            # 10E. REGIONAL ERRORS
            # --------------------------------------

            boundary_u, boundary_v = region_mae(
                u_pred, v_pred,
                valid_mask, boundary_mask
            )

            interior_u, interior_v = region_mae(
                u_pred, v_pred,
                valid_mask, interior_mask
            )

            cylinder_u, cylinder_v = region_mae(
                u_pred, v_pred,
                valid_mask, cylinder_region
            )

            # --------------------------------------
            # 10F. FAR-FIELD DIAGNOSTICS
            # --------------------------------------

            far_mask = far_field & valid_mask

            far_u = np.mean(u_pred[far_mask])
            far_v = np.mean(v_pred[far_mask])

            far_speed = np.mean(
                np.sqrt(
                    u_pred[far_mask]**2 +
                    v_pred[far_mask]**2
                )
            )

            # --------------------------------------
            # 10G. STORE RESULTS
            # --------------------------------------

            result = {
                "seed": seed,
                "requested_particles": count,
                "actual_initial_particles": initial_count,
                "surviving_particles": surviving_count,
                "noise_sigma": sigma,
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

            print(
                f"Density: {count:3d} | "
                f"Noise: {sigma:2d} | "
                f"MAE u: {mae_u:.5f} | "
                f"MAE v: {mae_v:.5f}"
            )


# --------------------------------------------------
# 11. SAVE INDIVIDUAL RESULTS
# --------------------------------------------------

individual_csv = (
    output_dir / "density_noise_individual_results.csv"
)

with open(individual_csv, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=individual_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(individual_results)


# --------------------------------------------------
# 12. CALCULATE MEAN AND STANDARD DEVIATION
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

    for sigma in noise_levels:

        condition_results = [
            r for r in individual_results
            if (
                r["requested_particles"] == count
                and r["noise_sigma"] == sigma
            )
        ]

        summary = {
            "requested_particles": count,
            "noise_sigma": sigma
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
# 13. SAVE SUMMARY
# --------------------------------------------------

summary_csv = (
    output_dir / "density_noise_summary.csv"
)

with open(summary_csv, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary_results)


# --------------------------------------------------
# 14. PLOT DENSITY VS NOISE ROBUSTNESS
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for count in particle_counts:

    condition_results = [
        r for r in summary_results
        if r["requested_particles"] == count
    ]

    x_values = [
        r["noise_sigma"] for r in condition_results
    ]

    means_u = [
        r["mae_u_mean"] for r in condition_results
    ]

    stds_u = [
        r["mae_u_std"] for r in condition_results
    ]

    means_v = [
        r["mae_v_mean"] for r in condition_results
    ]

    stds_v = [
        r["mae_v_std"] for r in condition_results
    ]

    axes[0].errorbar(
        x_values,
        means_u,
        yerr=stds_u,
        marker="o",
        capsize=4,
        label=f"{count} particles"
    )

    axes[1].errorbar(
        x_values,
        means_v,
        yerr=stds_v,
        marker="o",
        capsize=4,
        label=f"{count} particles"
    )

axes[0].set_title("Noise vs Horizontal Velocity MAE")
axes[0].set_xlabel("Noise standard deviation")
axes[0].set_ylabel("Horizontal MAE")
axes[0].legend()
axes[0].grid(True)

axes[1].set_title("Noise vs Vertical Velocity MAE")
axes[1].set_xlabel("Noise standard deviation")
axes[1].set_ylabel("Vertical MAE")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plot_path = (
    output_dir / "density_noise_robustness_plot.png"
)

plt.savefig(plot_path, dpi=200)
plt.show()


# --------------------------------------------------
# 15. FINAL OUTPUT
# --------------------------------------------------

print("\n" + "=" * 55)
print("DENSITY-NOISE EXPERIMENT COMPLETED")
print("=" * 55)

print("Total evaluations:", len(individual_results))
print("Individual results:", individual_csv)
print("Summary results:", summary_csv)
print("Plot:", plot_path)
