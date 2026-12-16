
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
cylinder_radius = 0.5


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
    raise FileNotFoundError(first_frame_path)

height, width = first_frame.shape

dx = (x_max - x_min) / (width - 1)
dy = (y_max - y_min) / (height - 1)

x_coordinates = np.linspace(x_min, x_max, width)
y_coordinates = np.linspace(y_max, y_min, height)

XX, YY = np.meshgrid(
    x_coordinates,
    y_coordinates
)

print("Image dimensions:", width, "x", height)
print("dx:", dx)
print("dy:", dy)



# --------------------------------------------------
# 4. INTERPOLATE GROUND TRUTH ONTO IMAGE GRID
# --------------------------------------------------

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


# --------------------------------------------------
# 5. CALCULATE GROUND-TRUTH DIVERGENCE
# --------------------------------------------------

du_true_dx = np.gradient(
    u_true, dx, axis=1
)

dv_true_dy = -np.gradient(
    v_true, dy, axis=0
)

divergence_true = du_true_dx + dv_true_dy

print("Ground-truth image-grid shape:", u_true.shape)
print(
    "Ground-truth mean absolute divergence:",
    np.nanmean(np.abs(divergence_true))
)


# --------------------------------------------------
# 5. DEFINE COMMON EVALUATION REGION
# --------------------------------------------------

radius = np.sqrt(XX**2 + YY**2)

evaluation_region = (
    (radius > 0.65) &
    (radius < 2.5) &
    (XX > x_min + 0.1) &
    (XX < x_max - 0.1) &
    (YY > y_min + 0.1) &
    (YY < y_max - 0.1)
)

print(
    "Ground-truth divergence mean absolute:",
    np.nanmean(
        np.abs(divergence_true[evaluation_region])
    )
)


# --------------------------------------------------
# 6. HELPER FUNCTION
# --------------------------------------------------

def calculate_divergence(u, v):

    du_dx = np.gradient(
        u, dx, axis=1
    )

    dv_dy = -np.gradient(
        v, dy, axis=0
    )

    return du_dx + dv_dy


def calculate_statistics(field, mask):

    values = field[mask]

    return {
        "mean_abs_divergence": np.mean(
            np.abs(values)
        ),
        "rms_divergence": np.sqrt(
            np.mean(values**2)
        ),
        "max_abs_divergence": np.max(
            np.abs(values)
        ),
        "p99_abs_divergence": np.percentile(
            np.abs(values), 99
        )
    }


# --------------------------------------------------
# 7. EVALUATE ALL 40 DATASETS
# --------------------------------------------------

individual_results = []

for seed in seeds:

    for count in particle_counts:

        print(
            f"\nProcessing seed {seed}, "
            f"density {count}"
        )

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
                f"Missing images in {condition_dir}"
            )

        # Farnebäck optical flow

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
            (1 / dx) * frame_interval
        )

        v_pred = -flow[..., 1] / (
            (1 / dy) * frame_interval
        )

        # Calculate divergence

        divergence_pred = calculate_divergence(
            u_pred, v_pred
        )

        # Common valid evaluation mask

        valid_mask = (
            evaluation_region &
            np.isfinite(divergence_pred) &
            np.isfinite(divergence_true)
        )

        # Predicted divergence statistics

        pred_stats = calculate_statistics(
            divergence_pred,
            valid_mask
        )

        # Ground-truth divergence statistics
        # using exactly the same pixels

        true_stats = calculate_statistics(
            divergence_true,
            valid_mask
        )

        result = {
            "seed": seed,
            "particle_count": count,
            "valid_pixels": int(np.sum(valid_mask))
        }

        for metric, value in pred_stats.items():
            result[metric] = float(value)

        for metric, value in true_stats.items():
            result[f"ground_truth_{metric}"] = float(value)

        individual_results.append(result)

        print(
            "Mean absolute divergence:",
            f"{pred_stats['mean_abs_divergence']:.6f}"
        )

        print(
            "RMS divergence:",
            f"{pred_stats['rms_divergence']:.6f}"
        )


# --------------------------------------------------
# 8. SAVE INDIVIDUAL RESULTS
# --------------------------------------------------

individual_csv = (
    output_dir / "divergence_repeated_individual.csv"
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
    "mean_abs_divergence",
    "rms_divergence",
    "max_abs_divergence",
    "p99_abs_divergence"
]

summary_results = []

for count in particle_counts:

    condition_results = [
        r for r in individual_results
        if r["particle_count"] == count
    ]

    summary = {
        "particle_count": count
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
    output_dir / "divergence_repeated_summary.csv"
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

print("\n" + "=" * 65)
print("REPEATED DIVERGENCE EXPERIMENT")
print("=" * 65)

for result in summary_results:

    print(
        f"\nParticle count: {result['particle_count']}"
    )

    for metric in metrics:

        mean = result[f"{metric}_mean"]
        std = result[f"{metric}_std"]

        print(
            f"{metric}: {mean:.6f} ± {std:.6f}"
        )


# --------------------------------------------------
# 12. PLOT DIVERGENCE VS PARTICLE DENSITY
# --------------------------------------------------

counts = np.array(particle_counts)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for metric, label in [
    ("mean_abs_divergence", "Mean absolute divergence"),
    ("rms_divergence", "RMS divergence")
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

axes[0].set_title("Particle Density vs Divergence")
axes[0].set_xlabel("Particle count")
axes[0].set_ylabel("Divergence (1/s)")
axes[0].legend()
axes[0].grid(True)


# Compare predicted and ground-truth divergence

for metric, label in [
    ("mean_abs_divergence", "Optical flow"),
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

ground_truth_mean = np.nanmean(
    np.abs(divergence_true[evaluation_region])
)

axes[1].axhline(
    ground_truth_mean,
    linestyle="--",
    label="Ground-truth numerical baseline"
)

axes[1].set_title("Optical Flow vs Ground Truth")
axes[1].set_xlabel("Particle count")
axes[1].set_ylabel("Mean absolute divergence (1/s)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plot_path = (
    output_dir / "divergence_repeated_plot.png"
)

plt.savefig(plot_path, dpi=200)
plt.show()


print("\nExperiment 07A repeated evaluation completed!")
print("Individual results:", individual_csv)
print("Summary results:", summary_csv)
print("Plot:", plot_path)
