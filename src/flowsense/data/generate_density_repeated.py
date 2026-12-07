
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.interpolate import RegularGridInterpolator


# --------------------------------------------------
# 1. LOAD THE VELOCITY FIELD
# --------------------------------------------------

data = np.load("data/processed/potential_flow.npz")

X = data["X"]
Y = data["Y"]
u = data["u"]
v = data["v"]

R = 0.5

x_grid = X[0, :]
y_grid = Y[:, 0]

u_interp = RegularGridInterpolator(
    (y_grid, x_grid),
    u,
    bounds_error=False,
    fill_value=np.nan
)

v_interp = RegularGridInterpolator(
    (y_grid, x_grid),
    v,
    bounds_error=False,
    fill_value=np.nan
)


# --------------------------------------------------
# 2. VELOCITY SAMPLING FUNCTION
# --------------------------------------------------

def velocity(x, y):

    points = np.column_stack((y, x))

    return u_interp(points), v_interp(points)


# --------------------------------------------------
# 3. GENERATE EXACTLY N VALID INITIAL PARTICLES
# --------------------------------------------------

def generate_particles(rng, N):

    accepted_x = []
    accepted_y = []

    total_accepted = 0

    while total_accepted < N:

        # Generate extra candidates
        batch_size = max(1000, 2 * (N - total_accepted))

        candidate_x = rng.uniform(
            -2.95, 7.95, batch_size
        )

        candidate_y = rng.uniform(
            -2.95, 2.95, batch_size
        )

        # Reject particles inside the cylinder
        outside = (
            candidate_x**2 + candidate_y**2 > R**2
        )

        valid_x = candidate_x[outside]
        valid_y = candidate_y[outside]

        accepted_x.append(valid_x)
        accepted_y.append(valid_y)

        total_accepted += len(valid_x)

    # Keep exactly N particles
    x0 = np.concatenate(accepted_x)[:N]
    y0 = np.concatenate(accepted_y)[:N]

    return x0, y0


# --------------------------------------------------
# 4. ADVECT PARTICLES USING RK4
# --------------------------------------------------

def advect_particles(x0, y0):

    x = x0.copy()
    y = y0.copy()

    alive = np.ones(len(x), dtype=bool)

    dt = 0.02
    num_steps = 5

    for step in range(num_steps):

        ids = np.flatnonzero(alive)

        if len(ids) == 0:
            break

        xp = x[ids]
        yp = y[ids]

        u1, v1 = velocity(xp, yp)

        u2, v2 = velocity(
            xp + 0.5 * dt * u1,
            yp + 0.5 * dt * v1
        )

        u3, v3 = velocity(
            xp + 0.5 * dt * u2,
            yp + 0.5 * dt * v2
        )

        u4, v4 = velocity(
            xp + dt * u3,
            yp + dt * v3
        )

        valid = (
            np.isfinite(u1) & np.isfinite(v1) &
            np.isfinite(u2) & np.isfinite(v2) &
            np.isfinite(u3) & np.isfinite(v3) &
            np.isfinite(u4) & np.isfinite(v4)
        )

        x_new = xp + (dt / 6) * (
            u1 + 2*u2 + 2*u3 + u4
        )

        y_new = yp + (dt / 6) * (
            v1 + 2*v2 + 2*v3 + v4
        )

        # Reject particles that enter the cylinder
        valid &= x_new**2 + y_new**2 > R**2

        # Reject particles outside the computational domain
        valid &= (
            (x_new >= x_grid.min()) &
            (x_new <= x_grid.max()) &
            (y_new >= y_grid.min()) &
            (y_new <= y_grid.max())
        )

        # Update surviving particles
        x[ids[valid]] = x_new[valid]
        y[ids[valid]] = y_new[valid]

        # Permanently deactivate invalid particles
        alive[ids[~valid]] = False

    return x, y, alive, dt * num_steps


# --------------------------------------------------
# 5. RENDER CLEAN PARTICLE IMAGES
# --------------------------------------------------

HEIGHT = 256
WIDTH = 512

sigma = 1.2
peak_intensity = 220


def render_image(px, py):

    image = np.zeros(
        (HEIGHT, WIDTH),
        dtype=np.float32
    )

    # Convert physical coordinates to pixel coordinates
    col = (
        (px - x_grid.min()) /
        (x_grid.max() - x_grid.min())
    ) * (WIDTH - 1)

    row = (
        (y_grid.max() - py) /
        (y_grid.max() - y_grid.min())
    ) * (HEIGHT - 1)

    # Render each particle as a Gaussian spot
    for cx, cy in zip(col, row):

        if not np.isfinite(cx) or not np.isfinite(cy):
            continue

        x_min = max(0, int(cx) - 4)
        x_max = min(WIDTH, int(cx) + 5)

        y_min = max(0, int(cy) - 4)
        y_max = min(HEIGHT, int(cy) + 5)

        xx, yy = np.meshgrid(
            np.arange(x_min, x_max),
            np.arange(y_min, y_max)
        )

        gaussian = peak_intensity * np.exp(
            -(
                (xx - cx)**2 + (yy - cy)**2
            ) / (2 * sigma**2)
        )

        image[y_min:y_max, x_min:x_max] += gaussian

    return np.clip(image, 0, 255).astype(np.uint8)


# --------------------------------------------------
# 6. GENERATE REPEATED DENSITY EXPERIMENTS
# --------------------------------------------------

particle_counts = [150, 300, 600, 900]

seeds = range(10)

output_root = Path(
    "data/synthetic/repeated_density"
)

output_root.mkdir(
    parents=True,
    exist_ok=True
)

for seed in seeds:

    print(f"\n{'='*45}")
    print(f"GENERATING DATA FOR SEED {seed}")
    print(f"{'='*45}")

    # Each seed creates an independent particle arrangement
    rng = np.random.default_rng(seed)

    # Generate one master population of exactly 900 particles
    x_initial_master, y_initial_master = generate_particles(
        rng, 900
    )

    # Advect the master population only once
    x_final_master, y_final_master, alive_master, total_time = (
        advect_particles(
            x_initial_master,
            y_initial_master
        )
    )

    # Create nested density conditions
    for count in particle_counts:

        x_initial_subset = x_initial_master[:count]
        y_initial_subset = y_initial_master[:count]

        x_final_subset = x_final_master[:count]
        y_final_subset = y_final_master[:count]

        alive_subset = alive_master[:count]

        # Frame 1: all initial particles
        frame_1 = render_image(
            x_initial_subset,
            y_initial_subset
        )

        # Frame 2: only surviving particles
        frame_2 = render_image(
            x_final_subset[alive_subset],
            y_final_subset[alive_subset]
        )

        # Create output directory
        output_dir = (
            output_root /
            f"seed_{seed}" /
            f"density_{count}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save images
        plt.imsave(
            output_dir / "frame_1.png",
            frame_1,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        plt.imsave(
            output_dir / "frame_2.png",
            frame_2,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        # Save complete and matched particle ground truth
        np.savez_compressed(
            output_dir / "particle_ground_truth.npz",

            # All particles initially present
            x_initial_all=x_initial_subset,
            y_initial_all=y_initial_subset,

            # Initial positions of particles that survived
            x_initial=x_initial_subset[alive_subset],
            y_initial=y_initial_subset[alive_subset],

            # Final positions of those same particles
            x_final=x_final_subset[alive_subset],
            y_final=y_final_subset[alive_subset],

            # Survival information
            alive=alive_subset,

            initial_count=count,
            surviving_count=int(np.sum(alive_subset)),

            dt=total_time,
            seed=seed,
            requested_density=count
        )

        print(
            f"Seed {seed} | Density {count} | "
            f"Initial: {count} | "
            f"Surviving: {np.sum(alive_subset)}"
        )


# --------------------------------------------------
# 7. DISPLAY ONE EXAMPLE: SEED 0, DENSITY 900
# --------------------------------------------------

example_dir = (
    output_root / "seed_0" / "density_900"
)

frame_1 = plt.imread(example_dir / "frame_1.png")
frame_2 = plt.imread(example_dir / "frame_2.png")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(frame_1, cmap="gray")
axes[0].set_title("Frame 1: 900 particles")

axes[1].imshow(frame_2, cmap="gray")
axes[1].set_title("Frame 2: surviving particles")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

print("\nAll repeated particle-density datasets generated!")
print("Total evaluations prepared:", len(seeds) * len(particle_counts))
