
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
# 3. GENERATE INITIAL PARTICLES
# --------------------------------------------------

np.random.seed(42)

N = 900

x0 = np.random.uniform(-2.95, 7.95, N)
y0 = np.random.uniform(-2.95, 2.95, N)

outside = x0**2 + y0**2 > R**2

x0 = x0[outside]
y0 = y0[outside]

# Keep original positions for Frame 1
x_initial = x0.copy()
y_initial = y0.copy()

x = x0.copy()
y = y0.copy()

alive = np.ones(len(x), dtype=bool)


# --------------------------------------------------
# 4. ADVECT PARTICLES USING RK4
# --------------------------------------------------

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

    valid &= x_new**2 + y_new**2 > R**2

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



# --------------------------------------------------
# 5. RENDER CLEAN PARTICLE IMAGES
# --------------------------------------------------

HEIGHT = 256
WIDTH = 512

sigma = 1.2
peak_intensity = 220


def render_image(px, py):

    # Start with a completely black image
    image = np.zeros((HEIGHT, WIDTH), dtype=np.float32)

    # Convert physical coordinates to pixel coordinates
    col = (px - x_grid.min()) / (
        x_grid.max() - x_grid.min()
    ) * (WIDTH - 1)

    row = (y_grid.max() - py) / (
        y_grid.max() - y_grid.min()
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
            -((xx - cx)**2 + (yy - cy)**2) /
            (2 * sigma**2)
        )

        image[y_min:y_max, x_min:x_max] += gaussian

    # No noise is added here!
    return np.clip(image, 0, 255).astype(np.uint8)



# --------------------------------------------------
# 6. GENERATE MULTIPLE PARTICLE-DENSITY CONDITIONS
# --------------------------------------------------

particle_counts = [150, 300, 600, 900]

output_root = Path("data/synthetic")
output_root.mkdir(parents=True, exist_ok=True)

for count in particle_counts:

    # Select the first 'count' particles
    # from the same master population.

    x_initial_subset = x_initial[:count]
    y_initial_subset = y_initial[:count]

    x_final_subset = x[:count]
    y_final_subset = y[:count]

    alive_subset = alive[:count]

    # Frame 1: all selected initial particles
    frame_1 = render_image(
        x_initial_subset,
        y_initial_subset
    )

    # Frame 2: only selected particles that survived
    frame_2 = render_image(
        x_final_subset[alive_subset],
        y_final_subset[alive_subset]
    )

    # Create separate folder for each density
    output_dir = output_root / f"density_{count}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save clean images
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

    # Save corresponding particle ground truth
    np.savez_compressed(
        output_dir / "particle_ground_truth.npz",
        x_initial=x_initial_subset[alive_subset],
        y_initial=y_initial_subset[alive_subset],
        x_final=x_final_subset[alive_subset],
        y_final=y_final_subset[alive_subset],
        dt=dt * num_steps
    )

    print(f"\nGenerated density condition: {count}")
    print("Initial particles:", len(x_initial_subset))
    print("Surviving particles:", np.sum(alive_subset))


# --------------------------------------------------
# 7. DISPLAY THE DENSEST CONDITION
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(frame_1, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Frame 1: 900-particle condition")

axes[1].imshow(frame_2, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Frame 2: 900-particle condition")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

print("\nAll particle-density datasets generated!")
