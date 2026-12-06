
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
# 5. RENDER PARTICLES AS GRAYSCALE IMAGE SPOTS
# --------------------------------------------------

HEIGHT = 256
WIDTH = 512

sigma = 1.2
peak_intensity = 220

rng = np.random.default_rng(42)


def render_image(px, py):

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

    # Add simple background camera noise
    image += rng.normal(3, 1.5, image.shape)

    return np.clip(image, 0, 255).astype(np.uint8)


# --------------------------------------------------
# 6. GENERATE TWO CONSECUTIVE FRAMES
# --------------------------------------------------

frame_1 = render_image(x_initial, y_initial)

# Use only particles that survived the simulation
frame_2 = render_image(x[alive], y[alive])


# --------------------------------------------------
# 7. SAVE IMAGES AND GROUND-TRUTH DATA
# --------------------------------------------------

output_dir = Path("data/synthetic")
output_dir.mkdir(parents=True, exist_ok=True)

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

# Save coordinates of particles present in both frames
np.savez_compressed(
    output_dir / "particle_ground_truth.npz",
    x_initial=x_initial[alive],
    y_initial=y_initial[alive],
    x_final=x[alive],
    y_final=y[alive],
    dt=dt * num_steps
)


# --------------------------------------------------
# 8. DISPLAY THE IMAGE PAIR
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(frame_1, cmap="gray", vmin=0, vmax=255)
axes[0].set_title("Frame 1: Initial Particles")

axes[1].imshow(frame_2, cmap="gray", vmin=0, vmax=255)
axes[1].set_title("Frame 2: Advected Particles")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.show()

print("Synthetic PIV images generated!")
print("Frame dimensions:", frame_1.shape)
print("Initial particles:", len(x_initial))
print("Surviving particles:", np.sum(alive))
print("Time interval:", dt * num_steps, "seconds")
print("Saved inside:", output_dir)
