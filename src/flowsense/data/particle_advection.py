
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator

np.random.seed(42)

# 1. Load the velocity field
data = np.load("data/processed/potential_flow.npz")

X = data["X"]
Y = data["Y"]
u = data["u"]
v = data["v"]

R = 0.5

# 2. Create bilinear interpolators
# Grid order is (y, x), matching the array dimensions.

u_interpolator = RegularGridInterpolator(
    (Y[:, 0], X[0, :]),
    u,
    bounds_error=False,
    fill_value=np.nan
)

v_interpolator = RegularGridInterpolator(
    (Y[:, 0], X[0, :]),
    v,
    bounds_error=False,
    fill_value=np.nan
)

# 3. Define the velocity evaluation function
def velocity(x, y):

    points = np.column_stack((y, x))

    u_value = u_interpolator(points)
    v_value = v_interpolator(points)

    return u_value, v_value


# 4. Generate initial particles
N = 500

x = np.random.uniform(-2.5, 7.5, N)
y = np.random.uniform(-2.5, 2.5, N)

# Remove particles inside cylinder
outside = x**2 + y**2 > R**2

x = x[outside]
y = y[outside]

x_initial = x.copy()
y_initial = y.copy()

# 5. RK4 simulation
dt = 0.02
num_steps = 100

for step in range(num_steps):

    # First evaluation
    u1, v1 = velocity(x, y)

    # Second evaluation
    u2, v2 = velocity(
        x + 0.5 * dt * u1,
        y + 0.5 * dt * v1
    )

    # Third evaluation
    u3, v3 = velocity(
        x + 0.5 * dt * u2,
        y + 0.5 * dt * v2
    )

    # Fourth evaluation
    u4, v4 = velocity(
        x + dt * u3,
        y + dt * v3
    )

    # Check for invalid interpolation values
    valid = (
        np.isfinite(u1) & np.isfinite(v1) &
        np.isfinite(u2) & np.isfinite(v2) &
        np.isfinite(u3) & np.isfinite(v3) &
        np.isfinite(u4) & np.isfinite(v4)
    )

    # RK4 position update
    x_new = x + (dt / 6) * (
        u1 + 2*u2 + 2*u3 + u4
    )

    y_new = y + (dt / 6) * (
        v1 + 2*v2 + 2*v3 + v4
    )

    # Remove invalid particles, particles entering
    # the cylinder, and particles outside the domain.
    valid &= (x_new**2 + y_new**2 > R**2)
    valid &= (x_new >= X.min()) & (x_new <= X.max())
    valid &= (y_new >= Y.min()) & (y_new <= Y.max())

    x = x_new[valid]
    y = y_new[valid]


# 6. Visualize results
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(x_initial, y_initial, s=5)
axes[0].set_title("Initial Particle Positions")

axes[1].scatter(x, y, s=5)
axes[1].set_title("Final Particle Positions (RK4)")

for ax in axes:
    ax.add_patch(plt.Circle((0, 0), R, color="black"))
    ax.set_xlim(-3, 8)
    ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

plt.tight_layout()

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "particle_advection_rk4.png",
    dpi=200
)

plt.show()

print("RK4 particle advection completed!")
print("Initial particles:", len(x_initial))
print("Final particles:", len(x))
print("Particles removed:", len(x_initial) - len(x))
print("Simulation time:", dt * num_steps)
