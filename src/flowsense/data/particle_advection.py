
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Reproducibility
np.random.seed(42)

# 1. Load our previously generated flow field
data = np.load("data/processed/potential_flow.npz")

X = data["X"]
Y = data["Y"]
u = data["u"]
v = data["v"]

# 2. Generate tracer particles outside the cylinder
R = 0.5
N = 500

x_particles = np.random.uniform(-2.5, 7.5, N)
y_particles = np.random.uniform(-2.5, 2.5, N)

# Remove particles initially inside the cylinder
valid = x_particles**2 + y_particles**2 > R**2

x_particles = x_particles[valid]
y_particles = y_particles[valid]

# 3. Simulation parameters
dt = 0.02
num_steps = 100

# 4. Save initial particle positions
x_initial = x_particles.copy()
y_initial = y_particles.copy()

# 5. Particle advection using Euler integration
for step in range(num_steps):

    # Find nearest grid locations
    ix = np.abs(X[0, :] - x_particles[:, None]).argmin(axis=1)
    iy = np.abs(Y[:, 0] - y_particles[:, None]).argmin(axis=1)

    # Sample local velocity
    u_local = u[iy, ix]
    v_local = v[iy, ix]

    # Update particle positions
    x_particles += u_local * dt
    y_particles += v_local * dt

    # Keep particles outside cylinder
    inside = x_particles**2 + y_particles**2 < R**2
    x_particles[inside] = x_initial[inside]
    y_particles[inside] = y_initial[inside]

# 6. Plot initial and final positions
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(x_initial, y_initial, s=5)
axes[0].set_title("Initial Particle Positions")

axes[1].scatter(x_particles, y_particles, s=5)
axes[1].set_title("Final Particle Positions")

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

plt.savefig(output_dir / "particle_advection.png", dpi=200)
plt.show()

print("Particle advection completed!")
print("Number of particles:", len(x_particles))
print("Simulation time:", dt * num_steps)
