
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Define the flow domain
x = np.linspace(-3, 8, 300)
y = np.linspace(-3, 3, 200)

X, Y = np.meshgrid(x, y)

# 2. Cylinder parameters
R = 0.5
U_inf = 1.0

# 3. Convert to polar coordinates
r = np.sqrt(X**2 + Y**2)
theta = np.arctan2(Y, X)

# Avoid division by zero inside the cylinder
r_safe = np.maximum(r, R)

# 4. Potential flow around a cylinder
u_r = U_inf * (1 - (R**2 / r_safe**2)) * np.cos(theta)
u_theta = -U_inf * (1 + (R**2 / r_safe**2)) * np.sin(theta)

# 5. Convert polar velocity to Cartesian velocity
u = u_r * np.cos(theta) - u_theta * np.sin(theta)
v = u_r * np.sin(theta) + u_theta * np.cos(theta)

# 6. Mask the solid cylinder
inside = r < R
u[inside] = np.nan
v[inside] = np.nan

# 7. Calculate velocity magnitude
speed = np.sqrt(u**2 + v**2)


# 10. Check incompressibility (continuity equation)

du_dx = np.gradient(u, x, axis=1)
dv_dy = np.gradient(v, y, axis=0)

divergence = du_dx + dv_dy

# Exclude the cylinder and its immediate numerical boundary
valid = (r > R + 0.1) & np.isfinite(divergence)

mean_divergence = np.mean(np.abs(divergence[valid]))
max_divergence = np.max(np.abs(divergence[valid]))

print("Mean absolute divergence:", mean_divergence)
print("Maximum absolute divergence:", max_divergence)


# 8. Plot the velocity field
fig, ax = plt.subplots(figsize=(12, 5))

contour = ax.contourf(
    X, Y, speed,
    levels=40,
    cmap="viridis"
)

ax.streamplot(
    x, y, u, v,
    color="white",
    density=1.5,
    linewidth=0.7,
    arrowsize=0.8
)

# Draw cylinder
cylinder = plt.Circle(
    (0, 0), R,
    color="black",
    zorder=10
)
ax.add_patch(cylinder)

fig.colorbar(contour, ax=ax, label="Velocity magnitude")
ax.set_title("Potential Flow Around a Circular Cylinder")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_aspect("equal")

# 9. Save the figure and numerical data
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "potential_flow.png",
    dpi=200,
    bbox_inches="tight"
)

np.savez_compressed(
    output_dir / "potential_flow.npz",
    X=X, Y=Y, u=u, v=v, speed=speed
)

plt.show()

print("Flow field generated successfully!")
print("Saved velocity data and visualization.")
