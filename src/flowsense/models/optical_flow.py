
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ----------------------------------------
# 1. LOAD THE TWO PIV IMAGES
# ----------------------------------------

data_dir = Path("data/synthetic")

frame1 = cv2.imread(
    str(data_dir / "frame_1.png"),
    cv2.IMREAD_GRAYSCALE
)

frame2 = cv2.imread(
    str(data_dir / "frame_2.png"),
    cv2.IMREAD_GRAYSCALE
)

if frame1 is None or frame2 is None:
    raise FileNotFoundError("Could not load PIV image pair.")

# ----------------------------------------
# 2. DEFINE PHYSICAL PARAMETERS
# ----------------------------------------

x_min, x_max = -3, 8
y_min, y_max = -3, 3

width = frame1.shape[1]
height = frame1.shape[0]

pixels_per_unit_x = (width - 1) / (x_max - x_min)
pixels_per_unit_y = (height - 1) / (y_max - y_min)

frame_interval = 0.1

# ----------------------------------------
# 3. COMPUTE DENSE OPTICAL FLOW
# ----------------------------------------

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

# Horizontal and vertical pixel displacement
flow_x = flow[..., 0]
flow_y = flow[..., 1]

# ----------------------------------------
# 4. CONVERT PIXEL MOTION TO VELOCITY
# ----------------------------------------

u_pred = flow_x / (
    pixels_per_unit_x * frame_interval
)

v_pred = -flow_y / (
    pixels_per_unit_y * frame_interval
)

speed = np.sqrt(u_pred**2 + v_pred**2)

# ----------------------------------------
# 5. MASK THE CYLINDER
# ----------------------------------------

x_coordinates = np.linspace(x_min, x_max, width)
y_coordinates = np.linspace(y_max, y_min, height)

XX, YY = np.meshgrid(
    x_coordinates,
    y_coordinates
)

inside_cylinder = XX**2 + YY**2 < 0.5**2

u_pred[inside_cylinder] = np.nan
v_pred[inside_cylinder] = np.nan
speed[inside_cylinder] = np.nan

# ----------------------------------------
# 6. VISUALIZE OPTICAL FLOW
# ----------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

im = axes[0].imshow(
    speed,
    extent=[x_min, x_max, y_min, y_max],
    origin="upper",
    cmap="viridis"
)

axes[0].add_patch(
    plt.Circle((0, 0), 0.5, color="black")
)

axes[0].set_title("Velocity Magnitude from Optical Flow")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].set_aspect("equal")

fig.colorbar(im, ax=axes[0], label="Velocity")

# Show velocity vectors at selected pixels
step = 20

axes[1].imshow(
    frame1,
    extent=[x_min, x_max, y_min, y_max],
    origin="upper",
    cmap="gray"
)

axes[1].quiver(
    XX[::step, ::step],
    YY[::step, ::step],
    u_pred[::step, ::step],
    v_pred[::step, ::step],
    color="red"
)

axes[1].add_patch(
    plt.Circle((0, 0), 0.5, color="black")
)

axes[1].set_title("Estimated Velocity Vectors")
axes[1].set_xlabel("x")
axes[1].set_ylabel("y")
axes[1].set_aspect("equal")

plt.tight_layout()

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_dir / "optical_flow_result.png",
    dpi=200
)

plt.show()

# FAR-FIELD DIAGNOSTICS

far_field = (
    (XX > 3.0) &
    (XX < 6.0) &
    (np.abs(YY) > 1.5) &
    np.isfinite(u_pred) &
    np.isfinite(v_pred)
)

u_far = u_pred[far_field]
v_far = v_pred[far_field]

print("\n--- FAR-FIELD DIAGNOSTICS ---")
print("Expected horizontal velocity: 1.0")
print("Estimated mean horizontal velocity:", np.mean(u_far))
print("Estimated mean vertical velocity:", np.mean(v_far))
print("Estimated mean speed:", np.mean(np.sqrt(u_far**2 + v_far**2)))
print("Number of selected pixels:", len(u_far))


# ----------------------------------------
# 8. GROUND-TRUTH COMPARISON
# ----------------------------------------

truth = np.load("data/processed/potential_flow.npz")

u_true_grid = truth["u"]
v_true_grid = truth["v"]

# Map image pixel coordinates to the original
# velocity-field grid.

true_y = np.linspace(y_max, y_min, height)
true_x = np.linspace(x_min, x_max, width)

XX_true, YY_true = np.meshgrid(true_x, true_y)

u_true_grid = truth["u"]
v_true_grid = truth["v"]
X_true = truth["X"]
Y_true = truth["Y"]
x_grid = X_true[0, :]
y_grid = Y_true[:, 0]

from scipy.interpolate import RegularGridInterpolator

u_true_interp = RegularGridInterpolator(
    (y_grid, x_grid),
    u_true_grid,
    bounds_error=False,
    fill_value=np.nan
)

v_true_interp = RegularGridInterpolator(
    (y_grid, x_grid),
    v_true_grid,
    bounds_error=False,
    fill_value=np.nan
)

points = np.column_stack((
    YY_true.ravel(),
    XX_true.ravel()
))

u_true = u_true_interp(points).reshape(height, width)
v_true = v_true_interp(points).reshape(height, width)

# Compare only fluid pixels with valid values
valid_mask = (
    np.isfinite(u_pred) &
    np.isfinite(v_pred) &
    np.isfinite(u_true) &
    np.isfinite(v_true) &
    (~inside_cylinder)
)

u_error = np.abs(u_pred[valid_mask] - u_true[valid_mask])
v_error = np.abs(v_pred[valid_mask] - v_true[valid_mask])

print("\n--- GROUND TRUTH VALIDATION ---")
print("Horizontal velocity MAE:", np.mean(u_error))
print("Vertical velocity MAE:", np.mean(v_error))
print("Valid comparison pixels:", np.sum(valid_mask))


# ----------------------------------------
# 9. SPATIAL ERROR VISUALIZATION
# ----------------------------------------

u_error_map = np.full((height, width), np.nan)
v_error_map = np.full((height, width), np.nan)

u_error_map[valid_mask] = np.abs(
    u_pred[valid_mask] - u_true[valid_mask]
)

v_error_map[valid_mask] = np.abs(
    v_pred[valid_mask] - v_true[valid_mask]
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

im1 = axes[0].imshow(
    u_error_map,
    extent=[x_min, x_max, y_min, y_max],
    origin="upper",
    cmap="inferno"
)

axes[0].set_title("Horizontal Velocity Error")
fig.colorbar(im1, ax=axes[0], label="Absolute error")

im2 = axes[1].imshow(
    v_error_map,
    extent=[x_min, x_max, y_min, y_max],
    origin="upper",
    cmap="inferno"
)

axes[1].set_title("Vertical Velocity Error")
fig.colorbar(im2, ax=axes[1], label="Absolute error")

for ax in axes:
    ax.add_patch(plt.Circle((0, 0), 0.5, color="black"))
    ax.set_xlabel("x")
    ax.set_ylabel("y")

plt.tight_layout()

plt.savefig(
    "data/processed/velocity_error_maps.png",
    dpi=200
)

plt.show()



# ----------------------------------------
# 10. REGION-WISE ERROR ANALYSIS
# ----------------------------------------

# Distance from each pixel to the nearest image boundary
yy, xx = np.indices((height, width))

boundary_distance = np.minimum.reduce([
    xx,
    width - 1 - xx,
    yy,
    height - 1 - yy
])

boundary_mask = boundary_distance < 20
interior_mask = boundary_distance >= 20

# Region near cylinder
cylinder_region = (
    (XX**2 + YY**2 > 0.5**2) &
    (XX**2 + YY**2 < 1.5**2)
)

def report_region(name, region):

    mask = valid_mask & region

    if np.sum(mask) == 0:
        print(name, ": No valid pixels")
        return

    mae_u = np.mean(
        np.abs(u_pred[mask] - u_true[mask])
    )

    mae_v = np.mean(
        np.abs(v_pred[mask] - v_true[mask])
    )

    print(f"\n{name}")
    print("Horizontal MAE:", mae_u)
    print("Vertical MAE:", mae_v)
    print("Pixel count:", np.sum(mask))


report_region("BOUNDARY REGION", boundary_mask)
report_region("INTERIOR REGION", interior_mask)
report_region("CYLINDER REGION", cylinder_region)


# ----------------------------------------
# 11. INDIVIDUAL BOUNDARY ANALYSIS
# ----------------------------------------

margin = 20

regions = {
    "LEFT": xx < margin,
    "RIGHT": xx >= width - margin,
    "TOP": yy < margin,
    "BOTTOM": yy >= height - margin
}

print("\n--- INDIVIDUAL BOUNDARIES ---")

for name, region in regions.items():

    mask = valid_mask & region

    mae_u = np.mean(
        np.abs(u_pred[mask] - u_true[mask])
    )

    mae_v = np.mean(
        np.abs(v_pred[mask] - v_true[mask])
    )

    print(f"\n{name}")
    print("Horizontal MAE:", mae_u)
    print("Vertical MAE:", mae_v)
    print("Pixels:", np.sum(mask))



print("Optical flow calculation completed!")
print("Image dimensions:", frame1.shape)
print("Mean estimated speed:", np.nanmean(speed))
