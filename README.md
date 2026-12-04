# FlowSense
**Physics-Guided Visual Flow Reconstruction**

Research prototype for reconstructing 2D fluid velocity fields from sparse/noisy visual observations.

## Research objective
Test whether physics-based constraints improve image-based velocity reconstruction under:
- sparse tracer particles
- image noise / blur / missing regions
- flow conditions not represented in training (initially Reynolds-number shift)

## First benchmark
2D incompressible flow past a circular cylinder (wake / vortex shedding).

## Planned pipeline
1. Obtain or generate ground-truth velocity fields: `u(x,y,t)`, `v(x,y,t)`.
2. Advect synthetic tracer particles through the known velocity field.
3. Render particle-image pairs.
4. Reconstruct velocity with a classical optical-flow/PIV baseline.
5. Train a data-driven neural baseline.
6. Add continuity and (if stable) Navier–Stokes residuals.
7. Evaluate velocity error, divergence, vorticity, robustness and OOD generalization.

## Important scope rule
The first prototype predicts **u and v only**. Pressure, 3D, diffusion models and sim-to-real validation are deferred.

## Repository layout
- `data/`: raw, processed and generated data (do not commit large datasets)
- `notebooks/`: exploratory analysis and visual checks
- `src/flowsense/data/`: loading, preprocessing and particle-image generation
- `src/flowsense/physics/`: governing equations and residuals
- `src/flowsense/models/`: classical and neural reconstruction models
- `src/flowsense/metrics/`: accuracy and physical-consistency metrics
- `configs/`: experiment configurations
- `reports/figures/`: plots for the research report
- `tests/`: unit tests and validation checks

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Reproducibility
- Fix random seeds.
- Keep train/validation/test splits separated by simulation case / Reynolds number.
- Never randomly split adjacent frames from the same trajectory across train and test.
- Record every experiment configuration and checkpoint.
- Do not report results until the baseline and data pipeline are validated.

## Current research status
Formulation and literature review stage. No experimental results are claimed yet.
