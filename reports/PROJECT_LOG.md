# FlowSense project log

## 2026-12-04 — Project kickoff
- Locked working direction: physics-guided visual flow reconstruction.
- Initial benchmark: 2D cylinder wake.
- Initial outputs: u and v velocity fields.
- Plan: create controlled synthetic particle images from known velocity fields.
- Dataset review: large Caltech experimental PIV dataset (64.8 GB); large OpenFOAM Re=300 archive (38.3 GB); small PINNeAPPle benchmark provides vorticity fields only.
- Decision: do not download large data immediately. First establish a small controlled pipeline.
- No results claimed yet.


## Experiment 01 — Initial Particle Seeding

### Objective
Establish a baseline for image-based velocity reconstruction
using synthetic PIV particle images and Farneback optical flow.

### Configuration
- Initial particle count: 500
- Seeding region:
  - x: [-2.5, 7.5]
  - y: [-2.5, 2.5]
- Image domain:
  - x: [-3, 8]
  - y: [-3, 3]
- Image dimensions: 512 x 256
- Frame interval: 0.1 seconds
- Optical flow: Farneback
- Random seed: 42

### Image Coverage Analysis

| Measurement | Frame 1 | Frame 2 |
|---|---:|---:|
| Mean image intensity | 9.8958 | 9.8918 |
| Boundary intensity | 2.5255 | 2.5509 |
| Interior intensity | 12.0009 | 11.9886 |

Boundary image intensity was approximately 79% lower
than interior intensity.

### Ground-Truth Validation

| Metric | Result |
|---|---:|
| Overall horizontal MAE | 0.19519 |
| Overall vertical MAE | 0.00948 |
| Valid comparison pixels | 129386 |
| Far-field horizontal velocity | 0.75781 |
| Far-field vertical velocity | -0.0000087 |

### Region-Wise Error Analysis

| Region | Horizontal MAE | Vertical MAE |
|---|---:|---:|
| Boundary | 0.74282 | 0.00893 |
| Interior | 0.03615 | 0.00964 |
| Cylinder | 0.08837 | 0.05299 |

### Individual Boundary Analysis

| Boundary | Horizontal MAE | Vertical MAE |
|---|---:|---:|
| Left | 0.74209 | 0.01366 |
| Right | 0.84081 | 0.00237 |
| Top | 0.77772 | 0.00930 |
| Bottom | 0.69039 | 0.00941 |

### Observations

1. Horizontal velocity reconstruction error was substantially
   higher near image boundaries than in the interior.
2. The right boundary exhibited the highest horizontal MAE.
3. Particle coverage analysis revealed insufficient seeding
   near the outer image boundaries.
4. The far-field horizontal velocity estimate (0.75781)
   underestimated the expected free-stream velocity of 1.0.

### Interpretation

The initial experiment revealed significant sensitivity of
dense optical-flow reconstruction to spatial particle coverage.

Insufficient particle coverage near image boundaries was
identified as a plausible contributor to reconstruction error.

### Limitations

- Only one random realization was evaluated.
- Particle coverage and boundary effects were not independently isolated.
- Optical flow estimates apparent image motion, not direct
  Eulerian velocity measurements.
- Statistical repeatability has not yet been established.

### Status
Completed — Initial optical-flow baseline established.



## Experiment 02 — Expanded Particle Seeding

### Configuration
- Initial particle count: 600
- Seeding region: [-2.95, 7.95] x [-2.95, 2.95]
- Frame interval: 0.1 seconds
- Image dimensions: 512 x 256
- Optical flow: Farneback

### Results
- Overall horizontal MAE: 0.04616
- Overall vertical MAE: 0.00997
- Boundary horizontal MAE: 0.11138
- Interior horizontal MAE: 0.02722
- Cylinder horizontal MAE: 0.07721
- Cylinder vertical MAE: 0.06644
- Far-field horizontal velocity: 0.96385

### Comparison with Experiment 01
- Overall horizontal MAE reduction: approximately 76.3%
- Boundary horizontal MAE reduction: approximately 85.0%
- Far-field estimate moved closer to expected velocity of 1.0.

### Interpretation
Expanded particle seeding substantially improved the observed
optical-flow reconstruction results, particularly near image boundaries.

### Limitations
Only one stochastic realization per configuration has been tested.
The effects of particle count, seeding region and random variation
have not yet been independently isolated.


## Experiment 03 — Effect of Particle Density on Optical Flow

### Objective
Investigate how tracer-particle density influences
image-based velocity reconstruction accuracy.

### Fixed Configuration
- Seeding region: [-2.95, 7.95] x [-2.95, 2.95]
- Image dimensions: 512 x 256
- Frame interval: 0.1 seconds
- Particle spot size: sigma = 1.2
- Random seed: 42
- Optical flow: Farneback
- Flow field: Potential flow around a circular cylinder

### Experimental Variables
- Low density: 300 particles
- Medium density: 600 particles
- High density: 900 particles

### Results

| Metric | 300 | 600 | 900 |
|---|---:|---:|---:|
| Overall horizontal MAE | 0.17835 | 0.04616 | 0.01159 |
| Overall vertical MAE | 0.01416 | 0.00997 | 0.00756 |
| Boundary horizontal MAE | 0.22906 | 0.11138 | 0.01933 |
| Interior horizontal MAE | 0.16362 | 0.02722 | 0.00934 |
| Cylinder horizontal MAE | 0.20963 | 0.07721 | 0.05469 |
| Cylinder vertical MAE | 0.08539 | 0.06644 | 0.05258 |
| Far-field horizontal velocity | 0.84621 | 0.96385 | 0.99109 |

### Observations
1. Increasing particle count improved all reported aggregate
   velocity-error metrics across the three configurations.
2. Horizontal MAE decreased by approximately 93.5% between
   300 and 900 particles.
3. Far-field velocity estimation approached the expected
   free-stream velocity of 1.0.
4. The cylinder region remained more challenging than the
   overall domain, even at high particle density.

### Interpretation
Higher particle density appears to provide richer local
image information, improving optical-flow displacement
estimation under the current synthetic conditions.

### Limitations
- One random seed has been evaluated.
- Multiple independent realizations are required.
- Particle overlap and saturation have not been systematically
  investigated.
- The ground-truth comparison uses the steady velocity field
  rather than trajectory-averaged particle velocity.
- Results are specific to the current image resolution,
  particle rendering and Farneback parameters.

### Status
Completed — Preliminary particle-density sweep.
