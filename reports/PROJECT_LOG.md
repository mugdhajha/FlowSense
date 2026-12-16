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

### Experiment 04A — Initial Noise Robustness Pilot

**Objective:** Investigate how increasing Gaussian image noise affects Farnebäck optical-flow-based velocity reconstruction.

**Experimental configuration:**
- Particle count: 900 initially, 885 surviving after advection
- Image dimensions: 512 × 256
- Frame interval: 0.1 s
- Particle spot sigma: 1.2 pixels
- Noise standard deviations: 0, 1.5, 5, 10, 20
- Background intensity mean: 3
- Particle distribution: Fixed across noise conditions
- Optical-flow method: Farnebäck

**Results:**

| Noise σ | Horizontal MAE | Vertical MAE |
|---:|---:|---:|
| 0 | 0.0115 | 0.0073 |
| 1.5 | 0.0118 | 0.0076 |
| 5 | 0.0128 | 0.0092 |
| 10 | 0.0149 | 0.0117 |
| 20 | 0.0192 | 0.0187 |

**Regional results at noise σ = 20:**

| Region | Horizontal MAE |
|---|---:|
| Boundary | 0.02385 |
| Interior | 0.01785 |
| Cylinder | 0.05596 |

**Far-field result at noise σ = 20:**
- Estimated horizontal velocity: 0.99743
- Expected horizontal velocity: 1.0

**Observations:**
1. Horizontal and vertical reconstruction errors increased with image noise.
2. Vertical error showed a particularly strong increase at higher noise levels.
3. Boundary error was higher than interior error.
4. Cylinder-region error remained substantially higher than the other regions.
5. The mean far-field horizontal velocity remained close to the expected free-stream velocity.

**Limitations:**
- Only one random noise realization was used for each noise level.
- Different noise levels used different random noise realizations.
- Results were preliminary and required repeated evaluations to assess variability.
- The comparison between apparent image motion and Eulerian ground-truth velocity requires further validation, especially near the cylinder.

**Conclusion:** The pilot experiment indicated that increasing Gaussian image noise degrades optical-flow reconstruction accuracy. A repeated multi-seed experiment was subsequently conducted to assess the consistency of this trend.

**Output files:**
- `noise

### Experiment 04B — Multi-seed Noise Robustness

**Objective:** Evaluate the sensitivity of Farnebäck optical-flow-based velocity reconstruction to increasing Gaussian image noise.

**Experimental configuration:**
- Particle count: 900 initially, 885 surviving after advection
- Image dimensions: 512 × 256
- Frame interval: 0.1 s
- Particle spot sigma: 1.2 pixels
- Noise standard deviations: 0, 1.5, 5, 10, 20
- Noise realizations: 10 per noise level
- Particle distribution and underlying flow field: fixed
- Optical-flow method: Farnebäck

**Key results:**

| Noise σ | Horizontal MAE | Vertical MAE |
|---:|---:|---:|
| 0 | 0.01147 | 0.00724 |
| 1.5 | 0.01165 | 0.00757 |
| 5 | 0.01284 | 0.00932 |
| 10 | 0.01483 | 0.01230 |
| 20 | 0.01871 | 0.01868 |

**Regional observations:**
- Boundary horizontal MAE increased from 0.01945 to 0.02393.
- Interior horizontal MAE increased from 0.00915 to 0.01720.
- Cylinder-region horizontal MAE remained approximately 0.055.

**Findings:**
1. Both horizontal and vertical errors increased monotonically with noise.
2. Vertical error exhibited a larger relative increase than horizontal error.
3. Boundary and interior regions showed different noise sensitivities.
4. The cylinder region had substantially higher baseline error and comparatively little sensitivity to noise.
5. Variation across the ten noise realizations was small relative to the overall increase in error.

**Limitations:**
- Only one underlying particle distribution and one steady potential-flow field were used.
- The zero-noise condition is deterministic and therefore has zero across-seed standard deviation.
- Optical-flow estimates represent apparent image motion, whereas the reference is an Eulerian velocity field sampled at pixel locations. This comparison requires further validation, particularly near the cylinder.
- The results are preliminary and do not establish generalization to unsteady or experimentally measured flows.

**Conclusion:** The experiment provides preliminary evidence that increasing Gaussian image noise degrades optical-flow reconstruction accuracy under the current synthetic setup. The magnitude of degradation varies spatially and between velocity components.

**Output files:**
- `noise_repeated_individual_results.csv`
- `noise_repeated_summary.csv`
- `noise_repeated_plot.png`

### Experiment 05A — Particle-Density Pilot

**Objective:** Investigate how particle-image density affects Farnebäck optical-flow-based velocity reconstruction accuracy.

**Experimental configuration:**
- Particle counts requested: 150, 300, 600, 900
- Actual initial particle counts: 150, 299, 597, 885
- Surviving particles: 150, 299, 597, 885
- Image dimensions: 512 × 256
- Frame interval: 0.1 s
- Particle spot sigma: 1.2 pixels
- Particle distribution: Nested subsets of one master population
- Optical-flow method: Farnebäck
- Noise: No added random noise

**Overall results:**

| Actual initial particles | Horizontal MAE | Vertical MAE |
|---:|---:|---:|
| 150 | 0.39328 | 0.01768 |
| 299 | 0.15320 | 0.01275 |
| 597 | 0.03570 | 0.00864 |
| 885 | 0.01147 | 0.00724 |

**Far-field results:**

| Particles | Estimated horizontal velocity |
|---:|---:|
| 150 | 0.49998 |
| 299 | 0.90038 |
| 597 | 0.95499 |
| 885 | 0.99120 |

Expected free-stream horizontal velocity: 1.0.

**Regional observations:**
- Boundary horizontal MAE decreased from 0.46356 to 0.01945.
- Interior horizontal MAE decreased from 0.37287 to 0.00915.
- Cylinder-region horizontal MAE decreased from 0.32797 to 0.05489.
- The cylinder region retained comparatively high error even at the highest particle density.

**Findings:**
1. Both horizontal and vertical reconstruction errors decreased monotonically with increasing particle count.
2. Horizontal reconstruction showed a particularly substantial improvement.
3. Far-field velocity estimates approached the expected free-stream velocity as particle density increased.
4. Boundary and interior reconstruction accuracy improved substantially.
5. Near-cylinder reconstruction remained comparatively challenging.

**Limitations:**
- Only one master particle distribution was used.
- Density conditions are nested subsets, not independent particle realizations.
- Farnebäck generates dense estimates even in regions with insufficient image texture.
- Pixel-level Eulerian ground-truth comparison may not fully represent particle-trajectory reconstruction accuracy.
- Results are preliminary and require repetition using independent master particle distributions.

**Conclusion:** Under the current synthetic potential-flow setup, increasing particle-image density substantially improves Farnebäck optical-flow reconstruction accuracy. The result provides preliminary evidence that sparse visual observations present a significant reconstruction challenge.

**Output files:**
- `density_results.csv`
- `density_robustness_plot.png`

### Experiment 05B — Repeated Particle-Density Evaluation

**Objective:** Investigate whether the relationship between particle density and optical-flow reconstruction accuracy observed in Experiment 05A remains consistent across independently generated particle arrangements.

**Experimental setup:**
- Particle counts: 150, 300, 600, and 900.
- Independent particle arrangements: 10 random seeds.
- Total evaluations: 40.
- Each seed generated a master population of exactly 900 particles.
- Lower-density conditions were created using nested subsets of the master population.
- Particle advection: Fourth-order Runge–Kutta (RK4).
- Frame interval: 0.1 seconds.
- Image resolution: 512 × 256 pixels.
- Particle rendering: Gaussian intensity spots, with no added noise.
- Optical-flow method: OpenCV Farnebäck dense optical flow.
- Evaluation: Overall, boundary, interior, and cylinder-region velocity MAE, along with far-field velocity diagnostics.

**Results — Mean ± standard deviation across 10 seeds:**

| Particle count | Horizontal MAE | Vertical MAE |
|---:|---:|---:|
| 150 | 0.40447 ± 0.01921 | 0.01973 ± 0.00106 |
| 300 | 0.17105 ± 0.01323 | 0.01352 ± 0.00138 |
| 600 | 0.04187 ± 0.00475 | 0.00891 ± 0.00082 |
| 900 | 0.01670 ± 0.00259 | 0.00716 ± 0.00056 |

**Key findings:**
- Horizontal velocity MAE decreased by approximately 95.9% between 150 and 900 particles.
- Vertical velocity MAE decreased by approximately 63.7%.
- Boundary-region horizontal MAE decreased from 0.48815 to 0.03746.
- Interior-region horizontal MAE decreased from 0.38017 to 0.01067.
- Cylinder-region horizontal MAE decreased from 0.44061 to 0.05418, but remained substantially higher than interior-region error.
- Mean far-field horizontal velocity improved from 0.58166 to 0.98011, approaching the imposed free-stream velocity of 1.0.

**Interpretation:**

The repeated evaluation confirms the monotonic improvement in reconstruction accuracy with increasing particle density observed in Experiment 05A. The trend persists across ten independent particle arrangements, suggesting that it is not an artefact of a single random particle distribution.

The results also reveal spatially non-uniform reconstruction accuracy. Errors remain relatively high near the cylinder and image boundaries, even at the highest particle density.

**Limitations:**
- All trials use the same steady potential-flow field.
- Independent seeds vary particle arrangements, not flow conditions.
- Synthetic images use simplified Gaussian particle rendering without realistic camera effects.
- Farnebäck optical flow estimates apparent image motion, which is not necessarily identical to the underlying Eulerian velocity at every pixel.
- The current experiment does not establish generalization to real PIV data or unsteady wake flows.

**Conclusion:**

Particle density is an important factor influencing optical-flow reconstruction accuracy under the current synthetic conditions. The repeated trials provide stronger evidence for this relationship and establish a baseline for subsequent robustness and physics-guided reconstruction experiments.


## Experiment 06 — Combined Particle Density and Noise Robustness

**Status:** Completed  
**Date:** December 2026

### Objective
Investigate how particle density and additive Gaussian image noise jointly affect optical-flow-based velocity reconstruction.

### Experimental configuration
- Particle counts: 150, 300, 600, 900
- Noise standard deviations: 0, 5, 10
- Independent particle arrangements: 10
- Total evaluations: 120
- Optical-flow method: Farnebäck
- Ground truth: Steady potential flow around a circular cylinder

### Key findings

1. Increasing particle density substantially improved horizontal and vertical velocity reconstruction.
2. Vertical velocity MAE increased consistently with noise across all tested densities.
3. Horizontal velocity MAE showed an unexpected response:
   - At 150, 300 and 600 particles, increasing noise reduced mean horizontal MAE.
   - At 900 particles, increasing noise increased mean horizontal MAE.
4. The improvement at lower densities was reproducible in the paired comparisons across the ten particle arrangements.

### Preliminary spatial and texture diagnostic

A follow-up diagnostic was conducted for seed 0 with 150 particles, comparing noise levels 0 and 10.

Horizontal MAE:
- Sigma 0: 0.39839
- Sigma 10: 0.36912

Vertical MAE:
- Sigma 0: 0.02109
- Sigma 10: 0.03306

Spatial analysis showed:
- 47.20% of valid pixels experienced reduced horizontal error.
- 52.80% experienced increased horizontal error.

Local image variance was used as a proxy for image texture.

Spearman correlation between local variance and change in horizontal absolute error:
- Correlation: 0.57325
- Reported p-value: numerical underflow to 0.0; statistical significance requires more careful spatially aware analysis.

Zero-texture regions:
- Mean error change: -0.08275
- Pixels improved: 87.18%

Positive-texture regions generally showed increased horizontal error.

### Interpretation and limitations

The preliminary diagnostic suggests that the noise response is spatially dependent and associated with local image texture.

This is not yet established as a general effect. The texture analysis was performed on one particle arrangement and must be repeated across independent seeds.

Local image variance is a proxy for image texture, not a direct measurement of particle density.

The synthetic flow is steady inviscid potential flow, and the observations are simplified synthetic tracer images. Results should not be generalized to experimental turbulent PIV.

### Next steps
- Validate the texture-error relationship across all ten particle arrangements.
- Investigate the interaction between image texture and optical-flow estimation.
- Proceed towards physics-guided reconstruction and physical consistency evaluation.


## Experiment 07A — Physical Consistency Evaluation: Divergence Analysis

**Status:** Completed

### Objective
Investigate whether increasing particle density improves the physical consistency of velocity fields reconstructed using Farnebäck optical flow.

### Methodology
- Evaluated 4 particle densities: 150, 300, 600 and 900 particles.
- Used 10 independent particle arrangements per density.
- Total evaluations: 40.
- Reconstructed velocity fields using the existing Farnebäck optical-flow pipeline.
- Calculated the divergence:

  \[
  \nabla \cdot \mathbf{u} =
  \frac{\partial u}{\partial x}+
  \frac{\partial v}{\partial y}
  \]

- Interpolated the ground-truth velocity field onto the image grid before calculating its numerical divergence.
- Used a common evaluation region, excluding the cylinder vicinity and outer domain boundaries.
- Evaluated mean absolute divergence, RMS divergence, maximum absolute divergence and 99th-percentile absolute divergence.

### Results and Observations

Results are reported as mean ± standard deviation across 10 independent particle arrangements.

| Particle count | Mean absolute divergence | RMS divergence | 99th percentile absolute divergence |
|---:|---:|---:|---:|
| 150 | 1.2479 ± 0.1016 | 4.1132 ± 0.1981 | 20.4114 ± 0.2508 |
| 300 | 0.9697 ± 0.1388 | 3.4551 ± 0.3087 | 19.3520 ± 0.6915 |
| 600 | 0.3683 ± 0.0630 | 1.7610 ± 0.2887 | 8.9756 ± 3.1404 |
| 900 | 0.1638 ± 0.0364 | 0.7111 ± 0.3200 | 1.7590 ± 0.5961 |

Additional observations:

1. Mean absolute divergence decreased by approximately 86.9% between 150 and 900 particles.
2. RMS divergence decreased by approximately 82.7% over the same density range.
3. The 99th-percentile absolute divergence also decreased substantially, indicating improvement in the upper tail of the divergence distribution.
4. Mean maximum absolute divergence decreased from approximately 30.08 to 20.66, although substantial extreme local values remained.
5. The density trend is consistent with the improvement in velocity reconstruction accuracy observed in Experiment 05.

### Interpretation

Increasing particle density appears to improve both velocity reconstruction accuracy and physical consistency, as measured by numerical divergence.

The improvement is particularly pronounced between 300 and 600 particles. However, low divergence does not necessarily imply accurate velocity reconstruction. Both properties must be evaluated independently.

### Limitations

- The experiment uses a steady, inviscid potential-flow benchmark.
- Results represent variation across particle arrangements, not independent flow simulations.
- Numerical differentiation can amplify local optical-flow errors.
- Maximum divergence remains sensitive to isolated extreme values.
- The findings have not yet been validated on transient viscous flows.

### Output Files
- `src/flowsense/models/evaluate_divergence.py`
- `src/flowsense/models/evaluate_divergence_repeated.py`
- `data/processed/divergence_repeated_individual.csv`
- `data/processed/divergence_repeated_summary.csv`
- `data/processed/divergence_repeated_plot.png`
- `data/processed/divergence_seed0_density900.png`

### Next Step
**Experiment 07B:** Investigate whether a divergence-free projection can improve physical consistency while preserving velocity reconstruction accuracy.
