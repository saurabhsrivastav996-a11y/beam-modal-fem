# Beam modal FEM

A reproducible finite-element benchmark for a uniform, slender Euler-Bernoulli
beam. The project assembles global stiffness and mass matrices, applies common
support conditions, computes natural frequencies and mode shapes, compares them
with analytical solutions, simulates a damped impact, and studies a rotational
spring support.

The default benchmark is a steel beam with a 1 m span and a 10 mm depth
(`L/h = 100`). Running the project creates four figures in `docs/`, also shown
below.

## Contents

- [Model and benchmark](#model-and-benchmark)
- [Numerical methods](#numerical-methods)
- [Repository guide](#repository-guide)
- [Install and reproduce](#install-and-reproduce)
- [Results and how to read the plots](#results-and-how-to-read-the-plots)
- [Validation](#validation)
- [Modeling limits](#modeling-limits)

## Model and benchmark

The default uniform rectangular beam uses SI units:

| Property | Symbol | Value |
| --- | --- | ---: |
| Length | `L` | 1.0 m |
| Width | `b` | 0.05 m |
| Height | `h` | 0.01 m |
| Cross-sectional area | `A = bh` | 5.0e-4 m^2 |
| Second moment of area | `I = bh^3/12` | 4.1667e-9 m^4 |
| Young's modulus | `E` | 210 GPa |
| Density | `rho` | 7850 kg/m^3 |
| Flexural rigidity | `EI` | 875 N m^2 |
| Slenderness ratio | `L/h` | 100 |

`Beam` in `src/beam_model.py` holds the default properties. A beam node has
transverse displacement `w` and cross-section rotation `theta`; the assembled
degree-of-freedom ordering is
`[w0, theta0, w1, theta1, ..., wN, thetaN]`.

### Element equations and assembly

For an element of length `ell`, with local degrees of freedom
`[w1, theta1, w2, theta2]`, the Euler-Bernoulli bending stiffness and consistent
mass matrices are

```text
ke = (EI/ell^3) *
[[ 12,    6ell, -12,    6ell],
 [ 6ell, 4ell^2, -6ell, 2ell^2],
 [-12,   -6ell,  12,   -6ell],
 [ 6ell, 2ell^2, -6ell, 4ell^2]]

me = (rho A ell/420) *
[[156,    22ell,  54,   -13ell],
 [22ell, 4ell^2, 13ell, -3ell^2],
 [ 54,    13ell, 156,   -22ell],
 [-13ell,-3ell^2,-22ell, 4ell^2]]
```

`assemble()` places each element matrix into the global matrices at indices
`2e:2e+4`. Essential boundary conditions are imposed by removing constrained
degrees of freedom from `K` and `M`, not by modifying their rows or columns:

| Support case | Constrained global DOFs |
| --- | --- |
| Cantilever | `[0, 1]` (left displacement and rotation) |
| Pinned-pinned | `[0, 2N]` (displacement at both ends) |
| Clamped-clamped | `[0, 1, 2N, 2N+1]` (displacement and rotation at both ends) |

The elastic rotational-support study is a separate cantilever-style case: the
left transverse displacement is fixed, its rotation is connected to ground by a
spring of stiffness `k_theta`, and the right end is free. The plotted parameter
is `kappa = k_theta L / EI`. At zero spring stiffness, this support arrangement
has a rigid-body rotational mode (`f1 = 0`); as stiffness increases, its first
frequency tends to the clamped-free value. It is not the pinned-pinned case.

### Modal solution and analytical reference

After applying the support constraints, the undamped free-vibration problem is
the generalized eigenproblem

```text
K_free phi = omega^2 M_free phi
f = omega / (2 pi)
```

The code solves this with `scipy.linalg.eigh`, reinserts zero values at fixed
degrees of freedom, and scales each mode so that its largest absolute nodal
transverse displacement is one. The analytical reference frequencies are

```text
f_n = ((beta_n L)^2 / (2 pi L^2)) * sqrt(EI / (rho A))
```

The first three dimensionless roots `beta_n L` used by the benchmark are:

| Support case | `beta_n L`, modes 1–3 |
| --- | --- |
| Cantilever | 1.875104, 4.694091, 7.854757 |
| Pinned-pinned | pi, 2 pi, 3 pi |
| Clamped-clamped | 4.730041, 7.853205, 10.995608 |

The mesh study uses `N = [2, 4, 8, 16, 32, 64]` equal elements and reports relative
frequency error, `100 * abs(f_FE - f_exact) / f_exact`, for the first three
modes.

### Damped impact and FFT

The transient uses a cantilever and a brief half-sine point force at the free
tip. The default load is 100 N peak for 2 ms. Rayleigh damping is
`C = alpha M_free + beta K_free`, with `alpha` and `beta` selected so that modes
1 and 2 have damping ratio `zeta = 0.02`:

```text
zeta_i = alpha / (2 omega_i) + beta omega_i / 2
```

The first-order displacement/velocity system is integrated by
`scipy.integrate.solve_ivp(method="Radau")` for 2 s and sampled at 1000 Hz. The
Hann-windowed displacement is transformed with `rfft`; the reference damped
frequencies shown in the plot are
`f_d,n = f_n sqrt(1 - zeta^2)`. The default record has 0.5 Hz frequency-bin
spacing.

## Repository guide

```text
.
├── docs/                    # Generated plot images
├── scripts/run_all.py       # Rebuild all four plots
├── src/
│   ├── beam_model.py        # Beam properties, element matrices, assembly, DOFs
│   ├── modal_analysis.py    # Generalized eigensolve and analytical frequencies
│   ├── transient_fft.py     # Rayleigh damping, impact response, FFT
│   └── sensitivity.py       # Rotational spring stiffness sweep
├── tests/test_fem.py        # Focused unittest coverage
├── requirements.txt         # NumPy, SciPy, Matplotlib
└── README.md
```

## Install and reproduce

Python 3.10 or later is recommended. From the repository root, install the
dependencies, run the tests, and regenerate all figures:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/run_all.py
```

The plot script writes `mode_shapes.png`, `mesh_convergence.png`,
`transient_fft.png`, and `boundary_sensitivity.png` under `docs/`. It uses
Matplotlib's non-interactive `Agg` backend, so it can also run in a headless
environment.

## Results and how to read the plots

### Mode shapes

![First three normalized mode shapes for cantilever, pinned-pinned, and clamped-clamped supports](docs/mode_shapes.png)

The three panels show the first three normalized transverse mode shapes, computed
with 32 elements. Read each curve as relative displacement along the 1 m span;
the normalization makes amplitudes comparable in shape only, not in physical
displacement units. Nodal displacement is zero at pinned ends and both
displacement and slope are constrained at clamped ends.

### Mesh convergence

![Relative modal frequency error by element count and support condition](docs/mesh_convergence.png)

Each panel compares finite-element frequencies with the matching analytical
roots. The horizontal dashed line marks 0.5% relative error. The curves decrease
as the mesh is refined, and the finite-element frequencies approach the
analytical values from above. At the coarsest mesh, some higher modes are not
available for the clamped-clamped case; only computed modes are plotted.

### Transient response and FFT

![Damped cantilever impact displacement and its windowed FFT](docs/transient_fft.png)

The upper panel shows the decaying cantilever tip displacement after the
2 ms half-sine impact. The lower panel shows its single-sided Hann-windowed
displacement spectrum and vertical markers at the first three damped modal
frequencies. The first-mode peak is dominant for this tip excitation; higher
frequency content is present at much smaller amplitude. The indicated 0.50 Hz
bin spacing follows from the 2 s record.

### Rotational support sensitivity

![First natural frequency versus dimensionless rotational spring stiffness](docs/boundary_sensitivity.png)

The semi-log curve shows the first frequency rising from the low-stiffness
rigid-body regime toward the analytical clamped-free first frequency as
`kappa` increases from `1e-2` to `1e4`. The dashed zero-frequency line is the
pinned-free rigid-body limit for this particular spring model; the upper dashed
line is the clamped-free analytical limit.

## Validation

`tests/test_fem.py` covers four behaviors:

1. Assembled stiffness and mass matrices are symmetric, and the reduced matrices
   are positive definite for all three standard support cases.
2. The first three finite-element frequencies at 20 elements are each within
   0.5% of the analytical benchmark for cantilever, pinned-pinned, and
   clamped-clamped beams.
3. The dominant transient FFT peak is within one frequency bin of the
   first damped modal frequency.
4. The rotational spring produces a zero-frequency rigid-body mode at zero
   stiffness, approaches the clamped-free analytical frequency at the high end
   of the sweep, and increases monotonically over the plotted sweep.

Run the test suite with `python -m unittest discover -s tests -v`. Rebuild the
figures independently with `python scripts/run_all.py`.

## Modeling limits

- **Euler-Bernoulli kinematics:** transverse shear deformation and rotary inertia
  are omitted. The theory is most suitable for slender beams, typically
  `L/h >= 15-20`; use a Timoshenko beam formulation for thick beams or when these
  effects matter. This benchmark has `L/h = 100`.
- **Linear beam assumptions:** the model is one-dimensional, planar, and
  linear-elastic, with small deflections and uniform material and section
  properties. It does not model axial or torsional motion, geometric
  nonlinearity, plasticity, or local three-dimensional effects.
- **Damping:** Rayleigh coefficients fit the chosen damping ratio at modes 1 and
  2 only. The stiffness-proportional part grows with frequency, so higher modes
  can be overdamped; this is not a broadband material damping law.
- **FFT trade-offs:** frequency resolution is approximately `1/T` for duration
  `T`; increasing sample rate increases Nyquist frequency but does not improve
  bin spacing unless the record is lengthened. Hann windowing reduces spectral
  leakage while broadening peaks.
