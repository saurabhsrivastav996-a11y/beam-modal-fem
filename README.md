# Beam modal FEM

A compact, reproducible Euler-Bernoulli beam finite-element benchmark. It assembles
two-degree-of-freedom beam elements, solves modal eigenproblems, checks frequencies
against analytical solutions, simulates a damped impact, and studies a rotational
spring support.

## Benchmark

The default beam is steel with length `L = 1.0 m`, width `b = 0.05 m`, height
`h = 0.01 m`, Young's modulus `E = 210 GPa`, and density `rho = 7850 kg/m^3`.
The rectangular section uses `A = bh` and `I = bh^3/12`. Nodes carry transverse
displacement and rotation in the order `[w0, theta0, w1, theta1, ...]`. Each element
uses the standard Euler-Bernoulli stiffness matrix and consistent mass matrix.
Cantilever, pinned-pinned, and clamped-clamped supports are imposed by eliminating
constrained degrees of freedom from the global matrices.

The modal benchmark compares the first three finite-element frequencies with
analytical roots for each support condition over meshes of 2, 4, 8, 16, 32, and
64 elements. The transient benchmark uses a 2 ms, 100 N half-sine transverse tip
impact, 2% Rayleigh damping fitted to the first two modes, a 2 s record, and a
1 kHz sample rate. The rotational support sweep fixes `w0`, applies a spring to
`theta0`, and plots frequency against `kappa = k_theta L / EI` from `1e-2` to
`1e4`. The spring is the only rotational restraint at the left end and the
opposite end is free: zero spring stiffness therefore has a rigid-body mode
(`f1 = 0`), while infinite stiffness tends to a clamped-free beam.

## Reproduce results

Python 3.10+ is recommended. Install dependencies and run the tests and plots:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/run_all.py
```

`scripts/run_all.py` creates:

- `docs/mode_shapes.png` — first three normalized mode shapes for all three supports.
- `docs/mesh_convergence.png` — relative frequency errors versus element count.
- `docs/transient_fft.png` — damped cantilever impact response and windowed FFT.
- `docs/boundary_sensitivity.png` — first frequency versus rotational spring stiffness.

## Modeling limits

- Euler-Bernoulli theory neglects transverse shear deformation and rotary inertia;
  it is appropriate for slender beams, typically `L/h >= 15-20`. Use a Timoshenko
  beam model for thick/deep beams or higher-frequency response where these effects
  matter. The benchmark has `L/h = 100`.
- The model is one-dimensional, planar, and linear elastic, with small deflections
  and uniform material/section properties. It does not represent axial/torsional
  motion, geometric nonlinearity, plasticity, or local three-dimensional effects.
- Rayleigh damping is fitted to the first two modes at the selected damping ratio.
  Since stiffness-proportional damping increases with frequency, higher modes may
  be overdamped; the fit should not be treated as a broadband material law.
- FFT frequency resolution is approximately `1/T` for record duration `T`; this
  benchmark uses a 2 s record for 0.5 Hz bin spacing. Increasing sample rate raises
  the Nyquist frequency but does not improve bin resolution unless the record is
  also lengthened. Hann windowing reduces leakage while broadening spectral peaks.