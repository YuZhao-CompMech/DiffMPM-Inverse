# DiffMPM-Inverse

[![Tests](https://github.com/YuZhao-CompMech/DiffMPM-Inverse/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/YuZhao-CompMech/DiffMPM-Inverse/actions/workflows/tests.yml)

A differentiable material point method (MPM) that finds elastic properties from motion. Tap a soft
block, film dots on its edges, and the solver works back to the stiffness inside. Written in Python with
[NVIDIA Warp](https://github.com/NVIDIA/warp). It runs on CUDA GPUs and on the CPU.

![A tap sends waves through a block, and the hidden stiff inclusion appears from the edge dots](figures/inclusion.gif)

- **Hidden inclusion:** 231 unknown stiffness values from the motion of 38 edge dots. Three taps place the centre of a
  stiff disc within 0.1 mm in an 80 × 40 mm block. The disc comes out softer than it is (2.6 instead of 3.0 MPa) and
  28 % too small.
- **Verified gradients:** directional derivatives from the reverse pass agree with central differences to about 10⁻¹⁰.
  The full gradient agrees with an independent PyTorch version to better than 10⁻¹². For a bar vibrating at small
  strain, the derivative with respect to E converges at second order to the exact solution.
- **Cost:** all 231 derivatives take 0.12 s. Finite differences need 7.4 s for the same gradient, 60 times more.
- **Memory:** recomputing the steps in 30 parts cuts the arrays that grow with the number of steps from 1,686 to 76 MB,
  for 37 % more time.
- **Tests:** 18 tests in 10 to 20 seconds. Nine of them use the GPU if there is one, the others always run on the CPU.
  GitHub Actions repeats all 18 on Linux without a GPU after every push.

All data are synthetic. [The table below](#where-the-data-come-from) says how they were made for each study.

## Method

The forward model is explicit MLS-MPM with APIC transfers, quadratic B-splines and a compressible
Neo-Hookean solid in plane strain. A short, known pressure pulse taps the top edge of a gel block
(E = 1 MPa, ν = 0.3) on a smooth rigid table. The table is a roller support: the bottom edge can slide but not lift off.

Every time step is a chain of simple kernels. Warp generates the adjoint of each kernel, and the reverse
pass runs them in the opposite order:

```
forward    E → stress → particles to grid → grid velocity → grid to particles → ... → marker motion → loss
reverse    dLoss/dE ← ............................................................. ← dLoss/d(marker motion)
```

Three choices make this work in practice:

- **No value is overwritten.** Arrays carry the step number, because the reverse pass needs every state.
- **Checkpoints.** Only one state per segment is kept. Each segment is computed again just before it is reversed.
- **Displacement form.** Particles store u and F − I instead of x and F. FP32 gradients then agree with
  FP64 to 2 × 10⁻⁶, and a GTX 1650 Ti computes them four times faster.

`Simulator.pullback` takes the derivative of any loss with respect to the observed motion, so the loss, the
parameterisation and the optimiser (L-BFGS-B) are ordinary NumPy and SciPy code.

## Where the data come from

No experiment was done. Simulations take its place, in two ways. Data from a finer grid contain the grid error that
a real measurement would reveal. Data from the fitted grid itself isolate one other error.

| Study | Data from | Fitted on | Noise in the data |
|---|---|---|---|
| Starting guesses | 0.5 mm grid | 2 mm grid | none |
| Grid error, and E with ν | 0.5 mm grid | 4, 2 and 1 mm grids | none |
| Effect of noise | 2 mm grid | the same 2 mm grid | 2 to 50 µm, 40 repeats each |
| Wrong pressure | 2 mm grid | the same 2 mm grid | none |
| Hidden inclusion | 0.5 mm grid | 1 mm grid | 5 µm, one sample per tap |

## Are the gradients right?

![Gradient against finite differences and against an exact solution](figures/gradient.png)

Finite differences only show that the reverse pass matches the code. The bar on the right vibrates along its axis with
strains of 3 × 10⁻⁵ and ν = 0. Linear elasticity gives this motion in closed form, so the bar also shows that the
sensitivity itself is physically correct and converges with the grid. It does not test the law at large strain.

## One unknown: Young's modulus

![False valley, starting guesses and error sources](figures/modulus.png)

**The starting guess matters.** If the trial stiffness is far off, late waves line up with the wrong
oscillation and the misfit has a false valley. Fitting all 6 ms at once fails for five of nine starting guesses between
0.1 and 4 MPa. Fitting the first 1.6 ms, then everything, succeeds for all nine.

**The grid matters more than the noise.** On a coarse grid the best fit is a stiffness that is too high,
and more data do not remove that.

| Source of error in E | Size |
|---|---|
| Cells of 4, 2, 1 mm | +4.2 %, +2.2 %, +0.6 % |
| Noise of 5 µm, scatter over 40 repeats | 0.05 % (0.046 % predicted from the sensitivity) |
| Noise of 50 µm | 0.50 % (0.46 % predicted) |
| Pressure pulse assumed 5 % too large or too small | ±0.3 % |

The largest displacement is 370 µm. The load hardly matters because wave speed, and so
timing, carries most of the information about E, and the density is known.

**Two unknowns.** E and ν can be fitted together (1 mm cells: 1.006 MPa and 0.299). Their estimates are only weakly
correlated (−0.37), because pressure and shear waves both reach the dots.

## 231 unknowns: a hidden inclusion

![Truth, one tap and three taps](figures/hidden.png)

ln E is unknown at 21 × 11 points, with bilinear interpolation in between. Total variation keeps the map simple. It is
evaluated at the four nodes of every cell, because one point per cell would not see a checkerboard. Its strength is
lowered until the misfit reaches the level of noise plus known grid error. The true map is not used to choose it.

| | Truth | One tap | Three taps |
|---|---|---|---|
| Median E within 7 mm of the disc centre (MPa) | 3.0 | 2.47 | 2.57 |
| Median E outside (MPa) | 1.0 | 1.01 | 1.01 |
| Centre (mm) | 52.0, 22.0 | 51.9, 22.2 | 52.0, 22.0 |
| Distance to the true centre (mm) | 0 | 0.20 | 0.03 |
| Area stiffer than 2 MPa (mm²) | 197 | 134 | 141 |
| Error on a tap that was not used (µm) | 2.3 (grid error) | 3.0 | 2.4 |
| Gradient evaluations: uniform start, then map | | 19 + 74 | 20 + 75 |
| Simulations per gradient evaluation | | 1 | 3 |

These numbers belong to one noise sample per tap (seed 0, and seeds 0, 1, 2). A uniform block fitted to the same data
misses the unused tap by 18 µm. The method finds where the inclusion is and that it is much stiffer than the block. It
underestimates its size by 28 to 32 % and its stiffness by 14 to 18 %, because the penalty favours short outlines and
small jumps, and the parameter points are 4 mm apart.

A soft inclusion works too. With half the stiffness of the block, one tap gives 0.55 MPa inside (truth 0.5) and an area
of 208 mm² (truth 205).

## Cost

![Reverse pass against finite differences, and memory against time](figures/cost.png)

| 3,200 particles, ms per step | Simulation | Simulation and gradient |
|---|---|---|
| PyTorch, CPU, FP64 | 4.5 | 12.8 |
| Warp, CPU, FP64 | 0.30 | 1.14 |
| Warp, GPU, FP64 | 0.047 | 0.19 |
| Warp, GPU, FP32 | 0.025 | **0.049** |

Ryzen 5 4600H and GTX 1650 Ti (4 GB), median of five runs (three for PyTorch). Warp uses one CPU thread, PyTorch six.
Warp ran 600 steps. PyTorch ran 100, because its record of all 600 needs several GB. Both times are divided by the
number of steps.

The 231 derivatives (left) were computed for one tap with 3,200 particles and 600 steps, in FP64 on the GPU. The two
gradients agree to 2 × 10⁻⁷, because one-sided differences are less accurate than the central ones above. The memory
study (right) has 12,800 particles and 1,200 steps, in FP32. It counts the arrays that grow with the number of stored
steps, their gradients and the checkpoints. The CUDA context, Warp itself, the recorded graphs and arrays of fixed size
come on top.

With one or two unknowns finite differences are as cheap as the reverse pass. The gain
comes with many unknowns.

## Use

Python 3.11 or newer. Tested with Warp 1.20.1, on Windows 11 with Python 3.14 and on Linux (CPU only) with Python 3.11
and 3.14. The solver, the tests and the examples also run without a GPU, but the map study is then much slower.
`benchmarks/cost.py` needs a CUDA GPU and PyTorch.

```
pip install -e .[figures,baseline]
python -m unittest discover -s tests -t .
python examples/verify.py
python examples/modulus.py
python examples/inclusion.py
python examples/inclusion.py --taps 1
python examples/inclusion.py --taps 1 --factor 0.5
python benchmarks/cost.py
python figures/make_figures.py
python figures/make_animation.py
```

```python
import numpy as np
from diffmpm import Simulator, lame
from diffmpm.inverse import Loss, Test, fit, uniform
from diffmpm.scenes import tapped_block

problem = tapped_block()
sim = Simulator(problem)                                    # GPU if there is one
measured = sim.run(*lame(1e6, 0.3))                         # displacement of every dot in every frame
loss = Loss([Test(sim, measured, sigma=5e-6)], uniform(len(problem.x)))
result = fit(loss, start=np.log([0.7]), bounds=[(np.log(0.1), np.log(4))])
print(np.exp(result.x))                                     # Young's modulus in MPa
```

## Layout

```
src/diffmpm/    materials.py (constitutive law), mechanical.py (forward and reverse pass),
                inverse.py (losses, maps, fits), scenes.py
tests/          gradient, physics and inversion tests
examples/       the three studies above
benchmarks/     cost of a gradient
baselines/      the same time step in PyTorch, as an independent check
results/        raw data behind every figure and table
```

## Scope

- Two dimensions, plane strain, elastic. No plasticity, damage or contact.
- The block cannot lift off the table, although the base is pulled upwards at times (up to 20 kPa of tension).
  A real block would have to be held down, or the model would need one-sided contact.
- Load, density and (for the map) Poisson's ratio are known.
- The hidden disc has a uniform stiffness, which total variation favours. Gradual changes would be recovered less sharply.
- The map study uses one noise sample per tap. Its results have no error bars.

## Origins and license

Differentiable MPM is established, see [ChainQueen](https://arxiv.org/abs/1810.01054) and
[DiffTaichi](https://arxiv.org/abs/1910.00935). This project adds a small, verified implementation on Warp and a study
of what limits the inversion. The transfers follow Hu et al., *A Moving Least Squares Material Point Method
with Displacement Discontinuity and Two-Way Rigid Body Coupling*, ACM Transactions on Graphics 37(4), 2018, and
the [`mpm128`](https://github.com/taichi-dev/taichi/blob/v1.7.4/python/taichi/examples/simulation/mpm128.py) example of
Taichi (Apache-2.0).

[`baselines/torch_mpm.py`](baselines/torch_mpm.py) adapts Taichi's `mpm128` example
([Apache-2.0](baselines/LICENSE-Taichi.txt)) and an earlier MPM implementation
([BSD 3-Clause](baselines/LICENSE-BSD-3-Clause.txt)) to PyTorch.

Licensed under [Apache-2.0](LICENSE).
