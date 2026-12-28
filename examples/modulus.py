"""Young's modulus from a tap test: starting guess, grid error, noise, load error, and the joint fit of E and nu.

    python examples/modulus.py

Starting guesses and grid error use noise-free data from the 0.5 mm grid. The noise and load studies take their data
from the fitted 2 mm grid itself, so that the error in question is the only one.
"""
import numpy as np

from common import DEVICE, LIMITS, NOISE, measure, save
from diffmpm import Simulator, lame
from diffmpm.inverse import Loss, Test, fit, fit_in_stages, jacobian, uniform, uniform_pair
from diffmpm.scenes import tapped_block

TRUTH = 1e6
STAGES = (8, 30)                            # frames: the first 1.6 ms, then all 6 ms
measured = measure(lambda X: np.full(len(X), TRUTH))
problem = tapped_block()
n = len(problem.x)
sim = Simulator(problem, DEVICE)
tests, material = [Test(sim, measured, NOISE)], uniform(n)

factors = np.geomspace(0.1, 4, 80)
landscape = {k: [Loss(tests, material, frames=k).data([np.log(f)]) for f in factors] for k in STAGES}

starts = []
for start in (0.1, 0.2, 0.4, 0.7, 1.5, 2.0, 2.5, 3.0, 4.0):
    direct = fit(Loss(tests, material), np.log([start]), [LIMITS])
    staged = fit_in_stages(tests, material, np.log([start]), [LIMITS], STAGES)
    path = [[float(np.exp(theta[0])) for theta, _, _ in r.history] for r in (direct, *staged)]
    starts.append(dict(start=start, direct=np.exp(direct.x[0]), staged=np.exp(staged[-1].x[0]),
                       direct_path=path[0], staged_path=path[1] + path[2], switch=len(path[1])))
    print(f"start {start:3.1f} MPa   direct {starts[-1]['direct']:.3f}   staged {starts[-1]['staged']:.3f} MPa")

grid = []
for dx in (0.004, 0.002, 0.001):
    p = tapped_block(dx)
    t = [Test(Simulator(p, DEVICE, "fp32", segment=p.steps // 5 if dx < 0.002 else None), measured, NOISE)]
    one = fit(Loss(t, uniform(len(p.x))), np.log([0.7]), [LIMITS])
    two = fit(Loss(t, uniform_pair(len(p.x))), np.array([np.log(0.7), 0.2]), [LIMITS, (0.0, 0.4)])
    grid.append(dict(dx_mm=1e3 * dx, young=np.exp(one.x[0]), misfit_um=1e6 * NOISE * np.sqrt(2 * one.fun),
                     pair_young=np.exp(two.x[0]), pair_poisson=two.x[1]))
    print(f"grid {1e3 * dx:.0f} mm: E {grid[-1]['young']:.4f} MPa, misfit {grid[-1]['misfit_um']:.1f} um, "
          f"with nu free E {grid[-1]['pair_young']:.4f}, nu {grid[-1]['pair_poisson']:.4f}")

# Noise alone: the data come from the same grid, so the only error left is the random one.
clean = sim.run(*lame(TRUTH, 0.3))
slope = jacobian([Test(sim, clean, 1.0)], material, np.zeros(1))[:, 0]
noise, quick = [], Simulator(problem, DEVICE, "fp32")
for sigma in (2e-6, 5e-6, 10e-6, 20e-6, 50e-6):
    found = []
    for seed in range(40):
        noisy = clean + np.random.default_rng(seed).normal(0, sigma, clean.shape)
        found.append(np.exp(fit(Loss([Test(quick, noisy, sigma)], material), np.log([0.9]), [LIMITS]).x[0]))
    noise.append(dict(sigma_um=1e6 * sigma, found=found, scatter=np.std(found, ddof=1), predicted=sigma / np.linalg.norm(slope)))
    print(f"noise {1e6 * sigma:4.0f} um   scatter {100 * noise[-1]['scatter']:.3f} %   predicted {100 * noise[-1]['predicted']:.3f} %")

# The load is assumed known. Effect of an amplitude that is 5 % too high or too low.
load = []
for factor in (0.95, 1.05):
    wrong = Simulator(tapped_block(pressure=factor * 30e3), DEVICE, "fp32")
    r = fit(Loss([Test(wrong, clean, NOISE)], material), np.log([0.9]), [LIMITS])
    load.append(dict(factor=factor, young=np.exp(r.x[0]), misfit_um=1e6 * NOISE * np.sqrt(2 * r.fun)))
    print(f"assumed load x {factor}: E {load[-1]['young']:.4f} MPa, misfit {load[-1]['misfit_um']:.1f} um")

# E and nu together: the covariance (J^T J)^-1 says how well the data separate them.
pairs, theta = [], np.array([0.0, 0.3])
taps = [Simulator(tapped_block(centre=c), DEVICE) for c in (0.016, 0.040, 0.064)]
for name, sims, frames in (("one tap, first 1.6 ms", taps[1:2], 8), ("one tap, 6 ms", taps[1:2], 30), ("three taps, 6 ms", taps, 30)):
    blocks = [jacobian([Test(s, np.zeros_like(clean), NOISE)], uniform_pair(n), theta).reshape(*clean.shape, 2)[:frames]
              for s in sims]
    J = np.concatenate([b.reshape(-1, 2) for b in blocks])
    cov = np.linalg.inv(J.T @ J)
    pairs.append(dict(name=name, young_pct=100 * np.sqrt(cov[0, 0]), poisson=np.sqrt(cov[1, 1]),
                      correlation=cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]), covariance=cov))
    print(f"{name}: E +- {pairs[-1]['young_pct']:.3f} %, nu +- {pairs[-1]['poisson']:.5f}, correlation {pairs[-1]['correlation']:.2f}")
save("modulus", factors=factors, landscape=landscape, starts=starts, grid=grid, noise=noise, load=load, pairs=pairs)
