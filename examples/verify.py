"""Check the gradients against finite differences (the code) and an exact solution (the physics).

    python examples/verify.py
"""
import numpy as np

from common import DEVICE, NOISE, save
from diffmpm import Simulator, lame
from diffmpm.inverse import Loss, Map, Test, to_young, uniform_pair
from diffmpm.scenes import HEIGHT, WIDTH, inclusion, ringing_bar, ringing_bar_exact, tapped_block

problem = tapped_block()
X = problem.info["X"]
sim = Simulator(problem, DEVICE)
tests = [Test(sim, sim.run(*lame(inclusion(X), 0.3)), NOISE)]
steps = 10.0 ** np.arange(-1, -9.5, -0.5)


def sweep(loss, theta, direction):
    """Relative difference between the reverse pass and central differences along one direction."""
    exact = loss(theta)[1] @ direction
    return [abs((loss.data(theta + h * direction) - loss.data(theta - h * direction)) / (2 * h) / exact - 1) for h in steps]


pair, theta = Loss(tests, uniform_pair(len(X))), np.array([0.1, 0.27])
stiffness = Map(X, WIDTH, HEIGHT, (21, 11))
rng = np.random.default_rng(0)
random = rng.normal(size=stiffness.size)
curves = {"ln E": sweep(pair, theta, np.array([1.0, 0.0])), "Poisson ratio": sweep(pair, theta, np.array([0.0, 1.0])),
          "stiffness map": sweep(Loss(tests, stiffness), rng.normal(0, 0.2, stiffness.size), random / np.linalg.norm(random))}
for name, gaps in curves.items():
    print(f"{name:14s} smallest gap to finite differences {min(gaps):.1e}")

bar, young = [], 1e6
for cells in (8, 16, 32, 64):
    p = ringing_bar(cells)
    s = Simulator(p, "cpu")
    exact, slope = ringing_bar_exact(p, young)
    seen = s.run(*lame(young, 0.0))
    seed = np.zeros_like(seen)
    seed[..., 0] = exact                # derivative of sum(exact * u) with respect to E
    d_young, _ = to_young(*s.pullback(seed), np.full(len(p.x), young), 0.0)
    bar.append(dict(cells=cells, displacement=np.linalg.norm(seen[..., 0] - exact) / np.linalg.norm(exact),
                    gradient=abs(d_young.sum() / np.sum(exact * slope) - 1)))
    print(f"bar with {cells:2d} cells: displacement error {bar[-1]['displacement']:.1e}, gradient error {bar[-1]['gradient']:.1e}")

single = Simulator(problem, DEVICE, "fp32")
out = {}
for name, s in (("fp64", sim), ("fp32", single)):
    seen = s.run(*lame(inclusion(X), 0.3))
    out[name] = seen, np.stack(s.pullback(tests[0].observed))
gap = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(out["fp32"], out["fp64"])]
print(f"FP32 against FP64: displacement {gap[0]:.1e}, gradient {gap[1]:.1e}")
save("verify", steps=steps, curves=curves, bar=bar, fp32=dict(displacement=gap[0], gradient=gap[1]))
