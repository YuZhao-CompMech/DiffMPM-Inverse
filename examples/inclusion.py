"""Find a hidden stiff inclusion from dots on the edges: 231 unknowns, one gradient per tap.

    python examples/inclusion.py            # three taps
    python examples/inclusion.py --taps 1   # one tap in the middle
    python examples/inclusion.py --factor 0.5   # a soft inclusion instead
"""
import argparse
from functools import partial
import time

import numpy as np

from common import DEVICE, LIMITS, NOISE, ROOT, measure, save
from diffmpm import Simulator, lame
from diffmpm.inverse import Loss, Map, Test, fit, fit_in_stages, uniform
from diffmpm.scenes import HEIGHT, WIDTH, inclusion, tapped_block

MODEL_ERROR = 2.0e-6        # misfit of the 1 mm grid on a uniform block of known stiffness (examples/modulus.py)
parser = argparse.ArgumentParser()
parser.add_argument("--taps", type=int, choices=(1, 3), default=3)
parser.add_argument("--factor", type=float, default=3.0, help="stiffness of the inclusion relative to the block")
args = parser.parse_args()
hidden = partial(inclusion, factor=args.factor)
centres = {1: (0.040,), 3: (0.016, 0.040, 0.064)}[args.taps]

tests = []
for i, c in enumerate(centres):
    p = tapped_block(0.001, centre=c)
    tests.append(Test(Simulator(p, DEVICE, "fp32", segment=p.steps // 5), measure(hidden, c, NOISE, seed=i), NOISE))
X = p.info["X"]
truth = hidden(X)
micro = 1e6 * NOISE


def misfit(loss_value):
    return micro * np.sqrt(2 * loss_value)


stages = fit_in_stages(tests, uniform(len(X)), np.log([0.5]), [LIMITS], (8, 30))
flat, flat_evaluations = stages[-1], sum(len(r.history) for r in stages)
print(f"best uniform block: {np.exp(flat.x[0]):.3f} MPa, misfit {misfit(flat.fun):.2f} um, {flat_evaluations} gradients")

# Start smooth and relax until the misfit is explained by noise and grid error (discrepancy principle).
# The true map is never used to choose the strength.
target = 1.1e6 * np.hypot(NOISE, MODEL_ERROR)
stiffness = Map(X, WIDTH, HEIGHT, (21, 11))
theta, path, visited = np.full(stiffness.size, flat.x[0]), [], []
begin = time.perf_counter()
for strength in (100, 30, 10, 3, 1):
    loss = Loss(tests, stiffness, stiffness.smoothness(strength))
    result = fit(loss, theta, [LIMITS] * stiffness.size, iterations=60, tolerance=1e-6)
    theta = result.x
    visited += [t for t, _, _ in result.history]
    path.append(dict(strength=strength, misfit_um=misfit(loss.data(theta)), evaluations=len(result.history),
                     history=[misfit(d) for _, _, d in result.history]))
    print(f"strength {strength:4d}: misfit {path[-1]['misfit_um']:.2f} um (target {target:.2f}), {len(result.history)} gradients")
    if path[-1]["misfit_um"] < target:
        break
seconds = time.perf_counter() - begin



def beyond(young):
    """Particles past the midpoint between block and inclusion."""
    return (young - 0.5e6 * (1 + args.factor)) * (args.factor - 1) > 0


found = stiffness(theta)[0]
inside = np.hypot(X[:, 0] - 0.052, X[:, 1] - 0.022) < 0.007
outside = np.hypot(X[:, 0] - 0.052, X[:, 1] - 0.022) > 0.012
score = dict(inside=np.median(found[inside]), outside=np.median(found[outside]),
             outside_worst=np.abs(found[outside] / 1e6 - 1).max(), rms_log=np.sqrt(np.mean(np.log(found / truth)**2)),
             area_mm2=1e6 * np.mean(beyond(found)) * WIDTH * HEIGHT, area_true_mm2=1e6 * np.mean(beyond(truth)) * WIDTH * HEIGHT,
             seconds=seconds, uniform_misfit_um=misfit(flat.fun), uniform=np.exp(flat.x[0]),
             uniform_evaluations=flat_evaluations, map_evaluations=len(visited))
if beyond(found).any():
    score["centre_mm"] = 1e3 * X[beyond(found)].mean(axis=0)
    score["centre_error_mm"] = np.linalg.norm(score["centre_mm"] - [52, 22])

# A tap that was not used for the fit.
p = tapped_block(0.001, centre=0.028)
check = Simulator(p, DEVICE, "fp32", segment=p.stride, gradient=False)
unseen = measure(hidden, 0.028)
for name, young in (("uniform", np.full(len(X), 1e6 * np.exp(flat.x[0]))), ("map", found), ("truth", truth)):
    score[f"unseen_tap_{name}_um"] = 1e6 * np.sqrt(np.mean((check.run(*lame(young, 0.3)) - unseen)**2))
print("\n".join(f"{k:24s} {np.round(v, 3)}" for k, v in score.items()))
name = f"inclusion_{args.taps}tap" + "s" * (args.taps > 1) + f"_x{args.factor:g}" * (args.factor != 3)
save(name, score=score, path=path, target_um=target, centres=centres)
np.savez_compressed(ROOT / "results" / f"{name}.npz", X=X, truth=truth, found=found, theta=theta, visited=np.array(visited),
                    observed=np.stack([t.observed for t in tests]), markers=p.info["markers"])
