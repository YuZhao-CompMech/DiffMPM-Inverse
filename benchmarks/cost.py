"""Cost of a gradient: reverse pass against finite differences, memory against time, Warp against PyTorch.

    python benchmarks/cost.py       # close other programs that use the GPU first
"""
from pathlib import Path
import sys
import time

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("examples", "baselines")]
from common import NOISE, save
from diffmpm import Simulator, lame
from diffmpm.inverse import Loss, Map, Test
from diffmpm.scenes import HEIGHT, WIDTH, inclusion, tapped_block


def clock(f, repeats=5):
    """Median time after one warm-up call."""
    f()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def both(sim, lam, mu):
    seed = sim.run(lam, mu)
    return clock(lambda: sim.run(lam, mu)), clock(lambda: (sim.run(lam, mu), sim.pullback(seed)))


p = tapped_block()
X = p.info["X"]
lam, mu = lame(inclusion(X), 0.3)
speed = []
for name, device, precision in (("Warp, GPU, FP32", "cuda:0", "fp32"), ("Warp, GPU, FP64", "cuda:0", "fp64"), ("Warp, 1 CPU thread, FP64", "cpu", "fp64")):
    run, gradient = both(Simulator(p, device, precision), lam, mu)
    speed.append(dict(name=name, run_ms=1e3 * run / p.steps, gradient_ms=1e3 * gradient / p.steps))
    print(speed[-1], flush=True)

import torch
from torch_mpm import run as torch_run
short = tapped_block(duration=1e-3)                 # 100 steps: the tape of all 600 needs several GB
for threads in (1, 6):
    torch.set_num_threads(threads)

    def forward():
        with torch.no_grad():
            torch_run(short, torch.tensor(lam), torch.tensor(mu))

    def reverse():
        a, b = (torch.tensor(q, requires_grad=True) for q in (lam, mu))
        torch_run(short, a, b).square().sum().backward()
    speed.append(dict(name=f"PyTorch, {threads} CPU thread{'s' * (threads > 1)}, FP64", run_ms=1e3 * clock(forward, 3) / short.steps,
                      gradient_ms=1e3 * clock(reverse, 3) / short.steps))
    print(speed[-1], flush=True)

# All 231 derivatives of the stiffness map, both ways.
sim = Simulator(p, "cuda:0")
tests = [Test(sim, sim.run(lam, mu), NOISE)]
m = Map(X, WIDTH, HEIGHT, (21, 11))
loss, theta = Loss(tests, m), np.random.default_rng(0).normal(0, 0.1, m.size)
loss(theta)
start = time.perf_counter()
_, exact = loss(theta)
reverse_s = time.perf_counter() - start
start = time.perf_counter()
here = loss.data(theta)
difference = np.array([(loss.data(theta + 1e-6 * e) - here) / 1e-6 for e in np.eye(m.size)])
difference_s = time.perf_counter() - start
unknowns = dict(count=m.size, reverse_s=reverse_s, difference_s=difference_s,
                gap=np.linalg.norm(difference - exact) / np.linalg.norm(exact))
print(unknowns, flush=True)

big = tapped_block(0.001)
memory = []
for parts in (1, 2, 5, 15, 30):
    s = Simulator(big, "cuda:0", "fp32", segment=big.steps // parts)
    run, gradient = both(s, *lame(inclusion(big.info["X"]), 0.3))
    memory.append(dict(segments=parts, megabytes=s.bytes / 1e6, run_s=run, gradient_s=gradient))
    print(memory[-1], flush=True)
    del s
save("cost", particles=len(X), steps=p.steps, speed=speed, unknowns=unknowns, big=dict(particles=len(big.x), steps=big.steps), memory=memory)
