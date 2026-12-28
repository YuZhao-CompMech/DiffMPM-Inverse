"""Shared by the example scripts: device, noise level, reference data and result files."""
import json
from pathlib import Path
import platform

import numpy as np
import warp as wp

from diffmpm import Simulator, lame
from diffmpm.scenes import tapped_block

ROOT = Path(__file__).resolve().parents[1]
wp.config.kernel_cache_dir = str(ROOT / ".cache" / "warp")
wp.config.log_level = wp.LOG_WARNING
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"

NOISE = 5e-6                        # standard deviation of a measured displacement, 5 micrometres
FINE = 0.0005                       # cell size of the simulations that stand in for the experiment
LIMITS = (np.log(0.1), np.log(4))   # for ln(E / 1 MPa). The time step is stable up to 4 MPa


def measure(young, centre=0.040, noise=0.0, seed=0):
    """Synthetic measurement on a grid finer than any used for fitting. `young` maps X to E in Pa."""
    p = tapped_block(FINE, centre=centre)
    sim = Simulator(p, DEVICE, segment=2 * p.stride, gradient=False)
    seen = sim.run(*lame(young(p.info["X"]), 0.3))
    return seen + np.random.default_rng(seed).normal(0, noise, seen.shape) if noise else seen


def save(name, **data):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    data["machine"] = dict(device=wp.get_device(DEVICE).name, warp=wp.config.version, python=platform.python_version())
    (out / f"{name}.json").write_text(json.dumps(data, indent=1, default=lambda a: np.asarray(a).tolist()) + "\n",
                                      encoding="utf8")
