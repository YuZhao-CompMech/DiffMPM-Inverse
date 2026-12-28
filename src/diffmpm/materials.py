"""The constitutive law of the solid.

`elastic(precision)` returns two Warp functions:

    stress(lam, mu, H)      Kirchhoff stress from the strain measure H = F - I
    update(H, L, dt)        H after a step with velocity gradient L

The Lame parameters are arguments because every particle has its own pair and the inversion needs the derivative with
respect to each of them.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
from types import SimpleNamespace
from typing import Callable

import warp as wp


def lame(young, poisson):
    mu = young / (2 * (1 + poisson))
    return 2 * mu * poisson / (1 - 2 * poisson), mu


def wave_speed(young, poisson, rho):
    """Speed of pressure waves, the fastest signal in the solid."""
    lam, mu = lame(young, poisson)
    return math.sqrt((lam + 2 * mu) / rho)


@lru_cache(maxsize=None)
def numbers(precision):
    """Warp types and helper functions of one precision."""
    real = {"fp64": wp.float64, "fp32": wp.float32}[precision]
    mat22 = wp.types.matrix((2, 2), real)

    @wp.func
    def log1p(x: real):
        y = real(1.0) + x                       # Kahan's identity: accurate for tiny x
        d = y - real(1.0)
        if d == real(0.0):
            return x
        return x * wp.log(y) / d

    @wp.func
    def volume_change(H: mat22):
        """J - 1 = det(I + H) - 1, without the round-off of a subtraction from 1."""
        return H[0, 0] + H[1, 1] + H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]

    return SimpleNamespace(real=real, vec2=wp.types.vector(2, real), vec3=wp.types.vector(3, real), mat22=mat22,
                           log1p=log1p, volume_change=volume_change)


@dataclass(frozen=True)
class Law:
    stress: Callable
    update: Callable


@lru_cache(maxsize=None)
def elastic(precision):
    """Compressible Neo-Hookean solid in plane strain."""
    n = numbers(precision)
    real, mat22, log1p, volume_change = n.real, n.mat22, n.log1p, n.volume_change

    @wp.func
    def elastic_stress(lam: real, mu: real, H: mat22):
        """tau = mu (F F^T - I) + lam ln(J) I with F = I + H."""
        change = volume_change(H)               # J - 1
        return mu * (H + wp.transpose(H) + H * wp.transpose(H)) + lam * log1p(change) * wp.identity(2, dtype=real)

    @wp.func
    def elastic_update(H: mat22, L: mat22, dt: real):
        """F_new = (I + dt L) F, written for H = F - I."""
        return H + dt * (L + L * H)

    return Law(elastic_stress, elastic_update)
