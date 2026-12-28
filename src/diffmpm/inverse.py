"""Losses, parameterisations and fits on top of the simulator."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .materials import lame


def to_young(dlam, dmu, young, poisson):
    """Chain rule from Lame parameters: dLoss/dE per particle and dLoss/dnu (one value for the body)."""
    a, b = 1 + poisson, 1 - 2 * poisson
    d_young = dlam * poisson / (a * b) + dmu / (2 * a)
    d_poisson = np.sum(young * (dlam * (1 + 2 * poisson**2) / (a * b)**2 - dmu / (2 * a * a)))
    return d_young, d_poisson


@dataclass
class Test:
    """One tap: its simulator, the measured marker displacements and their noise level, in metres."""
    sim: object
    observed: np.ndarray
    sigma: float


class Loss:
    """Half the mean squared residual in units of the noise, averaged over the tests.

    `material(theta)` returns Young's modulus per particle, Poisson's ratio, and a function that
    turns (dLoss/dE, dLoss/dnu) into dLoss/dtheta. `penalty(theta)` returns a value and a gradient.
    `frames` limits the loss to the first frames of every test. A perfect model leaves a data loss of 0.5.
    """

    def __init__(self, tests, material, penalty=None, frames=None):
        self.tests, self.material, self.penalty, self.frames = tests, material, penalty, frames
        self.runs = self.pullbacks = 0

    def residuals(self, theta):
        young, poisson, _ = self.material(theta)
        lam, mu = lame(young, poisson)
        self.runs += len(self.tests)
        return [self._residual(t, lam, mu) for t in self.tests]

    def _residual(self, test, lam, mu):
        return ((test.sim.run(lam, mu) - test.observed) / test.sigma)[:self.frames]

    def data(self, theta):
        return sum(0.5 * np.mean(r**2) for r in self.residuals(theta)) / len(self.tests)

    def __call__(self, theta):
        theta = np.asarray(theta, float)
        young, poisson, back = self.material(theta)
        lam, mu = lame(young, poisson)
        value, d_young, d_poisson = 0.0, 0.0, 0.0
        for t in self.tests:
            r = self._residual(t, lam, mu)
            value += 0.5 * np.mean(r**2) / len(self.tests)
            seed = np.zeros_like(t.observed)            # later frames, if any, do not count
            seed[:len(r)] = r / (t.sigma * r.size * len(self.tests))
            dlam, dmu = t.sim.pullback(seed)
            a, b = to_young(dlam, dmu, young, poisson)
            d_young, d_poisson = d_young + a, d_poisson + b
        self.runs += len(self.tests)
        self.pullbacks += len(self.tests)
        self.last_data = value
        gradient = back(d_young, d_poisson)
        if self.penalty:
            extra, slope = self.penalty(theta)
            value, gradient = value + extra, gradient + slope
        return value, gradient


def uniform(n, poisson=0.3, scale=1e6):
    """theta = [ln(E / scale)] for a homogeneous body with known Poisson ratio."""
    def material(theta):
        young = np.full(n, scale * np.exp(theta[0]))
        return young, poisson, lambda dy, dp: np.array([np.sum(young * dy)])
    return material


def uniform_pair(n, scale=1e6):
    """theta = [ln(E / scale), nu]."""
    def material(theta):
        young = np.full(n, scale * np.exp(theta[0]))
        return young, float(theta[1]), lambda dy, dp: np.array([np.sum(young * dy), dp])
    return material


class Map:
    """ln(E / scale) on a coarse node grid over the block, bilinear in between."""

    def __init__(self, X, width, height, shape, poisson=0.3, scale=1e6):
        self.shape, self.poisson, self.scale = shape, poisson, scale
        self.h = np.array([width / (shape[0] - 1), height / (shape[1] - 1)])
        s = X / self.h
        corner = np.clip(np.floor(s).astype(int), 0, np.array(shape) - 2)
        f = s - corner
        self.index = np.stack([(corner[:, 0] + a) * shape[1] + corner[:, 1] + b for a in (0, 1) for b in (0, 1)], axis=1)
        self.weight = np.stack([(f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1])
                                for a in (0, 1) for b in (0, 1)], axis=1)

    @property
    def size(self):
        return self.shape[0] * self.shape[1]

    def __call__(self, theta):
        young = self.scale * np.exp(np.sum(self.weight * theta[self.index], axis=1))

        def back(dy, dp):
            return np.bincount(self.index.ravel(), (self.weight * (young * dy)[:, None]).ravel(), minlength=self.size)
        return young, self.poisson, back

    def smoothness(self, strength, corner=0.05):
        """Total variation of ln E, the integral of |grad ln E|, rounded near zero so that it can be differentiated.

        It prefers flat regions with sharp edges, which suits an inclusion in a uniform body. The gradient of the
        bilinear map is taken at the four nodes of every cell. At the centre it would be zero for a checkerboard.
        """
        nx, ny = self.shape
        eps = corner / self.h.max()
        share = strength * self.h.prod() / 4

        def penalty(theta):
            m = theta.reshape(self.shape)
            gx, gy = np.diff(m, axis=0) / self.h[0], np.diff(m, axis=1) / self.h[1]
            value, dgx, dgy = 0.0, np.zeros_like(gx), np.zeros_like(gy)
            for a in (0, 1):
                for b in (0, 1):                        # node (a, b) of all cells: the two edges that meet there
                    ex, ey = np.s_[:, b:b + ny - 1], np.s_[a:a + nx - 1]
                    size = np.sqrt(gx[ex]**2 + gy[ey]**2 + eps**2)
                    value += share * np.sum(size - eps)
                    dgx[ex] += share * gx[ex] / size
                    dgy[ey] += share * gy[ey] / size
            g = np.zeros_like(m)
            g[1:] += dgx / self.h[0]
            g[:-1] -= dgx / self.h[0]
            g[:, 1:] += dgy / self.h[1]
            g[:, :-1] -= dgy / self.h[1]
            return value, g.ravel()
        return penalty


def fit(loss, start, bounds, iterations=50, tolerance=1e-9, first_step=0.2):
    """L-BFGS-B. Returns the scipy result with the history of every evaluation.

    The loss is scaled so that the first trial moves theta by `first_step`. Without this the optimiser
    may jump straight to a bound, because a wave misfit is steep far from the solution.
    """
    history, scale = [], None

    def wrapped(theta):
        nonlocal scale
        value, gradient = loss(theta)
        history.append((theta.copy(), value, loss.last_data))
        if scale is None:
            scale = first_step / max(np.linalg.norm(gradient), 1e-300)
        return scale * value, scale * gradient
    result = minimize(wrapped, start, jac=True, method="L-BFGS-B", bounds=bounds,
                      options=dict(maxiter=iterations, ftol=tolerance, gtol=1e-9, maxcor=20))
    result.history, result.fun, result.jac = history, result.fun / scale, result.jac / scale
    del result.hess_inv                                 # belongs to the scaled loss
    return result


def fit_in_stages(tests, material, start, bounds, stages, **options):
    """Fit the first frames, then restart from there with more frames.

    Early frames hold less than one oscillation, so a wrong stiffness cannot match the wrong wave.
    """
    results = []
    for frames in stages:
        results.append(fit(Loss(tests, material, frames=frames), start, bounds, **options))
        start = results[-1].x
    return results


def jacobian(tests, material, theta, step=1e-3):
    """Sensitivity of all scaled observations by central differences.

    With two or three parameters this is cheaper than one reverse pass per observation.
    """
    loss = Loss(tests, material)
    columns = []
    for i in range(len(theta)):
        h = np.zeros(len(theta))
        h[i] = step
        plus, minus = loss.residuals(theta + h), loss.residuals(theta - h)
        columns.append(np.concatenate([((a - b) / (2 * step)).ravel() for a, b in zip(plus, minus)]))
    return np.stack(columns, axis=1)
