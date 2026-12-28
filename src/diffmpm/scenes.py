"""The two problems used in tests, examples and benchmarks. SI units, plane strain, unit thickness."""
import math

import numpy as np

from .mechanical import Problem

GEL = dict(young=1e6, poisson=0.3, rho=1000.0)      # a soft silicone gel
WIDTH, HEIGHT = 0.080, 0.040                        # of the block, in metres


def lattice(width, height, dx):
    """Four particles per cell. Column by column, so that particle (i, j) has index i * ny + j."""
    d = dx / 2
    nx, ny = round(width / d), round(height / d)
    if not (math.isclose(nx * d, width) and math.isclose(ny * d, height)):
        raise ValueError("The body must be a whole number of particle spacings")
    x, y = np.meshgrid((np.arange(nx) + 0.5) * d, (np.arange(ny) + 0.5) * d, indexing="ij")
    return np.column_stack([x.ravel(), y.ravel()]), nx, ny


def interpolate(points, nx, ny, d):
    """Bilinear weights that read a field at material points, whatever the particle spacing."""
    s = np.asarray(points, float) / d - 0.5
    corner = np.clip(np.floor(s).astype(int), 0, [nx - 2, ny - 2])
    f = s - corner
    index = np.stack([(corner[:, 0] + a) * ny + corner[:, 1] + b for a in (0, 1) for b in (0, 1)], axis=1)
    weight = np.stack([(f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1])
                       for a in (0, 1) for b in (0, 1)], axis=1)
    return index, weight


def edge_markers(spacing=0.004, depth=0.001):
    """Dots just inside the top edge and both sides, the only observed points."""
    top = np.arange(spacing / 2, WIDTH, spacing)
    side = np.arange(spacing / 2, HEIGHT - spacing / 2, spacing)
    return np.concatenate([np.column_stack([top, np.full(len(top), HEIGHT - depth)]),
                           np.column_stack([np.full(len(side), depth), side]),
                           np.column_stack([np.full(len(side), WIDTH - depth), side])])


def tapped_block(dx=0.002, centre=0.040, patch=0.016, pressure=30e3, rise=1e-3, duration=6e-3, dt=None, frame=2e-4,
                 rho=GEL["rho"]):
    """A gel block on a smooth rigid table, which it cannot leave. A short, known pressure pulse taps its top edge.

    The time step defaults to 5 ms per metre of cell size, which is stable up to about 4 MPa.

    The pressure acts on whole columns of particles. Total force and centre are exact if both ends of the patch,
    centre -+ patch / 2, are multiples of dx / 2, as in every study here. Otherwise they are rounded to columns:
    with dx = 2 mm, a 15.3 mm patch at 40.3 mm carries 450 instead of 459 N/m and is centred at 40.5 mm.
    """
    X, nx, ny = lattice(WIDTH, HEIGHT, dx)
    dt = 0.005 * dx if dt is None else dt
    stride, steps = round(frame / dt), round(duration / dt)
    if not (math.isclose(stride * dt, frame) and math.isclose(steps * dt, duration)):
        raise ValueError("The time step must divide the frame interval and the duration")
    pad, d = 4, dx / 2
    origin = np.array([pad * dx, pad * dx])
    # Two rows share the load so that it acts exactly on the surface, half a spacing above the first row.
    force = np.zeros_like(X)
    row = np.arange(len(X)) % ny
    under = np.abs(X[:, 0] - centre) < patch / 2
    force[under & (row == ny - 1), 1] = -1.5 * pressure * d
    force[under & (row == ny - 2), 1] = 0.5 * pressure * d
    t = np.arange(steps) * dt
    pulse = np.where(t < rise, np.sin(np.pi * t / rise)**2, 0.0)
    markers = edge_markers()
    index, weight = interpolate(markers, nx, ny, d)
    nodes = (round(WIDTH / dx) + 2 * pad + 1, round(HEIGHT / dx) + 2 * pad + 1)
    return Problem(X + origin, np.full(len(X), d * d), rho, dx, dt, steps, stride, nodes, index, weight,
                   force=force, pulse=pulse, wall=pad, info=dict(X=X, markers=markers, nx=nx, ny=ny, d=d))


def ringing_bar(cells=32, length=0.1, speed=1e-3, young=GEL["young"], rho=GEL["rho"], periods=0.6, frames=12, courant=0.2):
    """A free bar in its first axial mode, with strains of about 3e-5.

    For such small strains and zero Poisson ratio, linear elasticity gives the motion in closed form.
    """
    dx = length / cells
    X, nx, ny = lattice(length, 2 * dx, dx)
    v = np.zeros_like(X)
    v[:, 0] = speed * np.cos(np.pi * X[:, 0] / length)
    duration = periods * 2 * length / math.sqrt(young / rho)
    stride = math.ceil(duration / frames / (courant * dx / math.sqrt(young / rho)))
    steps = stride * frames
    points = np.column_stack([np.linspace(0.1, 0.4, 4) * length, np.full(4, dx)])
    index, weight = interpolate(points, nx, ny, dx / 2)
    pad = 4
    return Problem(X + pad * dx, np.full(len(X), dx * dx / 4), rho, dx, duration / steps, steps, stride,
                   (cells + 2 * pad + 1, 2 + 2 * pad + 1), index, weight, v=v,
                   info=dict(X=X, points=points, length=length, speed=speed, nx=nx, ny=ny, d=dx / 2))


def ringing_bar_exact(problem, young):
    """Axial marker displacement and its derivative with respect to Young's modulus.

    The standing wave of a linear elastic bar: small amplitude and zero Poisson ratio. It is not a solution of the
    Neo-Hookean law at finite strain.
    """
    i, t = problem.info, problem.times[:, None]
    shape = i["speed"] * np.cos(np.pi * i["points"][:, 0] / i["length"])
    w = np.pi / i["length"] * math.sqrt(young / problem.rho)
    return shape * np.sin(w * t) / w, shape * (t * np.cos(w * t) - np.sin(w * t) / w) / (2 * young)


def inclusion(X, young=GEL["young"], factor=3.0, centre=(0.052, 0.022), radius=0.008):
    """Young's modulus with a hidden stiff disc. The edge is blended over 1 mm."""
    r = np.hypot(X[:, 0] - centre[0], X[:, 1] - centre[1])
    return young * factor**(0.5 * (1 - np.tanh((r - radius) / 0.0005)))
