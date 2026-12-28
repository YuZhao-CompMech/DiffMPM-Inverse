# Quadratic B-spline MLS-MPM with APIC transfers, after Hu et al. (2018) and the
# Taichi mpm128 example (Apache-2.0). Rewritten for Warp with a reverse pass.
"""Differentiable explicit MPM for elastic solids in plane strain.

The solver maps Lame parameters, one pair per particle, to marker displacements:

    observed = sim.run(lam, mu)             # shape (frames, markers, 2), in metres
    dlam, dmu = sim.pullback(seed)          # seed = dLoss / d observed, same shape

`pullback` is the exact reverse derivative of the discrete time steps. It needs the state of every
step. Storing all of them is fastest. With `segment` smaller than `steps` only one state per segment is
kept, and each segment is computed again just before it is reversed (gradient checkpointing).

The constitutive law is in `materials.py`.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import warp as wp

from .materials import elastic, numbers


@dataclass
class Problem:
    """Known data of a test: geometry, density, loads and observed points."""
    x: np.ndarray                   # particle positions, all at least two cells inside the grid
    volume: np.ndarray              # per unit thickness
    rho: float
    dx: float
    dt: float
    steps: int
    stride: int                     # steps between two observed frames
    nodes: tuple                    # grid size
    markers: np.ndarray             # (markers, 4) particle indices
    weights: np.ndarray             # (markers, 4) interpolation weights
    v: np.ndarray = None            # initial velocity
    force: np.ndarray = None        # (n, 2) spatial shape of the load, in N per unit thickness
    pulse: np.ndarray = None        # (steps,) amplitude of the load in time
    wall: int = -1                  # grid row of a smooth rigid table below the body, or -1
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.x)
        self.v = np.zeros((n, 2)) if self.v is None else self.v
        self.force = np.zeros((n, 2)) if self.force is None else self.force
        self.pulse = np.zeros(self.steps) if self.pulse is None else self.pulse
        if self.steps % self.stride:
            raise ValueError("steps must be a multiple of stride")
        cell = self.x / self.dx
        if (cell < 1).any() or (cell > np.array(self.nodes) - 2).any():
            raise ValueError("Particle outside the safe part of the grid")
        if self.wall >= 0 and not (2 <= self.wall and (cell[:, 1] > self.wall).all()):
            raise ValueError("The body must lie above the wall, and the wall two rows inside the grid")

    @property
    def frames(self):
        return self.steps // self.stride

    @property
    def times(self):
        return self.dt * self.stride * np.arange(1, self.frames + 1)


@lru_cache(maxsize=None)
def kernels(precision):
    n, law = numbers(precision), elastic(precision)
    real, vec2, vec3, mat22, volume_change = n.real, n.vec2, n.vec3, n.mat22, n.volume_change
    stress, strain = law.stress, law.update

    @wp.func
    def spline(f: real):
        a, b, c = real(1.5) - f, f - real(1.0), f - real(0.5)
        return vec3(real(0.5) * a * a, real(0.75) - b * b, real(0.5) * c * c)

    @wp.func
    def base(pos: vec2):
        return wp.vec2i(wp.int32(wp.floor(pos[0] - real(0.5))), wp.int32(wp.floor(pos[1] - real(0.5))))

    # Arrays carry the step number k as first index. No value is overwritten while the tape needs it.

    @wp.kernel(module="unique")
    def p2g(k: wp.int32, X: wp.array(dtype=vec2), volume: wp.array(dtype=real), rho: real,
            force: wp.array(dtype=vec2), pulse: wp.array(dtype=real), start: wp.array(dtype=wp.int32),
            lam: wp.array(dtype=real), mu: wp.array(dtype=real), dt: real, dx: real,
            u: wp.array2d(dtype=vec2), v: wp.array2d(dtype=vec2), C: wp.array2d(dtype=mat22),
            H: wp.array2d(dtype=mat22), grid: wp.array3d(dtype=vec3), bad: wp.array(dtype=wp.int32)):
        """Stress from the strain, then mass and momentum to the grid."""
        p = wp.tid()
        pos = (X[p] + u[k, p]) / dx
        n = base(pos)                           # huge if the particle is far away, so n + 3 could overflow
        if not (volume_change(H[k, p]) > real(-0.99)) or n[0] < 0 or n[1] < 0 or n[0] > grid.shape[1] - 3 or n[1] > grid.shape[2] - 3:
            bad[0] = 1                          # all writers store the same value, so no atomic is needed
            return
        m = rho * volume[p]
        A = m * C[k, p] - (real(4.0) * dt / (dx * dx) * volume[p]) * stress(lam[p], mu[p], H[k, p])
        q = m * v[k, p] + (dt * pulse[start[0] + k]) * force[p]
        f = pos - vec2(real(n[0]), real(n[1]))
        wx, wy = spline(f[0]), spline(f[1])
        for a in range(3):
            for b in range(3):
                w = wx[a] * wy[b]
                node = q + A * (dx * vec2(real(a) - f[0], real(b) - f[1]))
                wp.atomic_add(grid, k, n[0] + a, n[1] + b, vec3(w * node[0], w * node[1], w * m))

    @wp.kernel(module="unique")
    def update(k: wp.int32, wall: wp.int32, grid: wp.array3d(dtype=vec3), vel: wp.array3d(dtype=vec2)):
        """Momentum to velocity. A smooth table acts like a mirror image of the body below it."""
        i, j = wp.tid()
        g = grid[k, i, j]
        if wall >= 0:
            image = 2 * wall - j
            if image >= 0 and image < grid.shape[2]:
                h = grid[k, i, image]
                g = vec3(g[0] + h[0], g[1] - h[1], g[2] + h[2])
        if g[2] > real(0.0):
            vel[k, i, j] = vec2(g[0] / g[2], g[1] / g[2])

    @wp.kernel(module="unique")
    def g2p(k: wp.int32, X: wp.array(dtype=vec2), dt: real, dx: real, vel: wp.array3d(dtype=vec2),
            u: wp.array2d(dtype=vec2), v: wp.array2d(dtype=vec2), C: wp.array2d(dtype=mat22), H: wp.array2d(dtype=mat22)):
        """Velocity and its gradient back to the particles, then move and strain them."""
        p = wp.tid()
        pos = (X[p] + u[k, p]) / dx
        n = base(pos)
        if n[0] < 0 or n[1] < 0 or n[0] > vel.shape[1] - 3 or n[1] > vel.shape[2] - 3:
            return
        f = pos - vec2(real(n[0]), real(n[1]))
        wx, wy = spline(f[0]), spline(f[1])
        new = vec2()
        L = mat22()
        for a in range(3):
            for b in range(3):
                part = (wx[a] * wy[b]) * vel[k, n[0] + a, n[1] + b]
                new = new + part
                L = L + wp.outer(part, vec2(real(a) - f[0], real(b) - f[1]))
        L = (real(4.0) / dx) * L
        v[k + 1, p] = new
        C[k + 1, p] = L
        u[k + 1, p] = u[k, p] + dt * new
        H[k + 1, p] = strain(H[k, p], L, dt)

    @wp.kernel(module="unique")
    def observe(k: wp.int32, frame: wp.int32, stride: wp.int32, start: wp.array(dtype=wp.int32),
                index: wp.array2d(dtype=wp.int32), weight: wp.array2d(dtype=real),
                u: wp.array2d(dtype=vec2), seen: wp.array2d(dtype=vec2)):
        i = wp.tid()
        s = vec2()
        for c in range(4):
            s = s + weight[i, c] * u[k, index[i, c]]
        seen[start[0] / stride + frame, i] = s

    @wp.kernel(module="unique")
    def check(k: wp.int32, X: wp.array(dtype=vec2), dx: real, nx: wp.int32, ny: wp.int32, u: wp.array2d(dtype=vec2),
              v: wp.array2d(dtype=vec2), C: wp.array2d(dtype=mat22), H: wp.array2d(dtype=mat22), bad: wp.array(dtype=wp.int32)):
        """p2g tests the state before every step. This tests the state after the last one, by the same limits."""
        p = wp.tid()
        q = (X[p] + u[k, p]) / dx - vec2(real(0.5), real(0.5))
        inside = q[0] >= real(0.0) and q[1] >= real(0.0) and q[0] < real(nx - 2) and q[1] < real(ny - 2)
        finite = wp.isfinite(v[k, p]) and wp.isfinite(C[k, p]) and wp.isfinite(H[k, p])
        if not (inside and finite and volume_change(H[k, p]) > real(-0.99)):        # also true for NaN
            bad[0] = 1

    return SimpleNamespace(real=real, vec2=vec2, vec3=vec3, mat22=mat22, p2g=p2g, update=update, g2p=g2p, observe=observe, check=check)


class Simulator:
    """One problem on one device. `segment` steps are held in memory at a time, by default all.

    `gradient=False` saves half the memory when only `run` is needed.
    """

    def __init__(self, problem, device=None, precision="fp64", segment=None, gradient=True):
        self.p, self.k = problem, kernels(precision)
        self.device = wp.get_device(device)
        p, k = problem, self.k
        self.segment = K = int(segment or p.steps)
        if K % p.stride or p.steps % K:
            raise ValueError("segment must be a multiple of stride and divide steps")
        self.segments = p.steps // K
        self.np = np.float64 if precision == "fp64" else np.float32
        n = len(p.x)
        with wp.ScopedDevice(self.device):
            def known(a, dtype):
                return wp.array(np.ascontiguousarray(a), dtype=dtype)
            self.X, self.volume = known(p.x.astype(self.np), k.vec2), known(p.volume.astype(self.np), k.real)
            self.force, self.pulse = known(p.force.astype(self.np), k.vec2), known(p.pulse.astype(self.np), k.real)
            self.index, self.weight = known(p.markers.astype(np.int32), wp.int32), known(p.weights.astype(self.np), k.real)
            self.v0 = known(p.v.astype(self.np), k.vec2)
            self.start, self.bad = wp.zeros(1, dtype=wp.int32), wp.zeros(1, dtype=wp.int32)
            self.lam, self.mu = (wp.zeros(n, dtype=k.real, requires_grad=gradient) for _ in range(2))
            self.state = [wp.zeros((K + 1, n), dtype=t, requires_grad=gradient) for t in (k.vec2, k.vec2, k.mat22, k.mat22)]
            self.grid = wp.zeros((K, *p.nodes), dtype=k.vec3, requires_grad=gradient)
            self.vel = wp.zeros((K, *p.nodes), dtype=k.vec2, requires_grad=gradient)
            self.seen = wp.zeros((p.frames, len(p.markers)), dtype=k.vec2, requires_grad=gradient)
            self.saved = [wp.zeros((self.segments, n), dtype=a.dtype) for a in self.state]
        self.tape = wp.Tape() if gradient else None
        if gradient:
            with self.tape:
                self._launch()
        self._graphs = {}
        self._ready = False

    def _launch(self):
        p, k, r = self.p, self.k, self.k.real
        u, v, C, H = self.state
        n, dt, dx = len(p.x), r(p.dt), r(p.dx)
        for s in range(self.segment):
            wp.launch(k.p2g, n, device=self.device, outputs=[self.grid, self.bad],
                      inputs=[s, self.X, self.volume, r(p.rho), self.force, self.pulse, self.start, self.lam, self.mu,
                              dt, dx, u, v, C, H])
            wp.launch(k.update, p.nodes, device=self.device, inputs=[s, p.wall, self.grid], outputs=[self.vel])
            wp.launch(k.g2p, n, device=self.device, inputs=[s, self.X, dt, dx, self.vel, u, v, C, H])
            if (s + 1) % p.stride == 0:
                wp.launch(k.observe, len(p.markers), device=self.device, outputs=[self.seen],
                          inputs=[s + 1, s // p.stride, p.stride, self.start, self.index, self.weight, u])

    def _forward(self):
        self.grid.zero_()
        self.vel.zero_()
        self._launch()

    def _replay(self, name, action):
        """Record the launches once on a GPU and send them as one command afterwards."""
        if not self.device.is_cuda:
            return action()
        if name not in self._graphs:
            for kernel in (self.k.p2g, self.k.update, self.k.g2p, self.k.observe):
                wp.load_module(kernel.module, device=self.device)
            with wp.ScopedCapture(device=self.device) as capture:
                action()
            self._graphs[name] = capture.graph
        wp.capture_launch(self._graphs[name])

    def _enter(self, s):
        """Load the saved state at the start of segment s."""
        self.start.fill_(s * self.segment)
        for a, b in zip(self.state, self.saved):
            wp.copy(a[0], b[s])

    def run(self, lam, mu):
        n = len(self.p.x)
        for a, value in ((self.lam, lam), (self.mu, mu)):
            a.assign(np.broadcast_to(np.asarray(value, dtype=self.np), (n,)).copy())
        self.bad.zero_()
        for a in self.saved:
            a[0].zero_()
        wp.copy(self.saved[1][0], self.v0)
        for s in range(self.segments):
            self._enter(s)
            self._replay("forward", self._forward)
            if s + 1 < self.segments:
                for a, b in zip(self.state, self.saved):
                    wp.copy(b[s + 1], a[self.segment])
        wp.launch(self.k.check, n, device=self.device, outputs=[self.bad],          # not on the tape
                  inputs=[self.segment, self.X, self.k.real(self.p.dx), *self.p.nodes, *self.state])
        seen = self.seen.numpy().astype(np.float64)
        if self.bad.numpy()[0] or not np.isfinite(seen).all():
            self._ready = False
            raise ArithmeticError("The simulation failed: a particle left the grid, collapsed, turned inside out or is not finite")
        self._ready = True
        return seen

    def pullback(self, seed):
        """Gradient of a loss with respect to lam and mu of every particle, given dLoss / d observed."""
        if not (self._ready and self.tape):
            raise RuntimeError("Call run first, on a simulator with gradient=True")
        self._ready = False
        seed = np.asarray(seed, dtype=self.np)
        if seed.shape != (self.p.frames, len(self.p.markers), 2):
            raise ValueError("The seed must have the shape of the observations")
        for a in (self.lam, self.mu, *self.state, self.grid, self.vel):
            a.grad.zero_()
        self.seen.grad.assign(seed)
        for s in reversed(range(self.segments)):
            if s + 1 < self.segments:           # the last segment is still in memory
                self._enter(s)
                self._replay("forward", self._forward)
                for a in self.state:            # hand the adjoint state over to the earlier segment
                    first = wp.clone(a.grad[0])
                    a.grad.zero_()
                    wp.copy(a.grad[self.segment], first)
                self.grid.grad.zero_()
                self.vel.grad.zero_()
            self._replay("backward", self.tape.backward)
        self.dv0 = self.state[1].grad[0].numpy().astype(np.float64)
        return self.lam.grad.numpy().astype(np.float64), self.mu.grad.numpy().astype(np.float64)

    def snapshot(self, step):
        """Displacement and H = F - I after `step` steps. Only inside the last segment."""
        k = int(step) - (self.p.steps - self.segment)
        if not self._ready or not 0 <= k <= self.segment:
            raise ValueError("This step is not in memory")
        return self.state[0][k].numpy().astype(np.float64), self.state[3][k].numpy().astype(np.float64)

    @property
    def bytes(self):
        """Size of the arrays that grow with the number of stored steps, their gradients and the checkpoints.

        Not included: the CUDA context, Warp, the recorded graphs and the arrays of fixed size.
        """
        size = sum(a.capacity * (2 if self.tape else 1) for a in (*self.state, self.grid, self.vel))
        return size + sum(a.capacity for a in self.saved)
