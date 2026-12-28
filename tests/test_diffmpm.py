"""Run with: python -m unittest -v"""
from pathlib import Path
import sys
import unittest

import numpy as np
import warp as wp

from diffmpm import Problem, Simulator, lame
from diffmpm.inverse import Loss, Map, Test, fit, fit_in_stages, to_young, uniform, uniform_pair
from diffmpm.scenes import HEIGHT, WIDTH, inclusion, interpolate, lattice, ringing_bar, ringing_bar_exact, tapped_block

ROOT = Path(__file__).resolve().parents[1]
wp.config.kernel_cache_dir = str(ROOT / ".cache" / "warp")
wp.config.log_level = wp.LOG_WARNING
DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
SHORT = dict(dx=0.004, duration=2.4e-3)         # 120 steps, 800 particles


def slope(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


class Forward(unittest.TestCase):
    def test_guards(self):
        p = tapped_block(**SHORT)
        with self.assertRaises(ValueError):
            Simulator(p, "cpu", segment=7)
        with self.assertRaises(ValueError):
            Problem(p.x - 1.0, p.volume, p.rho, p.dx, p.dt, p.steps, p.stride, p.nodes, p.markers, p.weights)
        with self.assertRaises(RuntimeError):
            Simulator(p, "cpu").pullback(np.zeros((p.frames, len(p.markers), 2)))

    def test_failure_is_reported(self):
        p = tapped_block(pressure=3e7, **SHORT)
        for device in DEVICES:
            with self.subTest(device=device), self.assertRaises(ArithmeticError):
                Simulator(p, device).run(*lame(1e5, 0.3))

    def test_failure_in_the_last_steps_is_reported(self):
        """The observations stay finite in all these cases, and no later step would notice."""
        def shoved(shape, step):
            p = tapped_block(dx=0.004, duration=4e-4)                   # 20 steps
            p.pulse[:] = np.arange(p.steps) == p.steps + step
            p.force[:] = 0.0
            p.force[:, 0] = shape(p.info["X"][:, 0]) * p.rho * p.volume / p.dt**2      # moves by shape(x) in one step
            return p
        hidden = tapped_block(dx=0.004).info["X"]
        hidden = np.argmin(np.hypot(hidden[:, 0] - 0.040, hidden[:, 1]))             # under the middle of the block
        cases = dict(inside_out=lambda x: -2 * (x - 0.040), off_the_grid=lambda x: 0.1 + 0 * x, far=lambda x: 1e12 + 0 * x,
                     not_a_number=lambda x: np.where(np.arange(len(x)) == hidden, np.nan, 0.0),
                     infinite=lambda x: np.where(np.arange(len(x)) == hidden, np.inf, 0.0))
        for device in DEVICES:
            for precision in ("fp64", "fp32"):
                for segment in (None, 10):
                    for step in (-1, -2):
                        for name, shape in cases.items():
                            with self.subTest(name, device=device, precision=precision, segment=segment, step=step):
                                with self.assertRaises(ArithmeticError):
                                    Simulator(shoved(shape, step), device, precision, segment).run(*lame(1e6, 0.3))
                    p = shoved(lambda x: 0.005 + 0 * x, -1)                          # a shove that stays on the grid is fine
                    sim = Simulator(p, device, precision, segment)
                    sim.run(*lame(1e6, 0.3))
                    np.testing.assert_allclose(sim.snapshot(p.steps)[0], [[0.005, 0.0]] * len(p.x), atol=1e-7)

    def test_markers_read_linear_fields_exactly(self):
        X, nx, ny = lattice(WIDTH, HEIGHT, 0.002)
        points = np.array([[0.0, 0.0], [0.0301, 0.0117], [WIDTH, HEIGHT]])      # two of them outside the particles
        index, weight = interpolate(points, nx, ny, 0.001)
        np.testing.assert_allclose((weight[..., None] * X[index]).sum(axis=1), points, atol=1e-15)

    def test_free_flight_is_exact(self):
        p = ringing_bar(8)
        p.v[:] = [0.3, -0.2]
        for device in DEVICES:
            with self.subTest(device=device):
                seen = Simulator(p, device).run(*lame(1e6, 0.3))
                np.testing.assert_allclose(seen, p.times[:, None, None] * np.array([0.3, -0.2]) * np.ones((1, 4, 1)), atol=1e-14)

    def test_table_is_a_mirror(self):
        """A block on the table moves like the upper half of a free block tapped from both sides."""
        half = tapped_block(**SHORT)
        dx, n = half.dx, len(half.x)
        axis = half.wall * dx
        lower = half.x * [1, -1] + [0, 2 * axis]
        lift = np.array([0, 12 * dx])
        both = Problem(np.concatenate([half.x, lower]) + lift, np.tile(half.volume, 2), half.rho, dx, half.dt, half.steps,
                       half.stride, (half.nodes[0], half.nodes[1] + 14), half.markers, half.weights,
                       force=np.concatenate([half.force, half.force * [1, -1]]), pulse=half.pulse)
        a, b = (Simulator(p, "cpu").run(*lame(1e6, 0.3)) for p in (half, both))
        np.testing.assert_allclose(a, b, atol=1e-12 * abs(b).max())

    def test_ringing_bar_converges_at_second_order(self):
        errors = []
        for cells in (8, 16, 32):
            p = ringing_bar(cells)
            exact = ringing_bar_exact(p, 1e6)[0]
            errors.append(np.linalg.norm(Simulator(p, "cpu").run(*lame(1e6, 0.0))[..., 0] - exact) / np.linalg.norm(exact))
        self.assertLess(errors[1], errors[0] / 3.5)
        self.assertLess(errors[2], errors[1] / 3.5)
        self.assertLess(errors[2], 0.005)


class Gradient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = tapped_block(**SHORT)
        cls.X = cls.p.info["X"]
        cls.data = Simulator(cls.p, "cpu", gradient=False).run(*lame(inclusion(cls.X), 0.3))

    def test_modulus_and_poisson_ratio(self):
        for device in DEVICES:
            with self.subTest(device=device):
                loss = Loss([Test(Simulator(self.p, device), self.data, 5e-6)], uniform_pair(len(self.X)))
                theta = np.array([0.1, 0.27])
                g = loss(theta)[1]
                for i, e in enumerate(np.eye(2)):
                    self.assertLess(abs(slope(lambda s: loss.data(theta + s * e), 0.0, 1e-5) / g[i] - 1), 1e-7)

    def test_every_map_value(self):
        m = Map(self.X, WIDTH, HEIGHT, (5, 3))
        loss = Loss([Test(Simulator(self.p, DEVICES[-1]), self.data, 5e-6)], m, m.smoothness(2.0), frames=9)
        theta = np.random.default_rng(1).normal(0, 0.2, m.size)
        _, g = loss(theta)
        fd = [slope(lambda s: loss(theta + s * e)[0], 0.0, 1e-5) for e in np.eye(m.size)]
        np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-6 * abs(g).max())

    def test_against_exact_sensitivity(self):
        p = ringing_bar(32)
        exact, rate = ringing_bar_exact(p, 1e6)
        sim = Simulator(p, "cpu")
        seed = np.zeros_like(sim.run(*lame(1e6, 0.0)))
        seed[..., 0] = exact
        d_young, _ = to_young(*sim.pullback(seed), np.full(len(p.x), 1e6), 0.0)
        self.assertLess(abs(d_young.sum() / np.sum(exact * rate) - 1), 0.007)

    def test_initial_velocity(self):
        p = ringing_bar(8)
        sim = Simulator(p, "cpu")
        weights = np.random.default_rng(2).normal(size=(p.frames, 4, 2))
        kick, v = np.random.default_rng(3).normal(size=p.v.shape), p.v.copy()
        sim.run(*lame(1e6, 0.2))
        sim.pullback(weights)
        g = np.sum(sim.dv0 * kick)

        def objective(s):
            p.v = v + s * kick
            return np.sum(weights * Simulator(p, "cpu", gradient=False).run(*lame(1e6, 0.2)))
        self.assertLess(abs(slope(objective, 0.0, 1e-5) / g - 1), 1e-6)

    def test_checkpoints_and_precision_change_nothing(self):
        lam, mu = lame(inclusion(self.X), 0.3)
        for device in DEVICES:
            full = Simulator(self.p, device)
            seen = full.run(lam, mu)
            g = np.stack(full.pullback(self.data))
            for precision, segment, rtol in (("fp64", 40, 1e-13), ("fp64", 10, 1e-13), ("fp32", 40, 1e-4)):
                with self.subTest(device=device, precision=precision, segment=segment):
                    s = Simulator(self.p, device, precision, segment)
                    self.assertLess(s.bytes, full.bytes)
                    self.assertLess(np.linalg.norm(s.run(lam, mu) - seen), rtol * np.linalg.norm(seen))
                    self.assertLess(np.linalg.norm(np.stack(s.pullback(self.data)) - g), rtol * np.linalg.norm(g))

    def test_against_pytorch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        sys.path.insert(0, str(ROOT / "baselines"))
        from torch_mpm import run
        lam, mu = lame(inclusion(self.X), 0.3)
        a, b = (torch.tensor(q, requires_grad=True) for q in (lam, mu))
        other = run(self.p, a, b)
        other.backward(torch.tensor(self.data))
        sim = Simulator(self.p, "cpu")
        seen = sim.run(lam, mu)
        np.testing.assert_allclose(other.detach().numpy(), seen, atol=1e-13 * abs(seen).max())
        for q, g in zip((a, b), sim.pullback(self.data)):
            self.assertLess(np.linalg.norm(q.grad.numpy() - g), 1e-12 * np.linalg.norm(g))


class Smoothness(unittest.TestCase):
    """Total variation of the stiffness map."""
    @classmethod
    def setUpClass(cls):
        cls.m = Map(lattice(WIDTH, HEIGHT, 0.004)[0], WIDTH, HEIGHT, (21, 11))
        cls.penalty = staticmethod(cls.m.smoothness(100))
        cls.checkerboard = 0.5 * (-1.0) ** np.indices(cls.m.shape).sum(axis=0).ravel()

    def test_values(self):
        area, eps = WIDTH * HEIGHT, 0.05 / 0.004
        i, j = np.indices(self.m.shape).reshape(2, -1)
        for name, theta, slope_ in (("flat", 0.3 + 0.0 * i, 0.0), ("ramp", 0.1 * i - 0.2 * j, np.hypot(0.1, 0.2) / 0.004),
                                    ("checkerboard", self.checkerboard, np.hypot(1, 1) / 0.004)):
            with self.subTest(name):
                self.assertAlmostEqual(self.penalty(theta)[0], 100 * area * (np.hypot(slope_, eps) - eps), places=9)

    def test_gradient(self):
        rng = np.random.default_rng(4)
        for name, theta in (("random", rng.normal(0, 0.3, self.m.size)), ("checkerboard", self.checkerboard)):
            with self.subTest(name):
                g = self.penalty(theta)[1]
                self.assertGreater(abs(g).max(), 0.1)
                fd = [slope(lambda s: self.penalty(theta + s * e)[0], 0.0, 1e-5) for e in np.eye(self.m.size)]
                np.testing.assert_allclose(g, fd, atol=1e-7 * abs(g).max())


class Inversion(unittest.TestCase):
    def setUp(self):
        self.p = tapped_block(dx=0.004, duration=6e-3)
        self.n = len(self.p.x)
        self.sim = Simulator(self.p, DEVICES[-1])
        self.tests = [Test(self.sim, self.sim.run(*lame(1e6, 0.3)), 5e-6)]
        self.limits = (np.log(0.1), np.log(4))

    def test_recovers_both_constants_from_perfect_data(self):
        r = fit(Loss(self.tests, uniform_pair(self.n)), np.array([np.log(0.7), 0.2]), [self.limits, (0.0, 0.4)], tolerance=1e-15)
        np.testing.assert_allclose([np.exp(r.x[0]), r.x[1]], [1.0, 0.3], atol=1e-5)

    def test_fit_returns_the_loss_and_its_gradient(self):
        loss = Loss(self.tests, uniform_pair(self.n))
        r = fit(loss, np.array([np.log(0.7), 0.2]), [self.limits, (0.0, 0.4)], iterations=2)     # stopped early
        value, gradient = loss(r.x)
        self.assertGreater(np.linalg.norm(gradient), 1.0)
        np.testing.assert_allclose(r.fun, value, rtol=1e-9)
        np.testing.assert_allclose(r.jac, gradient, rtol=1e-9)

    def test_stages_escape_the_wrong_wave(self):
        for start in (0.15, 3.5):
            with self.subTest(start=start):
                direct = fit(Loss(self.tests, uniform(self.n)), np.log([start]), [self.limits])
                self.assertGreater(abs(direct.x[0]), 0.5)           # stuck far from the true value
                staged = fit_in_stages(self.tests, uniform(self.n), np.log([start]), [self.limits], (8, 30))
                self.assertLess(abs(staged[-1].x[0]), 1e-3)


if __name__ == "__main__":
    unittest.main()
