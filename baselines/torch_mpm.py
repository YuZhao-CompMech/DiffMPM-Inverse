# PyTorch adaptation of Taichi 1.7.4 mpm128 and an earlier MPM implementation.
# See LICENSE-Taichi.txt and LICENSE-BSD-3-Clause.txt.
"""The same time step in PyTorch. An independent check of values and gradients, and a speed baseline."""
import torch


def run(problem, lam, mu, steps=None):
    """Marker displacements (frames, markers, 2) for particle-wise lam and mu. FP64 on the CPU."""
    p, dx, dt = problem, problem.dx, problem.dt
    X, v = torch.as_tensor(p.x), torch.as_tensor(p.v)
    volume, force = torch.as_tensor(p.volume), torch.as_tensor(p.force)
    index, weight = torch.as_tensor(p.markers), torch.as_tensor(p.weights)
    mass, eye = p.rho * volume, torch.eye(2, dtype=X.dtype)
    offset = torch.cartesian_prod(torch.arange(3), torch.arange(3))
    nx, ny = p.nodes
    image = 2 * p.wall - torch.arange(ny)
    has_image = (image >= 0) & (image < ny)
    flip = torch.tensor([1.0, -1.0, 1.0], dtype=X.dtype)
    u, C, H = torch.zeros_like(X), torch.zeros(len(X), 2, 2, dtype=X.dtype), torch.zeros(len(X), 2, 2, dtype=X.dtype)
    seen = []
    for k in range(steps or p.steps):
        q = (X + u) / dx
        base = torch.floor(q - 0.5).long()
        f = q - base
        w1 = torch.stack((0.5 * (1.5 - f)**2, 0.75 - (f - 1)**2, 0.5 * (f - 0.5)**2), 1)
        w = w1[:, offset[:, 0], 0] * w1[:, offset[:, 1], 1]
        off = offset - f[:, None]
        node = (base[:, None] + offset) @ torch.tensor([ny, 1])
        change = H[:, 0, 0] + H[:, 1, 1] + H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] * H[:, 1, 0]
        tau = mu[:, None, None] * (H + H.mT + H @ H.mT) + (lam * torch.log1p(change))[:, None, None] * eye
        A = mass[:, None, None] * C - (4 * dt / dx**2 * volume)[:, None, None] * tau
        momentum = mass[:, None] * v + dt * float(p.pulse[k]) * force
        part = w[..., None] * (momentum[:, None] + dx * off @ A.mT)
        part = torch.cat((part, (w * mass[:, None])[..., None]), 2)
        grid = X.new_zeros(nx * ny, 3).index_add(0, node.flatten(), part.reshape(-1, 3))
        if p.wall >= 0:
            g = grid.view(nx, ny, 3)
            grid = (g + torch.where(has_image[:, None], g[:, image.clamp(0, ny - 1)] * flip, 0.0)).view(-1, 3)
        m = grid[:, 2:]
        vel = grid[:, :2] / torch.where(m > 0, m, 1.0)
        local = w[..., None] * vel[node]
        v = local.sum(1)
        C = 4 / dx * local.mT @ off
        u = u + dt * v
        H = H + dt * (C + C @ H)
        if (k + 1) % p.stride == 0:
            seen.append((weight[..., None] * u[index]).sum(1))
    return torch.stack(seen)
