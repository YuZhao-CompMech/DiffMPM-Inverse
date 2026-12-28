"""Animate the tap test and the search for the inclusion. Needs results/inclusion_3taps.npz.

    python figures/make_animation.py
"""
import sys

import numpy as np

import make_figures as mf
from make_figures import BLUE, INK, OUT, ROOT, SOFT, plt
sys.path.insert(0, str(ROOT / "examples"))
from common import DEVICE
from diffmpm import Simulator, lame
from diffmpm.inverse import Map
from diffmpm.scenes import HEIGHT, WIDTH, inclusion, tapped_block
from matplotlib.animation import FuncAnimation, PillowWriter

FRAMES, SCALE = 60, 20
p = tapped_block(0.001)
X = p.info["X"]
sim = Simulator(p, DEVICE, "fp32", gradient=False)
sim.run(*lame(inclusion(X), 0.3))
steps = np.linspace(0, p.steps, FRAMES).astype(int)
moves, sums = zip(*[(u, np.trace(H, axis1=1, axis2=2)) for u, H in map(sim.snapshot, steps)])

data = np.load(ROOT / "results" / "inclusion_3taps.npz")
history = [m for part in mf.load("inclusion_3taps")["path"] for m in part["history"]]
stiffness, visited = Map(X, WIDTH, HEIGHT, (21, 11)), data["visited"]
best = np.minimum.accumulate(history)
keep = [int(np.flatnonzero(history[:i + 1] == best[i])[0]) for i in range(len(history))]      # best map so far
shown = np.concatenate([np.linspace(0, len(keep) - 1, FRAMES - 12).astype(int), np.full(12, len(keep) - 1)])

fig = plt.figure(figsize=(9.2, 3.1), dpi=100)
axes = [fig.add_axes([0.045, 0.15, 0.40, 0.70]), fig.add_axes([0.525, 0.15, 0.385, 0.70])]
ax = axes[0]
limit = 0.6 * np.abs(sums).max()
colours = mf.LinearSegmentedColormap.from_list("volume", [BLUE, "#f0f0f0", mf.ORANGE])
dots = ax.scatter(*(1e3 * X).T, c=sums[0], s=3.0, marker="s", linewidths=0, cmap=colours, vmin=-limit, vmax=limit)
line, = ax.plot(*(1e3 * p.info["markers"]).T, "o", ms=3.5, color=INK, mec="white", mew=0.5)
clock = fig.text(0.425, 0.03, "", ha="right", color=SOFT)
ax.set(xlim=(-5, 85), ylim=(-2, 46), aspect="equal", anchor="S", yticks=[0, 20, 40], xticks=[0, 20, 40, 60])
ax.set_title(f"A tap sends waves through the block (motion × {SCALE})", fontsize=10)
ax.grid(False)
ax.spines[:].set_visible(False)
image = mf.picture(axes[1], data, data["truth"], (), "")
axes[1].set(xlabel="", xticks=[0, 20, 40], ylim=(-2, 46), anchor="S")
axes[1].set_title("Stiffness recovered from the edge dots (dashed: truth)", fontsize=10)
label = fig.text(0.91, 0.03, "", ha="right", color=SOFT)
bar = fig.colorbar(image, cax=fig.add_axes([0.93, 0.22, 0.012, 0.52]), label="E (MPa)", ticks=[1, 2, 3])
bar.outline.set_visible(False)
nx = p.info["nx"]


def update(k):
    x = 1e3 * (X + SCALE * moves[k])
    dots.set_offsets(x)
    dots.set_array(sums[k])
    marks = 1e3 * (p.info["markers"] + SCALE * (p.weights[..., None] * moves[k][p.markers]).sum(axis=1))
    line.set_data(*marks.T)
    clock.set_text(f"{1e3 * steps[k] * p.dt:.1f} ms")
    i = keep[shown[k]]
    image.set_data(stiffness(visited[i])[0].reshape(nx, -1).T / 1e6)
    label.set_text(f"gradient {shown[k] + 1}, misfit {history[i]:.1f} µm")
    return dots, line, clock, image, label


FuncAnimation(fig, update, FRAMES).save(OUT / "inclusion.gif", writer=PillowWriter(fps=12), dpi=110)
