"""Draw all README figures from the files in results/. No simulation is run here.

    python figures/make_figures.py [gradient modulus hidden cost]
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
STIFF = LinearSegmentedColormap.from_list("blue", ["#eaf3fe", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": "#bdbdbd", "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False, "savefig.dpi": 200,
})
DOT = dict(ms=7, mec="white")


def load(name):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf8"))


def gradient():
    d = load("verify")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    ax = axes[0]
    for (name, gaps), c, label in zip(d["curves"].items(), (BLUE, ORANGE, AQUA), ("Young's modulus", "Poisson's ratio", "Stiffness map, random direction")):
        ax.loglog(d["steps"], gaps, "o-", color=c, label=label, **DOT)
    ax.annotate("rounding error", (4e-9, 4e-11), ha="center", color=SOFT)
    ax.annotate("truncation error", (2e-2, 4e-11), ha="center", color=SOFT)
    ax.set(title="Reverse pass against central differences", xlabel="Finite-difference step", ylabel="Relative difference",
           ylim=(1e-12, 10))
    ax.legend(loc="upper center")
    ax = axes[1]
    n = [r["cells"] for r in d["bar"]]
    for key, c, label in (("gradient", BLUE, "Gradient with respect to E"), ("displacement", ORANGE, "Displacement")):
        ax.loglog(n, [r[key] for r in d["bar"]], "o-", color=c, label=label, **DOT)
    x = np.array([n[0], n[-1]], float)
    ax.plot(x, 0.028 * (x / x[0])**-2, color=SOFT, lw=1.5, ls=(0, (6, 4)))
    ax.annotate("second order", (15, 5e-3), color=SOFT, ha="right")
    ax.set(title="Bar at small strain against the exact solution", xlabel="Cells along the bar", ylabel="Relative error")
    ax.set_xticks(n, [str(k) for k in n])
    ax.minorticks_off()
    ax.legend(loc="upper right")
    fig.savefig(OUT / "gradient.png")


def modulus():
    d = load("modulus")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    ax = axes[0]
    for frames, c, label in (("30", ORANGE, "All 6 ms"), ("8", BLUE, "First 1.6 ms only")):
        ax.plot(d["factors"], d["landscape"][frames], color=c, label=label)
    ax.axvline(1, color=SOFT, lw=1, ls=(0, (6, 4)), zorder=1)
    ax.annotate("true value", (1, 0.55), xycoords=("data", "axes fraction"), xytext=(5, 0), textcoords="offset points", color=SOFT)
    ax.set(title="Late waves create a false valley", xlabel="Trial Young's modulus (MPa)", ylabel="Misfit (noise units squared)",
           xscale="log", ylim=(0, None))
    ax.legend(loc="upper right")
    ax = axes[1]
    x = [q["start"] for q in d["starts"]]
    ax.plot(x, [q["staged"] for q in d["starts"]], "o-", color=BLUE, label="First 1.6 ms, then all", ms=11, mec="white")
    ax.plot(x, [q["direct"] for q in d["starts"]], "o", color=ORANGE, label="All 6 ms at once", ms=6, mec="white")
    ax.annotate("stuck at the upper limit", (0.45, 4), ha="left", va="center", color=SOFT)
    ax.set(title="Where nine starting guesses end", xlabel="Starting guess (MPa)", ylabel="Fitted Young's modulus (MPa)",
           xscale="log", yscale="log", ylim=(0.4, 5))
    ax.legend(loc="lower right")
    ax = axes[2]
    size = [r["dx_mm"] for r in d["grid"]]
    ax.loglog(size, [100 * abs(r["young"] - 1) for r in d["grid"]], "o-", color=BLUE, **DOT)
    ax.annotate("Grid error", (size[1], 100 * abs(d["grid"][1]["young"] - 1)), xytext=(-8, 6), textcoords="offset points", ha="right")
    for r in d["noise"]:
        if r["sigma_um"] in (5, 50):
            ax.axhline(100 * r["scatter"], color=ORANGE, lw=1.5)
            ax.annotate(f"Scatter from {r['sigma_um']:.0f} µm noise", (4.2, 100 * r["scatter"]), xytext=(0, 4), textcoords="offset points", ha="right")
    ax.set(title="The grid matters more than the noise", xlabel="Cell size of the fitted model (mm)", ylabel="Error of Young's modulus (%)")
    ax.set_xticks([1, 2, 4], ["1", "2", "4"])
    ax.set_yticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    for a in axes[:2]:
        a.set_xticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
        a.minorticks_off()
    axes[1].set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    axes[1].minorticks_off()
    fig.savefig(OUT / "modulus.png")


def picture(ax, data, field, taps, title):
    X = 1e3 * data["X"]
    nx = len(np.unique(X[:, 0].round(6)))
    image = ax.imshow(field.reshape(nx, -1).T / 1e6, origin="lower", extent=(0, 80, 0, 40), cmap=STIFF, vmin=0.8, vmax=3.2, interpolation="nearest")
    ax.plot(*(1e3 * data["markers"]).T, "o", ms=3.5, color=INK, mec="white", mew=0.5, clip_on=False)
    for c in taps:
        ax.annotate("", (1e3 * c, 40.5), xytext=(1e3 * c, 46.5), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5), annotation_clip=False)
    angle = np.linspace(0, 2 * np.pi, 200)
    ax.plot(52 + 8 * np.cos(angle), 22 + 8 * np.sin(angle), color=ORANGE, lw=1.2, ls=(0, (4, 3)))
    ax.set(xlim=(0, 80), ylim=(0, 40), xticks=[0, 20, 40, 60, 80], yticks=[0, 20, 40], xlabel="mm")
    ax.set_title(title, pad=26)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    return image


def hidden():
    one, three = (np.load(RES / f"inclusion_{k}.npz") for k in ("1tap", "3taps"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.1), layout="constrained")
    picture(axes[0], three, three["truth"], (), "Hidden truth")
    picture(axes[1], one, one["found"], load("inclusion_1tap")["centres"], "Found from one tap")
    image = picture(axes[2], three, three["found"], load("inclusion_3taps")["centres"], "Found from three taps")
    fig.colorbar(image, ax=axes, label="Young's modulus (MPa)", ticks=[1, 2, 3], shrink=0.75).outline.set_visible(False)
    fig.savefig(OUT / "hidden.png")


def cost():
    d = load("cost")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained", width_ratios=(1.1, 1))
    ax, u = axes[0], d["unknowns"]
    gpu = next(r for r in d["speed"] if r["name"] == "Warp, GPU, FP64")
    n = np.array([1, 1000])
    forward = gpu["run_ms"] * d["steps"] / 1e3
    ax.loglog(n, (n + 1) * forward, color=ORANGE, label="Finite differences: one run per unknown")
    ax.loglog(n, [gpu["gradient_ms"] * d["steps"] / 1e3] * 2, color=BLUE, label="Reverse pass")
    ax.plot([u["count"]] * 2, [u["difference_s"], u["reverse_s"]], "o", color=INK, **DOT)
    ax.annotate(f"{u['difference_s']:.1f} s", (u["count"], u["difference_s"]), xytext=(-9, 4), textcoords="offset points", ha="right")
    ax.annotate(f"{u['reverse_s']:.2f} s", (u["count"], u["reverse_s"]), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.set(title=f"One gradient, measured at {u['count']} unknowns", xlabel="Number of unknowns", ylabel="Time (s)", ylim=(0.02, 200))
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.legend(loc="upper left")
    ax, m = axes[1], d["memory"]
    ax.loglog([r["megabytes"] for r in m], [1e3 * r["gradient_s"] for r in m], "o-", color=BLUE, **DOT)
    for r in m:
        if r["segments"] in (1, 5, 30):
            ax.annotate("every step stored" if r["segments"] == 1 else f"{r['segments']} parts",
                        (r["megabytes"], 1e3 * r["gradient_s"]), xytext=(0, -16 if r["segments"] == 1 else 10),
                        textcoords="offset points", ha="center")
    ax.set(title="Recomputing the steps in parts saves memory", xlabel="Arrays that grow with the steps (MB)", ylabel="Time for one gradient (ms)",
           ylim=(50, 500), xlim=(30, 5000))
    ax.set_xticks([100, 1000], ["100", "1000"])
    ax.set_yticks([50, 100, 200, 500], ["50", "100", "200", "500"])
    ax.minorticks_off()
    fig.savefig(OUT / "cost.png")


if __name__ == "__main__":
    for draw in (gradient, modulus, hidden, cost):
        if len(sys.argv) < 2 or draw.__name__ in sys.argv[1:]:
            draw()
