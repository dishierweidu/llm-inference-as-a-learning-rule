"""Figure: how the fitted function develops (Appendix F).

One panel per target, for one trajectory chosen by a fixed rule: the Ledger trajectory whose final loss is the median
(third lowest) of the six initializations. Shown are the network at initialization, after 100 updates and at the end
of the window, the noiseless target, and the 512 adaptation examples.

Usage: python make_figure_fitted_functions.py <supplement dir> <output pdf>
"""
import numpy as np
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
from common import SEEDS, TASKS, W, adaptation_set, forward, target, traj   # noqa: E402

LEFT, GAP, PW, PH, BOTTOM = 0.42, 0.24, 1.84, 1.55, 0.42
fig = fs.figure(BOTTOM + PH + 0.28); x = np.linspace(-1, 1, 801)
for k, t in enumerate(TASKS):
    seed = sorted(SEEDS, key=lambda s: traj(t, s, "numerical")[1][W])[2]
    th, L = traj(t, seed, "numerical")
    ax = fs.axes(fig, LEFT + k * (PW + GAP), BOTTOM, PW, PH, grid=None)
    xs, ys = adaptation_set(t); ax.plot(xs, ys, ".", ms=1.4, color=fs.GREY_L, zorder=1)
    g = target(t, x); lo, hi = g.min(), g.max(); pad = 0.22 * (hi - lo)
    ax.plot(x, forward(th[0], x), color=fs.GREY, lw=0.8, zorder=2)
    ax.plot(x, forward(th[100], x), color=fs.VIOLET, lw=0.9, alpha=0.45, zorder=3)
    ax.plot(x, forward(th[W], x), color=fs.VIOLET, lw=1.5, zorder=4)
    ax.plot(x, g, color=fs.INK, lw=0.8, ls=(0, (3, 2)), zorder=5)
    ax.set_xlim(-1, 1); ax.set_ylim(lo - pad, hi + pad); ax.set_xticks([-1, 0, 1]); fs.label(ax, x="input $x$", y="output" if k == 0 else None)
    fs.head(ax, t, f"{fs.TARGET_KIND[t]}, seed {seed}")
    ax.text(0.97, 0.05, f"loss {L[0]:.2f} → {L[100]:.2f} → {L[W]:.3f}", transform=ax.transAxes, fontsize=fs.FS - 0.5, color=fs.INK2, ha="right", va="bottom")
    if k == 0:
        fs.swatch(ax, 0.30, 0.95, "target", fs.INK, ls=(0, (3, 2)), lw=0.8)
        fs.swatch(ax, 0.30, 0.87, "initial network", fs.GREY, lw=0.8)
        fs.swatch(ax, 0.30, 0.79, "after 100 updates", fs.VIOLET, lw=0.9, alpha=0.45)
        fs.swatch(ax, 0.30, 0.71, f"after {W:,} updates", fs.VIOLET, lw=1.5)
fs.save(fig, OUT)
