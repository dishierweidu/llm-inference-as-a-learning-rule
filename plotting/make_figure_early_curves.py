"""Figure 8 (Appendix C): early best-loss curves of all thirteen methods.

Same construction as the complete searches, restricted to the first EARLY evaluations after the initial
network: B_Q / L_1 is formed for each start and then averaged over the six starts of a target. Every
evaluation is counted, including probes that do not improve the best loss. The grey band covers the
2d + 1 evaluations (d = 25 weights) that BOBYQA spends on its initial interpolation set.

Usage: python make_figure_early_curves.py <supplement dir> <output pdf>
"""
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
from common import NAME, TASKS, W, traj   # noqa: E402

EARLY = min(100, W)                                          # evaluations after the initial network
D = traj(TASKS[0], 42, "bobyqa")[0].shape[1]                 # number of weights
INIT = 2 * D + 1                                             # size of BOBYQA's initial interpolation set

LEFT, PW, GUTTER, YTICK, PH, BOTTOM = 0.46, 1.08, 0.75, 0.25, 1.72, 0.42
fig = fs.figure(BOTTOM + PH + 0.27)
ticks = sorted({1, INIT, EARLY + 1} if INIT <= EARLY else {1, EARLY + 1})
for k, t in enumerate(TASKS):
    ax = fs.axes(fig, LEFT + k * (PW + GUTTER + YTICK), BOTTOM, PW, PH)
    curves = fs.mean_best_curves(t, EARLY)
    fs.curve_panel(ax, curves, GUTTER)
    if INIT <= EARLY:
        ax.axvspan(1, INIT, color=fs.RULE, alpha=0.45, lw=0, zorder=0)
        if k == 0:
            ax.text(INIT / 2 + 0.5, 0.035, "BOBYQA\ninitial set", transform=ax.get_xaxis_transform(), fontsize=fs.FS - 1, color=fs.INK3,
                    ha="center", va="bottom", linespacing=1.2)
    ax.set_xlim(1 - 0.02 * EARLY, EARLY + 1); ax.set_xticks(ticks)
    fs.label(ax, x="evaluations $Q$", y="mean best loss  $B_Q\\,/\\,L_1$" if k == 0 else None, pad=3 if k == 0 else 2)
    fs.head(ax, t, fs.TARGET_KIND[t])
    print(t, "  ".join(f"{NAME[m]} {curves[m][-1]:.4f}" for m in curves))

fs.save(fig, OUT)
print(f"evaluations 1 to {EARLY + 1}; BOBYQA initial set {INIT} evaluations")
