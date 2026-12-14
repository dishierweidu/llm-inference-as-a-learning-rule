"""Figure 3: best-loss curves of all thirteen methods over the whole analysis window.

Each curve is the mean over the six starts of one target of B_Q / L_1, the lowest adaptation loss among the
first Q evaluated networks relative to the loss of the initial network, for Q = 1 .. W + 1. The two LLM
conditions are drawn in colour, the eleven numerical methods as thin grey lines (Adam and L-BFGS, which also
use gradients, dashed). A dot marks every endpoint and the name of each method stands at the height of
its endpoint. The vertical scale is logarithmic and separate for each target.

Usage: python make_figure_complete_searches.py <supplement dir> <output pdf>
"""
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
from common import ARMS, NAME, Q, TASKS, W   # noqa: E402

LEFT, PW, GUTTER, YTICK, PH, BOTTOM = 0.46, 1.08, 0.75, 0.25, 1.72, 0.42
fig = fs.figure(BOTTOM + PH + 0.27)
ticks = fs.count_ticks(W, target=3, offset=1)
for k, t in enumerate(TASKS):
    ax = fs.axes(fig, LEFT + k * (PW + GUTTER + YTICK), BOTTOM, PW, PH)
    curves = fs.mean_best_curves(t, W)
    fs.curve_panel(ax, curves, GUTTER)
    ax.set_xlim(1 - 0.02 * W, Q); ax.set_xticks(ticks); ax.set_xticklabels([f"{v:,}" for v in ticks])
    fs.label(ax, x="evaluations $Q$", y="mean best loss  $B_Q\\,/\\,L_1$" if k == 0 else None, pad=3 if k == 0 else 2)
    fs.head(ax, t, fs.TARGET_KIND[t])
    print(t, "  ".join(f"{NAME[m]} {curves[m][-1]:.4f}" for m in curves))

fs.save(fig, OUT)
print(f"evaluations 1 to {Q:,}; x ticks {ticks}")
