"""Figure: integrated function error of the executed networks through the run.

One panel per target. For each history condition, the median over the six initializations of R(theta_Q) / R(theta_1)
at Q = 1 and after every 100 valid updates, with a band from the smallest to the largest of the six.
Data: data/function_risks.csv, selection "current".

Usage: python make_figure_risk_checkpoints.py <supplement dir> <output pdf>
"""
import numpy as np
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
from common import ARMS, ARM_NAME, Q, SEEDS, TASKS, W, rows   # noqa: E402

NODES = [1] + list(range(101, Q + 1, 100))
risk = {(r["task"], int(r["seed"]), r["method"], int(r["Q"])): float(r["function_risk"]) for r in rows("function_risks.csv") if r["selection"] == "current" and r["method"] in ARMS}
LEFT, GAP, PW, PH, BOTTOM = 0.56, 0.20, 1.80, 1.45, 0.42
fig = fs.figure(BOTTOM + PH + 0.27); lo = 1.0
curves = {}
for t in TASKS:
    for a in ARMS:
        m = np.array([[risk[(t, s, a, q)] / risk[(t, s, a, 1)] for q in NODES] for s in SEEDS]); curves[(t, a)] = m; lo = min(lo, m.min())
x = [q - 1 for q in NODES]; ticks = fs.count_ticks(W, target=3)
for k, t in enumerate(TASKS):
    ax = fs.axes(fig, LEFT + k * (PW + GAP), BOTTOM, PW, PH); fs.plain_log(ax, lo * 0.7, 1.4)
    for a in ARMS:
        m = curves[(t, a)]; c = fs.ARM_COLOR[a]
        ax.fill_between(x, m.min(0), m.max(0), color=c, alpha=0.13, lw=0)
        ax.plot(x, np.median(m, 0), color=c, lw=1.3, marker="o", ms=2.3, mec="white", mew=0.3, solid_capstyle="round", zorder=3)
    ax.set_xlim(-0.02 * W, W * 1.02); ax.set_xticks(ticks); ax.set_xticklabels([f"{v:,}" for v in ticks]); fs.label(ax, x="valid updates")
    if k:
        ax.tick_params(axis="y", labelleft=False)
    else:
        fs.label(ax, y="integrated error, relative to start", pad=3)
        for n, a in enumerate(ARMS):
            fs.swatch(ax, 0.06, 0.20 - 0.11 * n, ARM_NAME[a], fs.ARM_COLOR[a], lw=1.3, marker="o", dx=0.17)
    fs.head(ax, t, fs.TARGET_KIND[t])
fs.save(fig, OUT)
