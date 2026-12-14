"""Figure 1: the weight-update loop, drawn around one executed update.

All numbers in the figure are recorded values of target C, seed 232, Ledger, reply 315
(evaluation 315). Evaluations 312-314 differ only in output weight v[5]: 0.725, 0.80, 0.78.
The step to 0.78 raised the loss; the next reply reverses direction to 0.90 and the loss
falls below its level before the rise. The curve under the ledger is the recorded loss of
this trajectory over the whole analysis window, with evaluations 309-319 enlarged. The small plot
shows adaptation examples and the network after the update. Layout units are inches at the
printed size (6.5 in wide).

Usage: python make_figure1.py <supplement/scripts dir> <output pdf>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

sys.path.insert(0, sys.argv[1])
from common import adaptation_set, forward, npz, traj   # noqa: E402

OUT = Path(sys.argv[2])
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})

# ---- roles: teal = what the LLM reads back, orange = what it writes, violet = the LLM, grey = local
TEAL, TEAL_D = "#0a9396", "#0a6f72"
ORANGE = "#d9632b"
VIOLET, VIOLET_D, VIOLET_L = "#6750b8", "#4b3a92", "#f3f0fb"
INK, INK2, INK3 = "#1b1d21", "#555b63", "#8b9199"
CELL, PANEL, RULE = "#e2e6ea", "#f3f4f6", "#c5cad2"

# ---- recorded update
TASK, SEED, ARM, REPLY_NO, J, UNIT = "C", 232, "numerical", 315, 21, 5      # flat index 21 is output weight v[5]
TH, L = traj(TASK, SEED, ARM)
REPLY = npz("trajectories_llm.npz")[f"{TASK}_seed{SEED}_{ARM}__reply"]
Q = int(np.flatnonzero(REPLY == REPLY_NO)[0])            # array index of the proposal (evaluation Q + 1)
HIST = [Q - 3, Q - 2, Q - 1]                              # evaluations 312, 313, 314
assert [round(float(TH[i, J]), 3) for i in HIST + [Q]] == [0.725, 0.800, 0.780, 0.900]
assert all(np.array_equal(np.delete(TH[i], J), np.delete(TH[Q], J)) for i in HIST)
assert L[Q - 1] > L[Q - 2] > L[Q]                         # a rise, then a fall below the level before the rise

W, YBOT, YTOP = 6.5, 0.20, 2.95
fig = plt.figure(figsize=(W, YTOP - YBOT)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(YBOT, YTOP); ax.axis("off")


def txt(x, y, s, size=6.5, color=INK2, ha="left", va="center", weight="normal", style="normal", **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style, **kw)


def strip(x0, yc, cw=0.037, ch=0.115, gap=0.005, ggap=0.032, mark=None, mark_color=TEAL, base=CELL, alpha=1.0):
    """25 cells grouped as w (8) | b (8) | v (8) | c (1). Returns cell centres and the right edge."""
    xs, x = [], x0
    for n in [8, 8, 8, 1]:
        for _ in range(n):
            i = len(xs)
            ax.add_patch(Rectangle((x, yc - ch / 2), cw, ch, facecolor=mark_color if i == mark else base, edgecolor="none", alpha=alpha, zorder=3))
            xs.append(x + cw / 2); x += cw + gap
        x += ggap - gap
    return xs, x - ggap


def arrow(points, color, lw=1.15, head=7.5, z=4):
    ax.add_patch(FancyArrowPatch(path=MPath(points), arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                 joinstyle="miter", capstyle="butt", zorder=z, shrinkA=0, shrinkB=0))


def box(x0, y0, w, h, r, **kw):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **kw))


def tri(x, y, up, color, s=0.034):
    pts = [(x - s, y - s * 0.8), (x + s, y - s * 0.8), (x, y + s * 0.9)] if up else [(x - s, y + s * 0.8), (x + s, y + s * 0.8), (x, y - s * 0.9)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none", zorder=4))


YHEAD = 2.84
# =============================================================== right: local evaluator panel
PX0, PX1, PY0, PY1 = 4.30, 6.45, 0.28, 2.70
box(PX0, PY0, PX1 - PX0, PY1 - PY0, 0.08, facecolor=PANEL, edgecolor="none", zorder=0)
txt(PX0 + 0.02, YHEAD, "LOCAL EVALUATOR", 6.6, INK2, weight="bold")
txt(PX0 + 1.045, YHEAD, "data and target stay here", 6.0, INK3)

# =============================================================== left: ledger
LX = 0.42                                                   # left edge of the weight strips
txt(0.06, YHEAD, "LEDGER", 6.6, TEAL_D, weight="bold")
txt(0.51, YHEAD, "every evaluated weight vector and its loss", 6.2, INK3)
ROWS = [2.14, 1.88, 1.62]
xs, strip_x1 = strip(LX, ROWS[0], mark=J)                   # first full row; also gives the geometry
for label, a, b in [("$w$", 0, 7), ("$b$", 8, 15), ("$v$", 16, 23), ("$c$", 24, 24)]:
    txt((xs[a] + xs[b]) / 2, 2.585, label, 6.2, INK3, ha="center")
BX, MKX, LXR = strip_x1 + 0.215, strip_x1 + 0.45, strip_x1 + 1.0     # value column, trend marker, right edge of the loss column
txt(BX, 2.585, f"$v_{UNIT}$", 6.4, INK2, ha="center"); txt(LXR, 2.585, "loss", 6.2, INK3, ha="right")
for y, al in [(2.455, 0.35), (2.385, 0.55), (2.315, 0.80)]:                      # older entries, fading out
    strip(LX, y, ch=0.036, alpha=al)
txt(LXR, 2.385, f"{HIST[0]} earlier entries", 5.8, INK3, ha="right", style="italic")
for n, (i, y) in enumerate(zip(HIST, ROWS)):
    if n:
        strip(LX, y, mark=J)
    txt(0.06, y, f"#{i + 1}", 6.2, INK3)
    txt(BX, y, f"{float(TH[i, J]):.3f}", 6.5, INK, ha="center")
    txt(LXR, y, f"{L[i]:.6f}", 6.5, INK, ha="right")
tri(MKX, ROWS[2], True, INK2)                               # the loss rose at the last recorded entry
YN = 1.31                                                   # the appended entry
box(0.03, YN - 0.105, LXR + 0.045 - 0.03, 0.21, 0.04, facecolor="white", edgecolor=TEAL, lw=0.8, linestyle=(0, (2.2, 1.6)), zorder=2)
strip(LX, YN, mark=J, mark_color=ORANGE)
txt(0.06, YN, f"#{Q + 1}", 6.2, INK, weight="bold")
txt(BX, YN, f"{float(TH[Q, J]):.3f}", 6.5, INK, ha="center", weight="bold")
txt(LXR, YN, f"{L[Q]:.6f}", 6.5, INK, ha="right", weight="bold")
tri(MKX, YN, False, TEAL)

# the same ledger as a curve: recorded loss over the 701 evaluations of this trajectory
CX0, CX1, CY0, CY1 = LX, 1.66, 0.74, 1.08
NW = len(L) - 1                                           # valid updates in the window
lg = np.log10(L); cx = lambda q: CX0 + np.asarray(q, float) / NW * (CX1 - CX0)
cy = lambda v: CY0 + (np.asarray(v, float) - lg.min()) / (lg.max() - lg.min()) * (CY1 - CY0)
ax.plot(cx(np.arange(NW + 1)), cy(lg), color=TEAL, lw=0.75, solid_joinstyle="round", zorder=3)
txt(CX0 + 0.16, cy(lg[0]) + 0.02, f"{L[0]:.2f}", 5.6, INK2)
txt(CX1 + 0.01, cy(lg[NW]) - 0.075, f"{L[NW]:.3f}", 5.6, INK2, ha="right")
txt(CX0 + 0.30, CY1 + 0.045, f"loss over {NW:,} updates", 5.8, INK3)

# enlarged window around the update
ZX0, ZX1, ZY0, ZY1 = 2.17, 3.33, 0.72, 1.17
WIN = np.arange(Q - 6, Q + 5)                               # evaluations 309-319
box(ZX0, ZY0, ZX1 - ZX0, ZY1 - ZY0, 0.03, facecolor="white", edgecolor=RULE, lw=0.6, zorder=2)
zx = lambda i: ZX0 + 0.08 + (np.asarray(i, float) - WIN[0]) / (WIN[-1] - WIN[0]) * (ZX1 - ZX0 - 0.16)
lo, hi = L[WIN].min(), L[WIN].max()
zy = lambda v: ZY0 + 0.055 + (np.asarray(v, float) - lo) / (hi - lo) * (ZY1 - ZY0 - 0.14)
ax.plot(zx(WIN), zy(L[WIN]), color=TEAL, lw=0.8, zorder=3, solid_joinstyle="round")
for i in WIN:
    c = ORANGE if i == Q else INK2 if i == Q - 1 else TEAL
    ax.add_patch(Circle((zx(i), zy(L[i])), 0.021 if i in (Q, Q - 1) else 0.013, facecolor=c, edgecolor="white", lw=0.4, zorder=5))
txt(zx(Q - 1) + 0.005, zy(L[Q - 1]) + 0.075, f"+{100 * (L[Q - 1] / L[Q - 2] - 1):.1f}%", 5.6, INK2, ha="center")
txt(zx(Q) - 0.05, zy(L[Q]) - 0.02, f"−{100 * (1 - L[Q] / L[Q - 2]):.1f}%", 5.6, INK, ha="right")
txt(ZX0 + 0.06, ZY0 + 0.065, f"#{WIN[0] + 1}–#{WIN[-1] + 1}", 5.3, INK3)
mx, my = cx(Q), cy(lg[Q])
ax.add_patch(Circle((mx, my), 0.02, facecolor=ORANGE, edgecolor="white", lw=0.5, zorder=5))
for yy in (ZY1 - 0.02, ZY0 + 0.02):
    ax.plot([mx, ZX0], [my, yy], color=RULE, lw=0.5, zorder=1)

# bracket: the whole ledger is read
BRX = LXR + 0.075
ax.plot([BRX - 0.03, BRX, BRX, BRX - 0.03], [2.50, 2.50, 1.53, 1.53], color=TEAL, lw=0.9, solid_capstyle="butt", zorder=4)

# =============================================================== middle: the LLM
MX0, MX1, MY0, MY1 = 2.97, 4.10, 1.58, 2.66
YIN, YOUT = 2.015, 2.36
box(MX0, MY0, MX1 - MX0, MY1 - MY0, 0.07, facecolor=VIOLET_L, edgecolor=VIOLET, lw=0.95, zorder=3)
MC = (MX0 + MX1) / 2
txt(MC, 2.475, "LLM", 9.5, INK, ha="center", weight="bold")
txt(MC, 2.305, "inference only", 5.9, VIOLET_D, ha="center")
ax.plot([MX0 + 0.09, MX1 - 0.09], [2.20, 2.20], color=VIOLET, lw=0.5, alpha=0.45, zorder=4)
txt(MX0 + 0.09, 2.095, "recorded reasoning", 5.6, INK3, style="italic")
for k, s in enumerate(["0.78 is worse than 0.80", "slope ≈ −0.087 in v₅", "so try v₅ = 0.9"]):
    txt(MX0 + 0.09, 1.96 - 0.13 * k, s, 5.9, INK2)
txt(MC, 1.455, "also given: the architecture and a", 5.8, INK3, ha="center")
txt(MC, 1.36, "structural description of the weights", 5.8, INK3, ha="center")

arrow([(BRX, YIN), (MX0 - 0.015, YIN)], TEAL)
txt((BRX + MX0) / 2 - 0.01, YIN + 0.085, "reads", 6.2, INK2, ha="center")

# =============================================================== right panel content
SX = 4.59                                                   # proposed weights, as loaded
sxs, s_x1 = strip(SX, YOUT, mark=J, mark_color=ORANGE, base="#d6dbe1")
arrow([(MX1, YOUT), (SX - 0.045, YOUT)], ORANGE)
txt((MX1 + SX) / 2 + 0.02, YOUT + 0.085, "writes", 6.2, INK2, ha="center")
txt(s_x1 + 0.065, YOUT, "all 25 weights", 6.2, INK2)
txt(SX, YOUT - 0.15, "every valid proposal is executed", 5.8, INK3)

# adapted network, 1-8-1; v[5] is the weight from hidden unit 5 to the output
NX_IN, NX_H, NX_OUT, NYC = 4.64, 5.03, 5.42, 1.55
hy = NYC + (3.5 - np.arange(8)) * 0.106
for k, y in enumerate(hy):
    ax.plot([NX_IN, NX_H], [NYC, y], color=RULE, lw=0.55, zorder=2)
    hot = k == UNIT
    ax.plot([NX_H, NX_OUT], [y, NYC], color=ORANGE if hot else RULE, lw=1.1 if hot else 0.55, zorder=3 if hot else 2)
for k, y in enumerate(hy):
    ax.add_patch(Circle((NX_H, y), 0.035, facecolor="white", edgecolor=ORANGE if k == UNIT else INK3, lw=0.9 if k == UNIT else 0.8, zorder=5))
for x in (NX_IN, NX_OUT):
    ax.add_patch(Circle((x, NYC), 0.045, facecolor="white", edgecolor=INK, lw=0.9, zorder=5))
txt((NX_H + NX_OUT) / 2 + 0.035, (hy[UNIT] + NYC) / 2 - 0.085, f"$v_{UNIT}$", 6.2, INK2, ha="center")   # names the edited weight
txt(NX_IN - 0.08, NYC, "$x$", 6.6, INK2, ha="right")
txt(NX_H, 1.005, "adapted network", 6.3, INK, ha="center"); txt(NX_H, 0.90, "8 ReLU units", 5.8, INK3, ha="center")

# local data: adaptation examples and the network after the update
DX0, DX1, DY0, DY1 = 5.66, 6.34, 1.17, 1.93
box(DX0, DY0, DX1 - DX0, DY1 - DY0, 0.03, facecolor="white", edgecolor=RULE, lw=0.6, zorder=2)
xa, ya = adaptation_set(TASK); grid = np.linspace(-1, 1, 241); fit = forward(TH[Q], grid)
ylo, yhi = min(ya.min(), fit.min()), max(ya.max(), fit.max())
sx = lambda v: DX0 + 0.05 + (np.asarray(v, float) + 1) / 2 * (DX1 - DX0 - 0.10)
sy = lambda v: DY0 + 0.06 + (np.asarray(v, float) - ylo) / (yhi - ylo) * (DY1 - DY0 - 0.12)
ax.scatter(sx(xa[::3]), sy(ya[::3]), s=1.0, color=INK3, alpha=0.6, linewidths=0, zorder=3)
ax.plot(sx(grid), sy(fit), color=ORANGE, lw=1.1, zorder=5)
txt((DX0 + DX1) / 2, 1.005, "512 examples", 6.3, INK, ha="center"); txt((DX0 + DX1) / 2, 0.90, "never sent", 5.8, INK3, ha="center")
arrow([(NX_OUT + 0.045, NYC), (DX0 - 0.02, NYC)], INK3, lw=0.8, head=5.5)

# mean squared error -> one scalar
BX0, BX1, BYC = 4.80, 6.20, 0.55
for x in (NX_H, (DX0 + DX1) / 2):
    ax.plot([x, x], [0.82, BYC + 0.125], color=INK3, lw=0.7, zorder=3)
box(BX0, BYC - 0.125, BX1 - BX0, 0.25, 0.125, facecolor="white", edgecolor=TEAL, lw=1.0, zorder=5)
txt((BX0 + BX1) / 2, BYC, f"MSE  =  {L[Q]:.6f}", 7.0, INK, ha="center", zorder=6)

# the scalar returns to the ledger
XR = 0.215
arrow([(BX0, BYC), (XR, BYC), (XR, YN - 0.125)], TEAL)
txt(3.80, BYC + 0.095, "returns one scalar", 6.6, INK, ha="center")
txt(2.75, BYC - 0.10, "no examples, labels, target or gradients cross this boundary", 5.8, INK3, ha="center")

fig.savefig(OUT)
fig.savefig(OUT.with_suffix(".png"), dpi=260)
print("saved", OUT.name, f"{W} x {YTOP - YBOT:.2f} in")
