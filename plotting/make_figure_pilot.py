"""Figure of Appendix K: the pilot run with a second controller (one trajectory).

(a) Recorded adaptation loss over the 912 valid updates, with Adam from the same initial network.
(b) The direction-change statistic of Section 5.1, main study beside the pilot.

Every plotted value is read from data/pilot; the two main-study rates are read from reported_values.json.

Usage: python make_figure_pilot.py <supplement dir> <output pdf>
"""
import csv, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUPP, OUT = Path(sys.argv[1]), Path(sys.argv[2]); DATA = SUPP / "data" / "pilot"
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.minor.width": 0.35, "ytick.minor.width": 0.35,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5})
TEAL, ORANGE, VIOLET = "#0a9396", "#d9632b", "#6750b8"          # main-study controller, Adam, pilot controller
INK, INK2, INK3, RULE = "#1b1d21", "#555b63", "#8b9199", "#dfe3e8"
FS = 6.5

z = np.load(DATA / "qwen_pilot_states.npz"); th, L = z["theta"], z["loss"]; y = z["adaptation_y"].astype(np.float64)
N = len(L) - 1
ref = list(csv.DictReader(open(DATA / "qwen_pilot_references.csv")))
adam = np.array([float(r["adam_lr0.03"]) for r in ref])
const = float(np.mean((y - y.mean()) ** 2))
best = np.minimum.accumulate(L)
tau = lambda b: max(1e-10, 1e-6 * abs(b))
rec, b = [], L[0]
for q in range(1, N + 1):
    if L[q] < b - tau(b):
        rec.append(q); b = L[q]

# direction changes on consecutive single-coordinate updates of the same coordinate (definition of Section 5.1)
rev = {"rise": [0, 0], "fall": [0, 0]}
for q in range(2, N + 1):
    if L[q - 1] == L[q - 2]:
        continue
    g = "rise" if L[q - 1] > L[q - 2] else "fall"
    prev = np.flatnonzero(th[q - 1] != th[q - 2]); cur = np.flatnonzero(th[q] != th[q - 1])
    if len(prev) == 1 and len(cur) == 1 and prev[0] == cur[0]:
        j = prev[0]
        rev[g][1] += 1
        rev[g][0] += bool(np.sign(float(th[q - 1, j]) - float(th[q - 2, j])) != np.sign(float(th[q, j]) - float(th[q - 1, j])))
import json
R6 = json.load(open(SUPP / "reported_values.json"))["s06_loss_contingent"]                  # main-study counts of Section 5.1
MAIN = {g: (int(R6[f"Section 5.1 | same-coordinate pairs after a {g}: reversals"]), int(R6[f"Section 5.1 | same-coordinate pairs after a {g}: pairs"])) for g in ("rise", "fall")}

fig = plt.figure(figsize=(6.5, 2.45))

# ------------------------------------------------------------------ (a) loss over the run
ax = fig.add_axes([0.072, 0.185, 0.535, 0.70])
ax.set_yscale("log"); ax.set_xlim(0, 925); ax.set_ylim(0.0105, 2.6)
ax.grid(axis="y", which="major", color=RULE, lw=0.5); ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color(INK3)
ax.axhline(const, color=INK3, lw=0.6, ls=(0, (1, 2)))
ax.text(918, const * 1.07, "constant predictor", fontsize=FS - 0.5, color=INK3, ha="right", va="bottom")
x = np.arange(N + 1)
ax.plot(x, L, color=VIOLET, lw=0.5, alpha=0.38, solid_joinstyle="round")
ax.plot(x, best, color=VIOLET, lw=1.5, solid_capstyle="round")
ax.plot(np.arange(len(adam)), adam, color=ORANGE, lw=1.2, solid_capstyle="round")
ax.plot([N], [best[-1]], "o", ms=3.2, color=VIOLET, mec="white", mew=0.6, zorder=5)
ax.plot([len(adam) - 1], [adam[-1]], "o", ms=3.2, color=ORANGE, mec="white", mew=0.6, zorder=5)
ax.text(905, best[-1] * 0.80, f"Qwen3.8-27B, pilot\n{best[-1]:.3f} after {N} updates", fontsize=FS, color=INK, ha="right", va="top", linespacing=1.25)
ax.text(len(adam) + 14, adam[-1] * 1.02, f"Adam (uses gradients)\n{adam[-1]:.4f} after {len(adam) - 1} steps", fontsize=FS, color=INK, ha="left", va="center", linespacing=1.25)
ax.text(318, 2.02, "loss after each update", fontsize=FS - 0.5, color=INK2, ha="left", va="center")
ax.plot([262, 306], [2.02, 2.02], color=VIOLET, lw=0.5, alpha=0.5)
ax.text(318, 1.50, "lowest loss so far", fontsize=FS - 0.5, color=INK2, ha="left", va="center")
ax.plot([262, 306], [1.50, 1.50], color=VIOLET, lw=1.5)
# records: one tick per update that sets a new lowest loss
t0, t1 = 1.035, 1.075
ax.vlines(rec, t0, t1, color=VIOLET, lw=0.35, transform=ax.get_xaxis_transform(), clip_on=False)
ax.text(0, 1.105, f"updates that set a new lowest loss ({len(rec)})", fontsize=FS - 0.5, color=INK2, ha="left", va="bottom",
        transform=ax.get_xaxis_transform())
ax.set_xticks([0, 200, 400, 600, 800]); ax.set_xticks([100, 300, 500, 700, 900], minor=True)
ax.set_yticks([0.01, 0.1, 1.0]); ax.set_yticklabels(["0.01", "0.1", "1"])
ax.tick_params(labelsize=FS, colors=INK2, which="both")
ax.set_xlabel("valid updates (pilot) or optimizer steps (Adam)", fontsize=FS, color=INK2, labelpad=2)
ax.set_ylabel("adaptation MSE", fontsize=FS, color=INK2, labelpad=2)

# ------------------------------------------------------------------ (b) direction changes follow the loss
bx = fig.add_axes([0.722, 0.185, 0.238, 0.70])
ypos = {("rise", "main"): 3.30, ("rise", "pilot"): 2.72, ("fall", "main"): 1.30, ("fall", "pilot"): 0.72}
H = 0.44
for (g, who), yy in ypos.items():
    k, n = MAIN[g] if who == "main" else rev[g]
    p = 100 * k / n
    bx.barh(yy, p, height=H, color=TEAL if who == "main" else VIOLET, lw=0)
    bx.text(p + 3, yy + 0.115, f"{p:.1f}%", fontsize=FS, color=INK, ha="left", va="center")
    bx.text(p + 3, yy - 0.125, f"{k:,} of {n:,}", fontsize=FS - 1, color=INK2, ha="left", va="center")
bx.text(0, 3.30 + H / 2 + 0.17, "after the loss rose", fontsize=FS, color=INK, ha="left", va="bottom")
bx.text(0, 1.30 + H / 2 + 0.17, "after the loss fell", fontsize=FS, color=INK, ha="left", va="bottom")
bx.set_xlim(0, 138); bx.set_ylim(0.3, 4.05)
bx.set_yticks(list(ypos.values())); bx.set_yticklabels(["main study", "pilot", "main study", "pilot"])
bx.set_xticks([0, 50, 100])
for s in ["top", "right", "left"]:
    bx.spines[s].set_visible(False)
bx.spines["bottom"].set_color(INK3); bx.spines["bottom"].set_bounds(0, 100)
bx.tick_params(axis="y", length=0, labelsize=FS, colors=INK2, pad=3)
bx.tick_params(axis="x", labelsize=FS, colors=INK2)
bx.set_xlabel("next step on the same coordinate\nreverses direction (%)", fontsize=FS, color=INK2, labelpad=2, x=0.362, ha="center")

fig.text(0.004, 0.975, "a", fontsize=8, color=INK, fontweight="bold", va="top")
fig.text(0.632, 0.975, "b", fontsize=8, color=INK, fontweight="bold", va="top")
fig.savefig(OUT)
print(f"records {len(rec)}, reversals after rise {rev['rise']}, after fall {rev['fall']}, const {const:.4f}, Adam@500 {adam[-1]:.6f}")
