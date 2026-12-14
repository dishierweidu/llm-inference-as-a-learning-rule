"""Figure: same-direction streaks.

(a) the recorded streak with the largest drop: value of the changed weight and loss against evaluation number;
(b) share of the updates and of the best-loss improvement by streak length, for streaks that start after update 50;
(c) ratio of each step to the preceding step inside streaks.

Usage: python make_figure_streak.py <supplement dir> <output pdf>
"""
import csv
import numpy as np
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
from common import W, llm_runs, traj   # noqa: E402
import s13_drops as S13                 # noqa: E402
import behaviour                        # noqa: E402

C = list(csv.DictReader(open(SUPPLEMENT / "figure_data" / "streak_case.csv")))
q = np.array([int(r["evaluation"]) for r in C]); val = np.array([float(r["coordinate_value"]) for r in C]); loss = np.array([float(r["loss"]) for r in C])
ins = np.array([r["in_streak"] == "1" for r in C]); first, last = np.flatnonzero(ins)[0], np.flatnonzero(ins)[-1]
fig = fs.figure(2.55)
# ---- (a) the case: weight value above, loss below, shared x
a1 = fs.axes(fig, 0.50, 1.46, 2.25, 0.78); a2 = fs.axes(fig, 0.50, 0.42, 2.25, 0.88)
for ax, v in [(a1, val), (a2, loss)]:
    ax.axvspan(q[first] - 0.5, q[last] + 0.5, color=fs.VIOLET, alpha=0.08, lw=0)
    ax.plot(q, v, color=fs.GREY_L, lw=0.8, zorder=2)
    ax.plot(q[first - 1:last + 1], v[first - 1:last + 1], color=fs.VIOLET, lw=1.3, zorder=3)
    ax.plot(q[~ins], v[~ins], "o", ms=2.6, color=fs.GREY, mec="white", mew=0.4, zorder=4)
    ax.plot(q[ins], v[ins], "o", ms=3.0, color=fs.VIOLET, mec="white", mew=0.4, zorder=5)
    ax.plot(q[last + 1], v[last + 1], "o", ms=3.2, color=fs.ORANGE, mec="white", mew=0.4, zorder=6)
    ax.set_xlim(q[0] - 0.6, q[-1] + 0.6)
a1.tick_params(axis="x", labelbottom=False); fs.label(a1, y="output weight $v_4$"); fs.label(a2, x="evaluation $Q$", y="loss")
fs.head(a1, "a", f"one streak: {last - first + 1} steps on one weight")
a1.annotate("overshoot", xy=(q[last + 1], val[last + 1]), xytext=(5, -1), textcoords="offset points", fontsize=fs.FS, color=fs.INK2, ha="left", va="center")
a2.annotate("loss rises,\nthen step back", xy=(q[last + 1], loss[last + 1]), xytext=(5, 9), textcoords="offset points", fontsize=fs.FS, color=fs.INK2, ha="left", va="bottom", linespacing=1.2)
a1.text(q[0], a1.get_ylim()[1], "steps grow while\nthe loss falls", fontsize=fs.FS, color=fs.INK2, ha="left", va="top", linespacing=1.2)
a2.set_yticks([t_ for t_ in a2.get_yticks() if a2.get_ylim()[0] <= t_ <= loss.max()])

# ---- (b) updates and improvement by streak length
bins = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3–4"), (5, 7, "5–7"), (8, 10 ** 6, "8+")]
upd = np.zeros(len(bins)); imp = np.zeros(len(bins)); total = 0.0; ratios = []
for r in llm_runs():
    th, L = traj(*r); Bst = np.minimum.accumulate(L); g = (Bst[:-1] - Bst[1:]) / L[0]; total += g[S13.SKIP:].sum()
    for q0, q1, j, end in S13.streaks(th, L):
        steps = [abs(float(th[k, j]) - float(th[k - 1, j])) for k in range(q0, q1 + 1)]
        ratios += [b / a for a, b in zip(steps[:-1], steps[1:]) if a > 0]
    for q0, q1, coords, end in behaviour.streaks(th, L, single=False):     # panel b: streaks on any fixed coordinate set
        if q0 > S13.SKIP:
            n = q1 - q0 + 1; i = next(k for k, (lo, hi, _) in enumerate(bins) if lo <= n <= hi)
            upd[i] += n; imp[i] += g[q0 - 1:q1].sum()
upd = 100 * upd / (36 * (W - S13.SKIP)); imp = 100 * imp / total
bx = fs.axes(fig, 3.42, 0.42, 1.25, 1.82)
y = np.arange(len(bins))[::-1]
bx.barh(y + 0.19, upd, height=0.34, color=fs.GREY_L, lw=0); bx.barh(y - 0.19, imp, height=0.34, color=fs.VIOLET, lw=0)
for n_, (yy, u, m) in enumerate(zip(y, upd, imp)):
    bx.text(u + 0.8, yy + 0.19, f"{u:.0f}% of updates" if n_ == 0 else f"{u:.0f}", fontsize=fs.FS - 1, color=fs.INK3, va="center")
    bx.text(m + 0.8, yy - 0.19, f"{m:.0f}% of improvement" if n_ == 0 else f"{m:.0f}", fontsize=fs.FS - 1, color=fs.INK2, va="center")
bx.set_yticks(y); bx.set_yticklabels([b[2] for b in bins]); bx.set_xlim(0, max(upd.max(), imp.max()) * 1.35); bx.grid(False)
bx.tick_params(axis="y", length=0); fs.label(bx, x="share (%)", y="streak length (updates)"); fs.head(bx, "b", "what streaks carry")

# ---- (c) step ratios
cx = fs.axes(fig, 5.18, 0.42, 1.20, 1.82)
r = np.clip(np.array(ratios), 0.1, 10); edges = np.logspace(-1, 1, 25)
cx.hist(r, bins=edges, color=fs.GREY_L, lw=0); cx.set_xscale("log"); cx.set_xlim(0.1, 10); cx.set_xticks([0.1, 1, 10]); cx.set_xticklabels(["0.1", "1", "10"])
med = float(np.median(ratios)); cx.axvline(med, color=fs.VIOLET, lw=1.0)
cx.set_yticks(cx.get_yticks()[::2])
cx.text(med * 1.18, cx.get_ylim()[1] * 0.97, f"median {med:.1f}", fontsize=fs.FS, color=fs.INK2, ha="left", va="top")
cx.axvline(1, color=fs.INK3, lw=0.5, ls=(0, (2, 2)))
fs.label(cx, x="step / preceding step", y="consecutive steps"); fs.head(cx, "c", "steps grow")
fs.save(fig, OUT)
