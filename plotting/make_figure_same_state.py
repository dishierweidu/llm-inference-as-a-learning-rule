"""Figure: same-state comparisons (Section 5.2).

(a) share of the eligible single-coordinate decisions in which each stated comparison holds (strict comparison of
recorded float32 losses; the joint record uses the tolerance); (b) concentration of the gains: cumulative share of
the three-point candidate's advantage over the actual proposal, and of its gain over the prior best among the
material joint records, against the number of largest states.

Usage: python make_figure_same_state.py <supplement dir> <output pdf>
"""
import csv, json
import numpy as np
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
R = json.load(open(SUPPLEMENT / "reported_values.json"))["s05_same_state"]
C = list(csv.DictReader(open(SUPPLEMENT / "data" / "same_state_candidates.csv")))
col = lambda k: np.array([float(r[k]) for r in C])
llm, quad, prior = col("llm"), col("quadratic"), col("cached_best"); n = len(C)
tol = lambda b: np.maximum(1e-10, 1e-6 * np.abs(b))
joint = (llm - quad > tol(llm)) & (prior - quad > tol(prior))
rows_ = [("actual direction beats its reversal", "Section 5.2 | actual beats reversal (%)", fs.VIOLET),
         ("slope-sign rule beats its reversal", "Section 5.2 | rule beats its reversal (%)", fs.GREY),
         ("actual proposal lowers the current loss", "Section 5.2 | actual lowers the current loss (%)", fs.VIOLET),
         ("three-point candidate beats the actual proposal", "Section 5.2 | three-point beats actual (%)", fs.GREY),
         ("three-point candidate sets a new record", "Section 5.2 | joint record, tolerance (%)", fs.GREY)]
fig = fs.figure(2.15)
ax = fs.axes(fig, 2.35, 0.42, 1.55, 1.45, grid=None)
y = np.arange(len(rows_))[::-1]
for yy, (name, key, color) in zip(y, rows_):
    v = float(R[key]); ax.barh(yy, v, height=0.56, color=color, lw=0)
    ax.text(v + 2, yy, f"{v:.1f}%", fontsize=fs.FS, color=fs.INK, va="center")
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows_]); ax.tick_params(axis="y", length=0, pad=4)
ax.set_xlim(0, 122); ax.set_xticks([0, 50, 100]); ax.spines["bottom"].set_bounds(0, 100); ax.spines["left"].set_visible(False)
fs.label(ax, x=f"share of the {n:,} eligible decisions (%)"); fs.head(ax, "a", "", x=-1.45)
bx = fs.axes(fig, 4.72, 0.42, 1.60, 1.45)
for v, color, lab in [(np.sort((llm - quad)[llm > quad])[::-1], fs.ORANGE, "advantage over the actual proposal"),
                      (np.sort((prior - quad)[joint])[::-1], fs.INK2, "gain over the prior best")]:
    bx.plot(np.arange(1, len(v) + 1), 100 * np.cumsum(v) / v.sum(), color=color, lw=1.2)
bx.set_xscale("log"); bx.set_xlim(1, n); bx.set_xticks([1, 10, 100, 1000, 10000]); bx.set_xticklabels(["1", "10", "100", "1,000", "10,000"]); bx.set_ylim(0, 103); bx.set_yticks([0, 25, 50, 75, 100])
fs.label(bx, x="largest states included", y="cumulative share (%)"); fs.head(bx, "b")
bx.text(5, 63, "advantage over the\nactual proposal", fontsize=fs.FS, color=fs.INK2, ha="left", va="top", linespacing=1.2)
bx.text(n * 0.8, 9, "gain over the\nprior best", fontsize=fs.FS, color=fs.INK2, ha="right", va="bottom", linespacing=1.2)
fs.save(fig, OUT)
