"""Figure: what the loop depends on (Section 7).

(a) best loss relative to the initial loss with reasoning enabled and disabled, first 500 updates; (b) the same for the
full interface and its three reduced variants, 200 updates: median over the 36 trajectories, band from the lower to the
upper quartile; (c) share of valid replies that return the current weights unchanged.

Usage: python make_figure_needs.py <supplement dir> <output pdf>
"""
import numpy as np
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
from common import llm_runs, npz, traj   # noqa: E402

keys = llm_runs(); NT = npz("no_thinking/trajectories.npz"); AB = npz("ablations/trajectories.npz")
def curves(get, n):
    return np.array([np.minimum.accumulate(get(k)[:n + 1]) / get(k)[0] for k in keys])
def noop(get_th, n):
    return 100 * np.mean([np.all(get_th(k)[q] == get_th(k)[q - 1]) for k in keys for q in range(1, n + 1)])
main_L = lambda k: traj(*k)[1]; main_th = lambda k: traj(*k)[0]
nt_L = lambda k: NT[f"{k[0]}_seed{k[1]}_{k[2]}__loss"]; nt_th = lambda k: NT[f"{k[0]}_seed{k[1]}_{k[2]}__theta"]
ab_L = lambda v: (lambda k: AB[f"{v}__{k[0]}_seed{k[1]}_{k[2]}__loss"]); ab_th = lambda v: (lambda k: AB[f"{v}__{k[0]}_seed{k[1]}_{k[2]}__theta"])
ORANGE2 = "#b8860b"
fig = fs.figure(2.30)
def panel(ax, series, n):
    lo = 1.0
    for name, c, m, ls in series:
        x = np.arange(n + 1); med = np.median(m, 0); lo = min(lo, np.percentile(m, 25, 0).min())
        ax.fill_between(x, np.percentile(m, 25, 0), np.percentile(m, 75, 0), color=c, alpha=0.12, lw=0)
        ax.plot(x, med, color=c, lw=1.3, ls=ls, zorder=3)
    fs.plain_log(ax, lo * 0.8, 1.15); ax.set_xlim(0, n); fs.label(ax, x="valid updates")
ax = fs.axes(fig, 0.52, 0.42, 1.75, 1.55)
sA = [("reasoning on", fs.VIOLET, curves(main_L, 500), "-"), ("reasoning off", fs.GREY, curves(nt_L, 500), "-")]
panel(ax, sA, 500); ax.set_xticks([0, 250, 500]); fs.label(ax, y="best loss / initial loss"); fs.head(ax, "a", "reasoning")
ax.text(495, np.median(sA[0][2], 0)[-1] * 0.80, "on", fontsize=fs.FS, color=fs.INK2, ha="right", va="top"); ax.text(495, np.median(sA[1][2], 0)[-1] * 1.12, "off", fontsize=fs.FS, color=fs.INK2, ha="right", va="bottom")
bx = fs.axes(fig, 2.72, 0.42, 1.75, 1.55)
sB = [("full interface", fs.VIOLET, curves(main_L, 200), "-"), ("no structural description", fs.TEAL, curves(ab_L("no_structure"), 200), "-"),
      ("minimal prompt", fs.ORANGE, curves(ab_L("minimal_prompt"), 200), "-"), ("both removed", fs.GREY, curves(ab_L("bare_interface"), 200), "-")]
panel(bx, sB, 200); bx.set_xticks([0, 100, 200]); fs.head(bx, "b", "interface")
for i, (name, c, m, ls) in enumerate(sB):
    fs.swatch(bx, 0.05, 0.33 - 0.09 * i, name, c, lw=1.3)
cx = fs.axes(fig, 5.47, 0.42, 0.85, 1.55, grid=None)
bars = [("full interface,\nreasoning on", noop(main_th, 500), fs.VIOLET), ("reasoning off", noop(nt_th, 500), fs.GREY), ("no structural\ndescription", noop(ab_th("no_structure"), 200), fs.TEAL),
        ("minimal prompt", noop(ab_th("minimal_prompt"), 200), fs.ORANGE), ("both removed", noop(ab_th("bare_interface"), 200), fs.GREY)]
y = np.arange(len(bars))[::-1]
for yy, (name, v, c) in zip(y, bars):
    cx.barh(yy, v, height=0.55, color=c, lw=0); cx.text(v + 2, yy, f"{v:.0f}%", fontsize=fs.FS, color=fs.INK, va="center")
cx.set_yticks(y); cx.set_yticklabels([b[0] for b in bars], linespacing=1.1); cx.tick_params(axis="y", length=0, pad=3); cx.set_xlim(0, 88); cx.set_xticks([0, 50]); cx.spines["left"].set_visible(False)
fs.label(cx, x="replies that keep\nthe current weights (%)"); fs.head(cx, "c", "", x=-0.95)
fs.save(fig, OUT)
