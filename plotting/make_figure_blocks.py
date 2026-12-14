"""Figure: the run in blocks of 100 valid updates, pooled over the 36 LLM trajectories.

(a) mean decline of the best loss per update, (b) new records per trajectory per block, (c) reversal of direction
after a loss rise and after a loss fall, (d) tokens per valid update. Data: figure_data/blocks_of_100_updates.csv.

Usage: python make_figure_blocks.py <supplement dir> <output pdf>
"""
import csv
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
from common import W   # noqa: E402

B = list(csv.DictReader(open(SUPPLEMENT / "figure_data" / "blocks_of_100_updates.csv")))
x = [(int(r["first_update"]) + int(r["last_update"])) / 2 for r in B]
col = lambda k: [float(r[k]) for r in B]
LEFT, GAP, PW, PH, BOTTOM = 0.47, 0.50, 1.08, 1.25, 0.42
fig = fs.figure(BOTTOM + PH + 0.30)
ticks = fs.count_ticks(W, target=3)


def panel(k, letter, text, ylabel):
    ax = fs.axes(fig, LEFT + k * (PW + GAP), BOTTOM, PW, PH)
    ax.set_xlim(0, W); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}" for t in ticks])
    fs.label(ax, x="valid updates", y=ylabel); fs.head(ax, letter, text)
    return ax


dot = dict(marker="o", ms=2.6, mec="white", mew=0.4, lw=1.0, solid_capstyle="round", clip_on=False, zorder=3)
ax = panel(0, "a", "decline per update", "% of initial loss")
v = col("best_decline_per_update_pct_of_L1"); fs.plain_log(ax, min(v) * 0.6, max(v) * 1.6); ax.plot(x, v, color=fs.INK2, **dot)

ax = panel(1, "b", "new records", "per 100 updates")
med, mn = col("records_median"), col("records_min")
ax.plot(x, med, color=fs.INK2, **dot); ax.plot(x, mn, color=fs.GREY_L, **dot)
ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
ax.text(x[-1], med[-1] + 7, "median", fontsize=fs.FS, color=fs.INK2, ha="right", va="bottom")
ax.text(x[3], mn[5] - 7, "minimum", fontsize=fs.FS, color=fs.INK2, ha="right", va="top")

ax = panel(2, "c", "reversal of direction", "% of steps")
up, down = col("reversal_after_rise_pct"), col("reversal_after_fall_pct")
ax.plot(x, up, color=fs.ORANGE, **dot); ax.plot(x, down, color=fs.INK2, **dot)
ax.set_ylim(0, 108); ax.set_yticks([0, 25, 50, 75, 100])
ax.text(x[-1], up[-1] - 8, "after the loss rose", fontsize=fs.FS, color=fs.INK2, ha="right", va="top")
ax.text(x[-1], down[-1] + 7, "after the loss fell", fontsize=fs.FS, color=fs.INK2, ha="right", va="bottom")

ax = panel(3, "d", "tokens per update", "thousands")
v = col("tokens_per_update_thousands"); ax.plot(x, v, color=fs.INK2, **dot)
top = fs.round_step(max(v) * 1.1, 3); ax.set_ylim(0, top * (int(max(v) * 1.08 / top) + 1)); ax.set_yticks([top * i for i in range(int(ax.get_ylim()[1] / top) + 1)])
fs.save(fig, OUT)
