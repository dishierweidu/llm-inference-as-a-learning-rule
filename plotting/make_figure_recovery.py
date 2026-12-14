"""Figure: every severe regression, aligned at the update that raises the loss more than tenfold.

(a) current loss relative to the loss before the event; (b) best loss so far relative to the best loss before the event.
Data: figure_data/recoveries.csv, written by s08_events_and_cases.py.

Usage: python make_figure_recovery.py <supplement dir> <output pdf>
"""
import csv, collections
import numpy as np
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
R = list(csv.DictReader(open(SUPPLEMENT / "figure_data" / "recoveries.csv")))
ev = collections.defaultdict(list)
for r in R:
    ev[(r["run"], r["reply"])].append((int(r["offset_from_event"]), float(r["loss_relative_to_loss_before"]), float(r["best_so_far_relative_to_best_before"])))
fig = fs.figure(2.35); n = len(ev)
ax = fs.axes(fig, 0.56, 0.42, 3.25, 1.62); top = max(v[1] for e in ev.values() for v in e)
fs.plain_log(ax, 0.5, top * 2.5)
ax.axhline(1, color=fs.INK3, lw=0.6, ls=(0, (2, 2)), zorder=1); ax.axvspan(0.5, 3.5, color=fs.TEAL, alpha=0.07, lw=0)
def until_next_event(pts):
    """Cut a curve where a further severe regression begins in the same trajectory (that event has its own curve)."""
    out = []
    for p in sorted(pts):
        if p[0] > 0 and out and p[1] > 10 * out[-1][1]:
            break
        out.append(p)
    return out


for (run, _), pts in ev.items():
    pts = until_next_event(p for p in pts if -3 <= p[0] <= 8); c = fs.ARM_COLOR[run.rsplit("_", 1)[1]]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=c, lw=0.7, alpha=0.75, marker="o", ms=1.8, mec="none", zorder=3)
ax.set_xlim(-3.3, 8.3); ax.set_xticks(range(-3, 9)); fs.label(ax, x="evaluations after the event", y="loss / loss before the event")
fs.head(ax, "a", f"all {n} events")
ax.text(2.0, top * 1.4, "repaired within\nthree evaluations", fontsize=fs.FS, color=fs.INK2, ha="center", va="top", linespacing=1.2)
for k, a in enumerate(("numerical", "dialogue")):
    fs.swatch(ax, 0.70, 0.62 - 0.10 * k, {"numerical": "Ledger", "dialogue": "Ledger+5"}[a], fs.ARM_COLOR[a], lw=0.9)
bx = fs.axes(fig, 4.55, 0.42, 1.75, 1.62)
low = min(v[2] for e in ev.values() for v in e if 0 <= v[0] <= 12)
for (run, _), pts in ev.items():
    pts = until_next_event(p for p in pts if -1 <= p[0] <= 12); c = fs.ARM_COLOR[run.rsplit("_", 1)[1]]
    bx.plot([p[0] for p in pts], [p[2] for p in pts], color=c, lw=0.7, alpha=0.75, drawstyle="steps-post", zorder=3)
bx.set_xlim(-1, 12.3); bx.set_xticks([0, 4, 8, 12]); bx.set_ylim(max(0.0, low - 0.04), 1.02)
fs.label(bx, x="evaluations after the event", y="best loss / best before the event"); fs.head(bx, "b", "new records follow")
fs.save(fig, OUT)
