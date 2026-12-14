"""Shared style and helpers of the data figures (the make_figure_<name>.py scripts in this directory).

Colour roles: violet = Ledger, teal = Ledger+5, orange = one highlighted reference, greys = numerical
baselines and context. Text is drawn in an ink colour, never in a series colour. Body text is DejaVu Sans
6.5 pt at the printed width of 6.5 in; layout units are inches at that size.

No number in a figure is tied to a fixed window: every script reads W (valid updates), Q = W + 1 and
H = W // 2 from the supplement's scripts/common.py, which takes them from SUPPLEMENT_WINDOW.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

VIOLET, TEAL, ORANGE = "#6750b8", "#0a9396", "#d9632b"
INK, INK2, INK3 = "#1b1d21", "#555b63", "#8b9199"
GREY, GREY_L, RULE = "#8b9199", "#c5cad2", "#dfe3e8"
ARM_COLOR = {"numerical": VIOLET, "dialogue": TEAL}
ARM_MARKER = {"numerical": "o", "dialogue": "D"}
TARGET_KIND = {"A": "piecewise linear", "B": "oscillatory", "C": "smooth"}
GRADIENT = ("adam", "lbfgs")                                 # baselines that also use gradients: drawn dashed
SHORT = {"numerical": "Ledger", "dialogue": "Ledger+5", "bobyqa": "BOBYQA", "cyclic_quadratic": "Cyclic quad.",
         "random_quadratic": "Random quad.", "cyclic_pattern": "Coord. pattern", "nes": "NES", "spsa": "SPSA",
         "cma_es": "CMA-ES", "random_local": "Local random", "turbo": "TuRBO-1", "adam": "Adam", "lbfgs": "L-BFGS"}
FS = 6.5                                                     # body text, pt
WIDTH = 6.5                                                  # printed width, in

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.minor.width": 0.35, "ytick.minor.width": 0.35,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                     "hatch.linewidth": 0.4})


def setup():
    """Read <supplement dir> <output pdf> from the command line and make the supplement's scripts importable."""
    if len(sys.argv) != 3:
        sys.exit(f"usage: python {Path(sys.argv[0]).name} <supplement dir> <output pdf>")
    supplement = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(supplement / "scripts"))
    return supplement, Path(sys.argv[2])


def figure(height):
    return plt.figure(figsize=(WIDTH, height))


def axes(fig, left, bottom, width, height, grid="y", **kw):
    """Axes placed in inches from the lower left corner of the figure, in the common style."""
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes([left / fw, bottom / fh, width / fw, height / fh], **kw)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK3)
    ax.tick_params(labelsize=FS, colors=INK2, which="both", pad=2)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_color(INK2)
    if grid:
        ax.grid(axis=grid, which="major", color=RULE, lw=0.5); ax.set_axisbelow(True)
    return ax


def label(ax, x=None, y=None, pad=2):
    if x is not None:
        ax.set_xlabel(x, fontsize=FS, color=INK2, labelpad=pad)
    if y is not None:
        ax.set_ylabel(y, fontsize=FS, color=INK2, labelpad=pad)


def head(ax, letter, text="", dy=0.07, size=8, x=0.0):
    """Small bold panel letter with an optional plain description, above the upper left corner of the axes."""
    fig = ax.figure; h = ax.get_position().height * fig.get_size_inches()[1]
    a = ax.text(x, 1 + dy / h, letter, transform=ax.transAxes, fontsize=size, fontweight="bold", color=INK, ha="left", va="bottom")
    if text:
        ax.annotate(text, xy=(1, 0), xycoords=a, xytext=(3.5, 0.9), textcoords="offset points", fontsize=FS, color=INK2,
                    ha="left", va="bottom")
    return a


def plain_log(ax, lo, hi, axis="y"):
    """Logarithmic axis from lo to hi with plain decimal tick labels (1, 0.1, 0.01) and no minor labels."""
    getattr(ax, f"set_{axis}scale")("log"); getattr(ax, f"set_{axis}lim")(lo, hi)
    decades = np.log10(hi / lo)
    if decades >= 1.3:
        ticks = [10.0 ** k for k in range(int(np.ceil(np.log10(lo) - 1e-9)), int(np.floor(np.log10(hi) + 1e-9)) + 1)]
    else:
        mant = (1, 2, 5) if decades >= 0.7 else (1, 2, 3, 4, 5, 6, 8) if decades >= 0.3 else tuple(np.arange(1, 10, 0.5))
        ticks = sorted(m * 10.0 ** k for k in range(-9, 3) for m in mant if lo <= m * 10.0 ** k <= hi)
    which = ax.yaxis if axis == "y" else ax.xaxis
    which.set_major_locator(FixedLocator(ticks)); which.set_minor_formatter(NullFormatter())
    getattr(ax, f"set_{axis}ticklabels")([f"{t:g}" for t in ticks])
    if decades < 1.3:
        which.set_minor_locator(NullLocator())
    return ticks


def round_step(span, target=3):
    """A round tick step (1, 2, 2.5, 4 or 5 times a power of ten) that divides span into about `target` intervals."""
    best = None
    for k in range(-3, 7):
        for m in (1, 2, 2.5, 4, 5):
            s = m * 10.0 ** k; score = abs(span / s - target)
            if best is None or score < best[0] - 1e-12:
                best = (score, s)
    return best[1]


def count_ticks(n, target=3, offset=0):
    """Round ticks from 0 up to n (inclusive when n is itself round), shifted by `offset` (1 for evaluation counts)."""
    step = round_step(n, target); step = int(step) if float(step).is_integer() else step
    return [offset + i * step for i in range(int(np.floor(n / step + 1e-9)) + 1)]


def spread(pos, gap, lo, hi):
    """Move label positions apart until neighbours are at least `gap` apart, staying inside [lo, hi] and keeping order."""
    pos = np.asarray(pos, float); order = np.argsort(pos, kind="stable"); p = pos[order].copy()
    if len(p) * gap > hi - lo:
        gap = (hi - lo) / len(p)
    p = np.clip(p, lo, hi)
    for _ in range(2000):
        moved = False
        for i in range(len(p) - 1):
            d = p[i + 1] - p[i]
            if d < gap - 1e-12:
                s = (gap - d) / 2; p[i] -= s; p[i + 1] += s; moved = True
        over = p[0] - lo
        if over < 0:
            p[0] = lo; moved = True
        over = p[-1] - hi
        if over > 0:
            p[-1] = hi; moved = True
        if not moved:
            break
    out = np.empty_like(p); out[order] = p
    return out


def swatch(ax, x, y, text, color, kind="line", lw=1.2, dx=0.11, ls="-", marker=None, size=FS, tcolor=INK2, **kw):
    """A direct key entry in axes-fraction coordinates: a short sample of the mark followed by ink-coloured text."""
    fig = ax.figure; w = ax.get_position().width * fig.get_size_inches()[0]; h = ax.get_position().height * fig.get_size_inches()[1]
    if kind == "line":
        ax.plot([x, x + dx / w], [y, y], color=color, lw=lw, ls=ls, transform=ax.transAxes, clip_on=False, solid_capstyle="butt", **kw)
        if marker:
            ax.plot([x + dx / w / 2], [y], marker=marker, ms=2.6, color=color, mec="white", mew=0.3, transform=ax.transAxes, clip_on=False)
    else:
        ax.add_patch(plt.Rectangle((x, y - 0.035 / h), dx / w, 0.07 / h, facecolor=color, edgecolor="none", transform=ax.transAxes, clip_on=False, **kw))
    return ax.text(x + (dx + 0.045) / w, y, text, transform=ax.transAxes, fontsize=size, color=tcolor, ha="left", va="center")


def check_text(fig):
    """Report text that leaves the figure or overlaps other text (printed as warnings; nothing is changed)."""
    from matplotlib.text import Text
    fig.canvas.draw(); r = fig.canvas.get_renderer(); items = []
    for t in fig.findobj(Text):
        if not t.get_text().strip() or not t.get_visible():
            continue
        b = t.get_window_extent(r)
        if b.width > 0 and b.height > 0:
            items.append((t.get_text().replace("\n", " / "), b))
    W, H = fig.bbox.width, fig.bbox.height; bad = 0
    for s, b in items:
        if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H:
            print(f"WARNING: text leaves the figure: {s!r}"); bad += 1
    for i, (s, b) in enumerate(items):
        for s2, b2 in items[i + 1:]:
            if min(b.x1, b2.x1) - max(b.x0, b2.x0) > 0.5 and min(b.y1, b2.y1) - max(b.y0, b2.y0) > 0.5:
                print(f"WARNING: text overlaps: {s!r} and {s2!r}"); bad += 1
    return bad


def save(fig, out):
    """Write the PDF, and a 200-dpi PNG with the same stem into previews/ next to this module."""
    check_text(fig)
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None, "Producer": None, "Creator": None})
    previews = Path(__file__).resolve().parent / "previews"; previews.mkdir(exist_ok=True)
    fig.savefig(previews / (out.stem + ".png"), dpi=200)
    w, h = fig.get_size_inches()
    print(f"saved {out.name}  {w:.2f} x {h:.2f} in")


# ---------------------------------------------------------------- mean best-loss curves (complete and early searches)
def mean_best_curves(task, last):
    """Mean over the six starts of B_Q / L_1 for every method, evaluations 1 .. last + 1."""
    from common import METHODS, SEEDS, traj
    out = {}
    for m in METHODS:
        runs = []
        for s in SEEDS:
            L = traj(task, s, m)[1][:last + 1]
            runs.append(np.minimum.accumulate(L) / L[0])
        out[m] = np.mean(runs, axis=0)
    return out


def curve_panel(ax, curves, gutter, label_size=5.6):
    """Draw the curves of one target: LLM conditions in colour, numerical methods as thin grey lines
    (gradient-based ones dashed), an endpoint dot on each, and names in a column right of the axes."""
    from common import ARMS, METHODS
    n = len(next(iter(curves.values()))); x = np.arange(1, n + 1)
    lo = min(c[-1] for c in curves.values()); lo_lim = lo * (lo ** 0.07); hi_lim = lo ** -0.04
    plain_log(ax, lo_lim, hi_lim)
    for m in METHODS:
        c = curves[m]
        if m in ARMS:
            ax.plot(x, c, color=ARM_COLOR[m], lw=1.35, solid_capstyle="round", solid_joinstyle="round", zorder=5 if m == "numerical" else 4)
            ax.plot([x[-1]], [c[-1]], "o", ms=3.0, color=ARM_COLOR[m], mec="white", mew=0.5, zorder=6, clip_on=False)
        else:
            ax.plot(x, c, color=GREY, lw=0.6, ls=(0, (3.2, 1.6)) if m in GRADIENT else "-", zorder=2, solid_joinstyle="round")
            ax.plot([x[-1]], [c[-1]], "o", ms=1.7, color=GREY, mec="none", zorder=3, clip_on=False)
    # names: one per curve at the height of its endpoint, moved apart where endpoints are close
    fig = ax.figure; w = ax.get_position().width * fig.get_size_inches()[0]; h = ax.get_position().height * fig.get_size_inches()[1]
    frac = lambda v: (np.log(v) - np.log(lo_lim)) / (np.log(hi_lim) - np.log(lo_lim))
    ends = np.array([frac(curves[m][-1]) for m in METHODS])
    ys = spread(ends, (label_size * 1.22 / 72) / h, 0.015, 0.985)
    x0, x1, x2 = 1 + 0.035 / w, 1 + 0.13 / w, 1 + 0.155 / w
    for m, ye, yl in zip(METHODS, ends, ys):
        ax.plot([x0, x1], [ye, yl], color=GREY_L, lw=0.4, transform=ax.transAxes, clip_on=False, solid_capstyle="round", zorder=1)
        ax.text(x2, yl, SHORT[m], transform=ax.transAxes, fontsize=label_size, color=INK if m in ARMS else INK2, ha="left", va="center")
    return lo_lim, hi_lim
