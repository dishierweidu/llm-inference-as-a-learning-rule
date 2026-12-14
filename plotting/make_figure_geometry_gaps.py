"""Figure: output-matched coordinate diagnostics (Section 5.2).

(a) split of the cumulative gap to the best coordinate optimum into its coordinate and within-coordinate parts, for
all single-coordinate states, without the three largest severe regressions, and for the actions that do not raise
the loss; (b) contributions to the within-coordinate gap.

Usage: python make_figure_geometry_gaps.py <supplement dir> <output pdf>
"""
import json
import figure_style as fs

SUPPLEMENT, OUT = fs.setup()
R = json.load(open(SUPPLEMENT / "reported_values.json"))["s07_geometry"]
g = lambda k: float(R[k])
groups = [("all single-coordinate actions", g("Section 5.2 | coordinate component of the cumulative gap (%)"), g("Section 5.2 | within-coordinate component (%)")),
          ("without the three largest\nsevere regressions", g("Section 5.2 | coordinate share excluding the three severe events (%)"), g("Figure 10 | within-coordinate share excluding them (%)")),
          ("actions that do not\nraise the loss", g("Section 5.2 | coordinate share among the other actions (%)"), g("Figure 10 | within-coordinate share among the other actions (%)"))]
names = [k.split(" is ", 1)[1] for k in R if k.startswith("Figure 10 | severe single-coordinate event") and " is " in k]
shares = [g(f"Figure 10 | severe single-coordinate event {i}: share of the within-coordinate gap (%)") for i in (1, 2, 3)]
other = g("Figure 10 | all other states (%)"); n_states = int(R["Section 5.2 | single-coordinate states in the diagnostic"])
fig = fs.figure(2.05)
ax = fs.axes(fig, 1.62, 0.42, 1.75, 1.25, grid=None)
for i, (name, cg, sg) in enumerate(groups):
    yy = 2 - i
    ax.barh(yy, cg, height=0.5, color=fs.TEAL, lw=0); ax.barh(yy, sg, left=cg, height=0.5, color=fs.GREY_L, lw=0)
    if cg > 12: ax.text(cg / 2, yy, f"{cg:.0f}%", fontsize=fs.FS, color="white", ha="center", va="center")
    if sg > 12: ax.text(cg + sg / 2, yy, f"{sg:.0f}%", fontsize=fs.FS, color=fs.INK, ha="center", va="center")
ax.set_yticks([2, 1, 0]); ax.set_yticklabels([g_[0] for g_ in groups]); ax.tick_params(axis="y", length=0, pad=4)
ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.spines["left"].set_visible(False)
fs.label(ax, x="share of the cumulative gap (%)"); fs.head(ax, "a", "", x=-0.92, dy=0.16)
fs.swatch(ax, -0.86, 1.13, "choice of coordinate", fs.TEAL, kind="box"); fs.swatch(ax, 0.02, 1.13, "step within the coordinate", fs.GREY_L, kind="box")
bx = fs.axes(fig, 4.72, 0.42, 1.25, 1.25, grid=None)
labels = [n.replace("Ledger+5", "Ledger+5").replace(" T=", ", reply ") for n in names] + [f"all other {n_states - 3:,} states"]
vals = shares + [other]
for i, (lab, v) in enumerate(zip(labels, vals)):
    yy = len(vals) - 1 - i
    bx.barh(yy, v, height=0.5, color=fs.ORANGE if i < 3 else fs.GREY_L, lw=0); bx.text(v + 2.5, yy, f"{v:.1f}%", fontsize=fs.FS, color=fs.INK, va="center")
bx.set_yticks(range(len(vals))[::-1]); bx.set_yticklabels(labels); bx.tick_params(axis="y", length=0, pad=4)
bx.set_xlim(0, 125); bx.set_xticks([0, 50, 100]); bx.spines["bottom"].set_bounds(0, 100); bx.spines["left"].set_visible(False)
fs.label(bx, x="share of the within-coordinate gap (%)"); fs.head(bx, "b", "", x=-1.10, dy=0.16)
fs.save(fig, OUT)
