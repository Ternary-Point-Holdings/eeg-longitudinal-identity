"""Figure 8: a within-visit clock learned in one laboratory, read in two others. Uses clock_figure_data.json (from clock_numbers.py)."""
import json
from pathlib import Path
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "figures"; R = json.loads((HERE / "clock_figure_data.json").read_text())
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7.6, "axes.titlesize": 8.2, "axes.titleweight": "bold",
    "axes.labelsize": 7.6, "axes.labelcolor": "#1E293B", "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "legend.fontsize": 6.5, "axes.edgecolor": "#475569", "axes.linewidth": .65,
    "xtick.color": "#334155", "ytick.color": "#334155", "xtick.major.width": .65, "ytick.major.width": .65, "xtick.major.size": 3, "ytick.major.size": 3, "text.color": "#111827",
    "pdf.fonttype": 42, "ps.fonttype": 42})
INK, SLATE, MUTED, GRID = "#111827", "#475569", "#94A3B8", "#ECEFF3"; TEAL, CORAL = "#00798C", "#D1495B"
COL = {"ubm_base": "#1D4E89", "labram": "#6B4E71", "cbramod": "#C87D20", "reve": "#9E2A5B"}; NAME = {"ubm_base": "Meta UBM", "labram": "LaBraM", "cbramod": "CBraMod", "reve": "REVE"}
def clean(ax, axis):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis=axis, color=GRID, lw=.6, zorder=0); ax.set_axisbelow(True)
fig = plt.figure(figsize=(6.6, 4.1), dpi=300); gs = GridSpec(2, 2, width_ratios=[1.18, 1], hspace=.72, wspace=.36, figure=fig)
ax = fig.add_subplot(gs[:, 0]); clean(ax, "x"); y = 0; T, L = [], []
rows = [("SWU: 90 min vs. start", "swu S2>S1 "), ("SWU: 90 min vs. 1 month later", "swu S2>S3 "), ("COG-BCI: end vs. start (new cohort)", "cog ")]
for lab, k in rows:
    ax.text(26, y, lab, fontsize=7, fontweight="bold", va="center", color=INK, bbox=dict(fc="white", ec="none", pad=1.2), zorder=5); y += 1
    for m in ["four", *COL]:
        v, lo, hi = R[k + m]; c = COL.get(m, TEAL); f = m == "four"
        ax.plot([lo, hi], [y, y], color=c, lw=2.4 if f else 1.4, solid_capstyle="butt", zorder=3); ax.plot(v, y, "D" if f else "o", color=c, ms=5.4 if f else 4.2, mec="white", mew=.6, zorder=4)
        ax.text(101, y, f"{v:.1f}", fontsize=6.6, va="center", fontweight="bold" if f else "normal", color=c); T.append(y); L.append("Mean of four" if f else NAME[m]); y += 1
    y += .35
y -= .35
for m, lab in (("loudness", "Loudness"), ("bp_fcz", "Head-average power"), ("band_power", "Band Power"), ("connectivity", "Connectivity"), ("coherence", "Phase Coherency")):
    v, lo, hi = R["cog " + m]; ax.plot([lo, hi], [y, y], color=MUTED, lw=1.4, solid_capstyle="butt", zorder=3); ax.plot(v, y, "s", color="white", mec=SLATE, mew=.9, ms=3.8, zorder=4)
    ax.text(101, y, f"{v:.1f}", fontsize=6.6, va="center", color=SLATE); T.append(y); L.append(lab); y += 1
ax.axvline(50, color=SLATE, lw=.8, ls=(0, (4, 2)), zorder=2); ax.set_yticks(T, L); ax.set_ylim(y - .4, -.7); ax.set_xlim(25, 100); ax.set_xticks([40, 50, 60, 70, 80, 90, 100])
ax.set_xlabel("First-named recording read as later (%)"); ax.set_title("Dortmund direction, other laboratories", loc="left", pad=6); ax.text(-.42, 1.045, "a", transform=ax.transAxes, fontsize=10.2, fontweight="bold", va="top")
ax = fig.add_subplot(gs[0, 1]); clean(ax, "y"); c = R["position curve"]; X = [q[0] for q in c]
ax.fill_between(X, [q[2] for q in c], [q[3] for q in c], color=TEAL, alpha=.15, lw=0); ax.plot(X, [q[1] for q in c], "-o", color=TEAL, lw=1.6, ms=4.2, mec="white", mew=.6); ax.axhline(0, color=SLATE, lw=.7)
ax.set_xticks(X); ax.set_xlabel("Position of the task in the session"); ax.set_ylabel("Clock reading (SD)"); ax.set_title("Follows task position (exploratory)", loc="left", pad=6); ax.text(-.25, 1.17, "b", transform=ax.transAxes, fontsize=10.2, fontweight="bold", va="top")
ax = fig.add_subplot(gs[1, 1]); clean(ax, "y")
for g, k in enumerate(("bench swu ", "bench cog ")):
    for j, m in enumerate(["PRIMARY 4 pretrained", *COL]):
        v, lo, hi = R[k + m]["overstatement"]; x = g * 6.2 + j; f = j == 0; cc = COL.get(m, TEAL); ax.plot([x, x], [lo, hi], color=cc, lw=2.4 if f else 1.4, solid_capstyle="butt", zorder=3); ax.plot(x, v, "D" if f else "o", color=cc, ms=5.4 if f else 4.2, mec="white", mew=.6, zorder=4)
ax.axhline(0, color=SLATE, lw=.7); ax.axhline(5, color=CORAL, lw=.9, ls=(0, (4, 2))); ax.text(11.0, 5.15, "pre-set bar (5)", fontsize=6.2, color=CORAL, ha="right", va="bottom"); ax.set_xticks([2, 8.2], ["SWU\n(90 min apart)", "COG-BCI\n(same session)"]); ax.set_yticks([0, 2, 4, 6, 8]); ax.set_ylim(-1.5, 8.6); ax.set_xlim(-.7, 11.2)
ax.set_ylabel("Fixed $-$ balanced (pts)"); ax.set_title("Cost to task decoding", loc="left", pad=6); ax.text(-.25, 1.20, "c", transform=ax.transAxes, fontsize=10.2, fontweight="bold", va="top")
for e in ("pdf", "png"): fig.savefig(OUT / f"fig8_visit_clock.{e}", dpi=300, bbox_inches="tight", pad_inches=.04)
