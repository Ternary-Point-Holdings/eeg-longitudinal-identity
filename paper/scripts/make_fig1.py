"""Figure 1: which recordings are compared (a), and when each cohort was recorded (b).

Panel (a) is a schematic: its traces are synthetic. Panel (b) uses the real retest intervals on a log time axis.
"""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon

OUT = Path(__file__).resolve().parent.parent / "figures"
mpl.rcParams.update({"font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
NAVY, TEAL, CORAL = "#1D4E89", "#00798C", "#D1495B"
INK, SOFT, LINE = "#1F2933", "#6B7785", "#C9D1DA"
W, H = 6.5, 4.25
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
rng = np.random.default_rng(4)


def text(x, y, s, **k): return ax.text(x, y, s, **{"ha": "center", "va": "center", "color": INK, **k})


def head(x, y, r, shift, col):
    """Head from above with an electrode cap; `shift` moves the cap a little, as re-application does."""
    ax.add_patch(Polygon([(x - .15 * r, y + .97 * r), (x, y + 1.2 * r), (x + .15 * r, y + .97 * r)], closed=False, fill=False, ec=INK, lw=.8, joinstyle="round"))
    for s in (-1, 1): ax.add_patch(Ellipse((x + s * 1.04 * r, y), .17 * r, .42 * r, fc="white", ec=INK, lw=.8))
    ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=.8, zorder=2))
    a, dx, dy = shift
    pts = [(0, 0)] + [(.4 * np.cos(t), .4 * np.sin(t)) for t in np.arange(6) * np.pi / 3] + [(.75 * np.cos(t), .75 * np.sin(t)) for t in np.arange(12) * np.pi / 6 + .26]
    for px, py in pts:
        qx, qy = px * np.cos(a) - py * np.sin(a) + dx, px * np.sin(a) + py * np.cos(a) + dy
        ax.add_patch(Circle((x + r * qx, y + r * qy), .068 * r, fc=col, ec="none", zorder=3))


def trace(n, f):
    t = np.linspace(0, 1, n); e = np.convolve(rng.normal(size=n), np.hanning(n // 6), "same"); e = .35 + .65 * (e - e.min()) / np.ptp(e)
    s = np.convolve(rng.normal(size=n), np.hanning(9), "same")
    return e * np.sin(2 * np.pi * f * t + rng.uniform(0, 6) + .7 * np.cumsum(rng.normal(size=n)) / np.sqrt(n)) + .28 * s / s.std()


def card(x, w, col, lab, sub, shift):
    y, h = 2.60, .66
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.06", fc="#F7F9FB", ec=LINE, lw=.8))
    for k in range(4):
        n = int(260 * w); ax.plot(np.linspace(x + .08, x + w - .08, n), y + h * (.16 + .225 * k) + .042 * trace(n, 14 * w), color=col, lw=.6, solid_joinstyle="round")
    c = x + w / 2; head(c - .62, 2.31, .15, shift, col)
    text(c - .36, 2.38, lab, ha="left", fontsize=9); text(c - .36, 2.22, sub, ha="left", fontsize=7.8, color=SOFT)


def link(x0, x1, y0, y, lab, col, above=False, at=None):
    r = .07; p = mpl.path.Path; c = [(x0, y0), (x0, y - r), (x0, y), (x0 + r, y), (x1 - r, y), (x1, y), (x1, y - r), (x1, y0)]
    ax.add_patch(mpl.patches.PathPatch(p(c, [p.MOVETO, p.LINETO, p.CURVE3, p.CURVE3, p.LINETO, p.CURVE3, p.CURVE3, p.LINETO]), fc="none", ec=col, lw=1.2, capstyle="round"))
    for x in (x0, x1): ax.plot(x, y0, "o", ms=3, color=col)
    text(at or (x0 + x1) / 2, y + (.10 if above else 0), lab, color=col, fontsize=9, **({} if above else {"bbox": dict(fc="white", ec="none", pad=1.8)}))


# (a) ------------------------------------------------------------------------------------------------
text(.05, 4.14, "(a)", ha="left", fontsize=10)
card(.32, 1.72, NAVY, "Recording 1", "first visit", (0, 0, 0))
card(2.42, 1.42, TEAL, "Recording 2", "same day", (0, 0, 0))
card(4.86, 1.42, CORAL, "Recording 3", "later visit", (.2, .06, .05))
ax.plot([1.18] * 2, [2.62, 3.24], color=INK, lw=.8, ls=(0, (3, 2)))
link(.86, 1.60, 3.33, 3.47, "within recording", NAVY, above=True)
link(.62, 2.92, 3.33, 3.77, "same day", TEAL)
link(.44, 5.57, 3.33, 4.04, "across visits", CORAL, at=4.45)
ax.plot([3.34] * 2, [3.33, 4.04], color=CORAL, lw=1.2, zorder=1); ax.plot(3.34, 3.33, "o", ms=3, color=CORAL)   # either first-day recording vs. the later visit
ax.annotate("", (4.80, 2.93), (3.90, 2.93), arrowprops=dict(arrowstyle="-|>,head_width=.14,head_length=.28", color=SOFT, lw=.8, ls=(0, (3, 2)), shrinkA=0, shrinkB=0))
text(4.34, 3.10, "1 month to 5 years", fontsize=7.8, color=SOFT); text(4.34, 2.79, "cap taken off", fontsize=7.8, color=SOFT)

# (b) ------------------------------------------------------------------------------------------------
text(.05, 1.93, "(b)", ha="left", fontsize=10)
DAY = 24; MONTH = 30.44 * DAY; YEAR = 365.25 * DAY
X0, XA, XB = 2.62, 2.98, 6.28                                    # first recording; start and end of the log axis
lo, hi = np.log10(1), np.log10(8 * YEAR)
pos = lambda h: XA + (np.log10(h) - lo) / (hi - lo) * (XB - XA)
rows = [("Dortmund", "Germany", "208", [2, 5.17 * YEAR]), ("SWU", "China", "60", [1.5, 30 * DAY]),
        ("ds007176", "Colombia", "45", [7.2 * MONTH, 14.4 * MONTH, 21.6 * MONTH]), ("COG-BCI", "France", "29", [1.2, 7 * DAY, 14 * DAY])]
top, step, base = 1.50, .27, .46
for x, s, a in ((.32, "Dataset", "left"), (1.13, "Country", "left"), (2.10, "People", "right")): text(x, 1.77, s, ha=a, fontsize=8, color=SOFT)
split = pos(DAY)
for a, b, c, s in ((XA - .06, split - .02, TEAL, "same day"), (split + .02, XB, CORAL, "later visits")):
    ax.add_patch(FancyBboxPatch((a, base + .06), b - a, 1.14, boxstyle="round,pad=0,rounding_size=.05", fc=c, ec="none", alpha=.075)); text((a + b) / 2, 1.77, s, color=c, fontsize=8.5)
text(X0, 1.77, "first", color=NAVY, fontsize=8.5)
for k, (n, m, num, v) in enumerate(rows):
    y = top - step * k; text(.32, y, n, ha="left"); text(1.13, y, m, ha="left"); text(2.10, y, num, ha="right")
    ax.plot([X0, pos(v[-1])], [y, y], color="#9AA5B1", lw=1.1, zorder=1, solid_capstyle="round")
    ax.plot(X0, y, "o", ms=6.2, mfc=NAVY, mec="white", mew=.8, zorder=3)
    for h in v: ax.plot(pos(h), y, "o", ms=6.2, mfc=TEAL if h < DAY else CORAL, mec="white", mew=.8, zorder=3)
ax.plot([XA - .06, XB], [base] * 2, color=INK, lw=.8)
for h, s in ((1, "1 h"), (DAY, "1 day"), (7 * DAY, "1 week"), (MONTH, "1 month"), (YEAR, "1 year"), (5 * YEAR, "5 years")):
    ax.plot([pos(h)] * 2, [base, base - .035], color=INK, lw=.8); text(pos(h), base - .12, s, fontsize=8)
text((XA + XB) / 2, .13, "Time since the first recording (log scale)", fontsize=8.5)
for e in ("pdf", "png"): fig.savefig(OUT / f"fig1_study_overview.{e}", dpi=300)
