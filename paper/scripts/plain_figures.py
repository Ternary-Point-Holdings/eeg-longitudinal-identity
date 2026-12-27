"""Redraw every data figure in a plain journal style.

Runs the existing figure scripts unchanged (same data, same values) and restyles each figure just before it is saved:
Times text, normal weight, neutral panel titles, no call-outs or shaded bands. Figure 1 is drawn by make_fig1.py.
"""
import runpy, sys
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FixedFormatter, FuncFormatter

HERE = Path(__file__).resolve().parent
TITLES = {
    "Open-set verification collapse (EC)": "Verification error",
    "2026 window probe collapse (Dortmund)": "8-s window classification",
    "Within-rec vs. 5-yr rank (Dortmund EC)": "Within-recording vs. 5-year Rank-1",
    "Within-rec rank agreement is weak": "Rank agreement across methods",
    "PCA bottleneck vs. exact ambient WCCN & NAP": "Calibration method",
    "Anisotropy vs. session drift": "Plain, pca20 and NAP",
    "20-D subspace overlap & fraction of unseen 5-year drift variance captured (Dortmund EC)": "Subspace overlap and share of 5-year drift variance",
    "Zero-parameter 50/50 fusion outperforms both constituents across all three cohorts": "Score fusion",
    "Per-person ρ": "Per-person ρ",
    "Complementary per-person errors": "Per-person accuracy",
    "Biometric-zoo error concentration": "Concentration of errors",
    "Pretraining vs. random-weights twins": "Pretrained vs. random weights",
    "Layer depth profiles (Dortmund EC)": "Layer depth",
    "Group decoding stays 5-year stable while individual matching collapses": "Group decoding and individual matching",
    "Removing sub-0.5 Hz slow drift lifts every broadband model (exact 0.0 control on 8–30 Hz phase)": "Effect of a higher high-pass cutoff",
    "Synthetic perturbation paradox": "Synthetic perturbations",
    "Gallery bias vs. true sex gap (EO)": "Male minus female accuracy",
    "Pre-specified confirmatory scorecard on ds007176 (locally frozen)": "Pre-specified hypotheses",
    "Untouched 3rd-cohort leaderboard": "Rank-1 by method",
    "Same 24 people (H3)": "Change over visits",
    "pca20 helps pretrained vs. random twins": "Gain from pca20",
    "2-hr fatigue vs. 5-yr match (all 6 _mean)": "2-hour vs. 5-year matching",
    "Dortmund state & Visit-1-vs-2 shift": "State and visit decoding",
    "Exploratory REVE depth divergence": "REVE depth",
    "Dortmund direction, other laboratories": "Transfer to other laboratories",
    "Follows task position (exploratory)": "Reading by task position",
    "Cost to task decoding": "Effect on task decoding",
}
DROP = ("UBM: 0.3%", "Ceiling", "REVE #1", "Worst 20%", "Individual ID", "Group-level decoding", "Full-space", "PCA\nartifact", "PCA artifact",
        "REVE mid-depth", "High-D", "Compact", "Matched 0.3", "Dortmund only")
SWAP = [("CONFIRMED", "confirmed"), ("Not conf.", "not confirmed"), (">>", ">"), ("BOTH", "both"), ("Same-day / same cap", "Same day (2 h)"), ("ds3", "ds007176"), ("vs. plain XV", "vs. plain"),
        ("vs. calibrated XV", "vs. calibrated"), ("(fatigue)", ""), ("50/50 Fusion (zero tuned weights)", "Equal-weight fusion"), ("CBraM ", "CBraMod "), ("BandP", "Band Power"),
        ("Same-day ~ ", "Same-day vs. "), ("Identical random twin", "Random weights"), ("Random twin", "Random weights"), ("  ·  ", ", "), (" · ", ", ")]
orig = Figure.savefig
DUMP = "--dump" in sys.argv


def lum(c): r, g, b = to_rgb(c); return .3 * r + .59 * g + .11 * b


def plain(fig):
    if getattr(fig, "_plain", False): return
    fig._plain = True
    titles = {id(t) for ax in fig.axes for t in (ax.title, ax._left_title, ax._right_title)}
    for t in fig.findobj(Text):
        s = t.get_text()
        if not s: continue
        if DUMP: print(repr(s))
        t.set_fontfamily("Times New Roman"); t.set_fontweight("normal"); t.set_fontsize(t.get_fontsize() + (.5 if t.get_fontsize() > 6.5 else .2))
        if lum(t.get_color()) < .8: t.set_color("black")
        if id(t) in titles:
            t.set_text(TITLES.get(s, s))
            if s not in TITLES: print("untranslated title:", s)
            t.set_fontsize(9)
        elif len(s) == 1 and s in "abcd": t.set_text(f"({s})"); t.set_fontsize(9.5)
        elif s.startswith(DROP) and not any(t in ax.get_xticklabels() for ax in fig.axes): t.set_visible(False); t.set_text("") if not isinstance(t, Annotation) else None
        else:
            for a, b in SWAP: s = s.replace(a, b)
            t.set_text(s)
            if s == "UBM-B": t.xyann = (-36, -2)
            if s == "REVE*" and isinstance(t, Annotation): t.xyann = (-8, -15)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):                     # fixed tick labels live in the formatter
            f = axis.get_major_formatter()
            if isinstance(f, FixedFormatter):
                for a, b in SWAP: f.seq = [x.replace(a, b) for x in f.seq]
            elif isinstance(f, FuncFormatter) and getattr(f.func, "args", None) and isinstance(f.func.args[0], dict):
                d = f.func.args[0]                             # set_ticks + set_ticklabels keeps a {position: label} dict
                for k in d:
                    for a, b in SWAP: d[k] = d[k].replace(a, b)
        for p in ax.patches:                                  # shaded bands
            a = p.get_alpha(); fc = p.get_facecolor()
            if p.get_zorder() <= 1 and lum(fc[:3]) > .88 and (a is None or a <= 1) and p.get_extents().height > .95 * ax.bbox.height: p.set_visible(False)
        for sp in ax.spines.values(): sp.set_linewidth(.7); sp.set_edgecolor("black")
        ax.tick_params(width=.7, color="black", labelcolor="black", labelfontfamily="Times New Roman")
        if any(t.get_text() == "ds007176\nEC" for t in ax.get_xticklabels()): ax.tick_params(axis="x", labelsize=5.9)


def savefig(self, *a, **k): plain(self); return orig(self, *a, **k)


Figure.savefig = savefig
mpl.rcParams["mathtext.fontset"] = "stix"
for s in ("make_figs_2_3_4", "make_figs_5_6_7", "make_fig_mechanisms", "make_fig8_clock"):
    argv, sys.argv = sys.argv, [s]
    runpy.run_path(str(HERE / f"{s}.py"), run_name="__main__"); sys.argv = argv; plt.close("all")
