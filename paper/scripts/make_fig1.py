"""Figure 1: Editorial Nature Neuroscience / Meta FAIR style conceptual overview.
Designed at EXACT physical print width (6.6 inches) so every font renders at true
typographic size (6.5-10.5 pt) in the compiled arXiv PDF with zero downscaling blur.
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

OUT = Path(r"C:\Users\opnin\eeg-identity-paper\paper\figures")
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
})

INK       = "#111827"
SLATE     = "#475569"
BORDER    = "#CBD5E1"
BG_SOFT   = "#F8FAFC"
COBALT    = "#1D4E89"
COBALT_LT = "#EEF4FA"
TEAL      = "#00798C"
TEAL_LT   = "#EBF6F8"
CORAL     = "#D1495B"
CORAL_LT  = "#FDF0F2"
OCHRE     = "#B86E14"
OCHRE_LT  = "#FEF8EB"


def rbox(ax, x, y, w, h, fc="white", ec=BORDER, lw=0.75, r=0.14, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(p)


def draw_head(ax, cx, cy, rad):
    nose = Polygon(
        [(cx - 0.16 * rad, cy + 0.94 * rad), (cx, cy + 1.15 * rad), (cx + 0.16 * rad, cy + 0.94 * rad)],
        closed=True, facecolor="#FFFFFF", edgecolor=SLATE, lw=0.85, zorder=3
    )
    ax.add_patch(nose)
    for sgn in (-1, 1):
        ear = FancyBboxPatch(
            (cx + sgn * 0.95 * rad - (0.06 if sgn > 0 else 0.12) * rad, cy - 0.17 * rad),
            0.18 * rad, 0.34 * rad, boxstyle="round,pad=0,rounding_size=0.08",
            facecolor="#FFFFFF", edgecolor=SLATE, lw=0.75, zorder=2
        )
        ax.add_patch(ear)
    ax.add_patch(Circle((cx, cy), rad, facecolor="#FFFFFF", edgecolor=INK, lw=1.0, zorder=3))
    for r_f, n in [(0.0, 1), (0.34, 6), (0.64, 12), (0.85, 16)]:
        for k in range(n):
            th = 2 * np.pi * k / n + (np.pi / 12 if r_f > 0.5 else 0)
            col = COBALT if r_f <= 0.4 else (TEAL if r_f <= 0.7 else SLATE)
            ax.add_patch(Circle((cx + r_f * rad * np.cos(th), cy + r_f * rad * np.sin(th)),
                                0.042 * rad, facecolor=col, edgecolor="none", alpha=0.85, zorder=4))


def draw_eeg(ax, x0, y0, w, h, seed, col):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 180)
    for ch in range(3):
        base = y0 + (ch + 0.5) * (h / 3.0)
        sig = (
            0.22 * np.sin(2 * np.pi * (4.5 + 0.8 * ch) * t + rng.uniform(0, 6))
            + 0.14 * np.sin(2 * np.pi * 10.5 * t + rng.uniform(0, 6))
            + 0.06 * rng.normal(size=t.size)
        )
        ax.plot(x0 + t * w, base + sig * (h / 3.2), color=col, lw=0.70, alpha=0.92, zorder=4)


def make_fig1():
    # EXACT physical print width: 6.6 in x 4.28 in (13.2 x 8.56 data units -> 1 unit = 0.5 in)
    fig = plt.figure(figsize=(6.6, 4.28), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 8.56)
    ax.set_aspect("equal")
    ax.axis("off")

    # ==========================================================================
    # TOP ROW (y = 5.05 .. 8.42): THE CORE CONCEPTUAL CONTRAST (a)
    # ==========================================================================
    ax.text(0.15, 8.38, "a", fontsize=10.5, fontweight="bold", color=INK, va="top", ha="left")
    ax.text(0.46, 8.36, "The Core Confound: Within-Recording Signature vs. Multi-Year Longitudinal Identity",
            fontsize=8.4, fontweight="bold", color=INK, va="top", ha="left")

    # Left card: Within-recording audit (confounded)
    rbox(ax, 0.15, 5.08, 6.20, 2.86, fc=CORAL_LT, ec="#EFC2C9", lw=0.8, r=0.16, z=1)
    ax.text(0.36, 7.75, "Single-Recording Audits (Confounded)",
            fontsize=7.8, fontweight="bold", color=CORAL, va="top")
    ax.text(0.36, 7.42, "Train & test windows share one cap fit, impedance & state",
            fontsize=6.5, color=SLATE, va="top")

    draw_head(ax, 0.98, 6.22, 0.55)

    rbox(ax, 1.78, 5.64, 1.88, 1.28, fc="white", ec=CORAL, lw=0.75, r=0.10, z=2)
    ax.text(2.72, 6.76, "First half (0–80 s)", fontsize=6.0, fontweight="bold", color=INK, ha="center")
    draw_eeg(ax, 1.88, 5.71, 1.68, 0.90, 11, SLATE)

    ax.annotate("", xy=(4.24, 6.26), xytext=(3.72, 6.26),
                arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.22", color=CORAL, lw=1.15))
    ax.text(3.98, 6.46, "min", fontsize=6.0, color=CORAL, fontweight="bold", ha="center")

    rbox(ax, 4.28, 5.64, 1.88, 1.28, fc="white", ec=CORAL, lw=0.75, r=0.10, z=2)
    ax.text(5.22, 6.76, "Second half (80–160 s)", fontsize=5.9, fontweight="bold", color=INK, ha="center")
    draw_eeg(ax, 4.38, 5.71, 1.68, 0.90, 12, CORAL)

    ax.text(3.25, 5.28, "Same cap & state  →  99–100% Rank-1, 0.3% EER",
            fontsize=6.3, fontweight="bold", color=CORAL, ha="center")

    # Right card: Longitudinal cross-visit audit (true test)
    rbox(ax, 6.65, 5.08, 6.40, 2.86, fc=COBALT_LT, ec="#BBD3EC", lw=0.8, r=0.16, z=1)
    ax.text(6.86, 7.75, "Longitudinal Cross-Visit Audit (True Identity)",
            fontsize=7.8, fontweight="bold", color=COBALT, va="top")
    ax.text(6.86, 7.42, "Cap removed, re-applied & re-recorded 1 month to 5 years later",
            fontsize=6.5, color=SLATE, va="top")

    draw_head(ax, 7.48, 6.22, 0.55)

    rbox(ax, 8.26, 5.64, 1.68, 1.28, fc="white", ec=COBALT, lw=0.75, r=0.10, z=2)
    ax.text(9.10, 6.76, "Visit 1", fontsize=6.2, fontweight="bold", color=COBALT, ha="center")
    draw_eeg(ax, 8.36, 5.71, 1.48, 0.90, 21, COBALT)

    ax.annotate("", xy=(11.08, 6.26), xytext=(10.02, 6.26),
                arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.22", color=COBALT, lw=1.2))
    ax.text(10.55, 6.48, "1 mo – 5 yr", fontsize=5.9, color=COBALT, fontweight="bold", ha="center")
    ax.text(10.55, 6.08, "new cap +\naging drift", fontsize=5.6, color=SLATE, ha="center", va="top")

    rbox(ax, 11.14, 5.64, 1.68, 1.28, fc="white", ec=TEAL, lw=0.85, r=0.10, z=2)
    ax.text(11.98, 6.76, "Visit 2+", fontsize=6.2, fontweight="bold", color=TEAL, ha="center")
    draw_eeg(ax, 11.24, 5.71, 1.48, 0.90, 29, TEAL)

    ax.text(9.85, 5.28, "Plain UBM: 71–75% (12–20% EER)  ·  NAP + Fusion: 93.7% (3.7%)",
            fontsize=6.1, fontweight="bold", color=COBALT, ha="center")

    # ==========================================================================
    # BOTTOM-LEFT (y = 0.22 .. 4.72): THREE COHORTS (b)
    # ==========================================================================
    ax.text(0.15, 4.74, "b", fontsize=10.5, fontweight="bold", color=INK, va="top", ha="left")
    ax.text(0.46, 4.72, "Three Independent Longitudinal Cohorts (313 Adults)",
            fontsize=8.2, fontweight="bold", color=INK, va="top", ha="left")

    cohorts = [
        ("Discovery 1 · Dortmund Vital (ds005385)",
         "Germany · N = 208 (64 ch, 50 Hz, FCz) · Age 20–70",
         [(0.0, "0 min"), (0.42, "2 h"), (1.0, "5.2 yr")],
         COBALT, 3.06),
        ("Discovery 2 · Southwest Univ. (ds004148)",
         "China · N = 60 (61 ch, 50 Hz, FCz) · EC/EO + 3 tasks",
         [(0.0, "0 min"), (0.42, "90 min"), (1.0, "30 d")],
         SLATE, 1.64),
        ("Pre-Specified Holdout · Henao (ds007176)",
         "Colombia · N = 45 (39 multi-visit, 58 ch, 60 Hz, M2) · Local SHA-256",
         [(0.0, "V0"), (0.33, "~7 mo"), (0.67, "~14 mo"), (1.0, "~21 mo")],
         TEAL, 0.22),
    ]
    for title, meta, ticks, col, yb in cohorts:
        fc = TEAL_LT if col == TEAL else BG_SOFT
        ec = TEAL if col == TEAL else BORDER
        rbox(ax, 0.15, yb, 6.20, 1.22, fc=fc, ec=ec, lw=0.85 if col == TEAL else 0.7, r=0.14, z=1)
        ax.text(0.36, yb + 1.07, title, fontsize=7.2, fontweight="bold", color=col, va="top")
        ax.text(0.36, yb + 0.77, meta, fontsize=6.2, color=SLATE, va="top")
        lx0, lx1, ly = 0.50, 6.00, yb + 0.36
        ax.plot([lx0, lx1], [ly, ly], color=col, lw=1.25, alpha=0.65, zorder=2)
        for frac, tlab in ticks:
            tx = lx0 + frac * (lx1 - lx0)
            ax.scatter([tx], [ly], s=20, color=col, edgecolor="white", lw=0.7, zorder=4)
            ax.text(tx, ly - 0.13, tlab, fontsize=6.0, fontweight="bold", color=INK, ha="center", va="top")

    # ==========================================================================
    # BOTTOM-RIGHT (y = 0.22 .. 4.72): EVALUATION PIPELINE (c)
    # ==========================================================================
    ax.text(6.65, 4.74, "c", fontsize=10.5, fontweight="bold", color=INK, va="top", ha="left")
    ax.text(6.96, 4.72, "Leak-Free Representation, Calibration & Fusion Audit",
            fontsize=8.2, fontweight="bold", color=INK, va="top", ha="left")

    steps = [
        ("1. Frozen Representations (zero fine-tuning)",
         "4 EEG FMs: Meta UBM (Tiny/Small/Base), LaBraM, CBraMod, REVE\n+ Random-weights twins · Classical Band Power, Connectivity & Phase",
         COBALT, COBALT_LT, 3.06),
        ("2. Disjoint Subspace Calibration (training subjects only)",
         "Plain cosine · Unsupervised All-but-the-Top (pca20) · 20-D NAP\nExact ambient thin-SVD WCCN (fixes PCA trap) · 8 s window probe",
         OCHRE, OCHRE_LT, 1.64),
        ("3. Complementary Fusion & Confirmatory Validation",
         "Zero-parameter 50/50 fusion (UBM + Phase): beats both in 6/6 cells\nBiometric-zoo forensics · Group decoding · 6/8 pre-specified confirmed",
         TEAL, TEAL_LT, 0.22),
    ]
    for idx, (stitle, sdesc, col, fc, yb) in enumerate(steps):
        rbox(ax, 6.65, yb, 6.40, 1.22, fc=fc, ec=col, lw=0.78, r=0.14, z=1)
        rbox(ax, 6.73, yb + 0.14, 0.08, 0.94, fc=col, ec="none", lw=0, r=0.04, z=2)
        ax.text(6.98, yb + 1.07, stitle, fontsize=7.2, fontweight="bold", color=col, va="top")
        ax.text(6.98, yb + 0.75, sdesc, fontsize=6.1, color=INK, va="top", linespacing=1.34)
        if idx < 2:
            ax.annotate("", xy=(9.85, yb - 0.18), xytext=(9.85, yb),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.20", color=SLATE, lw=0.95))

    fig.savefig(OUT / "fig1_study_overview.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "fig1_study_overview.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved polished fig1_study_overview.{pdf,png}")


if __name__ == "__main__":
    make_fig1()
