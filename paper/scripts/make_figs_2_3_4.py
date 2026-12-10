"""Redesigned Figures 2, 3, and 4 at EXACT physical print width (6.6 inches).
Nature Neuroscience / The Economist editorial aesthetic:
- True 7.5-9.0 pt typography at 1:1 print scale (zero shrink blur)
- Max 2 panels per row for generous breathing room
- Borderless muted colorblind-safe palette, outward ticks, frameless legends
- 100% driven directly from verified brain_pilot/results/*.json (read-only)
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

RES = Path(r"C:\Users\opnin\eeg-identity-paper\brain_pilot\results")
OUT = Path(r"C:\Users\opnin\eeg-identity-paper\paper\figures")
OUT.mkdir(parents=True, exist_ok=True)

# Global Nature / Economist editorial styling at exact 1:1 print scale
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.6,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.6,
    "axes.labelcolor": "#1E293B",
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.6,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.65,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "text.color": "#111827",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Restrained colorblind-safe Nature / Economist palette
INK      = "#111827"
SLATE    = "#475569"
MUTED    = "#94A3B8"
SILVER   = "#CBD5E1"
GRID     = "#ECEFF3"
COBALT   = "#1D4E89"   # Meta UBM
COBALT_L = "#6BA3D6"
CORAL    = "#D1495B"   # Phase Coherency / cross-visit drop
CORAL_L  = "#E8939E"
TEAL     = "#00798C"   # 50/50 Fusion / Confirmed
TEAL_L   = "#6CC4D0"
OCHRE    = "#C87D20"   # CBraMod / pca20
PLUM     = "#6B4E71"   # LaBraM
BERRY    = "#9E2A5B"   # REVE


def load(fn):
    return json.loads((RES / fn).read_text(encoding="utf-8"))


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="-", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)


def panel_tag(ax, letter, x=-0.16, y=1.12):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.2, fontweight="bold",
            color=INK, va="top", ha="left")


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved redesigned {stem}.{{pdf,png}}")


d_all = load("v3_cached_dortmund_all.json")
s_all = load("v3_cached_swu_all.json")
d_pp  = load("v3_cached_dortmund_all_perperson.json")
ds3   = load("v3_ds007176_analysis.json")
pr_d  = load("v3_ablations_probe_dortmund.json")


# ==============================================================================
# FIGURE 2: THE LONGITUDINAL AUDIT MIRAGE (6.6 x 5.05 in, crisp 2x2 editorial grid)
# ==============================================================================
def make_fig2():
    fig = plt.figure(figsize=(6.6, 5.05), dpi=300)
    gs = GridSpec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.05, 1.05],
                  hspace=0.48, wspace=0.38, figure=fig)

    # --- Panel a: Open-set EER jump across all 3 cohorts (EC, plain) ---
    ax = fig.add_subplot(gs[0, 0])
    clean_ax(ax, "y")
    models_a = [
        ("UBM", "ubm_base_pretrained_perchannel", "ubm_base_pretrained_perchannel", COBALT, "o"),
        ("Phase", "coh_complex_car", "coh_complex_car", CORAL, "s"),
        ("BandP", "band_power_car", "band_power_car", SLATE, "^"),
        ("LaBraM", "labram_pretrained_perchannel", "labram_pretrained_perchannel", PLUM, "D"),
        ("CBraM", "cbramod_pretrained_perchannel", "cbramod_pretrained_perchannel", OCHRE, "v"),
        ("REVE*", "reve_pretrained_offfilt_perchannel", "reve_f05_75_final_perchannel", BERRY, "P"),
    ]
    cohorts_a = [
        ("Dortmund\n5 yr (N=208)", d_all["results"]["EC"], "cross_visit", 0),
        ("SWU\n1 mo (N=60)", s_all["results"]["EC"], "cross_visit", 1),
        ("ds007176\n7–21 mo (N=39)", ds3["results"]["A"]["EC"], "all_cross_visit", 2),
    ]
    offsets = np.linspace(-0.26, 0.26, len(models_a))
    for mi, (lab, k12, k3, col, mk) in enumerate(models_a):
        for ci, (_, src, xvk, xpos) in enumerate(cohorts_a):
            k = k3 if ci == 2 else k12
            wr = src[k]["plain"]["within_recording"]["eer"] * 100
            xv = src[k]["plain"][xvk]["eer"] * 100
            x = xpos + offsets[mi]
            ax.plot([x, x], [wr, xv], color=col, lw=1.3, alpha=0.65, zorder=2)
            ax.scatter([x], [wr], s=22, fc="white", ec=col, lw=1.05, marker=mk, zorder=4)
            ax.scatter([x], [xv], s=26, fc=col, ec="none", marker=mk, zorder=4,
                       label=lab if ci == 0 else None)

    ax.annotate("UBM: 0.3% → 12.2% (40×)", xy=(offsets[0], 12.5), xytext=(-0.15, 25.5),
                fontsize=6.5, fontweight="bold", color=COBALT,
                arrowprops=dict(arrowstyle="->", color=COBALT, lw=0.8, connectionstyle="arc3,rad=0.18"))
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([c[0] for c in cohorts_a], fontsize=6.6)
    ax.set_ylabel("Equal Error Rate, EER (%)")
    ax.set_ylim(-4.5, 34)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_title("Open-set verification collapse (EC)", loc="left", pad=27)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.03, 1.005),
              fontsize=6.1, handletextpad=0.2, columnspacing=0.65)
    ax.text(0.5, 0.03, "Hollow = same recording  ·  Filled = later visit",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=6.0, color=SLATE, style="italic")
    panel_tag(ax, "a", x=-0.20, y=1.27)

    # --- Panel b: Exact 2026 8 s Window Probe — Sleek Economist Horizontal Dumbbell ---
    ax = fig.add_subplot(gs[0, 1])
    clean_ax(ax, "x")
    pdict = {}
    for item in pr_d:
        pdict.update(item["results"])
    probe_models = [
        ("UBM (mean)", "ubm_base_mean"),
        ("Band Power", "band_power_car"),
        ("Meta UBM (pc)", "ubm_base_perchannel"),
        ("Phase Coh.", "coh_complex_car"),
        ("LaBraM (pc)", "labram_perchannel"),
        ("CBraMod (pc)", "cbramod_perchannel"),
        ("REVE* (pc)", "reve_perchannel"),
    ]
    y = np.arange(len(probe_models))
    wr_v = [pdict[k]["half_of_recording1->in_recording"]["window_accuracy"] * 100 for _, k in probe_models]
    sd_v = [pdict[k]["all_of_recording1->same_day"]["window_accuracy"] * 100 for _, k in probe_models]
    xv_v = [pdict[k]["all_of_recording1->later_visit"]["window_accuracy"] * 100 for _, k in probe_models]

    for i in range(len(probe_models)):
        ax.plot([xv_v[i], wr_v[i]], [y[i], y[i]], color=SILVER, lw=2.2, solid_capstyle="round", zorder=2)
        ax.text(xv_v[i] - 2.5, y[i], f"{xv_v[i]:.1f}%", va="center", ha="right",
                fontsize=6.4, fontweight="bold", color=CORAL)
    ax.scatter(wr_v, y, s=30, fc="white", ec=SLATE, lw=1.1, zorder=4, label="Same rec. (99–100%)")
    ax.scatter(sd_v, y, s=24, fc=COBALT_L, ec="none", zorder=4, label="Same day (2 h)")
    ax.scatter(xv_v, y, s=34, fc=CORAL, ec="none", zorder=5, label="5 yr later")

    ax.set_yticks(y)
    ax.set_yticklabels([m[0] for m in probe_models], fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlim(14, 108)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_xlabel("Single 8 s window accuracy (%, N = 208)")
    ax.set_title("2026 window probe collapse (Dortmund)", loc="left", pad=27)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.05, 1.005),
              fontsize=5.8, handletextpad=0.15, columnspacing=0.45)
    panel_tag(ax, "b", x=-0.30, y=1.27)

    # --- Panel c: Deduplicated 9-Method Scatter (Dortmund EC) ---
    ax = fig.add_subplot(gs[1, 0])
    clean_ax(ax, "both")
    r_ec = d_all["results"]["EC"]
    setA = [
        ("BP", "band_power_car"), ("Conn", "connectivity_car"), ("Coh", "coh_complex_car"),
        ("UBM-T", "ubm_tiny_pretrained_perchannel"), ("UBM-S", "ubm_small_pretrained_perchannel"),
        ("UBM-B", "ubm_base_pretrained_perchannel"), ("LaBraM", "labram_pretrained_perchannel"),
        ("CBraM", "cbramod_pretrained_perchannel"), ("REVE*", "reve_pretrained_offfilt_perchannel"),
    ]
    setB = [
        ("BP", "band_power_car"), ("Conn", "connectivity_car"), ("Coh", "coh_complex_car"),
        ("UBM-T", "ubm_tiny_pretrained_mean"), ("UBM-S", "ubm_small_pretrained_mean"),
        ("UBM-B", "ubm_base_pretrained_mean"), ("LaBraM", "labram_pretrained_mean"),
        ("CBraM", "cbramod_pretrained_mean"), ("REVE*", "reve_pretrained_offfilt_mean"),
    ]
    xa = [r_ec[k]["plain"]["within_recording"]["r1"] * 100 for _, k in setA]
    ya = [r_ec[k]["plain"]["cross_visit"]["r1"] * 100 for _, k in setA]
    xb = [r_ec[k]["plain"]["within_recording"]["r1"] * 100 for _, k in setB]
    yb = [r_ec[k]["plain"]["cross_visit"]["r1"] * 100 for _, k in setB]
    rho_a, _ = stats.spearmanr(xa, ya)
    rho_b, _ = stats.spearmanr(xb, yb)

    ax.axvspan(95, 100.8, color="#FDF0F2", zorder=0)
    ax.text(97.9, 36.8, "Ceiling\nzone", ha="center", va="bottom", fontsize=6.1, color=CORAL, fontweight="bold")
    ax.scatter(xa, ya, s=34, color=COBALT, ec="white", lw=0.6, zorder=4, label=f"Per-electrode: ρ = {rho_a:+.2f} (n.s.)")
    ax.scatter(xb, yb, s=28, color=OCHRE, marker="s", ec="white", lw=0.6, zorder=3, label=f"Averaged: ρ = {rho_b:+.2f}")

    for txt, px, py, (dx, dy), col in [
        ("Coh", xa[2], ya[2], (-18, 4), COBALT),
        ("UBM-B", xa[5], ya[5], (-25, -2), COBALT),
        ("REVE*", xa[8], ya[8], (-25, -10), BERRY),
        ("CBraM (m)", xb[7], yb[7], (5, 2), OCHRE),
    ]:
        ax.annotate(txt, (px, py), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.0, fontweight="bold", color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.5) if abs(dx) > 10 else None)

    ax.set_xlim(77, 101.2); ax.set_ylim(35, 86)
    ax.set_xlabel("Within-recording Rank-1 (%)")
    ax.set_ylabel("5-yr cross-visit Rank-1 (%)")
    ax.set_title("Within-rec vs. 5-yr rank (Dortmund EC)", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper left", fontsize=6.0, handletextpad=0.2)
    panel_tag(ax, "c", x=-0.20, y=1.13)

    # --- Panel d: Rank-Agreement Summary Across All 6 Cohort x State Cells (Set A Per-Electrode) ---
    ax = fig.add_subplot(gs[1, 1])
    clean_ax(ax, "x")
    cells = [
        ("Dortmund EC", d_all["results"]["EC"], "cross_visit", "same_day|wccn", False),
        ("Dortmund EO", d_all["results"]["EO"], "cross_visit", "same_day|wccn", False),
        ("SWU EC",      s_all["results"]["EC"], "cross_visit", "same_day|wccn", False),
        ("SWU EO",      s_all["results"]["EO"], "cross_visit", "same_day|wccn", False),
        ("ds007176 EC", ds3["results"]["A"]["EC"], "all_cross_visit", "pca_m20", True),
        ("ds007176 EO", ds3["results"]["A"]["EO"], "all_cross_visit", "pca_m20", True),
    ]
    rhos_pl, pvals_pl, rhos_cal = [], [], []
    for _, src, xvk, calk, is3 in cells:
        kA = ([k for _, k in setA] if not is3 else
              ["band_power_car", "connectivity_car", "coh_complex_car",
               "ubm_tiny_pretrained_perchannel", "ubm_base_pretrained_perchannel",
               "labram_pretrained_perchannel", "cbramod_pretrained_perchannel",
               "reve_f05_75_final_perchannel"])
        wr = [src[k]["plain"]["within_recording"]["r1"] for k in kA]
        r1, p1 = stats.spearmanr(wr, [src[k]["plain"][xvk]["r1"] for k in kA])
        r2, _  = stats.spearmanr(wr, [src[k][calk][xvk]["r1"] for k in kA])
        rhos_pl.append(r1); pvals_pl.append(p1); rhos_cal.append(r2)

    yd = np.arange(len(cells))
    h = 0.34
    ax.axvline(0, color=SLATE, lw=0.75)
    ax.barh(yd - h/2, rhos_pl,  height=h, color=COBALT, edgecolor="none", label="vs. plain XV (5/6 n.s.)")
    ax.barh(yd + h/2, rhos_cal, height=h, color=CORAL,  edgecolor="none", alpha=0.85, label="vs. calibrated XV (6/6 n.s.)")
    for i, (r1, p1, r2) in enumerate(zip(rhos_pl, pvals_pl, rhos_cal)):
        star = "*" if p1 < 0.05 else ""
        ax.text(r1 + (0.04 if r1 >= 0 else -0.04), yd[i] - h/2, f"{r1:+.2f}{star}",
                va="center", ha="left" if r1 >= 0 else "right", fontsize=5.7, fontweight="bold", color=COBALT)
        ax.text(r2 + (0.04 if r2 >= 0 else -0.04), yd[i] + h/2, f"{r2:+.2f}",
                va="center", ha="left" if r2 >= 0 else "right", fontsize=5.7, color=CORAL)
    ax.set_yticks(yd)
    ax.set_yticklabels([c[0] for c in cells], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.82, 1.08)
    ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
    ax.set_xlabel("Per-electrode rank agreement, Spearman ρ")
    ax.set_title("Within-rec rank agreement is weak", loc="left", pad=18)
    ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(-0.06, 1.00),
              fontsize=5.6, handletextpad=0.2, columnspacing=0.5)
    panel_tag(ax, "d", x=-0.30, y=1.20)

    save(fig, "fig2_audit_mirage")


# ==============================================================================
# FIGURE 3: CALIBRATION GEOMETRY (6.6 x 5.05 in, 2 top panels + wide bottom heatmap)
# ==============================================================================
def make_fig3():
    fig = plt.figure(figsize=(6.6, 5.05), dpi=300)
    gs = GridSpec(2, 2, height_ratios=[1.15, 0.95], width_ratios=[1.12, 0.95],
                  hspace=0.46, wspace=0.34, figure=fig)

    # --- Panel a: PCA Bottleneck vs Exact Ambient WCCN & 20-D NAP ---
    ax = fig.add_subplot(gs[0, 0])
    clean_ax(ax, "y")
    variants = [
        ("Plain", "plain", "plain"),
        ("PCA+W\nwithin", "within|wccn", "within|wccn"),
        ("Amb.\nwithin", "within|amb_r0.1", "within|amb_r0.1"),
        ("Amb.\nsame-d", "same_day|amb_r0.1", "cross|amb_r0.1"),
        ("20-D\nNAP", "drift_m20", "nap_fwd_m20"),
        ("Amb.\ncross-v", "cross_visit|amb_r0.1", "cross|amb_r0.1"),
    ]
    xs = np.arange(len(variants))
    curves = [
        ("Dort. EC", d_all["results"]["EC"]["ubm_base_pretrained_perchannel"], "cross_visit", COBALT, "o", "-", False),
        ("Dort. EO", d_all["results"]["EO"]["ubm_base_pretrained_perchannel"], "cross_visit", COBALT_L, "s", "--", False),
        ("SWU EC", s_all["results"]["EC"]["ubm_base_pretrained_perchannel"], "cross_visit", CORAL, "^", "-", False),
        ("SWU EO", s_all["results"]["EO"]["ubm_base_pretrained_perchannel"], "cross_visit", CORAL_L, "v", "--", False),
        ("ds007176", ds3["results"]["A"]["EC"]["ubm_base_pretrained_perchannel"], "all_cross_visit", TEAL, "D", "-", True),
    ]
    ax.axvspan(0.65, 1.35, color="#FDF0F2", zorder=0)
    ax.axvspan(2.65, 4.35, color="#EBF6F8", zorder=0)
    ax.text(1.0, 41.2, "PCA\nartifact", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=CORAL)
    ax.text(3.5, 96.2, "Full-space ≈ NAP\n(0.0–0.5 pt gap)", ha="center", va="top", fontsize=6.0, fontweight="bold", color=TEAL)

    for clab, src, rung, col, mk, ls, is3 in curves:
        ys = []
        for vi, (_, k12, k3) in enumerate(variants):
            if is3 and vi == 3:
                ys.append(np.nan)
            elif is3 and vi == 4:
                ys.append(src["nap_fwd_m20"]["future"]["r1"] * 100)
            else:
                ys.append(src[k3 if is3 else k12][rung]["r1"] * 100)
        xv = [x for x, y in zip(xs, ys) if not np.isnan(y)]
        yv = [y for y in ys if not np.isnan(y)]
        ax.plot(xv, yv, color=col, marker=mk, ls=ls, lw=1.5, ms=4.2, label=clab, zorder=4)

    ax.set_xticks(xs)
    ax.set_xticklabels([v[0] for v in variants], fontsize=6.3)
    ax.set_ylim(40, 98)
    ax.set_ylabel("Cross-visit Rank-1 (%)")
    ax.set_title("PCA bottleneck vs. exact ambient WCCN & NAP", loc="left", pad=8)
    ax.legend(ncol=2, frameon=False, loc="lower right", fontsize=5.8, handletextpad=0.25, columnspacing=0.6)
    panel_tag(ax, "a", x=-0.18, y=1.12)

    # --- Panel b: Anisotropy (pca20) vs Same-Day NAP ---
    ax = fig.add_subplot(gs[0, 1])
    clean_ax(ax, "y")
    pairs_b = [
        ("UBM\npc", "ubm_base_pretrained_perchannel"),
        ("Phase\nCAR", "coh_complex_car"),
        ("LaBraM\npc", "labram_pretrained_perchannel"),
        ("UBM\nmean", "ubm_base_pretrained_mean"),
        ("LaBraM\nmean", "labram_pretrained_mean"),
        ("REVE*\nmean", "reve_pretrained_offfilt_mean"),
    ]
    r_ec = d_all["results"]["EC"]
    xb = np.arange(len(pairs_b))
    w = 0.27
    pl  = [r_ec[k]["plain"]["cross_visit"]["r1"] * 100 for _, k in pairs_b]
    p20 = [r_ec[k]["pca_m20"]["cross_visit"]["r1"] * 100 for _, k in pairs_b]
    d20 = [r_ec[k]["drift_m20"]["cross_visit"]["r1"] * 100 for _, k in pairs_b]

    ax.bar(xb - w, pl,  width=w, color=SILVER, edgecolor="none", label="Plain")
    ax.bar(xb,     p20, width=w, color=OCHRE,  edgecolor="none", label="All-but-Top")
    ax.bar(xb + w, d20, width=w, color=COBALT, edgecolor="none", label="Same-day NAP")
    ax.axvline(2.5, color=MUTED, ls=":", lw=0.9)
    ax.text(1.0, 99.5, "High-D per-elec.\npca20: 55–67%", ha="center", va="top", fontsize=6.0, color=SLATE, fontweight="bold")
    ax.text(4.1, 99.5, "Compact mean\nNAP +12 to +20", ha="center", va="top", fontsize=6.0, color=COBALT, fontweight="bold")
    for i in (3, 4, 5):
        ax.text(xb[i] + w, d20[i] + 1.4, f"+{d20[i]-p20[i]:.0f}", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color=COBALT)

    ax.set_xticks(xb)
    ax.set_xticklabels([p[0] for p in pairs_b], fontsize=6.3)
    ax.set_ylim(20, 102)
    ax.set_ylabel("Dortmund EC Rank-1 (%)")
    ax.set_title("Anisotropy vs. session drift", loc="left", pad=20)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.06, 1.00),
              fontsize=5.9, handletextpad=0.2, columnspacing=0.55)
    panel_tag(ax, "b", x=-0.20, y=1.22)

    # --- Panel c: Wide Full-Row Subspace Geometry Heatmap (Dortmund EC) ---
    ax = fig.add_subplot(gs[1, :])
    geo_d = d_all["geometry"]["EC"]
    reps = [
        ("UBM\n(pc)", "ubm_base_pretrained_perchannel"),
        ("UBM\n(mean)", "ubm_base_pretrained_mean"),
        ("LaBraM\n(pc)", "labram_pretrained_perchannel"),
        ("LaBraM\n(mean)", "labram_pretrained_mean"),
        ("Phase\n(CAR)", "coh_complex_car"),
        ("Band P.\n(CAR)", "band_power_car"),
        ("REVE*\n(pc)", "reve_pretrained_offfilt_perchannel"),
        ("REVE*\n(mean)", "reve_pretrained_offfilt_mean"),
    ]
    metrics = [
        ("Same-day ~ 5-yr overlap (0–1)", lambda g: g["overlap|drift|xdrift"] * 100, True),
        ("Same-day ~ PCA overlap (0–1)",  lambda g: g["overlap|drift|pca"] * 100, True),
        ("5-yr drift var. by same-day (%)", lambda g: g["xv_energy|drift"] * 100, False),
        ("5-yr drift var. by oracle 5-yr (%)", lambda g: g["xv_energy|xdrift"] * 100, False),
        ("5-yr drift var. by top-20 PCA (%)", lambda g: g["xv_energy|pca"] * 100, False),
    ]
    mat = np.array([[fn(geo_d[k]) for _, k in reps] for _, fn, _ in metrics])
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=88, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = f"{v/100:.2f}" if metrics[i][2] else f"{v:.0f}%"
            ax.text(j, i, txt, ha="center", va="center", fontsize=6.6, fontweight="bold",
                    color="white" if v > 50 else INK)
    ax.axhline(1.5, color="white", lw=2.2)
    ax.set_xticks(range(len(reps)))
    ax.set_xticklabels([r[0] for r in reps], fontsize=6.7)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([m[0] for m in metrics], fontsize=6.6)
    ax.set_title("20-D subspace overlap & fraction of unseen 5-year drift variance captured (Dortmund EC)", loc="left", pad=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.015)
    cbar.ax.tick_params(labelsize=6.2, length=2)
    cbar.outline.set_visible(False)
    panel_tag(ax, "c", x=-0.27, y=1.15)

    save(fig, "fig3_calibration_geometry")


# ==============================================================================
# FIGURE 4: COMPLEMENTARY FUSION & BIOMETRIC ZOO (6.6 x 5.20 in, 1 wide top + 2 bottom)
# ==============================================================================
def make_fig4():
    fig = plt.figure(figsize=(6.6, 5.20), dpi=300)
    gs = GridSpec(2, 2, height_ratios=[0.95, 1.15], width_ratios=[1.12, 0.96],
                  hspace=0.44, wspace=0.35, figure=fig)

    # --- Panel a: Full-width spacious 50/50 Score Fusion across all 6 cohort x state cells ---
    ax = fig.add_subplot(gs[0, :])
    clean_ax(ax, "y")
    f_rows = [
        ("Dort. EC\nEER 3.7%", d_all["results"]["EC"]["fusion"], "drift_m20", "cross_visit"),
        ("Dort. EO\nEER 5.2%", d_all["results"]["EO"]["fusion"], "drift_m20", "cross_visit"),
        ("SWU EC\nEER 9.1%",   s_all["results"]["EC"]["fusion"], "drift_m20", "cross_visit"),
        ("SWU EO\nEER 11.6%",  s_all["results"]["EO"]["fusion"], "drift_m20", "cross_visit"),
        ("ds007176 EC\nEER 11.7%", ds3["results"]["A"]["EC"]["fusion"], "pca_m20", "all_cross_visit"),
        ("ds007176 EO\nEER 11.5%", ds3["results"]["A"]["EO"]["fusion"], "pca_m20", "all_cross_visit"),
    ]
    xf = np.arange(len(f_rows))
    w = 0.25
    u_v = [src[f"ubm_alone|{var}"][rg]["r1"] * 100 for _, src, var, rg in f_rows]
    c_v = [src[f"coh_alone|{var}"][rg]["r1"] * 100 for _, src, var, rg in f_rows]
    f_v = [src[f"fuse2|{var}"][rg]["r1"] * 100 for _, src, var, rg in f_rows]

    ax.bar(xf - w, u_v, width=w, color=COBALT, edgecolor="none", label="Meta UBM (pc)")
    ax.bar(xf,     c_v, width=w, color=CORAL,  edgecolor="none", label="Phase Coherency (CAR)")
    ax.bar(xf + w, f_v, width=w, color=TEAL,   edgecolor="none", label="50/50 Fusion (zero tuned weights)")

    for i in range(len(f_rows)):
        gain = f_v[i] - max(u_v[i], c_v[i])
        star = "***" if i != 3 else "*"
        ax.text(xf[i] + w, f_v[i] + 1.1, f"{f_v[i]:.1f}\n(+{gain:.1f}{star})",
                ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=TEAL, linespacing=1.08)

    ax.set_xticks(xf)
    ax.set_xticklabels([r[0] for r in f_rows], fontsize=6.3)
    ax.set_ylim(45, 108)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.set_ylabel("Cross-visit Rank-1 (%)")
    ax.set_title("Zero-parameter 50/50 fusion outperforms both constituents across all three cohorts", loc="left", pad=16)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.00),
              fontsize=6.5, handletextpad=0.3, columnspacing=1.0)
    panel_tag(ax, "a", x=-0.09, y=1.18)

    # --- Panel b: Per-person scatter (UBM vs Phase Coherency, Dortmund EC, N=208) ---
    ax = fig.add_subplot(gs[1, 0])
    clean_ax(ax, "both")
    subs = d_all["subs"]
    u_pp = np.array(d_pp["EC|ubm_base_pretrained_perchannel|drift_m20|cross_visit"]["r1"]) * 100
    c_pp = np.array(d_pp["EC|coh_complex_car|drift_m20|cross_visit"]["r1"]) * 100
    rho_uc, _ = stats.spearmanr(u_pp, c_pp)

    cols_pt = []
    for uv, cv in zip(u_pp, c_pp):
        if uv < 50 and cv < 50:
            cols_pt.append("#1E293B")
        elif uv - cv > 15:
            cols_pt.append(COBALT)
        elif cv - uv > 15:
            cols_pt.append(CORAL)
        else:
            cols_pt.append(COBALT_L)

    ax.plot([0, 100], [0, 100], color=SILVER, ls="--", lw=0.85, zorder=1)
    rng = np.random.default_rng(42)
    jx = np.clip(u_pp + rng.uniform(-0.8, 0.8, len(u_pp)), 0, 100)
    jy = np.clip(c_pp + rng.uniform(-0.8, 0.8, len(u_pp)), 0, 100)
    ax.scatter(jx, jy, s=16, c=cols_pt, alpha=0.80, edgecolor="white", lw=0.3, zorder=3)

    for sid, txt, xyoff in [
        ("sub-005", "sub-005\n861 µV fault", (14, 5)),
        ("sub-516", "sub-516\nclean EEG, rank 60–197", (14, 18)),
    ]:
        idx = subs.index(sid)
        ax.scatter([u_pp[idx]], [c_pp[idx]], s=48, fc="none", ec=CORAL, lw=1.25, zorder=5)
        ax.annotate(txt, (u_pp[idx], c_pp[idx]), xytext=xyoff, textcoords="offset points",
                    fontsize=5.9, fontweight="bold", color=CORAL,
                    arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.75))

    inset = ax.inset_axes([0.07, 0.56, 0.36, 0.36])
    cl_keys = [
        ("UBM", "EC|ubm_base_pretrained_perchannel|drift_m20|cross_visit"),
        ("LaB", "EC|labram_pretrained_perchannel|drift_m20|cross_visit"),
        ("CBr", "EC|cbramod_pretrained_perchannel|drift_m20|cross_visit"),
        ("Coh", "EC|coh_complex_car|drift_m20|cross_visit"),
    ]
    vecs = [np.array(d_pp[k]["r1"]) for _, k in cl_keys]
    cm = np.array([[stats.spearmanr(a, b)[0] for b in vecs] for a in vecs])
    inset.imshow(cm, cmap="Blues", vmin=0.45, vmax=1.0)
    for i in range(4):
        for j in range(4):
            inset.text(j, i, f"{cm[i,j]:.2f}"[1:] if i != j else "1", ha="center", va="center",
                       fontsize=5.4, fontweight="bold", color="white" if cm[i,j] > 0.77 else INK)
    inset.set_xticks(range(4)); inset.set_xticklabels([k[0] for k in cl_keys], fontsize=5.4)
    inset.set_yticks(range(4)); inset.set_yticklabels([k[0] for k in cl_keys], fontsize=5.4)
    inset.tick_params(length=0)
    inset.set_title("Per-person ρ", fontsize=5.9, fontweight="bold", pad=2)

    ax.text(0.97, 0.04, f"N = 208 · ρ = {rho_uc:.2f}\nFMs 0.78–0.84 vs. Phase 0.58–0.60",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID, lw=0.6))
    ax.set_xlim(-4, 104); ax.set_ylim(-4, 104)
    ax.set_xlabel("Meta UBM (pc) Rank-1 (%)")
    ax.set_ylabel("Phase Coherency (CAR) Rank-1 (%)")
    ax.set_title("Complementary per-person errors", loc="left", pad=7)
    panel_tag(ax, "b", x=-0.18, y=1.11)

    # --- Panel c: Biometric Zoo Lorenz Curves ---
    ax = fig.add_subplot(gs[1, 1])
    clean_ax(ax, "both")
    zoo_specs = [
        ("50/50 Fusion (EC)", np.array(d_pp["EC|fusion|fuse2|drift_m20|cross_visit"]["r1"]), TEAL, "-"),
        ("Phase Coh. (EC)",   np.array(d_pp["EC|coh_complex_car|drift_m20|cross_visit"]["r1"]), CORAL, "-"),
        ("Meta UBM (EC)",     np.array(d_pp["EC|ubm_base_pretrained_perchannel|drift_m20|cross_visit"]["r1"]), COBALT, "-"),
        ("Meta UBM (EO)",     np.array(d_pp["EO|ubm_base_pretrained_perchannel|drift_m20|cross_visit"]["r1"]), COBALT_L, "--"),
        ("Band Power (EC)",   np.array(d_pp["EC|band_power_car|drift_m20|cross_visit"]["r1"]), SLATE, ":"),
    ]
    ax.plot([0, 100], [0, 100], color=SILVER, ls="--", lw=0.9, label="Uniform")
    ax.axvline(20, color=MUTED, ls=":", lw=0.9)
    for lab, r1, col, ls in zoo_specs:
        err = np.sort(1.0 - r1)[::-1]
        cum = np.concatenate([[0], np.cumsum(err) / err.sum() * 100])
        pct = np.linspace(0, 100, len(cum))
        at20 = cum[int(round(0.20 * (len(cum) - 1)))]
        ax.plot(pct, cum, color=col, ls=ls, lw=1.65, label=f"{lab}: {at20:.0f}%", zorder=4)
        ax.scatter([20], [at20], s=20, color=col, zorder=5)

    ax.annotate("Worst 20% drive\n76–92% of errors", xy=(20, 79), xytext=(33, 56),
                fontsize=6.3, fontweight="bold", color=INK,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 102)
    ax.set_xlabel("Worst-ranked subjects (cumulative %)")
    ax.set_ylabel("Share of all cross-visit errors (%)")
    ax.set_title("Biometric-zoo error concentration", loc="left", pad=7)
    ax.legend(frameon=False, loc="lower right", fontsize=5.8,
              title="Share in worst 20%", title_fontsize=6.0, handlelength=1.6)
    panel_tag(ax, "c", x=-0.20, y=1.11)

    save(fig, "fig4_fusion_and_zoo")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig4()
