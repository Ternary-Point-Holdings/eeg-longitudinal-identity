"""Redesigned Figures 5, 6, and 7 at EXACT physical print width (6.6 inches).
Nature Neuroscience / The Economist editorial aesthetic:
- True 7.5-9.0 pt typography at 1:1 print scale (zero downscaling blur)
- Max 2 panels per row; generous breathing room; borderless modern palette
- Fig 6a includes the complete Wave 4 universal 0.1 -> 0.5 Hz fairness sweep!
- 100% read-only on brain_pilot/results/*.json
"""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

RES = Path(r"C:\Users\opnin\eeg-identity-paper\brain_pilot\results")
OUT = Path(r"C:\Users\opnin\eeg-identity-paper\paper\figures")
OUT.mkdir(parents=True, exist_ok=True)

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
    "legend.fontsize": 6.5,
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

INK      = "#111827"
SLATE    = "#475569"
MUTED    = "#94A3B8"
SILVER   = "#CBD5E1"
GRID     = "#ECEFF3"
COBALT   = "#1D4E89"
COBALT_L = "#6BA3D6"
CORAL    = "#D1495B"
CORAL_L  = "#E8939E"
TEAL     = "#00798C"
OCHRE    = "#C87D20"
PLUM     = "#6B4E71"
BERRY    = "#9E2A5B"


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
d_abl = load("v3_cached_dortmund_abl.json")
s_abl = load("v3_cached_swu_abl.json")
d_hp5 = load("v3_cached_dortmund_hp05.json")
s_hp5 = load("v3_cached_swu_hp05.json")
ds3   = load("v3_ds007176_analysis.json")
ds3_c = load("v3_ds007176_confirmatory.json")
v2_l  = load("v2_dortmund_all_feats_layers.json")
dn_d  = load("v2_dortmund_downstream.json")
tk_s  = load("v3_cached_swu_tasks.json")
pert  = load("w3_perturb.json")


# ==============================================================================
# FIGURE 5: MECHANISM — PRETRAINING, DEPTH & GROUP-VS-INDIVIDUAL (6.6 x 5.0 in)
# ==============================================================================
def make_fig5():
    fig = plt.figure(figsize=(6.6, 5.0), dpi=300)
    gs = GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.0, 1.08],
                  hspace=0.45, wspace=0.35, figure=fig)

    # --- Panel a: Pretrained vs Identical Random-Weights Twins across 3 cohorts ---
    ax = fig.add_subplot(gs[0, 0])
    clean_ax(ax, "y")
    twin_rows = [
        ("Dort.\nEC", d_all["results"]["EC"], "drift_m20", "cross_visit"),
        ("Dort.\nEO", d_all["results"]["EO"], "drift_m20", "cross_visit"),
        ("SWU\nEC",  s_all["results"]["EC"], "drift_m20", "cross_visit"),
        ("SWU\nEO",  s_all["results"]["EO"], "drift_m20", "cross_visit"),
        ("ds3\nEC",  ds3["results"]["A"]["EC"], "pca_m20", "all_cross_visit"),
        ("ds3\nEO",  ds3["results"]["A"]["EO"], "pca_m20", "all_cross_visit"),
    ]
    xt = np.arange(len(twin_rows))
    w = 0.36
    pre_v = [src["ubm_base_pretrained_perchannel"][var][rg]["r1"] * 100 for _, src, var, rg in twin_rows]
    rnd_v = [src["ubm_base_random_perchannel"][var][rg]["r1"] * 100 for _, src, var, rg in twin_rows]

    ax.bar(xt - w/2, pre_v, width=w, color=COBALT, edgecolor="none", label="UBM-Base pretrained")
    ax.bar(xt + w/2, rnd_v, width=w, color=SILVER, edgecolor="none", label="Identical random twin")
    for i in range(len(twin_rows)):
        ax.text(xt[i] - w/2, pre_v[i] + 1.4, f"+{pre_v[i]-rnd_v[i]:.0f}", ha="center", va="bottom",
                fontsize=6.2, fontweight="bold", color=COBALT)
    ax.set_xticks(xt)
    ax.set_xticklabels([r[0] for r in twin_rows], fontsize=6.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Cross-visit Rank-1 (%)")
    ax.set_title("Pretraining vs. random-weights twins", loc="left", pad=27)
    ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(-0.03, 1.005),
              fontsize=6.1, handletextpad=0.25, columnspacing=0.7)
    panel_tag(ax, "a", x=-0.20, y=1.26)

    # --- Panel b: Layer-by-Layer Depth Profiles (Dortmund EC) ---
    ax = fig.add_subplot(gs[0, 1])
    clean_ax(ax, "both")
    lay_ec = v2_l["results"]["EC"]
    specs_l = [
        ("UBM (mean)",    "ubm_base", 12, "mean", COBALT, "o"),
        ("LaBraM (mean)", "labram",   12, "mean", PLUM,   "s"),
        ("CBraM (mean)",  "cbramod",  12, "mean", OCHRE,  "^"),
        ("REVE (mean)",   "reve",     22, "mean", BERRY,  "D"),
    ]
    for lab, pref, nblk, suf, col, mk in specs_l:
        xs_l, ys_l = [], []
        for k in range(1, nblk + 1):
            key = f"{pref}_L{k:02d}_{suf}"
            if key in lay_ec:
                xs_l.append(k / nblk * 100)
                ys_l.append(lay_ec[key]["plain"]["cross_visit"] * 100)
        ax.plot(xs_l, ys_l, color=col, marker=mk, ms=2.8, lw=1.4, label=lab, zorder=4)

    for lab, pref, nblk, depths, col, mk in [
        ("UBM (pc)",  "ubm_base", 12, [3, 6, 9, 12], COBALT, "o"),
        ("REVE (pc)", "reve",     22, [5, 11, 16, 22], BERRY, "D"),
    ]:
        xs_l = [k / nblk * 100 for k in depths]
        ys_l = [lay_ec[f"{pref}_L{k:02d}_perchannel"]["plain"]["cross_visit"] * 100 for k in depths]
        ax.plot(xs_l, ys_l, color=col, marker=mk, ms=4.0, lw=1.25, ls="--", markerfacecolor="white",
                label=lab, zorder=5)

    ax.annotate("REVE mid-depth peak\n(Dortmund only; not ds3)", xy=(50, 61.5), xytext=(46, 81),
                fontsize=5.9, fontweight="bold", color=BERRY,
                arrowprops=dict(arrowstyle="->", color=BERRY, lw=0.75))
    ax.set_xlim(0, 105); ax.set_ylim(0, 92)
    ax.set_xlabel("Relative transformer depth (% of blocks)")
    ax.set_ylabel("5-yr plain Rank-1 (%)")
    ax.set_title("Layer depth profiles (Dortmund EC)", loc="left", pad=27)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.03, 1.005),
              fontsize=5.7, handletextpad=0.2, columnspacing=0.5)
    panel_tag(ax, "b", x=-0.20, y=1.26)

    # --- Panel c: Wide Full-Width Group Stability vs Individual Drift Dissociation ---
    ax = fig.add_subplot(gs[1, :])
    clean_ax(ax, "y")
    dr = dn_d["results"]
    tk = tk_s["decoding"]
    tasks_c = [
        ("Sex\n(Dortmund, AUC×100)",
         dr["ubm_base_pretrained_perchannel"]["sex_auc|raw|same_visit"][0] * 100,
         dr["ubm_base_pretrained_perchannel"]["sex_auc|raw|later_visit"][0] * 100,
         dr["connectivity_car"]["sex_auc|raw|same_visit"][0] * 100,
         dr["connectivity_car"]["sex_auc|raw|later_visit"][0] * 100),
        ("Age\n(Dortmund, r×100)",
         dr["ubm_base_pretrained_perchannel"]["age_r|raw|same_visit"][0] * 100,
         dr["ubm_base_pretrained_perchannel"]["age_r|raw|later_visit"][0] * 100,
         dr["connectivity_fcz"]["age_r|raw|same_visit"][0] * 100,
         dr["connectivity_fcz"]["age_r|raw|later_visit"][0] * 100),
        ("Eyes Closed/Open\n(Dortmund, Acc %)",
         dr["ubm_base_pretrained_perchannel"]["eyes_acc|raw|same_visit"][0] * 100,
         dr["ubm_base_pretrained_perchannel"]["eyes_acc|raw|later_visit"][0] * 100,
         dr["band_power_car"]["eyes_acc|raw|same_visit"][0] * 100,
         dr["band_power_car"]["eyes_acc|raw|later_visit"][0] * 100),
        ("5-Way Cognitive Task\n(SWU 1 mo, Acc %)",
         tk["ubm_base_pretrained_perchannel"]["raw|same_session"] * 100,
         tk["ubm_base_pretrained_perchannel"]["raw|one_month_later"] * 100,
         tk["connectivity_car"]["raw|same_session"] * 100,
         tk["connectivity_car"]["raw|one_month_later"] * 100),
        ("Individual Identity\n(Dortmund EC, R1 %)",
         d_all["results"]["EC"]["ubm_base_pretrained_perchannel"]["plain"]["within_recording"]["r1"] * 100,
         d_all["results"]["EC"]["ubm_base_pretrained_perchannel"]["plain"]["cross_visit"]["r1"] * 100,
         d_all["results"]["EC"]["coh_complex_car"]["plain"]["within_recording"]["r1"] * 100,
         d_all["results"]["EC"]["coh_complex_car"]["plain"]["cross_visit"]["r1"] * 100),
    ]
    xc = np.arange(len(tasks_c))
    ax.axvspan(3.52, 4.48, color="#FDF0F2", zorder=0)
    ax.axvline(3.52, color=CORAL, ls=":", lw=1.0)
    for i, (_, us, ul, cs, cl) in enumerate(tasks_c):
        ax.plot([i - 0.14, i - 0.14], [us, ul], color=COBALT, lw=2.0, zorder=3)
        ax.scatter([i - 0.14], [us], s=34, fc="white", ec=COBALT, lw=1.3, zorder=4,
                   label="Meta UBM: same visit" if i == 0 else None)
        ax.scatter([i - 0.14], [ul], s=40, fc=COBALT, ec="none", zorder=5,
                   label="Meta UBM: later visit" if i == 0 else None)
        ax.plot([i + 0.14, i + 0.14], [cs, cl], color=CORAL, lw=2.0, zorder=3)
        ax.scatter([i + 0.14], [cs], s=32, fc="white", ec=CORAL, lw=1.3, marker="s", zorder=4,
                   label="Best classical: same visit" if i == 0 else None)
        ax.scatter([i + 0.14], [cl], s=38, fc=CORAL, ec="none", marker="s", zorder=5,
                   label="Best classical: later visit" if i == 0 else None)
        # Direct end values on later-visit markers
        ax.text(i - 0.24, ul, f"{ul:.0f}", va="center", ha="right", fontsize=6.0, fontweight="bold", color=COBALT)
        ax.text(i + 0.24, cl, f"{cl:.0f}", va="center", ha="left",  fontsize=6.0, fontweight="bold", color=CORAL)

    ax.text(1.5, 104.0, "Group-level decoding: stable across 5 years, foundation model leads all four",
            ha="center", va="top", fontsize=6.7, fontweight="bold", color=TEAL)
    ax.text(4.0, 56.0, "Individual ID:\n−25 pt collapse", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=CORAL)

    ax.set_xticks(xc)
    ax.set_xticklabels([t[0] for t in tasks_c], fontsize=6.5)
    ax.set_xlim(-0.55, 4.55); ax.set_ylim(38, 108)
    ax.set_ylabel("Score (%, AUC×100, or r×100)")
    ax.set_title("Group decoding stays 5-year stable while individual matching collapses", loc="left", pad=16)
    ax.legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.00),
              fontsize=6.1, handletextpad=0.25, columnspacing=0.9)
    panel_tag(ax, "c", x=-0.09, y=1.18)

    save(fig, "fig5_mechanism_dissociation")


# ==============================================================================
# FIGURE 6: EEG BENCHMARK HYGIENE (6.6 x 5.25 in — includes full 0.5 Hz fairness!)
# ==============================================================================
def make_fig6():
    fig = plt.figure(figsize=(6.6, 5.25), dpi=300)
    gs = GridSpec(2, 2, height_ratios=[1.02, 1.05], width_ratios=[1.02, 1.06],
                  hspace=0.48, wspace=0.38, figure=fig)

    # --- Panel a (Top full-width): Complete Low-End High-Pass Sweep (REVE, CBraMod + Universal 0.5 Hz Fairness!) ---
    ax = fig.add_subplot(gs[0, :])
    clean_ax(ax, "y")
    # Compare 0.1-75 Hz vs 0.5/0.3-75 Hz across Dortmund EC & SWU EC (20-D NAP for matched fairness + plain REVE/CBraMod!)
    # Let's show ALL 7 models side-by-side on Dortmund EC (20-D NAP) AND SWU EC (20-D NAP) — wait:
    # Let's show Dortmund EC (20-D NAP, left) & SWU EC (20-D NAP, right)? Or direct paired change (0.1 -> 0.5/0.3 Hz)
    # on Dortmund EC and SWU EC! Showing exact 0.1 vs 0.5/0.3 Hz on Dortmund EC (plain + NAP) is super transparent!
    # Even cleaner: grouped before (0.1 Hz) vs after (0.3/0.5 Hz) across all 6 models on Dortmund EC (20-D NAP) + SWU EC!
    # Let's verify keys in d_hp5 & s_hp5 safely:
    hp_d = d_hp5["results"]["EC"]
    hp_s = s_hp5["results"]["EC"]
    ab_d = d_abl["results"]["EC"]
    ab_s = s_abl["results"]["EC"]
    al_d = d_all["results"]["EC"]
    al_s = s_all["results"]["EC"]

    # Show paired gain Δ (percentage points, 0.1 Hz -> 0.3/0.5 Hz) across Dortmund EC and SWU EC (20-D NAP)!
    items_a = [
        ("REVE*\n(0.5 Hz)", ab_d["reve_f01_75_final_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                            ab_d["reve_f05_75_final_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                            ab_s["reve_f01_75_final_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                            ab_s["reve_f05_75_final_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100, BERRY),
        ("CBraMod\n(0.3 Hz)", ab_d["cbramod_f01_75_final_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                              ab_d["cbramod_f03_75_final_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                              ab_s["cbramod_f01_75_final_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                              ab_s["cbramod_f03_75_final_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100, OCHRE),
        ("LaBraM\n(0.5 Hz)", al_d["labram_pretrained_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                             hp_d["labram_f05_75_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                             al_s["labram_pretrained_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                             hp_s["labram_f05_75_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100, PLUM),
        ("Meta UBM\n(0.5 Hz)", al_d["ubm_base_pretrained_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                               hp_d["ubm_base_f05_75_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                               al_s["ubm_base_pretrained_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100,
                               hp_s["ubm_base_f05_75_perchannel"]["drift_m20"]["cross_visit"]["r1"]*100, COBALT),
        ("Band Power\n(0.5 Hz)", al_d["band_power_car"]["drift_m20"]["cross_visit"]["r1"]*100,
                                 hp_d["band_power_car_f05"]["drift_m20"]["cross_visit"]["r1"]*100,
                                 al_s["band_power_car"]["drift_m20"]["cross_visit"]["r1"]*100,
                                 hp_s["band_power_car_f05"]["drift_m20"]["cross_visit"]["r1"]*100, SLATE),
        ("Connectivity\n(0.5 Hz)", al_d["connectivity_car"]["drift_m20"]["cross_visit"]["r1"]*100,
                                   hp_d["connectivity_car_f05"]["drift_m20"]["cross_visit"]["r1"]*100,
                                   al_s["connectivity_car"]["drift_m20"]["cross_visit"]["r1"]*100,
                                   hp_s["connectivity_car_f05"]["drift_m20"]["cross_visit"]["r1"]*100, MUTED),
        ("Phase Coh.\n(8–30 Hz ctrl)", al_d["coh_complex_car"]["drift_m20"]["cross_visit"]["r1"]*100,
                                       hp_d["coh_complex_car_f05"]["drift_m20"]["cross_visit"]["r1"]*100,
                                       al_s["coh_complex_car"]["drift_m20"]["cross_visit"]["r1"]*100,
                                       hp_s["coh_complex_car_f05"]["drift_m20"]["cross_visit"]["r1"]*100, CORAL),
    ]
    xa = np.arange(len(items_a))
    w = 0.34
    dd = [v1 - v0 for _, v0, v1, _, _, _ in items_a]
    ds = [s1 - s0 for _, _, _, s0, s1, _ in items_a]
    ax.axhline(0, color=SLATE, lw=0.7)
    ax.bar(xa - w/2, dd, width=w, color=COBALT, edgecolor="none", label="Dortmund EC (5 yr, 20-D NAP)")
    ax.bar(xa + w/2, ds, width=w, color=TEAL,   edgecolor="none", label="SWU EC (1 mo, 20-D NAP)")
    for i in range(len(items_a)):
        ax.text(xa[i] - w/2, dd[i] + 0.35, f"+{dd[i]:.1f}" if dd[i] > 0.05 else "0.0",
                ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=COBALT)
        ax.text(xa[i] + w/2, ds[i] + 0.35, f"+{ds[i]:.1f}" if ds[i] > 0.05 else "0.0",
                ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=TEAL)

    # Note matched Dortmund EC 0.3-0.5 Hz final totals cleanly in top-right whitespace
    ax.text(0.99, 0.94, "Matched 0.3–0.5 Hz Dortmund EC totals (NAP):\nUBM 89.0% · Phase 88.4% · LaBraM 83.7% · CBraMod 83.5%",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.0, color=SLATE,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=GRID, lw=0.7))

    ax.set_xticks(xa)
    ax.set_xticklabels([it[0] for it in items_a], fontsize=6.3)
    ax.set_ylim(-0.6, 17.8)
    ax.set_ylabel("Cross-visit gain, Δ Rank-1 (pts)")
    ax.set_title("Removing sub-0.5 Hz slow drift lifts every broadband model (exact 0.0 control on 8–30 Hz phase)", loc="left", pad=16)
    ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.00),
              fontsize=6.3, handletextpad=0.3, columnspacing=1.0)
    panel_tag(ax, "a", x=-0.09, y=1.18)

    # --- Panel b (Bottom-left): Synthetic Perturbation Paradox (Dortmund EC) ---
    ax = fig.add_subplot(gs[1, 0])
    clean_ax(ax, "y")
    pd_map = {}
    for item in pert:
        if item["job"].startswith("dortmund|"):
            pd_map.update(item["results"])
    p_models = [
        ("REVE*", "reve_perchannel"),
        ("UBM",   "ubm_base_perchannel"),
        ("Phase\nCAR", "coh_complex_car"),
        ("CBraM", "cbramod_perchannel"),
        ("LaBraM", "labram_perchannel"),
        ("Phase\nFCz", "coh_complex_fcz"),
    ]
    xp = np.arange(len(p_models))
    w = 0.25
    v_ref = [pd_map[k]["plain"]["ref1.0"] * 100 for _, k in p_models]
    v_bad = [pd_map[k]["plain"]["bad3"] * 100 for _, k in p_models]
    v_cmb = [pd_map[k]["plain"]["combo"] * 100 for _, k in p_models]

    ax.bar(xp - w, v_ref, width=w, color=CORAL,  edgecolor="none", label="Ref noise")
    ax.bar(xp,     v_bad, width=w, color=OCHRE,  edgecolor="none", label="3 dead ch.")
    ax.bar(xp + w, v_cmb, width=w, color=COBALT, edgecolor="none", label="Combined")
    ax.annotate("REVE #1 on synthetic\n(97–99%), worst on real", xy=(0, 100), xytext=(1.35, 111),
                fontsize=5.9, fontweight="bold", color=BERRY,
                arrowprops=dict(arrowstyle="->", color=BERRY, lw=0.75))
    ax.set_xticks(xp)
    ax.set_xticklabels([m[0] for m in p_models], fontsize=6.3)
    ax.set_ylim(18, 128)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_ylabel("Perturbed within-rec R1 (%)")
    ax.set_title("Synthetic perturbation paradox", loc="left", pad=16)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.03, 1.00),
              fontsize=5.9, handletextpad=0.2, columnspacing=0.6)
    panel_tag(ax, "b", x=-0.20, y=1.18)

    # --- Panel c (Bottom-right): Dortmund EO Sex-Gap Decomposition ---
    ax = fig.add_subplot(gs[1, 1])
    clean_ax(ax, "x")
    sexf = np.array([d_all["sex_f"][s] for s in d_all["subs"]], dtype=bool)
    sex_models = [
        ("REVE* (pc)", "reve_pretrained_offfilt_perchannel"),
        ("Conn. (CAR)", "connectivity_car"),
        ("LaBraM (pc)", "labram_pretrained_perchannel"),
        ("UBM (pc)", "ubm_base_pretrained_perchannel"),
        ("CBraM (pc)", "cbramod_pretrained_perchannel"),
        ("Phase (CAR)", "coh_complex_car"),
        ("Band P. (CAR)", "band_power_car"),
    ]
    ys = np.arange(len(sex_models))
    orig_g, bal_g, same_g = [], [], []
    for _, k in sex_models:
        r_orig = np.array(d_pp[f"EO|{k}|drift_m20|cross_visit"]["r1"]) * 100
        r_bal  = np.array(d_all["sex"][f"EO|{k}|drift_m20"]["balanced"]) * 100
        r_same = np.array(d_all["sex"][f"EO|{k}|drift_m20"]["same_sex"]) * 100
        orig_g.append(r_orig[~sexf].mean() - r_orig[sexf].mean())
        bal_g.append(r_bal[~sexf].mean() - r_bal[sexf].mean())
        same_g.append(r_same[~sexf].mean() - r_same[sexf].mean())

    ax.axvline(0, color=SLATE, lw=0.75)
    for i in range(len(sex_models)):
        ax.plot([same_g[i], orig_g[i]], [ys[i], ys[i]], color=SILVER, lw=2.0, zorder=2)
    ax.scatter(orig_g, ys, s=30, fc="white", ec=SLATE, lw=1.0, label="Raw (32F/20M)", zorder=4)
    ax.scatter(bal_g,  ys, s=28, fc=COBALT_L, ec="none", marker="s", label="50/50 bal.", zorder=4)
    ax.scatter(same_g, ys, s=34, fc=BERRY, ec="none", marker="D", label="Same-sex", zorder=5)

    for i in (0, 1):
        ax.text(same_g[i] - 1.0, ys[i], f"+{same_g[i]:.1f}***", ha="right", va="center",
                fontsize=5.9, fontweight="bold", color=BERRY)
    for i in (3, 5):
        ax.text(orig_g[i] + 1.0, ys[i], f"→ +{same_g[i]:.1f} n.s.", ha="left", va="center",
                fontsize=5.7, color=SLATE)

    ax.set_yticks(ys)
    ax.set_yticklabels([m[0] for m in sex_models], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(-2, 30)
    ax.set_xlabel("Male − Female cross-visit R1 (pts, EO)")
    ax.set_title("Gallery bias vs. true sex gap (EO)", loc="left", pad=16)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(-0.06, 1.00),
              fontsize=5.7, handletextpad=0.15, columnspacing=0.45)
    panel_tag(ax, "c", x=-0.30, y=1.18)

    save(fig, "fig6_hygiene_confounds")


# ==============================================================================
# FIGURE 7: PRE-REGISTERED VALIDATION ON UNTOUCHED ds007176 (6.6 x 5.45 in)
# ==============================================================================
def make_fig7():
    fig = plt.figure(figsize=(6.6, 5.45), dpi=300)
    gs = GridSpec(2, 2, height_ratios=[1.25, 0.95], width_ratios=[1.22, 0.85],
                  hspace=0.45, wspace=0.38, figure=fig)

    # --- Panel a (Top full-width): NEJM / Nature Medicine Forest Plot with aligned stats table! ---
    ax = fig.add_subplot(gs[0, :])
    clean_ax(ax, "x")
    short_labels = [
        "H1  Within-rec >> Cross-visit (UBM plain, ≥15)",
        "H2  Cross-visit > Within matcher (UBM pc)",
        "H3  Decay ~7 → ~21 mo (same 24 people)",
        "H4  All-but-the-Top pca20 > Plain (UBM pc)",
        "H5  Forward NAP (V0→V1) > Plain on V2–V4",
        "H6  Pretrained >> Random twin (UBM, >20)",
        "H7  50/50 Fusion > BOTH singles (UBM+Coh)",
        "H8  REVE block-11 > Final layer (0.5–75 Hz)",
    ]
    ec_rows = ds3_c["EC"]
    eo_rows = ds3_c["EO"]
    y = np.arange(8)

    ax.axvline(0, color=SLATE, lw=0.85, zorder=1)
    for i in range(8):
        if i % 2 == 1:
            ax.axhspan(i - 0.48, i + 0.48, color="#F8FAFC", zorder=0)
        er, orow = ec_rows[i], eo_rows[i]
        conf = er["verdict"] == "CONFIRMED"
        col = TEAL if conf else MUTED

        ax.plot([er["lo"], er["hi"]], [i - 0.14, i - 0.14], color=col, lw=2.0, zorder=3)
        ax.scatter([er["diff"]], [i - 0.14], s=34, fc=col, ec="white", lw=0.5, zorder=4,
                   label=("EC primary confirmed (6/8)" if i == 0 else ("Not confirmed (2/8)" if i == 2 else None)))
        ax.plot([orow["lo"], orow["hi"]], [i + 0.16, i + 0.16], color=col, lw=1.0, alpha=0.6, ls="--", zorder=2)
        ax.scatter([orow["diff"]], [i + 0.16], s=22, fc="white", ec=col, lw=1.0, marker="s", zorder=4,
                   label=("EO secondary (same 6/8)" if i == 0 else None))

        vtag = "CONFIRMED" if conf else "Not conf."
        ax.text(55.5, i, f"{er['diff']:+5.1f}  [{er['lo']:+5.1f}, {er['hi']:+5.1f}]   p={er['holm_p']:.4f}   {vtag}",
                va="center", ha="left", fontsize=5.9, fontweight="bold" if conf else "normal",
                color=TEAL if conf else SLATE, family="monospace")

    ax.set_yticks(y)
    ax.set_yticklabels(short_labels, fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(-14, 132)
    ax.set_xticks([0, 20, 40])
    ax.set_xlabel("Paired accuracy difference (percentage points, 95% bootstrap CI)")
    ax.set_title("Pre-specified confirmatory scorecard on ds007176 (locally frozen)", loc="left", pad=16)
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.00),
              fontsize=6.1, handletextpad=0.25, columnspacing=0.9)
    panel_tag(ax, "a", x=-0.34, y=1.15)

    # --- Panel b (Bottom-left): Complete 3rd-Cohort Leaderboard (EC, N=39) ---
    ax = fig.add_subplot(gs[1, 0])
    clean_ax(ax, "x")
    A_ec = ds3["results"]["A"]["EC"]
    C_ec = ds3["results"]["C"]["EC"]
    lb_models = [
        ("50/50 Fusion", "fusion", TEAL),
        ("Connectivity (CAR)", "connectivity_car", SLATE),
        ("Meta UBM (pc)", "ubm_base_pretrained_perchannel", COBALT),
        ("Phase Coh. (CAR)", "coh_complex_car", CORAL),
        ("Band Power (CAR)", "band_power_car", MUTED),
        ("CBraMod (0.3 Hz)", "cbramod_pretrained_perchannel", OCHRE),
        ("REVE (0.5 Hz)", "reve_f05_75_final_perchannel", BERRY),
        ("LaBraM (0.1 Hz)", "labram_pretrained_perchannel", PLUM),
        ("UBM Random Twin", "ubm_base_random_perchannel", SILVER),
    ]
    yl = np.arange(len(lb_models))
    h = 0.36
    pl_v, cal_v = [], []
    for _, k, _ in lb_models:
        if k == "fusion":
            pl_v.append(A_ec["fusion"]["fuse2|plain"]["all_cross_visit"]["r1"] * 100)
            cal_v.append(A_ec["fusion"]["fuse2|pca_m20"]["all_cross_visit"]["r1"] * 100)
        else:
            pl_v.append(A_ec[k]["plain"]["all_cross_visit"]["r1"] * 100)
            cal_v.append(A_ec[k]["pca_m20"]["all_cross_visit"]["r1"] * 100)

    ax.barh(yl - h/2, pl_v, height=h, color="#E2E8F0", edgecolor="none", label="Plain cosine")
    for i, (_, _, col) in enumerate(lb_models):
        ax.barh(yl[i] + h/2, cal_v[i], height=h, color=col, edgecolor="none",
                label="Top-20 removed (pca20)" if i == 2 else None)
        ax.text(cal_v[i] + 1.3, yl[i] + h/2, f"{cal_v[i]:.1f}%", va="center", ha="left",
                fontsize=6.0, fontweight="bold", color=INK)

    ax.set_yticks(yl)
    ax.set_yticklabels([m[0] for m in lb_models], fontsize=6.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("All-cross-visit Rank-1 (%, EC, N = 39)")
    ax.set_title("Untouched 3rd-cohort leaderboard", loc="left", pad=16)
    ax.legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(-0.03, 1.00),
              fontsize=6.0, handletextpad=0.25, columnspacing=0.8)
    panel_tag(ax, "b", x=-0.32, y=1.18)

    # --- Panel c (Bottom-right): Same-24-Person Longitudinal Trajectory (Design C, H3) ---
    ax = fig.add_subplot(gs[1, 1])
    clean_ax(ax, "y")
    gaps = [1, 2, 3]
    u_pl = [C_ec["ubm_base_pretrained_perchannel"]["plain"][f"gap_{g}"]["r1"] * 100 for g in gaps]
    u_pc = [C_ec["ubm_base_pretrained_perchannel"]["pca_m20"][f"gap_{g}"]["r1"] * 100 for g in gaps]
    c_pl = [C_ec["coh_complex_car"]["plain"][f"gap_{g}"]["r1"] * 100 for g in gaps]
    c_pc = [C_ec["coh_complex_car"]["pca_m20"][f"gap_{g}"]["r1"] * 100 for g in gaps]

    ax.plot(gaps, u_pc, "o-",  color=COBALT,   lw=1.7, ms=4.5, label="UBM (pca20)")
    ax.plot(gaps, u_pl, "o--", color=COBALT_L, lw=1.3, ms=4.0, mfc="white", label="UBM (plain)")
    ax.plot(gaps, c_pc, "s-",  color=CORAL,    lw=1.7, ms=4.2, label="Phase (pca20)")
    ax.plot(gaps, c_pl, "s--", color=CORAL_L,  lw=1.3, ms=3.8, mfc="white", label="Phase (plain)")

    for g, v in zip(gaps, u_pc):
        ax.text(g, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=COBALT)
    for g, v in zip(gaps, u_pl):
        ax.text(g, v - 2.3, f"{v:.0f}%", ha="center", va="top", fontsize=5.9, color=COBALT)

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["~7 mo", "~14 mo", "~21 mo"], fontsize=6.6)
    ax.set_xlim(0.7, 3.35); ax.set_ylim(44, 86)
    ax.set_ylabel("Rank-1 (%, gallery 12)")
    ax.set_title("Same 24 people (H3)", loc="left", pad=16)
    ax.legend(ncol=2, frameon=False, loc="lower left", fontsize=5.6, handletextpad=0.25, columnspacing=0.5)
    panel_tag(ax, "c", x=-0.26, y=1.18)

    save(fig, "fig7_preregistered_ds3")


if __name__ == "__main__":
    make_fig5()
    make_fig6()
    make_fig7()
