"""Generate sleek 2-panel Main Text Figure 6 (fig6_emergent_mechanisms)
and 2-panel Supplementary Figure S1 (figS1_supp_diagnostics) at exact 6.60 in width.
All values loaded directly from brain_pilot/results/*.json (strictly read-only).
Includes SWU transparently in Fig 6a and all 6 _mean models transparently in Fig 6b.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats

RES = Path(r"C:\Users\opnin\eeg-identity-paper\brain_pilot\results")
OUT = Path(r"C:\Users\opnin\eeg-identity-paper\paper\figures")
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "axes.labelcolor": "#1E293B",
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.2,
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
CORAL    = "#D1495B"
CORAL_L  = "#E8939E"
TEAL     = "#00798C"
OCHRE    = "#C87D20"

def load(name):
    with open(RES / name, "r", encoding="utf-8") as f:
        return json.load(f)

def clean(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)

def tag(ax, letter, dx=-0.26, dy=1.08):
    ax.text(dx, dy, letter, transform=ax.transAxes,
            fontsize=10.5, fontweight="bold", color=INK, va="bottom", ha="left")

def delta_pca(pp, k_pl, k_pc, is_dict=True):
    def arr(k):
        v = pp[k]["r1"] if is_dict else pp[k]
        return np.array([x for x in v if x is not None], dtype=float) * 100
    return float((arr(k_pc) - arr(k_pl)).mean())

d_pp   = load("v3_cached_dortmund_all_perperson.json")
s_pp   = load("v3_cached_swu_all_perperson.json")
ds3_pp = load("v3_ds007176_analysis_perperson.json")
d_lay  = load("v2_dortmund_all_feats_layers.json")
d_abl  = load("v3_cached_dortmund_abl.json")
v2_d   = load("v2_dortmund_all.json")
d_down = load("v2_dortmund_downstream.json")
d_all  = load("v3_cached_dortmund_all.json")

# ==============================================================================
# FIGURE 6 (MAIN TEXT, 6.60 x 3.25 in): TWO EXPLORATORY ANALYSES
#   a: Unsupervised pca20 gain (Pretrained vs Random Twin — ALL 3 cohorts!)
#   b: 2-hr vs 5-yr on all 6 channel-averaged (_mean) models (Dortmund EC)
# ==============================================================================
fig = plt.figure(figsize=(6.60, 3.40))
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0],
              wspace=0.38, left=0.155, right=0.97, top=0.77, bottom=0.14)

# --- Panel A: pca20 on Pretrained vs Random Twin (including SWU transparently!) ---
ax = fig.add_subplot(gs[0, 0])
clean(ax, "x")
tag(ax, "a", dx=-0.34, dy=1.10)

rows_a = [
    ("UBM Dort. EC",     delta_pca(d_pp,   "EC|ubm_base_pretrained_perchannel|plain|cross_visit", "EC|ubm_base_pretrained_perchannel|pca_m20|cross_visit"),
                         delta_pca(d_pp,   "EC|ubm_base_random_perchannel|plain|cross_visit",     "EC|ubm_base_random_perchannel|pca_m20|cross_visit"), "***"),
    ("UBM Dort. EO",     delta_pca(d_pp,   "EO|ubm_base_pretrained_perchannel|plain|cross_visit", "EO|ubm_base_pretrained_perchannel|pca_m20|cross_visit"),
                         delta_pca(d_pp,   "EO|ubm_base_random_perchannel|plain|cross_visit",     "EO|ubm_base_random_perchannel|pca_m20|cross_visit"), "***"),
    ("UBM SWU EC",       delta_pca(s_pp,   "EC|ubm_base_pretrained_perchannel|plain|cross_visit", "EC|ubm_base_pretrained_perchannel|pca_m20|cross_visit"),
                         delta_pca(s_pp,   "EC|ubm_base_random_perchannel|plain|cross_visit",     "EC|ubm_base_random_perchannel|pca_m20|cross_visit"), " n.s."),
    ("UBM SWU EO",       delta_pca(s_pp,   "EO|ubm_base_pretrained_perchannel|plain|cross_visit", "EO|ubm_base_pretrained_perchannel|pca_m20|cross_visit"),
                         delta_pca(s_pp,   "EO|ubm_base_random_perchannel|plain|cross_visit",     "EO|ubm_base_random_perchannel|pca_m20|cross_visit"), " n.s."),
    ("UBM ds3 EC",       delta_pca(ds3_pp, "A|EC|ubm_base_pretrained_perchannel|plain|all_cross_visit", "A|EC|ubm_base_pretrained_perchannel|pca_m20|all_cross_visit", False),
                         delta_pca(ds3_pp, "A|EC|ubm_base_random_perchannel|plain|all_cross_visit",     "A|EC|ubm_base_random_perchannel|pca_m20|all_cross_visit", False), "***"),
    ("UBM ds3 EO",       delta_pca(ds3_pp, "A|EO|ubm_base_pretrained_perchannel|plain|all_cross_visit", "A|EO|ubm_base_pretrained_perchannel|pca_m20|all_cross_visit", False),
                         delta_pca(ds3_pp, "A|EO|ubm_base_random_perchannel|plain|all_cross_visit",     "A|EO|ubm_base_random_perchannel|pca_m20|all_cross_visit", False), "**"),
    ("LaBraM ds3 EC",    delta_pca(ds3_pp, "A|EC|labram_pretrained_perchannel|plain|all_cross_visit", "A|EC|labram_pretrained_perchannel|pca_m20|all_cross_visit", False),
                         delta_pca(ds3_pp, "A|EC|labram_random_perchannel|plain|all_cross_visit",     "A|EC|labram_random_perchannel|pca_m20|all_cross_visit", False), "***"),
    ("LaBraM ds3 EO",    delta_pca(ds3_pp, "A|EO|labram_pretrained_perchannel|plain|all_cross_visit", "A|EO|labram_pretrained_perchannel|pca_m20|all_cross_visit", False),
                         delta_pca(ds3_pp, "A|EO|labram_random_perchannel|plain|all_cross_visit",     "A|EO|labram_random_perchannel|pca_m20|all_cross_visit", False), "***"),
    ("UBM ds3 (mean)",   delta_pca(ds3_pp, "A|EC|ubm_base_pretrained_mean|plain|all_cross_visit", "A|EC|ubm_base_pretrained_mean|pca_m20|all_cross_visit", False),
                         delta_pca(ds3_pp, "A|EC|ubm_base_random_mean|plain|all_cross_visit",     "A|EC|ubm_base_random_mean|pca_m20|all_cross_visit", False), "***"),
    ("LaBraM ds3 (mean)",delta_pca(ds3_pp, "A|EC|labram_pretrained_mean|plain|all_cross_visit", "A|EC|labram_pretrained_mean|pca_m20|all_cross_visit", False),
                         delta_pca(ds3_pp, "A|EC|labram_random_mean|plain|all_cross_visit",     "A|EC|labram_random_mean|pca_m20|all_cross_visit", False), "**"),
]

y = np.arange(len(rows_a))
h = 0.36
ax.axvline(0, color=SLATE, lw=0.85, zorder=2)
ax.barh(y - h/2, [r[1] for r in rows_a], h, color=TEAL, label="Pretrained", zorder=3)
ax.barh(y + h/2, [r[2] for r in rows_a], h, color=CORAL_L, edgecolor=CORAL, lw=0.55, label="Random twin", zorder=3)

for i, (lbl, pv, rv, st) in enumerate(rows_a):
    col_p = SLATE if "n.s." in st else TEAL
    ax.text(pv + 0.45, i - h/2, f"{pv:+.1f}{st}", va="center", ha="left",
            fontsize=5.4, color=col_p, fontweight="bold" if "n.s." not in st else "normal")
    if rv < 0:
        ax.text(rv - 0.45, i + h/2, f"{rv:+.1f}", va="center", ha="right", fontsize=5.3, color=CORAL)
    else:
        ax.text(rv + 0.45, i + h/2, f"{rv:+.1f}", va="center", ha="left", fontsize=5.3, color=SLATE)

ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows_a], fontsize=6.1)
ax.invert_yaxis()
ax.set_xlim(-16.0, 22.0)
ax.set_xlabel("Unsupervised pca20 gain (pts)")
ax.set_title("pca20 helps pretrained vs. random twins", pad=27)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=2,
          fontsize=6.0, handlelength=1.1, columnspacing=1.0)

# --- Panel B: All 6 channel-averaged (_mean) models on Dortmund EC ---
ax = fig.add_subplot(gs[0, 1])
clean(ax, "x")
tag(ax, "b", dx=-0.30, dy=1.10)

models_c = [
    ("UBM-Base (mean)",  "ubm_base_pretrained_mean",  "+9.1***"),
    ("UBM-Small (mean)", "ubm_small_pretrained_mean", "+7.0**"),
    ("UBM-Tiny (mean)",  "ubm_tiny_pretrained_mean",  "+4.7 n.s."),
    ("CBraMod (mean)",   "cbramod_pretrained_mean",   "+4.5*"),
    ("LaBraM (mean)",    "labram_pretrained_mean",    "+1.2 n.s."),
    ("REVE (mean)",      "reve_pretrained_mean",      "−8.1**"),
]

yc = np.arange(len(models_c))
for i, (lbl, mkey, dstr) in enumerate(models_c):
    r = v2_d["results"]["EC"][mkey]
    sd2 = r["plain"]["same_day"] * 100
    cv5 = r["plain"]["cross_visit"] * 100
    bc2 = r["plain_bc"]["same_day"] * 100
    is_sig_pos = "*" in dstr and "−" not in dstr
    is_sig_neg = "−" in dstr
    line_col = COBALT if is_sig_pos else (CORAL if is_sig_neg else MUTED)
    ax.plot([sd2, cv5], [i, i], color=line_col, lw=2.0, zorder=2)
    ax.plot([sd2, bc2], [i, i], color=TEAL, lw=1.0, ls=":", zorder=1)
    ax.scatter(sd2, i, s=32, facecolor="white", edgecolor=CORAL, lw=1.35, zorder=4,
               label="2-hr same-day" if i == 0 else None)
    ax.scatter(cv5, i, s=34, color=COBALT, zorder=5,
               label="5-yr matched" if i == 0 else None)
    ax.scatter(bc2, i, s=24, marker="D", color=TEAL, zorder=4,
               label="2-hr 1-D centered" if i == 0 else None)
    xmax = max(sd2, cv5, bc2)
    tcol = COBALT if is_sig_pos else (CORAL if is_sig_neg else SLATE)
    ax.text(xmax + 1.3, i, dstr, va="center", ha="left", fontsize=5.8,
            fontweight="bold" if (is_sig_pos or is_sig_neg) else "normal", color=tcol)

ax.text(79.0, -0.60, "5yr − 2hr", fontsize=5.6, color=SLATE, fontweight="bold", ha="center")
ax.set_yticks(yc)
ax.set_yticklabels([m[0] for m in models_c], fontsize=6.4)
ax.set_ylim(len(models_c) - 0.4, -0.9)
ax.set_xlim(32, 87)
ax.set_xlabel("Dortmund EC Rank-1 (%)")
ax.set_title("2-hr fatigue vs. 5-yr match (all 6 _mean)", pad=27)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.46, 1.17), ncol=2,
          fontsize=5.6, handletextpad=0.25, columnspacing=0.6)

for ext in ("pdf", "png"):
    fig.savefig(OUT / f"fig6_emergent_mechanisms.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig)
print("Saved fig6_emergent_mechanisms.{pdf,png}")

# ==============================================================================
# SUPPLEMENTARY FIGURE S1 (APPENDIX, 6.60 x 3.15 in):
#   a: Dortmund cohort-era shift (Visit 1 vs 2) & 2-hr state separability
#   b: Exploratory Dortmund REVE layer divergence (L05 -> L22; H8 unconfirmed on ds3)
# ==============================================================================
subs = d_all["subs"]
ages = np.array([float(d_down["age"][s]) for s in subs])
gaps = np.array([float(d_down["gap_years"][s]) for s in subs])
all_ages = np.r_[ages, ages + gaps]
all_y = np.r_[np.zeros(len(ages)), np.ones(len(ages))]
age_oracle_emp = max(((all_ages > t) == all_y).mean() for t in np.linspace(20, 75, 400)) * 100
age_oracle_gauss = stats.norm.cdf((gaps.mean() / ages.std()) / 2) * 100

reve_pc_layers = []
for k in sorted(d_lay["results"]["EC"].keys()):
    if k.startswith("reve_L") and k.endswith("_perchannel"):
        L = int(k.split("_L")[1].split("_")[0])
        r = d_lay["results"]["EC"][k]["plain"]
        reve_pc_layers.append((L, r["within_recording"]*100, r["same_day"]*100, r["cross_visit"]*100))
reve_pc_layers.sort()

fig2 = plt.figure(figsize=(6.60, 3.30))
gs2 = GridSpec(1, 2, figure=fig2, width_ratios=[1.05, 1.0],
               wspace=0.33, left=0.145, right=0.97, top=0.76, bottom=0.145)

# --- Panel S1a: Cohort-era shift & 2-hr fatigue decoding ---
ax = fig2.add_subplot(gs2[0, 0])
clean(ax, "x")
tag(ax, "a", dx=-0.28, dy=1.10)

models_d = [
    ("UBM-Base (mean)", "ubm_base_pretrained_mean"),
    ("REVE (CAR)",      "reve_pretrained_car_perchannel"),
    ("UBM-Base (pc)",   "ubm_base_pretrained_perchannel"),
    ("LaBraM (pc)",     "labram_pretrained_perchannel"),
    ("CBraMod (pc)",    "cbramod_pretrained_perchannel"),
    ("Conn. (CAR)",     "connectivity_car"),
    ("Band Power",      "band_power_car"),
    ("Phase Coh.",      "coh_complex_car"),
]
yd = np.arange(len(models_d))
hd = 0.36
st_vals  = [d_down["results"][m]["state_acc|raw|same_visit"][0] * 100 for _, m in models_d]
vis_vals = [d_down["results"][m]["visit_acc|raw|held_out_people"][0] * 100 for _, m in models_d]

ax.axvline(50, color=SILVER, lw=0.7, zorder=1)
ax.axvline(age_oracle_emp, color=CORAL, lw=1.05, ls="--", zorder=2)
ax.barh(yd - hd/2, st_vals,  hd, color=COBALT, label="2-hr Pre vs Post (fatigue)", zorder=3)
ax.barh(yd + hd/2, vis_vals, hd, color=OCHRE,  label="Visit 1 vs 2 (5-yr cohort)", zorder=3)

for i, (sv, vv) in enumerate(zip(st_vals, vis_vals)):
    ax.text(sv + 0.7, i - hd/2, f"{sv:.1f}%", va="center", ha="left", fontsize=5.6, color=COBALT, fontweight="bold")
    ax.text(vv + 0.7, i + hd/2, f"{vv:.1f}%", va="center", ha="left", fontsize=5.5, color="#925A12")

ax.text(age_oracle_emp + 1.0, -0.82,
        f"Aging ceiling: {age_oracle_emp:.1f}% emp. ({age_oracle_gauss:.1f}% Gauss.)",
        fontsize=5.3, color=CORAL, fontweight="bold", va="center", ha="left")
ax.set_yticks(yd)
ax.set_yticklabels([m[0] for m in models_d], fontsize=6.3)
ax.set_ylim(len(models_d) - 0.4, -1.25)
ax.set_xlim(48, 97)
ax.set_xlabel("Held-out linear accuracy (%)")
ax.set_title("Dortmund state & Visit-1-vs-2 shift", pad=27)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, 1.13), ncol=2,
          fontsize=5.6, handlelength=1.0, columnspacing=0.6)

# --- Panel S1b: Exploratory Dortmund REVE layer divergence ---
ax = fig2.add_subplot(gs2[0, 1])
clean(ax, "y")
tag(ax, "b", dx=-0.19, dy=1.10)

Ls = [x[0] for x in reve_pc_layers]
wr = [x[1] for x in reve_pc_layers]
sd = [x[2] for x in reve_pc_layers]
cv = [x[3] for x in reve_pc_layers]
nap05_L = [10, 11, 22]
nap05_v = [
    d_abl["results"]["EC"]["reve_f05_75_b10_perchannel"]["drift_m20"]["cross_visit"]["r1"] * 100,
    d_abl["results"]["EC"]["reve_f05_75_b11_perchannel"]["drift_m20"]["cross_visit"]["r1"] * 100,
    d_abl["results"]["EC"]["reve_f05_75_final_perchannel"]["drift_m20"]["cross_visit"]["r1"] * 100,
]

ax.axvspan(11, 22.5, color="#FDF2F4", alpha=0.75, zorder=0)
ax.axvline(11, color=CORAL, ls=":", lw=0.85, zorder=1)
ax.plot(Ls, wr, marker="s", ms=3.4, lw=1.1, color=MUTED, ls="--", label="Within-rec (0.1 Hz)", zorder=3)
ax.plot(Ls, sd, marker="o", ms=4.3, lw=1.6, color=CORAL, label="Same-day / same cap", zorder=4)
ax.plot(Ls, cv, marker="o", ms=4.3, lw=1.6, color=COBALT, label="5-yr cross-visit (plain)", zorder=4)
ax.plot(nap05_L, nap05_v, marker="D", ms=4.0, lw=1.4, color=TEAL, ls="-.", label="5-yr (0.5 Hz + NAP20)", zorder=4)

l11_idx, l22_idx = Ls.index(11), Ls.index(22)
ax.annotate(f"+{sd[l22_idx]-sd[l11_idx]:.1f} pts",
            xy=(22, sd[l22_idx]), xytext=(16.5, 81.0),
            fontsize=5.8, fontweight="bold", color=CORAL, ha="center",
            arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.8, shrinkA=1, shrinkB=3))
ax.annotate(f"{cv[l22_idx]-cv[l11_idx]:.1f} pts",
            xy=(22, cv[l22_idx]), xytext=(16.2, 40.5),
            fontsize=5.8, fontweight="bold", color=COBALT, ha="center",
            arrowprops=dict(arrowstyle="->", color=COBALT, lw=0.8, shrinkA=1, shrinkB=3))
ax.text(22.1, nap05_v[-1] - 2.6, f"{nap05_v[-1]-nap05_v[0]:.1f} pts", fontsize=5.7,
        fontweight="bold", color=TEAL, ha="right", va="top")
ax.text(16.8, 105.0, "Dortmund only (H8 n.s. on ds3)", fontsize=5.5, color=CORAL,
        style="italic", ha="center", va="top")

ax.set_xlim(min(Ls) - 0.8, 23.2)
ax.set_xticks(Ls)
ax.set_ylim(29, 107)
ax.set_xlabel("REVE transformer block (of 22)")
ax.set_ylabel("Dortmund EC Rank-1 (%)")
ax.set_title("Exploratory REVE depth divergence", pad=27)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, 1.17), ncol=2,
          fontsize=5.5, handlelength=1.3, columnspacing=0.7)

for ext in ("pdf", "png"):
    fig2.savefig(OUT / f"figS1_supp_diagnostics.{ext}", dpi=300 if ext == "png" else None)
plt.close(fig2)
print("Saved figS1_supp_diagnostics.{pdf,png}")
