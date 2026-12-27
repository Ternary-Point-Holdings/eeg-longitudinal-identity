# Session Identity Is Not Longitudinal Identity: Auditing and Calibrating EEG Foundation Models Across Years

**Author:** Nishant Bhargava (Ternary Point Holdings — Independent Research; Undergraduate Student, Purdue University)  
**Correspondence:** `nbhargava@ternarypoint.com` · `bharga57@purdue.edu`

---

## Overview

This repository contains the manuscript source, compiled PDF, vector figures, figure-generation scripts, analysis pipeline, per-participant result outputs, and locally frozen pre-analysis protocol (`brain_pilot/PRE_REGISTRATION.md`, SHA-256 `0ae64a7b3271ac2e029fad6fd890a492fe6cbcf8e2486d185af8ba272d164678`) for our multi-year longitudinal audit of frozen EEG foundation models.

We evaluate four public frozen EEG foundation models—**Meta Universal Brain Model (UBM v0.1)** (`facebook/universal-brain-{tiny,small,base}`, released Dec 9, 2026), **LaBraM-Base**, **CBraMod**, and **REVE-Base**—alongside identical-architecture random-weight twins and training-free microvolt classical baselines (**Band Power**, **Multi-Band Connectivity**, and **Complex Phase Coherency**) across three public OpenNeuro longitudinal cohorts totaling **313 healthy adults (307 multi-visit)**:

| Cohort | OpenNeuro ID | Site / Ref / Mains | Multi-Visit *N* | Retest Cadence |
|---|---|---|---:|---|
| Dortmund Vital Study | [`ds005385`](https://doi.org/10.18112/openneuro.ds005385.v1.0.3) (v1.0.3) | Germany / FCz / 50 Hz | 208 | 2 h; mean 5.17 yr |
| Southwest University | [`ds004148`](https://doi.org/10.1038/s41597-022-01607-9) | China / FCz / 50 Hz | 60 | 90 min; ~30 d |
| Henao Holdout | [`ds007176`](https://doi.org/10.18112/openneuro.ds007176.v1.0.2) (v1.0.2) | Colombia / M2 / 60 Hz | 39 (A) / 24 (C) | ~7, ~14, ~21 mo |

A fourth dataset, COG-BCI ([Zenodo 7413650](https://doi.org/10.5281/zenodo.7413650); Toulouse, 29 adults, three weekly sessions), is used only to test the within-visit clock.

## Headline Findings

1. **Within-recording saturation vs. cross-visit degradation:** Open-set Equal Error Rate (EER) on plain eyes-closed UBM rises from `0.3% → 12.2%` at 5 years on Dortmund (`0.0% → 14.0%` on SWU; `0.0% → 19.8%` on `ds007176`), and exact 8-s single-window linear probes drop from `99–100%` to `33–56%`.
2. **Ambient-space calibration & 20-D NAP:** Applying regularized WCCN directly in ambient space (without a 100-D PCA bottleneck) reverses an apparent whitening failure everywhere; projecting out 20 same-day nuisance directions recovers `+6` to `+15` percentage points across years, matching full-space same-day whitening within `0.5` pts.
3. **Zero-parameter 50/50 neural–classical fusion:** UBM (`_pc`) and Complex Phase Coherency (CAR) fail on partly different participants (`ρ = 0.60`). Averaging standardized scores with zero tuned weights beats both constituents across all 6 cohort–state cells, cutting 5-year Dortmund EER to **`3.7%`** (`93.7%` Rank-1).
4. **Pretraining controls & group-vs.-individual dissociation:** For fixed architectures, pretraining raises cross-visit accuracy by `+34.5` to `+51.4` pts over identical random-weight twins, while population-level sex, age, eye-state, and cognitive decoding remain 5-year stable.
5. **Pre-specified holdout validation:** On untouched `ds007176`, **6 of 8** pre-specified directional hypotheses confirmed under Holm–Bonferroni control in both primary EC and secondary EO analyses with zero contradictions (H3 and H8 unconfirmed and reported transparently).
6. **A within-visit clock shared by strangers:** a before-versus-after direction learned in Dortmund orders the start and end of a session in 29 new COG-BCI participants with **`85.8%`** accuracy (chance `50%`; best pre-set simple baseline `60.9%`). Its pre-set tests for a *personal* change (`58.6%`, needed `65%`) and for *material benchmark inflation* (`+3.6` and `+0.6` pts, needed `5`) both failed. The cause of the clock is unknown.

## Repository Structure

```text
.
├── paper/
│   ├── main.pdf                  # Compiled 24-page preprint
│   ├── main.tex                  # LaTeX source
│   ├── arxiv_modern.sty          # Custom portable arXiv preprint style
│   ├── references.bib            # Primary-verified BibTeX references
│   ├── main.bbl                  # Compiled bibliography for arXiv
│   ├── figures/                  # Vector PDF figures (fig1–fig8, fig6_emergent, figS1)
│   └── scripts/                  # Deterministic figure-generation scripts (read-only on results/)
└── brain_pilot/
    ├── PRE_REGISTRATION.md       # Locally frozen pre-analysis protocol for ds007176
    ├── logs/v3_prereg_hash.txt   # Local UTC timestamp & SHA-256 hash prior to EEG download
    ├── RESULTS.md                # Full chronological experiment log
    ├── clock/                    # Within-visit clock: hashed rules, code, outputs (see its README)
    ├── *.py                      # Feature extraction, calibration, fusion & stats scripts
    └── results/                  # Logged JSON/TXT summaries and per-participant outputs
```

## Reproducing Figures and Paper Locally (Zero GPU Required)

All figures and tables in `paper/` are generated deterministically from the logged JSON files in `brain_pilot/results/` (the clock figure from `paper/scripts/clock_figure_data.json`):

```bash
# 1. Regenerate all vector figures (Python 3.10+, numpy, scipy, matplotlib)
python paper/scripts/make_fig1.py
python paper/scripts/make_figs_2_3_4.py
python paper/scripts/make_figs_5_6_7.py
python paper/scripts/make_fig_mechanisms.py
python paper/scripts/make_fig8_clock.py

# 2. Compile the LaTeX preprint
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

*(Note: raw OpenNeuro EEG recordings are not mirrored here and can be downloaded directly from OpenNeuro (COG-BCI: Zenodo) via the DOIs listed above. Model weights are fetched directly from their official Hugging Face / `universal-brain` / `braindecode` releases.)*

## License

Code, analysis scripts, and figure scripts are released under the **MIT License** (see `LICENSE`). Underlying EEG recordings remain subject to their original dataset licenses, and pretrained foundation-model checkpoints remain subject to their respective model licenses (e.g., CC BY-NC 4.0 for Meta UBM v0.1 weights).
