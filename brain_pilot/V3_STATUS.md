# Version 3 status: Waves 0–3 complete (10 Dec 2026)

Plan followed: `../independent_review_2/HANDOFF_IMAGING_NEUROSCIENCE.md` (Waves 0–3, $10 hard cap on Modal profile `nishxnt-97`).
Write-up: `RESULTS.md`, "Version 3" (sections 0–13). Nothing is running on Modal.

| Wave | State | Results |
|---|---|---|
| 0: pre-registration, corrected statistics, dataset check | done | `PRE_REGISTRATION.md` (frozen; hash in `logs/v3_prereg_hash.txt`), `results/v3_local_audit_fixed.txt` |
| 1: verification metrics, full-space matcher, fusion, galleries, forensics, tuned decoding | done | `results/v3_wave1_summary.txt` |
| 2: filters and layers for REVE and CBraMod, window-level probe | done | `results/v3_wave2_summary.txt`, `results/v3_ablations_probe_{dortmund,swu}.json` |
| 3: third dataset ds007176, eight pre-registered tests | done: 6 confirmed, 2 not confirmed, 0 contradicted | `results/v3_ds007176_confirmatory.txt`, `results/v3_ds007176_exploratory.txt` |

Data on the Modal volume `brain-pilot`: `v3/abl/` (extra filters), `v3/feats_abl/`, `v3/ds007176/`, `v3/feats/ds007176/`,
`v3/results/` (every analysis, including the four parts `ds007176_analysis_{A,C}_{EC,EO}.json`).

## Not done

- Wave 4 of the handoff (figures, literature verification, manuscript outline): not requested yet.
- (Done 10 Dec) 0.5 Hz fairness check for classical baselines, LaBraM and Meta's model on all three datasets:
  `RESULTS.md` section 14, `results/v3_hp05_summary.txt`. Nothing left to run for it.
- Literature: *The Identity Trap* (arXiv 2606.06647) and *DEFT* (arXiv 2610.14497) were read in full by the second reviewer
  (`../independent_review_2/REVIEW.md`, section 3.2). Four papers still need a direct full-text check before they are cited:
  Wang 2022, Henao 2026, Gebregergis 2026 and Goldstein 2026.
- Reporting sub-005 (broken visit-2 recording) and sub-516 (possible labelling mix-up) to the Dortmund dataset's authors.

## Spend (estimate, not checked against the Modal dashboard)

About $8.70 for version 3 (cap $10), including about $1.65 for the fairness check; about $20 on `nishxnt-97` in total since the rebuild.
