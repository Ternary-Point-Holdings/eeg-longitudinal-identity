# Within-visit clock (paper Section 3.7 and Appendix A.5)

| Folder | What it holds |
|---|---|
| `hidden-clock/` | Clock direction fitted on Dortmund (`ds005385`), applied to SWU (`ds004148`) and `ds007176`: written specification, code, outputs |
| `change-signature/` | Dortmund test of whether a person's own two-hour change returns five years later (source of the 83.0% in Section 3.7) |
| `confirm/` | Tests on 29 new people (COG-BCI) and the task-order tests: hashed rules, one amendment, code, per-person outputs, and `REPORT.md` |
| `cogbci_download/` | Resumable download of the COG-BCI files from [Zenodo 7413650](https://doi.org/10.5281/zenodo.7413650) |

**Outcomes.** The shared clock passed its pre-set rule (85.8%). The personal-change test (58.6%, needed 65%) and the benchmark-inflation test
(+3.6 and +0.6 points, needed 5 in both datasets) failed. No threshold was changed.

**Rules.** `confirm/SPEC.md` was hashed locally before any COG-BCI EEG was downloaded; it was not posted on a public registry. Check with
`sha256sum -c SPEC.sha256` (the line with the date is not a checksum and gives a warning). The `SPEC.md` files are unedited working documents.

**Running the code.** The scripts use absolute paths from the machine they were run on, and were run from a folder called
`brain_pilot/breakthrough` instead of `brain_pilot/clock`; only that path was changed here. Extracted model features (`local_data/`) and EEG
recordings are not included. Without them, `paper/scripts/make_fig8_clock.py` still redraws Figure 9 from `clock_figure_data.json`.
