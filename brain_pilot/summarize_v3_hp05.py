"""Fairness check: 0.5-75 Hz input versus 0.1-75 Hz for classical baselines, LaBraM and Meta's base model. Local, exploratory.
  python -I summarize_v3_hp05.py > results/v3_hp05_summary.txt
"""
import json
import pathlib

import numpy as np

here = pathlib.Path(__file__).parent / "results"
rng = np.random.default_rng(0); B = 10000
PAIRS = [("band_power_car_f05", "band_power_car"), ("connectivity_car_f05", "connectivity_car"), ("coh_complex_car_f05", "coh_complex_car"),
         ("labram_f05_75_perchannel", "labram_pretrained_perchannel"), ("labram_f05_75_mean", "labram_pretrained_mean"),
         ("ubm_base_f05_75_perchannel", "ubm_base_pretrained_perchannel"), ("ubm_base_f05_75_mean", "ubm_base_pretrained_mean")]


def paired(a, b):
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100; d = d[~np.isnan(d)]
    bs = rng.choice(d, (B, len(d))).mean(1); sg = rng.choice([-1, 1], (B, len(d)))
    p = ((np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (B + 1)
    return f"{d.mean():+6.1f} [{np.percentile(bs, 2.5):+6.1f}, {np.percentile(bs, 97.5):+6.1f}] p={p:.4f}"


print("EXPLORATORY fairness check: the same method fed 0.5-75 Hz windows instead of 0.1-75 Hz. Later-visit matching, top-1 %, paired over people (uncorrected).")
print("Meta's own input processor applies a 0.1-75 Hz band-pass and 50/60 Hz notches itself (read from the processor's settings), so 0.1 Hz is that model's own setting.")
for ds in ("dortmund", "swu"):
    h = json.load(open(here / f"v3_cached_{ds}_hp05.json")); hp = json.load(open(here / f"v3_cached_{ds}_hp05_perperson.json"))
    b = json.load(open(here / f"v3_cached_{ds}_all.json")); bp = json.load(open(here / f"v3_cached_{ds}_all_perperson.json"))
    assert h["subs"] == b["subs"] and h["gallery"] == b["gallery"]
    print(f"\n################ {ds}: {h['n']} people, gallery {h['gallery']}")
    for eye in ("EC", "EO"):
        print(f"== {ds} {eye}:   0.1 Hz -> 0.5 Hz  [paired difference]   for plain | 20 same-day directions removed | full-space same-day matcher;  then EER plain 0.1 -> 0.5")
        for new, old in PAIRS:
            if new not in h["results"][eye]:
                continue
            row = []
            for v in ("plain", "drift_m20", "same_day|amb_r0.1"):
                x, y = h["results"][eye][new][v]["cross_visit"], b["results"][eye][old][v]["cross_visit"]
                row.append(f"{y['r1'] * 100:5.1f} -> {x['r1'] * 100:5.1f} [{paired(hp[f'{eye}|{new}|{v}|cross_visit']['r1'], bp[f'{eye}|{old}|{v}|cross_visit']['r1'])}]")
            x, y = h["results"][eye][new]["plain"]["cross_visit"], b["results"][eye][old]["plain"]["cross_visit"]
            print(f"   {old:32s} " + " | ".join(row) + f" | EER {y['eer'] * 100:4.1f} -> {x['eer'] * 100:4.1f}")
        k = lambda n, v: hp[f"{eye}|{n}|{v}|cross_visit"]["r1"]  # noqa: E731
        if "ubm_base_f05_75_perchannel" in h["results"][eye]:
            for v in ("plain", "drift_m20"):
                print(f"   at 0.5 Hz, Meta per electrode vs phase coupling [{v}]: {paired(k('ubm_base_f05_75_perchannel', v), k('coh_complex_car_f05', v))}")
        for v in ("plain", "drift_m20"):
            print(f"   at 0.5 Hz, LaBraM per electrode vs phase coupling [{v}]: {paired(k('labram_f05_75_perchannel', v), k('coh_complex_car_f05', v))}")
h = json.load(open(here / "v3_ds007176_hp05.json")); hp = json.load(open(here / "v3_ds007176_hp05_perperson.json"))
b = json.load(open(here / "v3_ds007176_analysis.json")); bp = json.load(open(here / "v3_ds007176_analysis_perperson.json")); fz = json.load(open(here / "v3_ds007176_fusion.json"))
assert h["subs"] == b["subs"]
arr = lambda d, k: np.array([np.nan if v is None else v for v in d[k]], float)  # noqa: E731
print(f"\n################ ds007176: {b['n_multi']} people with repeat visits, gallery about 10 (same splits as the pre-registered run; this comparison itself is NOT pre-registered)")
X = "all_cross_visit"
for eye in ("EC", "EO"):
    print(f"== ds007176 {eye}:   0.1 Hz -> 0.5 Hz  [paired difference]   for plain | top-20 variance directions removed | later visits, earlier-visit directions removed;  then EER plain 0.1 -> 0.5")
    for new, old in PAIRS:
        row = []
        for v, rung in (("plain", X), ("pca_m20", X), ("nap_fwd_m20", "future")):
            x, y = h["results"]["A"][eye][new][v][rung], b["results"]["A"][eye][old][v][rung]
            row.append(f"{y['r1'] * 100:5.1f} -> {x['r1'] * 100:5.1f} [{paired(arr(hp, f'A|{eye}|{new}|{v}|{rung}'), arr(bp, f'A|{eye}|{old}|{v}|{rung}'))}]")
        x, y = h["results"]["A"][eye][new]["plain"][X], b["results"]["A"][eye][old]["plain"][X]
        print(f"   {old:32s} " + " | ".join(row) + f" | EER {y['eer'] * 100:4.1f} -> {x['eer'] * 100:4.1f}")
    for v in ("plain", "pca_m20"):
        print(f"   at 0.5 Hz, Meta per electrode vs phase coupling [{v}]: {paired(arr(hp, f'A|{eye}|ubm_base_f05_75_perchannel|{v}|{X}'), arr(hp, f'A|{eye}|coh_complex_car_f05|{v}|{X}'))}")
    F5, F1 = h["results"]["A"][eye]["fusion"], fz["results"]["A"][eye]["fusion"]
    for v in ("plain", "pca_m20", "nap_fwd_m20"):
        c = lambda F, k: f"{F[f'{k}|{v}'][X]['r1'] * 100:5.1f} ({F[f'{k}|{v}'][X]['eer'] * 100:4.1f})"  # noqa: E731
        print(f"   fusion [{v:11s}] top-1 (EER on standardised scores): 0.1 Hz: Meta {c(F1, 'ubm_alone')} phase {c(F1, 'coh_alone')} 50/50 {c(F1, 'fuse2')}  ||  0.5 Hz: Meta {c(F5, 'ubm_alone')} phase {c(F5, 'coh_alone')} 50/50 {c(F5, 'fuse2')}")
