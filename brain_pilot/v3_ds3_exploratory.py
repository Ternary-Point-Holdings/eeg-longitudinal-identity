"""Exploratory (NOT pre-registered) paired comparisons on ds007176. Local.  python -I v3_ds3_exploratory.py > results/v3_ds007176_exploratory.txt"""
import json
import pathlib

import numpy as np

here = pathlib.Path(__file__).parent / "results"
pp = json.load(open(here / "v3_ds007176_analysis_perperson.json")); r = json.load(open(here / "v3_ds007176_analysis.json"))
rng = np.random.default_rng(1); B = 10000; X = "all_cross_visit"


def arr(k):
    return np.array([np.nan if v is None else v for v in pp[k]], float)


def paired(a, b):
    d = (a - b) * 100; d = d[~np.isnan(d)]; bs = rng.choice(d, (B, len(d))).mean(1); sg = rng.choice([-1, 1], (B, len(d)))
    p = ((np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (B + 1)
    return f"{d.mean():+6.1f} [{np.percentile(bs, 2.5):+6.1f}, {np.percentile(bs, 97.5):+6.1f}] p={p:.4f} (n={len(d)})"


print("EXPLORATORY comparisons on ds007176 (not pre-registered, uncorrected). Design A, all cross-visit pairs, points.")
for eye in ("EC", "EO"):
    k = lambda n, v="plain", rung=X: arr(f"A|{eye}|{n}|{v}|{rung}")  # noqa: E731
    f = lambda lab, v="plain": arr(f"A|{eye}|fusion|{lab}|{v}|{X}")  # noqa: E731
    print(f"\n== {eye}")
    for lab, a, b in [("REVE final: 0.5-75 vs 0.1-75 Hz, plain", k("reve_f05_75_final_perchannel"), k("reve_f01_75_final_perchannel")),
                      ("REVE final: 0.5-99.5 vs 0.5-75 Hz, plain", k("reve_f05_99_final_perchannel"), k("reve_f05_75_final_perchannel")),
                      ("CBraMod: 0.3-75 vs 0.1-75 Hz, plain", k("cbramod_pretrained_perchannel"), k("cbramod_f01_75_perchannel")),
                      ("REVE 0.5-75: block-11 vs final, cross-fitted full-space matcher", k("reve_f05_75_b11_perchannel", "cross|amb_r0.1"), k("reve_f05_75_final_perchannel", "cross|amb_r0.1")),
                      ("REVE 0.1-75: block-11 vs final, plain", k("reve_f01_75_b11_perchannel"), k("reve_f01_75_final_perchannel")),
                      ("UBM per-electrode vs amplitude correlation (car), plain", k("ubm_base_pretrained_perchannel"), k("connectivity_car")),
                      ("UBM per-electrode vs band power (car), top-20 removed", k("ubm_base_pretrained_perchannel", "pca_m20"), k("band_power_car", "pca_m20")),
                      ("average reference: phase coupling car vs original, plain", k("coh_complex_car"), k("coh_complex_orig")),
                      ("average reference: amplitude correlation car vs original, plain", k("connectivity_car"), k("connectivity_orig")),
                      ("50/50 fusion vs UBM alone, plain", f("fuse2"), f("ubm_alone")), ("50/50 fusion vs phase coupling alone, plain", f("fuse2"), f("coh_alone"))]:
        print(f"   {lab:70s} {paired(a, b)}")
    u = r["results"]["A"][eye]["ubm_base_pretrained_perchannel"]["plain"]
    print("   UBM per-electrode, plain, by rung (accuracy %, people scored):", {g: (round(u[g]["r1"] * 100, 1), u[g]["n_people"]) for g in ("within_recording", "gap_1", "gap_2", "gap_3", X, "future")},
          "| EER within recording", round(u["within_recording"]["eer"] * 100, 1))
