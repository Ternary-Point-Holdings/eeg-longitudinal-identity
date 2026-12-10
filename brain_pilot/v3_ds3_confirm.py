"""Pre-registered confirmatory scorecard for the third dataset (ds007176). Local, no GPU. Follows PRE_REGISTRATION.md exactly.
  python -I v3_ds3_confirm.py > results/v3_ds007176_confirmatory.txt   (also writes results/v3_ds007176_confirmatory.json)
"""
import hashlib
import json
import pathlib

import numpy as np
from scipy import stats

here = pathlib.Path(__file__).parent / "results"
rng = np.random.default_rng(0); B = 10000
r = json.load(open(here / "v3_ds007176_analysis.json")); pp = json.load(open(here / "v3_ds007176_analysis_perperson.json")); R = r["results"]
U, UR, COH = "ubm_base_pretrained_perchannel", "ubm_base_random_perchannel", "coh_complex_car"


def arr(key):
    return np.array([np.nan if v is None else v for v in pp[key]], float)


def paired(a, b):
    d = (a - b) * 100; d = d[~np.isnan(d)]
    bs = rng.choice(d, (B, len(d))).mean(1); sg = rng.choice([-1, 1], (B, len(d)))
    p = ((np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (B + 1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "p": float(p), "n": int(len(d))}


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(order):
        run = max(run, min(1, ps[j] * (len(ps) - i))); adj[j] = run
    return adj


def fmt(s):
    return f"{s['diff']:+6.1f} [{s['lo']:+6.1f}, {s['hi']:+6.1f}] p={s['p']:.4f} (n={s['n']})"


# REVE filter, by the frozen rule, from the two earlier datasets only
abl = {ds: json.load(open(here / f"v3_cached_{ds}_abl.json"))["results"]["EC"] for ds in ("dortmund", "swu")}
sc = {t: float(np.mean([abl[ds][f"reve_{t}_final_perchannel"]["plain"]["cross_visit"]["r1"] for ds in abl])) * 100 for t in ("f01_75", "f05_75", "f01_99", "f05_99")}
best = max(sc.values()); RT = next(t for t in ("f05_75", "f01_75", "f05_99", "f01_99") if sc[t] >= best - 1.0)
print("pre-registration file hash now:", hashlib.sha256(open(here.parent / "PRE_REGISTRATION.md", "rb").read()).hexdigest(), "| frozen:", open(here.parent / "logs" / "v3_prereg_hash.txt").read().split()[1])
print(f"people: {r['n']} with data; {r['n_multi']} with two or more visits (Design A); {r['n_complete']} with visits V0-V3 (Design C); {r['n_single']} single-visit (training only)")
print("REVE filter by the frozen rule (cross-visit plain accuracy, final layer, per-electrode, eyes closed, mean of Dortmund and SWU):", {k: round(v, 1) for k, v in sc.items()}, "->", RT)

out = {"reve_filter": RT, "reve_filter_scores": sc}
for eye in ("EC", "EO"):
    k = lambda n, v, rung, d="A": arr(f"{d}|{eye}|{n}|{v}|{rung}")  # noqa: E731
    fz = lambda lab, v, rung: arr(f"A|{eye}|fusion|{lab}|{v}|{rung}")  # noqa: E731
    X = "all_cross_visit"
    f_u, f_c = paired(fz("fuse2", "pca_m20", X), fz("ubm_alone", "pca_m20", X)), paired(fz("fuse2", "pca_m20", X), fz("coh_alone", "pca_m20", X))
    h7 = dict(f_u if f_u["diff"] <= f_c["diff"] else f_c); h7["p"] = max(f_u["p"], f_c["p"]) if min(f_u["diff"], f_c["diff"]) > 0 else max(f_u["p"], f_c["p"], 1.0 if min(f_u["diff"], f_c["diff"]) <= 0 and max(f_u["diff"], f_c["diff"]) > 0 else 0)
    T = [("H1 within-recording minus cross-visit (UBM per-electrode, plain); needs >= 15 points", paired(k(U, "plain", "within_recording"), k(U, "plain", X)), 15.0),
         ("H2 cross-visit-fitted matcher minus within-recording-fitted matcher (UBM per-electrode)", paired(k(U, "cross|wccn", X), k(U, "within|wccn", X)), 0.0),
         ("H3 about 7 months minus about 21 months, same 24 people (UBM per-electrode, plain)", paired(k(U, "plain", "gap_1", "C"), k(U, "plain", "gap_3", "C")), 0.0),
         ("H4 top-20 variance directions removed minus plain (UBM per-electrode)", paired(k(U, "pca_m20", X), k(U, "plain", X)), 0.0),
         ("H5 20 directions from visits 1-2 of other people removed minus plain, later visits (UBM per-electrode)", paired(k(U, "nap_fwd_m20", "future"), k(U, "plain", "future")), 0.0),
         ("H6 pretrained minus random-weights twin (UBM per-electrode, top-20 removed); needs > 20 points", paired(k(U, "pca_m20", X), k(UR, "pca_m20", X)), 20.0),
         ("H7 50/50 fusion of UBM + phase coupling beats BOTH (smaller gain shown, larger p used)", h7, 0.0),
         (f"H8 REVE block-11 output minus final output (per-electrode, plain, filter {RT})", paired(k(f"reve_{RT}_b11_perchannel", "plain", X), k(f"reve_{RT}_final_perchannel", "plain", X)), 0.0)]
    adj = holm([t[1]["p"] for t in T])
    print(f"\n################ {'PRIMARY (eyes closed): the eight pre-registered tests, Holm-corrected as one family' if eye == 'EC' else 'SECONDARY (eyes open): the same eight tests, not part of the confirmatory family'}")
    rows = []
    for (lab, s, thr), a in zip(T, adj):
        verdict = "CONFIRMED" if (s["diff"] > 0 and a < 0.05 and s["diff"] >= thr) else ("CONTRADICTED" if (s["diff"] < 0 and a < 0.05) else "NOT CONFIRMED")
        if verdict == "NOT CONFIRMED" and s["diff"] > 0 and a < 0.05:
            verdict += " (direction significant, size threshold not met)"
        print(f"   {lab:104s} {fmt(s)}  Holm p={a:.4f}  -> {verdict}"); rows.append({"test": lab, **s, "holm_p": float(a), "verdict": verdict})
    out[eye] = rows
    print(f"   H7 detail: fusion vs UBM alone {fmt(f_u)}; fusion vs phase coupling alone {fmt(f_c)}")
    A = R["A"][eye]; C = R["C"][eye]; g = lambda n, v, rung, q="r1", D_=A: (f"{D_[n][v][rung][q] * 100:5.1f}" if n in D_ and v in D_[n] and rung in D_[n][v] else "  -  ")  # noqa: E731
    print(f"\n-- {eye}: secondary tests")
    for lab, s in [("H2b the same gain for the random-weights twin (predicted: smaller)", paired(k(UR, "cross|wccn", X), k(UR, "within|wccn", X))),
                   ("H2c difference of those two gains (pretrained minus random)", paired(k(U, "cross|wccn", X) - k(U, "within|wccn", X), k(UR, "cross|wccn", X) - k(UR, "within|wccn", X))),
                   ("H2d within-recording-fitted matcher minus plain (UBM per-electrode; predicted: not above zero)", paired(k(U, "within|wccn", X), k(U, "plain", X))),
                   ("H2e the same with exact full-space whitening (no PCA bottleneck)", paired(k(U, "within|amb_r0.1", X), k(U, "plain", X))),
                   ("H2f full-space: cross-visit-fitted minus within-recording-fitted", paired(k(U, "cross|amb_r0.1", X), k(U, "within|amb_r0.1", X))),
                   ("H3b phase coupling: about 7 months minus about 21 months", paired(k(COH, "plain", "gap_1", "C"), k(COH, "plain", "gap_3", "C"))),
                   ("H3c UBM: about 7 months minus about 14 months", paired(k(U, "plain", "gap_1", "C"), k(U, "plain", "gap_2", "C"))),
                   ("H3d UBM: about 14 months minus about 21 months", paired(k(U, "plain", "gap_2", "C"), k(U, "plain", "gap_3", "C"))),
                   ("H5b UBM averaged: earlier-visit directions minus top-variance directions, later visits", paired(k("ubm_base_pretrained_mean", "nap_fwd_m20", "future"), k("ubm_base_pretrained_mean", "pca_m20", "future"))),
                   ("H5c UBM per-electrode: earlier-visit directions minus top-variance directions, later visits", paired(k(U, "nap_fwd_m20", "future"), k(U, "pca_m20", "future"))),
                   ("H6b UBM per-electrode minus phase coupling (both top-20 removed; predicted inside -10..+10)", paired(k(U, "pca_m20", X), k(COH, "pca_m20", X))),
                   ("H6c UBM per-electrode minus phase coupling (both plain)", paired(k(U, "plain", X), k(COH, "plain", X))),
                   ("H8b REVE block-10 output (the layer tested before) minus final output", paired(k(f"reve_{RT}_b10_perchannel", "plain", X), k(f"reve_{RT}_final_perchannel", "plain", X)))]:
        print(f"   {lab:104s} {fmt(s)}")
    print(f"   equal error rate, UBM per-electrode, all cross-visit pairs: plain {g(U, 'plain', X, 'eer')}%, top-20 removed {g(U, 'pca_m20', X, 'eer')}%; later visits: plain {g(U, 'plain', 'future', 'eer')}%, earlier-visit directions removed {g(U, 'nap_fwd_m20', 'future', 'eer')}%")
    setA = ["band_power_car", "connectivity_car", "coh_complex_car", "ubm_tiny_pretrained_perchannel", U, "labram_pretrained_perchannel", "cbramod_pretrained_perchannel", f"reve_{RT}_final_perchannel"]
    wr = [A[n]["plain"]["within_recording"]["r1"] for n in setA]; xv = [A[n]["plain"][X]["r1"] for n in setA]
    rho = "undefined (all tied)" if np.ptp(wr) < 1e-12 else "%+.2f (p=%.3f)" % stats.spearmanr(wr, xv)
    print(f"   H1 companions: median within-recording accuracy over nine per-electrode methods (incl. random twin) {np.median(wr + [A[UR]['plain']['within_recording']['r1']]) * 100:.1f}%; range {min(wr) * 100:.1f}-{max(wr) * 100:.1f}%;"
          f" rank agreement within-recording vs cross-visit over the eight non-random methods: {rho}")
    print(f"\n-- {eye}: every fingerprint, Design A (gallery about 10). within-recording | all cross-visit: plain, within-fitted PCA+W, cross-fitted PCA+W, full-space within / cross, top-20 removed, within-20 removed | later visits: plain, earlier-visit dirs removed"
          " | EER plain / top-20 removed | Design C (same 24 people, gallery 12): about 7 / 14 / 21 months plain")
    for n in sorted(A):
        if n == "fusion":
            continue
        print(f"   {n:34s} {g(n, 'plain', 'within_recording')} | " + " ".join(g(n, v, X) for v in ("plain", "within|wccn", "cross|wccn", "within|amb_r0.1", "cross|amb_r0.1", "pca_m20", "within_m20"))
              + f" | {g(n, 'plain', 'future')} {g(n, 'nap_fwd_m20', 'future')} | {g(n, 'plain', X, 'eer')} {g(n, 'pca_m20', X, 'eer')} | " + " / ".join(g(n, 'plain', f'gap_{j}', 'r1', C) for j in (1, 2, 3)))
    F = A["fusion"]
    print(f"   fusion (all cross-visit, rank-1): " + " | ".join(f"[{v}] UBM {F[f'ubm_alone|{v}'][X]['r1'] * 100:.1f} phase {F[f'coh_alone|{v}'][X]['r1'] * 100:.1f} 50/50 {F[f'fuse2|{v}'][X]['r1'] * 100:.1f}" for v in ("plain", "pca_m20", "nap_fwd_m20")))
json.dump(out, open(here / "v3_ds007176_confirmatory.json", "w"), indent=1)
