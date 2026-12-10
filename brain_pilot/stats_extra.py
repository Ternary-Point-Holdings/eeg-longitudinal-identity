import json, pathlib, numpy as np
from summarize_v2 import paired, holm
here = pathlib.Path(__file__).parent / "results"
CL = ["band_power_car", "connectivity_car", "coh_complex_car", "coh_complex_fcz", "connectivity_fcz"]
for ds in ("dortmund", "swu"):
    A = json.load(open(here / f"v2_{ds}_all.json"))["results"]; Ap = json.load(open(here / f"v2_{ds}_all_perperson.json"))
    D = json.load(open(here / f"v2_{ds}_driftfix.json"))["results"]; Dp = json.load(open(here / f"v2_{ds}_driftfix_perperson.json"))
    for eye in ("EC", "EO"):
        a = lambda n, v: Ap[f"{eye}|{n}|{v}|cross_visit"]; d = lambda n, v: Dp[f"{eye}|{n}|{v}|cross_visit"]
        print(f"\n=== {ds} {eye}: drift-fix table (cross-visit %, plain cosine after removing m directions)")
        for n in sorted(D[eye]):
            x = D[eye][n]; ms = [k for k in x if k.startswith("drift_m") and "+" not in k]
            print(f"  {n:32s} plain {x['plain']['cross_visit']*100:5.1f} | " + " ".join(f"{k[6:]}={x[k]['cross_visit']*100:5.1f}" for k in sorted(ms, key=lambda k: int(k[7:])))
                  + f" | within20 {x['within_m20']['cross_visit']*100:5.1f} pca20 {x['pca_m20']['cross_visit']*100:5.1f} rand50 {x['rand_m50']['cross_visit']*100:5.1f} xdrift20 {x['xdrift_m20']['cross_visit']*100:5.1f} | fix+matcher {x['drift_m20+matcher']['cross_visit']*100:5.1f}"
                  + (f" | cross-state: plain {x['plain']['cross_visit_cross_state']*100:5.1f} m20 {x['drift_m20']['cross_visit_cross_state']*100:5.1f}" if 'cross_visit_cross_state' in x['plain'] else ""))
        bc_sd = max(CL, key=lambda n: A[eye][n]["same_day|wccn"]["cross_visit"]); bc_dr = max(CL, key=lambda n: D[eye][n]["drift_m20"]["cross_visit"])
        U, M = "ubm_base_pretrained_perchannel", "ubm_base_pretrained_mean"
        fam = [(f"UBM-base averaged vs band power (avg ref), same-day matcher", a(M, "same_day|wccn"), a("band_power_car", "same_day|wccn")),
               (f"UBM-base averaged vs best of 5 classical [{bc_sd}], same-day matcher", a(M, "same_day|wccn"), a(bc_sd, "same_day|wccn")),
               (f"UBM-base per-electrode vs best classical [{bc_dr}], both with 20 directions removed", d(U, "drift_m20"), d(bc_dr, "drift_m20")),
               ("UBM-base per-electrode: 20 drift directions removed vs plain", d(U, "drift_m20"), d(U, "plain")),
               ("UBM-base per-electrode: 20 drift directions removed vs same-day matcher", d(U, "drift_m20"), a(U, "same_day|wccn")),
               ("UBM-base per-electrode: 20 drift directions removed vs cross-visit matcher", d(U, "drift_m20"), a(U, "cross_visit|wccn")),
               ("UBM-base per-electrode: drift directions vs within-recording directions (20)", d(U, "drift_m20"), d(U, "within_m20")),
               ("UBM-base per-electrode: drift directions vs top between-person directions (20)", d(U, "drift_m20"), d(U, "pca_m20")),
               ("UBM-base averaged: drift directions vs within-recording directions (20)", d(M, "drift_m20"), d(M, "within_m20")),
               ("UBM-base averaged: drift directions vs top between-person directions (20)", d(M, "drift_m20"), d(M, "pca_m20")),
               (f"best classical [{bc_dr}]: 20 drift directions removed vs plain", d(bc_dr, "drift_m20"), d(bc_dr, "plain")),
               (f"best classical [{bc_dr}]: drift directions vs within-recording directions (20)", d(bc_dr, "drift_m20"), d(bc_dr, "within_m20")),
               ("UBM-base per-electrode: same-day drift directions vs between-visit directions (20)", d(U, "drift_m20"), d(U, "xdrift_m20"))]
        st = [paired(x, y) for _, x, y in fam]; adj = holm(np.array([s[3] for s in st]))
        print(f"  -- paired tests (points, 95% interval, Holm p over {len(fam)})")
        for (lab, _, _), s, p in zip(fam, st, adj):
            print(f"     {lab:86s} {s[0]:+6.1f} [{s[1]:+6.1f}, {s[2]:+6.1f}] p={p:.4f}")
