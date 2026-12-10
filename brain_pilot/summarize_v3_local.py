"""Corrected local statistics for Version 2 results (no GPU, reads results/*.json only; changes no v2 file).

Fixes over summarize_v2.py / stats_extra.py, following independent_review_2/REVIEW.md section 1.1:
  1. Spearman with average ranks for ties (scipy); constant inputs reported as undefined.
  2. Rank agreement on two clean sets of nine distinct methods (per-electrode, averaged), never pooled.
  3. Permutation p-values as (count + 1) / (B + 1), B = 10000.
  4. Classical comparison against anchors fixed in advance (PRE_REGISTRATION.md), not the best on test data.
  5. Holm correction across all four dataset-by-eyes blocks together.
Also re-derives the statements in RESULTS.md that the review found wrong.

  python -I summarize_v3_local.py > results/v3_local_audit_fixed.txt
"""
import json
import pathlib
import warnings

import numpy as np
from scipy import stats

here = pathlib.Path(__file__).parent / "results"
rng = np.random.default_rng(0)
B = 10000
CL = ["band_power_car", "connectivity_car", "coh_complex_car"]
NETS = ["ubm_tiny", "ubm_small", "ubm_base", "labram", "cbramod"]
SETS = {"A per-electrode": CL + [f"{m}_pretrained_perchannel" for m in NETS] + ["reve_pretrained_offfilt_perchannel"],
        "B averaged": CL + [f"{m}_pretrained_mean" for m in NETS] + ["reve_pretrained_offfilt_mean"]}


def paired(a, b):
    d = (np.asarray(a) - np.asarray(b)) * 100
    bs = rng.choice(d, (B, len(d))).mean(1)
    sg = rng.choice([-1, 1], (B, len(d)))
    p = ((np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (B + 1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(order):
        run = max(run, min(1, ps[j] * (len(ps) - i))); adj[j] = run
    return adj


def spear(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.ptp(a) < 1e-12 or np.ptp(b) < 1e-12:
        return f"undefined (all {len(a)} methods tied at {a[0] * 100:.1f}%)" if np.ptp(a) < 1e-12 else "undefined (target constant)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r, p = stats.spearmanr(a, b)
    return f"{r:+.2f} (p={p:.3f})"


def load(ds):
    r = json.load(open(here / f"v2_{ds}_all.json")); pp = json.load(open(here / f"v2_{ds}_all_perperson.json"))
    R, P = r["results"], r["probe"]
    if ds == "dortmund":    # the published-filter REVE run on Dortmund lives in its own file
        x = json.load(open(here / "v2_dortmund_all_feats_revefilt.json")); xp = json.load(open(here / "v2_dortmund_all_feats_revefilt_perperson.json"))
        for e in R:
            R[e].update(x["results"][e]); P[e].update(x["probe"][e])
        pp.update(xp)
    d = json.load(open(here / f"v2_{ds}_driftfix.json")); dp = json.load(open(here / f"v2_{ds}_driftfix_perperson.json"))
    return r, R, P, pp, d["results"], dp


fam = []   # (block, label, a, b) collected over all four blocks, Holm-corrected together
for ds in ("dortmund", "swu"):
    r, R, P, pp, D, dp = load(ds)
    print(f"\n######## {ds}: {r['n']} people, gallery {r['gallery']}")
    for eye in ("EC", "EO"):
        print(f"\n== {ds} {eye}: does a within-recording score rank methods the way a later visit does? (Spearman, ties averaged)")
        for sname, names in SETS.items():
            miss = [n for n in names if n not in R[eye]]
            names = [n for n in names if n in R[eye]]
            wr = [R[eye][n]["plain"]["within_recording"] for n in names]; pr = [P[eye][n]["in_recording"] for n in names]
            print(f"   Set {sname} ({len(names)} methods{'; missing ' + str(miss) if miss else ''}): within-recording plain range {min(wr) * 100:.1f}-{max(wr) * 100:.1f}%,"
                  f" in-recording probe range {min(pr) * 100:.1f}-{max(pr) * 100:.1f}%")
            tg = {"plain": lambda n: R[eye][n]["plain"]["cross_visit"], "same-day matcher": lambda n: R[eye][n]["same_day|wccn"]["cross_visit"],
                  "cross-visit matcher": lambda n: R[eye][n]["cross_visit|wccn"]["cross_visit"],
                  "later-visit probe": lambda n: P[eye][n]["one_recording_to_later_visit"]}
            dn = [n for n in names if n in D[eye]]
            for lab, f in tg.items():
                xv = [f(n) for n in names]
                print(f"      vs across visits [{lab:20s}]: within-recording plain {spear(wr, xv):28s} | in-recording probe {spear(pr, xv)}")
            if len(dn) >= 6:
                xv = [D[eye][n]["drift_m20"]["cross_visit"] for n in dn]
                print(f"      vs across visits [20 directions removed, {len(dn)} methods]: within-recording plain {spear([R[eye][n]['plain']['within_recording'] for n in dn], xv)}"
                      f" | in-recording probe {spear([P[eye][n]['in_recording'] for n in dn], xv)}")
        allpre = [n for n in R[eye] if "random" not in n]
        wr = [R[eye][n]["plain"]["within_recording"] for n in allpre]; pr = [P[eye][n]["in_recording"] for n in allpre]
        print(f"   all {len(allpre)} non-random fingerprints: within-recording plain {min(wr) * 100:.1f}-{max(wr) * 100:.1f}% (lowest: {allpre[int(np.argmin(wr))]}),"
              f" in-recording probe {min(pr) * 100:.1f}-{max(pr) * 100:.1f}% (lowest: {allpre[int(np.argmin(pr))]})")
        k = lambda n, v: pp[f"{eye}|{n}|{v}|cross_visit"]  # noqa: E731
        g = lambda n, v: dp[f"{eye}|{n}|{v}|cross_visit"]  # noqa: E731
        U, UM = "ubm_base_pretrained_perchannel", "ubm_base_pretrained_mean"
        blk = f"{ds} {eye}"
        anchors = ["coh_complex_car"] + (["band_power_car"] if eye == "EO" else [])
        for a in anchors:
            fam += [(blk, f"UBM per-electrode vs {a} (both 20 directions removed)", g(U, "drift_m20"), g(a, "drift_m20")),
                    (blk, f"UBM averaged vs {a} (both same-day matcher)", k(UM, "same_day|wccn"), k(a, "same_day|wccn")),
                    (blk, f"UBM per-electrode vs {a} (both plain)", k(U, "plain"), k(a, "plain"))]
        fam += [(blk, "UBM per-electrode: within-recording matcher vs plain", k(U, "within|wccn"), k(U, "plain")),
                (blk, "UBM averaged: within-recording matcher vs plain", k(UM, "within|wccn"), k(UM, "plain")),
                (blk, "UBM per-electrode: same-day vs within-recording matcher", k(U, "same_day|wccn"), k(U, "within|wccn")),
                (blk, "UBM per-electrode: 20 same-day directions removed vs plain", g(U, "drift_m20"), g(U, "plain")),
                (blk, "UBM per-electrode: same-day directions vs top-variance directions (20)", g(U, "drift_m20"), g(U, "pca_m20")),
                (blk, "UBM per-electrode: same-day directions vs cross-visit directions (20)", g(U, "drift_m20"), g(U, "xdrift_m20")),
                (blk, "UBM per-electrode: 20 directions removed vs cross-visit matcher", g(U, "drift_m20"), k(U, "cross_visit|wccn")),
                (blk, "UBM averaged: same-day directions vs top-variance directions (20)", g(UM, "drift_m20"), g(UM, "pca_m20")),
                (blk, "UBM averaged: cross-visit matcher vs 20 directions removed", k(UM, "cross_visit|wccn"), g(UM, "drift_m20")),
                (blk, "UBM per-electrode pretrained vs random weights (20 directions removed)", g(U, "drift_m20"), g("ubm_base_random_perchannel", "drift_m20")),
                (blk, "connectivity: average reference vs recorded reference (plain)", k("connectivity_car", "plain"), k("connectivity_fcz", "plain")),
                (blk, "REVE per-electrode: published filter vs ours (plain)", k("reve_pretrained_offfilt_perchannel", "plain"), k("reve_pretrained_perchannel", "plain"))]

st = [paired(a, b) for _, _, a, b in fam]; adj = holm([s[3] for s in st])
print(f"\n######## paired tests over people, anchors fixed in advance; Holm-corrected over all {len(fam)} tests in the four blocks together")
print("   (difference in points, 95% bootstrap interval, raw permutation p, Holm p)")
last = None
for (blk, lab, _, _), s, a in zip(fam, st, adj):
    if blk != last:
        print(f"\n-- {blk}"); last = blk
    print(f"   {lab:76s} {s[0]:+6.1f}  [{s[1]:+6.1f}, {s[2]:+6.1f}]  p={s[3]:.4f}  Holm={a:.4f}")

print("\n######## statements in RESULTS.md that the second review found wrong, recomputed")
for ds in ("dortmund", "swu"):
    a = json.load(open(here / f"v2_{ds}_all.json"))["results"]; c = json.load(open(here / f"v2_{ds}_clean.json")); cr = c["results"]
    rows = sorted(((cr[e][n][v]["cross_visit"] - a[e][n][v]["cross_visit"]) * 100, e, n, v) for e in cr for n in cr[e] if "random" not in n
                  for v in ("plain", "within|wccn", "same_day|wccn", "cross_visit|wccn") if v in cr[e][n])
    print(f"\n-- {ds}: dropping the {len(c.get('excluded_people') or [])} loud people (gallery {json.load(open(here / f'v2_{ds}_all.json'))['gallery']} -> {c['gallery']}); cross-visit change in points")
    print(f"   largest rises: " + "; ".join(f"{e} {n} {v} {d:+.1f}" for d, e, n, v in rows[::-1][:6]))
    print(f"   largest falls: " + "; ".join(f"{e} {n} {v} {d:+.1f}" for d, e, n, v in rows[:3]))
    print(f"   share of rows moving by more than 3 points: {np.mean([abs(d) > 3 for d, *_ in rows]) * 100:.0f}% of {len(rows)}")
    rows = sorted(((a[e][n]["within|oas"]["cross_visit"] - a[e][n]["within|wccn"]["cross_visit"]) * 100, e, n) for e in a for n in a[e] if "random" not in n and "within|oas" in a[e][n])
    print(f"-- {ds}: automatic shrinkage instead of fixed 0.1 (within-recording matcher, cross-visit accuracy): "
          f"range {rows[0][0]:+.1f} to {rows[-1][0]:+.1f}; largest: " + "; ".join(f"{e} {n} {d:+.1f}" for d, e, n in rows[::-1][:4]))
    for e in a:
        rows = [(n, (a[e][n]["cross_visit|pca"]["cross_visit"] - a[e][n]["plain"]["cross_visit"]) * 100) for n in SETS["A per-electrode"] + SETS["B averaged"][3:] if n in a[e] and "cross_visit|pca" in a[e][n]]
        print(f"-- {ds} {e}: dimension reduction alone vs plain (points): " + "; ".join(f"{n.replace('_pretrained', '')} {d:+.1f}" for n, d in rows))
pt = json.load(open(here / "w3_perturb.json"))
print("\n-- synthetic artefacts (w3_perturb.json), top-level keys:", list(pt)[:12])
