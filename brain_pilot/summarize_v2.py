"""Turn the v2 analysis output into tables and paired tests. Runs locally on results/*.json (no GPU)."""
import json
import pathlib
import sys

import numpy as np

here = pathlib.Path(__file__).parent / "results"
rng = np.random.default_rng(0)
SHOW = ["band_power_fcz", "band_power_car", "connectivity_fcz", "connectivity_car", "coh_complex_fcz", "coh_complex_car",
        "ubm_tiny_pretrained_perchannel", "ubm_tiny_pretrained_mean", "ubm_small_pretrained_perchannel", "ubm_small_pretrained_mean",
        "ubm_base_pretrained_perchannel", "ubm_base_pretrained_mean", "labram_pretrained_perchannel", "labram_pretrained_mean",
        "cbramod_pretrained_perchannel", "cbramod_pretrained_mean", "reve_pretrained_perchannel", "reve_pretrained_mean",
        "reve_pretrained_car_perchannel", "reve_pretrained_car_mean", "reve_pretrained_offfilt_perchannel", "reve_pretrained_offfilt_mean",
        "reve_pretrained_offfilt_car_perchannel", "reve_pretrained_offfilt_car_mean",
        "ubm_base_random_perchannel", "ubm_base_random_mean", "labram_random_perchannel", "cbramod_random_perchannel", "reve_random_perchannel"]


def paired(a, b):
    """mean difference a-b in points, bootstrap 95% CI over people, sign-flip permutation p"""
    d = (np.asarray(a) - np.asarray(b)) * 100
    bs = rng.choice(d, (5000, len(d))).mean(1)
    sg = rng.choice([-1, 1], (10000, len(d)))
    p = (np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).mean()
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), max(p, 1e-4)


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(order):
        run = max(run, min(1, ps[j] * (len(ps) - i))); adj[j] = run
    return adj


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(ds, subset="all"):
    r = json.load(open(here / f"v2_{ds}_{subset}.json")); pp = json.load(open(here / f"v2_{ds}_{subset}_perperson.json"))
    lite = "plain_bc" not in next(iter(r["results"]["EC"].values()))
    print(f"\n######## {ds} / {subset}: {r['n']} people, gallery {r['gallery']}, components {r['components']}, excluded {r.get('excluded_people')}")
    for eye in r["results"]:
        R, P, G = r["results"][eye], r["probe"][eye], r["geometry"][eye]
        names = [n for n in SHOW if n in R]
        xs = "cross_visit_cross_state" in R[names[0]]["plain"]
        print(f"\n== {eye}: accuracy across visits (%). columns: within-recording plain | same-day plain | ACROSS VISITS: plain, matcher fitted within / same-day / cross-visit"
              + ("" if lite else " | PCA-only (cross-visit fit) | auto-shrink (within, cross-visit) | block-centred plain, +matcher(same-day) | drift removed m=1,5,20")
              + (" | cross-visit+cross-state: plain, same-day matcher" if xs else "") + " | closed-set probe: in-recording, half0->later, 1rec->later, same-day pair->later | own/other similarity")
        for n in names:
            x = R[n]; c = lambda v, rung="cross_visit": f"{x[v][rung] * 100:5.1f}"  # noqa: E731
            line = f"{n:38s} {c('plain', 'within_recording')} | {c('plain', 'same_day')} | {c('plain')} {c('within|wccn')} {c('same_day|wccn')} {c('cross_visit|wccn')}"
            if not lite:
                line += (f" | {c('cross_visit|pca')} | {c('within|oas')} {c('cross_visit|oas')} | {c('plain_bc')} {c('same_day|wccn_bc')} | {c('drift_m1')} {c('drift_m5')} {c('drift_m20')}")
            if xs:
                line += f" | {c('plain', 'cross_visit_cross_state')} {c('same_day|wccn', 'cross_visit_cross_state')}"
            p = P[n]; g = G[n]["cross_visit"]
            line += f" | {p['in_recording'] * 100:5.1f} {p['half0_to_later_visit'] * 100:5.1f} {p['one_recording_to_later_visit'] * 100:5.1f} {p['same_day_pair_to_later_visit'] * 100:5.1f} | {g['own']:.2f}/{g['closest_other']:.2f}"
            print(line)
        if not lite:
            ks = r["k_sweep"]
            print(f"\n-- {eye}: number of components (cross-visit accuracy; matcher fitted within-recording / across visits), fixed shrinkage 0.1 then automatic")
            for n in names:
                if "random" in n:
                    continue
                x = R[n]
                print(f"{n:38s} " + " ".join(f"K{k}: {x[f'within|wccn_k{k}']['cross_visit'] * 100:4.1f}/{x[f'cross_visit|wccn_k{k}']['cross_visit'] * 100:4.1f}" for k in ks)
                      + "  || auto " + " ".join(f"K{k}: {x[f'within|oas_k{k}']['cross_visit'] * 100:4.1f}/{x[f'cross_visit|oas_k{k}']['cross_visit'] * 100:4.1f}" for k in ks))
            print("   automatic shrinkage chosen:", {k: round(v, 3) for k, v in r["oas_shrinkage"].items()})
        # does a within-recording score rank methods the way a later visit does?
        pre = [n for n in R if "random" not in n]
        wr = [R[n]["plain"]["within_recording"] for n in pre]; pr_in = [P[n]["in_recording"] for n in pre]
        for tgt in ("plain", "same_day|wccn", "cross_visit|wccn"):
            xv = [R[n][tgt]["cross_visit"] for n in pre]
            print(f"   rank agreement (Spearman, {len(pre)} pretrained/classical fingerprints): within-recording plain vs cross-visit [{tgt}] = {spearman(wr, xv):+.2f};"
                  f" in-recording probe vs same = {spearman(pr_in, xv):+.2f}")
        print(f"   within-recording plain accuracy range across those fingerprints: {min(wr) * 100:.1f} - {max(wr) * 100:.1f}; in-recording probe {min(pr_in) * 100:.1f} - {max(pr_in) * 100:.1f}")
        # pre-specified primary family
        k = lambda n, v, rung="cross_visit": pp[f"{eye}|{n}|{v}|{rung}"]  # noqa: E731
        best_cl = max(["connectivity_car", "coh_complex_car", "connectivity_fcz", "coh_complex_fcz"], key=lambda n: R[n]["same_day|wccn"]["cross_visit"])
        fam = [("UBM-base averaged vs best classical (same-day matcher)", k("ubm_base_pretrained_mean", "same_day|wccn"), k(best_cl, "same_day|wccn")),
               ("UBM-base per-electrode vs best classical (same-day matcher)", k("ubm_base_pretrained_perchannel", "same_day|wccn"), k(best_cl, "same_day|wccn")),
               ("UBM-base averaged vs best classical (plain)", k("ubm_base_pretrained_mean", "plain"), k(max(["connectivity_car", "coh_complex_car", "connectivity_fcz", "coh_complex_fcz"], key=lambda n: R[n]["plain"]["cross_visit"]), "plain")),
               ("UBM-base per-electrode: within-recording matcher vs plain", k("ubm_base_pretrained_perchannel", "within|wccn"), k("ubm_base_pretrained_perchannel", "plain")),
               ("UBM-base averaged: within-recording matcher vs plain", k("ubm_base_pretrained_mean", "within|wccn"), k("ubm_base_pretrained_mean", "plain")),
               ("UBM-base per-electrode: same-day vs within-recording matcher", k("ubm_base_pretrained_perchannel", "same_day|wccn"), k("ubm_base_pretrained_perchannel", "within|wccn")),
               ("UBM-base averaged: same-day vs within-recording matcher", k("ubm_base_pretrained_mean", "same_day|wccn"), k("ubm_base_pretrained_mean", "within|wccn")),
               ("UBM-base per-electrode: cross-visit vs same-day matcher", k("ubm_base_pretrained_perchannel", "cross_visit|wccn"), k("ubm_base_pretrained_perchannel", "same_day|wccn")),
               ("connectivity: average reference vs original reference (plain)", k("connectivity_car", "plain"), k("connectivity_fcz", "plain")),
               ("UBM-base per-electrode pretrained vs random weights (same-day matcher)", k("ubm_base_pretrained_perchannel", "same_day|wccn"), k("ubm_base_random_perchannel", "same_day|wccn"))]
        if not lite:
            fam += [("UBM-base averaged: block-centred vs plain", k("ubm_base_pretrained_mean", "plain_bc"), k("ubm_base_pretrained_mean", "plain")),
                    ("UBM-base per-electrode: block-centred vs plain", k("ubm_base_pretrained_perchannel", "plain_bc"), k("ubm_base_pretrained_perchannel", "plain")),
                    ("UBM-base averaged: 5 drift directions removed vs plain", k("ubm_base_pretrained_mean", "drift_m5"), k("ubm_base_pretrained_mean", "plain"))]
        if "reve_pretrained_offfilt_perchannel" in R:
            fam += [("REVE per-electrode: published filter vs ours (plain)", k("reve_pretrained_offfilt_perchannel", "plain"), k("reve_pretrained_perchannel", "plain")),
                    ("REVE per-electrode: published filter + average reference vs ours (plain)", k("reve_pretrained_offfilt_car_perchannel", "plain"), k("reve_pretrained_perchannel", "plain"))]
        st = [paired(a, b) for _, a, b in fam]; adj = holm(np.array([s[3] for s in st]))
        print(f"\n-- {eye}: paired tests over people (difference in points, 95% interval, Holm-corrected p over {len(fam)} tests); best classical = {best_cl}")
        for (lab, _, _), s, a in zip(fam, st, adj):
            print(f"   {lab:72s} {s[0]:+6.1f}  [{s[1]:+6.1f}, {s[2]:+6.1f}]  p={a:.4f}")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(*a.split("|"))
