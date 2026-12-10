"""Tables and paired tests for Wave 1 (results/v3_cached_*.json). Local, no GPU.
  python -I summarize_v3_wave1.py > results/v3_wave1_summary.txt
"""
import json
import pathlib

import numpy as np

here = pathlib.Path(__file__).parent / "results"
rng = np.random.default_rng(0); B = 10000
CL = ["band_power_car", "connectivity_car", "coh_complex_car"]
SHOW = CL + [f"{m}_{r}" for m in ("ubm_tiny_pretrained", "ubm_small_pretrained", "ubm_base_pretrained", "labram_pretrained", "cbramod_pretrained", "reve_pretrained_offfilt") for r in ("perchannel", "mean")] \
    + ["reve_pretrained_perchannel", "ubm_base_random_perchannel", "ubm_base_random_mean"]
U, UM, COH = "ubm_base_pretrained_perchannel", "ubm_base_pretrained_mean", "coh_complex_car"


def paired(a, b):
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100; d = d[~np.isnan(d)]
    bs = rng.choice(d, (B, len(d))).mean(1); sg = rng.choice([-1, 1], (B, len(d)))
    p = ((np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (B + 1)
    return f"{d.mean():+6.1f} [{np.percentile(bs, 2.5):+6.1f}, {np.percentile(bs, 97.5):+6.1f}] p={p:.4f}"


def L(tag):
    r = json.load(open(here / f"v3_cached_{tag}.json")); p = json.load(open(here / f"v3_cached_{tag}_perperson.json")); return r, p


for ds in ("dortmund", "swu"):
    r, pp = L(f"{ds}_all"); R = r["results"]; G = r["geometry"]
    print(f"\n################ {ds}: {r['n']} people, gallery {r['gallery']}, PCA components {r['components']}")
    for eye in ("EC", "EO"):
        x = R[eye]; names = [n for n in SHOW if n in x]
        g = lambda n, v, q="r1", rung="cross_visit": (f"{x[n][v][rung][q] * 100:5.1f}" if v in x[n] else "  -  ")  # noqa: E731
        print(f"\n== {ds} {eye}: ACROSS VISITS. rank-1 / rank-5 / equal error rate (EER, lower is better) / ROC-AUC / true accepts at 1% false accepts")
        print(f"{'':36s} within-rec r1 EER | plain: r1 r5 EER AUC TAR | 20 same-day dirs removed: r1 r5 EER AUC TAR | cross-state r1 (Dortmund)")
        for n in names:
            print(f"{n:36s} {g(n, 'plain', 'r1', 'within_recording')} {g(n, 'plain', 'eer', 'within_recording')} | " + " ".join(g(n, "plain", q) for q in ("r1", "r5", "eer", "auc", "tar")) + " | "
                  + " ".join(g(n, "drift_m20", q) for q in ("r1", "r5", "eer", "auc", "tar")) + (f" | {g(n, 'plain', 'r1', 'cross_visit_cross_state')} {g(n, 'drift_m20', 'r1', 'cross_visit_cross_state')}" if ds == "dortmund" else ""))
        print(f"\n-- {ds} {eye}: matchers, rank-1 (EER). PCA+whitening as in version 2 [within / same-day / cross-visit]; EXACT full-space whitening, shrinkage 0.1 [within / same-day / cross-visit];"
              " hard projection of 20 directions [same-day=NAP / within-recording / cross-visit / top-variance / random]")
        for n in names:
            f = lambda v: f"{g(n, v)}({g(n, v, 'eer')})"  # noqa: E731
            print(f"{n:36s} plain {f('plain')} | PCA+W " + " ".join(f(f"{c}|wccn") for c in ("within", "same_day", "cross_visit")) + " | full-space " + " ".join(f(f"{c}|amb_r0.1") for c in ("within", "same_day", "cross_visit"))
                  + " | proj " + " ".join(f(f"{s}_m20") for s in ("drift", "within", "xdrift", "pca", "rand")))
        print(f"\n-- {ds} {eye}: full-space whitening, rank-1 by shrinkage. r = shrink towards the mean non-zero eigenvalue, d = towards the mean over all dimensions; oas = automatic; cv = chosen on held-out training people")
        for n in [U, UM, COH, "labram_pretrained_mean", "reve_pretrained_offfilt_perchannel"]:
            for c in ("within", "same_day", "cross_visit"):
                print(f"   {n:36s} {c:11s} " + " ".join(f"{s}{lm}:{g(n, f'{c}|amb_{s}{lm}')}" for s in ("r", "d") for lm in (0.01, 0.05, 0.1, 0.25)) + f" oas:{g(n, f'{c}|amb_oas')} cv:{g(n, f'{c}|amb_cv')}"
                      + "  cv picks: " + ", ".join(f"{k.split('|')[-1]}x{int(v)}" for k, v in G[eye][n].items() if k.startswith(f"cv_choice|{c}|")))
        print(f"\n-- {ds} {eye}: geometry of the 20-dimensional subspaces (overlap = mean squared cosine of principal angles, 0..1; chance for random subspaces is about 20/D)")
        for n in [U, UM, COH, "band_power_car", "labram_pretrained_perchannel", "labram_pretrained_mean", "reve_pretrained_offfilt_perchannel", "reve_pretrained_offfilt_mean"]:
            q = G[eye][n]; ov = lambda a, b: q.get(f"overlap|{a}|{b}", q.get(f"overlap|{b}|{a}"))  # noqa: E731
            print(f"   {n:36s} same-day~cross-visit {ov('drift', 'xdrift'):.2f} | same-day~within {ov('drift', 'within'):.2f} | same-day~top-variance {ov('drift', 'pca'):.2f} | cross-visit~top-variance {ov('pca', 'xdrift'):.2f} | within~top-variance {ov('pca', 'within'):.2f} | same-day~random {ov('drift', 'rand'):.3f}"
                  f" || share of held-out people's cross-visit change captured: same-day {q['xv_energy|drift'] * 100:4.1f}% within {q['xv_energy|within'] * 100:4.1f}% cross-visit {q['xv_energy|xdrift'] * 100:4.1f}% top-variance {q['xv_energy|pca'] * 100:4.1f}% random {q['xv_energy|rand'] * 100:4.1f}%")
        k = lambda n, v, q="r1": pp[f"{eye}|{n}|{v}|cross_visit"][q]  # noqa: E731
        print(f"\n-- {ds} {eye}: paired tests over people (points)")
        for lab, a, b in [("UBM per-electrode: full-space within-recording matcher vs plain", k(U, "within|amb_r0.1"), k(U, "plain")),
                          ("UBM per-electrode: PCA+whitening within-recording matcher vs plain", k(U, "within|wccn"), k(U, "plain")),
                          ("UBM per-electrode: full-space same-day vs within-recording matcher", k(U, "same_day|amb_r0.1"), k(U, "within|amb_r0.1")),
                          ("UBM per-electrode: full-space cross-visit vs same-day matcher", k(U, "cross_visit|amb_r0.1"), k(U, "same_day|amb_r0.1")),
                          ("UBM per-electrode: full-space same-day matcher vs 20 same-day dirs removed", k(U, "same_day|amb_r0.1"), k(U, "drift_m20")),
                          ("UBM per-electrode: full-space same-day matcher vs PCA+whitening same-day", k(U, "same_day|amb_r0.1"), k(U, "same_day|wccn")),
                          ("UBM averaged: full-space same-day matcher vs PCA+whitening same-day", k(UM, "same_day|amb_r0.1"), k(UM, "same_day|wccn")),
                          ("UBM averaged: full-space same-day matcher vs 20 same-day dirs removed", k(UM, "same_day|amb_r0.1"), k(UM, "drift_m20")),
                          ("phase coupling: full-space within-recording matcher vs plain", k(COH, "within|amb_r0.1"), k(COH, "plain")),
                          ("UBM per-electrode vs phase coupling (both full-space same-day matcher)", k(U, "same_day|amb_r0.1"), k(COH, "same_day|amb_r0.1")),
                          ("UBM per-electrode vs phase coupling, false rejects at the EER threshold (20 dirs; negative = UBM better)", k(U, "drift_m20", "frr"), k(COH, "drift_m20", "frr"))]:
            print(f"   {lab:100s} {paired(a, b)}")
        F = R[eye]["fusion"]; fp = lambda v, q="r1": pp[f"{eye}|fusion|{v}|cross_visit"][q]  # noqa: E731
        print(f"\n-- {ds} {eye}: score fusion of UBM per-electrode + phase coupling (+ band power). rank-1 / rank-5 / EER; then paired gain of the 50/50 fusion over each single method")
        for var in ("plain", "drift_m20", "pca_m20", "same_day|amb_r0.1"):
            c = lambda k_: f"{F[f'{k_}|{var}']['cross_visit']['r1'] * 100:5.1f}/{F[f'{k_}|{var}']['cross_visit']['r5'] * 100:5.1f}/{F[f'{k_}|{var}']['cross_visit']['eer'] * 100:4.1f}"  # noqa: E731
            print(f"   [{var:18s}] UBM {c('ubm_alone')} | phase {c('coh_alone')} | 50/50 {c('fuse2')} | weight picked on training people {c('fuse2w')} (mean weight on UBM {G[eye]['fusion_weight_mean'][var]:.2f}) | three-way {c('fuse3')}")
            print(f"        50/50 vs UBM: {paired(fp(f'fuse2|{var}'), fp(f'ubm_alone|{var}'))} | vs phase coupling: {paired(fp(f'fuse2|{var}'), fp(f'coh_alone|{var}'))} | three-way vs 50/50: {paired(fp(f'fuse3|{var}'), fp(f'fuse2|{var}'))}")

# sex-balanced galleries, loud people, matched gallery size (Dortmund)
r, pp = L("dortmund_all"); sex = np.array([r["sex_f"][s] for s in r["subs"]]).astype(bool); S = r["sex"]
print(f"\n################ Dortmund: are men recognised better than women, or is it the gallery? ({sex.sum()} women, {(~sex).sum()} men)")
print("   columns: original galleries (52, about 32 women + 20 men) | sex-balanced galleries (same number of women and men) | same-sex galleries of equal size | EER women/men vs all impostors | EER women/men vs same-sex impostors")
for eye in ("EC", "EO"):
    for var in ("plain", "drift_m20"):
        for key, s in S.items():
            e, n, v = key.split("|")
            if e != eye or v != var:
                continue
            o = np.array(pp[f"{eye}|{n}|{var}|cross_visit"]["r1"]); b = np.array(s["balanced"]); ss = np.array(s["same_sex"]); q = s["eer"]
            f = lambda a: f"W {a[sex].mean() * 100:5.1f} M {a[~sex].mean() * 100:5.1f} gap {paired(a[~sex].mean() + 0 * a[:1], a[:1] * 0 + a[sex].mean()).split('[')[0].strip() if False else ''}{(a[~sex].mean() - a[sex].mean()) * 100:+5.1f}"  # noqa: E731
            # permutation test of the men-women gap: shuffle the labels
            def gap_p(a):
                obs = a[~sex].mean() - a[sex].mean(); cnt = 0
                for _ in range(2000):
                    pm = rng.permutation(sex); cnt += abs(a[~pm].mean() - a[pm].mean()) >= abs(obs) - 1e-12
                return (cnt + 1) / 2001
            print(f"   {eye} {var:9s} {n:36s} {f(o)} p={gap_p(o):.3f} | {f(b)} p={gap_p(b):.3f} | {f(ss)} p={gap_p(ss):.3f} | {q['F|all_impostors'] * 100:4.1f}/{q['M|all_impostors'] * 100:4.1f} | {q['F|same_sex_impostors'] * 100:4.1f}/{q['M|same_sex_impostors'] * 100:4.1f}")
rc, pc = L("dortmund_clean"); rg, pg = L("dortmund_g44")
print(f"\n################ Dortmund: loud people removed ({rc['n']} people, gallery {rc['gallery']}) vs everyone at the same gallery size (208 people, gallery 44). rank-1 (EER)")
for eye in ("EC", "EO"):
    for n in rc["results"][eye]:
        a, b, c = r["results"][eye][n], rg["results"][eye][n], rc["results"][eye][n]
        print(f"   {eye} {n:36s} " + " | ".join(f"{v}: all52 {a[v]['cross_visit']['r1'] * 100:5.1f} all44 {b[v]['cross_visit']['r1'] * 100:5.1f}({b[v]['cross_visit']['eer'] * 100:4.1f}) clean44 {c[v]['cross_visit']['r1'] * 100:5.1f}({c[v]['cross_visit']['eer'] * 100:4.1f})"
                                                     for v in ("plain", "drift_m20", "pca_m20", "xdrift_m20", "same_day|amb_r0.1")))
print("\n################ Dortmund forensics: people who match on the same day and not across visits")
for s in r["forensic_people"]:
    f = r["forensics"][s]; sg = f["signal"]
    print(f"\n   {s}: cross-visit score (UBM, 20 dirs removed, mean of eyes closed/open) {sg['score_ubm_drift20'] * 100:.0f}%")
    for k_, v in f.items():
        if k_ != "signal" and "ubm" in k_:
            print(f"      {k_:75s} own similarity {v['own_similarity']:+.3f} (cohort median {v['cohort_median_own_similarity']:+.3f}), own rank {v['own_rank']:3d} of 208, nearest: {v['top3']}")
    for rec in ("1pre", "2pre"):
        for eye in ("EC", "EO"):
            q = sg[f"{rec}|{eye}"]
            print(f"      {rec} {eye}: channel RMS min/median/max {q['rms_uv_min_med_max']} uV, flat {q['flat_lt_0.5uv']}, loud {q['loud_gt_200uv']} (loudest {q['loudest_channel']}), alpha peak {q['alpha_peak_hz']} Hz, alpha share {q['alpha_share_of_1_45hz']}")
    print("      channel-correlation pattern similarity:", {k_.split("|")[1]: v for k_, v in sg.items() if k_.startswith("channel_correlation")})
t = json.load(open(here / "v3_cached_swu_tasks.json"))
print("\n################ SWU: five-way state decoding with tuned regularisation. same session / same day later / one month later (chance 20%); old fixed setting; 5 and 20 same-day directions removed (one month later)")
for n, x in sorted(t["decoding"].items(), key=lambda kv: -kv[1]["raw|one_month_later"]):
    print(f"   {n:36s} tuned {x['raw|same_session'] * 100:5.1f} / {x['raw|same_day_later'] * 100:5.1f} / {x['raw|one_month_later'] * 100:5.1f} | fixed {x['raw_fixed_lam1|same_session'] * 100:5.1f} / {x['raw_fixed_lam1|one_month_later'] * 100:5.1f}"
          f" | drift5 {x['drift5|one_month_later'] * 100:5.1f} drift20 {x['drift20|one_month_later'] * 100:5.1f}")
tp = t["perperson"]; best_cl = "band_power_car"
for n in ("ubm_base_pretrained_perchannel", "ubm_base_pretrained_mean", "reve_pretrained_perchannel", "labram_pretrained_perchannel"):
    for cl in ("band_power_car", "coh_complex_car", "connectivity_car"):
        if f"{n}|raw|one_month_later" in tp and f"{cl}|raw|one_month_later" in tp:
            print(f"   {n} vs {cl}, one month later: {paired(tp[f'{n}|raw|one_month_later'], tp[f'{cl}|raw|one_month_later'])}")
