"""Tables and paired tests for Wave 2 (filters, middle layer, window-level probe). Local, no GPU.
  python -I summarize_v3_wave2.py > results/v3_wave2_summary.txt
"""
import json
import pathlib

import numpy as np

here = pathlib.Path(__file__).parent / "results"
rng = np.random.default_rng(0); B = 10000
LAB = {"f01_75": "0.1-75 Hz (ours)", "f05_75": "0.5-75 Hz", "f01_99": "0.1-99.5 Hz", "f05_99": "0.5-99.5 Hz (published)", "f05_99n100": "0.5-99.5 Hz, 50+100 Hz notch", "f03_75": "0.3-75 Hz (published)"}


def paired(a, b):
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100
    bs = rng.choice(d, (B, len(d))).mean(1); sg = rng.choice([-1, 1], (B, len(d)))
    p = ((np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12).sum() + 1) / (B + 1)
    return f"{d.mean():+6.1f} [{np.percentile(bs, 2.5):+6.1f}, {np.percentile(bs, 97.5):+6.1f}] p={p:.4f}"


VARS = [("plain", "plain"), ("within|amb_r0.1", "full-space within"), ("same_day|amb_r0.1", "full-space same-day"), ("cross_visit|amb_r0.1", "full-space cross-visit"), ("drift_m20", "20 same-day dirs"), ("pca_m20", "top-20 variance")]
for ds in ("dortmund", "swu"):
    r = json.load(open(here / f"v3_cached_{ds}_abl.json")); pp = json.load(open(here / f"v3_cached_{ds}_abl_perperson.json")); R = r["results"]
    print(f"\n################ {ds}: {r['n']} people, gallery {r['gallery']}. Cross-visit rank-1 (equal error rate). Columns: " + " | ".join(v[1] for v in VARS) + " || within-recording plain")
    for eye in ("EC", "EO"):
        x = R[eye]; k = lambda n, v="plain": pp[f"{eye}|{n}|{v}|cross_visit"]["r1"]  # noqa: E731
        tags = [t for t in LAB if f"reve_{t}_final_perchannel" in x]
        print(f"\n== {ds} {eye}: REVE, by input filter and layer")
        for ro in ("perchannel", "mean"):
            for lay, ln in (("final", "final output"), ("b10", "block-10 output"), ("b11", "block-11 output")):
                for t in tags:
                    n = f"reve_{t}_{lay}_{ro}"
                    print(f"   {ro:10s} {ln:16s} {LAB[t]:30s} " + " | ".join(f"{x[n][v]['cross_visit']['r1'] * 100:5.1f}({x[n][v]['cross_visit']['eer'] * 100:4.1f})" for v, _ in VARS) + f" || {x[n]['plain']['within_recording']['r1'] * 100:5.1f}")
        P = lambda t, lay="final", ro="perchannel": f"reve_{t}_{lay}_{ro}"  # noqa: E731
        print(f"-- {ds} {eye}: REVE paired tests (per-electrode, plain, points)")
        tests = [("raising the high-pass 0.1 -> 0.5 Hz (low-pass at 75)", k(P("f05_75")), k(P("f01_75"))), ("raising the high-pass 0.1 -> 0.5 Hz (low-pass at 99.5)", k(P("f05_99")), k(P("f01_99"))),
                 ("raising the low-pass 75 -> 99.5 Hz (high-pass at 0.1)", k(P("f01_99")), k(P("f01_75"))), ("raising the low-pass 75 -> 99.5 Hz (high-pass at 0.5)", k(P("f05_99")), k(P("f05_75"))),
                 ("published filter vs ours (both changes)", k(P("f05_99")), k(P("f01_75")))]
        for t in tags:
            tests += [(f"block-11 output vs final, {LAB[t]}", k(P(t, "b11")), k(P(t))), (f"block-10 output vs final, {LAB[t]}", k(P(t, "b10")), k(P(t)))]
        tests += [("block-11, 0.5-75 Hz vs block-11, 0.1-75 Hz", k(P("f05_75", "b11")), k(P("f01_75", "b11"))), ("block-11, 0.5-99.5 Hz vs block-11, 0.5-75 Hz", k(P("f05_99", "b11")), k(P("f05_75", "b11"))),
                  ("best of both: block-11 at 0.5-75 Hz, top-20 removed vs final at 0.1-75 Hz, top-20 removed", k(P("f05_75", "b11"), "pca_m20"), k(P("f01_75"), "pca_m20"))]
        if "f05_99n100" in tags:
            tests += [("adding a 100 Hz notch to the published filter", k(P("f05_99n100")), k(P("f05_99"))), ("adding a 100 Hz notch, block-11", k(P("f05_99n100", "b11")), k(P("f05_99", "b11")))]
        for lab, a, b in tests:
            print(f"   {lab:95s} {paired(a, b)}")
        print(f"\n== {ds} {eye}: CBraMod, by input filter and layer")
        for ro in ("perchannel", "mean"):
            for lay, ln in (("final", "final output"), ("b9", "block-9 output")):
                for t in ("f01_75", "f03_75"):
                    n = f"cbramod_{t}_{lay}_{ro}"
                    print(f"   {ro:10s} {ln:16s} {LAB[t]:30s} " + " | ".join(f"{x[n][v]['cross_visit']['r1'] * 100:5.1f}({x[n][v]['cross_visit']['eer'] * 100:4.1f})" for v, _ in VARS) + f" || {x[n]['plain']['within_recording']['r1'] * 100:5.1f}")
        for lab, a, b in [("published 0.3 Hz high-pass vs 0.1 Hz (final, per-electrode, plain)", k("cbramod_f03_75_final_perchannel"), k("cbramod_f01_75_final_perchannel")),
                          ("published 0.3 Hz high-pass vs 0.1 Hz (final, averaged, plain)", k("cbramod_f03_75_final_mean"), k("cbramod_f01_75_final_mean")),
                          ("block-9 output vs final (0.3 Hz, per-electrode, plain)", k("cbramod_f03_75_b9_perchannel"), k("cbramod_f03_75_final_perchannel")),
                          ("block-9 output vs final (0.3 Hz, averaged, plain)", k("cbramod_f03_75_b9_mean"), k("cbramod_f03_75_final_mean"))]:
            print(f"   {lab:95s} {paired(a, b)}")

print("\n################ window-level closed-set probe (the protocol of the 2026 identity audits), eyes closed, 8 windows of 8 s per half-recording")
print("   a ridge classifier is trained on single windows of the first recording, with every person in the training set; then tested on single windows. 'vote' = majority vote over the windows of a recording")
for ds in ("dortmund", "swu"):
    res = json.load(open(here / f"v3_ablations_probe_{ds}.json"))
    print(f"\n== {ds}: window accuracy (vote accuracy). train on the first half of recording 1: same recording | same day | later visit || train on all of recording 1: same day | later visit")
    rows = {}
    for r in res:
        if not str(r.get("job", "")).startswith(ds):
            continue
        if r.get("status") != "ok":
            print("   FAILED", r.get("job")); continue
        rows.update(r["results"]); n = r["n"]; short = r.get("short_recordings")
    for nm, x in sorted(rows.items(), key=lambda kv: -kv[1]["all_of_recording1->later_visit"]["window_accuracy"]):
        f = lambda key: f"{x[key]['window_accuracy'] * 100:5.1f} ({x[key]['majority_vote_accuracy'] * 100:5.1f})"  # noqa: E731
        print(f"   {nm:24s} {f('half_of_recording1->in_recording')} | {f('half_of_recording1->same_day')} | {f('half_of_recording1->later_visit')} || {f('all_of_recording1->same_day')} | {f('all_of_recording1->later_visit')}")
    print(f"   ({n} people, chance {100 / n:.1f}%; recordings that had fewer than 8 windows per half and reused windows: {short})")
