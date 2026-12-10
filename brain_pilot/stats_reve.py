import json, pathlib, numpy as np
from summarize_v2 import paired, holm
here = pathlib.Path(__file__).parent / "results"
N = json.load(open(here / "v2_dortmund_all_feats_revefilt.json")); Np = json.load(open(here / "v2_dortmund_all_feats_revefilt_perperson.json"))
O = json.load(open(here / "v2_dortmund_all.json")); Op = json.load(open(here / "v2_dortmund_all_perperson.json"))
assert N["n"] == O["n"] == 208
V = ["plain", "within|wccn", "same_day|wccn", "cross_visit|wccn", "drift_m20"]
for eye in ("EC", "EO"):
    print(f"\n== Dortmund {eye}: REVE across visits (%), columns: same recording | " + " | ".join(V) + " | probe in-recording, one recording -> later visit")
    rows = [("ours (0.1-75 Hz)", O, "reve_pretrained"), ("published (0.5-99.5 Hz)", N, "reve_pretrained_offfilt"), ("published + average reference", N, "reve_pretrained_offfilt_car")]
    for ro in ("perchannel", "mean"):
        for lab, S, base in rows:
            x = S["results"][eye][f"{base}_{ro}"]; p = S["probe"][eye][f"{base}_{ro}"]
            print(f"  {ro:10s} {lab:30s} {x['plain']['within_recording']*100:5.1f} | " + " | ".join(f"{x[v]['cross_visit']*100:5.1f}" for v in V)
                  + f" | {p['in_recording']*100:5.1f} {p['one_recording_to_later_visit']*100:5.1f}")
    for nme in ("ubm_base_pretrained_perchannel", "labram_pretrained_perchannel", "cbramod_pretrained_perchannel", "coh_complex_car"):
        x = O["results"][eye][nme]
        print(f"  reference  {nme:30s} {x['plain']['within_recording']*100:5.1f} | " + " | ".join(f"{x[v]['cross_visit']*100:5.1f}" for v in V))
    n_ = lambda b, v: Np[f"{eye}|{b}|{v}|cross_visit"]; o_ = lambda b, v: Op[f"{eye}|{b}|{v}|cross_visit"]
    fam = [(f"per-electrode, published filter vs ours [{v}]", n_("reve_pretrained_offfilt_perchannel", v), o_("reve_pretrained_perchannel", v)) for v in V]
    fam += [(f"averaged, published filter vs ours [{v}]", n_("reve_pretrained_offfilt_mean", v), o_("reve_pretrained_mean", v)) for v in ("plain", "cross_visit|wccn")]
    fam += [("per-electrode published filter: average reference vs not [plain]", n_("reve_pretrained_offfilt_car_perchannel", "plain"), n_("reve_pretrained_offfilt_perchannel", "plain")),
            ("REVE per-electrode (published filter) vs Meta base per-electrode [plain]", n_("reve_pretrained_offfilt_perchannel", "plain"), o_("ubm_base_pretrained_perchannel", "plain")),
            ("REVE per-electrode (published filter) vs Meta base per-electrode [20 directions removed]", n_("reve_pretrained_offfilt_perchannel", "drift_m20"), o_("ubm_base_pretrained_perchannel", "drift_m20")),
            ("REVE per-electrode (published filter) vs CBraMod per-electrode [plain]", n_("reve_pretrained_offfilt_perchannel", "plain"), o_("cbramod_pretrained_perchannel", "plain")),
            ("REVE per-electrode (published filter) vs LaBraM per-electrode [plain]", n_("reve_pretrained_offfilt_perchannel", "plain"), o_("labram_pretrained_perchannel", "plain"))]
    st = [paired(a, b) for _, a, b in fam]; adj = holm(np.array([s[3] for s in st]))
    print(f"  -- paired tests (points, 95% interval, Holm p over {len(fam)})")
    for (lab, _, _), s, p in zip(fam, st, adj):
        print(f"     {lab:92s} {s[0]:+6.1f} [{s[1]:+6.1f}, {s[2]:+6.1f}] p={p:.4f}")
