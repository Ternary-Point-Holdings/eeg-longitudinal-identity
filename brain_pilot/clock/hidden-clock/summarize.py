"""Statistics from the saved per-person files only (small, CPU). Bootstrap = 10,000 resamples of people; p-values carry the +1 correction."""
import json, numpy as np
from scipy.stats import kendalltau
O = "C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/hidden-clock/"; EY = ("EC", "EO"); FM = ["ubm_base", "labram", "cbramod", "reve"]; CL = ["band_power", "connectivity", "coherence"]; RD = ["ubm_random", "labram_random"]
HPF, HPC = ["hp_ubm_base", "hp_labram"], ["hp_band_power", "hp_connectivity", "hp_coherence"]; P = ("S2>S1", "S2>S3"); NB = 10000
H = np.load(O + "job2_hits.npz"); FL = np.load(O + "job2_flips.npz"); T = json.load(open(O + "job2_transfer.json")); J1 = json.load(open(O + "job1_dortmund.json")); CV = json.load(open(O + "job1_cvhits.json")); out = {}
rng = np.random.default_rng(0)


def stat(x, null=0.5):     # x: one value per person
    x = np.asarray(x, float); b = x[rng.integers(0, len(x), (NB, len(x)))].mean(1); d = x - null; s = (rng.choice([-1, 1], (NB, len(x))) * d).mean(1)
    return dict(mean=round(float(x.mean()), 4), lo=round(float(np.percentile(b, 2.5)), 4), hi=round(float(np.percentile(b, 97.5)), 4), p_signflip_two_sided=round(float((1 + (np.abs(s) >= abs(d.mean()) - 1e-12).sum()) / (NB + 1)), 5), n=len(x))


A = lambda ms, ps, c="A", t="swu", src=H: np.mean([src[f"{m}|{e}|{t}|{c}|{p}"] for m in ms for e in EY for p in ps], 0)


def flip_p(ms, ps, c="A", t="swu", minus=None):
    f = A(ms, ps, c, t, FL) - (0 if minus is None else A(minus, ps, c, t, FL)); o = A(ms, ps, c, t).mean() - (0 if minus is None else A(minus, ps, c, t).mean())
    return dict(observed=round(float(o), 4), flipped_mean_first100=round(float(f[:100].mean()), 4), flipped_mean_2000=round(float(f.mean()), 4), flipped_sd=round(float(f.std()), 4), flipped_p2_5=round(float(np.percentile(f, 2.5)), 4), flipped_p97_5=round(float(np.percentile(f, 97.5)), 4), p_one_sided=round(float((1 + (f >= o - 1e-9).sum()) / (len(f) + 1)), 5))


out["PRIMARY"] = stat(A(FM, P)); out["primary_vs_flipped_clocks"] = flip_p(FM, P)
for p in ("S2>S1", "S2>S3", "S3>S1"):
    out[f"pretrained {p}"] = stat(A(FM, (p,))); out[f"pretrained {p} vs flipped"] = flip_p(FM, (p,)); out[f"classical {p}"] = stat(A(CL, (p,))); out[f"classical {p} vs flipped"] = flip_p(CL, (p,)); out[f"random_weights {p}"] = stat(A(RD, (p,)))
out["classical primary"] = stat(A(CL, P)); out["pretrained_minus_classical"] = stat(A(FM, P) - A(CL, P), 0); out["pretrained_minus_classical vs flipped"] = flip_p(FM, P, minus=CL)
tw = ["ubm_base", "labram"]; out["random twins primary"] = stat(A(RD, P)); out["UBM+LaBraM pretrained primary"] = stat(A(tw, P)); out["UBM+LaBraM pretrained minus random twins"] = stat(A(tw, P) - A(RD, P), 0)
out["highpass UBM+LaBraM primary"] = stat(A(HPF, P)); out["highpass classical primary"] = stat(A(HPC, P)); out["amplitude primary"] = stat(np.mean([H[f"amp|{e}|swu|A|{p}"] for e in EY for p in P], 0)); out["amplitude detail"] = T["amp"]
out["calendar clock S3>S1 pretrained"] = stat(A(FM, ("S3>S1",), "CAL")); out["calendar clock S3>S1 classical"] = stat(A(CL, ("S3>S1",), "CAL")); out["calendar clock S3>S1 vs flipped"] = flip_p(FM, ("S3>S1",), "CAL"); out["calendar clock S2>S1, S2>S3 pretrained"] = stat(A(FM, P, "CAL"))
wv = H["who|next visit"]; pp = lambda x, w: np.array([x[w == u].mean() for u in np.unique(w)])
out["Clock A, ds007176 next visit, pretrained"] = stat(pp(A(FM, ("next visit",), "A", "ds007176"), wv)); out["Clock A, ds007176 next visit, classical"] = stat(pp(A(CL, ("next visit",), "A", "ds007176"), wv)); out["Clock A, ds007176 next visit vs flipped"] = flip_p(FM, ("next visit",), "A", "ds007176")
out["eye state Dortmund -> SWU"] = {m: T[f"{m}|EYE"]["acc"] for m in FM + CL + RD}
wd = H["who|halves"]; ws = np.repeat(np.arange(60), 3)       # present[] flattening order: person, then session


def clockB(ms, ds=("swu", "ds007176")):
    x = np.concatenate([A(ms, ("halves",), "B", d) for d in ds]); w = np.concatenate([{"swu": ws, "ds007176": 1000 + wd}[d] for d in ds]); u, ix = np.unique(w, return_inverse=True)
    s, c = np.bincount(ix, x), np.bincount(ix); I = rng.integers(0, len(u), (NB, len(u))); b = s[I].sum(1) / c[I].sum(1); z = rng.choice([-1, 1], (NB, len(u))) @ (s - 0.5 * c) / c.sum()
    f = np.concatenate([np.mean([FL[f"{m}|{e}|{d}|B|halves"] for m in ms for e in EY], 0)[None] * len({"swu": ws, "ds007176": wd}[d]) for d in ds]).sum(0) / len(x)
    return dict(mean=round(float(x.mean()), 4), lo=round(float(np.percentile(b, 2.5)), 4), hi=round(float(np.percentile(b, 97.5)), 4), p_signflip_two_sided=round(float((1 + (np.abs(z) >= abs(x.mean() - .5) - 1e-12).sum()) / (NB + 1)), 5), people=len(u), recordings=len(x), flipped_mean=round(float(f.mean()), 4), flipped_sd=round(float(f.std()), 4), p_vs_flipped=round(float((1 + (f >= x.mean() - 1e-9).sum()) / (len(f) + 1)), 5))


for nm, ms in (("pretrained", FM), ("classical", CL), ("random_weights", RD), ("highpass UBM+LaBraM", HPF), ("highpass classical", HPC)):
    out[f"Clock B pooled {nm}"] = clockB(ms); out[f"Clock B SWU {nm}"] = clockB(ms, ("swu",)); out[f"Clock B ds007176 {nm}"] = clockB(ms, ("ds007176",))
hv = lambda c, m, e: float(np.mean(CV[f"{m}|{e}|swu|{c}"])); out["Dortmund held-out people (paired order)"] = {c: {m: [round(hv(c, m, e), 3) for e in EY] for m in FM + CL + RD + HPF + HPC} for c in ("A", "B")}
out["table SWU clock A per model and eye"] = {m: {e: {p: round(T[f"{m}|{e}|swu|A|{p}"]["acc"], 3) for p in ("S2>S1", "S2>S3", "S3>S1")} for e in EY} for m in FM + CL + RD + HPF + HPC}
out["table clock B per model"] = {m: {d: [round(T[f"{m}|{e}|{d}|B|halves"]["acc"], 3) for e in EY] for d in ("swu", "ds007176")} for m in FM + CL + RD + HPF + HPC}
p1 = out["PRIMARY"]; pc = out["pretrained_minus_classical"]; b = out["Clock B pooled pretrained"]
out["RULE"] = {"1": bool(p1["mean"] >= .65 and p1["lo"] > .55), "2": bool(out["pretrained S2>S1"]["lo"] > .5 and out["pretrained S2>S3"]["lo"] > .5), "3": bool(pc["mean"] >= .05 and pc["lo"] > 0), "4": bool(b["mean"] >= .55 and b["lo"] > .5), "KILL": bool(p1["mean"] < .55 or out["pretrained S2>S3"]["mean"] <= .5)}
try:
    B = json.load(open(O + "job3_benchmark.json")); PP = json.load(open(O + "job3_perperson.json")); sx = np.array(B["sex"]); c = {}
    g = lambda m, k: np.array(PP[f"{m}|{k}"])
    for nm, ms in [("pretrained", FM), ("classical", CL), ("random", RD)] + [(m, [m]) for m in FM + CL]:
        o = np.mean([g(m, "eyes|fixed") - g(m, "eyes|counterbalanced") for m in ms], 0); r = {"eyes fixed": round(float(np.mean([g(m, "eyes|fixed") for m in ms])), 4), "eyes honest": round(float(np.mean([g(m, "eyes|counterbalanced") for m in ms])), 4), "eyes overstatement": stat(o, 0), "eyes fixed_then_reversed (exploratory)": round(float(np.mean([g(m, "eyes|fixed_then_reversed") for m in ms])), 4)}
        q = np.mean([g(m, f"sex{e}|fixed") - g(m, f"sex{e}|counterbalanced") for m in ms for e in EY], 0); iF, iM = np.where(sx > 0)[0], np.where(sx < 0)[0]; bt = (q[rng.choice(iF, (NB, len(iF)))].mean(1) + q[rng.choice(iM, (NB, len(iM)))].mean(1)) / 2
        ba = lambda k: round(float(np.mean([(g(m, f"sex{e}|{k}")[iF].mean() + g(m, f"sex{e}|{k}")[iM].mean()) / 2 for m in ms for e in EY])), 4)
        r.update({"sex fixed": ba("fixed"), "sex honest": ba("counterbalanced"), "sex overstatement": dict(mean=round(float((q[iF].mean() + q[iM].mean()) / 2), 4), lo=round(float(np.percentile(bt, 2.5)), 4), hi=round(float(np.percentile(bt, 97.5)), 4)), "placebo unpaired": stat(np.mean([g(m, f"placebo{e}|unpaired") for m in ms for e in EY], 0))}); c[nm] = r
    rk = lambda k: [m for m in sorted(FM + CL, key=lambda m: -np.mean([B["acc"][m][x] for x in k]))]
    c["ranking"] = {"eyes fixed": rk(["eyes|fixed"]), "eyes honest": rk(["eyes|counterbalanced"]), "sex fixed": rk(["sexEC|fixed", "sexEO|fixed"]), "sex honest": rk(["sexEC|counterbalanced", "sexEO|counterbalanced"])}
    c["kendall"] = {"eyes": float(kendalltau(*[[B["acc"][m][f"eyes|{k}"] for m in FM + CL] for k in ("fixed", "counterbalanced")])[0]), "sex": float(kendalltau(*[[B["acc"][m][f"sexEC|{k}"] + B["acc"][m][f"sexEO|{k}"] for m in FM + CL] for k in ("fixed", "counterbalanced")])[0])}
    out["PART C and D"] = c
except FileNotFoundError:
    pass
json.dump(out, open(O + "summary.json", "w"), indent=1)
for k, v in out.items():
    if k != "PART C and D":
        print(k, "::", json.dumps(v))
    else:
        for a, z in v.items():
            print("  C/D", a, "::", json.dumps(z))
