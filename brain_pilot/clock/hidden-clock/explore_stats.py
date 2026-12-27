"""EXPLORATORY statistics on saved per-person files (CPU, small)."""
import json, numpy as np
O = "C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/hidden-clock/"; EY = ("EC", "EO"); FM = ["ubm_base", "labram", "cbramod", "reve"]; CL = ["band_power", "connectivity", "coherence"]; P = ("S2>S1", "S2>S3"); rng = np.random.default_rng(1)
Z = np.load(O + "job4_explore.npz"); H = np.load(O + "job2_hits.npz"); SW = np.load(O + "job2_scores.npz"); FL = np.load(O + "job2_flips.npz"); I = rng.integers(0, 60, (10000, 60)); out = {}
ci = lambda x: [round(float(v), 3) for v in (np.mean(x), *np.percentile(np.asarray(x)[I[:, :len(x)] % len(x)].mean(1), [2.5, 97.5]))]
main = lambda ms, ps=P: np.mean([H[f"{m}|{e}|swu|A|{p}"] for m in ms for e in EY for p in ps], 0); ex = lambda ms, ps=P: np.mean([Z[f"H|{m}|{e}|{p}"] for m in ms for e in EY for p in ps], 0)
out["registered pretrained primary"] = ci(main(FM))
for nm, ms in {"pretrained, loudness regressed out": ["noamp_" + m for m in FM], "classical, loudness regressed out": ["noamp_" + m for m in CL], "pretrained, electrode-averaged read-out": ["mean_" + m for m in FM], "classical original reference": ["fcz_band_power", "fcz_connectivity", "fcz_coherence"],
               "all classical together": ["classical_all"], "all classical + loudness": ["classical_all+loudness"], "head-average band power (CAR)": ["headmean_band_power"], "head-average band power (FCz)": ["headmean_fcz_band_power"]}.items():
    out[nm] = dict(primary=ci(ex(ms)), **{p: ci(ex(ms, (p,))) for p in ("S2>S1", "S2>S3", "S3>S1")})
best = ex(["headmean_fcz_band_power"]); out["pretrained minus best classical found (head-average band power, FCz)"] = ci(main(FM) - best); out["pretrained minus all classical together"] = ci(main(FM) - ex(["classical_all"])); out["pretrained mean read-out minus head-average band power (FCz)"] = ci(ex(["mean_" + m for m in FM]) - best)
out["pretrained minus random twins, S2>S3 only (UBM+LaBraM)"] = ci(main(FM[:2], ("S2>S3",)) - main(["ubm_random", "labram_random"], ("S2>S3",)))
out["reset completeness: S2>S1 minus S2>S3, pretrained"] = ci(main(FM, ("S2>S1",)) - main(FM, ("S2>S3",)))
out["hour clock read across halves (SWU)"] = {e: {"pretrained": ci(np.mean([Z[f"H|Aonhalves|{m}|{e}"] for m in FM], 0)), "classical": ci(np.mean([Z[f"H|Aonhalves|{m}|{e}"] for m in CL], 0))} for e in EY}
out["seconds clock read across sessions, pretrained"] = {p: ci(np.mean([Z[f"H|Bonsessions|{m}|{e}|{p}"] for m in FM for e in EY], 0)) for p in ("S2>S1", "S2>S3", "S3>S1")}
B = lambda ms, t: np.mean([H[f"{m}|{e}|{t}|B|halves"] for m in ms for e in EY], 0); d = np.concatenate([B(FM, t) - B(CL, t) for t in ("swu", "ds007176")]); w = np.concatenate([np.repeat(np.arange(60), 3), 1000 + H["who|halves"]]); u, ix = np.unique(w, return_inverse=True); s, c = np.bincount(ix, d), np.bincount(ix); J = rng.integers(0, len(u), (10000, len(u)))
out["Clock B pretrained minus classical, pooled"] = [round(float(v), 3) for v in (d.mean(), *np.percentile(s[J].sum(1) / c[J].sum(1), [2.5, 97.5]))]
wv = H["who|next visit"]; uu = np.unique(wv)
for m in FM + CL:
    h = np.mean([H[f"{m}|{e}|ds007176|A|next visit"] for e in EY], 0); pp = np.array([h[wv == q].mean() for q in uu]); K = rng.integers(0, len(uu), (10000, len(uu))); fl = np.mean([FL[f"{m}|{e}|ds007176|A|next visit"] for e in EY], 0); out[f"ds007176 next visit {m}"] = [round(float(v), 3) for v in (pp.mean(), *np.percentile(pp[K].mean(1), [2.5, 97.5]))] + ["p vs flipped, two-sided", round(float((1 + (np.abs(fl - .5) >= abs(h.mean() - .5) - 1e-9).sum()) / (len(fl) + 1)), 4)]
auc = lambda a, b: float((a[:, None] > b[None]).mean() + .5 * (a[:, None] == b[None]).mean())
out["UNPAIRED AUC of the frozen clock in SWU (different people compared)"] = {m: {e: [round(auc(Z[f"S|rec|{m}|{e}"][:, 1], Z[f"S|rec|{m}|{e}"][:, k]), 3) for k in (0, 2)] for e in EY} for m in FM + CL}
# raw signal changes in SWU
q, nm = Z["rawq"], [str(x) for x in Z["rawnames"]]; amp = [H[f"amp|{e}|swu|A|{p}"] for e in EY for p in P]
out["raw SWU: share of people higher in S2"] = {n: {e: [round(float((q[:, 1, ei, j] > q[:, r, ei, j]).mean()), 2) for r in (0, 2)] for ei, e in enumerate(EY)} for j, n in enumerate(nm)}
F = {m: np.stack([np.stack([SW[f"{m}|{e}|swu|A|{p}"] for p in P]) for e in EY]) for m in FM}      # eye, pair, person
Y = np.mean([v / v.std() for v in F.values()], 0); dq = np.stack([np.stack([q[:, 1, ei] - q[:, r, ei] for r in (0, 2)]) for ei in range(2)]); dq = dq / dq.std((0, 1, 2), keepdims=True)      # eye, pair, person, quantity
out["combined pretrained clock (mean of four): share ordered right"] = {e: [round(float((Y[ei, k] > 0).mean()), 3) for k in (0, 1)] for ei, e in enumerate(EY)}
for tag, cols in {"high frequency + mains (52-75, 49-51 Hz)": [nm.index("hf52-75"), nm.index("line49-51")], "all nine raw quantities": list(range(len(nm)))}.items():
    r = {}
    for k, p in enumerate(P):
        y, X = Y[:, k].mean(0), dq[:, k].mean(0)[:, cols]; A = np.c_[np.ones(60), X]; b = np.linalg.lstsq(A, y, rcond=None)[0]; bs = np.array([np.linalg.lstsq(A[i], y[i], rcond=None)[0][0] for i in I[:4000]]); r[p] = {"mean clock change": round(float(y.mean()), 3), "still there at zero raw change": round(float(b[0]), 3), "95%": [round(float(v), 3) for v in np.percentile(bs, [2.5, 97.5])], "R2": round(float(1 - ((y - A @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 2)}
    out["clock change after removing " + tag] = r
json.dump(out, open(O + "explore_stats.json", "w"), indent=1)
for k, v in out.items():
    print(k, "::", json.dumps(v))
