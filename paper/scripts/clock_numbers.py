"""Numbers behind Figure 8 and the within-visit clock section. Read-only on brain_pilot; writes clock_figure_data.json beside this script.
COG-BCI and SWU hits come from the logged test outputs; the position curve (exploratory) is computed here from stored features."""
import json, numpy as np, torch, scipy.io as sio
BP = "C:/Users/opnin/eeg-identity-paper/brain_pilot/"; LD = BP + "local_data/"; CF = BP + "clock/confirm/"; HC = BP + "clock/hidden-clock/"
rng = np.random.default_rng(0); FM = ["ubm_base", "labram", "cbramod", "reve"]; EY = ("EC", "EO")
def boot(x):
    x = np.asarray(x, float); i = rng.integers(0, len(x), (10000, len(x))); return [round(100 * float(v), 2) for v in (x.mean(), *np.percentile(x[i].mean(1), [2.5, 97.5]))]
z = np.load(CF + "test1_fcz_hits.npz"); h = np.load(HC + "job2_hits.npz"); R = {}
C = lambda ms, who=slice(None): boot(np.mean([z[f"{m}|{e}"].mean(1) for m in ms for e in EY], 0)[who])
for m in FM + ["band_power", "connectivity", "coherence", "bp_car", "bp_fcz", "loudness"]: R["cog " + m] = C([m])
R["cog four"] = C(FM); R["cog four, people 1-15"] = C(FM, slice(0, 15)); R["cog four, people 16-29"] = C(FM, slice(15, 29)); R["cog Meta, people 16-29"] = C(["ubm_base"], slice(15, 29))
for q in ("S2>S1", "S2>S3", "S3>S1"):
    for m in FM: R[f"swu {q} {m}"] = boot(np.mean([h[f"{m}|{e}|swu|A|{q}"] for e in EY], 0))
    R[f"swu {q} four"] = boot(np.mean([h[f"{m}|{e}|swu|A|{q}"] for m in FM for e in EY], 0))
# clock reading against position in the session (exploratory): electrode-averaged features, Dortmund eyes-open direction, task and session means removed
S = {"ubm_base": ("feats/dortmund/ubm_base.pt", "ubm_base_pretrained_mean"), "labram": ("feats/dortmund/labram.pt", "labram_pretrained_mean"), "cbramod": ("feats_abl/dortmund/cbramod_f03_75.pt", "cbramod_f03_75_final_mean"), "reve": ("feats/dortmund/reve_offfilt.pt", "reve_pretrained_offfilt_mean")}
code = {"twoback": 3, "oneback": 4, "zeroback": 5, "matbeasy": 6, "matbmed": 7, "matbdiff": 8}; T = {}
for f in FM[:1] + ["labram+cbramod+classical", "reve"]:
    for c, d in torch.load(LD + f"cogbci/feats_tasks_fcz_{f}.pt", weights_only=False)["F"].items(): T.setdefault(c, {}).update({k: v.numpy() for k, v in d.items() if k.endswith("_mean")})
nb = sio.loadmat(LD + "cogbci/meta/notebook.mat", squeeze_me=True, struct_as_record=False)["notebook"]
P = np.array([[[list(getattr(getattr(nb, f"SBJ_{i}"), f"SESS_{s}").Order).index(k) for k in code.values()] for s in (1, 2, 3)] for i in range(1, 30)]).astype(float)
cen = lambda a: (lambda b: b - b.mean(2, keepdims=True))(a - a.mean((0, 1)))
def corr(A, P): a, p = cen(A), cen(P); return float((a * p).sum() / np.sqrt((a ** 2).sum() * (p ** 2).sum()))
curves = []; rs = []; null = []
for m, (f, n) in S.items():
    X = torch.load(LD + f, mmap=True, weights_only=False)["F"]["EO"][n].float().mean(2).numpy(); X = X / X.reshape(-1, X.shape[-1]).std(0)
    D = np.concatenate([X[:, 1] - X[:, 0], X[:, 3] - X[:, 2]]).astype(float); K = D @ D.T; w = D.T @ np.linalg.solve(K + .1 * np.trace(K) / len(K) * np.eye(len(K)), np.ones(len(K)))
    A = np.stack([T[c][m + "_mean"] for c in code], 2); A = (A / A.reshape(-1, A.shape[-1]).std(0)) @ w; rs.append(corr(A, P)); a = cen(A); curves.append(a / a.std())
    null.append([corr(A, np.take_along_axis(P, rng.random(P.shape).argsort(2), 2)) for _ in range(1000)])
Y = np.mean(curves, 0); R["position corr per model"] = dict(zip(S, np.round(rs, 3).tolist())); R["position corr mean"] = round(float(np.mean(rs)), 3); nm = np.mean(null, 0)
R["position null 97.5"] = round(float(np.percentile(nm, 97.5)), 3); R["position p"] = float((1 + (nm >= np.mean(rs)).sum()) / (1 + nm.size))
B = rng.integers(0, 29, (4000, 29)); cur = []
for p in range(8):
    M = P == p; s, c = (Y * M).sum((1, 2)), M.sum((1, 2)); bs = s[B].sum(1) / c[B].sum(1); cur.append([p + 1, round(float(s.sum() / c.sum()), 3), *np.round(np.percentile(bs, [2.5, 97.5]), 3).tolist(), int(c.sum())])
R["position curve"] = cur
t1, t2 = json.load(open(CF + "test2_swu.json")), json.load(open(CF + "test2_cog.json"))
for nme, t in (("swu", t1), ("cog", t2)):
    for lab in ("PRIMARY 4 pretrained", *FM): R[f"bench {nme} {lab}"] = {k: t[lab][k] for k in ("fixed", "balanced", "reversed", "overstatement")}
json.dump(R, open("C:/Users/opnin/eeg-identity-paper/paper/scripts/clock_figure_data.json", "w"), indent=1)
for k, v in R.items(): print(k, v)
