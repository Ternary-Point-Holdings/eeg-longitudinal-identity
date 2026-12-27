"""Stage 1: Dortmund. usage: run_main.py OUT.json [--n 48 --draws 20]"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
out_f = sys.argv[1]; arg = lambda k, d: int(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
NN, B = arg("--n", 208), arg("--draws", 200); res = {"n_used": NN, "draws": B}
def save(): json.dump(res, open(out_f, "w"), indent=0, default=float)
avg = lambda T: T[:NN].mean(2)            # [n, 4, D]
JOBS = [("ubm_base_pretrained_mean", "feats/dortmund/ubm_base.pt"), ("ubm_base_random_mean", "feats/dortmund/ubm_base.pt"), ("band_power_car", "feats/dortmund/classical.pt"), ("coh_complex_car", "feats/dortmund/classical.pt"),
        ("labram_pretrained_mean", "feats/dortmund/labram.pt"), ("cbramod_f03_75_final_mean", "feats_abl/dortmund/cbramod_f03_75.pt"), ("reve_pretrained_offfilt_mean", "feats/dortmund/reve_offfilt.pt"), ("ubm_base_f05_75_mean", "feats_hp05/dortmund/ubm_base.pt")]
def pseudo_test(T, sx, tag):
    ref = avg(T)[:, :2]; T = T[:NN]; P = {}
    for nm, vs in (("real", [T[:, [0, 1, 2, 3], h] for h in (0, 1)]), ("pseudo", [torch.stack([T[:, r, 0], T[:, r, 1], T[:, r + 2, 0], T[:, r + 2, 1]], 1) for r in (0, 1)])):
        o = [observed(make_folds(x, ref, sx), NN) for x in vs]; P[nm] = {k: np.mean([q[k] for q in o], 0) for k in ("raw_all", "res_all", "res_look")}
    r = {f"{a}_{k}": boot(P[a][k]) for a in P for k in P[a]}; r["paired_res_all"] = boot(P["real"]["res_all"] - P["pseudo"]["res_all"]); r["paired_p"] = signflip(P["real"]["res_all"] - P["pseudo"]["res_all"])
    r["paired_res_look"] = boot(P["real"]["res_look"] - P["pseudo"]["res_look"]); r["_per"] = {a: P[a]["res_all"].round(5).tolist() for a in P}
    log(f"    matched noise {tag}: real raw {r['real_raw_all'][0]:.3f} resid {r['real_res_all'][0]:.3f} {np.round(r['real_res_all'][1:],3)} | pseudo raw {r['pseudo_raw_all'][0]:.3f} resid {r['pseudo_res_all'][0]:.3f} {np.round(r['pseudo_res_all'][1:],3)} | diff {np.round(r['paired_res_all'],3)} p {r['paired_p']:.4f}"); return r
def use_test(folds, X4, sx, n):
    S = {k: np.zeros(n) for k in ("base", "own", "look", "look_c_own", "base2", "own2", "look2")}; cs = []; sx = torch.tensor(sx, device=DEV)
    def lopo(H, al, m):      # leave-one-PERSON-out residuals of a dual ridge with rows [visit1 | visit2]
        i = torch.arange(m, device=DEV); b = torch.stack([torch.stack([H[i, i], H[i, i + m]], 1), torch.stack([H[i + m, i], H[i + m, i + m]], 1)], 1); e = torch.linalg.solve(b.double(), torch.stack([al[i], al[i + m]], 1).double()).float(); return e[:, 0], e[:, 1]
    for _, F in folds:
        tr, te = F.tr, F.te; m = len(tr); Y = torch.cat([F.D[0][tr], F.D[1][tr]]); al, l = F.ridge(Y[None]); al = al[0]; H = F.H[int(l[0])]; e1, _ = lopo(H, al, m)
        un = lambda c: nrm(c, dim=1); deax = lambda r, c: r - (r * un(c)).sum(1, True) * un(c)
        Rtr, Rte = deax(e1, F.C[0][tr]), F.R[0]; Etr = F.D[1][tr] - (F.D[0][tr] - e1); Ete = F.D[1][te] - F.Kte[0] @ al
        def nearest(ix):
            q = un(F.C[0][ix]) @ un(F.C[0][ix]).T; q[sx[ix][:, None] != sx[ix][None]] = -9; q.fill_diagonal_(-9); return q.argmax(1)
        Ltr, Lte = Rtr[nearest(tr)], Rte[nearest(te)]; pre = [F.Z[:, 0], F.Z[:, 2]]; pm = (pre[0][tr].mean(0) + pre[1][tr].mean(0)) / 2; A2 = torch.cat([p[tr] - pm for p in pre]); H2, hd2 = F.invs(A2)
        h, hd = F.H, F.hd; F.H, F.hd = H2, hd2; al2, l2 = F.ridge(Y[None]); F.H, F.hd = h, hd; al2 = al2[0]; _, E2tr = lopo(H2[int(l2[0])], al2, m); E2te = F.D[1][te] - (pre[1][te] - pm) @ A2.T @ al2
        fit = lambda E, R: float((E * R).sum() / (R * R).sum()); c = [fit(Etr, Rtr), fit(Etr, Ltr), fit(E2tr, Rtr), fit(E2tr, Ltr)]; cs.append(c); sq = lambda e: (e ** 2).sum(1).cpu().numpy() / 5; t = te.cpu().numpy()
        for k, e in (("base", Ete), ("own", Ete - c[0] * Rte), ("look", Ete - c[1] * Lte), ("look_c_own", Ete - c[0] * Lte), ("base2", E2te), ("own2", E2te - c[2] * Rte), ("look2", E2te - c[3] * Lte)): S[k][t] += sq(e)
    g = np.random.default_rng(5); ix = g.integers(0, n, (10000, n)); r = {"c_own_look_own2_look2": np.mean(cs, 0).tolist()}
    def red(a, b, d=None):   # percent of the baseline squared error removed, pooled over people; bootstrap over people
        f = lambda i: 100 * (S[b][i].sum(-1) - S[a][i].sum(-1)) / S[d or b][i].sum(-1); z = f(ix); return [float(f(np.arange(n))), float(np.quantile(z, .025)), float(np.quantile(z, .975))]
    r.update(own_vs_base=red("own", "base"), look_vs_base=red("look", "base"), look_c_own_vs_base=red("look_c_own", "base"), own_vs_look=red("own", "look", "base"), own2_vs_base2=red("own2", "base2"), look2_vs_base2=red("look2", "base2"), own2_vs_look2=red("own2", "look2", "base2"), base2_vs_base=red("base2", "base"))
    r["own_better_than_look_share"] = float((S["own"] < S["look"]).mean()); r["signflip_p_own_vs_look_relative"] = signflip((S["look"] - S["own"]) / S["base"]); r["_per"] = {k: v.round(3).tolist() for k, v in S.items()}
    log("    USE TEST % squared error removed:", {k: np.round(v, 2).tolist() for k, v in r.items() if k != "_per"}); return r
first = True
for name, path in JOBS:
    if name == "coh_complex_car": pass
    T, subs, amp, _ = load(path, [name]); T = T[name]; sx, age = sex_age(subs[:NN]); X4 = avg(T); prim = name == "ubm_base_pretrained_mean"
    assert T.shape[:3] == (208, 4, 2) and bool(torch.isfinite(T).all()); log("loaded", name, tuple(T.shape))
    o, folds, O = full(X4, X4[:, :2], sx, B=B, synth=prim or name in ("band_power_car", "coh_complex_car"), tag=name); res[name] = o
    if prim: res["subs"] = subs[:NN]; res["use_test"] = use_test(folds, X4, sx, NN)
    del folds; res[name]["pseudo"] = pseudo_test(T, sx, name); save()
    G = None if amp is None else torch.log(amp[:NN]); G = None if G is None else torch.stack([G[:, 1] - G[:, 0], G[:, 3] - G[:, 2]], 1)
    if prim or name in ("band_power_car", "coh_complex_car", "ubm_base_f05_75_mean"):
        if G is not None: res[name]["amp_regressed"], _, _ = full(X4, X4[:, :2], sx, G, B=B, stress=False, tag=name + " | amp regressed"); save()
        else: log("    no amp tensor in", path)
    if prim:
        k = [i for i in range(NN) if float(amp[i].max()) <= 100 and subs[i] not in ("sub-005", "sub-516")]; res[name]["dropped_loud"], _, _ = full(X4[k], X4[k][:, :2], sx[k], B=B, stress=False, tag=f"{name} | without loud people")
        pm = np.random.default_rng(20261226).permutation(NN)
        for i in (0, 1): k = np.sort(pm[i::2]); res[name][f"half{i+1}"], _, _ = full(X4[k], X4[k][:, :2], sx[k], B=B, stress=False, tag=f"{name} | half {i+1}")
        d = T.shape[-1] // 2
        for i, e in enumerate(("EC", "EO")): x = X4[..., i * d:(i + 1) * d]; res[name][e], _, _ = full(x, x[:, :2], sx, B=B, stress=False, tag=f"{name} | {e} alone"); res[name][e]["pseudo"] = pseudo_test(T[..., i * d:(i + 1) * d], sx, e)
        x = torch.stack([X4[:, 0, :d], X4[:, 0, d:], X4[:, 2, :d], X4[:, 2, d:]], 1); res[name]["EO_minus_EC"], _, _ = full(x, x[:, :2], sx, B=B, stress=False, tag=f"{name} | POSITIVE EO-EC (pre)"); save()
    del T, X4
save(); log("DONE")
