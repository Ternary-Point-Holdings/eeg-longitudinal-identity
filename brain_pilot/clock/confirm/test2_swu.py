from bench_common import *
import itertools, sys
M = {"ubm_base": "ubm_base_pretrained_perchannel", "labram": "labram_pretrained_perchannel", "cbramod": "cbramod_pretrained_perchannel", "reve": "reve_pretrained_perchannel",
     "band_power": "band_power_car", "connectivity": "connectivity_car", "coherence": "coh_complex_car"}
FM = list(M)[:4]; REPS = 10; n = 60; per = {}
for m, name in M.items():
    d = torch.load(BP + f"local_data/feats_tasks/swu/{m if m in FM else 'classical'}.pt", mmap=True, weights_only=False); T = sorted(d["F"]); X = {t: d["F"][t][name][:, :2].float().mean(2).to(dev) for t in T}
    if m == "ubm_base": log("tasks", T, {t: tuple(x.shape) for t, x in X.items()})
    acc = {}
    def add(k, who, ok):
        v = acc.setdefault(k, np.zeros((2, n))); np.add.at(v[0], who, ok.double().cpu().numpy()); np.add.at(v[1], who, 1.0)
    for rep in range(REPS):
        perm = np.random.default_rng(100 + rep).permutation(n); rs = np.random.default_rng(900 + rep)
        for f in range(4):
            te = np.sort(perm[f::4]); tr = np.sort(np.setdiff1d(perm, te)); TR, TE = torch.tensor(tr, device=dev), torch.tensor(te, device=dev)
            h = torch.tensor(rs.permutation(len(tr)) < len(tr) // 2, device=dev).long(); z = torch.zeros(len(tr), dtype=torch.long, device=dev)
            y = torch.cat([torch.ones(len(tr)), -torch.ones(len(tr))]).to(dev); ye = torch.cat([torch.ones(len(te)), -torch.ones(len(te))]).to(dev); who = np.r_[te, te]
            for A, B in itertools.combinations(T, 2):
                # s = session index of task A; task B takes the other session
                tests = [torch.cat([X[A][TE, s], X[B][TE, 1 - s]]) for s in (0, 1)]
                for arm, sess in (("fixed0", z), ("fixed1", z + 1), ("bal0", h), ("bal1", 1 - h)):
                    s = ridge(torch.cat([X[A][TR, sess], X[B][TR, 1 - sess]]), y, tests)
                    for q in (0, 1):
                        ok = torch.sign(s[q]) == ye
                        if arm[:3] == "bal": add(f"{A}-{B}|balanced", who, ok)
                        else: add(f"{A}-{B}|" + ("fixed" if int(arm[-1]) == q else "reversed"), who, ok)
            for t in T:   # placebo: session 1 or 2 of the same task
                s, = ridge(torch.cat([X[t][TR, 1], X[t][TR, 0]]), y, [torch.cat([X[t][TE, 1], X[t][TE, 0]])]); add(f"{t}|placebo", who, torch.sign(s) == ye)
    for k, v in acc.items(): per[f"{m}|{k}"] = (v[0] / v[1]).tolist()
    log(m, {k: round(100 * float((v[0] / v[1]).mean()), 1) for k, v in acc.items()})
json.dump(per, open(OUT + "test2_swu_perperson.json", "w")); P = sorted({k.split("|")[1] for k in per if k.endswith("fixed")}); g = lambda ms, arm, ps=P: np.mean([per[f"{m}|{p}|{arm}"] for m in ms for p in ps], 0)
R = {}
for lab, ms in [("PRIMARY 4 pretrained", FM)] + [(m, [m]) for m in M] + [("classical mean", list(M)[4:])]:
    R[lab] = dict(fixed=boot(g(ms, "fixed")), balanced=boot(g(ms, "balanced")), reversed=boot(g(ms, "reversed")), overstatement=boot(g(ms, "fixed") - g(ms, "balanced")), placebo=boot(np.mean([per[f"{m}|{t}|placebo"] for m in ms for t in T], 0)))
    log(lab, R[lab])
for p in P: R[p] = boot(g(FM, "fixed", [p]) - g(FM, "balanced", [p])); log("pair", p, R[p])
json.dump(R, open(OUT + "test2_swu.json", "w"), indent=1); log("done")
