"""Job 3 (Dortmund only): what a fixed condition order costs an ordinary, person-disjoint benchmark (part C) and the placebo benchmark (part D)."""
import sys; sys.path.insert(0, "C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/hidden-clock")
from clock_common import *
smoke = "--smoke" in sys.argv; models = [a for a in sys.argv[1:] if not a.startswith("--")] or FM + CL + RAND
J = json.load(open(BP + "results/v3_cached_dortmund_all.json")); sexd = J["sex_f"]; REPS = 1 if smoke else 5; n = 208; per, res = {}, {}


def ridge(Ztr, y, Zte):   # standardised with the training rows; both classes weigh the same; penalty by closed-form leave-one-out
    mu, sd = Ztr.mean(0), Ztr.std(0); inv = torch.where(sd > 1e-6, 1 / sd.clamp_min(1e-6), torch.zeros_like(sd)); A, B = (Ztr - mu) * inv, (Zte - mu) * inv
    t = torch.where(y > 0, len(y) / (2 * (y > 0).sum()), -len(y) / (2 * (y < 0).sum())).double()
    K = (A @ A.T).double(); ev, Q = torch.linalg.eigh(K); m = K.diag().mean(); best = None
    for l in LAMS:
        g = 1 / (ev.clamp_min(0) + l * m); a = Q @ (g * (Q.T @ t)); loo = float(((a / ((Q ** 2) @ g)) ** 2).mean())
        if best is None or loo < best[0]:
            best = (loo, a)
    return ((B @ A.T).double() @ best[1])


for m in models:
    X = {e: load(m, "dortmund", e).mean(2) for e in EYES}; subs = meta(m, "dortmund")[0]; sex = torch.tensor([1.0 if sexd[s] else -1.0 for s in subs], device=dev); acc = {}

    def add(k, idx, ok):
        v = acc.setdefault(k, [np.zeros(n), np.zeros(n)]); np.add.at(v[0], idx, ok.double().cpu().numpy()); np.add.at(v[1], idx, 1.0)
    for rep in range(REPS):
        perm = np.random.default_rng(100 + rep).permutation(n); rs = np.random.default_rng(900 + rep)
        for f in range(4):
            te = np.sort(perm[f::4]); tr = np.sort(np.setdiff1d(perm, te)); TR, TE = torch.tensor(tr, device=dev), torch.tensor(te, device=dev)
            hf = lambda k: torch.tensor(rs.permutation(k) < k // 2, device=dev)        # random half of the people
            half_tr, half_te = hf(len(tr)), hf(len(te)); one = torch.ones(1, device=dev)
            pick = lambda E, idx, v, late: torch.where(late[:, None], X[E][idx, v + 1], X[E][idx, v])      # late: after the task block instead of before
            const = lambda b, k: torch.full((k,), b, device=dev)
            des = {"fixed": [(const(False, len(tr)), const(False, len(te))), (const(True, len(tr)), const(True, len(te)))], "counterbalanced": [(half_tr, half_te), (~half_tr, ~half_te)]}
            yt = torch.cat([const(1.0, len(tr)), const(-1.0, len(tr))]); ye = torch.cat([const(1.0, len(te)), const(-1.0, len(te))]); who = np.r_[te, te]
            for dn, prs in des.items():      # eyes closed (+1) against open (-1); eyes open is taken at the other time
                for ltr, lte in prs:
                    s = ridge(torch.cat([pick("EC", TR, 0, ltr), pick("EO", TR, 0, ~ltr)]), yt, torch.cat([torch.cat([pick("EC", TE, 2, q), pick("EO", TE, 2, ~q)]) for q in ([lte, ~lte] if dn == "fixed" else [lte])]))
                    N2 = len(ye); add(f"eyes|{dn}", who, torch.sign(s[:N2]) == ye)
                    if dn == "fixed":     # exploratory: trained in a fixed order, tested on the opposite order
                        add("eyes|fixed_then_reversed", who, torch.sign(s[N2:]) == ye)
            for E in EYES:                   # sex (+1 female) as the label
                ys, yq = sex[TR], sex[TE]
                hs = torch.zeros(len(tr), dtype=torch.bool, device=dev); hq = torch.zeros(len(te), dtype=torch.bool, device=dev)
                for c in (1.0, -1.0):       # half of each sex before, half after
                    for y_, h_ in ((ys, hs), (yq, hq)):
                        i = torch.nonzero(y_ == c)[:, 0]; h_[i[hf(len(i))]] = True
                for dn, prs in {"fixed": [(ys < 0, yq < 0), (ys > 0, yq > 0)], "counterbalanced": [(hs, hq), (~hs, ~hq)]}.items():
                    for ltr, lte in prs:
                        add(f"sex{E}|{dn}", te, torch.sign(ridge(pick(E, TR, 0, ltr), ys, pick(E, TE, 2, lte))) == yq)
                # part D: before (+1) or after (-1), nothing else differs
                s = ridge(torch.cat([X[E][TR, 0], X[E][TR, 1]]), yt, torch.cat([X[E][TE, 2], X[E][TE, 3]])); k = len(te)
                add(f"placebo{E}|unpaired", who, torch.sign(s) == ye); add(f"placebo{E}|paired", te, s[:k] > s[k:])
    for k, (a, c) in acc.items():
        per[f"{m}|{k}"] = (a / np.maximum(c, 1)).round(4).tolist()
    sx = sex.cpu().numpy(); val = lambda k, v: float((np.array(v)[sx > 0].mean() + np.array(v)[sx < 0].mean()) / 2) if k.split("|")[1].startswith("sex") else float(np.mean(v))
    res[m] = {k.split("|", 1)[1]: val(k, v) for k, v in per.items() if k.startswith(m + "|")}; log(m, {k: round(v * 100, 1) for k, v in res[m].items()} if not smoke else {k: len(per[f"{m}|{k}"]) for k in res[m]})
    if not smoke:
        json.dump({"acc": res, "sex": sx.tolist()}, open(OUT + "job3_benchmark.json", "w"), indent=1); json.dump(per, open(OUT + "job3_perperson.json", "w"))
    del X; torch.cuda.empty_cache()
log("done, peak GPU GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
