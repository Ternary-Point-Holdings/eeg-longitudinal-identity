"""change-signature: shared code. Follows SPEC.md. Steps 1-4 are ported from the prototype leak2.py."""
import torch, numpy as np, json, time
T0 = time.time(); DEV = "cuda"; ROOT = "C:/Users/opnin/eeg-identity-paper/brain_pilot/"; LAMS = (.01, .1, 1., 10., 100.)
FAMS = ("gain", "lowrank", "tanh", "rank1"); nrm = torch.nn.functional.normalize
def log(*a): print(f"[{time.strftime('%T')} t+{time.time()-T0:6.1f}s]", *a, flush=True)
def sex_age(subs):
    d = json.load(open(ROOT + "results/v2_dortmund_downstream.json")); return np.array([d["sex_f"][s] > .5 for s in subs]), np.array([d["age"][s] for s in subs], float)
def load(path, names, eyes=("EC", "EO"), extra=()):
    """-> dict name -> [n, rec, half, D] (eyes concatenated), subs, amp, extras"""
    d = torch.load(ROOT + "local_data/" + path, mmap=True, weights_only=False)
    out = {k: torch.cat([d["F"][e][k].float() for e in eyes], -1).clone() for k in names}
    return out, list(d["subs"]), (d["amp"].float().clone() if "amp" in d else None), {k: d[k].clone() for k in extra}
def derange(n, B, g):          # B random single-cycle permutations: nobody is mapped to themselves
    p = torch.rand(B, n, generator=g).argsort(1); q = torch.empty_like(p); q.scatter_(1, p, p.roll(-1, 1)); return q.to(DEV)

def person_auc(R1, R2, look=None, own_perm=None):
    """R1, R2 [..., t, P] -> per-person AUC_all, AUC_look, top1. look = (idx [t,k], weight [t,k])"""
    S = nrm(R1, dim=-1) @ nrm(R2, dim=-1).transpose(-1, -2); t = S.shape[-1]
    if own_perm is not None: S = torch.gather(S.expand(*own_perm.shape), -1, own_perm)   # columns re-ordered so that the pretend owner sits on the diagonal
    return sim_auc(S, look)
def sim_auc(S, look=None):
    t = S.shape[-1]; own = S.diagonal(dim1=-2, dim2=-1)[..., None]; W = (S < own).float() + .5 * (S == own).float()
    off = 1 - torch.eye(t, device=S.device); a = (W * off).sum(-1) / (t - 1); top = ((S > own).float() * off).sum(-1).eq(0).float()
    if look is None: return a, a * float("nan"), top
    ix, w = look; l = (torch.gather(W, -1, ix.expand(*S.shape[:-1], ix.shape[-1])) * w).sum(-1) / w.sum(-1); return a, l, top

class Fold:
    def __init__(s, X4, ref, tr, te, sex=None, G=None, nk=40, na=20):
        """X4 [n, 4, D] = a1, b1, a2, b2; change = b - a. ref [n, k, D] = recordings used for z-scoring (training people). G [n, 2, q] nuisance change."""
        s.tr, s.te = tr, te; n = X4.shape[0]; r = ref[tr].flatten(0, 1); mu, sd = r.mean(0), r.std(0); k = sd > 1e-6
        Z = ((X4[..., k] - mu[k]) / sd[k]); qs = None
        if Z.shape[-1] > 4 * n:
            F = Z.reshape(4 * n, -1).double(); F = F - F.mean(0); ev, U = torch.linalg.eigh(F @ F.T); ok = ev > ev.max() * 1e-9; ev, U = ev[ok], U[:, ok]
            qs = ((U.T @ F.sum(1)) / ev.sqrt()).float(); Z = (U * ev.sqrt()).float().reshape(n, 4, -1)
        s.M = [(Z[:, 0] + Z[:, 1]) / 2, (Z[:, 2] + Z[:, 3]) / 2]; s.D = [Z[:, 1] - Z[:, 0], Z[:, 3] - Z[:, 2]]; s.gm = [d[tr].mean(0) for d in s.D]
        mm = (s.M[0][tr].mean(0) + s.M[1][tr].mean(0)) / 2; s.C = [m - mm for m in s.M]; s.D = [d - g for d, g in zip(s.D, s.gm)]; s.Z = Z
        if G is not None:
            g = [G[:, v] - G[tr, v].mean(0) for v in (0, 1)]; gt = torch.cat([g[0][tr], g[1][tr]]).double(); yt = torch.cat([s.D[0][tr], s.D[1][tr]]).double()
            B = torch.linalg.lstsq(gt, yt).solution.float(); s.D = [d - q @ B for d, q in zip(s.D, g)]
        s.A = torch.cat([s.C[0][tr], s.C[1][tr]]); s.H, s.hd = s.invs(s.A); s.Kte = [c[te] @ s.A.T for c in s.C]; s.U = [nrm(c[te], dim=1) for c in s.C]
        nt = len(te); s.look = None
        if sex is not None:
            L = nrm(s.C[0][te] + s.C[1][te], dim=1); q = L @ L.T; same = sex[te][:, None] == sex[te][None]; q[~same] = -9; q.fill_diagonal_(-9)
            v, ix = q.topk(min(15, nt - 1), 1); s.look = (ix, (v > -8).float())
        nk, na = min(nk, len(tr) - 2), min(na, len(tr) - 2); s.nk, s.na = nk, na
        _, Sg, V = torch.linalg.svd(s.C[0][tr] - 0, full_matrices=False); _, Sd, Vd = torch.linalg.svd(s.D[0][tr], full_matrices=False)
        sg = lambda W: torch.where((W @ qs if qs is not None else W.sum(1)) < 0, -1., 1.)[:, None] * W
        V, Vd = sg(V[:nk]), sg(Vd[:na]); s.w = [c @ V.T / Sg[:nk] * np.sqrt(len(tr)) for c in s.C]; s.rawk = [c @ V.T for c in s.C]; s.ax = Sd[:na, None] * Vd
    def invs(s, A):
        K = (A.double() @ A.double().T); m = K.diag().mean(); I = torch.eye(len(K), device=K.device, dtype=K.dtype)
        H = torch.stack([torch.linalg.inv(K + l * m * I) for l in LAMS]); return H.float(), H.diagonal(dim1=1, dim2=2).float()
    def ridge(s, Y):           # Y [B, 2ntr, P] -> best al, chosen lam index
        best = None
        for j in range(len(LAMS)):
            al = s.H[j] @ Y; l = ((al / s.hd[j][:, None]) ** 2).flatten(1).mean(1)
            if best is None: best = [l, al, torch.zeros_like(l)]
            else:
                b = l < best[0]; best[0] = torch.where(b, l, best[0]); best[1] = torch.where(b[:, None, None], al, best[1]); best[2] = torch.where(b, torch.full_like(l, j), best[2])
        return best[1], best[2]
    def resid(s, Dtr, Dte):    # lists over visits of [B, ntr, P], [B, nte, P], already centred on the training mean
        al, lam = s.ridge(torch.cat(Dtr, 1)); R = [d - K @ al for d, K in zip(Dte, s.Kte)]
        return [r - (r * u).sum(-1, True) * u for r, u in zip(R, s.U)], lam, al
    def signal(s, fam, W):     # shared function of level -> list over visits of [B, n, P] (not centred)
        if fam == "gain": return [c[None].expand(len(W["w"]), -1, -1) for c in s.C]
        w = W["w"][:, :s.nk, :s.na]
        if fam == "lowrank": return [(x @ w) @ s.ax for x in s.w]
        if fam == "tanh": return [torch.tanh(1.5 * (x @ w) / 6) @ s.ax for x in s.w]
        if fam == "rank1": g = (s.gm[0] + s.gm[1]) / 2; return [(x @ W["w"][:, :s.nk, :1]) * g for x in s.w]
        if fam.startswith("rff"):
            x = s.w if fam == "rffwhite" else s.rawk; t = x[0][s.tr]; ell = torch.pdist(t).median(); f = lambda z: torch.cos(z @ (W["om"][:, :s.nk] / ell) + W["b"][:, None]) * np.sqrt(2 / 500)
            return [(f(z) @ W["rw"][:, :, :s.na]) @ s.ax for z in x]
        raise ValueError(fam)

def splits(n, reps=5, folds=4):
    for rep in range(reps):
        p = np.random.default_rng(100 + rep).permutation(n)
        for f in range(folds): te = np.sort(p[f::folds]); yield rep, f, np.sort(np.setdiff1d(p, te)), te
def make_folds(X4, ref, sex=None, G=None, reps=5):
    X4, ref = X4.to(DEV), ref.to(DEV); sx = None if sex is None else torch.tensor(sex, device=DEV); G = None if G is None else G.to(DEV); t = lambda a: torch.tensor(a, device=DEV)
    return [(rep, Fold(X4, ref, t(tr), t(te), sx, G)) for rep, f, tr, te in splits(len(X4), reps)]
def observed(folds, n):
    P = {k: np.zeros(n) for k in ("raw_all", "raw_look", "raw_top1", "res_all", "res_look", "res_top1")}; nr = 1 + max(r for r, _ in folds); lams = []; r2 = []
    for _, F in folds:
        te = F.te.cpu().numpy(); a = person_auc(F.D[0][F.te], F.D[1][F.te], F.look); R, lam, al = F.resid([d[F.tr][None] for d in F.D], [d[F.te][None] for d in F.D])
        b = person_auc(R[0][0], R[1][0], F.look); lams.append(LAMS[int(lam[0])]); F.R = [r[0] for r in R]
        r2.append(float(1 - sum(((d[F.te] - K @ al[0]) ** 2).sum() for d, K in zip(F.D, F.Kte)) / sum((d[F.te] ** 2).sum() for d in F.D)))
        for k, v in zip(("raw_all", "raw_look", "raw_top1", "res_all", "res_look", "res_top1"), (*a, *b)): P[k][te] += v.cpu().numpy() / nr
    P["_lams"] = lams; P["_level_r2"] = float(np.mean(r2)); return P
def boot(x, seed=0, B=10000):
    x = np.asarray(x); g = np.random.default_rng(seed); m = x[g.integers(0, len(x), (B, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]
def signflip(x, seed=1, B=10000):   # two-sided, +1 correction
    x = np.asarray(x); g = np.random.default_rng(seed); m = np.abs((g.choice([-1., 1.], (B, len(x))) @ x) / len(x)); return float((1 + (m >= abs(x.mean()) - 1e-12).sum()) / (B + 1))

class Null:
    """200 synthetic data sets in which nobody has a personal response."""
    def __init__(s, folds, n, B=200, seed=7):
        s.folds, s.n, s.B = folds, n, B; nr = 1 + max(r for r, _ in folds); s.items = []; g = torch.Generator().manual_seed(seed)
        W = dict(w=torch.randn(B, 40, 20, generator=g), om=torch.randn(B, 40, 500, generator=g), b=torch.rand(B, 500, generator=g) * 2 * np.pi, rw=torch.randn(B, 500, 20, generator=g))
        for rep, F in folds:
            bs = torch.arange(B)[torch.arange(B) % nr == rep]
            if len(bs) == 0: continue
            s.items.append((bs, F, {k: v[bs].to(DEV) for k, v in W.items()}, [(derange(len(F.tr), len(bs), g), derange(len(F.te), len(bs), g)) for _ in range(3)]))
    def parts(s, it, fam):     # noise and unit-scaled centred signal: per visit (tr, te)
        bs, F, W, der = it; nz = [(F.D[v][F.tr][der[v][0]], (F.D[v][F.te])[der[v][1]]) for v in (0, 1)]
        if fam == "personal": e = (F.D[0][F.tr][der[2][0]], F.D[0][F.te][der[2][1]]); return nz, [e, e]
        sig = F.signal(fam, W); sc = (nz[0][0] ** 2).sum(2).mean(1).sqrt() / ((sig[0][:, F.tr] ** 2).sum(2).mean(1).sqrt() + 1e-9)
        out = []
        for x in sig: m = x[:, F.tr].mean(1, True); out.append(((x[:, F.tr] - m) * sc[:, None, None], (x[:, F.te] - m) * sc[:, None, None]))
        return nz, out
    def base(s, it, bfam, ba):
        nz, sg = s.parts(it, bfam); return [(a[0] + ba * b[0], a[1] + ba * b[1]) for a, b in zip(nz, sg)]
    def match(s, fam, target, bfam=None, ba=0.):    # bisection on the raw AUC of the same draws
        Q = []
        for it in s.items:
            nz, sg = s.parts(it, fam)
            if bfam: nz = s.base(it, bfam, ba)
            (N1, N2), (S1, S2) = [x[1] for x in nz], [x[1] for x in sg]; T = lambda x: x.transpose(1, 2)
            Q.append((N1 @ T(N2), S1 @ T(N2) + N1 @ T(S2), S1 @ T(S2), *[((a * b).sum(2)) for a, b in ((N1, N1), (N1, S1), (S1, S1), (N2, N2), (N2, S2), (S2, S2))])); del nz, sg
        def raw(a):
            tot = 0.
            for q in Q:
                n1 = (q[3] + 2 * a * q[4] + a * a * q[5]).clamp_min(1e-12).sqrt(); n2 = (q[6] + 2 * a * q[7] + a * a * q[8]).clamp_min(1e-12).sqrt()
                tot += float(sim_auc((q[0] + a * q[1] + a * a * q[2]) / n1[:, :, None] / n2[:, None, :])[0].sum())
            return tot / (s.B * s.n)
        grid = np.concatenate([[0], np.geomspace(.05, 20, 25)]); r = [raw(a) for a in grid]; j = next((i for i, x in enumerate(r) if x >= target), None)
        if j is None: k = int(np.argmax(r)); return float(grid[k]), r[k], False
        if j == 0: return 0., r[0], True
        lo, hi = grid[j - 1], grid[j]
        for _ in range(12):
            m = (lo + hi) / 2
            if raw(m) < target: lo = m
            else: hi = m
        return float(hi), raw(hi), True
    def run(s, fam, a, bfam=None, ba=0.):
        A, L = np.zeros(s.B), np.zeros(s.B); lams = []; r2 = []
        for it in s.items:
            bs, F, _, _ = it; nz, sg = s.parts(it, fam)
            if bfam: nz = s.base(it, bfam, ba)
            tr = [x[0] + a * y[0] for x, y in zip(nz, sg)]; te = [x[1] + a * y[1] for x, y in zip(nz, sg)]; R, lam, al = F.resid(tr, te); u, l, _ = person_auc(R[0], R[1], F.look)
            r2.append((1 - sum(((d - K @ al) ** 2).sum((1, 2)) for d, K in zip(te, F.Kte)) / sum((d ** 2).sum((1, 2)) for d in te)).mean().item())
            A[bs.numpy()] += u.sum(1).cpu().numpy() / s.n; L[bs.numpy()] += l.sum(1).cpu().numpy() / s.n; lams.append(lam.mean().item()); del nz, sg, tr, te, R, al
        return A, L, float(np.mean(r2))
q975 = lambda x: float(np.quantile(x, .975))

def full(X4, ref, sex=None, G=None, B=200, stress=True, synth=False, tag="", null=True):
    """observed + matched null for one data set"""
    n = len(X4); folds = make_folds(X4, ref, sex, G); O = observed(folds, n); out = {"n": n, "dim": int(X4.shape[-1])}
    for k in ("raw_all", "res_all", "raw_look", "res_look", "raw_top1", "res_top1"): out[k] = boot(O[k])
    out["res_all_signflip_p"] = signflip(O["res_all"] - .5); out["res_look_signflip_p"] = signflip(O["res_look"] - .5) if sex is not None else None
    out["lams"] = O["_lams"]; out["level_r2_heldout"] = O["_level_r2"]; g = torch.Generator().manual_seed(3); sh = np.zeros(200)
    for _, F in folds:
        p = derange(len(F.te), 200, g); sh += person_auc(F.R[0], F.R[1], None, p[:, None, :].expand(-1, len(F.te), -1))[0].sum(1).cpu().numpy() / (n * 5)
    out["shuffled_visit2"] = [float(sh.mean()), float(np.quantile(sh, .025)), float(np.quantile(sh, .975))]
    log(f"{tag:34s} n{n} D{X4.shape[-1]} | RAW {out['raw_all'][0]:.3f} | RESID all {out['res_all'][0]:.3f} [{out['res_all'][1]:.3f},{out['res_all'][2]:.3f}] look {out['res_look'][0]:.3f} [{out['res_look'][1]:.3f},{out['res_look'][2]:.3f}] top1 {100*out['res_top1'][0]:.1f}% | shuffled {out['shuffled_visit2'][0]:.3f} | level R2 {O['_level_r2']:.3f}")
    if null:
        N = Null(folds, n, B); tgt = out["raw_all"][0]; out["null"] = {}
        for fam in FAMS + (("rffwhite", "rffraw") if stress else ()):
            a, r, ok = N.match(fam, tgt); A, L, r2 = N.run(fam, a)
            out["null"][fam] = dict(amp=a, raw=r, reached=ok, all_mean=float(A.mean()), all_q975=q975(A), look_mean=float(L.mean()), look_q975=q975(L), p_all=float((1 + (A >= out["res_all"][0]).sum()) / (B + 1)), p_look=float((1 + (L >= out["res_look"][0]).sum()) / (B + 1)), level_r2=r2)
            z = out["null"][fam]; log(f"    null {fam:9s} amp {a:6.3f} raw {r:.3f}{'' if ok else ' (NOT REACHED)'} -> resid all mean {z['all_mean']:.3f} q97.5 {z['all_q975']:.3f} p {z['p_all']:.4f} | look mean {z['look_mean']:.3f} q97.5 {z['look_q975']:.3f} p {z['p_look']:.4f} | level R2 {r2:.3f}")
        out["thr_all"] = max(out["null"][f]["all_q975"] for f in FAMS); out["thr_look"] = max(out["null"][f]["look_q975"] for f in FAMS); out["worst_all"] = max(FAMS, key=lambda f: out["null"][f]["all_q975"])
        out["beats_null_all"] = out["res_all"][0] > out["thr_all"]; out["beats_null_look"] = bool(out["res_look"][0] > out["thr_look"])
        log(f"    worst-family threshold all {out['thr_all']:.3f} ({out['worst_all']}) look {out['thr_look']:.3f} -> beats all {out['beats_null_all']} look {out['beats_null_look']}")
        if synth:
            a, r, ok = N.match("personal", tgt); A, L, r2 = N.run("personal", a); w = out["worst_all"]
            out["synth_personal_only"] = dict(amp=a, raw=r, all_mean=float(A.mean()), look_mean=float(L.mean()), power_all=float((A > out["thr_all"]).mean()), power_both=float(((A > out["thr_all"]) & (L > out["thr_look"])).mean()), level_r2=r2)
            a1, r1, _ = N.match(w, .5 + (tgt - .5) / 2); a, r, ok = N.match("personal", tgt, w, a1); A, L, r2 = N.run("personal", a, w, a1)
            out["synth_half_half"] = dict(family=w, fam_amp=a1, amp=a, raw=r, all_mean=float(A.mean()), look_mean=float(L.mean()), power_all=float((A > out["thr_all"]).mean()), power_both=float(((A > out["thr_all"]) & (L > out["thr_look"])).mean()), level_r2=r2)
            log("    synthetic personal only", {k: round(v, 3) for k, v in out["synth_personal_only"].items()}); log("    synthetic half/half", {k: (round(v, 3) if not isinstance(v, str) else v) for k, v in out["synth_half_half"].items()})
        del N
    out["_per"] = {k: v.round(5).tolist() for k, v in O.items() if not k.startswith("_")}; torch.cuda.empty_cache(); return out, folds, O
