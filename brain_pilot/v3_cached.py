"""Wave 1 of the second review's plan: deeper analysis of the fingerprints already stored on the volume. No model is run.

  * verification metrics (equal error rate, ROC-AUC, true-accept rate at 1% false accepts) and rank-1 / rank-5
  * exact full-space within-class whitening (no PCA bottleneck), several shrinkages, next to the PCA version and
    to hard projection of 20 directions (same-day = NAP, within-recording, cross-visit, top-variance, random)
  * overlap between those 20-dimensional subspaces, and how much later-visit change each one captures
  * score fusion of the Universal Brain Model with phase coupling (and band power)
  * Dortmund: sex-balanced and same-sex galleries; loud people removed; gallery size matched at 44; forensics
  * SWU: five-way state decoding with tuned regularisation

  MODAL_PROFILE=nishxnt-97 modal run --detach v3_cached.py
"""
import json
import time

import modal

app = modal.App("eeg-identity-v3-cached")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("universal-brain", "braindecode[hub]", "huggingface_hub", "mne", "scipy", "boto3").env({"HF_HOME": "/tmp/hf"}))
RECS = {"dortmund": ["1pre", "1post", "2pre", "2post"], "swu": ["1", "2", "3"]}
EYES = ["EC", "EO"]
hh = [(a, b) for a in (0, 1) for b in (0, 1)]
CFG = {"dortmund": {"rungs": {"within_recording": [((r, 0), (r, 1)) for r in range(4)],
                              "same_day": [((a, h), (b, h2)) for a, b in ((0, 1), (2, 3)) for h, h2 in hh],
                              "cross_visit": [((a, h), (b, h2)) for a, b in ((0, 2), (1, 3)) for h, h2 in hh],
                              "cross_visit_cross_state": [((a, h), (b, h2)) for a, b in ((0, 3), (1, 2)) for h, h2 in hh]}},
       "swu": {"rungs": {"within_recording": [((r, 0), (r, 1)) for r in range(3)],
                         "same_day": [((0, h), (1, h2)) for h, h2 in hh],
                         "cross_visit": [((a, h), (2, h2)) for a in (0, 1) for h, h2 in hh]}}}
TRAIN = {"within": lambda h: [(0, 0), (0, 1)], "same_day": lambda h: [(0, h), (1, h)], "cross_visit": lambda h: [(0, h), (2, h)]}
CL = ["band_power_car", "connectivity_car", "coh_complex_car"]
FULL = (CL + [f"{m}_{r}" for m in ("ubm_tiny_pretrained", "ubm_small_pretrained", "ubm_base_pretrained", "labram_pretrained", "cbramod_pretrained", "reve_pretrained_offfilt") for r in ("perchannel", "mean")]
        + ["reve_pretrained_perchannel", "ubm_base_random_perchannel", "ubm_base_random_mean"])
LITE = CL + ["ubm_base_pretrained_perchannel", "ubm_base_pretrained_mean", "labram_pretrained_perchannel", "cbramod_pretrained_perchannel", "reve_pretrained_offfilt_perchannel"]
FUSE = ["ubm_base_pretrained_perchannel", "coh_complex_car", "band_power_car"]
FVARS = ["plain", "drift_m20", "pca_m20", "same_day|amb_r0.1"]
SEXN = ["ubm_base_pretrained_perchannel", "reve_pretrained_offfilt_perchannel", "connectivity_car", "coh_complex_car", "band_power_car", "labram_pretrained_perchannel", "cbramod_pretrained_perchannel"]
LAMS = [0.01, 0.05, 0.1, 0.25]
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=5400, gpu="L40S", memory=32768)
def cached(job: str):
    import csv, glob, io, os, traceback, urllib.request
    import numpy as np, torch
    ds, subset = job.split("|")
    out = {"job": job, "status": "running"}; per = {}
    try:
        dev = "cuda"; vol.reload()
        RUNGS = CFG[ds]["rungs"]; R = len(RECS[ds]); UNITS = [(r, h) for r in range(R) for h in (0, 1)]
        want = FULL if subset == "all" else (None if subset in ("abl", "hp05") else LITE)
        F, subs, amp = {e: {} for e in EYES}, None, None
        files = sorted(glob.glob(f"/data/v2/feats/{ds}/*.pt")) + (["/data/v2/feats_revefilt/dortmund/reve_offfilt.pt"] if ds == "dortmund" else [])
        if subset in ("abl", "hp05"):
            files = sorted(glob.glob(f"/data/v3/feats_{subset}/{ds}/*.pt"))
        for f in files:
            d = torch.load(f); assert subs is None or subs == d["subs"], f; subs = d["subs"]
            amp = d["amp"] if "amp" in d and amp is None else amp
            for e in EYES:
                F[e].update({k: v for k, v in d["F"].get(e, {}).items() if want is None or k in want})
            del d
        want = sorted(F["EC"]) if want is None else want
        names = [n for n in want if n in F["EC"]]; out["missing"] = [n for n in want if n not in F["EC"]]
        loud = (amp.flatten(1).max(1).values > 100).numpy()
        keep_p = np.where(~loud)[0] if subset == "clean" else np.arange(len(subs))
        subs_k = [subs[i] for i in keep_p]; n = len(keep_p); reps, folds = 5, 4
        ntr = n - (n + folds - 1) // folds; K = min(100, ntr - 2); M = 20
        sexf = None
        if ds == "dortmund":
            t = urllib.request.urlopen("https://s3.amazonaws.com/openneuro.org/ds005385/participants.tsv", timeout=60).read().decode("utf-8", "replace")
            rows = {r["participant_id"]: r for r in csv.DictReader(io.StringIO(t), delimiter="\t")}
            sexf = np.array([rows[s]["sex"].strip().upper().startswith("F") for s in subs_k])
            out["sex_f"] = dict(zip(subs_k, sexf.astype(int).tolist()))
        log(job, n, "people; names", len(names), "missing", out["missing"], "K", K, "female", None if sexf is None else int(sexf.sum()))
        nrm = torch.nn.functional.normalize

        def top(Dm, m):
            ev, evec = torch.linalg.eigh((Dm @ Dm.T).double())
            return ((Dm.double().T @ evec[:, -m:]) / ev[-m:].clamp_min(1e-12).sqrt()).float()

        def metrics(g, i):
            g, i = g.flatten(), i.flatten()
            s = torch.cat([g, i]); lab = torch.cat([torch.ones_like(g), torch.zeros_like(i)])
            o = torch.argsort(s, descending=True); lb = lab[o]
            tpr = torch.cat([lb.new_zeros(1), lb.cumsum(0) / len(g)]); fpr = torch.cat([lb.new_zeros(1), (1 - lb).cumsum(0) / len(i)])
            j = ((1 - tpr) - fpr).abs().argmin(); thr = s[o][(j - 1).clamp_min(0)]
            ok = fpr <= 0.01
            return float(((1 - tpr[j]) + fpr[j]) / 2), float(torch.trapz(tpr, fpr)), float(tpr[ok].max()), thr

        def ambient(Dd):   # thin SVD of scaled within-person differences: S_W = U diag(lam) U^T
            Ds = Dd.double() / (2 * np.sqrt(len(Dd)))
            ev, Q = torch.linalg.eigh(Ds @ Ds.T); ok = ev > ev.max() * 1e-10
            ev, Q = ev[ok], Q[:, ok]
            return (Ds.T @ Q / ev.sqrt()).float(), ev

        def amb_T(U, ev, lam, scale, D):
            s0 = ev.sum() / (D if scale == "d" else len(ev))
            coef = (1 - torch.sqrt(lam * s0 / ((1 - lam) * ev + lam * s0))).float()
            return lambda Z: Z - ((Z @ U) * coef) @ U.T

        res, geo, fus = {}, {}, {}
        SEX = {}
        for eye in EYES:
            res[eye], geo[eye] = {}, {}
            for name in names:
                T_ = F[eye][name][torch.tensor(keep_p)].to(dev); Xu = {u: T_[:, u[0], u[1]] for u in UNITS}
                A, Mx, cnt = {}, {}, np.zeros(n); G = {}

                def score_sims(var, sims, te_np, store=None):
                    for r, sim in sims.items():
                        dg = sim.diagonal(dim1=1, dim2=2); P = sim.shape[0]; nt = sim.shape[1]
                        rk = (sim > dg[:, :, None]).sum(2); ck = (sim > dg[:, None, :]).sum(1)
                        eye_ = torch.eye(nt, device=dev, dtype=torch.bool)
                        e_, a_, t_, thr = metrics(dg.flatten(), sim[:, ~eye_])
                        a = (store if store is not None else A).setdefault((var, r), np.zeros((5, n)))
                        w = 1.0 / (2 * P)
                        a[0][te_np] += ((rk == 0).float() + (ck == 0).float()).sum(0).cpu().numpy() * w
                        a[1][te_np] += ((rk < 5).float() + (ck < 5).float()).sum(0).cpu().numpy() * w
                        a[2][te_np] += (dg < thr).float().mean(0).cpu().numpy()
                        a[3][te_np] += dg.mean(0).cpu().numpy()
                        a[4][te_np] += (sim - 10 * eye_.float()).max(2).values.mean(0).cpu().numpy()
                        Mx.setdefault((var, r) if store is None else ("F", var, r), []).append((e_, a_, t_))

                def sims_of(Tf, Z):
                    Zn = {u: nrm(Tf(Z[u]).float(), dim=1) for u in UNITS}
                    return {r: torch.stack([Zn[a] for a, _ in pairs]) @ torch.stack([Zn[b] for _, b in pairs]).transpose(1, 2) for r, pairs in RUNGS.items()}

                for rep in range(reps):
                    perm = np.random.default_rng(100 + rep).permutation(n)
                    for f_ in range(folds):
                        te_np = np.sort(perm[f_::folds]); tr_np = np.sort(np.setdiff1d(perm, te_np))
                        if subset == "g44":
                            te_np = np.sort(np.random.default_rng(1000 * rep + f_).choice(te_np, 44, replace=False))
                        te = torch.tensor(te_np, device=dev); tr = torch.tensor(tr_np, device=dev)
                        for h in (0, 1):
                            cnt[te_np] += 1
                            Xtr = torch.cat([Xu[u][tr] for u in TRAIN["within"](h)])
                            keep = Xtr.std(0) > 1e-6; mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
                            zf = lambda X: (X[:, keep] - mu) / sd  # noqa: E731
                            Zte = {u: zf(Xu[u][te]) for u in UNITS}; Ztr = {u: zf(Xu[u][tr]) for u in UNITS}; D = int(keep.sum())
                            TF = {"plain": lambda Z: Z}
                            # hard projections of 20 directions
                            src = {"drift": Ztr[(1, h)] - Ztr[(0, h)], "within": Ztr[(0, 1)] - Ztr[(0, 0)], "xdrift": Ztr[(2, h)] - Ztr[(0, h)],
                                   "pca": (Ztr[(0, 0)] + Ztr[(0, 1)]) / 2 - ((Ztr[(0, 0)] + Ztr[(0, 1)]) / 2).mean(0)}
                            V = {s: top(Dm, M) for s, Dm in src.items()}
                            g = torch.Generator(device="cpu").manual_seed(1000 * rep + 10 * f_ + h)
                            V["rand"] = torch.linalg.qr(torch.randn(D, M, generator=g))[0].to(dev)
                            for s, Vs in V.items():
                                TF[f"{s}_m{M}"] = (lambda Vs: (lambda Z: Z - (Z @ Vs) @ Vs.T))(Vs)
                            if subset == "all":    # geometry of the subspaces
                                dx = Zte[(2, h)] - Zte[(0, h)]; dsd = Zte[(1, h)] - Zte[(0, h)]
                                for s, Vs in V.items():
                                    G.setdefault(f"xv_energy|{s}", []).append(float(((dx @ Vs) ** 2).sum() / (dx ** 2).sum()))
                                    G.setdefault(f"sameday_energy|{s}", []).append(float(((dsd @ Vs) ** 2).sum() / (dsd ** 2).sum()))
                                    for s2, V2 in V.items():
                                        if s < s2:
                                            sv = torch.linalg.svdvals(Vs.T @ V2)
                                            G.setdefault(f"overlap|{s}|{s2}", []).append(float((sv ** 2).mean())); G.setdefault(f"meancos|{s}|{s2}", []).append(float(sv.mean()))
                            # fitted matchers: PCA + whitening (as in version 2) and exact full-space whitening
                            for cond in ("within", "same_day", "cross_visit"):
                                tu = TRAIN[cond](h)
                                Zc = torch.cat([Ztr[u] for u in tu]); pm = Zc.mean(0); Xc = Zc - pm
                                ev, evec = torch.linalg.eigh((Xc @ Xc.T).double())
                                Vp = (Xc.T.double() @ evec[:, -K:]) / ev[-K:].clamp_min(1e-12).sqrt(); Pp = Xc.double() @ Vp
                                Dd = Pp[:len(tr)] - Pp[len(tr):]; W = (Dd.T @ Dd) / 2 / len(Pp)
                                W = 0.9 * W + 0.1 * W.trace() / K * torch.eye(K, dtype=torch.double, device=dev)
                                L = torch.linalg.inv(torch.linalg.cholesky(W)).T
                                TF[f"{cond}|wccn"] = (lambda pm, Vp, L: (lambda Z: ((Z - pm).double() @ Vp @ L).float()))(pm, Vp, L)
                                if subset not in ("all", "abl", "hp05") and cond != "same_day":
                                    continue
                                U, lam_ = ambient(Ztr[tu[0]] - Ztr[tu[1]])
                                if subset != "all":
                                    TF[f"{cond}|amb_r0.1"] = amb_T(U, lam_, 0.1, "r", D); continue
                                for sc in ("r", "d"):
                                    for lm in LAMS:
                                        TF[f"{cond}|amb_{sc}{lm}"] = amb_T(U, lam_, lm, sc, D)
                                tr1, tr2 = lam_.sum(), (lam_ ** 2).sum(); m_ = float(len(tr))
                                rho = float((((1 - 2 / D) * tr2 + tr1 ** 2) / ((m_ + 1 - 2 / D) * (tr2 - tr1 ** 2 / D))).clamp(0, 1))
                                TF[f"{cond}|amb_oas"] = amb_T(U, lam_, max(rho, 1e-4), "d", D); G.setdefault(f"oas_rho|{cond}", []).append(rho)
                                # shrinkage chosen on held-out training people, using only the kind of pair this matcher is allowed to see
                                ip = np.random.default_rng(5000 + 100 * rep + 10 * f_ + h).permutation(len(tr)); cut = 2 * len(tr) // 3
                                it, iv = torch.tensor(ip[:cut], device=dev), torch.tensor(ip[cut:], device=dev)
                                Ui, li = ambient(Ztr[tu[0]][it] - Ztr[tu[1]][it]); best = (-1, "r", 0.1)
                                for sc, lm in [("r", 0.1)] + [(sc, lm) for sc in ("r", "d") for lm in LAMS if (sc, lm) != ("r", 0.1)]:
                                    Ti = amb_T(Ui, li, lm, sc, D); a_, b_ = nrm(Ti(Ztr[tu[0]][iv]), dim=1), nrm(Ti(Ztr[tu[1]][iv]), dim=1)
                                    sm = a_ @ b_.T; dgi = sm.diag()
                                    v_ = float((((sm > dgi[:, None]).sum(1) == 0).float().mean() + ((sm > dgi[None, :]).sum(0) == 0).float().mean()) / 2)
                                    if v_ > best[0] + 1e-9:
                                        best = (v_, sc, lm)
                                TF[f"{cond}|amb_cv"] = amb_T(U, lam_, best[2], best[1], D); G.setdefault(f"cv_choice|{cond}|{best[1]}{best[2]}", []).append(1.0)
                            for var, Tf in TF.items():
                                sims = sims_of(Tf, Zte); score_sims(var, sims, te_np)
                                if subset == "all" and name in FUSE and var in FVARS:
                                    st = sims_of(Tf, Ztr); z = {}
                                    for r in RUNGS:
                                        z[r] = (sims[r] - st[r].mean()) / st[r].std()
                                    z["_tr"] = (st["cross_visit"] - st["cross_visit"].mean()) / st["cross_visit"].std()
                                    fus[(eye, name, var, rep, f_, h)] = (z, te_np)
                                if sexf is not None and subset in ("all", "clean") and name in SEXN and var in ("plain", "drift_m20"):
                                    sim = sims["cross_visit"]; sx = torch.tensor(sexf[te_np], device=dev); S = SEX.setdefault((eye, name, var), {"bal": np.zeros((2, n)), "same": np.zeros((2, n)), "eer": {}})
                                    dg = sim.diagonal(dim1=1, dim2=2); nt = sim.shape[1]; offm = ~torch.eye(nt, device=dev, dtype=torch.bool)
                                    for lab, mk in (("F", sx), ("M", ~sx)):
                                        S["eer"].setdefault(f"{lab}|all_impostors", []).append(metrics(dg[:, mk].flatten(), sim[:, mk][:, offm[mk]])[0])
                                        sub_ = sim[:, mk][:, :, mk]; S["eer"].setdefault(f"{lab}|same_sex_impostors", []).append(metrics(dg[:, mk].flatten(), sub_[:, ~torch.eye(int(mk.sum()), device=dev, dtype=torch.bool)])[0])
                                    fi, mi = np.where(sexf[te_np])[0], np.where(~sexf[te_np])[0]; k = min(len(fi), len(mi)); rg = np.random.default_rng(31 * rep + 7 * f_ + h)
                                    for _ in range(20):
                                        cf, cm = rg.choice(fi, k, replace=False), rg.choice(mi, k, replace=False)
                                        for key, groups in (("bal", [np.concatenate([cf, cm])]), ("same", [cf, cm])):
                                            for idx in groups:
                                                ix = torch.tensor(idx, device=dev); sb = sim[:, ix][:, :, ix]; d2 = sb.diagonal(dim1=1, dim2=2)
                                                c = (((sb > d2[:, :, None]).sum(2) == 0).float() + ((sb > d2[:, None, :]).sum(1) == 0).float()).mean(0) / 2
                                                S[key][0][te_np[idx]] += c.cpu().numpy(); S[key][1][te_np[idx]] += 1
                res[eye][name] = {}
                for (var, r), a in A.items():
                    a = a / np.maximum(cnt, 1); m_ = np.array(Mx[(var, r)]).mean(0); ok = cnt > 0
                    res[eye][name].setdefault(var, {})[r] = {"r1": float(a[0][ok].mean()), "r5": float(a[1][ok].mean()), "eer": float(m_[0]), "auc": float(m_[1]), "tar": float(m_[2])}
                    if r == "cross_visit":
                        per[f"{eye}|{name}|{var}|{r}"] = {"r1": np.round(a[0], 4).tolist(), "r5": np.round(a[1], 4).tolist(), "frr": np.round(a[2], 4).tolist(),
                                                           "gen": np.round(a[3], 4).tolist(), "imp": np.round(a[4], 4).tolist()}
                geo[eye][name] = {k_: (float(np.sum(v)) if k_.startswith("cv_choice") else float(np.mean(v))) for k_, v in G.items()}
                x = res[eye][name]; c = lambda v, q="r1": f"{x[v]['cross_visit'][q] * 100:5.1f}" if v in x else "  -  "  # noqa: E731
                log(f"[{job} {eye}] {name:36s} plain {c('plain')} eer {c('plain', 'eer')} | pcaW sd {c('same_day|wccn')} xv {c('cross_visit|wccn')} | amb_r0.1 wi {c('within|amb_r0.1')} sd {c('same_day|amb_r0.1')} xv {c('cross_visit|amb_r0.1')}"
                    f" | drift20 {c('drift_m20')} eer {c('drift_m20', 'eer')} pca20 {c('pca_m20')} xdrift20 {c('xdrift_m20')}")
                del T_, Xu; torch.cuda.empty_cache()
        # fusion of standardised similarity matrices
        if subset == "all":
            for eye in EYES:
                A, Mx, cnt = {}, {}, np.zeros(n); wsel = {}

                def score_f(var, sims, te_np):
                    for r, sim in sims.items():
                        dg = sim.diagonal(dim1=1, dim2=2); P = sim.shape[0]; nt = sim.shape[1]; eye_ = torch.eye(nt, device=dev, dtype=torch.bool)
                        rk = (sim > dg[:, :, None]).sum(2); ck = (sim > dg[:, None, :]).sum(1)
                        e_, a_, t_, thr = metrics(dg.flatten(), sim[:, ~eye_]); a = A.setdefault((var, r), np.zeros((3, n))); w = 1.0 / (2 * P)
                        a[0][te_np] += ((rk == 0).float() + (ck == 0).float()).sum(0).cpu().numpy() * w
                        a[1][te_np] += ((rk < 5).float() + (ck < 5).float()).sum(0).cpu().numpy() * w
                        a[2][te_np] += (dg < thr).float().mean(0).cpu().numpy(); Mx.setdefault((var, r), []).append((e_, a_, t_))
                for var in FVARS:
                    for rep in range(reps):
                        for f_ in range(folds):
                            for h in (0, 1):
                                zs = [fus[(eye, nm, var, rep, f_, h)] for nm in FUSE]; te_np = zs[0][1]; zA, zB, zC = (z[0] for z in zs)
                                if var == FVARS[0]:
                                    cnt[te_np] += 1
                                rs = list(RUNGS)
                                score_f(f"fuse2|{var}", {r: 0.5 * zA[r] + 0.5 * zB[r] for r in rs}, te_np)
                                score_f(f"fuse3|{var}", {r: (zA[r] + zB[r] + zC[r]) / 3 for r in rs}, te_np)
                                score_f(f"ubm_alone|{var}", {r: zA[r] for r in rs}, te_np); score_f(f"coh_alone|{var}", {r: zB[r] for r in rs}, te_np)
                                best = (-1, 0.5)
                                for w_ in (0.5, 0.0, 0.25, 0.75, 1.0):   # weight picked on TRAINING people's cross-visit pairs (needs later-visit training data)
                                    sm = w_ * zA["_tr"] + (1 - w_) * zB["_tr"]; dg = sm.diagonal(dim1=1, dim2=2)
                                    v_ = float(((sm > dg[:, :, None]).sum(2) == 0).float().mean())
                                    if v_ > best[0] + 1e-9:
                                        best = (v_, w_)
                                wsel.setdefault(var, []).append(best[1])
                                score_f(f"fuse2w|{var}", {r: best[1] * zA[r] + (1 - best[1]) * zB[r] for r in rs}, te_np)
                res[eye]["fusion"] = {}
                for (var, r), a in A.items():
                    a = a / np.maximum(cnt, 1); m_ = np.array(Mx[(var, r)]).mean(0)
                    res[eye]["fusion"].setdefault(var, {})[r] = {"r1": float(a[0].mean()), "r5": float(a[1].mean()), "eer": float(m_[0]), "auc": float(m_[1]), "tar": float(m_[2])}
                    if r == "cross_visit":
                        per[f"{eye}|fusion|{var}|{r}"] = {"r1": np.round(a[0], 4).tolist(), "r5": np.round(a[1], 4).tolist(), "frr": np.round(a[2], 4).tolist()}
                geo[eye]["fusion_weight_mean"] = {v: float(np.mean(w)) for v, w in wsel.items()}
                x = res[eye]["fusion"]
                for var in FVARS:
                    log(f"[{job} {eye}] fusion {var:20s} " + " ".join(f"{k_}: r1 {x[f'{k_}|{var}']['cross_visit']['r1'] * 100:5.1f} eer {x[f'{k_}|{var}']['cross_visit']['eer'] * 100:5.1f}" for k_ in ("ubm_alone", "coh_alone", "fuse2", "fuse2w", "fuse3")))
        sexout = {}
        for (eye, name, var), S in SEX.items():
            sexout[f"{eye}|{name}|{var}"] = {"balanced": np.round(S["bal"][0] / np.maximum(S["bal"][1], 1), 4).tolist(), "same_sex": np.round(S["same"][0] / np.maximum(S["same"][1], 1), 4).tolist(),
                                             "eer": {k_: float(np.mean(v)) for k_, v in S["eer"].items()}}
        out.update(results=res, geometry=geo, sex=sexout, n=n, subs=subs_k, components=K, gallery=44 if subset == "g44" else n // folds, status="ok")
        # forensics: people who match perfectly on the same day and never across visits
        if ds == "dortmund" and subset == "all":
            sc = (np.array(per["EC|ubm_base_pretrained_perchannel|drift_m20|cross_visit"]["r1"]) + np.array(per["EO|ubm_base_pretrained_perchannel|drift_m20|cross_visit"]["r1"])) / 2
            order = np.argsort(sc); who = list(dict.fromkeys([subs_k.index("sub-005"), subs_k.index("sub-516")] + order[:5].tolist() + order[-5:].tolist()))
            fo = {}
            for eye in EYES:
                for name in ("ubm_base_pretrained_perchannel", "coh_complex_car"):
                    T_ = F[eye][name].to(dev); v1 = T_[:, 0].mean(1); mu, sd = v1.mean(0), v1.std(0) + 1e-6
                    z = lambda X: nrm((X - mu) / sd, dim=1)  # noqa: E731
                    for (qa, ga, lab) in ((2, 0, "visit2_before_tasks -> visit1_before_tasks"), (3, 1, "visit2_after_tasks -> visit1_after_tasks"), (2, 3, "visit2 before -> visit2 after (same day)")):
                        sim = z(T_[:, qa].mean(1)) @ z(T_[:, ga].mean(1)).T; dg = sim.diag()
                        for p in who:
                            tk = sim[p].topk(3)
                            fo.setdefault(subs_k[p], {})[f"{eye}|{name}|{lab}"] = {"own_similarity": round(float(dg[p]), 3), "own_rank": int((sim[p] > dg[p]).sum()) + 1,
                                                                                   "top3": [(subs_k[int(i)], round(float(v), 3)) for v, i in zip(tk.values, tk.indices)],
                                                                                   "cohort_median_own_similarity": round(float(dg.median()), 3)}
            CHN = None
            for p in who:
                zf_ = np.load(f"/data/v2/dortmund/{subs_k[p]}.npz"); CHN = [str(c) for c in zf_["ch_names"]]; post = [CHN.index(c) for c in ("O1", "O2", "Oz", "POz")]
                sig = {"score_ubm_drift20": round(float(sc[p]), 3)}; cm = {}
                for rec in RECS[ds]:
                    for eye in EYES:
                        w = zf_[f"uv__{rec}__{eye}"].astype(np.float32); rms = np.sqrt((w ** 2).mean((0, 2)))
                        sp = (np.abs(np.fft.rfft(w[:, post] * np.hanning(1600), axis=-1)) ** 2).mean((0, 1)); fr = np.fft.rfftfreq(1600, 1 / 200)
                        al = (fr >= 7) & (fr <= 13); bb = (fr >= 1) & (fr <= 45)
                        cc = np.corrcoef(w.transpose(1, 0, 2).reshape(len(CHN), -1)); cm[f"{rec}{eye}"] = cc[np.triu_indices(len(CHN), 1)]
                        sig[f"{rec}|{eye}"] = {"rms_uv_min_med_max": [round(float(v), 1) for v in (rms.min(), np.median(rms), rms.max())], "flat_lt_0.5uv": int((rms < 0.5).sum()), "loud_gt_200uv": int((rms > 200).sum()),
                                               "loudest_channel": CHN[int(rms.argmax())], "alpha_peak_hz": round(float(fr[al][sp[al].argmax()]), 2), "alpha_share_of_1_45hz": round(float(sp[al].sum() / sp[bb].sum()), 3), "windows": int(w.shape[0])}
                for eye in EYES:
                    sig[f"channel_correlation_pattern|{eye}"] = {"visit1_vs_visit2": round(float(np.corrcoef(cm[f"1pre{eye}"], cm[f"2pre{eye}"])[0, 1]), 3), "same_day_visit1": round(float(np.corrcoef(cm[f"1pre{eye}"], cm[f"1post{eye}"])[0, 1]), 3),
                                                                 "same_day_visit2": round(float(np.corrcoef(cm[f"2pre{eye}"], cm[f"2post{eye}"])[0, 1]), 3)}
                fo[subs_k[p]]["signal"] = sig
            out["forensics"] = fo; out["forensic_people"] = [subs_k[p] for p in who]
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", job, out["traceback"])
    finally:
        os.makedirs("/data/v3/results", exist_ok=True)
        with open(f"/data/v3/results/cached_{ds}_{subset}.json", "w") as f:
            json.dump({"out": out, "perperson": per}, f, default=str)
        vol.commit()
    out["perperson"] = per; out["seconds"] = round(time.time() - _T0)
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=3600, gpu="L40S", memory=32768)
def tasks_tuned(_: int = 0):
    """SWU five-way state decoding (rest closed / open, memory, music, arithmetic) with the ridge strength chosen inside the training people."""
    import glob, os, traceback
    import numpy as np, torch
    out = {"status": "running"}
    try:
        dev = "cuda"; vol.reload(); TASKS = ["MEM", "MUS", "MATH"]; C5 = ["EC", "EO"] + TASKS; GRID = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]
        F, subs = {}, None
        for f in sorted(glob.glob("/data/v2/feats_tasks/swu/*.pt")):
            d = torch.load(f); subs = d["subs"]; rest = torch.load(f"/data/v2/feats/swu/{os.path.basename(f)}"); assert rest["subs"] == subs
            for name in d["F"]["MEM"]:
                if "random" in name and "ubm_base" not in name:
                    continue
                F[name] = {**{t: d["F"][t][name] for t in TASKS}, "EC": rest["F"]["EC"][name], "EO": rest["F"]["EO"][name]}
        n = len(subs); reps, folds = 5, 4; UN = [(c, s, h) for c in C5 for s in (0, 1, 2) for h in (0, 1)]
        dec, per, lamc = {}, {}, {}
        for name in sorted(F):
            Xu = {u: F[name][u[0]][:, u[1], u[2]].to(dev) for u in UN}; dacc = {}; pp = {}; ch = []
            for rep in range(reps):
                perm = np.random.default_rng(100 + rep).permutation(n)
                for f_ in range(folds):
                    te_np = np.sort(perm[f_::folds]); tr_np = np.sort(np.setdiff1d(perm, te_np)); te = torch.tensor(te_np, device=dev); tr = torch.tensor(tr_np, device=dev)
                    Xref = torch.cat([Xu[(c, 0, 0)][tr] for c in C5]); keep = Xref.std(0) > 1e-6; mu, sd = Xref[:, keep].mean(0), Xref[:, keep].std(0)
                    Z = {u: ((Xu[u][:, keep] - mu) / sd).double() for u in UN}
                    Dm = (Z[("EC", 1, 0)][tr] + Z[("EC", 1, 1)][tr] - Z[("EC", 0, 0)][tr] - Z[("EC", 0, 1)][tr]) / 2
                    ev, evec = torch.linalg.eigh(Dm @ Dm.T); Vd = {m: (Dm.T @ evec[:, -m:]) / ev[-m:].clamp_min(1e-12).sqrt() for m in (5, 20)}
                    treat = {"raw": lambda u, idx: Z[u][idx], "drift5": lambda u, idx: Z[u][idx] - (Z[u][idx] @ Vd[5]) @ Vd[5].T, "drift20": lambda u, idx: Z[u][idx] - (Z[u][idx] @ Vd[20]) @ Vd[20].T}
                    half = len(tr) // 2; ia, ib = tr[:half], tr[half:]

                    def fit(g, idx, lam):
                        X = torch.cat([g((c, 0, h), idx) for c in C5 for h in (0, 1)])
                        Y = torch.cat([torch.nn.functional.one_hot(torch.full((len(idx),), ci), 5) for ci in range(5) for h in (0, 1)]).double().to(dev) * 2 - 1
                        Kt = X @ X.T
                        return X, torch.linalg.solve(Kt + lam * Kt.diag().mean() * torch.eye(len(Kt), dtype=torch.double, device=dev), Y)

                    def acc_on(g, X, al, idx, sess):
                        return torch.stack([((g((c, sess, h), idx) @ X.T @ al).argmax(1) == ci).float() for ci, c in enumerate(C5) for h in (0, 1)]).mean(0)
                    for tn, g in treat.items():
                        sc = []
                        for lam in GRID:    # two-fold selection inside the training people, same session
                            s_ = 0.0
                            for a_, b_ in ((ia, ib), (ib, ia)):
                                X, al = fit(g, a_, lam); s_ += float(acc_on(g, X, al, b_, 0).mean())
                            sc.append(s_)
                        lam = GRID[int(np.argmax(sc))]; ch.append(lam) if tn == "raw" else None
                        X, al = fit(g, tr, lam)
                        for sess, lab in ((0, "same_session"), (1, "same_day_later"), (2, "one_month_later")):
                            a = acc_on(g, X, al, te, sess); dacc.setdefault(f"{tn}|{lab}", []).append(float(a.mean()))
                            v = pp.setdefault(f"{tn}|{lab}", np.zeros(n)); v[te_np] += a.cpu().numpy() / reps
                        if tn == "raw":
                            X, al = fit(g, tr, 1.0)
                            for sess, lab in ((0, "same_session"), (2, "one_month_later")):
                                dacc.setdefault(f"raw_fixed_lam1|{lab}", []).append(float(acc_on(g, X, al, te, sess).mean()))
            dec[name] = {k: float(np.mean(v)) for k, v in dacc.items()}; lamc[name] = {str(l): ch.count(l) for l in GRID}
            for k, v in pp.items():
                per[f"{name}|{k}"] = np.round(v, 4).tolist()
            x = dec[name]
            log(f"{name:34s} tuned raw {x['raw|same_session'] * 100:5.1f}/{x['raw|same_day_later'] * 100:5.1f}/{x['raw|one_month_later'] * 100:5.1f} | fixed lam=1 {x['raw_fixed_lam1|same_session'] * 100:5.1f}/{x['raw_fixed_lam1|one_month_later'] * 100:5.1f}"
                f" | drift5 {x['drift5|one_month_later'] * 100:5.1f} drift20 {x['drift20|one_month_later'] * 100:5.1f} | lam {lamc[name]}")
            del Xu; torch.cuda.empty_cache()
        out.update(decoding=dec, chosen_lambda=lamc, perperson=per, n=n, status="ok")
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/v3/results", exist_ok=True)
        with open("/data/v3/results/cached_swu_tasks.json", "w") as f:
            json.dump(out, f, default=str)
        vol.commit()
    out["seconds"] = round(time.time() - _T0)
    return out


@app.local_entrypoint()
def main(only: str = ""):
    import pathlib
    here = pathlib.Path(__file__).parent / "results"
    jobs = only.split(",") if only else ["dortmund|all", "swu|all", "dortmund|clean", "dortmund|g44"]
    th = tasks_tuned.spawn(0) if not only or "tasks" in only else None
    jobs = [j for j in jobs if j != "tasks"]
    tot = 0
    for j, r in zip(jobs, cached.map(jobs, return_exceptions=True)):
        r = r if isinstance(r, dict) else {"status": "exception", "error": repr(r)}
        print(j, "->", r.get("status"), "n", r.get("n"), "seconds", r.get("seconds"), (r.get("traceback") or r.get("error") or "")[-1500:], flush=True)
        tot += r.get("seconds") or 0; pp = r.pop("perperson", {}); tag = j.replace("|", "_")
        (here / f"v3_cached_{tag}.json").write_text(json.dumps(r, indent=1, default=str)); (here / f"v3_cached_{tag}_perperson.json").write_text(json.dumps(pp))
    if th is not None:
        r = th.get(); print("tasks ->", r.get("status"), "seconds", r.get("seconds"), (r.get("traceback") or "")[-1500:], flush=True); tot += r.get("seconds") or 0
        (here / "v3_cached_swu_tasks.json").write_text(json.dumps(r, indent=1, default=str))
    print("total gpu-seconds:", tot, flush=True)
