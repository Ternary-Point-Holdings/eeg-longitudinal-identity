"""Matched comparison (after an external review): hold the frozen features, the test people and the galleries
fixed, and change ONLY which two recordings per training person the matcher is fitted on.

  plain        no identity labels; scaling from training people only
  within       two halves of one recording
  same_day     one half from each of two recordings on the same day
  cross_visit  one half from each of two separate visits

Fixes relative to ladder2.py / ds2.py: feature selection and scaling use training people only (and only the two
training recordings); the same number of retained components in every condition; two examples per training person
in every condition; no centring on the test group. Also re-extracts REVE with each half normalised on its own,
so two halves of a recording no longer share preprocessing statistics.

  modal run matched.py --stage reve ; modal run matched.py --stage analyze
"""
import json
import time

import modal

app = modal.App("brain-pilot-matched")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("universal-brain", "braindecode[hub]", "huggingface_hub", "mne", "scipy").env({"HF_HOME": "/tmp/hf"}))
_T0 = time.time()
CFG = {
    "dortmund": {"feats": "/data/ladder_feats", "uv": "/data/dvs_uv",
                 "units": [(s, a, h) for s in (0, 1) for a in (0, 1) for h in (0, 1)],
                 "train": {"within": lambda h: [(0, 0, 0), (0, 0, 1)], "same_day": lambda h: [(0, 0, h), (0, 1, h)], "cross_visit": lambda h: [(0, 0, h), (1, 0, h)]},
                 "rungs": {"within_recording": [((s, a, 0), (s, a, 1)) for s in (0, 1) for a in (0, 1)],
                           "same_day": [((s, 0, h), (s, 1, h2)) for s in (0, 1) for h in (0, 1) for h2 in (0, 1)],
                           "cross_visit": [((0, a, h), (1, a, h2)) for a in (0, 1) for h in (0, 1) for h2 in (0, 1)]}},
    "swu": {"feats": "/data/ds2_feats", "uv": "/data/ds2_uv",
            "units": [(s, h) for s in (0, 1, 2) for h in (0, 1)],
            "train": {"within": lambda h: [(0, 0), (0, 1)], "same_day": lambda h: [(0, h), (1, h)], "cross_visit": lambda h: [(0, h), (2, h)]},
            "rungs": {"within_recording": [((s, 0), (s, 1)) for s in (0, 1, 2)],
                      "same_day": [((0, h), (1, h2)) for h in (0, 1) for h2 in (0, 1)],
                      "cross_visit": [((s, h), (2, h2)) for s in (0, 1) for h in (0, 1) for h2 in (0, 1)]}},
}


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=3600, gpu="L40S", memory=32768)
def reve_sep(ds: str):
    import glob, os, traceback
    import mne, numpy as np, torch
    import braindecode.models as M
    out = {"ds": ds, "status": "running"}
    try:
        dev = "cuda"; vol.reload()
        root = CFG[ds]["uv"]
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{root}/sub-*.npz"))
        n = len(subs)
        chs = [str(c) for c in np.load(f"{root}/{subs[0]}.npz")["ch_names"]]; C = len(chs)
        info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
        enc = M.REVE.from_pretrained("brain-bzh/reve-base", n_chans=C, n_times=1600, chs_info=info["chs"], sfreq=200).to(dev).eval()

        def feat(x):
            x = x.to(dev); mu, sd = x.mean((0, 2), keepdim=True), x.std((0, 2), keepdim=True) + 1e-6
            x = ((x - mu) / sd).clamp(-15, 15)
            with torch.no_grad():
                t = torch.cat([enc(x[s:s + 8], return_features=True)["tokens"] for s in range(0, x.shape[0], 8)])
            return t.mean((0, 2)).flatten().float().cpu(), t.mean((0, 1, 2)).float().cpu()

        shape = (n, 2, 2, 2) if ds == "dortmund" else (n, 3, 2)
        F = {e: {} for e in ("EC", "EO")}
        for i, sub in enumerate(subs):
            z = np.load(f"{root}/{sub}.npz")
            if ds == "dortmund":
                n_ec = json.loads(str(z["n_ec"]))
                blocks = [((si, ai), eye, torch.tensor(z[f"x__{s}{a}"].astype(np.float32))[(slice(None, n_ec[f"{s}{a}"]) if eye == "EC" else slice(n_ec[f"{s}{a}"], None))])
                          for si, s in enumerate("12") for ai, a in enumerate(("pre", "post")) for eye in ("EC", "EO")]
            else:
                blocks = [((si,), eye, torch.tensor(z[f"x__{s}{eye}"].astype(np.float32))) for si, s in enumerate("123") for eye in ("EC", "EO")]
            for idx, eye, xe in blocks:
                h = xe.shape[0] // 2
                for hi, xh in enumerate((xe[:h], xe[h:])):
                    pc, mn = feat(xh)
                    for name, v in (("reve_sepnorm_perchannel", pc), ("reve_sepnorm_mean", mn)):
                        if name not in F[eye]:
                            F[eye][name] = torch.zeros(*shape, v.shape[0])
                        F[eye][name][(i, *idx, hi)] = v
            if (i + 1) % 50 == 0:
                log(ds, "reve", i + 1, "/", n)
        os.makedirs("/data/matched_feats", exist_ok=True)
        torch.save({"subs": subs, "F": F}, f"/data/matched_feats/{ds}_reve_sepnorm.pt"); vol.commit()
        out["status"] = "ok"
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", out["traceback"])
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=98304)
def analyze(ds: str):
    import glob, os, traceback
    import numpy as np, torch
    out = {"ds": ds, "status": "running"}
    try:
        dev = "cuda"; vol.reload()
        cfg = CFG[ds]; UNITS, RUNGS, TRAIN = cfg["units"], cfg["rungs"], cfg["train"]
        F, subs = {"EC": {}, "EO": {}}, None
        for f in sorted(glob.glob(cfg["feats"] + "/*.pt")) + [f"/data/matched_feats/{ds}_reve_sepnorm.pt"]:
            d = torch.load(f); assert subs is None or subs == d["subs"], f; subs = d["subs"]
            for e in F:
                F[e].update(d["F"][e])
        n = len(subs); names = sorted(F["EC"])
        reps, folds = 5, 4
        K = min(100, (n - (n + folds - 1) // folds) - 2)
        log(ds, n, "people;", len(names), "fingerprints; components", K)
        rng = np.random.default_rng(0)

        def top1(q, g_):
            sim = torch.nn.functional.normalize(q, dim=1) @ torch.nn.functional.normalize(g_, dim=1).T
            dg = sim.diag(); off = sim - 10 * torch.eye(len(sim), device=sim.device)
            return ((sim > dg[:, None]).sum(1) == 0).float(), dg, off.max(1).values

        def wccn_fit(X, y, k, shrink=0.1):
            mu = X.mean(0); Xc = X - mu
            evals, evecs = torch.linalg.eigh((Xc @ Xc.T).double())
            V = (Xc.T.double() @ evecs[:, -k:]) / evals[-k:].clamp_min(1e-12).sqrt()
            Pj = Xc.double() @ V
            W = torch.zeros(k, k, dtype=torch.double, device=X.device)
            for c in y.unique():
                Pc = Pj[y == c]; Pc = Pc - Pc.mean(0); W += Pc.T @ Pc
            W = W / len(Pj)
            W = (1 - shrink) * W + shrink * W.trace() / k * torch.eye(k, dtype=torch.double, device=X.device)
            Li = torch.linalg.inv(torch.linalg.cholesky(W))
            return lambda x: (((x - mu).double() @ V) @ Li.T).float()

        def paired(a, b):
            d = np.asarray(a) - np.asarray(b)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            fl = np.abs((rng.choice([-1, 1], size=(10000, len(d))) * d).mean(1))
            return {"diff_points": float(100 * d.mean()), "ci95": [float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))],
                    "p": float(((fl >= abs(d.mean()) - 1e-12).sum() + 1) / 10001)}

        CONDS = ["plain", "within", "same_day", "cross_visit"]
        res, per, geom = {}, {}, {}
        for eye in ("EC", "EO"):
            res[eye], geom[eye] = {}, {}
            for name in names:
                T_ = F[eye][name].to(dev)
                Xu = {u: T_[(slice(None), *u)] for u in UNITS}
                acc = {(c, r): np.zeros(n) for c in CONDS for r in RUNGS}
                gm = {r: [np.zeros(n), np.zeros(n)] for r in RUNGS}
                for rep in range(reps):
                    perm = np.random.default_rng(100 + rep).permutation(n)
                    for f_ in range(folds):
                        te_np = np.sort(perm[f_::folds]); te = torch.tensor(te_np, device=dev)
                        tr = torch.tensor(np.sort(np.setdiff1d(perm, te_np)), device=dev)
                        for h in (0, 1):
                            for c in CONDS:
                                tu = TRAIN["within" if c == "plain" else c](h)
                                Xtr = torch.cat([Xu[u][tr] for u in tu])
                                keep = Xtr.std(0) > 1e-6; mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
                                Tf = (lambda x: x) if c == "plain" else wccn_fit((Xtr[:, keep] - mu) / sd, torch.cat([tr for _ in tu]), K)
                                Zt = {u: Tf((Xu[u][te][:, keep] - mu) / sd) for u in UNITS}
                                for r, pairs in RUNGS.items():
                                    cc = torch.zeros(len(te), device=dev); g1 = torch.zeros_like(cc); g2 = torch.zeros_like(cc)
                                    for a, b in pairs:
                                        for q, g_ in ((Zt[a], Zt[b]), (Zt[b], Zt[a])):
                                            c1, dg, im = top1(q, g_); cc += c1; g1 += dg; g2 += im
                                    w = 1.0 / (2 * len(pairs) * reps * 2)
                                    acc[(c, r)][te_np] += cc.cpu().numpy() * w
                                    if c == "plain":
                                        gm[r][0][te_np] += g1.cpu().numpy() * w; gm[r][1][te_np] += g2.cpu().numpy() * w
                res[eye][name] = {c: {r: float(acc[(c, r)].mean()) for r in RUNGS} for c in CONDS}
                geom[eye][name] = {r: {"own": float(gm[r][0].mean()), "closest_other": float(gm[r][1].mean())} for r in RUNGS}
                for k_, v in acc.items():
                    per[(eye, name) + k_] = v
                del T_, Xu; torch.cuda.empty_cache()
                log(f"[{ds} {eye}] {name:30s} cross-visit: " + " ".join(f"{c}={res[eye][name][c]['cross_visit'] * 100:5.1f}" for c in CONDS)
                    + f" | within-rec plain={res[eye][name]['plain']['within_recording'] * 100:5.1f} within={res[eye][name]['within']['within_recording'] * 100:5.1f}")
        comp = {}
        mods = [nm for nm in names if nm.endswith("_perchannel") and "random" not in nm]
        for eye in ("EC", "EO"):
            for nm in names:
                for c in ("same_day", "cross_visit"):
                    comp[f"{eye}|{nm}|cross_visit|{c} minus within"] = paired(per[(eye, nm, c, "cross_visit")], per[(eye, nm, "within", "cross_visit")])
            for nm in mods:
                mean_nm = nm.replace("_perchannel", "_mean")
                for c in CONDS:
                    for other in ("connectivity", "coh_complex"):
                        comp[f"{eye}|{nm}|{c}|cross_visit|minus {other}"] = paired(per[(eye, nm, c, "cross_visit")], per[(eye, other, c, "cross_visit")])
                    comp[f"{eye}|{nm}|{c}|cross_visit|perchannel minus mean"] = paired(per[(eye, nm, c, "cross_visit")], per[(eye, mean_nm, c, "cross_visit")])
                for other in ("connectivity", "coh_complex"):
                    comp[f"{eye}|{nm}|gain from cross_visit training|minus {other}"] = paired(
                        per[(eye, nm, "cross_visit", "cross_visit")] - per[(eye, nm, "within", "cross_visit")],
                        per[(eye, other, "cross_visit", "cross_visit")] - per[(eye, other, "within", "cross_visit")])
        out.update(results=res, geometry=geom, paired=comp, n=n, components=K, gallery=n // folds, status="ok")
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/results", exist_ok=True)
        with open(f"/data/results/matched_{ds}.json", "w") as f:
            json.dump(out, f, indent=1, default=str)
        vol.commit()
    return out


@app.local_entrypoint()
def main(stage: str = "reve"):
    import pathlib
    here = pathlib.Path(__file__).parent / "results"
    fn = reve_sep if stage == "reve" else analyze
    for ds, r in zip(CFG, fn.map(list(CFG), return_exceptions=True)):
        r = r if isinstance(r, dict) else {"status": "exception", "error": repr(r)}
        print(ds, "->", r.get("status"), (r.get("traceback") or r.get("error") or "")[-700:], flush=True)
        if stage != "reve":
            (here / f"matched_{ds}.json").write_text(json.dumps(r, indent=1, default=str))
