"""Version 2 of the whole pipeline, built after two external reviews. Runs on the nishxnt-97 Modal workspace.

Fixes at source:
  * every half of every recording is prepared on its own (Universal Brain processor, REVE z-score): no statistics shared between halves
  * classical baselines computed on microvolts (0.1-75 Hz, 50 Hz notch, 200 Hz), in the recorded reference (FCz) and in common average reference
  * matcher families: WCCN (as before), PCA only, WCCN with automatic (OAS) shrinkage, WCCN with 20 components, block-centred variants
  * closed-set ridge probe (the protocol of the identity audits) trained in one recording vs two same-day recordings
  * Dortmund cross-visit also scored across task state (before tasks <-> after tasks)
  * sensitivity run without people whose recordings have extreme amplitude
  * per-person scores are returned, so later statistics are free and local

  MODAL_PROFILE=nishxnt-97 modal run v2.py --stage prep | extract | analyze
"""
import json
import time

import modal

app = modal.App("eeg-identity-v2")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("universal-brain", "braindecode[hub]", "huggingface_hub", "mne", "scipy", "boto3").env({"HF_HOME": "/tmp/hf"}))
BUCKET, WIN = "openneuro.org", 8
CANON = "Fp1 AF3 AF7 Fz F1 F3 F5 F7 FC1 FC3 FC5 FT7 Cz C1 C3 C5 T7 CP1 CP3 CP5 TP7 TP9 Pz P1 P3 P5 P7 PO3 PO7 Oz O1 Fpz Fp2 AF4 AF8 F2 F4 F6 F8 FC2 FC4 FC6 FT8 C2 C4 C6 T8 CPz CP2 CP4 CP6 TP8 TP10 P2 P4 P6 P8 POz PO4 PO8 O2".split()
DCANON = "Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 Pz P4 P8 PO9 O1 Oz O2 PO10 AF7 AF3 AF4 AF8 F5 F1 F2 F6 FT9 FT7 FC3 FC4 FT8 FT10 C5 C1 C2 C6 TP7 CP3 CPz CP4 TP8 P5 P1 P2 P6 PO7 PO3 POz PO4 PO8".split()
CHS = {"dortmund": DCANON, "swu": CANON}
RECS = {"dortmund": ["1pre", "1post", "2pre", "2post"], "swu": ["1", "2", "3"]}
EYES = ["EC", "EO"]
MODELS = ["classical", "ubm_tiny", "ubm_small", "ubm_base", "labram", "cbramod", "reve"]
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (1, 45)]
CFG = {
    "dortmund": {"train": {"within": lambda h: [(0, 0), (0, 1)], "same_day": lambda h: [(0, h), (1, h)], "cross_visit": lambda h: [(0, h), (2, h)]},
                 "rungs": {"within_recording": [((r, 0), (r, 1)) for r in range(4)],
                           "same_day": [((a, h), (b, h2)) for a, b in ((0, 1), (2, 3)) for h in (0, 1) for h2 in (0, 1)],
                           "cross_visit": [((a, h), (b, h2)) for a, b in ((0, 2), (1, 3)) for h in (0, 1) for h2 in (0, 1)],
                           "cross_visit_cross_state": [((a, h), (b, h2)) for a, b in ((0, 3), (1, 2)) for h in (0, 1) for h2 in (0, 1)]},
                 "later": [2, 3]},
    "swu": {"train": {"within": lambda h: [(0, 0), (0, 1)], "same_day": lambda h: [(0, h), (1, h)], "cross_visit": lambda h: [(0, h), (2, h)]},
            "rungs": {"within_recording": [((r, 0), (r, 1)) for r in range(3)],
                      "same_day": [((0, h), (1, h2)) for h in (0, 1) for h2 in (0, 1)],
                      "cross_visit": [((a, h), (2, h2)) for a in (0, 1) for h in (0, 1) for h2 in (0, 1)]},
            "later": [2]},
}
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=2, memory=10240, max_containers=60, retries=1)
def prep(job: str):
    import os, tempfile, traceback
    import boto3, mne, numpy as np, torch
    from botocore import UNSIGNED
    from botocore.config import Config
    from universal_brain import load_processor
    ds, sub = job.split("|")
    out = f"/data/v2/{ds}/{sub}.npz"
    summ = {"job": job, "status": "ok"}
    if os.path.exists(out) and [str(c) for c in np.load(out)["ch_names"]] == CHS[ds]:
        summ["status"] = "cached"; return summ
    try:
        s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        proc = load_processor("tiny", device="eeg")
        A, amp, chs, pos, info, nwin = {}, {}, None, None, None, {}

        def to_ubm(x):  # microvolt windows [n,C,1600] of ONE half -> processor output for that half alone
            d = x.transpose(1, 0, 2).reshape(x.shape[1], -1).astype(np.float64) * 1e-6
            d = np.concatenate([d, d[:, -400:][:, ::-1]], 1)
            while d.shape[1] < 200 * 45:
                d = np.concatenate([d, d[:, ::-1]], 1)
            inp = proc(mne.io.RawArray(d, info.copy(), verbose="ERROR"), starts=[8 * j for j in range(x.shape[0])], duration=8)
            assert inp["x"].shape == x.shape and torch.isfinite(inp["x"]).all()
            return inp["x"].numpy().astype(np.float16), inp["channel_positions"][0].numpy().astype(np.float32)

        for rec in RECS[ds]:
            for eye, task in (("EC", "EyesClosed"), ("EO", "EyesOpen")):
                with tempfile.TemporaryDirectory() as d:
                    if ds == "dortmund":
                        name = f"{sub}_ses-{rec[0]}_task-{task}_acq-{rec[1:]}_eeg.edf"; p = os.path.join(d, name)
                        s3.download_file(BUCKET, f"ds005385/{sub}/ses-{rec[0]}/eeg/{name}", p)
                        raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR")
                        raw.pick([c for c in raw.ch_names if c != "Status"])
                        if list(raw.ch_names) != DCANON:
                            summ.setdefault("reordered", []).append(f"{rec}{eye}")
                            raw.reorder_channels(DCANON)
                    else:
                        stem = f"{sub}_ses-session{rec}_task-{task.lower()}_eeg"
                        for ext in (".vhdr", ".eeg", ".vmrk"):
                            s3.download_file(BUCKET, f"ds004148/{sub}/ses-session{rec}/eeg/{stem}{ext}", os.path.join(d, stem + ext))
                        raw = mne.io.read_raw_brainvision(os.path.join(d, stem + ".vhdr"), preload=True, verbose="ERROR")
                        up = {c.upper(): c for c in raw.ch_names}
                        raw.rename_channels({up[c.upper()]: c for c in CANON if up[c.upper()] != c})
                        raw.pick(CANON); raw.reorder_channels(CANON)
                n = int((raw.times[-1] - 2 * WIN) // WIN)
                if ds == "swu":
                    n = min(n, 20)
                raw.notch_filter(50, verbose="ERROR").filter(0.1, 75, verbose="ERROR").resample(200, verbose="ERROR")
                x = raw.get_data() * 1e6
                if chs is None:
                    chs = list(raw.ch_names); assert chs == CHS[ds], chs
                    info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
                assert list(raw.ch_names) == chs
                w = np.clip(np.stack([x[:, (WIN + WIN * i) * 200:(2 * WIN + WIN * i) * 200] for i in range(n)]), -30000, 30000).astype(np.float32)
                h = n // 2
                assert h >= 1, f"{rec}{eye}: {n} windows"
                A[f"uv__{rec}__{eye}"] = w[:2 * h].astype(np.float16)
                for hi, xh in enumerate((w[:h], w[h:2 * h])):
                    A[f"ubm__{rec}__{eye}__h{hi}"], pos = to_ubm(xh)
                amp[f"{rec}|{eye}"] = [float(w.std()), float(np.abs(w).max())]
                nwin[f"{rec}|{eye}"] = h
        os.makedirs(f"/data/v2/{ds}", exist_ok=True)
        np.savez(out, ch_names=np.array(chs), pos=pos, amp=json.dumps(amp), **A)
        vol.commit()
        summ.update(n_ch=len(chs), windows_per_half=nwin, amp_std_max=max(v[0] for v in amp.values()), seconds=round(time.time() - _T0))
    except Exception:  # noqa: BLE001
        summ["status"] = "failed"; summ["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps(summ)[:600], flush=True)
    return summ


def _randomise(model):
    import torch
    torch.manual_seed(0)
    owned = set()
    for m in model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters(); owned.update(id(p) for p in m.parameters(recurse=False))
    for p in model.parameters():
        if id(p) not in owned and p.dim() > 1:
            torch.nn.init.trunc_normal_(p, std=0.02)


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=49152)
def extract(job: str):
    import copy, glob, os, traceback
    import mne, numpy as np, torch
    ds, model_name = job.split("|")
    out = {"job": job, "status": "running"}
    try:
        dev = "cuda"; vol.reload()
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"/data/v2/{ds}/sub-*.npz"))
        n, recs = len(subs), RECS[ds]
        z0 = np.load(f"/data/v2/{ds}/{subs[0]}.npz")
        chs = [str(c) for c in z0["ch_names"]]; C = len(chs)
        encs = {}
        if model_name.startswith("ubm"):
            from universal_brain import load_encoder
            enc = load_encoder(model_name.split("_")[1], device="eeg").to(dev).eval()
            pos = torch.tensor(z0["pos"], device=dev)
            tw = copy.deepcopy(enc); _randomise(tw)

            def wrap(e):
                def f(x):
                    t = e(x=x, channel_positions=pos[None].expand(x.shape[0], -1, -1))
                    return t.view(x.shape[0], C, -1, t.shape[-1])
                return f
            encs = {"pretrained": (wrap(enc), None), "random": (wrap(tw), None)}
        elif model_name != "classical":
            import braindecode.models as M
            info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
            cls, repo = {"labram": (M.Labram, "braindecode/labram-pretrained"), "cbramod": (M.CBraMod, "braindecode/cbramod-pretrained"),
                         "reve": (M.REVE, "brain-bzh/reve-base")}[model_name]
            enc = cls.from_pretrained(repo, n_chans=C, n_times=1600, chs_info=info["chs"], sfreq=200).to(dev).eval()
            kw = {"ch_names": chs} if model_name == "labram" else {}
            tw = copy.deepcopy(enc); _randomise(tw)
            wrap = lambda e: (lambda x: e(x, return_features=True, **kw)["tokens"])  # noqa: E731
            if model_name == "reve":
                def zs(x):
                    mu, sd = x.mean((0, 2), keepdim=True), x.std((0, 2), keepdim=True) + 1e-6
                    return ((x - mu) / sd).clamp(-15, 15)
                encs = {"pretrained": (wrap(enc), zs), "random": (wrap(tw), zs), "pretrained_car": (wrap(enc), lambda x: zs(x - x.mean(1, keepdim=True)))}
            else:
                sc = lambda x: x.clamp(-500, 500) / 100.0  # noqa: E731
                encs = {"pretrained": (wrap(enc), sc), "random": (wrap(tw), sc)}
        iu = torch.triu_indices(C, C, 1, device=dev)
        hann = torch.hann_window(1600, device=dev)
        freqs = torch.fft.rfftfreq(1600, 1 / 200).to(dev)

        def classical(x, tag):
            f = {}
            X = torch.fft.rfft(x, dim=-1); pw = X.abs() ** 2
            f[f"band_power_{tag}"] = torch.log(torch.stack([pw[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in BANDS[:5]], -1).mean(0) + 1e-12).flatten()
            cs = []
            for lo, hi in BANDS:
                xb = torch.fft.irfft(X * ((freqs >= lo) & (freqs < hi)), n=1600, dim=-1)
                xb = xb - xb.mean(-1, keepdim=True); xb = xb / (xb.norm(dim=-1, keepdim=True) + 1e-8)
                cs.append(torch.atanh((xb @ xb.transpose(1, 2)).clamp(-0.999, 0.999)).mean(0)[iu[0], iu[1]])
            f[f"connectivity_{tag}"] = torch.nan_to_num(torch.cat(cs))
            Xh = torch.fft.rfft(x * hann, dim=-1); coh = []
            for lo, hi in ((8, 13), (13, 30)):
                Xb = Xh[..., (freqs >= lo) & (freqs < hi)]
                S = torch.einsum("ncf,ndf->cd", Xb, Xb.conj()); dg = S.diagonal().real.clamp_min(1e-12).sqrt()
                coh.append((S / (dg[:, None] * dg[None, :]))[iu[0], iu[1]])
            c = torch.cat(coh)
            f[f"coh_complex_{tag}"] = torch.cat([c.real, c.imag])
            return f

        def feats(z, rec, eye, hi):
            f = {}
            if model_name.startswith("ubm"):
                x = torch.tensor(z[f"ubm__{rec}__{eye}__h{hi}"].astype(np.float32)).to(dev)
            else:
                w = z[f"uv__{rec}__{eye}"]; h = w.shape[0] // 2
                x = torch.tensor(w[hi * h:(hi + 1) * h].astype(np.float32)).to(dev)
            if model_name == "classical":
                f.update(classical(x, "fcz")); f.update(classical(x - x.mean(1, keepdim=True), "car"))
                return f
            with torch.no_grad():
                for tag, (e, pre) in encs.items():
                    xi = pre(x) if pre else x
                    t = torch.cat([e(xi[s:s + 8]) for s in range(0, xi.shape[0], 8)])
                    f[f"{model_name}_{tag}_perchannel"] = t.mean((0, 2)).flatten()
                    f[f"{model_name}_{tag}_mean"] = t.mean((0, 1, 2))
            return f

        F = {e: {} for e in EYES}
        amp = torch.zeros(n, len(recs), 2)
        for i, sub in enumerate(subs):
            z = np.load(f"/data/v2/{ds}/{sub}.npz")
            assert [str(c) for c in z["ch_names"]] == chs, sub
            a = json.loads(str(z["amp"]))
            for ri, rec in enumerate(recs):
                for ei, eye in enumerate(EYES):
                    amp[i, ri, ei] = a[f"{rec}|{eye}"][0]
                    for hi in (0, 1):
                        for name, v in feats(z, rec, eye, hi).items():
                            if name not in F[eye]:
                                F[eye][name] = torch.zeros(n, len(recs), 2, v.shape[0])
                            F[eye][name][i, ri, hi] = v.float().cpu()
            if (i + 1) % 40 == 0:
                log(job, i + 1, "/", n)
        bad = [f"{e}/{k}" for e in F for k, v in F[e].items() if not torch.isfinite(v).all()]
        os.makedirs(f"/data/v2/feats/{ds}", exist_ok=True)
        torch.save({"subs": subs, "F": F, "amp": amp}, f"/data/v2/feats/{ds}/{model_name}.pt"); vol.commit()
        out.update(status="ok", non_finite=bad, names=sorted(F["EC"]), seconds=round(time.time() - _T0))
        log(job, "saved", out["names"], "non-finite", bad)
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", job, out["traceback"])
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=10800, gpu="L40S", memory=98304)
def analyze(job: str):
    import glob, os, traceback
    import numpy as np, torch
    parts = job.split("|"); ds, subset = parts[:2]
    fdir = parts[2] if len(parts) > 2 else "feats"; lite = len(parts) > 3; tag = f"{ds}_{subset}" + ("" if fdir == "feats" else f"_{fdir}")
    out = {"job": job, "status": "running"}
    per = {}
    try:
        dev = "cuda"; vol.reload()
        cfg = CFG[ds]; RUNGS, TRAIN = cfg["rungs"], cfg["train"]; R = len(RECS[ds])
        UNITS = [(r, h) for r in range(R) for h in (0, 1)]
        F, subs, amp = {e: {} for e in EYES}, None, None
        for f in sorted(glob.glob(f"/data/v2/{fdir}/{ds}/*.pt")):
            d = torch.load(f); assert subs is None or subs == d["subs"], f; subs = d["subs"]; amp = d["amp"]
            for e in EYES:
                F[e].update(d["F"].get(e, {}))
        EYES_ = [e for e in EYES if F[e]]
        loud = (amp.flatten(1).max(1).values > 100).numpy()
        out["excluded_people"] = [s for s, b in zip(subs, loud) if b] if subset == "clean" else []
        keep_p = torch.tensor(np.where(~loud)[0] if subset == "clean" else np.arange(len(subs)))
        n = len(keep_p); names = sorted(F[EYES_[0]])
        reps, folds = 5, 4
        ntr_ = n - (n + folds - 1) // folds
        K = min(100, ntr_ - 2); KBIG = min(100, 2 * ntr_ - 2); KS = [k for k in (15, 25, 43, 60, 100) if k <= KBIG]
        out["k_sweep"] = KS
        log(job, n, "people;", len(names), "fingerprints; components", K, "; excluded", len(out["excluded_people"]))
        nrm = torch.nn.functional.normalize

        def top1(q, g_):
            sim = nrm(q, dim=1) @ nrm(g_, dim=1).T
            dg = sim.diag(); off = sim - 10 * torch.eye(len(sim), device=sim.device)
            return ((sim > dg[:, None]).sum(1) == 0).float(), dg, off.max(1).values

        def pca_fit(X, k):
            mu = X.mean(0); Xc = X - mu
            ev, evec = torch.linalg.eigh((Xc @ Xc.T).double())
            V = (Xc.T.double() @ evec[:, -k:]) / ev[-k:].clamp_min(1e-12).sqrt()
            return mu, V

        def whiten(P, y, mode, shrink=0.1):
            k = P.shape[1]; h_ = len(P) // 2; cls = y[:h_]
            assert torch.equal(y[:h_], y[h_:])       # two examples per person, stacked [first; second]
            Dd = P[:h_] - P[h_:]; W = (Dd.T @ Dd) / 2 / len(P); tr = W.trace()
            if mode == "oas":
                m = float(len(cls)); tr2 = (W * W).sum()
                rho = ((1 - 2 / k) * tr2 + tr * tr) / ((m + 1 - 2 / k) * (tr2 - tr * tr / k)).clamp_min(1e-30)
                shrink = float(rho.clamp(0, 1))
            W = (1 - shrink) * W + shrink * tr / k * torch.eye(k, dtype=torch.double, device=P.device)
            return torch.linalg.inv(torch.linalg.cholesky(W)).T, shrink

        res, geom, probe, shr = {}, {}, {}, {}
        for eye in EYES_:
            res[eye], geom[eye], probe[eye] = {}, {}, {}
            for name in names:
                T_ = F[eye][name][keep_p].to(dev)
                Xu = {u: T_[:, u[0], u[1]] for u in UNITS}
                acc, gm = {}, {r: [np.zeros(n), np.zeros(n)] for r in RUNGS}

                def score(var, Zt, te_np, w_geom=False):
                    Zn = {u: nrm(v.float(), dim=1) for u, v in Zt.items()}
                    for r, pairs in RUNGS.items():
                        sim = torch.stack([Zn[a] for a, _ in pairs]) @ torch.stack([Zn[b] for _, b in pairs]).transpose(1, 2)
                        dg = sim.diagonal(dim1=1, dim2=2)
                        cc = (((sim > dg[:, :, None]).sum(2) == 0).float() + ((sim > dg[:, None, :]).sum(1) == 0).float()).sum(0)
                        g1 = g2 = None
                        if w_geom:
                            off = sim - 10 * torch.eye(sim.shape[1], device=dev)
                            g1 = 2 * dg.sum(0); g2 = off.max(2).values.sum(0) + off.max(1).values.sum(0)
                        w = 1.0 / (2 * len(pairs) * reps * 2)
                        acc.setdefault((var, r), np.zeros(n))[te_np] += cc.cpu().numpy() * w
                        if w_geom:
                            gm[r][0][te_np] += g1.cpu().numpy() * w; gm[r][1][te_np] += g2.cpu().numpy() * w

                for rep in range(reps):
                    perm = np.random.default_rng(100 + rep).permutation(n)
                    for f_ in range(folds):
                        te_np = np.sort(perm[f_::folds]); te = torch.tensor(te_np, device=dev)
                        tr = torch.tensor(np.sort(np.setdiff1d(perm, te_np)), device=dev)
                        y = torch.cat([tr, tr])
                        for h in (0, 1):
                            for cond in ("within", "same_day", "cross_visit"):
                                tu = TRAIN[cond](h)
                                Xtr = torch.cat([Xu[u][tr] for u in tu])
                                keep = Xtr.std(0) > 1e-6; mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
                                zf = lambda X: (X[:, keep] - mu) / sd  # noqa: E731
                                Zte = {u: zf(Xu[u][te]) for u in UNITS}
                                bm = {u: zf(Xu[u][tr]).mean(0) for u in UNITS}
                                if cond == "within":
                                    score("plain", Zte, te_np, w_geom=True)
                                if cond == "within" and not lite:
                                    score("plain_bc", {u: Zte[u] - bm[u] for u in UNITS}, te_np)
                                    su = TRAIN["same_day"](h)   # low-rank fix: remove the top directions of same-day drift
                                    Dm = (zf(Xu[su[1]][tr]) - zf(Xu[su[0]][tr])).double()
                                    dev_, dvec = torch.linalg.eigh(Dm @ Dm.T)
                                    for m in (1, 5, 20):
                                        Vm = ((Dm.T @ dvec[:, -m:]) / dev_[-m:].clamp_min(1e-12).sqrt()).float()
                                        score(f"drift_m{m}", {u: Zte[u] - (Zte[u] @ Vm) @ Vm.T for u in UNITS}, te_np)
                                for bc in ((False,) if lite else (False, True)):
                                    Ztr = torch.cat([zf(Xu[u][tr]) - (bm[u] if bc else 0) for u in tu])
                                    pm, Vb = pca_fit(Ztr, KBIG)
                                    Ptr_b = (Ztr - pm).double() @ Vb
                                    Pte_b = {u: ((Zte[u] - (bm[u] if bc else 0)) - pm).double() @ Vb for u in UNITS}
                                    Ptr, Pte = Ptr_b[:, -K:], {u: Pte_b[u][:, -K:] for u in UNITS}
                                    L, _ = whiten(Ptr, y, "fixed")
                                    score(f"{cond}|wccn" + ("_bc" if bc else ""), {u: (Pte[u] @ L).float() for u in UNITS}, te_np)
                                    if not bc and not lite:
                                        score(f"{cond}|pca", {u: Pte[u].float() for u in UNITS}, te_np)
                                        L, s_ = whiten(Ptr, y, "oas"); shr.setdefault(cond, []).append(s_)
                                        score(f"{cond}|oas", {u: (Pte[u] @ L).float() for u in UNITS}, te_np)
                                        for k2 in ([] if lite else KS):
                                            L, _ = whiten(Ptr_b[:, -k2:], y, "fixed")
                                            score(f"{cond}|wccn_k{k2}", {u: (Pte_b[u][:, -k2:] @ L).float() for u in UNITS}, te_np)
                                            L, _ = whiten(Ptr_b[:, -k2:], y, "oas")
                                            score(f"{cond}|oas_k{k2}", {u: (Pte_b[u][:, -k2:] @ L).float() for u in UNITS}, te_np)
                res[eye][name] = {}
                for (var, r), v in acc.items():
                    res[eye][name].setdefault(var, {})[r] = float(v.mean()); per[f"{eye}|{name}|{var}|{r}"] = np.round(v, 4).tolist()
                geom[eye][name] = {r: {"own": float(gm[r][0].mean()), "closest_other": float(gm[r][1].mean())} for r in RUNGS}

                # closed-set ridge probe on all people (the audit protocol): enrol on some recordings, test on others
                def ridge(train_units, test_units):
                    Xtr = torch.cat([Xu[u] for u in train_units]); keep = Xtr.std(0) > 1e-6
                    mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
                    Ztr = ((Xtr[:, keep] - mu) / sd).double(); Kt = Ztr @ Ztr.T
                    Y = torch.eye(n, dtype=torch.double, device=dev).repeat(len(train_units), 1)
                    al = torch.linalg.solve(Kt + 0.1 * Kt.diag().mean() * torch.eye(len(Kt), dtype=torch.double, device=dev), Y)
                    c = torch.zeros(n, device=dev)
                    for u in test_units:
                        s_ = ((Xu[u][:, keep] - mu) / sd).double() @ Ztr.T @ al
                        c += (s_.argmax(1) == torch.arange(n, device=dev)).float()
                    return (c / len(test_units)).cpu().numpy()
                later = [(r, h) for r in cfg["later"] for h in (0, 1)]
                pr = {"in_recording": ridge([(0, 0)], [(0, 1)]),
                      "half0_to_later_visit": ridge([(0, 0)], later),
                      "one_recording_to_later_visit": ridge([(0, 0), (0, 1)], later),
                      "same_day_pair_to_later_visit": (ridge([(0, 0), (1, 0)], later) + ridge([(0, 1), (1, 1)], later)) / 2}
                probe[eye][name] = {k_: float(v.mean()) for k_, v in pr.items()}
                for k_, v in pr.items():
                    per[f"{eye}|{name}|probe|{k_}"] = np.round(v, 4).tolist()
                del T_, Xu; torch.cuda.empty_cache()
                x = res[eye][name]
                log(f"[{job} {eye}] {name:28s} xv: plain={x['plain']['cross_visit'] * 100:5.1f} " + " ".join(
                    f"{c[:4]}={x[c + '|wccn']['cross_visit'] * 100:5.1f}" for c in ("within", "same_day", "cross_visit"))
                    + f" | probe 1rec={probe[eye][name]['one_recording_to_later_visit'] * 100:5.1f} sameday={probe[eye][name]['same_day_pair_to_later_visit'] * 100:5.1f}")
        out.update(results=res, geometry=geom, probe=probe, n=n, components=K, gallery=n // folds,
                   oas_shrinkage={k_: float(np.mean(v)) for k_, v in shr.items()}, status="ok")
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/v2/results", exist_ok=True)
        with open(f"/data/v2/results/{tag}.json", "w") as f:
            json.dump(out, f, default=str)
        with open(f"/data/v2/results/{tag}_perperson.json", "w") as f:
            json.dump(per, f)
        vol.commit()
    out["perperson"] = per
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=98304)
def downstream(ds: str):
    """Do the fixes help anything besides person matching? Probes are trained on visit 1 of some people and tested on
    OTHER people, at visit 1 and at the later visit. Feature treatments: raw; drift5 (top-5 same-day drift directions
    of the training people removed); bc (each recording block centred on the training people's mean for that block)."""
    import csv, glob, io, os, traceback
    import boto3, numpy as np, torch
    from botocore import UNSIGNED
    from botocore.config import Config
    out = {"ds": ds, "status": "running"}
    try:
        dev = "cuda"; vol.reload()
        F, subs = {e: {} for e in EYES}, None
        for f in sorted(glob.glob(f"/data/v2/feats/{ds}/*.pt")):
            d = torch.load(f); subs = d["subs"]
            for e in EYES:
                F[e].update(d["F"][e])
        n = len(subs); later = CFG[ds]["later"][0]
        s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED)); dsid = "ds005385" if ds == "dortmund" else "ds004148"
        rows = {r["participant_id"]: r for r in csv.DictReader(io.StringIO(s3.get_object(Bucket=BUCKET, Key=f"{dsid}/participants.tsv")["Body"].read().decode("utf-8", "replace")), delimiter="\t")}
        sex = np.array([1.0 if rows[s_]["sex"].strip().upper().startswith("F") else 0.0 for s_ in subs])
        age = np.array([float(rows[s_]["age"]) for s_ in subs])
        gap = np.zeros(n)
        if ds == "dortmund":
            for i, s_ in enumerate(subs):
                t = list(csv.DictReader(io.StringIO(s3.get_object(Bucket=BUCKET, Key=f"{dsid}/{s_}/{s_}_sessions.tsv")["Body"].read().decode()), delimiter="\t"))
                yr = {r["session_id"]: float(r["recording_year"]) for r in t}; gap[i] = yr["ses-2"] - yr["ses-1"]
        out["gap_years"] = dict(zip(subs, gap.tolist())); out["age"] = dict(zip(subs, age.tolist())); out["sex_f"] = dict(zip(subs, sex.tolist()))
        log(ds, n, "people; female", int(sex.sum()), "age", round(age.mean(), 1), "+-", round(age.std(), 1), "gap", np.unique(gap, return_counts=True))
        names = sorted(k for k in F["EC"] if "random" not in k)
        reps, folds = 5, 4

        def krr(Xtr, Ytr, Xte_list):
            Kt = Xtr @ Xtr.T; I = torch.eye(len(Kt), dtype=torch.double, device=dev); best = None
            for lam in (0.01, 0.1, 1.0, 10.0):
                Hinv = torch.linalg.inv(Kt + lam * Kt.diag().mean() * I); al = Hinv @ Ytr
                loo = ((al / Hinv.diag()[:, None]) ** 2).mean().item()
                if best is None or loo < best[0]:
                    best = (loo, al)
            return [(X @ Xtr.T @ best[1]) for X in Xte_list]

        def auc(score, y):
            score, y = np.asarray(score), np.asarray(y); pos, neg = score[y > 0.5], score[y < 0.5]
            return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())

        res = {}
        for name in names:
            B = {(r, e): F[e][name][:, r].mean(1).to(dev) for r in range(len(RECS[ds])) for e in EYES}   # mean of the two halves
            acc = {}
            for rep in range(reps):
                perm = np.random.default_rng(100 + rep).permutation(n)
                for f_ in range(folds):
                    te = np.sort(perm[f_::folds]); tr = np.sort(np.setdiff1d(perm, te))
                    Xref = torch.cat([B[(0, "EC")][tr], B[(0, "EO")][tr]])
                    keep = Xref.std(0) > 1e-6; mu, sd = Xref[:, keep].mean(0), Xref[:, keep].std(0)
                    Z = {k: ((v[:, keep] - mu) / sd).double() for k, v in B.items()}
                    Dm = Z[(1, "EC")][tr] - Z[(0, "EC")][tr]
                    ev, evec = torch.linalg.eigh(Dm @ Dm.T); V5 = (Dm.T @ evec[:, -5:]) / ev[-5:].clamp_min(1e-12).sqrt()
                    treat = {"raw": lambda k, idx: Z[k][idx],
                             "drift5": lambda k, idx: Z[k][idx] - (Z[k][idx] @ V5) @ V5.T,
                             "bc": lambda k, idx: Z[k][idx] - Z[k][tr].mean(0)}
                    ytr_sex = torch.tensor(2 * sex[tr] - 1, dtype=torch.double, device=dev)[:, None]
                    a_mu, a_sd = age[tr].mean(), age[tr].std()
                    ytr_age = torch.tensor((age[tr] - a_mu) / a_sd, dtype=torch.double, device=dev)[:, None]
                    for tname, g in treat.items():
                        p0, p1 = krr(g((0, "EC"), tr), ytr_sex, [g((0, "EC"), te), g((later, "EC"), te)])
                        acc.setdefault(f"sex_auc|{tname}|same_visit", []).append(auc(p0[:, 0].cpu(), sex[te]))
                        acc.setdefault(f"sex_auc|{tname}|later_visit", []).append(auc(p1[:, 0].cpu(), sex[te]))
                        if ds == "dortmund":
                            p0, p1 = krr(g((0, "EC"), tr), ytr_age, [g((0, "EC"), te), g((later, "EC"), te)])
                            a0, a1 = p0[:, 0].cpu().numpy() * a_sd + a_mu, p1[:, 0].cpu().numpy() * a_sd + a_mu
                            acc.setdefault(f"age_r|{tname}|same_visit", []).append(float(np.corrcoef(a0, age[te])[0, 1]))
                            acc.setdefault(f"age_r|{tname}|later_visit", []).append(float(np.corrcoef(a1, age[te] + gap[te])[0, 1]))
                            acc.setdefault(f"age_mae|{tname}|same_visit", []).append(float(np.abs(a0 - age[te]).mean()))
                            acc.setdefault(f"age_mae|{tname}|later_visit", []).append(float(np.abs(a1 - age[te] - gap[te]).mean()))
                            acc.setdefault(f"age_bias|{tname}|later_visit", []).append(float((a1 - age[te] - gap[te]).mean()))
                        ye = torch.cat([torch.ones(len(tr)), -torch.ones(len(tr))]).double().to(dev)[:, None]
                        p0, p1 = krr(torch.cat([g((0, "EC"), tr), g((0, "EO"), tr)]), ye,
                                     [torch.cat([g((0, "EC"), te), g((0, "EO"), te)]), torch.cat([g((later, "EC"), te), g((later, "EO"), te)])])
                        yt = np.r_[np.ones(len(te)), -np.ones(len(te))]
                        acc.setdefault(f"eyes_acc|{tname}|same_visit", []).append(float((np.sign(p0[:, 0].cpu().numpy()) == yt).mean()))
                        acc.setdefault(f"eyes_acc|{tname}|later_visit", []).append(float((np.sign(p1[:, 0].cpu().numpy()) == yt).mean()))
                    # how strongly are task state (first vs second same-day recording) and visit encoded? (raw features)
                    g = treat["raw"]; yt = np.r_[np.ones(len(te)), -np.ones(len(te))]
                    p0, = krr(torch.cat([g((0, "EC"), tr), g((1, "EC"), tr)]), ye, [torch.cat([g((0, "EC"), te), g((1, "EC"), te)])])
                    acc.setdefault("state_acc|raw|same_visit", []).append(float((np.sign(p0[:, 0].cpu().numpy()) == yt).mean()))
                    if ds == "dortmund":
                        p1, = krr(torch.cat([g((0, "EC"), tr), g((1, "EC"), tr)]), ye, [torch.cat([g((2, "EC"), te), g((3, "EC"), te)])])
                        acc.setdefault("state_acc|raw|later_visit", []).append(float((np.sign(p1[:, 0].cpu().numpy()) == yt).mean()))
                    p0, = krr(torch.cat([g((0, "EC"), tr), g((later, "EC"), tr)]), ye, [torch.cat([g((0, "EC"), te), g((later, "EC"), te)])])
                    acc.setdefault("visit_acc|raw|held_out_people", []).append(float((np.sign(p0[:, 0].cpu().numpy()) == yt).mean()))
            res[name] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in acc.items()}
            r_ = res[name]
            log(f"[{ds}] {name:28s} " + " ".join(f"{k.split('|')[0]}:{r_[k + '|raw|later_visit'][0]:.2f}/{r_[k + '|drift5|later_visit'][0]:.2f}/{r_[k + '|bc|later_visit'][0]:.2f}"
                                                  for k in (("sex_auc", "age_r", "eyes_acc") if ds == "dortmund" else ("sex_auc", "eyes_acc")))
                + f" state:{r_['state_acc|raw|same_visit'][0]:.2f} visit:{r_['visit_acc|raw|held_out_people'][0]:.2f}")
            del B; torch.cuda.empty_cache()
        out.update(results=res, n=n, status="ok")
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/v2/results", exist_ok=True)
        with open(f"/data/v2/results/{ds}_downstream.json", "w") as f:
            json.dump(out, f, default=str)
        vol.commit()
    return out


DRIFT_NAMES = ["band_power_car", "connectivity_car", "coh_complex_car", "coh_complex_fcz", "connectivity_fcz", "ubm_tiny_pretrained_perchannel",
               "ubm_base_pretrained_perchannel", "ubm_base_pretrained_mean", "labram_pretrained_perchannel", "labram_pretrained_mean",
               "cbramod_pretrained_perchannel", "reve_pretrained_perchannel", "reve_pretrained_mean", "ubm_base_random_perchannel"]


@app.function(image=image, volumes={"/data": vol}, timeout=3600, gpu="L40S", memory=32768)
def driftfix(ds: str):
    """How far does the simple fix go? Remove m directions from every fingerprint, then match plainly (cosine).
    drift = top directions of training people's same-day change (second minus first recording of visit 1);
    controls: within = change between two halves of one recording; pca = top directions of variation between people;
    rand = random directions; xdrift = change between visits (needs a second visit: an upper reference)."""
    import glob, os, traceback
    import numpy as np, torch
    out = {"ds": ds, "status": "running"}; per = {}
    try:
        dev = "cuda"; vol.reload()
        cfg = CFG[ds]; RUNGS, TRAIN = cfg["rungs"], cfg["train"]; R = len(RECS[ds])
        UNITS = [(r, h) for r in range(R) for h in (0, 1)]
        F, subs = {e: {} for e in EYES}, None
        for f in sorted(glob.glob(f"/data/v2/feats/{ds}/*.pt")):
            d = torch.load(f); subs = d["subs"]
            for e in EYES:
                F[e].update({k: v for k, v in d["F"].get(e, {}).items() if k in DRIFT_NAMES})
        n = len(subs); reps, folds = 5, 4; ntr = n - (n + folds - 1) // folds
        MS = [m for m in (5, 20, 50, 100, 150) if m <= ntr - 2]; K = min(100, ntr - 2)
        nrm = torch.nn.functional.normalize
        res = {}

        def top(Dm, m):    # top-m principal directions of the rows of Dm (uncentred)
            ev, evec = torch.linalg.eigh((Dm @ Dm.T).double())
            return ((Dm.double().T @ evec[:, -m:]) / ev[-m:].clamp_min(1e-12).sqrt()).float()
        for eye in EYES:
            res[eye] = {}
            for name in sorted(F[eye]):
                T_ = F[eye][name].to(dev); Xu = {u: T_[:, u[0], u[1]] for u in UNITS}; acc = {}

                def score(var, Zt, te_np):
                    Zn = {u: nrm(v.float(), dim=1) for u, v in Zt.items()}
                    for r, pairs in RUNGS.items():
                        sim = torch.stack([Zn[a] for a, _ in pairs]) @ torch.stack([Zn[b] for _, b in pairs]).transpose(1, 2)
                        dg = sim.diagonal(dim1=1, dim2=2)
                        cc = (((sim > dg[:, :, None]).sum(2) == 0).float() + ((sim > dg[:, None, :]).sum(1) == 0).float()).sum(0)
                        acc.setdefault((var, r), np.zeros(n))[te_np] += cc.cpu().numpy() / (2 * len(pairs) * reps * 2)
                for rep in range(reps):
                    perm = np.random.default_rng(100 + rep).permutation(n)
                    for f_ in range(folds):
                        te_np = np.sort(perm[f_::folds]); te = torch.tensor(te_np, device=dev)
                        tr = torch.tensor(np.sort(np.setdiff1d(perm, te_np)), device=dev)
                        for h in (0, 1):
                            Xtr = torch.cat([Xu[u][tr] for u in TRAIN["within"](h)])
                            keep = Xtr.std(0) > 1e-6; mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
                            zf = lambda X: (X[:, keep] - mu) / sd  # noqa: E731
                            Zte = {u: zf(Xu[u][te]) for u in UNITS}; Ztr = {u: zf(Xu[u][tr]) for u in UNITS}
                            score("plain", Zte, te_np)
                            src = {"drift": Ztr[(1, h)] - Ztr[(0, h)], "within": Ztr[(0, 1)] - Ztr[(0, 0)],
                                   "xdrift": Ztr[(2, h)] - Ztr[(0, h)],
                                   "pca": (Ztr[(0, 0)] + Ztr[(0, 1)]) / 2 - ((Ztr[(0, 0)] + Ztr[(0, 1)]) / 2).mean(0)}
                            for sname, Dm in src.items():
                                Vall = top(Dm, max(MS))
                                for m in (MS if sname == "drift" else [m for m in MS if m in (20, 50)]):
                                    V = Vall[:, -m:]
                                    score(f"{sname}_m{m}", {u: Zte[u] - (Zte[u] @ V) @ V.T for u in UNITS}, te_np)
                            g = torch.Generator(device="cpu").manual_seed(1000 * rep + 10 * f_ + h)
                            V = torch.linalg.qr(torch.randn(Zte[(0, 0)].shape[1], 50, generator=g))[0].to(dev)
                            score("rand_m50", {u: Zte[u] - (Zte[u] @ V) @ V.T for u in UNITS}, te_np)
                            # the simple fix followed by the fitted matcher (same-day examples only)
                            for m in [m for m in MS if m in (20, 50)]:
                                V = top(src["drift"], m); pj = lambda X: X - (X @ V) @ V.T  # noqa: E731
                                Zt2 = torch.cat([pj(Ztr[(0, h)]), pj(Ztr[(1, h)])]); pm = Zt2.mean(0); Xc = Zt2 - pm
                                ev, evec = torch.linalg.eigh((Xc @ Xc.T).double())
                                Vp = (Xc.T.double() @ evec[:, -K:]) / ev[-K:].clamp_min(1e-12).sqrt(); P = Xc.double() @ Vp
                                Dd = P[:len(tr)] - P[len(tr):]; W = (Dd.T @ Dd) / 2 / len(P)
                                W = 0.9 * W + 0.1 * W.trace() / K * torch.eye(K, dtype=torch.double, device=dev)
                                L = torch.linalg.inv(torch.linalg.cholesky(W)).T
                                score(f"drift_m{m}+matcher", {u: (((pj(Zte[u]) - pm).double() @ Vp) @ L).float() for u in UNITS}, te_np)
                res[eye][name] = {}
                for (var, r), v in acc.items():
                    res[eye][name].setdefault(var, {})[r] = float(v.mean()); per[f"{eye}|{name}|{var}|{r}"] = np.round(v, 4).tolist()
                x = res[eye][name]
                log(f"[{ds} {eye}] {name:32s} plain {x['plain']['cross_visit'] * 100:5.1f} | drift " + " ".join(f"m{m}={x[f'drift_m{m}']['cross_visit'] * 100:5.1f}" for m in MS)
                    + f" | within20 {x['within_m20']['cross_visit'] * 100:5.1f} pca20 {x['pca_m20']['cross_visit'] * 100:5.1f} rand50 {x['rand_m50']['cross_visit'] * 100:5.1f}"
                    + f" xdrift20 {x['xdrift_m20']['cross_visit'] * 100:5.1f} | +matcher m20 {x['drift_m20+matcher']['cross_visit'] * 100:5.1f}")
                del T_, Xu; torch.cuda.empty_cache()
        out.update(results=res, n=n, ms=MS, gallery=n // folds, status="ok")
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/v2/results", exist_ok=True)
        with open(f"/data/v2/results/{ds}_driftfix.json", "w") as f:
            json.dump({"out": out, "perperson": per}, f, default=str)
        vol.commit()
    out["perperson"] = per
    return out


@app.local_entrypoint()
def main(stage: str = "prep", only: str = "", limit: int = 0):
    import collections, pathlib
    here = pathlib.Path(__file__).parent / "results"
    if stage == "prep":
        dsubs = [r["sub"] for r in json.loads((here / "dortmund_prep.json").read_text())]
        jobs = [f"dortmund|{s}" for s in dsubs] + [f"swu|sub-{i:02d}" for i in range(1, 61)]
        if only:
            jobs = [j for j in jobs if j.split("|")[0] in only.split(",")]
        if limit:
            jobs = [j for d in ("dortmund", "swu") for j in [x for x in jobs if x.startswith(d)][:limit]]
        res = list(prep.map(jobs, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        print("prep statuses:", dict(collections.Counter(r["status"] for r in res)), flush=True)
        for r in res:
            if r["status"] not in ("ok", "cached"):
                print("   BAD", json.dumps(r)[:700], flush=True)
        print("example:", json.dumps(next((r for r in res if r["status"] == "ok"), {}))[:500], flush=True)
        print("reordered:", [(r["job"], r["reordered"]) for r in res if r.get("reordered")], flush=True)
        print("total cpu-seconds:", sum(r.get("seconds", 0) for r in res), flush=True)
        (here / f"v2_prep{'_smoke' if limit else ''}.json").write_text(json.dumps(res, indent=1, default=str))
    elif stage == "extract":
        jobs = [f"{d}|{m}" for d in RECS for m in MODELS if not only or f"{d}|{m}" in only.split(",") or d in only.split(",")]
        res = list(extract.map(jobs, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        for j, r in zip(jobs, res):
            print(j, "->", r.get("status"), r.get("seconds"), "non-finite:", r.get("non_finite"), (r.get("traceback") or r.get("error") or "")[-700:], flush=True)
        print("total gpu-seconds:", sum(r.get("seconds") or 0 for r in res), flush=True)
        (here / "v2_extract.json").write_text(json.dumps(res, indent=1, default=str))
    elif stage == "driftfix":
        for ds, r in zip(RECS, driftfix.map(list(RECS), return_exceptions=True)):
            r = r if isinstance(r, dict) else {"status": "exception", "error": repr(r)}
            print(ds, "->", r.get("status"), (r.get("traceback") or r.get("error") or "")[-800:], flush=True)
            pp = r.pop("perperson", {})
            (here / f"v2_{ds}_driftfix.json").write_text(json.dumps(r, indent=1, default=str)); (here / f"v2_{ds}_driftfix_perperson.json").write_text(json.dumps(pp))
    elif stage == "downstream":
        for ds, r in zip(RECS, downstream.map(list(RECS), return_exceptions=True)):
            r = r if isinstance(r, dict) else {"status": "exception", "error": repr(r)}
            print(ds, "->", r.get("status"), (r.get("traceback") or r.get("error") or "")[-800:], flush=True)
            (here / f"v2_{ds}_downstream.json").write_text(json.dumps(r, indent=1, default=str))
    else:
        jobs = only.split(",") if only else ["dortmund|all", "swu|all", "dortmund|clean", "swu|clean"]
        for j, r in zip(jobs, analyze.map(jobs, return_exceptions=True)):
            r = r if isinstance(r, dict) else {"status": "exception", "error": repr(r)}
            print(j, "->", r.get("status"), "n", r.get("n"), "excluded", len(r.get("excluded_people") or []), (r.get("traceback") or r.get("error") or "")[-800:], flush=True)
            tag = "_".join(p for p in j.split("|") if p not in ("feats", "lite"))
            pp = r.pop("perperson", {})
            (here / f"v2_{tag}.json").write_text(json.dumps(r, indent=1, default=str))
            (here / f"v2_{tag}_perperson.json").write_text(json.dumps(pp))
