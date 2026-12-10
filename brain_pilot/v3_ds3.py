"""Wave 3: the untouched third dataset (OpenNeuro ds007176, 45 adults, up to four visits ~7 months apart).
Everything here follows PRE_REGISTRATION.md, which was frozen before any recording of this dataset was opened.

  MODAL_PROFILE=nishxnt-97 modal run --detach v3_ds3.py --stage prep [--limit 2] | extract [--limit 2] | analyze
"""
import json
import time

import modal

app = modal.App("eeg-identity-v3-ds3")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("universal-brain", "braindecode[hub]", "huggingface_hub", "mne", "scipy", "boto3").env({"HF_HOME": "/tmp/hf"}))
BUCKET, WIN, DS = "openneuro.org", 8, "ds007176"
SES = ["V0", "V1", "V2", "V3", "V4"]
EYES = {"EC": "CE", "EO": "OE"}
FILT = {"f05_75": (0.5, 75), "f01_99": (0.1, 99.5), "f05_99": (0.5, 99.5), "f03_75": (0.3, 75)}
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (1, 45)]
MODELS = ["classical", "ubm_tiny", "ubm_base", "labram", "cbramod", "reve"]
hh = [(a, b) for a in (0, 1) for b in (0, 1)]
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=2, memory=8192, max_containers=50, retries=2)
def prep(job: str):
    import os, tempfile, traceback
    import boto3, mne, numpy as np, torch
    from botocore import UNSIGNED
    from botocore.config import Config
    from universal_brain import load_processor
    sub, sess = job.split("|"); sess = sess.split("+")
    out = f"/data/v3/{DS}/{sub}.npz"; summ = {"job": job, "status": "ok"}
    if os.path.exists(out):
        summ["status"] = "cached"; return summ
    try:
        s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED)); proc = load_processor("tiny", device="eeg")
        std = {c.upper(): c for c in mne.channels.make_standard_montage("standard_1005").ch_names}
        A, amp, chs, info, pos, notes = {}, {}, None, None, None, []
        for ses in sess:
            for eye, task in EYES.items():
                stem = f"{sub}_ses-{ses}_task-{task}_eeg"; pre = f"{DS}/{sub}/ses-{ses}/eeg/"
                with tempfile.TemporaryDirectory() as d:
                    for ext in (".vhdr", ".eeg", ".vmrk"):
                        s3.download_file(BUCKET, pre + stem + ext, os.path.join(d, stem + ext))
                    meta = json.loads(s3.get_object(Bucket=BUCKET, Key=pre + stem[:-4] + "_eeg.json")["Body"].read())
                    ct = s3.get_object(Bucket=BUCKET, Key=pre + stem[:-4] + "_channels.tsv")["Body"].read().decode("utf-8", "replace").strip().split("\n")
                    raw = mne.io.read_raw_brainvision(os.path.join(d, stem + ".vhdr"), preload=True, verbose="ERROR")
                rows = [r.split("\t") for r in ct[1:]]; eeg = [r[0] for r in rows if r[1].strip().upper() == "EEG" and r[0].upper() not in ("HEO", "VEO", "HEOG", "VEOG")]
                bad = [r[0] for r in rows if len(r) > 7 and r[7].strip().lower() == "bad"]
                if bad:
                    notes.append(f"{ses}{eye}: channels marked bad in the file (kept): {bad}")
                raw.pick(eeg); miss = [c for c in raw.ch_names if c.upper() not in std]; assert not miss, miss
                raw.rename_channels({c: std[c.upper()] for c in raw.ch_names})
                if chs is None:
                    chs = list(raw.ch_names); info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
                if list(raw.ch_names) != chs:
                    notes.append(f"{ses}{eye}: channels reordered"); raw.reorder_channels(chs)
                plf = float(meta["PowerLineFrequency"]); sf = float(raw.info["sfreq"]); dur = float(raw.times[-1])
                n = min(int((dur - 2 * WIN) // WIN), 20); h = n // 2; assert h >= 4, (ses, eye, dur)

                def wins(lo, hi):
                    r2 = raw.copy().notch_filter([f for f in (plf, 2 * plf) if f < min(hi + 5, sf / 2 - 1)], verbose="ERROR").filter(lo, hi, verbose="ERROR").resample(200, verbose="ERROR")
                    x = r2.get_data() * 1e6
                    w = np.clip(np.stack([x[:, (WIN + WIN * i) * 200:(2 * WIN + WIN * i) * 200] for i in range(n)]), -30000, 30000).astype(np.float32)[:2 * h]
                    assert np.isfinite(w).all(); return w
                w = wins(0.1, 75); A[f"uv__{ses}__{eye}"] = w.astype(np.float16)
                for hi, x in enumerate((w[:h], w[h:])):
                    dd = x.transpose(1, 0, 2).reshape(x.shape[1], -1).astype(np.float64) * 1e-6
                    dd = np.concatenate([dd, dd[:, -400:][:, ::-1]], 1)
                    while dd.shape[1] < 200 * 45:
                        dd = np.concatenate([dd, dd[:, ::-1]], 1)
                    inp = proc(mne.io.RawArray(dd, info.copy(), verbose="ERROR"), starts=[8 * j for j in range(x.shape[0])], duration=8)
                    assert inp["x"].shape == x.shape and torch.isfinite(inp["x"]).all()
                    A[f"ubm__{ses}__{eye}__h{hi}"] = inp["x"].numpy().astype(np.float16); pos = inp["channel_positions"][0].numpy().astype(np.float32)
                for tag, (lo, hi_) in FILT.items():
                    A[f"{tag}__{ses}__{eye}"] = wins(lo, hi_).astype(np.float16)
                amp[f"{ses}|{eye}"] = [float(w.std()), float(np.abs(w).max()), plf, sf, round(dur, 1), h]
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, ch_names=np.array(chs), pos=pos, amp=json.dumps(amp), sessions=np.array(sess), **A); vol.commit()
        summ.update(n_ch=len(chs), ch_names=chs, sessions=sess, amp=amp, notes=notes, seconds=round(time.time() - _T0))
    except Exception:  # noqa: BLE001
        summ["status"] = "failed"; summ["traceback"] = traceback.format_exc()[-1500:]
    print(json.dumps(summ)[:700], flush=True)
    return summ


def _randomise(model):
    import torch
    torch.manual_seed(0); owned = set()
    for m in model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters(); owned.update(id(p) for p in m.parameters(recurse=False))
    for p in model.parameters():
        if id(p) not in owned and p.dim() > 1:
            torch.nn.init.trunc_normal_(p, std=0.02)


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=32768)
def extract(job: str):
    """job = model[|limit] -> /data/v3/feats/ds007176/{model}.pt with F[eye][name] of shape [people, 5 visits, 2 halves, D] and a 'present' mask"""
    import copy, glob, os, traceback
    import mne, numpy as np, torch
    model_name = job.split("|")[0]; limit = int(job.split("|")[1]) if "|" in job else 0
    out = {"job": job, "status": "running"}
    try:
        dev = "cuda"; vol.reload()
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"/data/v3/{DS}/sub-*.npz")); subs = subs[:limit] if limit else subs; n = len(subs)
        z0 = np.load(f"/data/v3/{DS}/{subs[0]}.npz"); chs = [str(c) for c in z0["ch_names"]]; C = len(chs)
        iu = torch.triu_indices(C, C, 1, device=dev); hann = torch.hann_window(1600, device=dev); freqs = torch.fft.rfftfreq(1600, 1 / 200).to(dev)
        runs = []   # (name prefix, key prefix, per-half preprocessing, forward -> {layer: tokens [B,C,P,D]})
        if model_name.startswith("ubm"):
            from universal_brain import load_encoder
            enc = load_encoder(model_name.split("_")[1], device="eeg").to(dev).eval(); pos = torch.tensor(z0["pos"], device=dev)
            tw = copy.deepcopy(enc); _randomise(tw)
            def wrap(e):
                def fw(x):
                    t = e(x=x, channel_positions=pos[None].expand(x.shape[0], -1, -1))
                    return {"": t.reshape(x.shape[0], C, -1, t.shape[-1])}
                return fw
            runs = [(f"{model_name}_pretrained", "ubm", None, wrap(enc))] + ([(f"{model_name}_random", "ubm", None, wrap(tw))] if model_name == "ubm_base" else [])
        elif model_name != "classical":
            import braindecode.models as M
            info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
            cls, repo = {"labram": (M.Labram, "braindecode/labram-pretrained"), "cbramod": (M.CBraMod, "braindecode/cbramod-pretrained"), "reve": (M.REVE, "brain-bzh/reve-base")}[model_name]
            enc = cls.from_pretrained(repo, n_chans=C, n_times=1600, chs_info=info["chs"], sfreq=200).to(dev).eval()
            kw = {"ch_names": chs} if model_name == "labram" else {}
            sc = lambda x: x.clamp(-500, 500) / 100.0  # noqa: E731

            def zs(x):
                mu, sd = x.mean((0, 2), keepdim=True), x.std((0, 2), keepdim=True) + 1e-6
                return ((x - mu) / sd).clamp(-15, 15)
            if model_name == "reve":
                store = {}; bl = enc.transformer.layers; assert len(bl) == 22
                for k in (10, 11):
                    bl[k][0].register_forward_pre_hook(lambda m, a_, k=k: store.__setitem__(f"_b{k}", a_[0]))

                def fr(x):
                    t = enc(x, return_features=True)["tokens"]; B = x.shape[0]
                    return {"_final": t, **{k: v.float().reshape(B, C, -1, v.shape[-1]) for k, v in store.items()}}
                runs = [(f"reve_{tag}", key, zs, fr) for tag, key in (("f01_75", "uv"), ("f05_75", "f05_75"), ("f01_99", "f01_99"), ("f05_99", "f05_99"))]
            elif model_name == "cbramod":
                f1 = lambda x: {"": enc(x, return_features=True)["tokens"]}  # noqa: E731
                runs = [("cbramod_pretrained", "f03_75", sc, f1), ("cbramod_f01_75", "uv", sc, f1)]
            else:
                tw = copy.deepcopy(enc); _randomise(tw)
                runs = [("labram_pretrained", "uv", sc, lambda x: {"": enc(x, return_features=True, **kw)["tokens"]}), ("labram_random", "uv", sc, lambda x: {"": tw(x, return_features=True, **kw)["tokens"]})]

        def classical(x, tag):
            f = {}; X = torch.fft.rfft(x, dim=-1); pw = X.abs() ** 2
            f[f"band_power_{tag}"] = torch.log(torch.stack([pw[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in BANDS[:5]], -1).mean(0) + 1e-12).flatten()
            cs = []
            for lo, hi in BANDS:
                xb = torch.fft.irfft(X * ((freqs >= lo) & (freqs < hi)), n=1600, dim=-1); xb = xb - xb.mean(-1, keepdim=True); xb = xb / (xb.norm(dim=-1, keepdim=True) + 1e-8)
                cs.append(torch.atanh((xb @ xb.transpose(1, 2)).clamp(-0.999, 0.999)).mean(0)[iu[0], iu[1]])
            f[f"connectivity_{tag}"] = torch.nan_to_num(torch.cat(cs))
            Xh = torch.fft.rfft(x * hann, dim=-1); coh = []
            for lo, hi in ((8, 13), (13, 30)):
                Xb = Xh[..., (freqs >= lo) & (freqs < hi)]; S = torch.einsum("ncf,ndf->cd", Xb, Xb.conj()); dg = S.diagonal().real.clamp_min(1e-12).sqrt()
                coh.append((S / (dg[:, None] * dg[None, :]))[iu[0], iu[1]])
            c = torch.cat(coh); f[f"coh_complex_{tag}"] = torch.cat([c.real, c.imag])
            return f
        F = {e: {} for e in EYES}; present = torch.zeros(n, len(SES), dtype=torch.bool); amp = torch.zeros(n, len(SES), 2)
        for i, sub in enumerate(subs):
            z = np.load(f"/data/v3/{DS}/{sub}.npz"); assert [str(c) for c in z["ch_names"]] == chs, sub
            a = json.loads(str(z["amp"]))
            for ses in [str(s) for s in z["sessions"]]:
                si = SES.index(ses); present[i, si] = True
                for ei, eye in enumerate(EYES):
                    amp[i, si, ei] = a[f"{ses}|{eye}"][0]
                    for hi in (0, 1):
                        f = {}
                        if model_name == "classical":
                            w = z[f"uv__{ses}__{eye}"]; h = w.shape[0] // 2; x = torch.tensor(w[hi * h:(hi + 1) * h].astype(np.float32)).to(dev)
                            f.update(classical(x, "orig")); f.update(classical(x - x.mean(1, keepdim=True), "car"))
                        else:
                            with torch.no_grad():
                                for pref, key, pre, fwd in runs:
                                    if key == "ubm":
                                        x = torch.tensor(z[f"ubm__{ses}__{eye}__h{hi}"].astype(np.float32)).to(dev)
                                    else:
                                        w = z[f"{key}__{ses}__{eye}"]; h = w.shape[0] // 2; x = pre(torch.tensor(w[hi * h:(hi + 1) * h].astype(np.float32)).to(dev))
                                    parts = {}
                                    for s in range(0, x.shape[0], 8):
                                        for lay, t in fwd(x[s:s + 8]).items():
                                            parts.setdefault(lay, []).append(t.float())
                                    for lay, p in parts.items():
                                        t = torch.cat(p); f[f"{pref}{lay}_perchannel"] = t.mean((0, 2)).flatten(); f[f"{pref}{lay}_mean"] = t.mean((0, 1, 2))
                        for name, v in f.items():
                            if name not in F[eye]:
                                F[eye][name] = torch.zeros(n, len(SES), 2, v.shape[0])
                            F[eye][name][i, si, hi] = v.float().cpu()
        bad = [f"{e}/{k}" for e in F for k, v in F[e].items() if not torch.isfinite(v).all()]
        dst = f"/data/v3/feats{'_smoke' if limit else ''}/{DS}"; os.makedirs(dst, exist_ok=True)
        torch.save({"subs": subs, "F": F, "present": present, "amp": amp}, f"{dst}/{model_name}.pt"); vol.commit()
        out.update(status="ok", non_finite=bad, dims={k: int(v.shape[-1]) for k, v in F["EC"].items()}, n=n, visits=present.sum(1).tolist(), amp_mean=float(amp[present].mean()), seconds=round(time.time() - _T0))
        log(job, "saved", out["dims"], "non-finite", bad)
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", job, out["traceback"])
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=32768)
def analyze(job: str = "A|EC"):
    """The pre-registered analysis, one design and eye condition per call (job = "A|EC"): Design A (39 multi-visit people, 4 folds x 10)
    or Design C (24 complete people, 2 folds x 20). Each visit pair is scored once and counted in every rung it belongs to."""
    import glob, os, traceback
    import numpy as np, torch
    the_design, the_eye = job.split("|")[:2]; mode = job.split("|")[2] if job.count("|") > 1 else ""; out = {"status": "running", "job": job}; per = {}
    # mode "" = the pre-registered run. "fusion" = only the two fused fingerprints (adds the fusion error rates). "hp05" = exploratory 0.5 Hz fairness check.
    try:
        dev = "cuda"; vol.reload(); F, subs, present = {e: {} for e in EYES}, None, None
        for f in sorted(glob.glob(f"/data/v3/feats{'_hp05' if mode == 'hp05' else ''}/{DS}/*.pt")):
            d = torch.load(f); assert subs is None or subs == d["subs"]; subs = d["subs"]; present = d["present"].numpy()
            for e in EYES:
                F[e].update(d["F"][e])
        n = len(subs); nv = present.sum(1); multi = np.where(nv >= 2)[0]; single = np.where(nv == 1)[0]; complete = np.where(present[:, :4].all(1))[0]
        assert present[multi][:, :2].all(), "every multi-visit person should have V0 and V1"
        out.update(n=n, n_multi=len(multi), n_single=len(single), n_complete=len(complete), subs=subs, present=present.astype(int).tolist())
        names = sorted(F["EC"]); M = 20
        PAIRS = [(a, b) for a in range(5) for b in range(a + 1, 5)]
        RUNGS = {"within_recording": [(s, s) for s in range(5)], "gap_1": [p for p in PAIRS if p[1] - p[0] == 1], "gap_2": [p for p in PAIRS if p[1] - p[0] == 2], "gap_3": [p for p in PAIRS if p[1] - p[0] == 3],
                 "all_cross_visit": PAIRS, "future": [p for p in PAIRS if p[1] >= 2]}
        FUSE = ("ubm_base_f05_75_perchannel", "coh_complex_car_f05") if mode == "hp05" else ("ubm_base_pretrained_perchannel", "coh_complex_car"); FV = ("plain", "pca_m20", "nap_fwd_m20")
        names = [n_ for n_ in names if n_ in FUSE] if mode == "fusion" else names
        log("people", n, "multi", len(multi), "single", len(single), "complete", len(complete), "fingerprints", len(names))
        nrm = torch.nn.functional.normalize

        def top(Dm, m):
            m = min(m, Dm.shape[0] - 1); ev, evec = torch.linalg.eigh((Dm @ Dm.T).double())
            return ((Dm.double().T @ evec[:, -m:]) / ev[-m:].clamp_min(1e-12).sqrt()).float()

        def metrics(g, i):
            g, i = g.flatten(), i.flatten(); s = torch.cat([g, i]); lab = torch.cat([torch.ones_like(g), torch.zeros_like(i)]); o = torch.argsort(s, descending=True); lb = lab[o]
            tpr = torch.cat([lb.new_zeros(1), lb.cumsum(0) / len(g)]); fpr = torch.cat([lb.new_zeros(1), (1 - lb).cumsum(0) / len(i)]); j = ((1 - tpr) - fpr).abs().argmin()
            return float(((1 - tpr[j]) + fpr[j]) / 2), float(torch.trapz(tpr, fpr))

        def splits(design):
            if design == "A":
                for rep in range(10):
                    perm = np.random.default_rng(100 + rep).permutation(multi)
                    for f_ in range(4):
                        te = np.sort(perm[f_::4]); yield rep, f_, te, np.sort(np.setdiff1d(multi, te)), single
            else:
                for rep in range(20):
                    perm = np.random.default_rng(200 + rep).permutation(complete)
                    for f_ in range(2):
                        te = np.sort(perm[f_::2]); yield rep, f_, te, np.sort(np.setdiff1d(multi, te)), single
        res = {}; fus = {}
        for design in (the_design,):
            res[design] = {}
            for eye in (the_eye,):
                res[design][eye] = {}
                for name in names:
                    T_ = F[eye][name].to(dev); ACC = {}; EER = {}
                    for rep, f_, te, trm, trs in splits(design):
                        trall = np.concatenate([trm, trs]); K = min(100, len(trm) - 2)
                        for h in (0, 1):
                            Xtr = torch.cat([T_[trall, 0, 0], T_[trall, 0, 1]]); keep = Xtr.std(0) > 1e-6; mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
                            Z = (T_[:, :, :, keep] - mu) / sd      # [n, 5, 2, D]; rows of absent visits are never used
                            TF = {"plain": lambda X: X}
                            v0 = Z[trall, 0].mean(1); Vp = top(v0 - v0.mean(0), M); TF["pca_m20"] = lambda X, V=Vp: X - (X @ V) @ V.T
                            Vw = top(Z[trm, 0, 1] - Z[trm, 0, 0], M); TF["within_m20"] = lambda X, V=Vw: X - (X @ V) @ V.T
                            Vn = top(Z[trm, 1, h] - Z[trm, 0, h], M); TF["nap_fwd_m20"] = lambda X, V=Vn: X - (X @ V) @ V.T
                            for cond, (ua, ub) in (("within", ((0, 0), (0, 1))), ("cross", ((0, h), (1, h)))):
                                A_, B_ = Z[trm, ua[0], ua[1]], Z[trm, ub[0], ub[1]]; Zc = torch.cat([A_, B_]); pm = Zc.mean(0); Xc = Zc - pm
                                ev, evec = torch.linalg.eigh((Xc @ Xc.T).double()); Vk = (Xc.T.double() @ evec[:, -K:]) / ev[-K:].clamp_min(1e-12).sqrt(); P = Xc.double() @ Vk
                                Dd = P[:len(trm)] - P[len(trm):]; W = (Dd.T @ Dd) / 2 / len(P); W = 0.9 * W + 0.1 * W.trace() / K * torch.eye(K, dtype=torch.double, device=dev)
                                L = torch.linalg.inv(torch.linalg.cholesky(W)).T; TF[f"{cond}|wccn"] = lambda X, pm=pm, Vk=Vk, L=L: ((X - pm).double() @ Vk @ L).float()
                                Ds = (A_ - B_).double() / (2 * np.sqrt(len(trm))); ev, Q = torch.linalg.eigh(Ds @ Ds.T); ok = ev > ev.max() * 1e-10; ev, Q = ev[ok], Q[:, ok]
                                U = (Ds.T @ Q / ev.sqrt()).float(); s0 = ev.sum() / len(ev); coef = (1 - torch.sqrt(0.1 * s0 / (0.9 * ev + 0.1 * s0))).float()
                                TF[f"{cond}|amb_r0.1"] = lambda X, U=U, coef=coef: X - ((X @ U) * coef) @ U.T
                            for var, Tf in TF.items():
                                Zn = nrm(Tf(Z.reshape(-1, Z.shape[-1])).float(), dim=1).reshape(n, 5, 2, -1)
                                keepsim = design == "A" and name in FUSE and var in FV
                                G = {r_: [] for r_ in RUNGS}; I = {r_: [] for r_ in RUNGS}
                                for a, b in RUNGS["within_recording"] + PAIRS:
                                    if design == "C" and b > 3:
                                        continue
                                    rungs = [r_ for r_, ps in RUNGS.items() if (a, b) in ps and not (design == "C" and r_ not in ("gap_1", "gap_2", "gap_3", "within_recording"))]
                                    idx = te[present[te, a] & present[te, b]]
                                    if not rungs or len(idx) < 5:
                                        continue
                                    for h1, h2 in ([(0, 1)] if a == b else hh):
                                        sim = Zn[idx, a, h1] @ Zn[idx, b, h2].T; dg = sim.diag(); k = len(idx)
                                        rk = (sim > dg[:, None]).sum(1); ck = (sim > dg[None, :]).sum(0)
                                        c1 = ((rk == 0).float() + (ck == 0).float()).cpu().numpy() / 2; c5 = ((rk < 5).float() + (ck < 5).float()).cpu().numpy() / 2
                                        imp = sim[~torch.eye(k, dtype=torch.bool, device=dev)]
                                        for rung in rungs:
                                            acc = ACC.setdefault((var, rung), np.zeros((3, n))); acc[0][idx] += c1; acc[1][idx] += c5; acc[2][idx] += 1
                                            G[rung].append(dg); I[rung].append(imp)
                                        if keepsim and a != b:
                                            tix = trm[present[trm, a] & present[trm, b]]; st = Zn[tix, a, h1] @ Zn[tix, b, h2].T
                                            fus[(eye, name, var, rep, f_, h, a, b, h1, h2)] = ((sim - st.mean()) / st.std(), idx)
                                for rung in RUNGS:
                                    if G[rung]:
                                        EER.setdefault((var, rung), []).append(metrics(torch.cat(G[rung]), torch.cat(I[rung])))
                    res[design][eye][name] = {}
                    for (var, rung), a in ACC.items():
                        ok = a[2] > 0; r1 = np.where(ok, a[0] / np.maximum(a[2], 1), np.nan); r5 = np.where(ok, a[1] / np.maximum(a[2], 1), np.nan); m_ = np.array(EER[(var, rung)]).mean(0)
                        res[design][eye][name].setdefault(var, {})[rung] = {"r1": float(np.nanmean(r1)), "r5": float(np.nanmean(r5)), "eer": float(m_[0]), "auc": float(m_[1]), "n_people": int(ok.sum())}
                        per[f"{design}|{eye}|{name}|{var}|{rung}"] = [None if np.isnan(v) else round(float(v), 4) for v in r1]
                    x = res[design][eye][name]; c = lambda v, r: f"{x[v][r]['r1'] * 100:5.1f}" if v in x and r in x[v] else "  -  "  # noqa: E731
                    if design == "A":
                        log(f"[A {eye}] {name:34s} within-rec {c('plain', 'within_recording')} | all-xv plain {c('plain', 'all_cross_visit')} wi|wccn {c('within|wccn', 'all_cross_visit')} x|wccn {c('cross|wccn', 'all_cross_visit')} pca20 {c('pca_m20', 'all_cross_visit')}"
                            f" | future plain {c('plain', 'future')} nap {c('nap_fwd_m20', 'future')} | gaps {c('plain', 'gap_1')}/{c('plain', 'gap_2')}/{c('plain', 'gap_3')}")
                    else:
                        log(f"[C {eye}] {name:34s} plain gaps 1/2/3: {c('plain', 'gap_1')}/{c('plain', 'gap_2')}/{c('plain', 'gap_3')} | pca20 {c('pca_m20', 'gap_1')}/{c('pca_m20', 'gap_2')}/{c('pca_m20', 'gap_3')}")
                    del T_; torch.cuda.empty_cache()
        # 50/50 fusion of standardised similarities (Design A)
        for eye in ((the_eye,) if the_design == "A" else ()):
            res["A"][eye]["fusion"] = {}
            for var in FV:
                ACC = {}; GI = {}
                for key, (zA, idx) in fus.items():
                    if key[0] != eye or key[1] != FUSE[0] or key[2] != var:
                        continue
                    zB, idx2 = fus[(eye, FUSE[1]) + key[2:]]; assert np.array_equal(idx, idx2); a, b = key[6], key[7]
                    for lab, sim in (("fuse2", 0.5 * zA + 0.5 * zB), ("ubm_alone", zA), ("coh_alone", zB)):
                        dg = sim.diag(); c = (((sim > dg[:, None]).sum(1) == 0).float() + ((sim > dg[None, :]).sum(0) == 0).float()).cpu().numpy() / 2
                        imp = sim[~torch.eye(len(idx), dtype=torch.bool, device=dev)]
                        for rung, pairs in RUNGS.items():
                            if (a, b) in pairs:
                                acc = ACC.setdefault((lab, rung), np.zeros((2, n))); acc[0][idx] += c; acc[1][idx] += 1
                                g_ = GI.setdefault((lab, rung, key[3], key[4], key[5]), ([], [])); g_[0].append(dg); g_[1].append(imp)
                EF = {}     # error rates on the standardised similarities, pooled within each split (repeat, fold, half) as for the single methods
                for (lab, rung, *_), (g_, i_) in GI.items():
                    EF.setdefault((lab, rung), []).append(metrics(torch.cat(g_), torch.cat(i_)))
                for (lab, rung), a in ACC.items():
                    ok = a[1] > 0; r1 = np.where(ok, a[0] / np.maximum(a[1], 1), np.nan); m_ = np.array(EF[(lab, rung)]).mean(0)
                    res["A"][eye]["fusion"].setdefault(f"{lab}|{var}", {})[rung] = {"r1": float(np.nanmean(r1)), "eer": float(m_[0]), "auc": float(m_[1]), "n_people": int(ok.sum())}
                    per[f"A|{eye}|fusion|{lab}|{var}|{rung}"] = [None if np.isnan(v) else round(float(v), 4) for v in r1]
                x = res["A"][eye]["fusion"]
                log(f"[A {eye}] fusion {var:12s} all-xv r1 (eer): " + " ".join(f"{l} {x[f'{l}|{var}']['all_cross_visit']['r1'] * 100:5.1f} ({x[f'{l}|{var}']['all_cross_visit']['eer'] * 100:4.1f})" for l in ("ubm_alone", "coh_alone", "fuse2")))
        out.update(results=res, status="ok")
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/v3/results", exist_ok=True)
        with open(f"/data/v3/results/{DS}_analysis_{the_design}_{the_eye}{'_' + mode if mode else ''}.json", "w") as f:
            json.dump({"out": out, "perperson": per}, f, default=str)
        vol.commit()
    out["perperson"] = per; out["seconds"] = round(time.time() - _T0)
    return out


@app.local_entrypoint()
def main(stage: str, limit: int = 0):
    import collections, pathlib
    here = pathlib.Path(__file__).parent / "results"; sm = "_smoke" if limit else ""
    if stage == "prep":
        ss = json.loads((here / "v3_ds007176_sessions.json").read_text())
        jobs = [f"{s}|" + "+".join(sorted(k[4:] for k in v)) for s, v in sorted(ss.items())]
        if limit:
            jobs = [j for j in jobs if j.count("+") >= 3][:limit]
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in prep.map(jobs, return_exceptions=True)]
        print("prep statuses:", dict(collections.Counter(r["status"] for r in res)), "cpu-seconds:", sum(r.get("seconds", 0) for r in res), flush=True)
        for r in res:
            if r["status"] not in ("ok", "cached"):
                print("   BAD", json.dumps(r)[:1200], flush=True)
            if r.get("notes"):
                print("   NOTE", r["job"], r["notes"], flush=True)
        ok = [r for r in res if r["status"] == "ok"]
        if ok:
            print("example:", ok[0]["job"], ok[0]["n_ch"], ok[0]["ch_names"], json.dumps(ok[0]["amp"])[:600], flush=True)
            print("amplitude (SD, microvolts) over recordings: min/median/max", [round(float(v), 1) for v in __import__("numpy").percentile([a[0] for r in ok for a in r["amp"].values()], [0, 50, 100])], flush=True)
        (here / f"v3_ds007176_prep{sm}.json").write_text(json.dumps(res, indent=1, default=str))
    elif stage == "extract":
        jobs = [m + (f"|{limit}" if limit else "") for m in MODELS]
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in extract.map(jobs, return_exceptions=True)]
        for j, r in zip(jobs, res):
            print(j, "->", r.get("status"), "n", r.get("n"), "s", r.get("seconds"), "non-finite:", r.get("non_finite"), r.get("dims"), (r.get("traceback") or r.get("error") or "")[-1200:], flush=True)
        print("gpu-seconds:", sum(r.get("seconds") or 0 for r in res), flush=True)
        (here / f"v3_ds007176_extract{sm}.json").write_text(json.dumps(res, indent=1, default=str))
    elif stage in ("fusion", "hp05"):   # extra runs that never touch the pre-registered result files
        jobs = [f"A|EC|{stage}", f"A|EO|{stage}"]; merged = {"results": {"A": {}}}; pp = {}
        for j, r in zip(jobs, analyze.map(jobs, return_exceptions=True)):
            r = r if isinstance(r, dict) else {"status": "exception", "traceback": repr(r)}
            print("analyze", j, "->", r.get("status"), "seconds", r.get("seconds"), (r.get("traceback") or "")[-1500:], flush=True)
            if r.get("status") == "ok":
                pp.update(r.pop("perperson", {})); e_ = j.split("|")[1]; merged["results"]["A"][e_] = r["results"]["A"][e_]; merged.update({k: v for k, v in r.items() if k not in ("results", "job", "seconds")})
        (here / f"v3_ds007176_{stage}.json").write_text(json.dumps(merged, indent=1, default=str)); (here / f"v3_ds007176_{stage}_perperson.json").write_text(json.dumps(pp))
    else:
        jobs = ["A|EC", "A|EO", "C|EC", "C|EO"]; merged = None; pp = {}
        for j, r in zip(jobs, analyze.map(jobs, return_exceptions=True)):
            r = r if isinstance(r, dict) else {"status": "exception", "traceback": repr(r)}
            print("analyze", j, "->", r.get("status"), "seconds", r.get("seconds"), (r.get("traceback") or "")[-1500:], flush=True)
            if r.get("status") != "ok":
                continue
            pp.update(r.pop("perperson", {})); d_, e_ = j.split("|")
            if merged is None:
                merged = {k: v for k, v in r.items() if k not in ("results", "job", "seconds")}; merged["results"] = {}
            merged["results"].setdefault(d_, {})[e_] = r["results"][d_][e_]
        if merged is not None and all(d_ in merged["results"] and e_ in merged["results"][d_] for d_ in "AC" for e_ in ("EC", "EO")):
            (here / "v3_ds007176_analysis.json").write_text(json.dumps(merged, indent=1, default=str)); (here / "v3_ds007176_analysis_perperson.json").write_text(json.dumps(pp))
            print("analysis complete: all four parts merged", flush=True)
        else:
            print("analysis INCOMPLETE: finished parts are on the volume as v3/results/ds007176_analysis_<design>_<eye>.json", flush=True)
