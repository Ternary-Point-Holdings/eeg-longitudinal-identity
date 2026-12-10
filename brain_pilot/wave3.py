"""Wave 3 experiments on the v2 data (nishxnt-97 workspace). Each stage saves to /data/v2 and returns a compact summary.

  --stage revefilt      REVE with its published band-pass (0.5-99.5 Hz) and common average reference, 60-person dataset
  --stage layers        every transformer block of every model: averaged read-out for all, per-electrode for four depths
  --stage tasksprep / tasksfeat / tasks    the three cognitive tasks of the 60-person dataset: cross-task identity, state decoding
  --stage perturb       realistic recording perturbations on one recording (reference noise, bridged / bad electrodes, spectral tilt)
"""
import json
import time

import modal

app = modal.App("eeg-identity-wave3")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("universal-brain", "braindecode[hub]", "huggingface_hub", "mne", "scipy", "boto3").env({"HF_HOME": "/tmp/hf"}))
BUCKET, WIN = "openneuro.org", 8
CANON = "Fp1 AF3 AF7 Fz F1 F3 F5 F7 FC1 FC3 FC5 FT7 Cz C1 C3 C5 T7 CP1 CP3 CP5 TP7 TP9 Pz P1 P3 P5 P7 PO3 PO7 Oz O1 Fpz Fp2 AF4 AF8 F2 F4 F6 F8 FC2 FC4 FC6 FT8 C2 C4 C6 T8 CPz CP2 CP4 CP6 TP8 TP10 P2 P4 P6 P8 POz PO4 PO8 O2".split()
DCANON = "Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 Pz P4 P8 PO9 O1 Oz O2 PO10 AF7 AF3 AF4 AF8 F5 F1 F2 F6 FT9 FT7 FC3 FC4 FT8 FT10 C5 C1 C2 C6 TP7 CP3 CPz CP4 TP8 P5 P1 P2 P6 PO7 PO3 POz PO4 PO8".split()
RECS = {"dortmund": ["1pre", "1post", "2pre", "2post"], "swu": ["1", "2", "3"]}
TASKS = {"MEM": "memory", "MUS": "music", "MATH": "mathematic"}
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (1, 45)]
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


def _swu_raw(s3, sub, rec, task, d):
    import os
    import mne
    stem = f"{sub}_ses-session{rec}_task-{task}_eeg"
    for ext in (".vhdr", ".eeg", ".vmrk"):
        s3.download_file(BUCKET, f"ds004148/{sub}/ses-session{rec}/eeg/{stem}{ext}", os.path.join(d, stem + ext))
    raw = mne.io.read_raw_brainvision(os.path.join(d, stem + ".vhdr"), preload=True, verbose="ERROR")
    up = {c.upper(): c for c in raw.ch_names}
    raw.rename_channels({up[c.upper()]: c for c in CANON if up[c.upper()] != c})
    raw.pick(CANON); raw.reorder_channels(CANON)
    return raw


def _windows(raw, lo, hi, cap=20):
    import numpy as np
    n = min(int((raw.times[-1] - 2 * WIN) // WIN), cap)
    raw.notch_filter(50, verbose="ERROR").filter(lo, hi, verbose="ERROR").resample(200, verbose="ERROR")
    x = raw.get_data() * 1e6
    w = np.clip(np.stack([x[:, (WIN + WIN * i) * 200:(2 * WIN + WIN * i) * 200] for i in range(n)]), -30000, 30000).astype(np.float32)
    return w[:2 * (n // 2)]


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=2, memory=10240, max_containers=60, retries=2)
def prep_extra(job: str):
    """kind=revefilt: rest recordings at 0.5-99.5 Hz. kind=tasks: the three cognitive tasks at 0.1-75 Hz + per-half Universal Brain input."""
    import os, tempfile, traceback
    import boto3, mne, numpy as np, torch
    from botocore import UNSIGNED
    from botocore.config import Config
    kind, sub = job.split("|")
    out = f"/data/v2/swu_{kind}/{sub}.npz" if kind != "drevefilt" else f"/data/v2/dortmund_revefilt/{sub}.npz"
    summ = {"job": job, "status": "ok"}
    if os.path.exists(out):
        summ["status"] = "cached"; return summ
    try:
        s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED)); A = {}
        if kind == "drevefilt":   # larger dataset, REVE's published band-pass; same windows as v2.py prep
            ref = np.load(f"/data/v2/dortmund/{sub}.npz")
            for rec in RECS["dortmund"]:
                for eye, task in (("EC", "EyesClosed"), ("EO", "EyesOpen")):
                    with tempfile.TemporaryDirectory() as d:
                        name = f"{sub}_ses-{rec[0]}_task-{task}_acq-{rec[1:]}_eeg.edf"; p = os.path.join(d, name)
                        s3.download_file(BUCKET, f"ds005385/{sub}/ses-{rec[0]}/eeg/{name}", p)
                        raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR")
                    raw.pick([c for c in raw.ch_names if c != "Status"])
                    if list(raw.ch_names) != DCANON:
                        summ.setdefault("reordered", []).append(f"{rec}{eye}"); raw.reorder_channels(DCANON)
                    w = _windows(raw, 0.5, 99.5, cap=10 ** 6)
                    assert list(raw.ch_names) == DCANON and w.shape == ref[f"uv__{rec}__{eye}"].shape, (rec, eye, w.shape)
                    A[f"uv__{rec}__{eye}"] = w.astype(np.float16)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez(out, ch_names=np.array(DCANON), **A); vol.commit()
            print(json.dumps(summ)[:500], flush=True)
            return summ
        info = mne.create_info(CANON, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
        if kind == "tasks":
            from universal_brain import load_processor
            proc = load_processor("tiny", device="eeg")
        pos = None
        for rec in RECS["swu"]:
            conds = [("EC", "eyesclosed"), ("EO", "eyesopen")] if kind == "revefilt" else list(TASKS.items())
            for tag, task in conds:
                with tempfile.TemporaryDirectory() as d:
                    raw = _swu_raw(s3, sub, rec, task, d)
                w = _windows(raw, 0.5, 99.5) if kind == "revefilt" else _windows(raw, 0.1, 75)
                A[f"uv__{rec}__{tag}"] = w.astype(np.float16)
                if kind == "tasks":
                    h = w.shape[0] // 2
                    for hi, x in enumerate((w[:h], w[h:])):
                        dd = x.transpose(1, 0, 2).reshape(x.shape[1], -1).astype(np.float64) * 1e-6
                        dd = np.concatenate([dd, dd[:, -400:][:, ::-1]], 1)
                        while dd.shape[1] < 200 * 45:
                            dd = np.concatenate([dd, dd[:, ::-1]], 1)
                        inp = proc(mne.io.RawArray(dd, info.copy(), verbose="ERROR"), starts=[8 * j for j in range(x.shape[0])], duration=8)
                        assert inp["x"].shape == x.shape and torch.isfinite(inp["x"]).all()
                        A[f"ubm__{rec}__{tag}__h{hi}"] = inp["x"].numpy().astype(np.float16); pos = inp["channel_positions"][0].numpy().astype(np.float32)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, ch_names=np.array(CANON), **({"pos": pos} if pos is not None else {}), **A); vol.commit()
    except Exception:  # noqa: BLE001
        summ["status"] = "failed"; summ["traceback"] = traceback.format_exc()[-1000:]
    print(json.dumps(summ)[:500], flush=True)
    return summ


def _load(model_name, chs, pos_np, dev):
    """-> (module, forward(x)->tokens [B,C,P,D], preprocess(x_uv) or None)"""
    import mne, torch
    C = len(chs)
    if model_name.startswith("ubm"):
        from universal_brain import load_encoder
        enc = load_encoder(model_name.split("_")[1], device="eeg").to(dev).eval()
        pos = torch.tensor(pos_np, device=dev)

        def fwd(x):
            t = enc(x=x, channel_positions=pos[None].expand(x.shape[0], -1, -1))
            return t.view(x.shape[0], C, -1, t.shape[-1])
        return enc, fwd, None
    import braindecode.models as M
    info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
    cls, repo = {"labram": (M.Labram, "braindecode/labram-pretrained"), "cbramod": (M.CBraMod, "braindecode/cbramod-pretrained"),
                 "reve": (M.REVE, "brain-bzh/reve-base")}[model_name]
    enc = cls.from_pretrained(repo, n_chans=C, n_times=1600, chs_info=info["chs"], sfreq=200).to(dev).eval()
    kw = {"ch_names": chs} if model_name == "labram" else {}
    fwd = lambda x: enc(x, return_features=True, **kw)["tokens"]  # noqa: E731
    if model_name == "reve":
        def pre(x):
            mu, sd = x.mean((0, 2), keepdim=True), x.std((0, 2), keepdim=True) + 1e-6
            return ((x - mu) / sd).clamp(-15, 15)
    else:
        pre = lambda x: x.clamp(-500, 500) / 100.0  # noqa: E731
    return enc, fwd, pre


def _classical(x, tag, dev):
    import torch
    C = x.shape[1]
    iu = torch.triu_indices(C, C, 1, device=dev); hann = torch.hann_window(1600, device=dev); freqs = torch.fft.rfftfreq(1600, 1 / 200).to(dev)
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


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=49152)
def feats_extra(job: str):
    """kind=revefilt -> /data/v2/feats/swu/reve_offfilt.pt ; kind=tasks|<model> -> /data/v2/feats_tasks/swu/<model>.pt"""
    import glob, os, traceback
    import numpy as np, torch
    out = {"job": job, "status": "running"}
    try:
        dev = "cuda"; vol.reload()
        kind, model_name = job.split("|")
        dsn = "dortmund" if kind == "drevefilt" else "swu"
        src = "/data/v2/dortmund_revefilt" if kind == "drevefilt" else f"/data/v2/swu_{kind}"
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{src}/sub-*.npz"))
        ref = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"/data/v2/{dsn}/sub-*.npz"))
        assert subs == ref, (len(subs), len(ref))
        n = len(subs); z0 = np.load(f"/data/v2/{dsn}/{subs[0]}.npz"); chs_ = [str(c) for c in z0["ch_names"]]
        conds = ["EC", "EO"] if kind in ("revefilt", "drevefilt") else list(TASKS)
        if model_name != "classical":
            enc, fwd, pre = _load(model_name, chs_, z0["pos"], dev)
        F = {c: {} for c in conds}
        for i, sub in enumerate(subs):
            z = np.load(f"{src}/{sub}.npz"); assert [str(c) for c in z["ch_names"]] == chs_, sub
            for ri, rec in enumerate(RECS[dsn]):
                for c in conds:
                    for hi in (0, 1):
                        if model_name.startswith("ubm"):
                            x = torch.tensor(z[f"ubm__{rec}__{c}__h{hi}"].astype(np.float32)).to(dev)
                        else:
                            w = z[f"uv__{rec}__{c}"]; h = w.shape[0] // 2
                            x = torch.tensor(w[hi * h:(hi + 1) * h].astype(np.float32)).to(dev)
                        f = {}
                        if model_name == "classical":
                            f.update(_classical(x, "fcz", dev)); f.update(_classical(x - x.mean(1, keepdim=True), "car", dev))
                        else:
                            variants = {"": x} if kind == "tasks" else {"_offfilt": x, "_offfilt_car": x - x.mean(1, keepdim=True)}
                            with torch.no_grad():
                                for vtag, xv in variants.items():
                                    xi = pre(xv) if pre else xv
                                    t = torch.cat([fwd(xi[s:s + 8]) for s in range(0, xi.shape[0], 8)])
                                    f[f"{model_name}_pretrained{vtag}_perchannel"] = t.mean((0, 2)).flatten()
                                    f[f"{model_name}_pretrained{vtag}_mean"] = t.mean((0, 1, 2))
                        for name, v in f.items():
                            if name not in F[c]:
                                F[c][name] = torch.zeros(n, len(RECS[dsn]), 2, v.shape[0])
                            F[c][name][i, ri, hi] = v.float().cpu()
        dst = {"revefilt": "/data/v2/feats/swu/reve_offfilt.pt", "drevefilt": "/data/v2/feats_revefilt/dortmund/reve_offfilt.pt"}.get(kind, f"/data/v2/feats_tasks/swu/{model_name}.pt")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        payload = {"subs": subs, "F": F}
        if kind in ("revefilt", "drevefilt"):
            payload["amp"] = torch.load(f"/data/v2/feats/{dsn}/classical.pt")["amp"]
        torch.save(payload, dst); vol.commit()
        out.update(status="ok", names=sorted(F[conds[0]]), seconds=round(time.time() - _T0))
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", out["traceback"])
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=65536)
def layers(job: str):
    """Every block's output. Averaged read-out for all blocks; per-electrode for four depths when the token layout can be verified."""
    import glob, os, traceback
    import numpy as np, torch
    ds, model_name = job.split("|")
    out = {"job": job, "status": "running"}
    try:
        dev = "cuda"; vol.reload()
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"/data/v2/{ds}/sub-*.npz"))
        n, recs = len(subs), RECS[ds]
        z0 = np.load(f"/data/v2/{ds}/{subs[0]}.npz"); chs = [str(c) for c in z0["ch_names"]]; C = len(chs)
        enc, fwd, pre = _load(model_name, chs, z0["pos"], dev)
        if model_name.startswith("ubm"):
            L_ = enc.model.encoder.layers; blocks = list(L_.values()) if hasattr(L_, "values") else list(L_); picked = "model.encoder.layers"
        else:
            cands = [(nm, m) for nm, m in enc.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) >= 4 and len({type(c).__name__ for c in m}) == 1]
            log(job, "candidate block lists:", [(nm, len(m), type(m[0]).__name__) for nm, m in cands])
            picked, bl = max(cands, key=lambda t: len(t[1])); blocks = list(bl)
        out["block_list"], out["n_blocks"] = picked, len(blocks)
        store = {}
        if isinstance(blocks[0], torch.nn.ModuleList):   # REVE: each block is [attention, feed-forward]; read the stream entering each block
            hooks = [b[0].register_forward_pre_hook(lambda m, a_, k=k: store.__setitem__(k, a_[0])) for k, b in enumerate(blocks)]
            out["layer_meaning"] = "L(k) = residual stream entering block k (L01 = embeddings)"
        else:
            hooks = [b.register_forward_hook(lambda m, i, o, k=k: store.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o)) for k, b in enumerate(blocks)]
        cur = {"B": 1}

        def unpack(t):   # Universal Brain packs the whole batch into one sequence: [1, B*T, D] -> [B, T, D]
            t = t.float()
            if t.ndim == 3 and t.shape[0] == 1 and cur["B"] > 1 and t.shape[1] % cur["B"] == 0:
                t = t.reshape(cur["B"], -1, t.shape[-1])
            return t

        def get_x(z, rec, eye, hi):
            if model_name.startswith("ubm"):
                return torch.tensor(z[f"ubm__{rec}__{eye}__h{hi}"].astype(np.float32)).to(dev)
            w = z[f"uv__{rec}__{eye}"]; h = w.shape[0] // 2
            return pre(torch.tensor(w[hi * h:(hi + 1) * h].astype(np.float32)).to(dev))

        def layouts(t):  # candidate ways to see a block output as [B,C,P,D]
            c = {}
            if t.ndim == 4:
                if t.shape[1] == C:
                    c["bcpd"] = lambda t: t
                if t.shape[2] == C:
                    c["bpcd"] = lambda t: t.permute(0, 2, 1, 3)
            elif t.ndim == 3:
                e = t.shape[1] % C   # extra (class / register) tokens, at the front or at the back
                for side, cut in (("front", lambda t: t[:, e:]), ("back", lambda t: t[:, :t.shape[1] - e])):
                    c[f"cmajor_{side}{e}"] = lambda t, cut=cut: cut(t).reshape(t.shape[0], C, -1, t.shape[-1])
                    c[f"tmajor_{side}{e}"] = lambda t, cut=cut: cut(t).reshape(t.shape[0], -1, C, t.shape[-1]).permute(0, 2, 1, 3)
            return c
        xs = get_x(z0, recs[0], "EC", 0)[:2]; xp = xs.clone(); xp[:, 5] = xp[:, 5].roll(337, -1) * 1.7 + 0.3
        with torch.no_grad():
            cur["B"] = 1; solo = fwd(xs[:1]).float()
            cur["B"] = 2; both = fwd(xs).float(); a = {k: unpack(v) for k, v in store.items()}; fwd(xp); b = {k: unpack(v) for k, v in store.items()}
        out["batch_independence_rel_diff"] = float((solo[0] - both[0]).norm() / both[0].norm())
        log(job, "window alone vs in a batch, relative difference of final tokens:", out["batch_independence_rel_diff"])
        lay = {}
        for k in range(len(blocks)):
            best = None
            for nm, fn in layouts(a[k]).items():
                dch = (fn(a[k]) - fn(b[k])).float().norm(dim=-1).mean((0, 2))
                conc = float(dch[5] / dch.sum())
                if int(dch.argmax()) == 5 and (best is None or conc > best[1]):
                    best = (nm, conc, fn)
            lay[k] = best
        out["layouts"] = {k: (v[0], round(v[1], 3)) if v else None for k, v in lay.items()}
        out["shapes"] = {k: list(a[k].shape) for k in a}
        log(job, "blocks", len(blocks), "from", picked, "| shapes", out["shapes"][0], "| layouts", out["layouts"])
        nb = len(blocks); deep = sorted({max(0, nb // 4 - 1), nb // 2 - 1, (3 * nb) // 4 - 1, nb - 1})
        F = {}
        for i, sub in enumerate(subs):
            z = np.load(f"/data/v2/{ds}/{sub}.npz")
            for ri, rec in enumerate(recs):
                for hi in (0, 1):
                    x = get_x(z, rec, "EC", hi); acc = {}
                    with torch.no_grad():
                        for s in range(0, x.shape[0], 8):
                            cur["B"] = x[s:s + 8].shape[0]; fwd(x[s:s + 8])
                            for k in range(nb):
                                t = unpack(store[k]); w = t.shape[0]
                                acc.setdefault(f"{model_name}_L{k + 1:02d}_mean", []).append((t.reshape(w, -1, t.shape[-1]).mean(1).sum(0), w))
                                if k in deep and lay[k]:
                                    acc.setdefault(f"{model_name}_L{k + 1:02d}_perchannel", []).append((lay[k][2](t).mean(2).sum(0).flatten(), w))
                    for name, parts in acc.items():
                        v = sum(p[0] for p in parts) / sum(p[1] for p in parts)
                        if name not in F:
                            F[name] = torch.zeros(n, len(recs), 2, v.shape[0])
                        F[name][i, ri, hi] = v.cpu()
            if (i + 1) % 50 == 0:
                log(job, i + 1, "/", n)
        for h_ in hooks:
            h_.remove()
        os.makedirs(f"/data/v2/feats_layers/{ds}", exist_ok=True)
        amp = torch.load(f"/data/v2/feats/{ds}/classical.pt")["amp"]
        torch.save({"subs": subs, "F": {"EC": F}, "amp": amp}, f"/data/v2/feats_layers/{ds}/{model_name}.pt"); vol.commit()
        out.update(status="ok", names=sorted(F), seconds=round(time.time() - _T0))
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", job, out["traceback"])
    return out


def _wccn(Ztr, y, K, shrink=0.1):
    import torch
    mu = Ztr.mean(0); Xc = Ztr - mu
    ev, evec = torch.linalg.eigh((Xc @ Xc.T).double())
    V = (Xc.T.double() @ evec[:, -K:]) / ev[-K:].clamp_min(1e-12).sqrt()
    P = Xc.double() @ V
    W = torch.zeros(K, K, dtype=torch.double, device=Ztr.device)
    for c in y.unique():
        Pc = P[y == c]; Pc = Pc - Pc.mean(0); W += Pc.T @ Pc
    W = W / len(P); W = (1 - shrink) * W + shrink * W.trace() / K * torch.eye(K, dtype=torch.double, device=Ztr.device)
    L = torch.linalg.inv(torch.linalg.cholesky(W)).T
    return lambda X: (((X - mu).double() @ V) @ L).float()


def _top1(q, g_):
    import torch
    sim = torch.nn.functional.normalize(q, dim=1) @ torch.nn.functional.normalize(g_, dim=1).T
    return ((sim > sim.diag()[:, None]).sum(1) == 0).float()


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=65536)
def tasks(_: int = 0):
    """60-person dataset, five conditions (rest eyes closed / open, memory, music, mental arithmetic), three sessions."""
    import glob, os, traceback
    import numpy as np, torch
    out = {"status": "running"}
    try:
        dev = "cuda"; vol.reload()
        F, subs = {}, None
        for f in sorted(glob.glob("/data/v2/feats_tasks/swu/*.pt")):
            d = torch.load(f); subs = d["subs"]
            rest = torch.load(f"/data/v2/feats/swu/{os.path.basename(f)}"); assert rest["subs"] == subs
            for name in d["F"]["MEM"]:
                F[name] = {**{t: d["F"][t][name] for t in TASKS}, "EC": rest["F"]["EC"][name], "EO": rest["F"]["EO"][name]}
        n = len(subs); names = sorted(F); CONDS5 = ["EC", "EO", "MEM", "MUS", "MATH"]
        reps, folds = 5, 4; ntr = n - (n + folds - 1) // folds; K = min(100, ntr - 2)
        TR = {"within": lambda h: [("EC", 0, 0), ("EC", 0, 1)], "same_day": lambda h: [("EC", 0, h), ("EC", 1, h)],
              "five_conditions_one_session": lambda h: [(c, 0, h) for c in CONDS5], "cross_visit": lambda h: [("EC", 0, h), ("EC", 2, h)]}
        hh = [(a, b) for a in (0, 1) for b in (0, 1)]
        RUNGS = {"rest_cross_visit": [(("EC", s, a), ("EC", 2, b)) for s in (0, 1) for a, b in hh],
                 "rest_vs_task_same_session": [(("EC", s, a), (t, s, b)) for s in (0, 1, 2) for t in TASKS for a, b in hh],
                 "rest_vs_task_cross_visit": [(("EC", s, a), (t, 2, b)) for s in (0, 1) for t in TASKS for a, b in hh] + [((t, s, a), ("EC", 2, b)) for s in (0, 1) for t in TASKS for a, b in hh],
                 "same_task_cross_visit": [((t, s, a), (t, 2, b)) for s in (0, 1) for t in TASKS for a, b in hh]}
        UN = [(c, s, h) for c in CONDS5 for s in (0, 1, 2) for h in (0, 1)]
        res, per, dec = {}, {}, {}
        for name in names:
            Xu = {u: F[name][u[0]][:, u[1], u[2]].to(dev) for u in UN}
            acc = {}; dacc = {}
            for rep in range(reps):
                perm = np.random.default_rng(100 + rep).permutation(n)
                for f_ in range(folds):
                    te_np = np.sort(perm[f_::folds]); te = torch.tensor(te_np, device=dev); tr = torch.tensor(np.sort(np.setdiff1d(perm, te_np)), device=dev)
                    for h in (0, 1):
                        for cond in ("plain",) + tuple(TR):
                            tu = TR["within" if cond == "plain" else cond](h)
                            Xtr = torch.cat([Xu[u][tr] for u in tu]); keep = Xtr.std(0) > 1e-6
                            mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0); zf = lambda X: (X[:, keep] - mu) / sd  # noqa: E731
                            T = (lambda X: X) if cond == "plain" else _wccn(zf(Xtr), torch.cat([tr for _ in tu]), K)
                            Zt = {u: T(zf(Xu[u][te])) for u in UN}
                            for r, pairs in RUNGS.items():
                                cc = sum(_top1(Zt[a], Zt[b]) + _top1(Zt[b], Zt[a]) for a, b in pairs)
                                acc.setdefault((cond, r), np.zeros(n))[te_np] += cc.cpu().numpy() / (2 * len(pairs) * reps * 2)
                    # five-way state decoding, trained on session 1 of training people
                    Xref = torch.cat([Xu[(c, 0, 0)][tr] for c in CONDS5]); keep = Xref.std(0) > 1e-6; mu, sd = Xref[:, keep].mean(0), Xref[:, keep].std(0)
                    Z = {u: ((Xu[u][:, keep] - mu) / sd).double() for u in UN}
                    Dm = (Z[("EC", 1, 0)][tr] + Z[("EC", 1, 1)][tr] - Z[("EC", 0, 0)][tr] - Z[("EC", 0, 1)][tr]) / 2
                    ev, evec = torch.linalg.eigh(Dm @ Dm.T); V5 = (Dm.T @ evec[:, -5:]) / ev[-5:].clamp_min(1e-12).sqrt()
                    treat = {"raw": lambda u, idx: Z[u][idx], "drift5": lambda u, idx: Z[u][idx] - (Z[u][idx] @ V5) @ V5.T,
                             "bc": lambda u, idx: Z[u][idx] - torch.stack([Z[(c, u[1], u[2])][tr] for c in CONDS5]).mean((0, 1))}
                    for tn, g in treat.items():
                        Xtr_ = torch.cat([g((c, 0, h), tr) for c in CONDS5 for h in (0, 1)])
                        Y = torch.cat([torch.nn.functional.one_hot(torch.full((len(tr),), ci), 5) for ci in range(5) for h in (0, 1)]).double().to(dev) * 2 - 1
                        Kt = Xtr_ @ Xtr_.T; al = torch.linalg.solve(Kt + 1.0 * Kt.diag().mean() * torch.eye(len(Kt), dtype=torch.double, device=dev), Y)
                        for sess, lab in ((0, "same_session"), (1, "same_day_later"), (2, "one_month_later")):
                            ok = [((g((c, sess, h), te) @ Xtr_.T @ al).argmax(1) == ci).float().mean().item() for ci, c in enumerate(CONDS5) for h in (0, 1)]
                            dacc.setdefault(f"{tn}|{lab}", []).append(float(np.mean(ok)))
            res[name] = {c: {} for c in ("plain",) + tuple(TR)}
            for (c, r), v in acc.items():
                res[name][c][r] = float(v.mean()); per[f"{name}|{c}|{r}"] = np.round(v, 4).tolist()
            dec[name] = {k: float(np.mean(v)) for k, v in dacc.items()}
            log(f"{name:30s} rest-vs-task xv: " + " ".join(f"{c[:6]}={res[name][c]['rest_vs_task_cross_visit'] * 100:5.1f}" for c in res[name])
                + " | decode raw " + "/".join(f"{dec[name]['raw|' + l] * 100:.0f}" for l in ("same_session", "same_day_later", "one_month_later"))
                + f" drift5 {dec[name]['drift5|one_month_later'] * 100:.0f} bc {dec[name]['bc|one_month_later'] * 100:.0f}")
            del Xu; torch.cuda.empty_cache()
        out.update(results=res, decoding=dec, perperson=per, n=n, components=K, gallery=n // folds, status="ok")
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/v2/results", exist_ok=True)
        with open("/data/v2/results/swu_tasks.json", "w") as f:
            json.dump(out, f, default=str)
        vol.commit()
    return out


PERT = [("ref0.3", "ref", 0.3), ("ref1.0", "ref", 1.0), ("bridge1", "bridge", 1), ("bridge3", "bridge", 3), ("bad1", "bad", 1), ("bad3", "bad", 3),
        ("tilt-0.3", "tilt", -0.3), ("tilt+0.3", "tilt", 0.3), ("combo", "combo", 0)]


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=49152)
def perturb(job: str):
    """One eyes-closed recording per person; half 1 altered in microvolts; match to clean half 0."""
    import glob, os, traceback
    import mne, numpy as np, torch
    ds, model_name = job.split("|")
    out = {"job": job, "status": "running"}
    try:
        dev = "cuda"; vol.reload()
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"/data/v2/{ds}/sub-*.npz")); n = len(subs); rec = RECS[ds][0]
        z0 = np.load(f"/data/v2/{ds}/{subs[0]}.npz"); chs = [str(c) for c in z0["ch_names"]]; C = len(chs)
        info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
        P = torch.tensor(np.array([c["loc"][:3] for c in info["chs"]]), dtype=torch.float32)
        nn_ = (torch.cdist(P, P) + 10 * torch.eye(C)).argmin(1)
        freqs = torch.fft.rfftfreq(1600, 1 / 200)

        def pink(shape, rs):
            w = torch.tensor(rs.standard_normal(shape), dtype=torch.float32)
            X = torch.fft.rfft(w, dim=-1) / freqs.clamp_min(0.5).sqrt()
            y = torch.fft.irfft(X, n=1600, dim=-1)
            return y / y.std()

        def alter(x, kind, val, i, ci):
            rs = np.random.RandomState(200000 + 1000 * ci + i); x = x.clone(); sd = x.std((0, 2))
            if kind in ("ref", "combo"):
                x = x + (val if kind == "ref" else 0.3) * sd.median() * pink((x.shape[0], 1, 1600), rs)
            if kind in ("bridge", "combo"):
                for c in rs.choice(C, int(val) if kind == "bridge" else 1, replace=False):
                    m = (x[:, c] + x[:, nn_[c]]) / 2; x[:, c] = m; x[:, nn_[c]] = m
            if kind == "bad":
                for c in rs.choice(C, int(val), replace=False):
                    x[:, c] = 3 * sd[c] * torch.tensor(rs.standard_normal((x.shape[0], 1600)), dtype=torch.float32)
            if kind in ("tilt", "combo"):
                a = val if kind == "tilt" else 0.2
                x = torch.fft.irfft(torch.fft.rfft(x, dim=-1) * (freqs.clamp_min(0.5) / 10.0) ** a, n=1600, dim=-1)
            if kind == "combo":
                x = x * torch.tensor(np.exp(0.1 * rs.standard_normal(C)), dtype=torch.float32)[None, :, None]
            return x
        if model_name.startswith("ubm"):
            from universal_brain import load_processor
            proc = load_processor("tiny", device="eeg")

            def to_ubm(x):
                d = x.permute(1, 0, 2).reshape(C, -1).numpy().astype(np.float64) * 1e-6
                d = np.concatenate([d, d[:, -400:][:, ::-1]], 1)
                while d.shape[1] < 200 * 45:
                    d = np.concatenate([d, d[:, ::-1]], 1)
                return proc(mne.io.RawArray(d, info.copy(), verbose="ERROR"), starts=[8 * j for j in range(x.shape[0])], duration=8)["x"].float()
        if model_name != "classical":
            enc, fwd, pre = _load(model_name, chs, z0["pos"], dev)

        def feats(x):
            f = {}
            if model_name == "classical":
                x = x.to(dev); f.update(_classical(x, "fcz", dev)); f.update(_classical(x - x.mean(1, keepdim=True), "car", dev))
                return f
            xi = to_ubm(x).to(dev) if model_name.startswith("ubm") else pre(x.to(dev))
            with torch.no_grad():
                t = torch.cat([fwd(xi[s:s + 8]) for s in range(0, xi.shape[0], 8)])
            f[f"{model_name}_perchannel"] = t.mean((0, 2)).flatten(); f[f"{model_name}_mean"] = t.mean((0, 1, 2))
            return f
        F = {}
        for i, sub in enumerate(subs):
            w = torch.tensor(np.load(f"/data/v2/{ds}/{sub}.npz")[f"uv__{rec}__EC"].astype(np.float32)); h = w.shape[0] // 2
            sets = {"clean0": w[:h], "clean1": w[h:]}
            sets.update({cn: alter(w[h:], kind, val, i, ci) for ci, (cn, kind, val) in enumerate(PERT)})
            for cn, x in sets.items():
                for name, v in feats(x).items():
                    F.setdefault(name, {}).setdefault(cn, torch.zeros(n, v.shape[0]))[i] = v.float().cpu()
            if (i + 1) % 50 == 0:
                log(job, i + 1, "/", n)
        conds = ["clean1"] + [p[0] for p in PERT]; res = {}
        reps, folds = 3, 4; ntr = n - (n + folds - 1) // folds; K = min(100, ntr - 2)
        for name, D in F.items():
            T_ = {c: v.to(dev) for c, v in D.items()}; acc = {(v_, c): np.zeros(n) for v_ in ("plain", "within") for c in conds}
            for rep in range(reps):
                perm = np.random.default_rng(100 + rep).permutation(n)
                for f_ in range(folds):
                    te_np = np.sort(perm[f_::folds]); te = torch.tensor(te_np, device=dev); tr = torch.tensor(np.sort(np.setdiff1d(perm, te_np)), device=dev)
                    Xtr = torch.cat([T_["clean0"][tr], T_["clean1"][tr]]); keep = Xtr.std(0) > 1e-6; mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
                    zf = lambda X: (X[:, keep] - mu) / sd  # noqa: E731
                    Tw = _wccn(zf(Xtr), torch.cat([tr, tr]), K)
                    for vn, T in (("plain", lambda X: X), ("within", Tw)):
                        g0 = T(zf(T_["clean0"][te]))
                        for c in conds:
                            q = T(zf(T_[c][te]))
                            acc[(vn, c)][te_np] += ((_top1(g0, q) + _top1(q, g0)) / 2).cpu().numpy() / reps
            res[name] = {vn: {c: float(acc[(vn, c)].mean()) for c in conds} for vn in ("plain", "within")}
            for vn in res[name]:
                log(f"[{job}] {name:24s} {vn:6s} " + " ".join(f"{c}={res[name][vn][c] * 100:5.1f}" for c in conds))
        out.update(results=res, n=n, status="ok", seconds=round(time.time() - _T0))
        os.makedirs("/data/v2/results", exist_ok=True)
        with open(f"/data/v2/results/perturb_{ds}_{model_name}.json", "w") as f:
            json.dump(out, f)
        vol.commit()
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", job, out["traceback"])
    return out


@app.local_entrypoint()
def main(stage: str, only: str = ""):
    import collections, pathlib
    here = pathlib.Path(__file__).parent / "results"
    swu = [f"sub-{i:02d}" for i in range(1, 61)]

    def run(fn, jobs, tag):
        res = list(fn.map(jobs, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        print(tag, "statuses:", dict(collections.Counter(r["status"] for r in res)), flush=True)
        for j, r in zip(jobs, res):
            if r["status"] not in ("ok", "cached"):
                print("   BAD", j, (r.get("traceback") or r.get("error") or "")[-900:], flush=True)
        (here / f"w3_{tag}.json").write_text(json.dumps(res, indent=1, default=str))
        return res
    sel = lambda jobs: [j for j in jobs if not only or any(o in j for o in only.split(","))]  # noqa: E731
    if stage == "revefilt":
        run(prep_extra, [f"revefilt|{s}" for s in swu], "revefilt_prep"); run(feats_extra, ["revefilt|reve"], "revefilt_feats")
    elif stage == "drevefilt":
        dsubs = [r["sub"] for r in json.loads((here / "dortmund_prep.json").read_text())]
        run(prep_extra, [f"drevefilt|{s_}" for s_ in dsubs], "drevefilt_prep"); run(feats_extra, ["drevefilt|reve"], "drevefilt_feats")
    elif stage == "tasksprep":
        run(prep_extra, [f"tasks|{s}" for s in swu], "tasks_prep")
    elif stage == "tasksfeat":
        run(feats_extra, sel([f"tasks|{m}" for m in ("classical", "ubm_tiny", "ubm_small", "ubm_base", "labram", "cbramod", "reve")]), "tasks_feats")
    elif stage == "tasks":
        r = tasks.remote(); print("tasks ->", r.get("status"), (r.get("traceback") or "")[-800:], flush=True)
        pp = r.pop("perperson", {}); (here / "w3_tasks.json").write_text(json.dumps(r, indent=1, default=str)); (here / "w3_tasks_perperson.json").write_text(json.dumps(pp))
    elif stage == "layers":
        res = run(layers, sel([f"{d}|{m}" for d in RECS for m in ("ubm_tiny", "ubm_base", "labram", "cbramod", "reve")]), "layers")
        for r in res:
            print(r.get("job"), r.get("block_list"), r.get("n_blocks"), r.get("layouts"), r.get("seconds"), flush=True)
    elif stage == "perturb":
        run(perturb, sel([f"{d}|{m}" for d in RECS for m in ("classical", "ubm_base", "labram", "cbramod", "reve")]), "perturb")
