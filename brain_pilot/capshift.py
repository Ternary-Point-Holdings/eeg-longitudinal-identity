"""Does a simulated cap shift reproduce the between-visit drop?

Take ONE eyes-closed recording per person (session 1), split in two halves. Leave half 0 untouched; perturb half 1
in microvolts, before any model-specific preparation, in ways a new visit could plausibly differ:
  rotN    cap rotated N degrees about a random axis (spherical-spline resampling of the scalp field; 6 deg ~ 10 mm)
  gainS   each channel multiplied by exp(N(0, S))   (impedance / gel differences)
  noiseS  white noise added per channel at S x that channel's standard deviation
Then identify people from clean half 0 <-> perturbed half 1, untrained and with the detector trained on clean halves
of other people (the 'trained within one recording' rule). All models, including Universal Brain (through its own
processor, re-run on the perturbed signal), see exactly the same perturbed recordings.

  modal run capshift.py --stage extract ; modal run capshift.py --stage analyze
"""
import json
import time

import modal

app = modal.App("brain-pilot-capshift")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("universal-brain", "braindecode[hub]", "huggingface_hub", "mne", "scipy").env({"HF_HOME": "/tmp/hf"}))
MODELS = ["classical", "ubm_tiny", "ubm_small", "ubm_base", "labram", "cbramod", "reve"]
DATASETS = {"dortmund": ("/data/dvs_uv", "x__1pre"), "swu": ("/data/ds2_uv", "x__1EC")}
CONDS = [("rot0", "rot", 0.0), ("rot3", "rot", 3.0), ("rot6", "rot", 6.0), ("rot12", "rot", 12.0),
         ("gain0.1", "gain", 0.1), ("gain0.3", "gain", 0.3), ("noise0.3", "noise", 0.3), ("noise1.0", "noise", 1.0)]
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (1, 45)]
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=49152)
def extract(job: str):
    import glob, os, traceback
    import mne, numpy as np, torch
    from mne.channels.interpolation import _make_interpolation_matrix
    ds, model_name = job.split("|")
    out = {"job": job, "status": "running"}
    try:
        dev = "cuda"
        vol.reload()
        root, key = DATASETS[ds]
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{root}/sub-*.npz"))
        n = len(subs)
        chs = [str(c) for c in np.load(f"{root}/{subs[0]}.npz")["ch_names"]]
        C = len(chs)
        info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
        P = np.array([c["loc"][:3] for c in info["chs"]], dtype=np.float64)
        A_ = np.c_[2 * P, np.ones(C)]; sol = np.linalg.lstsq(A_, (P ** 2).sum(1), rcond=None)[0]
        U = P - sol[:3]; radius = float(np.linalg.norm(U, axis=1).mean()); U = U / np.linalg.norm(U, axis=1, keepdims=True)
        out["head_radius_mm"] = radius * 1000
        log(job, "subjects", n, "channels", C, "sphere radius mm", round(radius * 1000, 1))

        def rot_matrix(deg, rs):
            ax = rs.standard_normal(3); ax /= np.linalg.norm(ax)
            t = np.deg2rad(deg); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
            return _make_interpolation_matrix(U, U @ R.T)

        def perturb(x, kind, val, i, ci):
            rs = np.random.RandomState(100000 + 1000 * ci + i)
            if kind == "rot":
                M = torch.tensor(rot_matrix(val, rs), dtype=torch.float32)
                return torch.einsum("dc,nct->ndt", M, x)
            if kind == "gain":
                return x * torch.tensor(np.exp(val * rs.standard_normal(C)), dtype=torch.float32)[None, :, None]
            sd = x.std((0, 2))[None, :, None]
            return x + val * sd * torch.tensor(rs.standard_normal(tuple(x.shape)), dtype=torch.float32)

        ubm = model_name.startswith("ubm") or model_name == "classical"
        if ubm:
            from universal_brain import load_processor
            proc = load_processor("tiny", device="eeg")
            holder = {}

            def prep_in(x):  # microvolts [n,C,1600] -> the Universal Brain processor's output
                d = x.permute(1, 0, 2).reshape(C, -1).numpy().astype(np.float64) * 1e-6
                d = np.concatenate([d, d[:, -400:][:, ::-1]], 1)
                while d.shape[1] < 200 * 45:  # the processor refuses recordings shorter than its 33 s filter
                    d = np.concatenate([d, d[:, ::-1]], 1)
                raw = mne.io.RawArray(d, info.copy(), verbose="ERROR")
                inp = proc(raw, starts=[8 * j for j in range(x.shape[0])], duration=8)
                holder["pos"] = inp["channel_positions"][0]
                assert inp["x"].shape == x.shape, (inp["x"].shape, x.shape)
                return inp["x"].float().to(dev)
        if model_name.startswith("ubm"):
            from universal_brain import load_encoder
            enc = load_encoder(model_name.split("_")[1], device="eeg").to(dev).eval()

            def tokens(x):
                pos = holder["pos"].to(dev)
                t = enc(x=x, channel_positions=pos[None].expand(x.shape[0], -1, -1))
                return t.view(x.shape[0], C, -1, t.shape[-1])
        elif model_name != "classical":
            import braindecode.models as M_
            cls, repo = {"labram": (M_.Labram, "braindecode/labram-pretrained"), "cbramod": (M_.CBraMod, "braindecode/cbramod-pretrained"),
                         "reve": (M_.REVE, "brain-bzh/reve-base")}[model_name]
            enc = cls.from_pretrained(repo, n_chans=C, n_times=1600, chs_info=info["chs"], sfreq=200).to(dev).eval()
            kw = {"ch_names": chs} if model_name == "labram" else {}
            tokens = lambda x: enc(x, return_features=True, **kw)["tokens"]  # noqa: E731
            if model_name == "reve":
                def prep_in(x):
                    x = x.to(dev); mu, sd = x.mean((0, 2), keepdim=True), x.std((0, 2), keepdim=True) + 1e-6
                    return ((x - mu) / sd).clamp(-15, 15)
            else:
                prep_in = lambda x: x.to(dev).clamp(-500, 500) / 100.0  # noqa: E731

        iu = torch.triu_indices(C, C, 1, device=dev)
        hann = torch.hann_window(1600, device=dev)
        freqs = torch.fft.rfftfreq(1600, 1 / 200).to(dev)

        def feats(x):
            f = {}
            if model_name != "classical":
                with torch.no_grad():
                    t = torch.cat([tokens(x[s:s + 8]) for s in range(0, x.shape[0], 8)])
                f[f"{model_name}_perchannel"] = t.mean((0, 2)).flatten()
                return f
            X = torch.fft.rfft(x, dim=-1); pw = X.abs() ** 2
            f["band_power"] = torch.log(torch.stack([pw[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in BANDS[:5]], -1).mean(0) + 1e-12).flatten()
            cs = []
            for lo, hi in BANDS:
                xb_ = torch.fft.irfft(X * ((freqs >= lo) & (freqs < hi)), n=1600, dim=-1)
                xb_ = xb_ - xb_.mean(-1, keepdim=True); xb_ = xb_ / (xb_.norm(dim=-1, keepdim=True) + 1e-8)
                cs.append(torch.atanh((xb_ @ xb_.transpose(1, 2)).clamp(-0.999, 0.999)).mean(0)[iu[0], iu[1]])
            f["connectivity"] = torch.nan_to_num(torch.cat(cs))
            Xh = torch.fft.rfft(x * hann, dim=-1); coh = []
            for lo, hi in ((8, 13), (13, 30)):
                Xb = Xh[..., (freqs >= lo) & (freqs < hi)]
                S = torch.einsum("ncf,ndf->cd", Xb, Xb.conj()); dg = S.diagonal().real.clamp_min(1e-12).sqrt()
                coh.append((S / (dg[:, None] * dg[None, :]))[iu[0], iu[1]])
            c = torch.cat(coh)
            f["coh_complex"] = torch.cat([c.real, c.imag])
            return f

        F = {}

        def put(cond, i, x):
            for name, v in feats(prep_in(x)).items():
                F.setdefault(name, {}).setdefault(cond, None)
                if F[name][cond] is None:
                    F[name][cond] = torch.zeros(n, v.shape[0])
                F[name][cond][i] = v.float().cpu()

        for i, sub in enumerate(subs):
            z = np.load(f"{root}/{sub}.npz")
            x = torch.tensor(z[key].astype(np.float32))
            if "n_ec" in z.files:
                x = x[: json.loads(str(z["n_ec"]))["1pre"]]
            h = x.shape[0] // 2
            x0, x1 = x[:h], x[h:2 * h]
            put("clean0", i, x0); put("clean1", i, x1)
            for ci, (cname, kind, val) in enumerate(CONDS):
                put(cname, i, perturb(x1, kind, val, i, ci))
            if i == 0:
                xr = perturb(x1, "rot", 6.0, 0, 2)
                log(job, "windows/half", h, "| rot6 corr with original per channel (median)",
                    round(float(torch.tensor([np.corrcoef(xr[0, c].numpy(), x1[0, c].numpy())[0, 1] for c in range(C)]).median()), 3),
                    "| first subject seconds", round(time.time() - _T0, 1))
            if (i + 1) % 40 == 0:
                log(job, "done", i + 1, "/", n)
        bad = [f"{k}/{c}" for k in F for c, v in F[k].items() if not torch.isfinite(v).all()]
        os.makedirs(f"/data/capshift/{ds}", exist_ok=True)
        torch.save({"subs": subs, "F": F}, f"/data/capshift/{ds}/{model_name}.pt")
        vol.commit()
        out.update(status="ok", non_finite=bad, seconds=time.time() - _T0)
        log(job, "saved; non-finite", bad)
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc()
        log("!!!!! FAILED", job, out["traceback"])
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=3600, gpu="L40S", memory=32768)
def analyze():
    import glob, os, traceback
    import numpy as np, torch
    out = {"status": "running", "results": {}, "paired": {}}
    try:
        dev = "cuda"
        vol.reload()
        rng = np.random.default_rng(0)

        def correct(q, g_):
            q, g_ = q - q.mean(0), g_ - g_.mean(0)
            q, g_ = torch.nn.functional.normalize(q, dim=1), torch.nn.functional.normalize(g_, dim=1)
            sim = q @ g_.T
            return ((sim > sim.diag()[:, None]).sum(1) == 0).float()

        def both(a, b):
            return ((correct(a, b) + correct(b, a)) / 2)

        def wccn_fit(X, y, k=100, shrink=0.1):
            mu = X.mean(0); Xc = X - mu
            evals, evecs = torch.linalg.eigh((Xc @ Xc.T).double())
            k = min(k, X.shape[0] - len(y.unique()) - 1)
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

        conds = ["clean1"] + [c[0] for c in CONDS]
        for ds in DATASETS:
            F, subs = {}, None
            for f in sorted(glob.glob(f"/data/capshift/{ds}/*.pt")):
                d = torch.load(f); assert subs is None or subs == d["subs"]; subs = d["subs"]; F.update(d["F"])
            n = len(subs); per = {}; res = {}
            for name in sorted(F):
                T_ = {c: v.to(dev) for c, v in F[name].items()}
                X = torch.cat([T_["clean0"], T_["clean1"]])
                keep = X.std(0) > 1e-6; mu, sd = X[:, keep].mean(0), X[:, keep].std(0)
                Z = {c: (v[:, keep] - mu) / sd for c, v in T_.items()}
                r = {"untrained": {}, "trained_within": {}}
                for c in conds:
                    v = both(Z["clean0"], Z[c]).cpu().numpy(); per[(name, "untrained", c)] = v; r["untrained"][c] = float(v.mean())
                acc = {c: np.zeros(n) for c in conds}
                reps, folds = 3, 4
                for rep in range(reps):
                    perm = np.random.default_rng(100 + rep).permutation(n)
                    for f_ in range(folds):
                        te = torch.tensor(np.sort(perm[f_::folds]), device=dev)
                        tr = torch.tensor(np.sort(np.setdiff1d(perm, perm[f_::folds])), device=dev)
                        T = wccn_fit(torch.cat([Z["clean0"][tr], Z["clean1"][tr]]), torch.cat([tr, tr]))
                        g0 = T(Z["clean0"][te])
                        for c in conds:
                            acc[c][te.cpu().numpy()] += both(g0, T(Z[c][te])).cpu().numpy() / reps
                for c in conds:
                    per[(name, "trained_within", c)] = acc[c]; r["trained_within"][c] = float(acc[c].mean())
                res[name] = r
                for v in r:
                    log(f"[{ds}] {name:22s} {v[:9]:9s} " + " ".join(f"{c}={r[v][c] * 100:5.1f}" for c in conds))
            out["results"][ds] = res
            for name in res:
                if name.endswith("_perchannel"):
                    for v in ("untrained", "trained_within"):
                        for c in conds:
                            out["paired"][f"{ds}|{name}|{v}|{c}|minus connectivity"] = paired(per[(name, v, c)], per[("connectivity", v, c)])
            out.setdefault("n", {})[ds] = n
        out["status"] = "ok"
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc()
        log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/results", exist_ok=True)
        with open("/data/results/capshift.json", "w") as f:
            json.dump(out, f, indent=1, default=str)
        vol.commit()
    return out


@app.local_entrypoint()
def main(stage: str = "extract", only: str = ""):
    import pathlib
    here = pathlib.Path(__file__).parent / "results"
    if stage == "extract":
        jobs = [f"{d}|{m}" for d in DATASETS for m in MODELS if not only or f"{d}|{m}" in only.split(",")]
        res = list(extract.map(jobs, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        for j, r in zip(jobs, res):
            print(j, "->", r.get("status"), "non-finite:", r.get("non_finite"), round(r.get("seconds", 0)), (r.get("traceback") or r.get("error") or "")[-700:], flush=True)
        (here / "capshift_extract.json").write_text(json.dumps(res, indent=1, default=str))
    else:
        res = analyze.remote()
        print("status:", res.get("status"), flush=True)
        (here / "capshift.json").write_text(json.dumps(res, indent=1, default=str))
