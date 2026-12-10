"""Person or session, across models. Same design as ladder.py (Dortmund, 208 adults, three time gaps),
for six pretrained EEG encoders, each with a random-weights twin, against classical fingerprints.

  modal run ladder2.py --stage extract   # one GPU per model, in parallel
  modal run ladder2.py --stage analyze

Inputs: Universal Brain models read the recordings prepared by their own processor (/data/dvs);
LaBraM and CBraMod read microvolts / 100, clipped to +-500 uV; REVE reads per-channel z-scores clipped to +-15
(/data/dvs_uv: 0.1-75 Hz, 50 Hz notch, 200 Hz). Read-out: final-layer tokens averaged over time per channel
(primary, fixed in advance) and averaged over everything.
"""
import json
import math
import time

import modal

app = modal.App("brain-pilot-ladder2")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("universal-brain", "braindecode[hub]", "huggingface_hub", "mne", "scipy").env({"HF_HOME": "/tmp/hf"}))
MODELS = ["classical", "ubm_tiny", "ubm_small", "ubm_base", "labram", "cbramod", "reve"]
SES, ACQ = ["1", "2"], ["pre", "post"]
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (1, 45)]
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


def _randomise(model):
    import torch
    torch.manual_seed(0)
    owned = set()
    for m in model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
            owned.update(id(p) for p in m.parameters(recurse=False))
    n_extra = 0
    for p in model.parameters():
        if id(p) not in owned and p.dim() > 1:
            torch.nn.init.trunc_normal_(p, std=0.02); n_extra += 1
    return n_extra


@app.function(image=image, volumes={"/data": vol}, timeout=5400, gpu="L40S", memory=49152)
def extract(model_name: str):
    import copy, glob, os, traceback
    import numpy as np, torch
    out = {"model": model_name, "status": "running"}
    try:
        dev = "cuda"
        vol.reload()
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob("/data/dvs_uv/sub-*.npz"))
        n = len(subs)
        z0 = np.load(f"/data/dvs_uv/{subs[0]}.npz")
        chs = [str(c) for c in z0["ch_names"]]
        C = len(chs)
        src = "/data/dvs" if model_name.startswith("ubm") or model_name == "classical" else "/data/dvs_uv"
        encoders = {}
        if model_name.startswith("ubm"):
            from universal_brain import load_encoder
            enc = load_encoder(model_name.split("_")[1], device="eeg").to(dev).eval()
            pos = torch.tensor(np.load(f"/data/dvs/{subs[0]}.npz")["pos"], device=dev)

            def wrap(e):
                def f(x):
                    t = e(x=x, channel_positions=pos[None].expand(x.shape[0], -1, -1))
                    return t.view(x.shape[0], C, -1, t.shape[-1])
                return f
            tw = copy.deepcopy(enc); out["twin_extra_reinit"] = _randomise(tw)
            encoders = {"pretrained": wrap(enc), "random": wrap(tw)}
            prep = lambda xb: xb  # noqa: E731
        elif model_name != "classical":
            import mne
            import braindecode.models as M
            info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
            cls, repo = {"labram": (M.Labram, "braindecode/labram-pretrained"), "cbramod": (M.CBraMod, "braindecode/cbramod-pretrained"),
                         "reve": (M.REVE, "brain-bzh/reve-base")}[model_name]
            enc = cls.from_pretrained(repo, n_chans=C, n_times=1600, chs_info=info["chs"], sfreq=200).to(dev).eval()
            kw = {"ch_names": chs} if model_name == "labram" else {}

            def wrap(e):
                return lambda x: e(x, return_features=True, **kw)["tokens"]
            tw = copy.deepcopy(enc); out["twin_extra_reinit"] = _randomise(tw)
            encoders = {"pretrained": wrap(enc), "random": wrap(tw)}
            if model_name == "reve":
                def prep(xb):
                    mu, sd = xb.mean((0, 2), keepdim=True), xb.std((0, 2), keepdim=True) + 1e-6
                    return ((xb - mu) / sd).clamp(-15, 15)
            else:
                prep = lambda xb: xb.clamp(-500, 500) / 100.0  # noqa: E731
        if encoders:
            log(model_name, "params", sum(p.numel() for p in enc.parameters()), "twin extra re-init tensors", out["twin_extra_reinit"])
            # sanity: perturbing channel 5 must change channel 5's tokens most
            xs = prep(torch.tensor(np.load(f"{src}/{subs[0]}.npz")["x__1pre"][:2].astype(np.float32)).to(dev))
            xp = xs.clone(); xp[:, 5] = xp[:, 5].roll(337, -1) * 1.7 + 0.3
            with torch.no_grad():
                t1, t2 = encoders["pretrained"](xs), encoders["pretrained"](xp)
            d = (t1 - t2).norm(dim=-1).mean((0, 2))
            out["token_shape"], out["perturb_argmax_channel"] = list(t1.shape), int(d.argmax())
            log("tokens", tuple(t1.shape), "perturbed channel 5 -> most changed channel", int(d.argmax()), "finite", bool(torch.isfinite(t1).all()))
            assert t1.shape[1] == C and int(d.argmax()) == 5 and torch.isfinite(t1).all()

        iu = torch.triu_indices(C, C, 1, device=dev)
        hann = torch.hann_window(1600, device=dev)
        freqs = torch.fft.rfftfreq(1600, 1 / 200).to(dev)

        def classical(x):
            f = {}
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

        def feats(x):
            if model_name == "classical":
                return classical(x)
            f = {}
            with torch.no_grad():
                for tag, e in encoders.items():
                    t = torch.cat([e(x[s:s + 8]) for s in range(0, x.shape[0], 8)])  # [n, C, P, D]
                    f[f"{model_name}_{tag}_perchannel"] = t.mean((0, 2)).flatten()
                    f[f"{model_name}_{tag}_mean"] = t.mean((0, 1, 2))
            return f

        F = {"EC": {}, "EO": {}}
        for i, sub in enumerate(subs):
            z = np.load(f"{src}/{sub}.npz")
            n_ec = json.loads(str(np.load(f"/data/dvs_uv/{sub}.npz")["n_ec"]))
            for si, s in enumerate(SES):
                for ai, a in enumerate(ACQ):
                    xb = prep(torch.tensor(z[f"x__{s}{a}"].astype(np.float32)).to(dev)) if model_name != "classical" else torch.tensor(z[f"x__{s}{a}"].astype(np.float32)).to(dev)
                    k = n_ec[f"{s}{a}"]
                    for eye, xe in (("EC", xb[:k]), ("EO", xb[k:])):
                        h = xe.shape[0] // 2
                        for hi, xh in enumerate((xe[:h], xe[h:])):
                            for name, v in feats(xh).items():
                                if name not in F[eye]:
                                    F[eye][name] = torch.zeros(n, 2, 2, 2, v.shape[0])
                                F[eye][name][i, si, ai, hi] = v.float().cpu()
            if (i + 1) % 52 == 0:
                log(model_name, "features", i + 1, "/", n)
        bad = {f"{e}/{k}": int((~torch.isfinite(v)).sum()) for e in F for k, v in F[e].items() if not torch.isfinite(v).all()}
        out["non_finite"] = bad
        os.makedirs("/data/ladder_feats", exist_ok=True)
        torch.save({"subs": subs, "F": F}, f"/data/ladder_feats/{model_name}.pt")
        vol.commit()
        out.update(status="ok", sizes={k: int(v.shape[-1]) for k, v in F["EC"].items()}, seconds=time.time() - _T0)
        log(model_name, "saved", out["sizes"], "non-finite", bad)
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc()
        log("!!!!! FAILED", model_name, out["traceback"])
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=98304)
def analyze():
    import glob, os, traceback
    import numpy as np, torch
    out = {"status": "running"}
    try:
        dev = "cuda"
        vol.reload()
        F, subs = {"EC": {}, "EO": {}}, None
        for f in sorted(glob.glob("/data/ladder_feats/*.pt")):
            d = torch.load(f)
            assert subs is None or subs == d["subs"]
            subs = d["subs"]
            for eye in F:
                F[eye].update(d["F"][eye])
        n = len(subs)
        names = sorted(F["EC"])
        log(n, "subjects;", len(names), "fingerprints")
        RUNGS = {
            "within_recording": [((s, a, 0), (s, a, 1)) for s in (0, 1) for a in (0, 1)],
            "two_hours": [((s, 0, h), (s, 1, h2)) for s in (0, 1) for h in (0, 1) for h2 in (0, 1)],
            "five_years": [((0, a, h), (1, a, h2)) for a in (0, 1) for h in (0, 1) for h2 in (0, 1)],
        }
        UNITS = [(s, a, h) for s in (0, 1) for a in (0, 1) for h in (0, 1)]

        def correct(q, g_):
            q, g_ = q - q.mean(0), g_ - g_.mean(0)
            q, g_ = torch.nn.functional.normalize(q, dim=1), torch.nn.functional.normalize(g_, dim=1)
            sim = q @ g_.T
            return ((sim > sim.diag()[:, None]).sum(1) == 0).float()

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

        rng = np.random.default_rng(0)

        def ci(v):
            v = np.asarray(v)
            b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
            return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

        def paired(a, b):
            d = np.asarray(a) - np.asarray(b)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            fl = np.abs((rng.choice([-1, 1], size=(10000, len(d))) * d).mean(1))
            return {"diff_points": float(100 * d.mean()), "ci95": [float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))],
                    "p": float(((fl >= abs(d.mean()) - 1e-12).sum() + 1) / 10001)}

        res, per = {}, {}
        for eye in ("EC", "EO"):
            res[eye] = {}
            for name in names:
                T_ = F[eye][name].to(dev)
                X = torch.cat([T_[:, s, a, h] for s, a, h in UNITS])
                keep = X.std(0) > 1e-6
                mu, sd = X[:, keep].mean(0), X[:, keep].std(0)
                Z = {u: (T_[:, u[0], u[1], u[2]][:, keep] - mu) / sd for u in UNITS}
                del X
                r = {"untrained": {}, "trained_all": {}, "trained_within": {}}
                for rung, pairs in RUNGS.items():
                    c = torch.stack([correct(Z[a], Z[b]) for a, b in pairs] + [correct(Z[b], Z[a]) for a, b in pairs]).mean(0).cpu().numpy()
                    r["untrained"][rung] = {"top1": float(c.mean()), "ci95": ci(c)}
                    per[(eye, name, "untrained", rung)] = c
                acc = {v: {rung: np.zeros(n) for rung in RUNGS} for v in ("trained_all", "trained_within")}
                reps, folds = 3, 4
                for rep in range(reps):
                    perm = np.random.default_rng(100 + rep).permutation(n)
                    for f_ in range(folds):
                        te = torch.tensor(np.sort(perm[f_::folds]), device=dev)
                        tr = torch.tensor(np.sort(np.setdiff1d(perm, perm[f_::folds])), device=dev)
                        for variant, units in (("trained_all", UNITS), ("trained_within", [(0, 0, 0), (0, 0, 1)])):
                            T = wccn_fit(torch.cat([Z[u][tr] for u in units]), torch.cat([tr for _ in units]))
                            Zt = {u: T(Z[u][te]) for u in UNITS}
                            for rung, pairs in RUNGS.items():
                                cc = torch.stack([correct(Zt[a], Zt[b]) for a, b in pairs] + [correct(Zt[b], Zt[a]) for a, b in pairs]).mean(0)
                                acc[variant][rung][te.cpu().numpy()] += cc.cpu().numpy() / reps
                for variant in acc:
                    for rung in RUNGS:
                        r[variant][rung] = {"top1": float(acc[variant][rung].mean()), "ci95": ci(acc[variant][rung])}
                        per[(eye, name, variant, rung)] = acc[variant][rung]
                res[eye][name] = r
                del Z, T_
                torch.cuda.empty_cache()
                log(f"[{eye}] {name:32s} " + " | ".join(
                    f"{v[:9]} " + " ".join(f"{r[v][k]['top1'] * 100:5.1f}" for k in RUNGS) for v in ("untrained", "trained_all", "trained_within")))
        comp = {}
        models = sorted({nm.rsplit("_pretrained_perchannel", 1)[0] for nm in names if nm.endswith("_pretrained_perchannel")})
        for eye in ("EC", "EO"):
            for m in models:
                a = f"{m}_pretrained_perchannel"
                for variant in ("untrained", "trained_all", "trained_within"):
                    for other in ("connectivity", "coh_complex", f"{m}_random_perchannel"):
                        for rung in RUNGS:
                            comp[f"{eye}|{m}|{variant}|{rung}|minus {other}"] = paired(per[(eye, a, variant, rung)], per[(eye, other, variant, rung)])
                        # does the model lose more from minutes to five years than the comparator?
                        dm = per[(eye, a, variant, "within_recording")] - per[(eye, a, variant, "five_years")]
                        dc = per[(eye, other, variant, "within_recording")] - per[(eye, other, variant, "five_years")]
                        comp[f"{eye}|{m}|{variant}|extra_drop_minutes_to_5y|vs {other}"] = paired(dm, dc)
        out.update(results=res, paired=comp, n=n, models=models, gallery_trained=n // 4)
        out["status"] = "ok"
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc()
        log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/results", exist_ok=True)
        with open("/data/results/ladder2.json", "w") as f:
            json.dump(out, f, indent=1, default=str)
        vol.commit()
    return out


@app.local_entrypoint()
def main(stage: str = "extract", only: str = ""):
    import pathlib
    here = pathlib.Path(__file__).parent / "results"
    if stage == "extract":
        todo = [m for m in MODELS if not only or m in only.split(",")]
        res = list(extract.map(todo, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        for m, r in zip(todo, res):
            print(m, "->", r.get("status"), r.get("sizes"), r.get("token_shape"), "non-finite:", r.get("non_finite"), (r.get("traceback") or r.get("error") or "")[-600:], flush=True)
        (here / f"ladder2_extract{'_' + only.replace(',', '_') if only else ''}.json").write_text(json.dumps(res, indent=1, default=str))
    else:
        res = analyze.remote()
        print("status:", res.get("status"), flush=True)
        (here / "ladder2.json").write_text(json.dumps(res, indent=1, default=str))
