"""Person or session? Identity at three time gaps, same people, same pipeline (Dortmund, 208 adults).

Unit of data: half of one 3-minute resting recording (~10 eight-second windows, ~80 s).
  within_recording : first half vs second half of the same recording            (minutes)
  two_hours        : before vs after the ~2 h task block, same visit            (hours; state change)
  five_years       : 2017 visit vs 2022 visit, same block type                  (years; new cap placement)
Eyes closed and eyes open are analysed separately; cross_eye compares them inside one block.
Fingerprints: foundation-model read-outs (final layer mean, mean+std, per-channel; every layer mean-pooled;
random-weights twin), band power, amplitude connectivity, coherency (complex / phase-only / magnitude).
Matching: untrained cosine (gallery 208); trained metric (PCA+WCCN) fitted on other people, either on all
their recordings ("all") or only on the two halves of ONE recording ("within", the protocol of the 2026 audits).
"""
import json
import math
import time

import modal

app = modal.App("brain-pilot-ladder")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("universal-brain", "scipy").env({"HF_HOME": "/tmp/hf"}))
SES, ACQ = ["1", "2"], ["pre", "post"]
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (1, 45)]
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=5400, gpu="L40S", memory=65536)
def run(n_ec: dict):
    import copy, glob, os, traceback
    import numpy as np, torch
    from universal_brain import load_encoder

    out = {"status": "running"}
    try:
        dev = "cuda"
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob("/data/dvs/sub-*.npz"))
        subs = [s for s in subs if s in n_ec]
        n = len(subs)
        log(n, "subjects")
        enc = load_encoder("tiny", device="eeg").to(dev).eval()
        twin = copy.deepcopy(enc)
        n_reset = 0
        for m in twin.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters(); n_reset += 1
        log("random twin: modules reset", n_reset)
        _L = enc.model.encoder.layers
        layers = list(_L.values()) if hasattr(_L, 'values') else list(_L)
        log('encoder layers', len(layers), type(_L).__name__)
        acts = []
        for l in layers:
            l.register_forward_hook(lambda m, i, o: acts.append((o[0] if isinstance(o, tuple) else o).detach()))

        # token order: which tokens move most when one channel changes?
        g = torch.Generator().manual_seed(0)
        pos0 = torch.tensor(np.load(f"/data/dvs/{subs[0]}.npz")["pos"], device=dev)
        C = pos0.shape[0]
        xa = torch.randn(1, C, 1600, generator=g).to(dev)
        xb = xa.clone(); xb[:, 5] = torch.randn(1600, generator=g).to(dev) * 3
        with torch.no_grad():
            d = (enc(x=xa, channel_positions=pos0[None]) - enc(x=xb, channel_positions=pos0[None])).norm(dim=-1)[0]
        top = sorted(d.topk(16).indices.tolist())
        P = d.shape[0] // C
        order = "channel_major" if top == list(range(5 * P, 6 * P)) else ("time_major" if all(t % C == 5 for t in top) else "unknown")
        log("tokens", d.shape[0], "per-channel patches", P, "top-changed", top, "->", order)
        acts.clear()
        out["token_order"] = order

        def per_channel(tok):  # [b, C*P, D] -> [b, C, D]
            b, _, D = tok.shape
            return tok.view(b, C, P, D).mean(2) if order == "channel_major" else tok.view(b, P, C, D).mean(1)

        iu = torch.triu_indices(C, C, 1, device=dev)
        hann = torch.hann_window(1600, device=dev)
        freqs = torch.fft.rfftfreq(1600, 1 / 200).to(dev)

        def feats(x, pos):
            f = {}
            X = torch.fft.rfft(x, dim=-1)
            pw = X.abs() ** 2
            f["band_power"] = torch.log(torch.stack([pw[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in BANDS[:5]], -1).mean(0) + 1e-12).flatten()
            cs = []
            for lo, hi in BANDS:
                xb_ = torch.fft.irfft(X * ((freqs >= lo) & (freqs < hi)), n=1600, dim=-1)
                xb_ = xb_ - xb_.mean(-1, keepdim=True)
                xb_ = xb_ / (xb_.norm(dim=-1, keepdim=True) + 1e-8)
                cs.append(torch.atanh((xb_ @ xb_.transpose(1, 2)).clamp(-0.999, 0.999)).mean(0)[iu[0], iu[1]])
            f["connectivity"] = torch.nan_to_num(torch.cat(cs))
            Xh = torch.fft.rfft(x * hann, dim=-1)
            coh = []
            for lo, hi in ((8, 13), (13, 30)):
                Xb = Xh[..., (freqs >= lo) & (freqs < hi)]
                S = torch.einsum("ncf,ndf->cd", Xb, Xb.conj())
                dg = S.diagonal().real.clamp_min(1e-12).sqrt()
                coh.append((S / (dg[:, None] * dg[None, :]))[iu[0], iu[1]])
            f["coh"] = torch.cat(coh)  # complex
            pb = pos[None].expand(x.shape[0], -1, -1)
            with torch.no_grad():
                acts.clear()
                tok = enc(x=x, channel_positions=pb)
                for li in range(len(layers)):
                    a = torch.cat(acts[li::len(layers)]) if len(acts) > len(layers) else acts[li]
                    f[f"fm_layer{li + 1:02d}_mean"] = a.mean(1).mean(0)
                acts.clear()
                f["fm_final_mean"] = tok.mean(1).mean(0)
                f["fm_final_meanstd"] = torch.cat([tok.mean(1).mean(0), tok.mean(1).std(0)])
                if order != "unknown":
                    f["fm_final_perchannel"] = per_channel(tok).mean(0).flatten()
                tw = twin(x=x, channel_positions=pb)
                f["random_twin_mean"] = tw.mean(1).mean(0)
                if order != "unknown":
                    f["random_twin_perchannel"] = per_channel(tw).mean(0).flatten()
            return f

        # F[eye][feat] -> tensor [n, ses, acq, half, d]
        F = {"EC": {}, "EO": {}}
        for i, sub in enumerate(subs):
            z = np.load(f"/data/dvs/{sub}.npz")
            pos = torch.tensor(z["pos"], device=dev)
            for si, s in enumerate(SES):
                for ai, a in enumerate(ACQ):
                    x = torch.tensor(z[f"x__{s}{a}"]).to(dev).float()
                    k = n_ec[sub][f"{s}{a}"]
                    for eye, xe in (("EC", x[:k]), ("EO", x[k:])):
                        h = xe.shape[0] // 2
                        for hi, xh in enumerate((xe[:h], xe[h:])):
                            for name, v in feats(xh, pos).items():
                                if name not in F[eye]:
                                    F[eye][name] = torch.zeros(n, 2, 2, 2, v.shape[0], dtype=v.dtype)
                                F[eye][name][i, si, ai, hi] = v.cpu()
            if (i + 1) % 40 == 0:
                log("features", i + 1, "/", n)
        for eye in F:
            c = F[eye].pop("coh")
            F[eye]["coh_complex"], F[eye]["_coh"] = torch.cat([c.real, c.imag], -1), c
        log("feature sizes", {k: int(v.shape[-1]) for k, v in F["EC"].items()})

        def unit(T, key):  # key = (ses, acq, half) with half in {0,1,"F"}
            s, a, h = key
            return T[:, s, a].mean(1) if h == "F" else T[:, s, a, h]

        def get(eye, name, key):
            if name in ("coh_phasor", "coh_magnitude"):
                c = unit(F[eye]["_coh"], key)
                return torch.cat([(c / c.abs().clamp_min(1e-9)).real, (c / c.abs().clamp_min(1e-9)).imag], -1) if name == "coh_phasor" else c.abs()
            return unit(F[eye][name], key)

        names = [k for k in F["EC"] if not k.startswith("_")] + ["coh_phasor", "coh_magnitude"]
        RUNGS = {
            "within_recording": [((s, a, 0), (s, a, 1)) for s in (0, 1) for a in (0, 1)],
            "two_hours": [((s, 0, h), (s, 1, h2)) for s in (0, 1) for h in (0, 1) for h2 in (0, 1)],
            "five_years": [((0, a, h), (1, a, h2)) for a in (0, 1) for h in (0, 1) for h2 in (0, 1)],
            "two_hours_full": [((s, 0, "F"), (s, 1, "F")) for s in (0, 1)],
            "five_years_full": [((0, a, "F"), (1, a, "F")) for a in (0, 1)],
        }
        ALL_UNITS = [(s, a, h) for s in (0, 1) for a in (0, 1) for h in (0, 1)]

        def stdz(name, eye):  # global column standardisation statistics over all half units
            X = torch.cat([get(eye, name, u) for u in ALL_UNITS]).to(dev).float()
            keep = X.std(0) > 1e-5
            return keep, X[:, keep].mean(0), X[:, keep].std(0)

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

        res, per_subj = {}, {}
        for eye in ("EC", "EO"):
            res[eye] = {}
            for name in names:
                keep, mu, sd = stdz(name, eye)
                Z = {u: ((get(eye, name, u).to(dev).float()[:, keep] - mu) / sd) for u in ALL_UNITS + [(s, a, "F") for s in (0, 1) for a in (0, 1)]}
                r = {"untrained": {}, "trained_all": {}, "trained_within": {}}
                for rung, pairs in RUNGS.items():
                    c = torch.stack([correct(Z[a], Z[b]) for a, b in pairs] + [correct(Z[b], Z[a]) for a, b in pairs]).mean(0).cpu().numpy()
                    r["untrained"][rung] = {"top1": float(c.mean()), "ci95": ci(c)}
                    per_subj[(eye, name, "untrained", rung)] = c
                acc = {v: {rung: np.zeros(n) for rung in RUNGS} for v in ("trained_all", "trained_within")}
                reps, folds = 3, 4
                for rep in range(reps):
                    perm = np.random.default_rng(100 + rep).permutation(n)
                    for f_ in range(folds):
                        te = torch.tensor(np.sort(perm[f_::folds]), device=dev)
                        tr = torch.tensor(np.sort(np.setdiff1d(perm, perm[f_::folds])), device=dev)
                        for variant, units in (("trained_all", ALL_UNITS), ("trained_within", [(0, 0, 0), (0, 0, 1)])):
                            T = wccn_fit(torch.cat([Z[u][tr] for u in units]), torch.cat([tr for _ in units]))
                            for rung, pairs in RUNGS.items():
                                cc = torch.stack([correct(T(Z[a][te]), T(Z[b][te])) for a, b in pairs] + [correct(T(Z[b][te]), T(Z[a][te])) for a, b in pairs]).mean(0)
                                acc[variant][rung][te.cpu().numpy()] += cc.cpu().numpy() / reps
                for variant in acc:
                    for rung in RUNGS:
                        r[variant][rung] = {"top1": float(acc[variant][rung].mean()), "ci95": ci(acc[variant][rung])}
                        per_subj[(eye, name, variant, rung)] = acc[variant][rung]
                res[eye][name] = r
                log(f"[{eye}] {name:24s} " + " | ".join(
                    f"{v[:9]} " + " ".join(f"{r[v][k]['top1'] * 100:5.1f}" for k in ("within_recording", "two_hours", "five_years", "five_years_full"))
                    for v in ("untrained", "trained_all", "trained_within")))
            # cross-eye inside one block, untrained, standardised per eye
        cross = {}
        for name in names:
            cs = []
            for s in (0, 1):
                for a in (0, 1):
                    q, g_ = get("EC", name, (s, a, "F")).to(dev).float(), get("EO", name, (s, a, "F")).to(dev).float()
                    keep = (q.std(0) > 1e-5) & (g_.std(0) > 1e-5)
                    q, g_ = (q[:, keep] - q[:, keep].mean(0)) / q[:, keep].std(0), (g_[:, keep] - g_[:, keep].mean(0)) / g_[:, keep].std(0)
                    cs += [correct(q, g_), correct(g_, q)]
            cross[name] = float(torch.stack(cs).mean())
        log("[cross-eye same block, untrained] " + "  ".join(f"{k} {v * 100:.1f}" for k, v in cross.items()))
        out["cross_eye_same_block_untrained"] = cross

        def paired(a, b):
            d = np.asarray(a) - np.asarray(b)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
            fl = np.abs((rng.choice([-1, 1], size=(10000, len(d))) * d).mean(1))
            return {"diff_points": float(100 * d.mean()), "ci95": [float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))],
                    "p": float(((fl >= abs(d.mean()) - 1e-12).sum() + 1) / 10001)}

        fm = "fm_final_perchannel" if order != "unknown" else "fm_final_meanstd"
        comp = {}
        for eye in ("EC", "EO"):
            for variant in ("untrained", "trained_all", "trained_within"):
                for rung in RUNGS:
                    for other in ("connectivity", "coh_phasor", "band_power", "random_twin_perchannel" if order != "unknown" else "random_twin_mean"):
                        comp[f"{eye}|{variant}|{rung}|{fm} minus {other}"] = paired(per_subj[(eye, fm, variant, rung)], per_subj[(eye, other, variant, rung)])
        out.update(results=res, paired=comp, n=n, primary_fm_readout=fm, rungs=list(RUNGS), gallery_trained=n // 4)
        out["status"] = "ok"
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"
        out["traceback"] = traceback.format_exc()
        log("!!!!! FAILED", out["traceback"])
    finally:
        os.makedirs("/data/results", exist_ok=True)
        with open("/data/results/ladder.json", "w") as f:
            json.dump(out, f, indent=1, default=str)
        vol.commit()
    return out


@app.local_entrypoint()
def main():
    import pathlib
    here = pathlib.Path(__file__).parent
    prep = json.loads((here / "results" / "dortmund_prep.json").read_text())
    n_ec = {"sub-001": {"1pre": 20, "1post": 22, "2pre": 20, "2post": 20}, "sub-005": {"1pre": 20, "1post": 21, "2pre": 21, "2post": 21}}
    for r in prep:
        if r.get("files"):
            n_ec[r["sub"]] = {k: r["files"][f"{k}_EyesClosed"]["n"] for k in ("1pre", "1post", "2pre", "2post")}
    print("subjects with window counts:", len(n_ec), flush=True)
    res = run.remote(n_ec)
    print("status:", res.get("status"), flush=True)
    (here / "results" / "ladder.json").write_text(json.dumps(res, indent=1, default=str))
