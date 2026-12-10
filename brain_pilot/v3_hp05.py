"""Fairness check (exploratory): classical baselines, LaBraM and Meta's base model fed 0.5-75 Hz windows instead of 0.1-75 Hz.
Uses the 0.5-75 Hz microvolt windows already on the volume (Wave 2 for Dortmund/SWU, Wave 3 for ds007176): no downloads.
  modal run v3_hp05.py --limit 2                    # smoke: 2 people per dataset -> /data/v3/feats_hp05_smoke
  modal run --detach v3_hp05.py                     # all -> /data/v3/feats_hp05/{ds}/{model}.pt
Then: modal run v3_cached.py --only "dortmund|hp05,swu|hp05"   and   modal run v3_ds3.py --stage hp05
"""
import json
import time

import modal

app = modal.App("eeg-identity-v3-hp05")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("universal-brain", "braindecode[hub]", "huggingface_hub", "mne", "scipy", "boto3").env({"HF_HOME": "/tmp/hf"}))
RECS = {"dortmund": ["1pre", "1post", "2pre", "2post"], "swu": ["1", "2", "3"], "ds007176": ["V0", "V1", "V2", "V3", "V4"]}
EYES = ["EC", "EO"]
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (1, 45)]
MODELS = ["classical", "labram", "ubm_base"]
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=5400, gpu="L40S", memory=32768)
def feats(job: str):
    """job = ds|model[|limit]"""
    import glob, os, traceback
    import mne, numpy as np, torch
    p = job.split("|"); ds, model_name = p[0], p[1]; limit = int(p[2]) if len(p) > 2 else 0
    out = {"job": job, "status": "running"}
    try:
        dev = "cuda"; vol.reload(); d3 = ds == "ds007176"
        src = f"/data/v3/{ds}" if d3 else f"/data/v3/abl/{ds}"; ref = f"/data/v3/{ds}" if d3 else f"/data/v2/{ds}"   # ref: channel names, positions, 0.1 Hz windows
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{ref}/sub-*.npz")); subs = subs[:limit] if limit else subs; n = len(subs); recs = RECS[ds]
        z0 = np.load(f"{ref}/{subs[0]}.npz"); chs = [str(c) for c in z0["ch_names"]]; C = len(chs)
        info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
        iu = torch.triu_indices(C, C, 1, device=dev); hann = torch.hann_window(1600, device=dev); freqs = torch.fft.rfftfreq(1600, 1 / 200).to(dev)
        orig = "orig" if d3 else "fcz"; check = {}
        if model_name == "ubm_base":
            from universal_brain import load_encoder, load_processor
            proc = load_processor("tiny", device="eeg"); enc = load_encoder("base", device="eeg").to(dev).eval(); pos = torch.tensor(z0["pos"], device=dev)
            out["processor"] = repr(proc)[:3000]; out["processor_attrs"] = {k: repr(v)[:6000] for k, v in vars(proc).items()} if hasattr(proc, "__dict__") else {}
            log("processor:", out["processor"][:1500]); log("processor attrs:", json.dumps(out["processor_attrs"])[:14000])

            def to_ubm(x):   # identical to v2.py / v3_ds3.py: microvolt windows [n,C,1600] of ONE half -> processor output for that half alone
                d = x.transpose(1, 0, 2).reshape(x.shape[1], -1).astype(np.float64) * 1e-6
                d = np.concatenate([d, d[:, -400:][:, ::-1]], 1)
                while d.shape[1] < 200 * 45:
                    d = np.concatenate([d, d[:, ::-1]], 1)
                inp = proc(mne.io.RawArray(d, info.copy(), verbose="ERROR"), starts=[8 * j for j in range(x.shape[0])], duration=8)
                assert inp["x"].shape == x.shape and torch.isfinite(inp["x"]).all()
                return inp["x"].float()
        elif model_name == "labram":
            import braindecode.models as M
            enc = M.Labram.from_pretrained("braindecode/labram-pretrained", n_chans=C, n_times=1600, chs_info=info["chs"], sfreq=200).to(dev).eval()

        def classical(x, tag):
            f = {}; X = torch.fft.rfft(x, dim=-1); pw = X.abs() ** 2
            f[f"band_power_{tag}_f05"] = torch.log(torch.stack([pw[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in BANDS[:5]], -1).mean(0) + 1e-12).flatten()
            cs = []
            for lo, hi in BANDS:
                xb = torch.fft.irfft(X * ((freqs >= lo) & (freqs < hi)), n=1600, dim=-1); xb = xb - xb.mean(-1, keepdim=True); xb = xb / (xb.norm(dim=-1, keepdim=True) + 1e-8)
                cs.append(torch.atanh((xb @ xb.transpose(1, 2)).clamp(-0.999, 0.999)).mean(0)[iu[0], iu[1]])
            f[f"connectivity_{tag}_f05"] = torch.nan_to_num(torch.cat(cs))
            Xh = torch.fft.rfft(x * hann, dim=-1); coh = []
            for lo, hi in ((8, 13), (13, 30)):
                Xb = Xh[..., (freqs >= lo) & (freqs < hi)]; S = torch.einsum("ncf,ndf->cd", Xb, Xb.conj()); dg = S.diagonal().real.clamp_min(1e-12).sqrt()
                coh.append((S / (dg[:, None] * dg[None, :]))[iu[0], iu[1]])
            c = torch.cat(coh); f[f"coh_complex_{tag}_f05"] = torch.cat([c.real, c.imag])
            return f
        F = {e: {} for e in EYES}; present = torch.zeros(n, len(recs), dtype=torch.bool); amp = torch.zeros(n, len(recs), 2); tproc = 0.0
        for i, sub in enumerate(subs):
            z = np.load(f"{src}/{sub}.npz"); zr = np.load(f"{ref}/{sub}.npz") if not d3 else z
            assert [str(c) for c in zr["ch_names"]] == chs, sub
            a = json.loads(str(zr["amp"])); have = [str(s) for s in z["sessions"]] if d3 else recs
            for ri, rec in enumerate(recs):
                if rec not in have:
                    continue
                present[i, ri] = True
                for ei, eye in enumerate(EYES):
                    amp[i, ri, ei] = a[f"{rec}|{eye}"][0]
                    w = z[f"f05_75__{rec}__{eye}"]; w0 = zr[f"uv__{rec}__{eye}"]; assert w.shape == w0.shape, (sub, rec, eye, w.shape, w0.shape); h = w.shape[0] // 2
                    for hi in (0, 1):
                        xn = w[hi * h:(hi + 1) * h].astype(np.float32); f = {}
                        with torch.no_grad():
                            if model_name == "classical":
                                x = torch.tensor(xn).to(dev); f.update(classical(x, orig)); f.update(classical(x - x.mean(1, keepdim=True), "car"))
                            elif model_name == "labram":
                                x = torch.tensor(xn).to(dev).clamp(-500, 500) / 100.0
                                t = torch.cat([enc(x[s:s + 8], return_features=True, ch_names=chs)["tokens"] for s in range(0, x.shape[0], 8)]).float()
                                f["labram_f05_75_perchannel"] = t.mean((0, 2)).flatten(); f["labram_f05_75_mean"] = t.mean((0, 1, 2))
                            else:
                                t0 = time.time()
                                if i == 0 and ri == 0:   # the same code on the 0.1 Hz windows must reproduce the stored input of versions 2/3
                                    chk = to_ubm(w0[hi * h:(hi + 1) * h].astype(np.float32)); st = torch.tensor(zr[f"ubm__{rec}__{eye}__h{hi}"].astype(np.float32))
                                    check[f"{eye}|h{hi}"] = [float((chk - st).abs().max()), float(st.abs().mean())]
                                x = to_ubm(xn).to(dev); tproc += time.time() - t0
                                if i == 0 and ri == 0:
                                    st = torch.tensor(zr[f"ubm__{rec}__{eye}__h{hi}"].astype(np.float32)).to(dev)
                                    check[f"{eye}|h{hi}|f05_vs_f01"] = [float(torch.corrcoef(torch.stack([x.flatten(), st.flatten()]))[0, 1]), float(x.std()), float(st.std())]
                                t = torch.cat([enc(x=x[s:s + 8], channel_positions=pos[None].expand(x[s:s + 8].shape[0], -1, -1)) for s in range(0, x.shape[0], 8)]).float()
                                t = t.reshape(x.shape[0], C, -1, t.shape[-1])
                                f["ubm_base_f05_75_perchannel"] = t.mean((0, 2)).flatten(); f["ubm_base_f05_75_mean"] = t.mean((0, 1, 2))
                        for name, v in f.items():
                            if name not in F[eye]:
                                F[eye][name] = torch.zeros(n, len(recs), 2, v.shape[0])
                            F[eye][name][i, ri, hi] = v.float().cpu()
            if (i + 1) % 25 == 0:
                log(job, i + 1, "/", n)
        bad = [f"{e}/{k}" for e in F for k, v in F[e].items() if not torch.isfinite(v).all()]
        dst = f"/data/v3/feats_hp05{'_smoke' if limit else ''}/{ds}"; os.makedirs(dst, exist_ok=True)
        torch.save({"subs": subs, "F": F, "present": present, "amp": amp}, f"{dst}/{model_name}.pt"); vol.commit()
        out.update(status="ok", n=n, non_finite=bad, dims={k: int(v.shape[-1]) for k, v in F["EC"].items()}, processor_check=check, processor_seconds=round(tproc), seconds=round(time.time() - _T0))
        log(job, "saved", out["dims"], "non-finite", bad, "processor check (max abs difference from stored input, mean abs stored)", check, "processor seconds", round(tproc))
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", job, out["traceback"])
    return out


@app.local_entrypoint()
def main(limit: int = 0, only: str = "", skip: str = ""):
    import pathlib
    here = pathlib.Path(__file__).parent / "results"
    jobs = [f"{ds}|{m}" + (f"|{limit}" if limit else "") for ds in RECS for m in MODELS if not only or ds in only.split(",") or m in only.split(",")]
    jobs = [j for j in jobs if "|".join(j.split("|")[:2]) not in skip.split(",")]
    res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in feats.map(jobs, return_exceptions=True)]
    for j, r in zip(jobs, res):
        print(j, "->", r.get("status"), "n", r.get("n"), "s", r.get("seconds"), "proc s", r.get("processor_seconds"), "non-finite:", r.get("non_finite"), r.get("dims"), r.get("processor_check"),
              (r.get("traceback") or r.get("error") or "")[-1200:], flush=True)
    print("gpu-seconds:", sum(r.get("seconds") or 0 for r in res), flush=True)
    (here / f"v3_hp05_feats{'_smoke' if limit else ''}.json").write_text(json.dumps(res, indent=1, default=str))
