"""Wave 2 of the second review's plan: are the models being fed fairly, and does the literature's own probe change the story?

  prep   one download per recording, three extra filters: 0.5-75 Hz, 0.1-99.5 Hz (the two missing corners of REVE's 2x2),
         0.3-75 Hz (CBraMod's published high-pass); on the 60-person dataset also 0.5-99.5 Hz with a 50+100 Hz notch
  feats  REVE on every filter: final output, output of block 10 (what wave3 called "L11": the stream entering block 11)
         and output of block 11 (the pre-registered "middle layer"); CBraMod on 0.1-75 and 0.3-75: final and block 9
  probe  window-level closed-set probe (the protocol of the 2026 identity audits): train on single 8-second windows of the
         first recording, test on windows of the same recording, the same day and a later visit

  MODAL_PROFILE=nishxnt-97 modal run --detach v3_prep_ablations.py --stage prep|feats|probe [--limit 2]
  analysis of the new fingerprints: modal run v3_cached.py --only "dortmund|abl,swu|abl"
"""
import json
import time

import modal

app = modal.App("eeg-identity-v3-ablations")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("universal-brain", "braindecode[hub]", "huggingface_hub", "mne", "scipy", "boto3").env({"HF_HOME": "/tmp/hf"}))
BUCKET, WIN = "openneuro.org", 8
CANON = "Fp1 AF3 AF7 Fz F1 F3 F5 F7 FC1 FC3 FC5 FT7 Cz C1 C3 C5 T7 CP1 CP3 CP5 TP7 TP9 Pz P1 P3 P5 P7 PO3 PO7 Oz O1 Fpz Fp2 AF4 AF8 F2 F4 F6 F8 FC2 FC4 FC6 FT8 C2 C4 C6 T8 CPz CP2 CP4 CP6 TP8 TP10 P2 P4 P6 P8 POz PO4 PO8 O2".split()
DCANON = "Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 Pz P4 P8 PO9 O1 Oz O2 PO10 AF7 AF3 AF4 AF8 F5 F1 F2 F6 FT9 FT7 FC3 FC4 FT8 FT10 C5 C1 C2 C6 TP7 CP3 CPz CP4 TP8 P5 P1 P2 P6 PO7 PO3 POZ PO4 PO8".replace("POZ", "POz").split()
CHS = {"dortmund": DCANON, "swu": CANON}
RECS = {"dortmund": ["1pre", "1post", "2pre", "2post"], "swu": ["1", "2", "3"]}
EYES = ["EC", "EO"]
FILT = {"f05_75": (0.5, 75, [50]), "f01_99": (0.1, 99.5, [50]), "f03_75": (0.3, 75, [50]), "f05_99n100": (0.5, 99.5, [50, 100])}
NEWF = {"dortmund": ["f05_75", "f01_99", "f03_75"], "swu": ["f05_75", "f01_99", "f03_75", "f05_99n100"]}
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=2, memory=8192, max_containers=60, retries=2)
def prep(job: str):
    import os, tempfile, traceback
    import boto3, mne, numpy as np
    from botocore import UNSIGNED
    from botocore.config import Config
    ds, sub = job.split("|")
    out = f"/data/v3/abl/{ds}/{sub}.npz"; summ = {"job": job, "status": "ok"}
    if os.path.exists(out):
        summ["status"] = "cached"; return summ
    try:
        s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED)); A = {}
        ref = np.load(f"/data/v2/{ds}/{sub}.npz"); chs = CHS[ds]
        for rec in RECS[ds]:
            for eye, task in (("EC", "EyesClosed"), ("EO", "EyesOpen")):
                with tempfile.TemporaryDirectory() as d:
                    if ds == "dortmund":
                        name = f"{sub}_ses-{rec[0]}_task-{task}_acq-{rec[1:]}_eeg.edf"; p = os.path.join(d, name)
                        s3.download_file(BUCKET, f"ds005385/{sub}/ses-{rec[0]}/eeg/{name}", p)
                        raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR"); raw.pick([c for c in raw.ch_names if c != "Status"])
                        if list(raw.ch_names) != chs:
                            summ.setdefault("reordered", []).append(f"{rec}{eye}"); raw.reorder_channels(chs)
                    else:
                        stem = f"{sub}_ses-session{rec}_task-{task.lower()}_eeg"
                        for ext in (".vhdr", ".eeg", ".vmrk"):
                            s3.download_file(BUCKET, f"ds004148/{sub}/ses-session{rec}/eeg/{stem}{ext}", os.path.join(d, stem + ext))
                        raw = mne.io.read_raw_brainvision(os.path.join(d, stem + ".vhdr"), preload=True, verbose="ERROR")
                        up = {c.upper(): c for c in raw.ch_names}
                        raw.rename_channels({up[c.upper()]: c for c in chs if up[c.upper()] != c}); raw.pick(chs); raw.reorder_channels(chs)
                assert list(raw.ch_names) == chs
                want = ref[f"uv__{rec}__{eye}"].shape; n = want[0]
                for tag in NEWF[ds]:
                    lo, hi, notch = FILT[tag]
                    r2 = raw.copy().notch_filter(notch, verbose="ERROR").filter(lo, hi, verbose="ERROR").resample(200, verbose="ERROR")
                    x = r2.get_data() * 1e6
                    w = np.clip(np.stack([x[:, (WIN + WIN * i) * 200:(2 * WIN + WIN * i) * 200] for i in range(n)]), -30000, 30000).astype(np.float32)
                    assert w.shape == want and np.isfinite(w).all(), (tag, rec, eye, w.shape, want)
                    A[f"{tag}__{rec}__{eye}"] = w.astype(np.float16)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, ch_names=np.array(chs), **A); vol.commit(); summ["seconds"] = round(time.time() - _T0)
    except Exception:  # noqa: BLE001
        summ["status"] = "failed"; summ["traceback"] = traceback.format_exc()[-1200:]
    print(json.dumps(summ)[:500], flush=True)
    return summ


def _net(model_name, chs, dev):
    import braindecode.models as M
    import mne, torch
    info = mne.create_info(chs, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False)
    cls, repo = {"labram": (M.Labram, "braindecode/labram-pretrained"), "cbramod": (M.CBraMod, "braindecode/cbramod-pretrained"), "reve": (M.REVE, "brain-bzh/reve-base")}[model_name]
    enc = cls.from_pretrained(repo, n_chans=len(chs), n_times=1600, chs_info=info["chs"], sfreq=200).to(dev).eval()
    kw = {"ch_names": chs} if model_name == "labram" else {}
    fwd = lambda x: enc(x, return_features=True, **kw)["tokens"]  # noqa: E731
    if model_name == "reve":
        def pre(x):
            mu, sd = x.mean((0, 2), keepdim=True), x.std((0, 2), keepdim=True) + 1e-6
            return ((x - mu) / sd).clamp(-15, 15)
    else:
        pre = lambda x: x.clamp(-500, 500) / 100.0  # noqa: E731
    return enc, fwd, pre


def _src(ds, tag):
    """where the windows of a given filter live: (folder, key prefix)"""
    if tag == "f01_75":
        return f"/data/v2/{ds}", "uv"
    if tag == "f05_99":
        return (f"/data/v2/dortmund_revefilt" if ds == "dortmund" else "/data/v2/swu_revefilt"), "uv"
    return f"/data/v3/abl/{ds}", tag


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=32768)
def feats(job: str):
    """job = ds|model|filter+filter+...[|limit] -> /data/v3/feats_abl/{ds}/{model}_{filter}.pt (same layout as the version-2 feature files)"""
    import glob, os, traceback
    import numpy as np, torch
    ds, model_name, tags = job.split("|")[:3]; limit = int(job.split("|")[3]) if job.count("|") > 2 else 0
    out = {"job": job, "status": "running", "done": {}}
    try:
        dev = "cuda"; vol.reload(); chs = CHS[ds]; C = len(chs); recs = RECS[ds]
        allsubs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"/data/v2/{ds}/sub-*.npz"))
        enc, fwd, pre = _net(model_name, chs, dev); store = {}
        if model_name == "reve":
            bl = enc.transformer.layers; assert len(bl) == 22
            # input of 0-based block k = output of block k counted from 1
            hooks = {f"b{k}": bl[k][0].register_forward_pre_hook(lambda m, a_, k=k: store.__setitem__(f"b{k}", a_[0])) for k in (10, 11)}
            shape = lambda t, B: t.float().reshape(B, C, -1, t.shape[-1])  # noqa: E731  (channel-major, no extra tokens: verified by channel perturbation in wave3)
            extra = [nm for nm, _ in enc.named_parameters() if not nm.startswith("transformer.layers")]
            out["reve_non_block_parameters"] = extra[:40]; log(job, "REVE parameters outside the blocks:", extra[:40])
            with torch.no_grad():
                r = enc(torch.randn(2, C, 1600, device=dev), return_features=True)
            out["reve_return_keys"] = {k: (list(v.shape) if hasattr(v, "shape") else str(type(v))) for k, v in (r.items() if isinstance(r, dict) else [])}
            log(job, "REVE return_features keys:", out["reve_return_keys"]); assert store["b10"].shape[1] == C * 8, store["b10"].shape
        else:
            bl = enc.encoder.layers; assert len(bl) == 12
            hooks = {"b9": bl[8].register_forward_hook(lambda m, i, o: store.__setitem__("b9", o[0] if isinstance(o, (tuple, list)) else o))}
            shape = lambda t, B: t.float()  # noqa: E731  [B,C,8,200]
        amp = torch.load(f"/data/v2/feats/{ds}/classical.pt")["amp"]
        for tag in tags.split("+"):
            folder, pref = _src(ds, tag)
            have = {os.path.basename(f)[:-4] for f in glob.glob(f"{folder}/sub-*.npz")}
            subs = [s for s in allsubs if s in have]
            if limit:
                subs = subs[:limit]
            else:
                assert subs == allsubs, (tag, len(subs), len(allsubs))
            F = {e: {} for e in EYES}; n = len(subs)
            for i, sub in enumerate(subs):
                z = np.load(f"{folder}/{sub}.npz")
                for ri, rec in enumerate(recs):
                    for eye in EYES:
                        w = z[f"{pref}__{rec}__{eye}"]; h = w.shape[0] // 2
                        for hi in (0, 1):
                            x = pre(torch.tensor(w[hi * h:(hi + 1) * h].astype(np.float32)).to(dev)); acc = {}
                            with torch.no_grad():
                                for s in range(0, x.shape[0], 8):
                                    t = fwd(x[s:s + 8]).float(); B = t.shape[0]
                                    acc.setdefault("final", []).append(t)
                                    for k in hooks:
                                        acc.setdefault(k, []).append(shape(store[k], B))
                            for lay, parts in acc.items():
                                t = torch.cat(parts)
                                for ro, v in (("perchannel", t.mean((0, 2)).flatten()), ("mean", t.mean((0, 1, 2)))):
                                    nm = f"{model_name}_{tag}_{lay}_{ro}"
                                    if nm not in F[eye]:
                                        F[eye][nm] = torch.zeros(n, len(recs), 2, v.shape[0])
                                    F[eye][nm][i, ri, hi] = v.cpu()
                if (i + 1) % 50 == 0:
                    log(job, tag, i + 1, "/", n)
            bad = [f"{e}/{k}" for e in F for k, v in F[e].items() if not torch.isfinite(v).all()]
            dst = f"/data/v3/feats_abl{'_smoke' if limit else ''}/{ds}"; os.makedirs(dst, exist_ok=True)
            torch.save({"subs": subs, "F": F, "amp": amp}, f"{dst}/{model_name}_{tag}.pt"); vol.commit()
            out["done"][tag] = {"n": n, "non_finite": bad, "dims": {k: int(v.shape[-1]) for k, v in F["EC"].items()}, "at_seconds": round(time.time() - _T0)}
            log(job, tag, "saved", out["done"][tag])
            del F
        out.update(status="ok", seconds=round(time.time() - _T0))
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", job, out["traceback"])
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=49152)
def probe(job: str):
    """Window-level closed-set probe, eyes closed. job = ds|model[|limit]. Train on 8-second windows of recording 1, test on later windows."""
    import glob, os, traceback
    import numpy as np, torch
    ds, model_name = job.split("|")[:2]; limit = int(job.split("|")[2]) if job.count("|") > 1 else 0
    out = {"job": job, "status": "running"}; W = 8
    try:
        dev = "cuda"; vol.reload(); chs = CHS[ds]; C = len(chs); recs = RECS[ds]; R = len(recs)
        subs = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"/data/v2/{ds}/sub-*.npz"))
        subs = subs[:limit] if limit else subs; n = len(subs)
        z0 = np.load(f"/data/v2/{ds}/{subs[0]}.npz"); folder, pref = f"/data/v2/{ds}", "uv"
        if model_name == "ubm_base":
            from universal_brain import load_encoder
            enc = load_encoder("base", device="eeg").to(dev).eval(); pos = torch.tensor(z0["pos"], device=dev)

            def fwd(x):
                t = enc(x=x, channel_positions=pos[None].expand(x.shape[0], -1, -1)); return t.view(x.shape[0], C, -1, t.shape[-1])
            pre = None
        elif model_name == "classical":
            fwd = pre = None
        else:
            if model_name == "reve":
                folder, pref = _src(ds, "f05_99")
            enc, fwd, pre = _net(model_name, chs, dev)
        freqs = torch.fft.rfftfreq(1600, 1 / 200).to(dev); iu = torch.triu_indices(C, C, 1, device=dev); hann = torch.hann_window(1600, device=dev)
        F = {}; short = 0
        for i, sub in enumerate(subs):
            z = np.load(f"{folder}/{sub}.npz")
            for ri, rec in enumerate(recs):
                # W windows per half; a half with fewer than W windows (a few short recordings) reuses its windows cyclically
                if model_name == "ubm_base":
                    zz = np.load(f"/data/v2/{ds}/{sub}.npz") if folder != f"/data/v2/{ds}" else z
                    arrs = [zz[f"ubm__{rec}__EC__h{hi}"].astype(np.float32) for hi in (0, 1)]
                    halves = [torch.tensor(a_[np.arange(W) % a_.shape[0]]).to(dev) for a_ in arrs]; short += int(arrs[0].shape[0] < W)
                else:
                    w = z[f"{pref}__{rec}__EC"]; h = w.shape[0] // 2; short += int(h < W); ix = np.arange(W) % h
                    full = [torch.tensor(w[hi * h:(hi + 1) * h].astype(np.float32)).to(dev) for hi in (0, 1)]
                    halves = [(pre(x_) if pre is not None else x_)[ix] for x_ in full]   # each half prepared on its own with all its windows, as in version 2
                f = {}
                with torch.no_grad():
                    for hi, x in enumerate(halves):
                        if model_name == "classical":
                            xc = x - x.mean(1, keepdim=True); X = torch.fft.rfft(xc, dim=-1); pw = X.abs() ** 2
                            f.setdefault("band_power_car", []).append(torch.log(torch.stack([pw[..., (freqs >= lo) & (freqs < hi_)].mean(-1) for lo, hi_ in BANDS], -1) + 1e-12).flatten(1))
                            Xh = torch.fft.rfft(xc * hann, dim=-1); coh = []
                            for lo, hi_ in ((8, 13), (13, 30)):
                                Xb = Xh[..., (freqs >= lo) & (freqs < hi_)]; S = torch.einsum("ncf,ndf->ncd", Xb, Xb.conj()); dg = S.diagonal(dim1=1, dim2=2).real.clamp_min(1e-12).sqrt()
                                coh.append((S / (dg[:, :, None] * dg[:, None, :]))[:, iu[0], iu[1]])
                            c = torch.cat(coh, 1); f.setdefault("coh_complex_car", []).append(torch.cat([c.real, c.imag], 1))
                        else:
                            t = fwd(x).float()
                            f.setdefault(f"{model_name}_perchannel", []).append(t.mean(2).flatten(1)); f.setdefault(f"{model_name}_mean", []).append(t.mean((1, 2)))
                for nm, parts in f.items():
                    v = torch.cat(parts)     # [2W, D], first half then second half
                    if nm not in F:
                        F[nm] = torch.zeros(n, R, 2 * W, v.shape[1], device=dev)
                    F[nm][i, ri] = v
            if (i + 1) % 50 == 0:
                log(job, i + 1, "/", n)
        res, per = {}, {}
        later = [2, 3] if ds == "dortmund" else [2]
        lab = torch.arange(n, device=dev)
        for nm, T in F.items():
            assert torch.isfinite(T).all(), nm
            res[nm] = {}
            for tname, tr_w in (("half_of_recording1", slice(0, W)), ("all_of_recording1", slice(0, 2 * W))):
                Xtr = T[:, 0, tr_w].reshape(-1, T.shape[-1]); ytr = lab.repeat_interleave(Xtr.shape[0] // n)
                keep = Xtr.std(0) > 1e-6; mu, sd = Xtr[:, keep].mean(0), Xtr[:, keep].std(0)
                Ztr = ((Xtr[:, keep] - mu) / sd).double(); Kt = Ztr @ Ztr.T
                Y = torch.nn.functional.one_hot(ytr, n).double()
                al = torch.linalg.solve(Kt + 0.1 * Kt.diag().mean() * torch.eye(len(Kt), dtype=torch.double, device=dev), Y)
                tests = {"same_day": [(1, slice(0, 2 * W))], "later_visit": [(r, slice(0, 2 * W)) for r in later]}
                if tname == "half_of_recording1":
                    tests = {"in_recording": [(0, slice(W, 2 * W))], **tests}
                for tn, units in tests.items():
                    wa, va = [], []
                    for r, sl in units:
                        Xt = T[:, r, sl]; nw = Xt.shape[1]
                        pr = ((((Xt.reshape(-1, T.shape[-1])[:, keep] - mu) / sd).double() @ Ztr.T) @ al).argmax(1).reshape(n, nw)
                        wa.append((pr == lab[:, None]).float().mean(1)); va.append((torch.nn.functional.one_hot(pr, n).sum(1).argmax(1) == lab).float())
                    wa, va = torch.stack(wa).mean(0), torch.stack(va).mean(0)
                    res[nm][f"{tname}->{tn}"] = {"window_accuracy": float(wa.mean()), "majority_vote_accuracy": float(va.mean())}
                    per[f"{nm}|{tname}->{tn}"] = {"window": np.round(wa.cpu().numpy(), 4).tolist(), "vote": np.round(va.cpu().numpy(), 4).tolist()}
            x = res[nm]
            log(f"[{job}] {nm:28s} " + " | ".join(f"{k}: win {v['window_accuracy'] * 100:5.1f} vote {v['majority_vote_accuracy'] * 100:5.1f}" for k, v in x.items()))
        out.update(status="ok", results=res, perperson=per, n=n, windows_per_half=W, short_recordings=short, seconds=round(time.time() - _T0))
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"; out["traceback"] = traceback.format_exc(); log("!!!!! FAILED", job, out["traceback"])
    return out


@app.local_entrypoint()
def main(stage: str, limit: int = 0, only: str = ""):
    import collections, pathlib
    here = pathlib.Path(__file__).parent / "results"; sm = "_smoke" if limit else ""
    dsubs = [r["sub"] for r in json.loads((here / "dortmund_prep.json").read_text())]
    dss = [d for d in ("swu", "dortmund") if not only or d in only.split(",")]
    if stage == "prep":
        jobs = []
        for d in dss:
            s = [f"{d}|{x}" for x in (dsubs if d == "dortmund" else [f"sub-{i:02d}" for i in range(1, 61)])]
            jobs += s[:limit] if limit else s
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in prep.map(jobs, return_exceptions=True)]
        print("prep statuses:", dict(collections.Counter(r["status"] for r in res)), "cpu-seconds:", sum(r.get("seconds", 0) for r in res), flush=True)
        for r in res:
            if r["status"] not in ("ok", "cached"):
                print("   BAD", json.dumps(r)[:900], flush=True)
        print("reordered:", [(r["job"], r["reordered"]) for r in res if r.get("reordered")], flush=True)
        (here / f"v3_ablations_prep{sm}.json").write_text(json.dumps(res, indent=1, default=str))
    elif stage == "feats":
        jobs = [f"{d}|reve|" + "+".join(["f01_75", "f05_75", "f01_99", "f05_99"] + (["f05_99n100"] if d == "swu" else [])) for d in dss] + [f"{d}|cbramod|f01_75+f03_75" for d in dss]
        jobs = [j + (f"|{limit}" if limit else "") for j in jobs]
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in feats.map(jobs, return_exceptions=True)]
        for j, r in zip(jobs, res):
            print(j, "->", r.get("status"), "s", r.get("seconds"), json.dumps(r.get("done"))[:1500], (r.get("traceback") or r.get("error") or "")[-900:], flush=True)
            print("   REVE extras:", r.get("reve_return_keys"), (r.get("reve_non_block_parameters") or [])[:40], flush=True) if "reve" in j else None
        print("gpu-seconds:", sum(r.get("seconds") or 0 for r in res), flush=True)
        (here / f"v3_ablations_feats{sm}.json").write_text(json.dumps(res, indent=1, default=str))
    elif stage == "probe":
        jobs = [f"{d}|{m}" + (f"|{limit}" if limit else "") for d in dss for m in ("classical", "ubm_base", "labram", "cbramod", "reve")]
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in probe.map(jobs, return_exceptions=True)]
        pp = {}
        for j, r in zip(jobs, res):
            print(j, "->", r.get("status"), "n", r.get("n"), "s", r.get("seconds"), (r.get("traceback") or r.get("error") or "")[-900:], flush=True)
            pp[j] = r.pop("perperson", {})
        print("gpu-seconds:", sum(r.get("seconds") or 0 for r in res), flush=True)
        (here / f"v3_ablations_probe{sm}.json").write_text(json.dumps(res, indent=1, default=str)); (here / f"v3_ablations_probe{sm}_perperson.json").write_text(json.dumps(pp))
