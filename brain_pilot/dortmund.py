"""Cross-day test: do per-person adapters identify the same person five years later?

Data: Dortmund Vital Study resting EEG (OpenNeuro ds005385, CC0), the 208 adults with two sessions
about five years apart. Each session has a block recorded before ("pre") and after ("post") two
hours of tasks, with the cap left on. Four recording sets per person: 1pre, 1post, 2pre, 2post.
  same day   : 1pre <-> 1post, 2pre <-> 2post   (same cap placement)
  five years : session 1 <-> session 2           (new cap placement, five years of ageing)
Everything is stored on the Modal volume "brain-pilot" under /data/dvs.
"""
import json
import math
import time

import modal

app = modal.App("brain-pilot-dortmund")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("universal-brain", "boto3", "pandas", "scikit-learn")
    .env({"HF_HOME": "/tmp/hf"})
)
BUCKET, DS = "openneuro.org", "ds005385"
SETS = ["1pre", "1post", "2pre", "2post"]
WIN_S, MODEL, RANK, SCALE, LR, MIN_WIN = 8, "tiny", 4, 2.0, 1e-3, 24
_T0, _STAGE = time.time(), ["start"]


def stage(name):
    _STAGE[0] = name
    log(f"===== STAGE {name} =====")


def log(*args):
    mem = ""
    try:
        import torch
        if torch.cuda.is_available():
            mem = f" vram={torch.cuda.memory_allocated() / 2**30:.1f}/{torch.cuda.max_memory_allocated() / 2**30:.1f}G"
    except Exception:  # noqa: BLE001
        pass
    print(f"[t+{time.time() - _T0:7.1f}s {_STAGE[0]}{mem}]", *args, flush=True)


def _s3():
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


@app.function(image=image, volumes={"/data": vol}, timeout=900)
def plan(n: int):
    import io, os
    import pandas as pd
    pt = pd.read_csv(io.BytesIO(_s3().get_object(Bucket=BUCKET, Key=f"{DS}/participants.tsv")["Body"].read()), sep="\t")
    os.makedirs("/data/dvs", exist_ok=True)
    pt.to_csv("/data/dvs/participants.tsv", sep="\t", index=False)
    vol.commit()
    two = pt[(pt["session1"] == "yes") & (pt["session2"] == "yes")]
    log("participants", len(pt), "with two sessions", len(two))
    return two["participant_id"].tolist()[:n]


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=2, memory=8192, max_containers=30, retries=1)
def prep_subject(sub: str, force: bool = False):
    import os, tempfile, traceback
    import mne, numpy as np, torch
    from universal_brain import load_processor

    stage(f"prep {sub}")
    out_path = f"/data/dvs/{sub}.npz"
    summ = {"sub": sub, "status": "ok", "files": {}, "errors": {}}
    if os.path.exists(out_path) and not force:
        summ["status"] = "cached"
        return summ
    t0 = time.time()
    try:
        s3 = _s3()
        proc = load_processor(MODEL, device="eeg")
        arrays, pos = {}, None
        for ses in ("1", "2"):
            for acq in ("pre", "post"):
                xs = []
                for task in ("EyesClosed", "EyesOpen"):
                    name = f"{sub}_ses-{ses}_task-{task}_acq-{acq}_eeg.edf"
                    try:
                        with tempfile.TemporaryDirectory() as d:
                            p = os.path.join(d, name)
                            s3.download_file(BUCKET, f"{DS}/{sub}/ses-{ses}/eeg/{name}", p)
                            raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR")
                            if pos is None:
                                summ["ch_names"] = raw.ch_names[:8] + ["..."] + raw.ch_names[-3:]
                                summ["n_ch"], summ["sfreq"] = len(raw.ch_names), raw.info["sfreq"]
                            raw.set_montage("standard_1005", match_case=False, on_missing="raise")
                            dur = raw.times[-1]
                            n = int((dur - 2 * WIN_S) // WIN_S)
                            inp = proc(raw, starts=[WIN_S + WIN_S * i for i in range(n)], duration=WIN_S)
                        x = inp["x"]
                        if not torch.isfinite(x).all():
                            raise ValueError("non-finite values")
                        xs.append(x)
                        if pos is None:
                            pos = inp["channel_positions"][0].numpy().astype(np.float32)
                            summ["pos_shape"] = list(pos.shape)
                            summ["pos_n_unique_rows"] = int(len(np.unique(pos.round(5), axis=0)))
                        summ["files"][f"{ses}{acq}_{task}"] = {"n": int(x.shape[0]), "shape": list(x.shape), "dur": float(dur),
                                                               "std": float(x.std()), "absmax": float(x.abs().max())}
                    except Exception:  # noqa: BLE001
                        summ["errors"][f"{ses}{acq}_{task}"] = traceback.format_exc()[-700:]
                if xs:
                    arrays[f"x__{ses}{acq}"] = torch.cat(xs).numpy().astype(np.float16)
        summ["n"] = {k[3:]: int(v.shape[0]) for k, v in arrays.items()}
        summ["seconds"] = time.time() - t0
        if pos is not None and len(arrays) == 4:
            np.savez(out_path, pos=pos, **arrays)
            vol.commit()
        else:
            summ["status"] = "incomplete"
    except Exception:  # noqa: BLE001
        summ["status"] = "failed"
        summ["traceback"] = traceback.format_exc()
    log(json.dumps({k: v for k, v in summ.items() if k != "files"})[:1200])
    return summ


def _load(sub, device):
    import numpy as np, torch
    z = np.load(f"/data/dvs/{sub}.npz")
    return {s: torch.tensor(z[f"x__{s}"]).to(device) for s in SETS}, torch.tensor(z["pos"], device=device)


class Lora:
    def __init__(self, enc, device):
        import torch
        self.torch = torch
        self.mods = [(n, m) for n, m in enc.named_modules() if n.endswith(("attention.wq", "attention.wv"))]
        self.shapes = [tuple(m.weight.shape) for _, m in self.mods]
        self.on, self.A, self.B, self.device = False, None, None, device
        for i, (_, m) in enumerate(self.mods):
            m.register_forward_hook(self._hook(i))

    def _hook(self, i):
        F = self.torch.nn.functional

        def hook(module, inp, out):
            if not self.on:
                return None
            return out + F.linear(F.linear(inp[0], self.A[i].to(out.dtype)), self.B[i].to(out.dtype)) * SCALE
        return hook

    def init(self, seed):
        torch = self.torch
        g = torch.Generator().manual_seed(seed)
        self.A = [(torch.randn(RANK, s[1], generator=g) / math.sqrt(s[1])).to(self.device).requires_grad_() for s in self.shapes]
        self.B = [torch.zeros(s[0], RANK, device=self.device, requires_grad=True) for s in self.shapes]
        return self.A + self.B

    def load(self, A, B):
        self.A = [a.to(self.device).float() for a in A]
        self.B = [b.to(self.device).float() for b in B]

    def export(self):
        torch = self.torch
        return torch.stack([a.detach().cpu() for a in self.A]), torch.stack([b.detach().cpu() for b in self.B])


def _mask(x, gen, frac=0.5):
    import torch
    b, c, t = x.shape
    p = t // 100
    m = torch.rand(b, c, p, generator=gen, device=x.device) < frac
    return x.view(b, c, p, 100).masked_fill(m[..., None], 0.0).view(b, c, t)


def _tokens(enc, x, pos):
    return enc(x=x, channel_positions=pos[None].expand(x.shape[0], -1, -1))


def _eval_loss(enc, lora, x, pos, on, bs=16):
    import torch
    gen = torch.Generator(device=x.device).manual_seed(123)
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, x.shape[0], bs):
            xb = x[s:s + bs].float()
            lora.on = False
            t = _tokens(enc, xb, pos)
            lora.on = on
            st = _tokens(enc, _mask(xb, gen), pos)
            lora.on = False
            tot += (((st - t) ** 2).mean() / t.var()).item() * xb.shape[0]
            n += xb.shape[0]
    return tot / n


@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=24576)
def train_chunk(subs: list, steps: int = 100, bs: int = 8, force: bool = False):
    import os, traceback
    import torch
    from universal_brain import load_encoder

    dev = "cuda"
    res = {"status": "running", "subjects": {}, "errors": {}}
    try:
        stage("load_model")
        vol.reload()
        os.makedirs("/data/dvs_adapters", exist_ok=True)
        enc = load_encoder(MODEL, device="eeg").to(dev).eval()
        enc.requires_grad_(False)
        lora = Lora(enc, dev)
        log(f"LoRA on {len(lora.mods)} modules")
        bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
        for si, sub in enumerate(subs):
            stage(f"train {sub} ({si + 1}/{len(subs)})")
            out_path = f"/data/dvs_adapters/{sub}.pt"
            if os.path.exists(out_path) and not force:
                res["subjects"][sub] = "cached"
                continue
            try:
                if not os.path.exists(f"/data/dvs/{sub}.npz"):
                    res["errors"][sub] = "no prepared data"
                    continue
                t_sub = time.time()
                sets, pos = _load(sub, dev)
                if min(len(v) for v in sets.values()) < MIN_WIN:
                    res["errors"][sub] = f"too few windows { {k: len(v) for k, v in sets.items()} }"
                    log("skip:", res["errors"][sub])
                    continue
                rec = {"n": {k: len(v) for k, v in sets.items()}, "lora": {}, "feat": {}, "curve": {}}
                for name, x in sets.items():
                    xf = x.float()
                    spec = torch.fft.rfft(xf, dim=-1).abs() ** 2
                    freqs = torch.fft.rfftfreq(xf.shape[-1], 1 / 200).to(dev)
                    bp = torch.stack([spec[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in bands], -1)
                    rec["feat"][f"spec_{name}"] = torch.log(bp.mean(0) + 1e-12).flatten().cpu()
                    with torch.no_grad():
                        lora.on = False
                        toks = torch.cat([_tokens(enc, xf[s:s + 16], pos).mean(1) for s in range(0, len(xf), 16)])
                    rec["feat"][f"emb_{name}"] = torch.cat([toks.mean(0), toks.std(0)]).cpu()
                for k, name in enumerate(SETS):
                    x = sets[name]
                    opt = torch.optim.AdamW(lora.init(0), lr=LR, weight_decay=0.0)
                    g = torch.Generator(device=dev).manual_seed(k)
                    curve = []
                    for step in range(steps):
                        xb = x[torch.randint(0, len(x), (bs,), generator=g, device=dev)].float()
                        with torch.no_grad():
                            lora.on = False
                            t = _tokens(enc, xb, pos)
                        lora.on = True
                        st = _tokens(enc, _mask(xb, g), pos)
                        lora.on = False
                        loss = ((st - t) ** 2).mean() / t.var()
                        opt.zero_grad(); loss.backward(); opt.step()
                        if not math.isfinite(loss.item()):
                            raise RuntimeError(f"non-finite loss at step {step}")
                        if step % 10 == 0 or step == steps - 1:
                            curve.append(round(loss.item(), 5))
                    A, B = lora.export()
                    rec["lora"][name] = (A.half(), B.half())
                    rec["curve"][name] = curve
                torch.save(rec, out_path)
                vol.commit()
                res["subjects"][sub] = {"seconds": time.time() - t_sub, "n": rec["n"]}
                log(f"done {sub}: {time.time() - t_sub:.1f}s windows {rec['n']} curve 1pre {rec['curve']['1pre'][:2]}..{rec['curve']['1pre'][-1:]}")
            except Exception:  # noqa: BLE001
                res["errors"][sub] = traceback.format_exc()
                log("!!!!! FAILED", sub, res["errors"][sub])
        res["status"] = "ok"
    except BaseException:  # noqa: BLE001
        res["status"] = f"failed in stage {_STAGE[0]}"
        res["traceback"] = traceback.format_exc()
        log("!!!!! FAILED in stage", _STAGE[0], res["traceback"])
    return res


@app.function(image=image, volumes={"/data": vol}, timeout=3600, gpu="L40S", memory=49152)
def analyze(n_others: int = 3):
    import glob, os, traceback
    import numpy as np, torch
    out = {"status": "running"}
    try:
        stage("load_adapters")
        vol.reload()
        recs = {os.path.basename(f)[:-3]: torch.load(f, weights_only=False) for f in sorted(glob.glob("/data/dvs_adapters/*.pt"))}
        subs = sorted(recs)
        n = len(subs)
        out.update(n_subjects=n, chance_top1=1 / n)
        log(f"{n} subjects")

        def delta(sub, name):
            A, B = recs[sub]["lora"][name]
            return torch.bmm(B.float(), A.float()).flatten()

        feats = {"adapter": {s: torch.stack([delta(x, s) for x in subs]).cuda() for s in SETS},
                 "spectral": {s: torch.stack([recs[x]["feat"][f"spec_{s}"] for x in subs]).cuda() for s in SETS},
                 "embedding": {s: torch.stack([recs[x]["feat"][f"emb_{s}"] for x in subs]).cuda() for s in SETS}}

        def ident(q, g, standardize):
            q, g = q - q.mean(0), g - g.mean(0)
            if standardize:
                keep = (q.std(0) > 1e-4) & (g.std(0) > 1e-4)
                q, g = q[:, keep] / q[:, keep].std(0), g[:, keep] / g[:, keep].std(0)
            q, g = torch.nn.functional.normalize(q, dim=1), torch.nn.functional.normalize(g, dim=1)
            sim = q @ g.T
            rank = (sim > sim.diag()[:, None]).sum(1)
            return {"top1": float((rank == 0).float().mean()), "top5": float((rank < 5).float().mean()),
                    "mean_rank": float(rank.float().mean()) + 1, "own_sim": float(sim.diag().mean()),
                    "other_sim": float((sim.sum() - sim.diag().sum()) / (n * n - n))}

        def avg(pairs, F, standardize):
            rs = [ident(F[a], F[b], standardize) for a, b in pairs] + [ident(F[b], F[a], standardize) for a, b in pairs]
            return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}

        stage("identity")
        same_day = [("1pre", "1post"), ("2pre", "2post")]
        five_years = [("1pre", "2pre"), ("1post", "2post"), ("1pre", "2post"), ("1post", "2pre")]
        idn = {}
        for name, F in feats.items():
            std = name != "adapter"
            Fs = dict(F, s1=(F["1pre"] + F["1post"]) / 2, s2=(F["2pre"] + F["2post"]) / 2)
            idn[name] = {"same_day_2h_apart": avg(same_day, F, std), "five_years_apart": avg(five_years, F, std),
                         "five_years_apart_whole_session": avg([("s1", "s2")], Fs, std)}
            for k, v in idn[name].items():
                log(f"[identity] {name:10s} {k:32s} top1 {v['top1']:.3f} top5 {v['top5']:.3f} mean rank {v['mean_rank']:.1f} "
                    f"own sim {v['own_sim']:.3f} other sim {v['other_sim']:.3f}")
        out["identity"] = idn

        stage("own_vs_other")
        from universal_brain import load_encoder
        enc = load_encoder(MODEL, device="eeg").cuda().eval()
        enc.requires_grad_(False)
        lora = Lora(enc, "cuda")
        rng = np.random.default_rng(0)
        rows = []
        for i, sub in enumerate(subs):
            sets, pos = _load(sub, "cuda")
            lora.load(*recs[sub]["lora"]["1pre"])
            r = {"none_2pre": _eval_loss(enc, lora, sets["2pre"], pos, False), "own_same_day": _eval_loss(enc, lora, sets["1post"], pos, True),
                 "none_1post": _eval_loss(enc, lora, sets["1post"], pos, False), "own_5y": _eval_loss(enc, lora, sets["2pre"], pos, True)}
            o1, o2 = [], []
            for j in rng.choice([k for k in range(n) if k != i], size=min(n_others, n - 1), replace=False):
                lora.load(*recs[subs[j]]["lora"]["1pre"])
                o1.append(_eval_loss(enc, lora, sets["1post"], pos, True))
                o2.append(_eval_loss(enc, lora, sets["2pre"], pos, True))
            r["other_same_day"], r["other_5y"] = float(np.mean(o1)), float(np.mean(o2))
            rows.append(r)
            if (i + 1) % 40 == 0:
                log(f"[own_vs_other] {i + 1}/{n}")
        M = {k: np.array([r[k] for r in rows]) for k in rows[0]}

        def paired(a, b):
            d = a - b
            return {"rel_pct": float(100 * d.mean() / b.mean()), "t": float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)) + 1e-12)),
                    "share_own_better": float((d < 0).mean())}
        out["personalization"] = {"mean_loss": {k: float(v.mean()) for k, v in M.items()},
                                  "own_vs_other_same_day": paired(M["own_same_day"], M["other_same_day"]),
                                  "own_vs_other_5y": paired(M["own_5y"], M["other_5y"])}
        log("[personalization]", json.dumps(out["personalization"]))
        out["status"] = "ok"
    except BaseException:  # noqa: BLE001
        out["status"] = f"failed in stage {_STAGE[0]}"
        out["traceback"] = traceback.format_exc()
        log("!!!!! FAILED in stage", _STAGE[0], out["traceback"])
    finally:
        import os
        os.makedirs("/data/results", exist_ok=True)
        with open("/data/results/dortmund_analyze.json", "w") as f:
            json.dump(out, f, indent=1, default=str)
        vol.commit()
    return out


@app.local_entrypoint()
def main(stage: str = "prep", n: int = 2, steps: int = 100, chunks: int = 1, force: bool = False):
    import pathlib
    outdir = pathlib.Path(__file__).parent / "results"
    outdir.mkdir(exist_ok=True)

    def save(name, obj):
        (outdir / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str))
        print("saved", name, flush=True)

    subs = plan.remote(n)
    print(f"stage={stage}: {len(subs)} subjects", flush=True)
    if stage == "prep":
        res = list(prep_subject.map(subs, kwargs={"force": force}, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        import collections
        print("prep statuses:", dict(collections.Counter(r.get("status") for r in res)), flush=True)
        for r in res[:2]:
            print(json.dumps(r, default=str)[:2500], flush=True)
        save("dortmund_prep", res)
    elif stage == "train":
        res = list(train_chunk.map([subs[i::chunks] for i in range(chunks)], kwargs={"steps": steps, "force": force}, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        for r in res:
            print("chunk status:", r.get("status"), "| done", len(r.get("subjects", {})), "| errors", len(r.get("errors", {})), flush=True)
        save("dortmund_train", res)
    elif stage == "analyze":
        res = analyze.remote()
        print("status:", res.get("status"), flush=True)
        save("dortmund_analyze", res)
