"""Pilot: are per-person adapters of the Universal Brain Model a fingerprint of the person?

Data: Healthy Brain Network EEG, release 1 (OpenNeuro ds005505, public bucket). Everything
is stored on the Modal volume "brain-pilot"; nothing is written to the local machine except
small result/summary JSON files.

Stages (modal run pilot.py --stage <name>):
  prep     download each subject's recordings, preprocess with the model's own processor,
           keep 8-second windows as float16 on the volume, delete the raw files
  train    per subject: baseline features, then LoRA adapters (2 recording sets x seeds)
           trained with a label-free objective (match the frozen model's clean-input
           tokens from a half-masked input)
  analyze  identity and trait read-out from adapter weights vs baselines; does a person's
           own adapter beat someone else's
"""
import json
import math
import time

import modal

app = modal.App("brain-pilot")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("universal-brain", "boto3", "pandas", "scikit-learn")
    .env({"HF_HOME": "/tmp/hf"})
)
BUCKET, DS = "openneuro.org", "ds005505"
SET_A = ["RestingState", "DespicableMe", "ThePresent", "contrastChangeDetection_run-1", "surroundSupp_run-1", "symbolSearch"]
SET_B = ["FunwithFractals", "DiaryOfAWimpyKid", "contrastChangeDetection_run-2", "contrastChangeDetection_run-3",
         "surroundSupp_run-2", "seqLearning6target", "seqLearning8target"]
WIN_S, MAX_WIN, MIN_WIN_SET = 8, 30, 40
MODEL = "tiny"
RANK, SCALE, LR = 4, 2.0, 1e-3

_T0 = time.time()
_STAGE = ["start"]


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


# ------------------------------------------------------------------ prep
@app.function(image=image, volumes={"/data": vol}, timeout=900, cpu=1)
def plan(n: int):
    """First n subjects of the release with resting state available, plus their open labels."""
    import io, os
    import pandas as pd
    pt = pd.read_csv(io.BytesIO(_s3().get_object(Bucket=BUCKET, Key=f"{DS}/participants.tsv")["Body"].read()), sep="\t")
    log("participants:", len(pt), "columns:", list(pt.columns))
    ok = pt[pt["RestingState"].isin(["available", "caution"])]
    os.makedirs("/data/hbn", exist_ok=True)
    pt.to_csv("/data/hbn/participants.tsv", sep="\t", index=False)
    vol.commit()
    return ok["participant_id"].tolist()[:n]


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=2, memory=12288, max_containers=25, retries=1)
def prep_subject(sub: str, force: bool = False):
    import os, tempfile, traceback
    import numpy as np, torch
    from universal_brain import load_processor

    stage(f"prep {sub}")
    out_path = f"/data/hbn/{sub}.npz"
    summ = {"sub": sub, "status": "ok", "tasks": {}, "errors": {}}
    if os.path.exists(out_path) and not force:
        summ["status"] = "cached"
        return summ
    t0 = time.time()
    try:
        s3 = _s3()
        keys = [o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET, Prefix=f"{DS}/{sub}/eeg/").get("Contents", [])]
        sets = [k for k in keys if k.endswith("_eeg.set")]
        proc = load_processor(MODEL, device="eeg")
        arrays, pos = {}, None
        for k in sets:
            task = k.split("_task-")[1].split("_eeg.set")[0]
            if task not in SET_A + SET_B:
                continue
            try:
                meta = json.loads(s3.get_object(Bucket=BUCKET, Key=k.replace("_eeg.set", "_eeg.json"))["Body"].read())
                dur = float(meta.get("RecordingDuration", 0))
                n = min(MAX_WIN, int((dur - 2 * WIN_S) // WIN_S))
                if n < 5:
                    summ["errors"][task] = f"too short ({dur:.0f}s)"
                    continue
                with tempfile.TemporaryDirectory() as d:
                    p = os.path.join(d, os.path.basename(k))
                    s3.download_file(BUCKET, k, p)
                    inp = proc(p, starts=[WIN_S + WIN_S * i for i in range(n)], duration=WIN_S)
                x = inp["x"]
                if not torch.isfinite(x).all():
                    summ["errors"][task] = "non-finite values"
                    continue
                arrays[f"x__{task}"] = x.numpy().astype(np.float16)
                if pos is None:
                    pos = inp["channel_positions"][0].numpy().astype(np.float32)
                    summ["pos_shape"] = list(pos.shape)
                    summ["pos_absmean"] = float(np.abs(pos).mean())
                    summ["pos_n_unique_rows"] = int(len(np.unique(pos.round(5), axis=0)))
                summ["tasks"][task] = {"n": int(x.shape[0]), "shape": list(x.shape), "dur_s": dur, "sfreq": meta.get("SamplingFrequency"),
                                       "std": float(x.std()), "absmax": float(x.abs().max())}
            except Exception:  # noqa: BLE001
                summ["errors"][task] = traceback.format_exc()[-600:]
        nA = sum(v["n"] for t, v in summ["tasks"].items() if t in SET_A)
        nB = sum(v["n"] for t, v in summ["tasks"].items() if t in SET_B)
        summ.update(nA=nA, nB=nB, seconds=time.time() - t0)
        if pos is not None and nA and nB:
            np.savez(out_path, pos=pos, **arrays)
            vol.commit()
        else:
            summ["status"] = "no usable data"
    except Exception:  # noqa: BLE001
        summ["status"] = "failed"
        summ["traceback"] = traceback.format_exc()
    log(json.dumps({k: v for k, v in summ.items() if k != "tasks"})[:900])
    return summ


# ------------------------------------------------------------------ model helpers
def _load_sets(sub, device):
    import numpy as np, torch
    z = np.load(f"/data/hbn/{sub}.npz")
    pos = torch.tensor(z["pos"], device=device)
    sets = {}
    for name, tasks in (("A", SET_A), ("B", SET_B)):
        xs = [torch.tensor(z[f"x__{t}"]) for t in tasks if f"x__{t}" in z.files]
        sets[name] = torch.cat(xs).to(device) if xs else None  # float16 [n, C, T]
    return sets, pos


class Lora:
    """LoRA on the attention query and value projections, applied through forward hooks."""

    def __init__(self, enc, device):
        import torch
        self.torch = torch
        self.mods = [(n, m) for n, m in enc.named_modules() if n.endswith(("attention.wq", "attention.wv"))]
        self.shapes = [tuple(m.weight.shape) for _, m in self.mods]
        self.on, self.A, self.B = False, None, None
        for i, (_, m) in enumerate(self.mods):
            m.register_forward_hook(self._hook(i))
        self.device = device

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
    """Zero out a random half of the (channel, 0.5-second patch) blocks."""
    import torch
    b, c, t = x.shape
    p = t // 100
    m = torch.rand(b, c, p, generator=gen, device=x.device) < frac
    return x.view(b, c, p, 100).masked_fill(m[..., None], 0.0).view(b, c, t)


def _tokens(enc, x, pos):
    return enc(x=x, channel_positions=pos[None].expand(x.shape[0], -1, -1))


def _eval_loss(enc, lora, x, pos, on, bs=16):
    """Masked-input-to-clean-token loss with a fixed mask, adapter on or off."""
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


# ------------------------------------------------------------------ train
@app.function(image=image, volumes={"/data": vol}, timeout=7200, gpu="L40S", memory=24576)
def train_chunk(subs: list, steps: int = 100, bs: int = 8, seeds: tuple = (0, 1), force: bool = False):
    import os, traceback
    import torch
    from universal_brain import load_encoder

    dev = "cuda"
    res = {"status": "running", "subjects": {}, "errors": {}}
    try:
        stage("load_model")
        vol.reload()
        os.makedirs("/data/adapters", exist_ok=True)
        enc = load_encoder(MODEL, device="eeg").to(dev).eval()
        enc.requires_grad_(False)
        lora = Lora(enc, dev)
        log(f"encoder {MODEL}: {sum(p.numel() for p in enc.parameters()) / 1e6:.1f}M params; LoRA on {len(lora.mods)} modules, "
            f"types {sorted({type(m).__name__ for _, m in lora.mods})}, shapes {sorted(set(lora.shapes))}, "
            f"adapter params {sum(RANK * (s[0] + s[1]) for s in lora.shapes)}")
        bands = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
        for si, sub in enumerate(subs):
            stage(f"train {sub} ({si + 1}/{len(subs)})")
            out_path = f"/data/adapters/{sub}.pt"
            if os.path.exists(out_path) and not force:
                res["subjects"][sub] = "cached"
                continue
            try:
                t_sub = time.time()
                sets, pos = _load_sets(sub, dev)
                if sets["A"] is None or sets["B"] is None or min(len(sets["A"]), len(sets["B"])) < MIN_WIN_SET:
                    res["errors"][sub] = f"too few windows A={None if sets['A'] is None else len(sets['A'])} B={None if sets['B'] is None else len(sets['B'])}"
                    log("skip:", res["errors"][sub])
                    continue
                rec = {"n": {k: len(v) for k, v in sets.items()}, "A": {}, "B": {}, "feat": {}, "eval": {}, "curve": {}}
                # baselines: band power per channel, and the frozen model's mean token
                for name, x in sets.items():
                    xf = x.float()
                    spec = torch.fft.rfft(xf, dim=-1).abs() ** 2
                    freqs = torch.fft.rfftfreq(xf.shape[-1], 1 / 200).to(dev)
                    bp = torch.stack([spec[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in bands], -1)  # [n, C, 5]
                    rec["feat"][f"spec_{name}"] = torch.log(bp.mean(0) + 1e-12).flatten().cpu()
                    toks = []
                    with torch.no_grad():
                        lora.on = False
                        for s in range(0, len(xf), 16):
                            toks.append(_tokens(enc, xf[s:s + 16], pos).mean(1))
                    toks = torch.cat(toks)
                    rec["feat"][f"emb_{name}"] = torch.cat([toks.mean(0), toks.std(0)]).cpu()
                for seed in seeds:
                    for name, other in (("A", "B"), ("B", "A")):
                        x = sets[name]
                        params = lora.init(seed)
                        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
                        g = torch.Generator(device=dev).manual_seed(1000 * seed + (0 if name == "A" else 1))
                        curve = []
                        for step in range(steps):
                            idx = torch.randint(0, len(x), (bs,), generator=g, device=dev)
                            xb = x[idx].float()
                            with torch.no_grad():
                                lora.on = False
                                t = _tokens(enc, xb, pos)
                            lora.on = True
                            st = _tokens(enc, _mask(xb, g), pos)
                            lora.on = False
                            loss = ((st - t) ** 2).mean() / t.var()
                            if step == 0 and si == 0:
                                log(f"grad check: tokens {tuple(st.shape)}, loss.requires_grad={loss.requires_grad}")
                            opt.zero_grad(); loss.backward()
                            if step == 0 and si == 0:
                                log(f"grad check: |grad B| sum {sum(p.grad.abs().sum().item() for p in lora.B):.3e}")
                            opt.step()
                            if not math.isfinite(loss.item()):
                                raise RuntimeError(f"non-finite loss at step {step}")
                            if step % 10 == 0 or step == steps - 1:
                                curve.append(round(loss.item(), 5))
                        A, B = lora.export()
                        rec[name][seed] = (A.half(), B.half())
                        rec["curve"][f"{name}{seed}"] = curve
                        xe = sets[other][:32]
                        rec["eval"][f"{name}{seed}"] = {"none": _eval_loss(enc, lora, xe, pos, False), "own": _eval_loss(enc, lora, xe, pos, True)}
                torch.save(rec, out_path)
                vol.commit()
                res["subjects"][sub] = {"seconds": time.time() - t_sub, "n": rec["n"], "eval": rec["eval"],
                                        "curve_A0": rec["curve"].get("A0")}
                log(f"done {sub}: {time.time() - t_sub:.1f}s windows {rec['n']} eval {json.dumps(rec['eval'])[:300]} "
                    f"curve A0 {rec['curve'].get('A0', [])[:3]}..{rec['curve'].get('A0', [])[-1:]}")
            except Exception:  # noqa: BLE001
                res["errors"][sub] = traceback.format_exc()
                log("!!!!! FAILED", sub, res["errors"][sub])
        res["status"] = "ok"
    except BaseException:  # noqa: BLE001
        res["status"] = f"failed in stage {_STAGE[0]}"
        res["traceback"] = traceback.format_exc()
        log("!!!!! FAILED in stage", _STAGE[0], res["traceback"])
    return res


# ------------------------------------------------------------------ analyze
@app.function(image=image, volumes={"/data": vol}, timeout=3600, gpu="L40S", memory=49152)
def analyze(n_others: int = 3):
    import glob, os, traceback
    import numpy as np, pandas as pd, torch
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegressionCV, RidgeCV
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    out = {"status": "running"}
    try:
        stage("load_adapters")
        vol.reload()
        files = sorted(glob.glob("/data/adapters/*.pt"))
        recs = {os.path.basename(f)[:-3]: torch.load(f, weights_only=False) for f in files}
        subs = sorted(recs)
        n = len(subs)
        seeds = sorted(recs[subs[0]]["A"].keys())
        out.update(n_subjects=n, seeds=seeds, chance_top1=1 / n)
        log(f"{n} subjects, seeds {seeds}")

        def delta(sub, name, seed):
            A, B = recs[sub][name][seed]
            return torch.bmm(B.float(), A.float()).flatten()  # the weight change itself, independent of the LoRA basis

        D = {(name, seed): torch.stack([delta(s, name, seed) for s in subs]).cuda() for name in "AB" for seed in seeds}
        F = {k: torch.stack([recs[s]["feat"][k] for s in subs]).cuda() for k in recs[subs[0]]["feat"]}
        log("delta matrix", tuple(D[("A", seeds[0])].shape), "features", {k: tuple(v.shape) for k, v in F.items()})

        def ident(q, g, standardize=False):
            q, g = q - q.mean(0), g - g.mean(0)
            if standardize:
                keep = (q.std(0) > 1e-4) & (g.std(0) > 1e-4)  # drop constant columns (e.g. the reference channel)
                q, g = q[:, keep], g[:, keep]
                q, g = q / q.std(0), g / g.std(0)
            q, g = torch.nn.functional.normalize(q, dim=1), torch.nn.functional.normalize(g, dim=1)
            sim = q @ g.T
            rank = (sim > sim.diag()[:, None]).sum(1)
            return {"top1": float((rank == 0).float().mean()), "top5": float((rank < 5).float().mean()),
                    "mean_rank": float(rank.float().mean()) + 1,
                    "own_sim": float(sim.diag().mean()), "other_sim": float((sim.sum() - sim.diag().sum()) / (n * n - n))}

        def both(q, g, **kw):
            a, b = ident(q, g, **kw), ident(g, q, **kw)
            return {k: (a[k] + b[k]) / 2 for k in a}

        stage("identity")
        s0, s1 = seeds[0], seeds[-1]
        idn = {
            "adapter: other recordings, same seed": both(D[("A", s0)], D[("B", s0)]),
            "spectral baseline: other recordings": both(F["spec_A"], F["spec_B"], standardize=True),
            "frozen-model embedding baseline: other recordings": both(F["emb_A"], F["emb_B"], standardize=True),
        }
        if len(seeds) > 1:
            idn["adapter: other recordings, other seed"] = both(D[("A", s0)], D[("B", s1)])
            idn["adapter: same recordings, other seed"] = both(D[("A", s0)], D[("A", s1)])
        for k, v in idn.items():
            log(f"[identity] {k:52s} top1 {v['top1']:.3f} top5 {v['top5']:.3f} mean rank {v['mean_rank']:.1f} "
                f"own sim {v['own_sim']:.3f} other sim {v['other_sim']:.3f}")
        out["identity"] = idn

        stage("traits")
        pt = pd.read_csv("/data/hbn/participants.tsv", sep="\t").set_index("participant_id").loc[subs]
        feats = {"adapter": torch.cat([D[("A", s0)], D[("B", s0)]], 1).cpu().numpy(),
                 "spectral": torch.cat([F["spec_A"], F["spec_B"]], 1).cpu().numpy(),
                 "embedding": torch.cat([F["emb_A"], F["emb_B"]], 1).cpu().numpy()}
        red = {}
        for k, X in feats.items():
            X = X - X.mean(0)
            if k != "adapter":
                X = X[:, X.std(0) > 1e-4]
                X = X / X.std(0)
            red[k] = PCA(n_components=min(30, n - 2), random_state=0).fit_transform(X)
        red["age only"] = None
        traits = {}
        targets = ["age", "p_factor", "attention", "internalizing", "externalizing"]
        for tgt in targets + ["sex"]:
            y = pt[tgt]
            ok = y.notna().to_numpy()
            traits[tgt] = {"n": int(ok.sum())}
            for k, X in red.items():
                if X is None:
                    continue
                scores = []
                for rep in range(5):
                    if tgt == "sex":
                        yy = (y[ok] == "M").astype(int).to_numpy()
                        pred = np.zeros(ok.sum())
                        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X[ok], yy):
                            m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=6, max_iter=2000)).fit(X[ok][tr], yy[tr])
                            pred[te] = m.predict_proba(X[ok][te])[:, 1]
                        scores.append(roc_auc_score(yy, pred))
                    else:
                        yy = y[ok].astype(float).to_numpy()
                        pred = np.zeros(ok.sum())
                        for tr, te in KFold(5, shuffle=True, random_state=rep).split(X[ok]):
                            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12))).fit(X[ok][tr], yy[tr])
                            pred[te] = m.predict(X[ok][te])
                        scores.append(float(np.corrcoef(yy, pred)[0, 1]))
                traits[tgt][k] = {"metric": "AUC" if tgt == "sex" else "pearson_r", "mean": float(np.mean(scores)), "sd_over_repeats": float(np.std(scores))}
            log(f"[traits] {tgt:14s} n={traits[tgt]['n']:3d} " + "  ".join(
                f"{k} {v['mean']:+.3f}" for k, v in traits[tgt].items() if isinstance(v, dict)))
        out["traits"] = traits
        out["trait_note"] = "5-fold cross-validation repeated 5 times on 30 principal components; PCA fitted on all subjects without labels"

        stage("own_vs_other")
        from universal_brain import load_encoder
        enc = load_encoder(MODEL, device="eeg").cuda().eval()
        enc.requires_grad_(False)
        lora = Lora(enc, "cuda")
        rng = np.random.default_rng(0)
        rows = []
        for i, sub in enumerate(subs):
            sets, pos = _load_sets(sub, "cuda")
            xe = sets["B"][:32]
            none = _eval_loss(enc, lora, xe, pos, False)
            lora.load(*recs[sub]["A"][s0])
            own = _eval_loss(enc, lora, xe, pos, True)
            oth = []
            for j in rng.choice([k for k in range(n) if k != i], size=min(n_others, n - 1), replace=False):
                lora.load(*recs[subs[j]]["A"][s0])
                oth.append(_eval_loss(enc, lora, xe, pos, True))
            rows.append((none, own, float(np.mean(oth))))
            if (i + 1) % 20 == 0:
                log(f"[own_vs_other] {i + 1}/{n}")
        r = np.array(rows)

        def paired(a, b):
            d = a - b
            return {"mean_diff": float(d.mean()), "rel_pct": float(100 * d.mean() / b.mean()),
                    "t": float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)) + 1e-12)), "share_better": float((d < 0).mean())}
        out["personalization"] = {"loss_no_adapter": float(r[:, 0].mean()), "loss_own_adapter": float(r[:, 1].mean()),
                                  "loss_other_persons_adapter": float(r[:, 2].mean()),
                                  "own_vs_none": paired(r[:, 1], r[:, 0]), "own_vs_other": paired(r[:, 1], r[:, 2]),
                                  "other_vs_none": paired(r[:, 2], r[:, 0])}
        log("[personalization]", json.dumps(out["personalization"]))
        out["status"] = "ok"
    except BaseException:  # noqa: BLE001
        out["status"] = f"failed in stage {_STAGE[0]}"
        out["traceback"] = traceback.format_exc()
        log("!!!!! FAILED in stage", _STAGE[0], out["traceback"])
    finally:
        import os
        os.makedirs("/data/results", exist_ok=True)
        with open("/data/results/analyze.json", "w") as f:
            json.dump(out, f, indent=1, default=str)
        vol.commit()
    return out


@app.local_entrypoint()
def main(stage: str = "prep", n: int = 3, steps: int = 100, chunks: int = 1, seeds: int = 2, force: bool = False):
    import pathlib
    outdir = pathlib.Path(__file__).parent / "results"
    outdir.mkdir(exist_ok=True)

    def save(name, obj):
        (outdir / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str))
        print("saved", outdir / f"{name}.json", flush=True)

    subs = plan.remote(n)
    print(f"stage={stage}: {len(subs)} subjects planned; data lives on Modal volume 'brain-pilot'", flush=True)
    if stage == "prep":
        res = list(prep_subject.map(subs, kwargs={"force": force}, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        ok = [r for r in res if r.get("status") in ("ok", "cached")]
        print(f"prep: {len(ok)}/{len(res)} ok; statuses {[r.get('status') for r in res][:20]}", flush=True)
        for r in res[:3]:
            print(json.dumps(r, default=str)[:1500], flush=True)
        save("prep", res)
    elif stage == "train":
        parts = [subs[i::chunks] for i in range(chunks)]
        res = list(train_chunk.map(parts, kwargs={"steps": steps, "seeds": tuple(range(seeds)), "force": force}, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        for r in res:
            print("chunk status:", r.get("status"), "| done", len(r.get("subjects", {})), "| errors", len(r.get("errors", {})), flush=True)
        save("train", res)
    elif stage == "analyze":
        res = analyze.remote()
        print("status:", res.get("status"), flush=True)
        save("analyze", res)
