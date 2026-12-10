"""Stronger comparators and significance tests, on data already stored on the Modal volume.

Fingerprints compared: adapter weights; frozen-model output; band power; functional connectivity
(the established "brain fingerprinting" feature); all non-adapter features combined.
Two matching rules for each:
  untrained : cosine similarity after removing the group mean (full gallery)
  trained   : PCA + within-person covariance whitening (WCCN, the standard speaker-verification recipe),
              fitted on other people only (4-fold over people, 5 repeats); gallery = the held-out fold
Significance: paired over people (exact McNemar, bootstrap CI, sign-flip permutation).
"""
import json
import math
import time

import modal

app = modal.App("brain-pilot-strong")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "numpy", "scipy")
SET_A = ["RestingState", "DespicableMe", "ThePresent", "contrastChangeDetection_run-1", "surroundSupp_run-1", "symbolSearch"]
SET_B = ["FunwithFractals", "DiaryOfAWimpyKid", "contrastChangeDetection_run-2", "contrastChangeDetection_run-3",
         "surroundSupp_run-2", "seqLearning6target", "seqLearning8target"]
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (1, 45)]
_T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - _T0:7.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=3600, gpu="L40S", memory=65536)
def run(dataset: str):
    import glob, os, traceback
    import numpy as np, torch
    from scipy.stats import binomtest

    out = {"dataset": dataset, "status": "running"}
    try:
        dev = "cuda"
        if dataset == "dvs":
            data_dir, ad_dir, sets = "/data/dvs", "/data/dvs_adapters", ["1pre", "1post", "2pre", "2post"]
            views = {"s1": ["1pre", "1post"], "s2": ["2pre", "2post"], "1pre": ["1pre"], "1post": ["1post"], "2pre": ["2pre"], "2post": ["2post"]}
            tests = {"five_years_whole_session": [("s1", "s2")], "same_day_2h": [("1pre", "1post"), ("2pre", "2post")]}
        else:
            data_dir, ad_dir, sets = "/data/hbn", "/data/adapters", ["A", "B"]
            views = {"A": ["A"], "B": ["B"]}
            tests = {"same_day_other_tasks": [("A", "B")]}
        recs = {os.path.basename(f)[:-3]: torch.load(f, weights_only=False) for f in sorted(glob.glob(f"{ad_dir}/*.pt"))}
        subs = sorted(recs)
        n = len(subs)
        log(dataset, n, "subjects")

        def adapter(sub, s):
            A, B = recs[sub]["lora"][s] if dataset == "dvs" else recs[sub][s][0]
            return torch.bmm(B.float(), A.float()).flatten()

        def conn(x):  # x [n, C, T] float; per band: mean Fisher-z correlation matrix, upper triangle
            X = torch.fft.rfft(x, dim=-1)
            freqs = torch.fft.rfftfreq(x.shape[-1], 1 / 200).to(x.device)
            iu = torch.triu_indices(x.shape[1], x.shape[1], 1, device=x.device)
            feats = []
            for lo, hi in BANDS:
                xb = torch.fft.irfft(X * ((freqs >= lo) & (freqs < hi)), n=x.shape[-1], dim=-1)
                xb = xb - xb.mean(-1, keepdim=True)
                xb = xb / (xb.norm(dim=-1, keepdim=True) + 1e-8)
                c = torch.atanh((xb @ xb.transpose(1, 2)).clamp(-0.999, 0.999)).mean(0)
                feats.append(c[iu[0], iu[1]])
            return torch.nan_to_num(torch.cat(feats))

        F = {k: {s: [] for s in sets} for k in ("adapter", "embedding", "band_power", "connectivity")}
        for i, sub in enumerate(subs):
            z = np.load(f"{data_dir}/{sub}.npz")
            for s in sets:
                if dataset == "dvs":
                    x = torch.tensor(z[f"x__{s}"]).to(dev).float()
                else:
                    x = torch.cat([torch.tensor(z[f"x__{t}"]) for t in (SET_A if s == "A" else SET_B) if f"x__{t}" in z.files]).to(dev).float()
                F["connectivity"][s].append(conn(x).cpu())
                F["adapter"][s].append(adapter(sub, s))
                F["embedding"][s].append(recs[sub]["feat"][f"emb_{s}"])
                F["band_power"][s].append(recs[sub]["feat"][f"spec_{s}"])
            if (i + 1) % 50 == 0:
                log("features", i + 1, "/", n)
        F = {k: {s: torch.stack(v).to(dev) for s, v in d.items()} for k, d in F.items()}

        def zs(d):  # column-standardise with statistics over all sets, drop constant columns
            allx = torch.cat(list(d.values()))
            keep = allx.std(0) > 1e-4
            mu, sd = allx[:, keep].mean(0), allx[:, keep].std(0)
            return {s: (x[:, keep] - mu) / sd for s, x in d.items()}

        Z = {k: zs(F[k]) for k in ("embedding", "band_power", "connectivity")}
        Z["adapter"] = F["adapter"]
        Z["all_non_adapter"] = {s: torch.cat([Z[k][s] / math.sqrt(Z[k][s].shape[1]) for k in ("embedding", "band_power", "connectivity")], 1) for s in sets}
        norm_ad = float(torch.cat(list(F["adapter"].values())).std(0).pow(2).sum().sqrt())
        Z["adapter_plus_all"] = {s: torch.cat([F["adapter"][s] / norm_ad * math.sqrt(3), Z["all_non_adapter"][s]], 1) for s in sets}
        log("feature sizes", {k: int(v[sets[0]].shape[1]) for k, v in Z.items()})

        def view(d, name):
            return torch.stack([d[s] for s in views[name]]).mean(0)

        def correct(q, g):  # per-query top-1 correctness, cosine after centring
            q, g = q - q.mean(0), g - g.mean(0)
            q, g = torch.nn.functional.normalize(q, dim=1), torch.nn.functional.normalize(g, dim=1)
            sim = q @ g.T
            return ((sim > sim.diag()[:, None]).sum(1) == 0).float()

        def wccn_fit(X, y, k=100, shrink=0.1):
            mu = X.mean(0)
            Xc = X - mu
            evals, evecs = torch.linalg.eigh((Xc @ Xc.T).double())
            k = min(k, X.shape[0] - len(set(y.tolist())) - 1, X.shape[0] - 1)
            V = (Xc.T.double() @ evecs[:, -k:]) / evals[-k:].sqrt()  # d x k principal directions
            P = Xc.double() @ V
            W = torch.zeros(k, k, dtype=torch.double, device=X.device)
            for c in y.unique():
                Pc = P[y == c]
                Pc = Pc - Pc.mean(0)
                W += Pc.T @ Pc
            W /= len(P)
            W = (1 - shrink) * W + shrink * W.trace() / k * torch.eye(k, dtype=torch.double, device=X.device)
            Linv = torch.linalg.inv(torch.linalg.cholesky(W))
            return lambda x: (((x - mu).double() @ V) @ Linv.T).float()

        def sig(a, b):  # paired per-person scores in [0,1]
            a, b = np.asarray(a), np.asarray(b)
            d = a - b
            rng = np.random.default_rng(0)
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
            flips = np.abs((rng.choice([-1, 1], size=(20000, len(d))) * d).mean(1))
            return {"diff_points": float(100 * d.mean()), "ci95_points": [float(100 * np.percentile(boot, 2.5)), float(100 * np.percentile(boot, 97.5))],
                    "p_signflip": float(((flips >= abs(d.mean()) - 1e-12).sum() + 1) / 20001)}

        res = {}
        for tname, pairs in tests.items():
            log("=====", tname)
            # untrained, full gallery
            per = {}
            for k, d in Z.items():
                c = torch.stack([correct(view(d, a), view(d, b)) for a, b in pairs] + [correct(view(d, b), view(d, a)) for a, b in pairs])
                per[k] = c.mean(0).cpu().numpy()
            un = {k: {"top1": float(v.mean())} for k, v in per.items()}
            for k in per:
                if k not in ("adapter", "adapter_plus_all"):
                    un[k]["adapter_minus_this"] = sig(per["adapter"], per[k])
                    a1 = correct(view(Z["adapter"], pairs[0][0]), view(Z["adapter"], pairs[0][1])).cpu().numpy()
                    b1 = correct(view(Z[k], pairs[0][0]), view(Z[k], pairs[0][1])).cpu().numpy()
                    n10, n01 = int(((a1 == 1) & (b1 == 0)).sum()), int(((a1 == 0) & (b1 == 1)).sum())
                    un[k]["mcnemar_one_direction"] = {"adapter_only_right": n10, "this_only_right": n01,
                                                      "p_exact": float(binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 else 1.0}
            un["adapter_plus_all"]["this_minus_all_non_adapter"] = sig(per["adapter_plus_all"], per["all_non_adapter"])
            for k, v in un.items():
                s = v.get("adapter_minus_this")
                log(f"[untrained full gallery n={n}] {k:18s} top1 {v['top1']:.3f}" + (f"  adapter lead {s['diff_points']:+.1f} pts CI {s['ci95_points'][0]:+.1f}..{s['ci95_points'][1]:+.1f} p={s['p_signflip']:.4f}" if s else ""))
            # trained metric, 4-fold over people x 5 repeats; also untrained cosine in the same folds
            tr = {k: np.zeros(n) for k in Z}
            un_fold = {k: np.zeros(n) for k in Z}
            reps, folds = 5, 4
            for rep in range(reps):
                perm = np.random.default_rng(rep).permutation(n)
                for f in range(folds):
                    te = torch.tensor(np.sort(perm[f::folds]), device=dev)
                    trn = torch.tensor(np.sort(np.setdiff1d(perm, perm[f::folds])), device=dev)
                    for k, d in Z.items():
                        X = torch.cat([d[s][trn] for s in sets])
                        y = torch.cat([trn for _ in sets])
                        T = wccn_fit(X, y)
                        acc_t, acc_u = [], []
                        for a, b in pairs:
                            qa, qb = view(d, a)[te], view(d, b)[te]
                            acc_t += [correct(T(qa), T(qb)), correct(T(qb), T(qa))]
                            acc_u += [correct(qa, qb), correct(qb, qa)]
                        tr[k][te.cpu().numpy()] += torch.stack(acc_t).mean(0).cpu().numpy() / reps
                        un_fold[k][te.cpu().numpy()] += torch.stack(acc_u).mean(0).cpu().numpy() / reps
            trd = {k: {"top1_trained": float(tr[k].mean()), "top1_untrained_same_folds": float(un_fold[k].mean())} for k in Z}
            for k in Z:
                if k not in ("adapter", "adapter_plus_all"):
                    trd[k]["adapter_minus_this"] = sig(tr["adapter"], tr[k])
            trd["adapter_plus_all"]["this_minus_all_non_adapter"] = sig(tr["adapter_plus_all"], tr["all_non_adapter"])
            best_other = max((k for k in Z if k not in ("adapter", "adapter_plus_all")), key=lambda k: tr[k].mean())
            trd["best_non_adapter"] = best_other
            for k, v in trd.items():
                if not isinstance(v, dict):
                    continue
                s = v.get("adapter_minus_this") or v.get("this_minus_all_non_adapter")
                log(f"[trained, gallery ~{n // folds}] {k:18s} trained {v['top1_trained']:.3f} untrained {v['top1_untrained_same_folds']:.3f}"
                    + (f"  diff {s['diff_points']:+.1f} pts CI {s['ci95_points'][0]:+.1f}..{s['ci95_points'][1]:+.1f} p={s['p_signflip']:.4f}" if s else ""))
            res[tname] = {"untrained_full_gallery": un, "trained_metric_heldout_people": trd, "gallery_trained": n // folds, "n": n}
        out["tests"] = res
        out["status"] = "ok"
    except BaseException:  # noqa: BLE001
        out["status"] = "failed"
        out["traceback"] = traceback.format_exc()
        log("!!!!! FAILED", out["traceback"])
    return out


@app.local_entrypoint()
def main():
    import pathlib
    outdir = pathlib.Path(__file__).parent / "results"
    for name, res in zip(("dvs", "hbn"), run.map(["dvs", "hbn"], return_exceptions=True)):
        res = res if isinstance(res, dict) else {"status": "exception", "error": repr(res)}
        print(name, "status:", res.get("status"), flush=True)
        (outdir / f"strong_{name}.json").write_text(json.dumps(res, indent=1, default=str))
