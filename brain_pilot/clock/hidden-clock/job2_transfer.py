"""Job 2: apply the frozen Dortmund clocks once to SWU and ds007176; label-flip control."""
import sys; sys.path.insert(0, "C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/hidden-clock")
import hashlib
from clock_common import *
smoke = "--smoke" in sys.argv; models = [a for a in sys.argv[1:] if not a.startswith("--")] or list(SRC); sfx = "_smoke" if smoke else ""
J1 = json.load(open(OUT + f"job1_dortmund{sfx}.json")); raw = open(OUT + f"frozen_weights{sfx}.npz", "rb").read(); assert hashlib.sha256(raw).hexdigest() == J1["weights_sha256"], "weights changed after freezing"
W = np.load(OUT + f"frozen_weights{sfx}.npz"); NF = 2000; N = 24 if smoke else None; nd = 24 if smoke else 208
sg = torch.tensor(np.random.default_rng(7).choice([-1.0, 1.0], (nd, NF)), device=dev)     # one sign per Dortmund person and draw, shared by all models and eyes
hit = lambda s: ((s > 0).float() + 0.5 * (s == 0).float())
PAIR = {"S2>S1": (1, 0), "S2>S3": (1, 2), "S3>S1": (2, 0)}
H, flips, res, SW = {}, {}, {}, {}
for m in models:
    clocks = ("A", "B", "CAL"); eyeR = {}
    for eye in EYES:
        Xd = load(m, "dortmund", eye, N); k = kind_of(m)
        for t in ("swu", "ds007176"):
            parts = dort_parts(remap(Xd, k, DCH, SHARED[t])); X = remap(load(m, t, eye), k, CH[t], SHARED[t]); subs, amp, present = meta(m, t); R = X.mean(2)
            if t == "swu":
                present = torch.ones(R.shape[:2], dtype=torch.bool)
            present = present.to(dev); sd = R[present].std(0); inv = torch.where(sd > 1e-6, 1 / sd.clamp_min(1e-6), torch.zeros_like(sd)); R = R * inv; HB = ((X[:, :, 1] - X[:, :, 0]) * inv)[present]
            who = torch.nonzero(present)[:, 0].cpu().numpy(); vis = torch.nonzero(present)[:, 1].cpu().numpy()
            if t == "swu":
                dA = {p: R[:, a] - R[:, b] for p, (a, b) in PAIR.items()}; whoA = {p: np.arange(len(R)) for p in PAIR}
                eyeR[eye] = X.mean(2)
            else:
                prs = [(i, a, b) for i in range(len(R)) for a, b in zip(np.where(present[i].cpu())[0][:-1], np.where(present[i].cpu())[0][1:])]
                ix = torch.tensor(prs, device=dev); dA = {"next visit": R[ix[:, 0], ix[:, 2]] - R[ix[:, 0], ix[:, 1]]}; whoA = {"next visit": ix[:, 0].cpu().numpy()}
            for c in (("A", "B", "CAL") if t == "swu" else ("A", "B")):
                key = f"{m}|{eye}|{t}|{c}"; w = torch.tensor(W[key], device=dev); fit = J1["fits"][key]; Dm, person = parts[c]
                Kd = (Dm @ Dm.T).double(); L = Kd + fit["lam"] * fit["m"] * torch.eye(len(Kd), dtype=torch.double, device=dev)
                a0 = torch.linalg.solve(L, torch.ones(len(Kd), dtype=torch.double, device=dev)); w2 = (Dm.T.double() @ a0).float(); cosw = float(torch.nn.functional.cosine_similarity(w, w2, dim=0))
                Af = torch.linalg.solve(L, sg[torch.tensor(person, device=dev)])
                tests = {"halves": (HB, who)} if c == "B" else {p: (dA[p], whoA[p]) for p in dA}
                for p, (Dt, wh) in tests.items():
                    s = Dt @ w; H[f"{key}|{p}"] = hit(s).cpu().numpy(); SW[f"{key}|{p}"] = s.cpu().numpy(); fl = hit(((Dt @ Dm.T).double() @ Af))
                    flips[f"{key}|{p}"] = fl.mean(0).cpu().numpy(); res[f"{key}|{p}"] = dict(acc=float(hit(s).mean()), n=len(wh), refit_cosine=cosw, lam=fit["lam"], flip100_mean=float(fl[:, :100].mean()), flip_sd=float(fl.mean(0).std()))
                    if t == "ds007176":
                        H[f"who|{p}"] = wh; H["vis|halves"] = vis
            del parts, X, R, HB, dA
        del Xd; torch.cuda.empty_cache()
    if f"{m}|EYE" in W.files:
        R = torch.stack([eyeR["EC"], eyeR["EO"]]); sd = R.reshape(-1, R.shape[-1]).std(0); inv = torch.where(sd > 1e-6, 1 / sd.clamp_min(1e-6), torch.zeros_like(sd)); s = ((R[1] - R[0]) * inv) @ torch.tensor(W[f"{m}|EYE"], device=dev)
        H[f"{m}|EYE"] = hit(s).mean(1).cpu().numpy(); res[f"{m}|EYE"] = dict(acc=float(hit(s).mean()), by_session=[round(float(x), 3) for x in hit(s).mean(0)]); del R
    if smoke:
        log(m, "shapes", {q: v.shape for q, v in H.items() if q.startswith(m)}, "min refit cosine", min(v["refit_cosine"] for q, v in res.items() if q.startswith(m) and "refit_cosine" in v))
    else:
        log(m, {q.split("|", 1)[1]: round(v["acc"], 3) for q, v in res.items() if q.startswith(m + "|")}, "min refit cosine", round(min(v["refit_cosine"] for q, v in res.items() if q.startswith(m) and "refit_cosine" in v), 6))
        json.dump(res, open(OUT + "job2_transfer.json", "w"), indent=1); np.savez(OUT + "job2_hits.npz", **H); np.savez(OUT + "job2_flips.npz", **{q: v.astype(np.float32) for q, v in flips.items()}); np.savez(OUT + "job2_scores.npz", **SW)
amp = meta("labram", "swu")[1].log().numpy(); A = {}      # loudness only
for ei, eye in enumerate(EYES):
    w = float(W[f"amp|{eye}|swu|A"][0])
    for p, (a, b) in PAIR.items():
        H[f"amp|{eye}|swu|A|{p}"] = hit(torch.tensor(np.sign(w) * (amp[:, a, ei] - amp[:, b, ei]))).numpy(); A[f"{eye}|{p}"] = float(H[f"amp|{eye}|swu|A|{p}"].mean())
if not smoke:
    log("amp", A); res["amp"] = A; json.dump(res, open(OUT + "job2_transfer.json", "w"), indent=1); np.savez(OUT + "job2_hits.npz", **H)
log("done, peak GPU GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
