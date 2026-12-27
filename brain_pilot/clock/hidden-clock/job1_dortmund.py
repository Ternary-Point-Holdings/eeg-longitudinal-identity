"""Job 1: Dortmund only. Unit tests of the electrode map, clocks A / B / calendar / eye state fitted and frozen to disk."""
import sys; sys.path.insert(0, "C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/hidden-clock")
import hashlib
from clock_common import *
smoke = "--smoke" in sys.argv; N = 24 if smoke else None; models = [a for a in sys.argv[1:] if not a.startswith("--")] or list(SRC)
log("device", dev, "shared electrodes", {k: len(v) for k, v in SHARED.items()}, "not shared SWU:", [c for c in SWUCH if c not in DCH], "ds007176:", [c for c in TCH if c not in DCH])


def raw_classical(x):   # the un-rereferenced classical features exactly as in v2.py
    C = x.shape[1]; iu = torch.triu_indices(C, C, 1); fq = torch.fft.rfftfreq(1600, 1 / 200); X = torch.fft.rfft(x, dim=-1); pw = X.abs() ** 2; BD = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (1, 45)]
    bp = torch.log(torch.stack([pw[..., (fq >= lo) & (fq < hi)].mean(-1) for lo, hi in BD[:5]], -1).mean(0) + 1e-12).flatten(); cs = []
    for lo, hi in BD:
        xb = torch.fft.irfft(X * ((fq >= lo) & (fq < hi)), n=1600, dim=-1); xb = xb - xb.mean(-1, keepdim=True); xb = xb / (xb.norm(dim=-1, keepdim=True) + 1e-8)
        cs.append(torch.atanh((xb @ xb.transpose(1, 2)).clamp(-0.999, 0.999)).mean(0)[iu[0], iu[1]])
    Xh = torch.fft.rfft(x * torch.hann_window(1600), dim=-1); coh = []
    for lo, hi in ((8, 13), (13, 30)):
        Xb = Xh[..., (fq >= lo) & (fq < hi)]; S = torch.einsum("ncf,ndf->cd", Xb, Xb.conj()); dg = S.diagonal().real.clamp_min(1e-12).sqrt(); coh.append((S / (dg[:, None] * dg[None, :]))[iu[0], iu[1]])
    c = torch.cat(coh); return {"electrode": bp, "connectivity": torch.cat(cs), "coherence": torch.cat([c.real, c.imag])}


g = torch.Generator().manual_seed(0); sig = torch.randn(4, 64, 1600, generator=g); sig = sig + 0.7 * sig.roll(3, 1).roll(4, 2); full = raw_classical(sig); tests = {}
for t in ("swu", "ds007176"):      # features computed on the electrodes in the other lab's order must equal the remapped ones, and then the round trip
    for order in (SHARED[t], [c for c in CH[t] if c in DCH]):
        direct = raw_classical(sig[:, [DCH.index(c) for c in order]])
        for k in full:
            e = float((remap(full[k][None], k, DCH, order)[0] - direct[k]).abs().max()); tests[f"{t}|{k}|recomputed_max_err|{'dort' if order is SHARED[t] else 'own'}"] = e; assert e < 2e-4, (t, k, e)
perm = [DCH[i] for i in np.random.default_rng(1).permutation(64)]
for m in ("ubm_base", "band_power", "connectivity", "coherence"):
    X = load(m, "dortmund", "EC", 6); k = kind_of(m); ok = bool(torch.equal(remap(remap(X, k, DCH, perm), k, perm, DCH), X)); tests[f"{m}|roundtrip_exact"] = ok; assert ok
log("unit tests", json.dumps(tests))
res, W, hits = {}, {}, {}
for m in models:
    keepR = {}
    for eye in EYES:
        X = load(m, "dortmund", eye, N)
        for t in ("swu", "ds007176"):
            Xt = remap(X, kind_of(m), DCH, SHARED[t]); parts = dort_parts(Xt)
            for c in (("A", "B", "CAL") if t == "swu" else ("A", "B")):
                f = fit_clock(*parts[c]); key = f"{m}|{eye}|{t}|{c}"; W[key] = f.pop("w").cpu().numpy(); hits[key] = f.pop("cv_hit").tolist(); res[key] = f
            if t == "swu":
                keepR[eye] = Xt.mean(2)
            del Xt, parts
        del X
    R = torch.stack([keepR["EC"], keepR["EO"]]); sd = R.reshape(-1, R.shape[-1]).std(0); inv = torch.where(sd > 1e-6, 1 / sd.clamp_min(1e-6), torch.zeros_like(sd)); n = R.shape[1]
    D = ((R[1] - R[0]) * inv).transpose(0, 1).reshape(4 * n, -1); f = fit_clock(D, np.tile(np.arange(n), 4)); W[f"{m}|EYE"] = f.pop("w").cpu().numpy(); f.pop("cv_hit"); res[f"{m}|EYE"] = f
    del R, D, keepR; torch.cuda.empty_cache()
    log(m, {k.split("|", 1)[1]: (round(v["cv_acc"], 3), v["lam"]) for k, v in res.items() if k.startswith(m + "|")})
# loudness only: one number per recording
amp = meta("labram", "dortmund")[1][:N].log()
for ei, eye in enumerate(EYES):
    a = amp[:, :, ei]; a = a / a.std(); D = torch.cat([a[:, 1] - a[:, 0], a[:, 3] - a[:, 2]])[:, None].to(dev); f = fit_clock(D, np.tile(np.arange(len(a)), 2)); W[f"amp|{eye}|swu|A"] = f.pop("w").cpu().numpy(); hits[f"amp|{eye}|swu|A"] = f.pop("cv_hit").tolist(); res[f"amp|{eye}|swu|A"] = f
log("amp", {k: (round(v["cv_acc"], 3), v["lam"]) for k, v in res.items() if k.startswith("amp")})
sfx = "_smoke" if smoke else ""; np.savez(OUT + f"frozen_weights{sfx}.npz", **W); sha = hashlib.sha256(open(OUT + f"frozen_weights{sfx}.npz", "rb").read()).hexdigest()
json.dump({"tests": tests, "fits": res, "weights_sha256": sha, "frozen_at": time.strftime("%F %T")}, open(OUT + f"job1_dortmund{sfx}.json", "w"), indent=1); json.dump(hits, open(OUT + f"job1_cvhits{sfx}.json", "w"))
log("frozen weights", sha, "peak GPU GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
