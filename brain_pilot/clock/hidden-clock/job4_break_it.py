"""Job 4, EXPLORATORY (written after the registered result was seen): attempts to explain the clock away."""
import sys; sys.path.insert(0, "C:/Users/opnin/eeg-identity-paper/brain_pilot/clock/hidden-clock")
from clock_common import *
W = np.load(OUT + "frozen_weights.npz"); hit = lambda s: ((s > 0).float() + 0.5 * (s == 0).float()); PAIR = {"S2>S1": (1, 0), "S2>S3": (1, 2), "S3>S1": (2, 0)}; H, S, res = {}, {}, {}
f = "classical"; X_ = lambda nm, fl: {d: (f"feats/{d}/{fl}.pt", nm) for d in ("dortmund", "swu", "ds007176")}
SRC.update({"fcz_band_power": X_("band_power_fcz", f), "fcz_connectivity": X_("connectivity_fcz", f), "fcz_coherence": X_("coh_complex_fcz", f), "mean_ubm_base": X_("ubm_base_pretrained_mean", "ubm_base"), "mean_labram": X_("labram_pretrained_mean", "labram"), "mean_reve": X_("reve_pretrained_offfilt_mean", "reve_offfilt"),
            "mean_cbramod": {"dortmund": ("feats_abl/dortmund/cbramod_f03_75.pt", "cbramod_f03_75_final_mean"), "swu": ("feats_abl/swu/cbramod_f03_75.pt", "cbramod_f03_75_final_mean")}})
unit = lambda R: R * torch.where(R.reshape(-1, R.shape[-1]).std(0) > 1e-6, 1 / R.reshape(-1, R.shape[-1]).std(0).clamp_min(1e-6), torch.zeros_like(R[0, 0]))
ad = lambda R: torch.cat([R[:, 1] - R[:, 0], R[:, 3] - R[:, 2]]); per2 = np.tile(np.arange(208), 2)
lampD, lampS = meta("labram", "dortmund")[1].log().to(dev), meta("labram", "swu")[1].log().to(dev)


def run(tag, eye, Rd, Rs):     # Rd [208,4,D], Rs [60,3,D] already scaled: fit on Dortmund, read SWU
    fit = fit_clock(ad(Rd), per2); s = Rs @ fit["w"]; r = {"cv": round(fit["cv_acc"], 3), "lam": fit["lam"]}
    for p, (a, b) in PAIR.items():
        h = hit(s[:, a] - s[:, b]); H[f"{tag}|{eye}|{p}"] = h.cpu().numpy(); r[p] = round(float(h.mean()), 3)
    res[f"{tag}|{eye}"] = r


for eye_i, eye in enumerate(EYES):
    B = {}; aD, aS = lampD[:, :, eye_i], lampS[:, :, eye_i]; aD, aS = (aD / aD.std())[..., None], (aS / aS.std())[..., None]
    for m in FM + ["fcz_band_power", "fcz_connectivity", "fcz_coherence", "band_power", "connectivity", "coherence"]:
        Rd = unit(remap(load(m, "dortmund", eye).mean(2), kind_of(m), DCH, SHARED["swu"])); Rs = unit(remap(load(m, "swu", eye).mean(2), kind_of(m), SWUCH, SHARED["swu"]))
        if m.startswith("fcz"):
            run(m, eye, Rd, Rs)
        else:      # loudness change taken out of every feature, coefficients from Dortmund only
            b = (ad(Rd).T @ ad(aD)) / (ad(aD) ** 2).sum(); run("noamp_" + m, eye, Rd - aD @ b.T, Rs - aS @ b.T); S[f"rec|{m}|{eye}"] = (Rs @ torch.tensor(W[f"{m}|{eye}|swu|A"], device=dev)).cpu().numpy()
        if m in ("band_power", "connectivity", "coherence"):
            B[m] = (Rd / Rd.shape[-1] ** .5, Rs / Rs.shape[-1] ** .5)
        if m.endswith("band_power"):
            g = lambda R: unit(R.reshape(*R.shape[:2], 60, 5).mean(2)); run("headmean_" + m, eye, g(Rd), g(Rs))
    cat = lambda i, extra=(): torch.cat([B[m][i] for m in B] + list(extra), -1); run("classical_all", eye, cat(0), cat(1)); run("classical_all+loudness", eye, cat(0, (aD,)), cat(1, (aS,))); del B
    for m in ("mean_ubm_base", "mean_labram", "mean_cbramod", "mean_reve"):
        run(m, eye, unit(load(m, "dortmund", eye).mean(2)), unit(load(m, "swu", eye).mean(2)))
    for m in FM + CL:     # is it one clock? hour clock read across the two halves, second clock read across sessions
        X = remap(load(m, "swu", eye), kind_of(m), SWUCH, SHARED["swu"]); R = X.mean(2); sd = R.reshape(-1, R.shape[-1]).std(0); inv = torch.where(sd > 1e-6, 1 / sd.clamp_min(1e-6), torch.zeros_like(sd)); wa, wb = (torch.tensor(W[f"{m}|{eye}|swu|{c}"], device=dev) for c in "AB")
        H[f"Aonhalves|{m}|{eye}"] = hit(((X[:, :, 1] - X[:, :, 0]) * inv) @ wa).mean(1).cpu().numpy(); sB = (R * inv) @ wb
        for p, (a, b) in PAIR.items():
            H[f"Bonsessions|{m}|{eye}|{p}"] = hit(sB[:, a] - sB[:, b]).cpu().numpy()
        res[f"cross|{m}|{eye}"] = dict(cos_AB=round(float(torch.nn.functional.cosine_similarity(wa, wb, 0)), 3), A_on_halves=round(float(H[f"Aonhalves|{m}|{eye}"].mean()), 3), **{"B " + p: round(float(H[f"Bonsessions|{m}|{eye}|{p}"].mean()), 3) for p in PAIR}); del X, R
    log(eye, "features done", {k: v for k, v in res.items() if eye in k})
# raw SWU signals: what else changes between sessions, including above 45 Hz where the classical features are blind
fq = torch.fft.rfftfreq(1600, 1 / 200).to(dev); win = torch.hann_window(1600, device=dev); BD = {"delta1-4": (1, 4), "theta4-8": (4, 8), "alpha8-13": (8, 13), "beta13-30": (13, 30), "gamma30-45": (30, 45), "hf52-75": (52, 75), "line49-51": (49, 51), "slow0.1-1": (.1, 1)}
subs = meta("labram", "swu")[0]; Q = np.zeros((60, 3, 2, len(BD) + 1)); t0 = time.time()
for i, sub in enumerate(subs):
    z = np.load(LD + f"raw_swu/swu/{sub}.npz")
    if i == 0:
        assert [str(c) for c in z["ch_names"]] == SWUCH
    for r in range(3):
        for ei, eye in enumerate(EYES):
            x = torch.tensor(z[f"uv__{r + 1}__{eye}"].astype(np.float32), device=dev); x = x - x.mean(1, keepdim=True); P = (torch.fft.rfft((x - x.mean(-1, keepdim=True)) * win, dim=-1).abs() ** 2).mean(0)
            q = [float(P[:, (fq >= lo) & (fq < hi)].mean(1).log().mean()) for lo, hi in BD.values()]; al = P[:, (fq >= 7) & (fq < 14)].mean(0); fa = fq[(fq >= 7) & (fq < 14)]; Q[i, r, ei] = q + [float((al * fa).sum() / al.sum())]
    if i % 20 == 0:
        log("raw", i, sub, f"{time.time() - t0:.0f}s")
np.savez(OUT + "job4_explore.npz", **{"H|" + k: v for k, v in H.items()}, **{"S|" + k: v for k, v in S.items()}, rawq=Q, rawnames=np.array(list(BD) + ["alpha_centre"])); json.dump(res, open(OUT + "job4_explore.json", "w"), indent=1)
log("done, peak GPU GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
