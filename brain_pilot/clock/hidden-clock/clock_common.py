"""Shared pieces for the hidden-clock experiment: electrode maps, loading, ridge clock."""
import json, os, time
import numpy as np, torch
BP = "C:/Users/opnin/eeg-identity-paper/brain_pilot/"; LD = BP + "local_data/"; OUT = BP + "clock/hidden-clock/"
EYES = ["EC", "EO"]; LAMS = [0.01, 0.1, 1.0, 10.0, 100.0]; dev = "cuda" if torch.cuda.is_available() else "cpu"
SWUCH = "Fp1 AF3 AF7 Fz F1 F3 F5 F7 FC1 FC3 FC5 FT7 Cz C1 C3 C5 T7 CP1 CP3 CP5 TP7 TP9 Pz P1 P3 P5 P7 PO3 PO7 Oz O1 Fpz Fp2 AF4 AF8 F2 F4 F6 F8 FC2 FC4 FC6 FT8 C2 C4 C6 T8 CPz CP2 CP4 CP6 TP8 TP10 P2 P4 P6 P8 POz PO4 PO8 O2".split()
DCH = "Fp1 Fp2 F7 F3 Fz F4 F8 FC5 FC1 FC2 FC6 T7 C3 Cz C4 T8 TP9 CP5 CP1 CP2 CP6 TP10 P7 P3 Pz P4 P8 PO9 O1 Oz O2 PO10 AF7 AF3 AF4 AF8 F5 F1 F2 F6 FT9 FT7 FC3 FC4 FT8 FT10 C5 C1 C2 C6 TP7 CP3 CPz CP4 TP8 P5 P1 P2 P6 PO7 PO3 POz PO4 PO8".split()
TCH = next(r["ch_names"] for r in json.load(open(BP + "results/v3_ds007176_prep.json")) if "ch_names" in r)
CH = {"dortmund": DCH, "swu": SWUCH, "ds007176": TCH}
SHARED = {t: [c for c in DCH if c in CH[t]] for t in ("swu", "ds007176")}
_p = lambda n: {d: (f"feats/{d}/{n[0]}.pt", n[1]) for d in ("dortmund", "swu", "ds007176")}
SRC = {"ubm_base": _p(("ubm_base", "ubm_base_pretrained_perchannel")), "labram": _p(("labram", "labram_pretrained_perchannel")),
       "cbramod": {"dortmund": ("feats_abl/dortmund/cbramod_f03_75.pt", "cbramod_f03_75_final_perchannel"), "swu": ("feats_abl/swu/cbramod_f03_75.pt", "cbramod_f03_75_final_perchannel"),
                   "ds007176": ("feats/ds007176/cbramod.pt", "cbramod_pretrained_perchannel")},
       "reve": {"dortmund": ("feats/dortmund/reve_offfilt.pt", "reve_pretrained_offfilt_perchannel"), "swu": ("feats/swu/reve_offfilt.pt", "reve_pretrained_offfilt_perchannel"),
                "ds007176": ("feats/ds007176/reve.pt", "reve_f05_99_final_perchannel")},
       "band_power": _p(("classical", "band_power_car")), "connectivity": _p(("classical", "connectivity_car")), "coherence": _p(("classical", "coh_complex_car")),
       "ubm_random": _p(("ubm_base", "ubm_base_random_perchannel")), "labram_random": _p(("labram", "labram_random_perchannel"))}
_h = lambda n: {d: (f"feats_hp05/{d}/{n[0]}.pt", n[1]) for d in ("dortmund", "swu", "ds007176")}
SRC.update({"hp_ubm_base": _h(("ubm_base", "ubm_base_f05_75_perchannel")), "hp_labram": _h(("labram", "labram_f05_75_perchannel")),
            "hp_band_power": _h(("classical", "band_power_car_f05")), "hp_connectivity": _h(("classical", "connectivity_car_f05")), "hp_coherence": _h(("classical", "coh_complex_car_f05"))})
FM = ["ubm_base", "labram", "cbramod", "reve"]; CL = ["band_power", "connectivity", "coherence"]; HP = [m for m in SRC if m.startswith("hp_")]; RAND = ["ubm_random", "labram_random"]
_T0 = time.time()


def log(*a):
    print(f"[{time.strftime('%T')} +{time.time() - _T0:6.1f}s]", *a, flush=True)


def pair_index(C):   # position of pair (i<j) in torch.triu_indices order
    M = np.full((C, C), -1); iu = np.triu_indices(C, 1); M[iu] = np.arange(len(iu[0])); return M


def remap(X, kind, src, dst):
    """last dim of X laid out for electrode list src -> the same features for electrode list dst (subset / reordering)."""
    pos = [src.index(c) for c in dst]; C = len(src); lead = X.shape[:-1]
    if kind not in ("connectivity", "coherence"):
        return X.reshape(*lead, C, -1)[..., pos, :].reshape(*lead, -1)
    M = pair_index(C); a, b = np.triu_indices(len(dst), 1); i, j = np.array(pos)[a], np.array(pos)[b]; rev = i > j
    ix = torch.tensor(np.where(rev, M[j, i], M[i, j]), device=X.device); assert int(ix.min()) >= 0
    P = C * (C - 1) // 2; nb = X.shape[-1] // P; assert nb * P == X.shape[-1] and nb == (6 if kind == "connectivity" else 4)
    Y = X.reshape(*lead, nb, P)[..., ix].clone()
    if kind == "coherence":
        Y[..., 2:, :] *= torch.tensor(np.where(rev, -1.0, 1.0), dtype=Y.dtype, device=X.device)
    return Y.reshape(*lead, -1)


def kind_of(m):
    return "connectivity" if m.endswith("connectivity") else "coherence" if m.endswith("coherence") else "electrode"


_cache = {}


def openpt(rel):
    if rel not in _cache:
        _cache.clear(); _cache[rel] = torch.load(LD + rel, mmap=True, map_location="cpu", weights_only=False)
    return _cache[rel]


def load(m, ds, eye, n=None):
    rel, name = SRC[m][ds]; d = openpt(rel); X = d["F"][eye][name][:n].clone().float().to(dev); assert torch.isfinite(X).all(), (m, ds, eye)
    return X


def meta(m, ds):
    d = openpt(SRC[m][ds][0]); return d["subs"], d["amp"].float(), d.get("present")


def fit_clock(D, person, detail=False):
    """ridge without intercept, target +1; penalty by 5-fold cross-validation over people on order accuracy"""
    K = (D @ D.T).double(); m = float(K.diag().mean()); N = len(K); one = torch.ones(N, dtype=torch.double, device=D.device)
    ppl = np.unique(person); fold = np.empty(len(ppl), int); fold[np.random.default_rng(0).permutation(len(ppl))] = np.arange(len(ppl)) % 5
    fr = fold[np.searchsorted(ppl, person)]; pred = torch.zeros(len(LAMS), N, dtype=torch.double, device=D.device)
    for f in range(5):
        te = torch.tensor(np.where(fr == f)[0], device=D.device); tr = torch.tensor(np.where(fr != f)[0], device=D.device)
        for li, l in enumerate(LAMS):
            a = torch.linalg.solve(K[tr][:, tr] + l * m * torch.eye(len(tr), dtype=torch.double, device=D.device), one[tr]); pred[li, te] = K[te][:, tr] @ a
    hit = (pred > 0).double() + 0.5 * (pred == 0).double(); acc = hit.mean(1).cpu().numpy()
    best = max(range(len(LAMS)), key=lambda i: (round(acc[i], 12), LAMS[i])); lam = LAMS[best]
    a = torch.linalg.solve(K + lam * m * torch.eye(N, dtype=torch.double, device=D.device), one); w = (D.T.double() @ a).float()
    return dict(w=w, lam=lam, m=m, cv_acc=float(acc[best]), cv_all=[round(float(x), 4) for x in acc], cv_hit=hit[best].cpu().numpy())


def dort_parts(X):
    """X [n,4,2,D] of one eye state -> scale and the three sets of difference vectors"""
    R = X.mean(2); sd = R.reshape(-1, R.shape[-1]).std(0); inv = torch.where(sd > 1e-6, 1 / sd.clamp_min(1e-6), torch.zeros_like(sd)); n = len(X); R = R * inv
    A = torch.cat([R[:, 1] - R[:, 0], R[:, 3] - R[:, 2]]); CAL = torch.cat([R[:, 2] - R[:, 0], R[:, 3] - R[:, 1]])
    B = ((X[:, :, 1] - X[:, :, 0]) * inv).transpose(0, 1).reshape(4 * n, -1)      # recording 0 of everybody, recording 1 of everybody, ...
    return dict(A=(A, np.tile(np.arange(n), 2)), B=(B, np.tile(np.arange(n), 4)), CAL=(CAL, np.tile(np.arange(n), 2)))
