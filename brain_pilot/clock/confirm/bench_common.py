"""Shared: job3 ridge classifier + bootstrap. Test 2 of SPEC.md."""
import json, time, numpy as np, torch
BP = "C:/Users/opnin/eeg-identity-paper/brain_pilot/"; OUT = BP + "clock/confirm/"; dev = "cuda"; LAMS = [0.01, 0.1, 1.0, 10.0, 100.0]; T0 = time.time()
def log(*a): print(f"[{time.strftime('%T')} +{time.time()-T0:6.1f}s]", *a, flush=True)
def ridge(Ztr, y, Ztes):      # as hidden-clock/job3_benchmark.py; several test sets at once
    mu, sd = Ztr.mean(0), Ztr.std(0); inv = torch.where(sd > 1e-6, 1 / sd.clamp_min(1e-6), torch.zeros_like(sd)); A = (Ztr - mu) * inv
    t = torch.where(y > 0, len(y) / (2 * (y > 0).sum()), -len(y) / (2 * (y < 0).sum())).double()
    K = (A @ A.T).double(); ev, Q = torch.linalg.eigh(K); m = K.diag().mean(); best = None
    for l in LAMS:
        g = 1 / (ev.clamp_min(0) + l * m); a = Q @ (g * (Q.T @ t)); loo = float(((a / ((Q ** 2) @ g)) ** 2).mean())
        if best is None or loo < best[0]: best = (loo, a)
    w = A.T.double() @ best[1]
    return [((Z - mu) * inv).double() @ w for Z in Ztes]
def boot(x, B=10000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; I = np.random.default_rng(seed).integers(0, len(x), (B, len(x))); m = x[I].mean(1)
    return [round(100 * float(v), 2) for v in (x.mean(), *np.percentile(m, [2.5, 97.5]))]
