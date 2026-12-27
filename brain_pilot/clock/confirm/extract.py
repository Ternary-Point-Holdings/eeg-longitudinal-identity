"""extract.py val | prep rest|tasks [ref] | feats rest|tasks [ref]    ref = fcz (default) or orig. Local version of wave3/v3_ds3 feature code."""
import sys, os, time, json, glob, warnings, logging; warnings.filterwarnings("ignore"); logging.disable(logging.INFO)
BP = "C:/Users/opnin/eeg-identity-paper/brain_pilot/"; sys.path.insert(0, BP); LD = BP + "local_data/"; CB = LD + "cogbci/"
import numpy as np
FILT = {"uv": (0.1, 75), "f03": (0.3, 75), "f05": (0.5, 99.5)}
CONDS = {"rest": ["rs_beg_ec", "rs_beg_eo", "rs_end_ec", "rs_end_eo"], "tasks": ["zeroback", "oneback", "twoback", "matbeasy", "matbmed", "matbdiff"]}
T0 = time.time()
def log(*a): print(f"[{time.strftime('%T')} +{time.time()-T0:6.1f}s]", *a, flush=True)
def rawdir(sub, ses):      # some zips hold sub-XX/ses, others sub-XX/sub-XX/ses
    a = f"{CB}raw/{sub}/{ses}"; return a if os.path.isdir(a) else f"{CB}raw/{sub}/{sub}/{ses}"
def windows(raw, lo, hi, st):
    x = raw.copy().notch_filter(50, verbose="ERROR").filter(lo, hi, verbose="ERROR").resample(200, verbose="ERROR").get_data() * 1e6
    return np.clip(np.stack([x[:, int(s * 200):int(s * 200) + 1600] for s in st]), -30000, 30000).astype(np.float16)
def prep_raw(raw, st):
    """Filtered windows, plus Meta's input made per half from the 0.1-75 Hz windows, exactly as in v2.py / wave3.py / v3_ds3.py"""
    import mne, torch; from universal_brain import load_processor
    A = {k: windows(raw, *v, st) for k, v in FILT.items()}; w = A["uv"].astype(np.float32); h = len(w) // 2; info = mne.create_info(raw.ch_names, 200.0, "eeg"); info.set_montage("standard_1005", match_case=False); proc = load_processor("tiny", device="eeg"); U = []
    for x in (w[:h], w[h:2 * h]):
        dd = x.transpose(1, 0, 2).reshape(x.shape[1], -1).astype(np.float64) * 1e-6; dd = np.concatenate([dd, dd[:, -400:][:, ::-1]], 1)
        while dd.shape[1] < 200 * 45: dd = np.concatenate([dd, dd[:, ::-1]], 1)
        inp = proc(mne.io.RawArray(dd, info.copy(), verbose="ERROR"), starts=[8 * j for j in range(h)], duration=8); assert inp["x"].shape == x.shape; U.append(inp["x"].numpy())
    A["ubm"] = np.concatenate(U).astype(np.float16); A["pos"] = inp["channel_positions"][0].numpy().astype(np.float32); A["ch"] = np.array(raw.ch_names); return A
def prep_one(job):
    import mne, torch; torch.set_num_threads(1); kind, ref, sub, ses = job; out = f"{CB}prep_{kind}_{ref}/{sub}_{ses}.npz"; note = []
    if os.path.exists(out): return job, "cached", []
    A = {}
    for c in CONDS[kind]:
        p = f"{rawdir(sub, ses)}/{c}.set"
        if not os.path.exists(p): note.append(c + " missing"); continue
        try:
            raw = mne.io.read_raw_eeglab(p, preload=True, verbose="ERROR"); raw.set_annotations(None); f = raw.get_data(["FCz"])
            if ref == "fcz": raw._data -= f
            raw.pick([ch for ch in raw.ch_names if not ch.upper().startswith("ECG") and ch != "Cz" and not (ref == "fcz" and ch == "FCz")]); raw.set_montage("standard_1005", match_case=False, on_missing="raise")
            d = raw.times[-1]; s0, cap = (1, 7) if kind == "rest" else (8, 20); n = min(int((d - s0 - (1 if kind == 'rest' else 8)) // 8), cap); n -= n % 2
            if n < 4: note.append(f"{c} short {d:.0f}s"); continue
            for k, v in prep_raw(raw, [s0 + 8 * i for i in range(n)]).items():
                assert v.dtype.kind == "U" or np.isfinite(v).all(), (c, k); A[f"{c}__{k}"] = v
            A[f"{c}__dur"] = d; note += [f"{c} {d:.0f}s"] if kind == "rest" and d < 58 else []
        except Exception as e: note.append(f"{c} ERROR {e!r}"[:300])
    os.makedirs(os.path.dirname(out), exist_ok=True); np.savez(out + ".tmp.npz", **A); os.replace(out + ".tmp.npz", out); return job, "ok", note
def models(chs, pos, names=("ubm_base", "labram", "cbramod", "reve")):
    """-> list of (feature name, input key, forward on numpy windows)"""
    import torch, copy, wave3, v3_ds3; dev = "cuda"
    for m in names:
        enc, fwd, pre = wave3._load(m, chs, pos, dev); key = {"ubm_base": "ubm", "labram": "uv", "cbramod": "f03", "reve": "f05"}[m]
        for q in enc.modules():      # Windows builds have no flash varlen attention: use the package's own SDPA path
            if hasattr(q, "varlen"): q.varlen = False
        def run(w, fwd=fwd, pre=pre):
            with torch.no_grad():
                x = torch.tensor(w.astype(np.float32), device=dev); x = pre(x) if pre else x; t = torch.cat([fwd(x[s:s + 8]).float() for s in range(0, len(x), 8)]); return t.mean((0, 2)).flatten().cpu(), t.mean((0, 1, 2)).cpu()
        yield m, key, run
        if m in ("ubm_base", "labram"):
            v3_ds3._randomise(enc); yield m + "_random", key, run
        del enc, fwd, run; torch.cuda.empty_cache()
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "val":
        import torch, mne, wave3, ds2
        raw = mne.io.read_raw_brainvision(LD + "val/sub-01_ses-session1_task-eyesclosed_eeg.vhdr", preload=True, verbose="ERROR"); up = {c.upper(): c for c in raw.ch_names}
        raw.rename_channels({up[c.upper()]: c for c in ds2.CANON if up[c.upper()] != c}); raw.pick(ds2.CANON); raw.reorder_channels(ds2.CANON); raw.set_montage("standard_1005", match_case=False)
        A = prep_raw(raw, [8 + 8 * i for i in range(20)]); log("prep", {k: v.shape for k, v in A.items()})
        src = {"ubm_base": ("feats", "ubm_base", "ubm_base_pretrained"), "ubm_base_random": ("feats", "ubm_base", "ubm_base_random"), "labram": ("feats", "labram", "labram_pretrained"), "labram_random": ("feats", "labram", "labram_random"), "cbramod": ("feats_abl", "cbramod_f03_75", "cbramod_f03_75_final"), "reve": ("feats", "reve_offfilt", "reve_pretrained_offfilt")}
        def cmp(nm, f, v):
            d = torch.load(f, mmap=True, weights_only=False); assert d["subs"][0] == "sub-01"; r = d["F"]["EC"][nm][0, 0, 0]; o = d["F"]["EC"][nm][1, 0, 0]; c = torch.nn.functional.cosine_similarity
            log(nm, "cosine to stored %.6f" % c(v, r, 0), "| after removing the group mean %.6f" % c(v - d["F"]["EC"][nm][:, 0, 0].mean(0), r - d["F"]["EC"][nm][:, 0, 0].mean(0), 0), "| relative error %.5f" % ((v - r).norm() / r.norm()))
        for m, k, run in models(ds2.CANON, A["pos"]):
            a, b = run(A[k][:10]); dd, ff, nm = src[m]; cmp(nm + "_perchannel", f"{LD}{dd}/swu/{ff}.pt", a)
        x = torch.tensor(A["uv"][:10].astype(np.float32), device="cuda"); 
        for k, v in {**wave3._classical(x, "fcz", "cuda"), **wave3._classical(x - x.mean(1, keepdim=True), "car", "cuda")}.items(): cmp(k, LD + "feats/swu/classical.pt", v.cpu())
        sys.exit()
    kind = sys.argv[2]; ref = sys.argv[3] if len(sys.argv) > 3 else "fcz"; J = [(kind, ref, f"sub-{i:02d}", f"ses-s{s}") for i in range(1, 30) for s in (1, 2, 3)]
    if mode == "prep":
        from concurrent.futures import ProcessPoolExecutor
        J = [j for j in J if all(os.path.exists(f"{rawdir(j[2], j[3])}/{c}.set") and os.path.exists(f"{rawdir(j[2], j[3])}/{c}.fdt") for c in CONDS[kind]) or "--force" in sys.argv]; log("sessions to prepare", len(J)); W = 5 if kind == "rest" else 4
        with ProcessPoolExecutor(W) as ex:
            for j, st, note in ex.map(prep_one, J): 
                if note or st != "cached": log(j[2], j[3], st, note)
            log("DONE prep"); sys.stdout.flush()
            for q in list(ex._processes.values()): q.terminate()      # the pool can hang on Windows when closing
            os._exit(0)
    else:
        import torch, wave3; names = tuple(sys.argv[4].split("+")) if len(sys.argv) > 4 else ("ubm_base", "labram", "cbramod", "reve", "classical"); tag = "_" + sys.argv[4] if len(sys.argv) > 4 else ""; z = {}; F = {c: {} for c in CONDS[kind]}; pres = torch.zeros(29, 3, len(CONDS[kind]), dtype=torch.bool); amp = torch.zeros(29, 3, len(CONDS[kind])); chs = pos = None
        def put(c, nm, i, s, v):
            if nm not in F[c]: F[c][nm] = torch.zeros(29, 3, v.shape[0])
            F[c][nm][i, s] = v
        fs = [(i, s, f"{CB}prep_{kind}_{ref}/sub-{i+1:02d}_ses-s{s+1}.npz") for i in range(29) for s in range(3)]; fs = [f for f in fs if os.path.exists(f[2])]; log("files", len(fs))
        groups = {}
        for i, s, f in fs:
            q = np.load(f); ks = [k for k in q.files if k.endswith("__ch")]
            if ks: groups.setdefault(tuple(str(c) for c in q[ks[0]]), []).append((i, s, f))
        log("electrode sets", {len(k): len(v) for k, v in groups.items()}); common = sorted(set.intersection(*[set(k) for k in groups])); log("common electrodes", len(common))
        for chs, ff in groups.items():
            chs = list(chs); ix = [chs.index(c) for c in common]; q = np.load(ff[0][2]); pos = q[[k for k in q.files if k.endswith("__pos")][0]]
            for m, key, run in models(chs, pos, [q_ for q_ in names if q_ != "classical"]):
                for i, s, f in ff:
                    q = np.load(f)
                    for ci, c in enumerate(CONDS[kind]):
                        if f"{c}__{key}" not in q.files: continue
                        a, b = run(q[f"{c}__{key}"]); put(c, m, i, s, a.reshape(len(chs), -1)[ix].flatten()); put(c, m + "_mean", i, s, b); pres[i, s, ci] = True
                log(m, "done, electrodes", len(chs), "sessions", len(ff))
            for i, s, f in ff:
                q = np.load(f)
                for ci, c in enumerate(CONDS[kind]):
                    if f"{c}__uv" not in q.files: continue
                    x = torch.tensor(q[f"{c}__uv"][:, ix].astype(np.float32), device="cuda"); amp[i, s, ci] = x.std()
                    pres[i, s, ci] = True
                    if "classical" not in names: continue
                    for t, y in (("fcz", x), ("car", x - x.mean(1, keepdim=True))):
                        for k, v in wave3._classical(y, t, "cuda").items(): put(c, k, i, s, v.float().cpu())
        bad = [f"{c}/{k}" for c in F for k, v in F[c].items() if not torch.isfinite(v).all()]; torch.save(dict(F=F, present=pres, amp=amp, ch=common, conds=CONDS[kind]), f"{CB}feats_{kind}_{ref}{tag}.pt"); log("saved; not finite:", bad, "| missing recordings:", int((~pres).sum()), "| loudness median", float(amp[pres].median()), "range", float(amp[pres].min()), float(amp[pres].max()))
