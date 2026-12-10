s = open('ladder2.py', encoding='utf-8').read()
s = s.replace('/data/dvs', '/data/ds2')
i0 = s.index('"""'); i1 = s.index('"""', i0 + 3) + 3
s = '''"""Replication of ladder2.py on a second dataset: OpenNeuro ds004148 (Southwest University, 60 adults,
three sessions: session 2 about 90 minutes after session 1, session 3 about one month later; 5-minute
eyes-closed and eyes-open rest per session; BrainVision, 500 Hz). The first 20 eight-second windows of each
recording are used, split into two halves of ~80 s, to match the Dortmund analysis. Models, inputs,
read-outs and matching rules are identical to ladder2.py.

  modal run ds2.py --stage prep | extract | analyze
"""''' + s[i1:]
s = s.replace('modal.App("brain-pilot-ladder2")', 'modal.App("brain-pilot-ds2")')
s = s.replace('"mne", "scipy")', '"mne", "scipy", "boto3")')
s = s.replace('SES, ACQ = ["1", "2"], ["pre", "post"]', 'SES = ["1", "2", "3"]\nBUCKET, DS, WIN, NWIN = "openneuro.org", "ds004148", 8, 20\nCANON = "Fp1 AF3 AF7 Fz F1 F3 F5 F7 FC1 FC3 FC5 FT7 Cz C1 C3 C5 T7 CP1 CP3 CP5 TP7 TP9 Pz P1 P3 P5 P7 PO3 PO7 Oz O1 Fpz Fp2 AF4 AF8 F2 F4 F6 F8 FC2 FC4 FC6 FT8 C2 C4 C6 T8 CPz CP2 CP4 CP6 TP8 TP10 P2 P4 P6 P8 POz PO4 PO8 O2".split()')
prep = '''@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=2, memory=12288, max_containers=30, retries=1)
def prep(sub: str):
    import os, tempfile, traceback
    import boto3, mne, numpy as np, torch
    from botocore import UNSIGNED
    from botocore.config import Config
    from universal_brain import load_processor
    summ = {"sub": sub, "status": "ok"}
    if os.path.exists(f"/data/ds2/{sub}.npz") and list(np.load(f"/data/ds2/{sub}.npz")["ch_names"]) == CANON and os.path.exists(f"/data/ds2_uv/{sub}.npz") and list(np.load(f"/data/ds2_uv/{sub}.npz")["ch_names"]) == CANON:
        summ["status"] = "cached"; return summ
    try:
        s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        proc = load_processor("tiny", device="eeg")
        A, U, pos, chs = {}, {}, None, None
        for ses in SES:
            for task, eye in (("eyesclosed", "EC"), ("eyesopen", "EO")):
                stem = f"{sub}_ses-session{ses}_task-{task}_eeg"
                with tempfile.TemporaryDirectory() as d:
                    for ext in (".vhdr", ".eeg", ".vmrk"):
                        s3.download_file(BUCKET, f"{DS}/{sub}/ses-session{ses}/eeg/{stem}{ext}", os.path.join(d, stem + ext))
                    raw = mne.io.read_raw_brainvision(os.path.join(d, stem + ".vhdr"), preload=True, verbose="ERROR")
                up = {c.upper(): c for c in raw.ch_names}
                miss = [c for c in CANON if c.upper() not in up]
                if miss:
                    raise ValueError(f"{stem} missing {miss}; has {raw.ch_names}")
                extra = [c for c in raw.ch_names if c.upper() not in {k.upper() for k in CANON}]
                if extra:
                    summ.setdefault("extra", {})[f"{ses}{eye}"] = extra
                raw.rename_channels({up[c.upper()]: c for c in CANON if up[c.upper()] != c})
                raw.pick(CANON)
                raw.reorder_channels(CANON)
                raw.set_montage("standard_1005", match_case=False, on_missing="raise")
                if raw.times[-1] < WIN * (NWIN + 2):
                    raise ValueError(f"{stem} too short: {raw.times[-1]:.0f}s")
                starts = [WIN + WIN * i for i in range(NWIN)]
                inp = proc(raw, starts=starts, duration=WIN)
                x = inp["x"]
                assert torch.isfinite(x).all() and x.shape[0] == NWIN and x.shape[2] == 1600, x.shape
                A[f"x__{ses}{eye}"] = x.numpy().astype(np.float16)
                if pos is None:
                    pos, chs = inp["channel_positions"][0].numpy().astype(np.float32), list(raw.ch_names)
                    summ.update(n_ch=len(chs), sfreq=float(raw.info["sfreq"]), dur=float(raw.times[-1]), pos_shape=list(pos.shape))
                assert list(raw.ch_names) == chs and x.shape[1] == len(chs)
                r2 = raw.copy().notch_filter(50, verbose="ERROR").filter(0.1, 75, verbose="ERROR").resample(200, verbose="ERROR")
                xu = r2.get_data() * 1e6
                U[f"x__{ses}{eye}"] = np.clip(np.stack([xu[:, st * 200:(st + WIN) * 200] for st in starts]), -30000, 30000).astype(np.float16)
        os.makedirs("/data/ds2", exist_ok=True); os.makedirs("/data/ds2_uv", exist_ok=True)
        np.savez(f"/data/ds2/{sub}.npz", pos=pos, ch_names=np.array(chs), **A)
        np.savez(f"/data/ds2_uv/{sub}.npz", ch_names=np.array(chs), **U)
        vol.commit()
        summ["uv_std"] = float(U["x__1EC"].astype(np.float32).std())
    except Exception:  # noqa: BLE001
        summ["status"] = "failed"; summ["traceback"] = traceback.format_exc()[-900:]
    print(json.dumps(summ)[:700], flush=True)
    return summ


'''
i = s.index('@app.function(image=image, volumes={"/data": vol}, timeout=5400, gpu="L40S", memory=49152)\ndef extract')
s = s[:i] + prep + s[i:]
s = s.replace('["x__1pre"][:2]', '["x__1EC"][:2]')
a = s.index('            z = np.load(f"{src}/{sub}.npz")\n            n_ec'); b = s.index('            if (i + 1) % 52 == 0:')
s = s[:a] + '''            z = np.load(f"{src}/{sub}.npz")
            for si, s_ in enumerate(SES):
                for eye in ("EC", "EO"):
                    xe = torch.tensor(z[f"x__{s_}{eye}"].astype(np.float32)).to(dev)
                    if model_name != "classical":
                        xe = prep_in(xe)
                    h = xe.shape[0] // 2
                    for hi, xh in enumerate((xe[:h], xe[h:])):
                        for name, v in feats(xh).items():
                            if name not in F[eye]:
                                F[eye][name] = torch.zeros(n, 3, 2, v.shape[0])
                            F[eye][name][i, si, hi] = v.float().cpu()
''' + s[b:]
s = s.replace('if (i + 1) % 52 == 0:', 'if (i + 1) % 20 == 0:')
s = s.replace('prep = lambda xb: xb  # noqa: E731', 'prep_in = lambda xb: xb  # noqa: E731')
s = s.replace('                def prep(xb):', '                def prep_in(xb):')
s = s.replace('prep = lambda xb: xb.clamp(-500, 500) / 100.0  # noqa: E731', 'prep_in = lambda xb: xb.clamp(-500, 500) / 100.0  # noqa: E731')
s = s.replace('xs = prep(torch.tensor(', 'xs = prep_in(torch.tensor(')
s = s.replace('/data/ladder_feats', '/data/ds2_feats')
a = s.index('        RUNGS = {'); b = s.index('        def correct(q, g_):')
s = s[:a] + '''        RUNGS = {
            "within_recording": [((s, 0), (s, 1)) for s in (0, 1, 2)],
            "ninety_minutes": [((0, h), (1, h2)) for h in (0, 1) for h2 in (0, 1)],
            "one_month": [((s, h), (2, h2)) for s in (0, 1) for h in (0, 1) for h2 in (0, 1)],
        }
        UNITS = [(s, h) for s in (0, 1, 2) for h in (0, 1)]

''' + s[b:]
s = s.replace('X = torch.cat([T_[:, s, a, h] for s, a, h in UNITS])', 'X = torch.cat([T_[:, s, h] for s, h in UNITS])')
s = s.replace('Z = {u: (T_[:, u[0], u[1], u[2]][:, keep] - mu) / sd for u in UNITS}', 'Z = {u: (T_[:, u[0], u[1]][:, keep] - mu) / sd for u in UNITS}')
s = s.replace('reps, folds = 3, 4', 'reps, folds = 5, 4')
s = s.replace('("trained_within", [(0, 0, 0), (0, 0, 1)])', '("trained_within", [(0, 0), (0, 1)])')
s = s.replace('"five_years")]', '"one_month")]').replace('extra_drop_minutes_to_5y', 'extra_drop_minutes_to_month')
s = s.replace('/data/results/ladder2.json', '/data/results/ds2.json')
a = s.index('@app.local_entrypoint()')
s = s[:a] + '''@app.local_entrypoint()
def main(stage: str = "prep", only: str = ""):
    import collections, pathlib
    here = pathlib.Path(__file__).parent / "results"
    if stage == "prep":
        subs = [f"sub-{i:02d}" for i in range(1, 61)]
        res = list(prep.map(subs, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        print("prep statuses:", dict(collections.Counter(r["status"] for r in res)), flush=True)
        for r in res:
            if r["status"] not in ("ok", "cached"):
                print("   BAD", json.dumps(r)[:500], flush=True)
        print("example:", json.dumps(next((r for r in res if r["status"] == "ok"), {}))[:400], flush=True)
        (here / "ds2_prep.json").write_text(json.dumps(res, indent=1, default=str))
    elif stage == "extract":
        todo = [m for m in MODELS if not only or m in only.split(",")]
        res = list(extract.map(todo, return_exceptions=True))
        res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
        for m, r in zip(todo, res):
            print(m, "->", r.get("status"), r.get("token_shape"), "non-finite:", r.get("non_finite"), (r.get("traceback") or r.get("error") or "")[-600:], flush=True)
        (here / "ds2_extract.json").write_text(json.dumps(res, indent=1, default=str))
    else:
        res = analyze.remote()
        print("status:", res.get("status"), flush=True)
        (here / "ds2.json").write_text(json.dumps(res, indent=1, default=str))
'''
for bad in ('ACQ', 'n_ec', 'five_years', 'x__{s}{a}', 'dvs', 'T_[:, s, a', 'ladder_feats', ' prep(x', '= prep('):
    assert bad not in s, bad
open('ds2.py', 'w', encoding='utf-8').write(s)
print('written', len(s))
