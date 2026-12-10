import modal
app = modal.App("brain-pilot-recon2")
vol = modal.Volume.from_name("brain-pilot")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("braindecode[hub]", "huggingface_hub", "mne").env({"HF_HOME": "/tmp/hf"}))


@app.function(image=image, volumes={"/data": vol}, timeout=1800, cpu=4, memory=24576)
def recon():
    import traceback, inspect
    import numpy as np, torch, mne
    import braindecode.models as M
    z = np.load("/data/dvs_uv/sub-001.npz")
    chs = [str(c) for c in z["ch_names"]]
    print("channels", len(chs), chs, flush=True)
    x = torch.tensor(z["x__1pre"][:2].astype(np.float32))
    print("uv std", float(x.std()), "absmax", float(x.abs().max()))
    info = mne.create_info(chs, 200.0, "eeg")
    info.set_montage("standard_1005", match_case=False)
    chs_info = info["chs"]

    def desc(o, d=0):
        if isinstance(o, torch.Tensor):
            return f"T{tuple(o.shape)}"
        if isinstance(o, dict):
            return {k: desc(v, d + 1) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [desc(v, d + 1) for v in o[:30]]
        return type(o).__name__

    specs = {
        "Labram": ("braindecode/labram-pretrained", [dict(n_chans=64, n_times=1600, chs_info=chs_info, sfreq=200), dict(n_chans=64, n_times=1600), {}],
                   [dict(return_features=True), dict(return_all_tokens=True), dict(return_patch_tokens=True)]),
        "CBraMod": ("braindecode/cbramod-pretrained", [dict(n_chans=64, n_times=1600, chs_info=chs_info, sfreq=200), dict(n_chans=64, n_times=1600), {}],
                    [dict(return_features=True)]),
        "REVE": ("brain-bzh/reve-base", [dict(n_chans=64, n_times=1600, chs_info=chs_info, sfreq=200), dict(n_chans=64, n_times=1600, sfreq=200), {}],
                 [dict(return_features=True), dict(return_output=True)]),
        "EEGPT": ("braindecode/eegpt-pretrained", [dict(n_chans=64, n_times=1600, chs_info=chs_info, sfreq=200), dict(n_chans=64, n_times=1600), {}],
                  [dict(return_features=True)]),
    }
    for name, (repo, ctor_variants, fwd_variants) in specs.items():
        print(f"\n===== {name} ({repo})", flush=True)
        cls = getattr(M, name)
        try:
            src = inspect.getsource(cls.forward)
            print("forward source head:", src[:1800])
        except Exception as e:  # noqa: BLE001
            print("no source", e)
        model = None
        for kw in ctor_variants:
            try:
                model = cls.from_pretrained(repo, **kw).eval()
                print("LOADED with", {k: (v if not isinstance(v, list) else "chs_info") for k, v in kw.items()}, "params", sum(p.numel() for p in model.parameters()))
                break
            except Exception:  # noqa: BLE001
                print("load failed with", list(kw), "->", traceback.format_exc()[-500:])
        if model is None:
            continue
        print("children:", [(n, type(m).__name__) for n, m in model.named_children()])
        for fkw in fwd_variants:
            for extra in ({}, {"ch_names": chs}):
                if extra and "ch_names" not in inspect.signature(cls.forward).parameters:
                    continue
                try:
                    with torch.no_grad():
                        o = model(x / 100.0, **fkw, **extra)
                    print("forward", fkw, list(extra), "->", desc(o))
                except Exception:  # noqa: BLE001
                    print("forward failed", fkw, list(extra), "->", traceback.format_exc()[-400:])


@app.local_entrypoint()
def main():
    recon.remote()
