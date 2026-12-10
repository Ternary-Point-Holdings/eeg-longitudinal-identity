"""Model-neutral copy of the Dortmund two-session data: microvolts, 0.1-75 Hz, 50 Hz notch, 200 Hz, 8 s windows.
Same windows as the first preparation. Stored on the Modal volume under /data/dvs_uv."""
import json, time
import modal

app = modal.App("brain-pilot-prep-uv")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("mne", "boto3", "numpy", "pandas", "scipy")
BUCKET, DS, WIN = "openneuro.org", "ds005385", 8


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=2, memory=8192, max_containers=40, retries=1)
def prep(sub: str):
    import os, tempfile, traceback
    import boto3, mne, numpy as np
    from botocore import UNSIGNED
    from botocore.config import Config
    out = f"/data/dvs_uv/{sub}.npz"
    summ = {"sub": sub, "status": "ok", "errors": {}}
    if os.path.exists(out):
        summ["status"] = "cached"; return summ
    try:
        s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        arrays, n_ec, chs = {}, {}, None
        for ses in ("1", "2"):
            for acq in ("pre", "post"):
                xs = []
                for task in ("EyesClosed", "EyesOpen"):
                    name = f"{sub}_ses-{ses}_task-{task}_acq-{acq}_eeg.edf"
                    with tempfile.TemporaryDirectory() as d:
                        p = os.path.join(d, name)
                        s3.download_file(BUCKET, f"{DS}/{sub}/ses-{ses}/eeg/{name}", p)
                        raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR")
                    raw.pick([c for c in raw.ch_names if c != "Status"])
                    n = int((raw.times[-1] - 2 * WIN) // WIN)
                    raw.notch_filter(50, verbose="ERROR").filter(0.1, 75, verbose="ERROR").resample(200, verbose="ERROR")
                    x = raw.get_data() * 1e6  # microvolts
                    chs = raw.ch_names
                    w = np.stack([x[:, (WIN + WIN * i) * 200:(2 * WIN + WIN * i) * 200] for i in range(n)])
                    assert w.shape[1:] == (64, 1600), w.shape
                    xs.append(np.clip(w, -30000, 30000).astype(np.float16))
                    if task == "EyesClosed":
                        n_ec[f"{ses}{acq}"] = n
                arrays[f"x__{ses}{acq}"] = np.concatenate(xs)
        os.makedirs("/data/dvs_uv", exist_ok=True)
        np.savez(out, ch_names=np.array(chs), n_ec=json.dumps(n_ec), **arrays)
        vol.commit()
        summ.update(n_ec=n_ec, n={k[3:]: int(v.shape[0]) for k, v in arrays.items()}, uv_std=float(arrays["x__1pre"].astype(np.float32).std()), ch=chs[:4])
    except Exception:  # noqa: BLE001
        summ["status"] = "failed"; summ["traceback"] = traceback.format_exc()[-1500:]
    print(json.dumps(summ)[:500], flush=True)
    return summ


@app.local_entrypoint()
def main():
    import collections, pathlib
    here = pathlib.Path(__file__).parent
    subs = [r["sub"] for r in json.loads((here / "results" / "dortmund_prep.json").read_text())]
    res = list(prep.map(subs, return_exceptions=True))
    res = [r if isinstance(r, dict) else {"status": "exception", "error": repr(r)} for r in res]
    print("statuses:", dict(collections.Counter(r["status"] for r in res)), flush=True)
    (here / "results" / "dortmund_prep_uv.json").write_text(json.dumps(res, indent=1))
