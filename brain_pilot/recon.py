"""Recon for the HBN pilot: what the public bucket holds, and what the Universal Brain encoder expects."""
import time
import modal

app = modal.App("brain-pilot-recon")
vol = modal.Volume.from_name("brain-pilot", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("universal-brain", "boto3", "pandas")
    .env({"HF_HOME": "/data/hf"})
)
T0 = time.time()


def log(*a):
    print(f"[t+{time.time() - T0:6.1f}s]", *a, flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=1800, cpu=4, memory=16384)
def recon():
    import io, collections, traceback
    import boto3, pandas as pd
    from botocore import UNSIGNED
    from botocore.config import Config

    try:
        s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
        B = "nmdatasets"
        r = s3.list_objects_v2(Bucket=B, Prefix="NeurIPS2025/", Delimiter="/")
        tops = [p["Prefix"] for p in r.get("CommonPrefixes", [])]
        log("top-level:", tops)
        full = [t for t in tops if "L100" not in t and "mini" not in t.lower()]
        rel = next((t for t in full if t.rstrip("/").endswith("R1")), full[0] if full else tops[0])
        log("inspecting release:", rel)
        r = s3.list_objects_v2(Bucket=B, Prefix=rel, Delimiter="/")
        log("  files:", [(o["Key"].split("/")[-1], o["Size"]) for o in r.get("Contents", [])])
        subs = [p["Prefix"] for p in r.get("CommonPrefixes", [])]
        log("  n sub dirs:", len(subs), subs[:3])
        obj = s3.get_object(Bucket=B, Key=rel + "participants.tsv")
        pt = pd.read_csv(io.BytesIO(obj["Body"].read()), sep="\t")
        log("participants columns:", list(pt.columns))
        log(pt.head(5).to_string())
        log(pt.describe(include="all").T.to_string()[:3000])
        # per-subject size and task inventory, for the first 25 subjects
        sizes, tasks = [], collections.Counter()
        pag = s3.get_paginator("list_objects_v2")
        for sp in [s for s in subs if "/sub-" in s][:25]:
            tot = 0
            for page in pag.paginate(Bucket=B, Prefix=sp):
                for o in page.get("Contents", []):
                    tot += o["Size"]
                    k = o["Key"].split("/")[-1]
                    if k.endswith(("_eeg.bdf", "_eeg.set")):
                        tasks[k.split("_task-")[1].split("_eeg")[0]] += 1
                        if sp == [s for s in subs if "/sub-" in s][0]:
                            log("    ", k, f"{o['Size'] / 2**20:.0f} MiB")
            sizes.append(tot)
        log(f"per-subject size GiB over {len(sizes)} subjects: mean {sum(sizes) / len(sizes) / 2**30:.2f} "
            f"min {min(sizes) / 2**30:.2f} max {max(sizes) / 2**30:.2f}")
        log("task files across those subjects:", dict(tasks))
        # one sidecar json for sampling rate / duration
        first = [s for s in subs if "/sub-" in s][0]
        for page in pag.paginate(Bucket=B, Prefix=first):
            for o in page.get("Contents", []):
                if o["Key"].endswith("_eeg.json"):
                    log("sidecar", o["Key"].split("/")[-1], s3.get_object(Bucket=B, Key=o["Key"])["Body"].read().decode()[:600])
                    break
            break
    except Exception:
        log("S3 RECON FAILED\n" + traceback.format_exc())

    try:
        import inspect, torch, universal_brain
        from universal_brain import load_encoder, load_processor
        log("universal_brain", getattr(universal_brain, "__version__", "?"), "exports", [n for n in dir(universal_brain) if not n.startswith("_")])
        log("load_encoder sig:", inspect.signature(load_encoder))
        log("load_processor sig:", inspect.signature(load_processor))
        enc = load_encoder("tiny", device="eeg")
        log("encoder class:", type(enc), "params:", sum(p.numel() for p in enc.parameters()))
        log("forward sig:", inspect.signature(enc.forward))
        log("top modules:", [(n, type(m).__name__, sum(p.numel() for p in m.parameters())) for n, m in enc.named_children()])
        names = [(n, tuple(p.shape)) for n, p in enc.named_parameters()]
        log("n param tensors", len(names))
        for n, s in names[:40]:
            log("   ", n, s)
        log("   ...")
        for n, s in names[-12:]:
            log("   ", n, s)
        proc = load_processor("tiny", device="eeg")
        log("processor:", type(proc), inspect.signature(proc.__call__))
        try:
            log(inspect.getsource(type(proc))[:5000])
        except Exception as e:  # noqa: BLE001
            log("no processor source", e)
        try:
            log(inspect.getsource(type(enc).forward)[:5000])
        except Exception as e:  # noqa: BLE001
            log("no forward source", e)
        # speed test with 129 channels, 8 s at 200 Hz
        x = torch.randn(4, 129, 1600)
        pos = torch.randn(129, 3) * 0.08
        for kw in ({"x": x, "channel_positions": pos}, {"x": x, "channel_positions": pos[None].expand(4, -1, -1)}):
            try:
                t = time.time()
                with torch.no_grad():
                    out = enc(**kw)
                log("forward ok", {k: tuple(v.shape) for k, v in kw.items()}, "->", tuple(out.shape), f"{time.time() - t:.2f}s on CPU for 4 windows")
                break
            except Exception as e:  # noqa: BLE001
                log("forward failed with", {k: tuple(v.shape) for k, v in kw.items()}, repr(e)[:300])
    except Exception:
        log("MODEL RECON FAILED\n" + traceback.format_exc())


@app.local_entrypoint()
def main():
    recon.remote()
