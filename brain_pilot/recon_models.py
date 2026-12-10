"""Which other EEG foundation models load, and what do they expect?"""
import time
import modal

app = modal.App("brain-pilot-recon-models")
image = (modal.Image.debian_slim(python_version="3.12").pip_install("universal-brain", "braindecode", "huggingface_hub").env({"HF_HOME": "/tmp/hf"}))


@app.function(image=image, timeout=1800, cpu=4, memory=24576)
def recon():
    import importlib, inspect, pkgutil, traceback
    import torch

    def show(title, fn):
        print(f"\n===== {title}", flush=True)
        try:
            fn()
        except Exception:  # noqa: BLE001
            print("FAILED:", traceback.format_exc()[-1200:], flush=True)

    def bd_list():
        import braindecode, braindecode.models as M
        print("braindecode", braindecode.__version__)
        print([n for n in dir(M) if any(k in n.lower() for k in ("labram", "cbramod", "reve", "eegpt", "biot", "bendr", "jepa", "luna", "codebrain", "dino"))])
    show("braindecode models", bd_list)

    def nt_list():
        import neuraltrain
        print("neuraltrain", getattr(neuraltrain, "__version__", "?"), neuraltrain.__file__)
        names = [m.name for m in pkgutil.walk_packages(neuraltrain.__path__, "neuraltrain.")]
        print([n for n in names if "model" in n][:80])
    show("neuraltrain modules", nt_list)

    def sizes():
        import universal_brain
        print("SIZES", universal_brain.SIZES)
        from universal_brain import load_encoder
        for s in ("small", "base"):
            e = load_encoder(s, device="eeg")
            L = e.model.encoder.layers
            print(s, "params", sum(p.numel() for p in e.parameters()), "layers", len(L), "dim", e(x=torch.randn(1, 4, 1600), channel_positions=torch.randn(1, 4, 3) * 0.05).shape)
    show("universal brain sizes", sizes)

    for cls_name, hub in (("Labram", None), ("CBraMod", None), ("REVE", None), ("EEGPT", None), ("BIOT", None)):
        def one(cls_name=cls_name):
            import braindecode.models as M
            cls = getattr(M, cls_name)
            print("signature:", str(inspect.signature(cls.__init__))[:900])
            doc = (cls.__doc__ or "")
            i = doc.lower().find("pretrain")
            print("doc near 'pretrain':", doc[max(0, i - 300):i + 1500] if i >= 0 else doc[:1200])
            print("has from_pretrained:", hasattr(cls, "from_pretrained"))
            print("forward:", str(inspect.signature(cls.forward)))
        show(f"braindecode {cls_name}", one)

    def hub_search():
        from huggingface_hub import HfApi
        api = HfApi()
        for q in ("braindecode", "labram", "cbramod", "reve", "eegpt"):
            print(q, [(m.id, getattr(m, "gated", None)) for m in api.list_models(search=q, limit=15)])
    show("hub search", hub_search)


@app.local_entrypoint()
def main():
    recon.remote()
