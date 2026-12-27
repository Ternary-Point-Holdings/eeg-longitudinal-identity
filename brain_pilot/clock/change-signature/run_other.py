"""Stage 2: eyes-open minus eyes-closed change in SWU and ds007176, same code."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import *
out_f = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 200; res = {}
for ds, a, b, ub in (("swu", 0, 2, "ubm_base.pt"), ("ds007176", 0, 1, "ubm_base.pt")):
    for name, f in (("ubm_base_pretrained_mean", ub), ("band_power_car", "classical.pt"), ("coh_complex_car", "classical.pt")):
        C, subs, _, ex = load(f"feats/{ds}/{f}", [name], ("EC",), ("present",) if ds == "ds007176" else ()); O_, _, _, _ = load(f"feats/{ds}/{f}", [name], ("EO",)); C, O_ = C[name].mean(2), O_[name].mean(2)
        k = np.arange(len(subs)) if ds == "swu" else np.where(ex["present"][:, [a, b]].all(1).numpy())[0]
        x = torch.stack([C[k, a], O_[k, a], C[k, b], O_[k, b]], 1); assert bool(torch.isfinite(x).all()); log(ds, name, "recordings in file", C.shape[1], "people", len(k))
        res[f"{ds}|{name}"], _, _ = full(x, x[:, :2], None, B=B, tag=f"{ds} EO-EC {name}"); json.dump(res, open(out_f, "w"), default=float)
log("DONE")
