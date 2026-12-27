"""fetch.py rest|tasks FROM TO : pull only the needed members, resumable, size-checked."""
import os, sys, time, zipfile; from concurrent.futures import ThreadPoolExecutor
D = "C:/Users/opnin/eeg-identity-paper/brain_pilot/local_data/cogbci/"; sys.path.insert(0, D); from rzip import openzip
kind = sys.argv[1]; todo = range(int(sys.argv[2]), int(sys.argv[3]) + 1)
KEY = ("rs_",) if kind == "rest" else ("zeroback", "oneback", "twoback", "matb")
def one(i):
    t = time.time(); n = b = 0
    try:
        z = openzip(i)
        for m in z.infolist():
            f = m.filename; base = f.split("/")[-1].lower()
            if "/eeg/" not in f or not base.startswith(KEY) or not base.endswith((".set", ".fdt")): continue
            p = D + "raw/" + f.lower().replace("/eeg/", "/")
            if os.path.exists(p) and os.path.getsize(p) == m.file_size: n += 1; continue
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with z.open(m) as s, open(p + ".part", "wb") as o:
                while c := s.read(1 << 20): o.write(c)
            assert os.path.getsize(p + ".part") == m.file_size; os.replace(p + ".part", p); n += 1; b += m.compress_size
        print(time.strftime("%T"), "ok", i, n, "files", round(b / 1e6), "MB", round(time.time() - t), "s", flush=True)
    except Exception as e: print(time.strftime("%T"), "FAIL", i, repr(e)[:200], flush=True)
with ThreadPoolExecutor(8) as x: list(x.map(one, todo))
print("DONE", kind, flush=True)
