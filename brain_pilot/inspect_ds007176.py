"""Free metadata check of OpenNeuro ds007176 (no EEG data downloaded; only listings and small tsv/json files)."""
import collections, json, re, sys, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
DS = sys.argv[1] if len(sys.argv) > 1 else "ds007176"
BASE = "https://s3.amazonaws.com/openneuro.org"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"

def listing(prefix):
    keys, tok = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if tok: q["continuation-token"] = tok
        root = ET.fromstring(urllib.request.urlopen(f"{BASE}?{urllib.parse.urlencode(q)}", timeout=60).read())
        keys += [(c.find(NS + "Key").text, int(c.find(NS + "Size").text)) for c in root.findall(NS + "Contents")]
        tok = root.findtext(NS + "NextContinuationToken")
        if not tok: return keys

def get(key, n=200000):
    return urllib.request.urlopen(f"{BASE}/{urllib.parse.quote(key)}", timeout=60).read(n).decode("utf-8", "replace")

keys = listing(DS + "/")
print("files:", len(keys), "total GB:", round(sum(s for _, s in keys) / 1e9, 2))
top = sorted({k.split("/")[1] for k, _ in keys if not k.split("/")[1].startswith("sub-")}); print("top-level:", top)
for f in ("dataset_description.json", "README", "README.md", "participants.tsv", "participants.json", "CHANGES"):
    if any(k == f"{DS}/{f}" for k, _ in keys):
        t = get(f"{DS}/{f}"); print(f"\n--- {f} ({len(t)} chars)\n" + t[:2500])
eeg = [(k, s) for k, s in keys if re.search(r"_eeg\.(edf|vhdr|set|bdf|fif|eeg|cnt)$", k)]
print("\nEEG data files:", len(eeg), "extensions:", collections.Counter(k.rsplit(".", 1)[1] for k, _ in eeg))
per = collections.defaultdict(lambda: collections.defaultdict(list))
for k, s in eeg:
    p = k.split("/"); sub = p[1]; ses = p[2] if p[2].startswith("ses-") else "-"
    task = re.search(r"task-([A-Za-z0-9]+)", k); per[sub][ses].append((task.group(1) if task else "?", k.rsplit(".", 1)[1], round(s / 1e6, 1)))
print("subjects:", len(per)); print("sessions per subject:", collections.Counter(len(v) for v in per.values()))
print("session labels:", collections.Counter(s for v in per.values() for s in v)); print("tasks:", collections.Counter(t for v in per.values() for x in v.values() for t, e, _ in x if e in ("edf", "vhdr", "set", "bdf", "cnt")))
s0 = sorted(per)[0]; print("example", s0, {k: v for k, v in per[s0].items()})
side = [k for k, _ in keys if k.startswith(f"{DS}/{s0}/")]; print("files for", s0, ":", [k.split("/", 2)[2] for k in side][:40])
for k in side:
    if k.endswith(("_eeg.json", "_channels.tsv", "_sessions.tsv", "_scans.tsv", "_electrodes.tsv", "_coordsystem.json")) and ("ses-" not in k or re.search(r"ses-[^/]*1/|sessions", k) or "ses" not in k.split("/")[2]):
        print(f"\n--- {k}\n" + get(k)[:1800])
for k, _ in keys:
    if k.count("/") == 1 and k.endswith("_eeg.json"):
        print(f"\n--- {k}\n" + get(k)[:1500])
json.dump({"n_files": len(keys), "per": {a: {b: c for b, c in v.items()} for a, v in per.items()}}, open(f"results/v3_{DS}_listing.json", "w"), indent=0)
