import collections, json, re, urllib.parse, urllib.request
import importlib.util, sys
sys.argv = ["x", "__skip__"]
BASE = "https://s3.amazonaws.com/openneuro.org"; DS = "ds007176"
import xml.etree.ElementTree as ET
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
get = lambda key, n=200000: urllib.request.urlopen(f"{BASE}/{urllib.parse.quote(key)}", timeout=60).read(n).decode("utf-8", "replace")
keys = [(k, s) for k, s in listing(DS + "/sub-")]
vh = [(k, s) for k, s in keys if k.endswith("_eeg.vhdr")]
eeg = {k: s for k, s in keys if k.endswith("_eeg.eeg")}
per = collections.defaultdict(dict)
for k, _ in vh:
    sub, ses = k.split("/")[1], k.split("/")[2]; task = re.search(r"task-([A-Za-z0-9]+)", k).group(1)
    per[sub].setdefault(ses, {})[task] = round(eeg[k[:-5] + ".eeg"] / 1e6, 1)
print("raw subjects:", len(per))
print("n sessions (with CE):", collections.Counter(sum("CE" in v for v in s.values()) for s in per.values()))
print("session label sets:", collections.Counter(tuple(sorted(s)) for s in per.values()))
print("both CE and OE in every session:", all(set(v) == {"CE", "OE"} for s in per.values() for v in s.values()))
sz = [v2 for s in per.values() for v in s.values() for v2 in v.values()]; print("file size MB min/median/max:", min(sz), sorted(sz)[len(sz) // 2], max(sz))
s0 = "sub-G2001"; side = [k for k, _ in keys if k.startswith(f"{DS}/{s0}/")]
print([k.split("/", 2)[2] for k in side])
for k in side:
    if "ses-V0" in k and k.endswith(("task-CE_eeg.json", "task-CE_channels.tsv", "task-CE_eeg.vhdr", "_electrodes.tsv", "_coordsystem.json", "task-CE_events.tsv")) or k.endswith(("_sessions.tsv", "_scans.tsv")):
        print(f"\n--- {k}\n" + get(k)[:3000])
# all eeg.json: sampling rate, line freq, reference, duration, channel count
js = [k for k, _ in keys if k.endswith("_eeg.json")]
agg = collections.defaultdict(collections.Counter); dur = []
for k in js:
    try:
        d = json.loads(get(k))
    except Exception as e:
        print("bad json", k, e); continue
    for f in ("SamplingFrequency", "PowerLineFrequency", "EEGReference", "EEGChannelCount", "Manufacturer", "ManufacturersModelName", "CapManufacturer", "EEGGround", "SoftwareFilters", "HardwareFilters"):
        agg[f][json.dumps(d.get(f))[:80]] += 1
    if "RecordingDuration" in d: dur.append(float(d["RecordingDuration"]))
for f, c in agg.items(): print(f, dict(c))
if dur: print("duration s min/median/max:", min(dur), sorted(dur)[len(dur) // 2], max(dur), "n", len(dur))
# channel names consistency (vhdr)
names = collections.Counter()
for k, _ in vh:
    t = get(k, 20000); ch = re.findall(r"^Ch\d+=([^,]+),", t, re.M); names[tuple(ch)] += 1
print("distinct channel lists:", len(names))
for ch, c in names.most_common(4): print(c, len(ch), " ".join(ch))
json.dump({s: v for s, v in per.items()}, open("results/v3_ds007176_sessions.json", "w"), indent=0)
