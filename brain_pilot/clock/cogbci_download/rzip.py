"""Read single members of a remote zip with HTTP range requests (stdlib only)."""
import io, time, urllib.request, zipfile
URL = "https://zenodo.org/api/records/7413650/files/sub-{:02d}.zip/content"
class R(io.RawIOBase):
    def __init__(s, url, block=4 << 20):
        s.url, s.p, s.block, s.c = url, 0, block, (0, b"")
        with s.req("bytes=0-0") as r: s.n = int(r.headers["Content-Range"].split("/")[1])
    def req(s, rg):
        for k in range(8):
            try: return urllib.request.urlopen(urllib.request.Request(s.url, headers={"Range": rg, "User-Agent": "python-urllib"}), timeout=60)
            except Exception as e:
                if k == 7: raise
                time.sleep(3 * (k + 1))
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o if w == 0 else s.p + o if w == 1 else s.n + o; return s.p
    def readinto(s, b):
        if s.p >= s.n: return 0
        o, d = s.c
        if not (o <= s.p < o + len(d)):
            e = min(s.n, s.p + max(s.block, len(b))) - 1
            for k in range(6):
                try:
                    with s.req(f"bytes={s.p}-{e}") as r: d = r.read()
                    assert len(d) == e - s.p + 1; break
                except Exception:
                    if k == 5: raise
                    time.sleep(3 * (k + 1))
            o = s.p; s.c = (o, d)
        q = d[s.p - o:s.p - o + len(b)]; b[:len(q)] = q; s.p += len(q); return len(q)
def openzip(i): return zipfile.ZipFile(io.BufferedReader(R(URL.format(i)), 1 << 16))
if __name__ == "__main__":
    z = openzip(1)
    for i in z.infolist():
        if "ses-S1" in i.filename: print(i.filename, i.compress_type, round(i.compress_size / 1e6, 1), round(i.file_size / 1e6, 1))
