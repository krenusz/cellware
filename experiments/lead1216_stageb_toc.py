"""LEAD-1216 Stage B, rules B1 step 1 (PREREG Amendment 7): table of contents of a remote h5ad by HTTP ranges.

Reads names, shapes, types and category NAMES only. Prints no cell counts per category, no gene names, no values.
Hard cap on transferred bytes; aborts if the server ignores ranges or the file's identity changes.
Usage: lead1216_stageb_toc.py selftest | lead1216_stageb_toc.py run OUT.json
"""
import hashlib
import io
import json
import re
import sys
import urllib.request

import h5py

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE306nnn/GSE306257/suppl/GSE306257_clean_dev_hqm_wb.h5ad"
SIZE = 16_368_935_397
CAP = 200_000_000
BLOCK = 65_536
MAX_CATS = 2_000
WANTED = re.compile(r"type|label|class|cluster|annot|animal|donor|individual|specimen|subject|sample|batch|librar|"
                    r"age|stage|time|region|area|tissue|structure|assay|chem|tech|species|dataset|name", re.I)
COUNTLIKE = re.compile(r"count|n_cells|num|size|freq", re.I)


class Abort(RuntimeError):
    pass


class RangeFile(io.RawIOBase):
    """Read-only remote file: block cache, transfer cap, identity check on every answer."""

    def __init__(self, url, size, cap):
        self.url, self.size, self.cap = url, size, cap
        self.pos = self.used = self.requests = 0
        self.ident, self.cache = None, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def _fetch(self, first, last):
        a, b = first * BLOCK, min((last + 1) * BLOCK, self.size) - 1
        want = b - a + 1
        if self.used + want > self.cap:
            raise Abort(f"cap: {self.used} used, {want} more wanted")
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"})
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206 or r.headers.get("Content-Range") != f"bytes {a}-{b}/{self.size}":
                raise Abort(f"range ignored or size changed: {r.status} {r.headers.get('Content-Range')}")
            ident = (r.headers.get("ETag"), r.headers.get("Last-Modified"))
            if self.ident is None:
                self.ident = ident
            if ident != self.ident or ident == (None, None):
                raise Abort(f"file identity changed or missing: {self.ident} {ident}")
            data = r.read(want + 1)
        self.used += len(data)
        self.requests += 1
        if len(data) != want:
            raise Abort(f"short or long answer: {len(data)} of {want}")
        for i in range(first, last + 1):
            self.cache[i] = data[(i - first) * BLOCK:(i - first + 1) * BLOCK]

    def readinto(self, buf):
        n = max(0, min(len(buf), self.size - self.pos))
        if n == 0:
            return 0
        lo, hi = self.pos // BLOCK, (self.pos + n - 1) // BLOCK
        i = lo
        while i <= hi:
            if i in self.cache:
                i += 1
                continue
            j = i
            while j < hi and j + 1 not in self.cache:
                j += 1
            self._fetch(i, j)
            i = j + 1
        whole = b"".join(self.cache[k] for k in range(lo, hi + 1))
        off = self.pos - lo * BLOCK
        buf[:n] = whole[off:off + n]
        self.pos += n
        return n


def text(v):
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)


def describe(o):
    if isinstance(o, h5py.Dataset):
        return {"kind": "dataset", "shape": list(o.shape or ()), "dtype": str(o.dtype)}
    d = {"kind": text(o.attrs.get("encoding-type", "group"))}
    if "shape" in o.attrs:
        d["shape"] = [int(x) for x in o.attrs["shape"]]
    if "data" in o:
        d["data_dtype"], d["stored_values"] = str(o["data"].dtype), int(o["data"].shape[0])
    return d


def categories(obs, name):
    """Category names in stored order; never how many cells each one has. None if not categorical."""
    o = obs[name]
    if isinstance(o, h5py.Group) and "categories" in o:
        c = o["categories"]
    elif "__categories" in obs and name in obs["__categories"]:
        c = obs["__categories"][name]
    else:
        return None
    if c.shape[0] > MAX_CATS:
        return {"n": int(c.shape[0]), "names": "not read, too many"}
    return {"n": int(c.shape[0]), "names": sorted(text(v) for v in c[:])}


def id_format(var):
    key = text(var.attrs.get("_index", "_index"))
    if not isinstance(var, h5py.Group) or key not in var:
        return "unknown"
    ids = [text(v) for v in var[key][:50]]
    return {"looked_at": len(ids), "ensembl_like": sum(bool(re.match(r"ENS[A-Z]*G\d+", v)) for v in ids),
            "numeric": sum(v.isdigit() for v in ids)}


def toc(fobj):
    out = {}
    with h5py.File(fobj, "r") as f:
        out["top"] = {k: describe(f[k]) for k in f}
        for g in ("layers", "raw", "obsm", "varm", "obsp", "uns"):
            if g in f and isinstance(f[g], h5py.Group):
                out[g] = {k: describe(f[g][k]) for k in f[g]}
        if "uns" in f:
            out["uns_text"] = {k: text(v[()])[:500] for k, v in f["uns"].items()
                               if isinstance(v, h5py.Dataset) and v.shape == () and h5py.check_string_dtype(v.dtype)}
        obs = f["obs"]
        if isinstance(obs, h5py.Dataset):
            out["obs_compound"] = list(obs.dtype.names)
        else:
            cols = [k for k in obs if k != "__categories"]
            out["obs_columns"] = {k: describe(obs[k]) for k in cols}
            out["categories"] = {k: categories(obs, k) for k in cols if WANTED.search(k) and not COUNTLIKE.search(k)}
        for v in ("var", "raw/var"):
            if v in f and isinstance(f[v], h5py.Group):
                out[v + "_columns"] = sorted(f[v])
                out[v + "_ids"] = id_format(f[v])
    return out


def selftest():
    import http.server
    import os
    import tempfile
    import threading

    import numpy as np

    d = tempfile.mkdtemp()
    p = os.path.join(d, "t.h5ad")
    s = h5py.string_dtype()
    with h5py.File(p, "w") as f:
        f.create_dataset("X", data=np.random.default_rng(0).random((4000, 500)))
        ly = f.create_group("layers/counts")
        ly.attrs["encoding-type"], ly.attrs["shape"] = "csr_matrix", [4000, 500]
        ly.create_dataset("data", data=np.ones(7, "f4"))
        o = f.create_group("obs")
        for n, c in (("cell_type", ["tB", "tA"]), ("animal", ["m1", "m2"]), ("n_counts_class", ["hidden"])):
            g = o.create_group(n)
            g.attrs["encoding-type"] = "categorical"
            g.create_dataset("categories", data=c, dtype=s)
            g.create_dataset("codes", data=np.zeros(4000, "i1"))
        o.create_dataset("batch_name", data=["SECRETVALUE"] * 4000, dtype=s)
        v = f.create_group("var")
        v.attrs["_index"] = "gid"
        v.create_dataset("gid", data=[f"ENSMMUG{i:011d}" for i in range(500)], dtype=s)
        f.create_dataset("uns/note", data="processed", dtype=s)
    blob = open(p, "rb").read()
    mode = {"m": "ok", "n": 0}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            a, b = map(int, self.headers["Range"][6:].split("-"))
            mode["n"] += 1
            full = mode["m"] == "ignore"
            body = blob if full else blob[a:b + 1]
            self.send_response(200 if full else 206)
            if not full:
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(blob)}")
            self.send_header("ETag", str(mode["n"]) if mode["m"] == "change" else "x")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/t"
    r = RangeFile(url, len(blob), CAP)
    t = toc(r)
    with open(p, "rb") as local:
        assert t == toc(local), "remote and local answers differ"
    assert r.used < len(blob) / 4, (r.used, len(blob))
    assert t["categories"]["cell_type"] == {"n": 2, "names": ["tA", "tB"]}
    assert t["categories"]["batch_name"] is None and "n_counts_class" not in t["categories"]
    assert t["var_ids"]["ensembl_like"] == 50 and t["layers"]["counts"]["shape"] == [4000, 500]
    assert t["uns_text"] == {"note": "processed"}
    assert not re.search("SECRETVALUE|ENSMMUG|hidden", json.dumps(t))
    for m, size, cap in (("ignore", len(blob), CAP), ("change", len(blob), CAP), ("ok", len(blob) + 1, CAP),
                         ("ok", len(blob), BLOCK + 10)):
        mode["m"] = m
        r = RangeFile(url, size, cap)
        try:
            r.seek(0)
            r.read(10)
            r.seek(5 * BLOCK)
            r.read(10)
            if size != len(blob):
                r.seek(size - 5)
                r.read(5)
        except Abort:
            assert r.used <= cap
            continue
        raise AssertionError(f"no abort: {m} {size} {cap}")
    srv.shutdown()
    print("selftest ok")


def run(out):
    r = RangeFile(URL, SIZE, CAP)
    res = {"url": URL, "size": SIZE, "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    try:
        res["toc"], res["status"] = toc(r), "complete"
    except Exception as e:  # an incomplete look is recorded as unresolved, never retried with other settings
        res["status"] = f"unresolved: {type(e).__name__}: {e}"
    res.update(bytes_transferred=r.used, requests=r.requests, identity=r.ident)
    with open(out, "x", encoding="ascii", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(res["status"], r.used, "bytes", r.requests, "requests")


if __name__ == "__main__":
    selftest() if sys.argv[1] == "selftest" else run(sys.argv[2])
