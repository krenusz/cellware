"""LEAD-1216-B5: which barcode layout (V2 or V3) each of the 26 Stage B libraries has. PREREG_LEAD1216.md, Amendment 8, chemistry clarification.

Check 1: share of a library's deposited barcodes in the two public lists. Check 2: base T share in the first 10,000 mate 1 records.
Both must agree, else the library is "stop". Only totals are written: never a barcode, never a read.
Usage: selftest | lists OUT | reads OUT | judge OUT   (OUT = a new local folder, not committed)
"""
import concurrent.futures as cf
import gzip
import hashlib
import io
import json
import pathlib
import random
import sys
import urllib.request
import zipfile
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CELLS = ROOT / ".sweep_runs/lead1216_b1b/whitelists"
WHEEL_URL = "https://files.pythonhosted.org/packages/f5/f3/5c2cd46509d5f3894d59de7bd72abef4e8cd81b47da4520a76e1ea87e733/ngs_tools-1.8.6-py3-none-any.whl"
WHEEL_BYTES, WHEEL_SHA = 50855868, "38aaa475c455c3a05b4ae497d01699ac27a7c2dc43f4f09f061acac106445165"
LISTS = {"V2": ("ngs_tools/chemistry/whitelists/10x_version2_whitelist.txt.gz", "fbc975917f9e63a9c0bc3ae74f284aaefc870e81", 737280),
         "V3": ("ngs_tools/chemistry/whitelists/10x_version3_whitelist.txt.gz", "840c3e6a3f4634a6a40a7537d9f2e72756efe398", 6794880)}
RUNS = {"E65-2019A_Motor_1": (27942627, 6675777860), "E65-2019A_Motor_2": (27942626, 855283192), "E65-2019A_PFC": (27942623, 18501039507),
        "E65-2019A_Parietal": (27942625, 14989815306), "E65-2019A_Somatosensory": (27942622, 3020446019),
        "E65-2019A_Temporal": (27942621, 14311079760), "E65-2019A_V1": (27942619, 24698574445),
        "E65-2019B_Motor_1": (27942576, 6700034189), "E65-2019B_Motor_2": (27942575, 4586793203), "E65-2019B_PFC": (27942573, 10860393552),
        "E65-2019B_Parietal": (27942574, 3524868913), "E65-2019B_Somatosensory": (27942572, 12307647368),
        "E65-2019B_Temporal": (27942571, 3846209799), "E65-2019B_V1": (27942569, 2835058275),
        "E80-2019_Motor_1": (27942562, 7227109267), "E80-2019_Motor_2": (27942561, 14264459736), "E80-2019_PFC": (27942558, 4509296830),
        "E80-2019_Parietal": (27942559, 4495486719), "E80-2019_Somatosensory": (27942555, 4863384021),
        "E80-2019_Temporal": (27942554, 1454393514), "E80-2019_V1": (27942552, 10156505798),
        "E80PFC": (27942538, 10739667921), "E80insula": (27942541, 13052525721), "E80motor": (27942539, 9895466584),
        "E80somato": (27942537, 4644923635), "E80temporal": (27942536, 13107869531)}
N, STEP, CAP = 10_000, 1_250_000, 5_000_000  # records per library; bytes per request; bytes per library, all requests together
OTHER = {"V2": "V3", "V3": "V2"}


def words(raw):
    """Set of 16-base barcodes; anything else in the file, or a repeat, is an error."""
    got = raw.decode("ascii").split()
    s = set(got)
    if len(s) != len(got) or any(len(w) != 16 or w.strip("ACGT") for w in s):
        raise ValueError("list is not unique 16-base barcodes")
    return s


def list_call(share):
    hit = [k for k in LISTS if share[k] >= 0.90 and share[OTHER[k]] < 0.50]
    return hit[0] if hit else "unclear"


def open_wheel(blob, lists=LISTS):
    out = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for k, (name, git, n) in lists.items():
            gz = z.read(name)
            if hashlib.sha1(b"blob %d\0" % len(gz) + gz).hexdigest() != git:
                raise ValueError(f"{k} list is not the pinned file")
            raw = gzip.decompress(gz)
            s = words(raw)
            if len(s) != n:
                raise ValueError(f"{k} list has {len(s)} entries")
            out[k] = (s, {"entries": len(s), "gz_sha256": hashlib.sha256(gz).hexdigest(), "text_sha256": hashlib.sha256(raw).hexdigest()})
    return out


def compare(lists, cells):
    flip = str.maketrans("ACGT", "TGCA")
    rep = {}
    for lib, s in cells.items():
        share = {k: len(s & lists[k][0]) / len(s) for k in lists}
        back = {w.translate(flip)[::-1] for w in s}
        rep[lib] = {"cells": len(s), "share": share, "share_reversed": {k: len(back & lists[k][0]) / len(s) for k in lists}, "call": list_call(share)}
    return rep


def records(blob, n=N):
    """First n sequences of a gzip FASTQ that may be cut off anywhere; None if there are fewer than n whole records."""
    d, out, rest = zlib.decompressobj(31), [], blob
    while rest:
        out.append(d.decompress(rest))
        rest = d.unused_data
        if d.eof:
            d = zlib.decompressobj(31)
        else:
            break
    lines = b"".join(out).split(b"\n")[:-1]
    if len(lines) < 4 * n:
        return None
    seqs = []
    for i in range(0, 4 * n, 4):
        head, seq, plus, qual = lines[i:i + 4]
        if head[:1] != b"@" or plus[:1] != b"+" or len(seq) != len(qual) or seq.strip(b"ACGTN"):
            raise ValueError("broken FASTQ record")
        seqs.append(seq)
    return seqs


def read_call(seqs, known=None):
    size = [len(s) for s in seqs]
    long = [s for s in seqs if len(s) >= 28]
    rep = {"records": len(seqs), "min_length": min(size), "max_length": max(size), "records_reaching_28": len(long)}
    if known:
        rep["share_of_reads_from_deposited_cells"] = sum(s[:16].decode() in known for s in seqs) / len(seqs)
    if len(long) < 5000:
        return rep | {"call": "documentation needed"}
    t = [sum(s[i] == 84 for s in long) / len(long) for i in range(28)]
    umi = sum(t[16:26]) / 10
    rep |= {"t_share_27": t[26], "t_share_28": t[27], "t_share_17_26": umi, "t_share_by_position": t}
    ends, ok = t[26:28], 0.15 <= umi <= 0.35
    call = "V2" if ok and min(ends) >= 0.80 and min(size) >= 26 else "V3" if ok and max(ends) <= 0.40 and min(size) >= 28 else "unclear"
    return rep | {"call": call}


def url_of(run):
    return f"https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR279/0{run % 100:02d}/SRR{run}/SRR{run}_1.fastq.gz"


def get_range(url, first, last, size):
    req = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}", "User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 206 or r.headers["Content-Range"] != f"bytes {first}-{last}/{size}":
            raise ValueError("server did not send the asked range of the listed file")
        return r.read(last - first + 1)


def first_reads(lib, get=get_range):
    run, size = RUNS[lib]
    blob, asked = b"", 0
    while asked + STEP <= CAP:  # a failed request also counts against the limit
        asked += STEP
        try:
            blob += get(url_of(run), len(blob), len(blob) + STEP - 1, size)
        except OSError:
            continue
        seqs = records(blob)
        if seqs:
            return seqs, {"run": f"SRR{run}", "bytes_asked": asked}
    raise ValueError("byte limit reached")


def look(lib, known, get=get_range):
    try:
        seqs, info = first_reads(lib, get)
        return info | read_call(seqs, known)
    except (ValueError, zlib.error) as e:
        return {"call": f"unresolved: {e}"}


def judge(lists, reads):
    if set(lists) != set(RUNS) or set(reads) != set(RUNS):
        raise ValueError("not all 26 libraries")
    both = {lib: (lists[lib]["call"], reads[lib]["call"]) for lib in RUNS}
    final = {lib: a if a == b and a in LISTS else "stop" for lib, (a, b) in both.items()}
    return {"verdict": "stop" if "stop" in final.values() else "pass", "layout": final, "list_and_read_call": both}


def save(path, obj):
    with open(path, "x", encoding="ascii", newline="\n") as f:
        json.dump({"script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()} | obj, f, indent=1)


def cells_of():
    got = {p.stem: words(p.read_bytes()) for p in CELLS.glob("*.txt")}
    if set(got) != set(RUNS):
        raise SystemExit("the local barcode files are not the 26 libraries")
    return got


def main(step, out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if step == "lists":
        with urllib.request.urlopen(WHEEL_URL, timeout=60) as r:
            blob = r.read(WHEEL_BYTES + 1)
        if len(blob) != WHEEL_BYTES or hashlib.sha256(blob).hexdigest() != WHEEL_SHA:
            raise SystemExit("package is not the pinned file")
        (out / "ngs_tools-1.8.6.whl").write_bytes(blob)  # kept as it is, never installed or run
        got = open_wheel(blob)
        res = {"package_sha256": WHEEL_SHA, "equal_to_vendor_files": "unverified", "lists": {k: v[1] for k, v in got.items()},
               "libraries": compare(got, cells_of())}
    elif step == "reads":
        cells = cells_of()
        with cf.ThreadPoolExecutor(4) as ex:
            res = {"libraries": dict(zip(RUNS, ex.map(lambda b: look(b, cells[b]), RUNS), strict=True))}
    else:
        res = judge(*(json.loads((out / f"{n}.json").read_text())["libraries"] for n in ("lists", "reads")))
    save(out / f"{step}.json", res)
    for lib, v in res.get("libraries", res.get("layout", {})).items():
        print(lib, v if isinstance(v, str) else {k: x for k, x in v.items() if k != "t_share_by_position"})
    print(step, "done", res.get("verdict", ""))


def selftest():
    rng = random.Random(1)

    def seq(n):
        return "".join(rng.choices("ACGT", k=n))

    def fastq(kind, n=N + 50, length=28, trim=0):
        made = [seq(26) + ("T" * 40 if kind == "V2" else seq(40)) for _ in range(n)]
        made = [m[:20 if i < trim else length] for i, m in enumerate(made)]
        return gzip.compress("".join(f"@r{i}\n{m}\n+\n{'F' * len(m)}\n" for i, m in enumerate(made)).encode())

    def call(blob):
        return read_call(records(blob))["call"]

    assert call(fastq("V2")) == "V2" and call(fastq("V3")) == "V3" and call(fastq("V3", length=60)) == "V3"
    assert call(fastq("V2", length=26)) == "documentation needed" and call(fastq("V3", trim=1)) == "unclear"
    mixed = [s for k in ("V2", "V3") for s in records(fastq(k))[:N // 2]]
    assert read_call(mixed)["call"] == "unclear" and read_call([b"T" * 28] * N)["call"] == "unclear"
    whole = fastq("V3")
    assert records(whole[:len(whole) // 2]) is None and len(records(whole[:-50] if records(whole[:-50]) else whole)) == N
    parts = gzip.compress(gzip.decompress(whole)[:300_001]) + gzip.compress(gzip.decompress(whole)[300_001:])
    assert records(parts) == records(whole)
    for bad in (b"@r\nACGT\n+\nFFF\n", b"r\nACGT\n+\nFFFF\n", b"@r\nACXT\n+\nFFFF\n"):
        try:
            records(gzip.compress(bad), 1)
            raise SystemExit("broken record not noticed")
        except ValueError:
            pass

    assert [list_call({"V2": a, "V3": b}) for a, b in ((0.9, 0.49), (0.1, 0.95), (0.95, 0.5), (0.89, 0.1), (0.95, 0.95))] == ["V2", "V3"] + ["unclear"] * 3
    two, three = [sorted({seq(16) for _ in range(300)}) for _ in range(2)]
    packed = {k: gzip.compress("\n".join(v).encode(), mtime=0) for k, v in (("V2", two), ("V3", three))}
    pins = {k: (LISTS[k][0], hashlib.sha1(b"blob %d\0" % len(g) + g).hexdigest(), 300) for k, g in packed.items()}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, g in packed.items():
            z.writestr(LISTS[k][0], g)
    rep = compare(open_wheel(buf.getvalue(), pins), {"a": set(two[:95] + three[:5]), "b": set(three[:100]), "c": set(two[:50] + three[:50])})
    assert [rep[x]["call"] for x in "abc"] == ["V2", "V3", "unclear"] and rep["a"]["share"]["V2"] == 0.95
    for wrong in ({"V2": (*pins["V2"][:2], 299)}, {"V2": (pins["V2"][0], "0" * 40, 300)}):
        try:
            open_wheel(buf.getvalue(), wrong)
            raise SystemExit("wrong list not noticed")
        except ValueError:
            pass

    asked = []

    def server(url, first, last, size):
        asked.append(last - first + 1)
        if len(asked) == 1:
            raise OSError("dropped")
        return whole[first:last + 1]

    def dead(*a):
        asked.append(STEP)
        raise OSError("down")

    assert look("E80PFC", None, server)["call"] == "V3" and len(asked) == 2
    asked.clear()
    assert look("E80PFC", None, dead)["call"].startswith("unresolved") and sum(asked) <= CAP
    assert len(RUNS) == len({r for r, _ in RUNS.values()}) == 26
    assert url_of(27942626).endswith("SRR279/026/SRR27942626/SRR27942626_1.fastq.gz")
    good = {b: {"call": "V3"} for b in RUNS}
    assert judge(good, good)["verdict"] == "pass"
    for other in ("V2", "unclear", "documentation needed"):
        r = judge(good, good | {"E80PFC": {"call": other}})
        assert r["verdict"] == "stop" and r["layout"]["E80PFC"] == "stop"
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif len(sys.argv) == 3 and sys.argv[1] in ("lists", "reads", "judge"):
        main(*sys.argv[1:])
    else:
        raise SystemExit(__doc__)
