"""LEAD-1216-B9 (draft Amendment 11): read a run in fixed row blocks and join the block outputs.

Pure-Python parts only, tested on made-up data:
  plan(rows, blocks)        fixed, consecutive, non-overlapping row ranges covering every row once
  covers(ranges, rows)      check of that rule
  verify(path, size, md5)   whole-object check against the registered size and MD5
  spots(records, lengths, first, last)  every spot first..last once, mates in order, barcode/UMI read present, lengths as registered
  join(parts, ...)          merge per-block bus files: equivalence classes remapped by transcript
                            membership onto one shared table, records streamed unsorted; the frozen
                            bustools sort and count run once on the joined file (they de-duplicate).
Run: uv run python -I -X utf8 experiments/lead1216_stageb_blocks.py --selftest   (no network, no real reads)
     ... lead1216_stageb_blocks.py synthetic OUT.json   (Linux runner: made-up reads, real programs)
"""
import hashlib
import struct
import sys
import tempfile
from pathlib import Path

HEADER = struct.Struct("<4sIIII")
RECORD = struct.Struct("<QQiIII")  # barcode, UMI, ec, count, flags, pad (32 bytes)
CHUNK = 1 << 20


def plan(rows, blocks):
    if rows < 1 or blocks < 1:
        raise ValueError("rows and blocks must be positive")
    blocks = min(blocks, rows)
    size, extra = divmod(rows, blocks)
    out, start = [], 1
    for i in range(blocks):
        end = start + size + (1 if i < extra else 0) - 1
        out.append((start, end))
        start = end + 1
    return out


def covers(ranges, rows):
    want = 1
    for start, end in ranges:
        if start != want or end < start:
            return False
        want = end + 1
    return want == rows + 1


def verify(path, size, md5):
    path = Path(path)
    if path.stat().st_size != size:
        return False
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest() == md5.lower()


def spots(records, lengths, first, last):
    """Streamed, constant memory. records: (spot_id, mate, sequence) in order; every spot first..last must
    appear exactly once with each mate in order 1, 2, ... and the registered lengths (None = any)."""
    mates = sorted(lengths)
    want_spot, want_mate = first, 0
    for spot, mate, seq in records:
        if spot != want_spot or mate != mates[want_mate]:
            return False, f"expected spot {want_spot} mate {mates[want_mate]}, got spot {spot} mate {mate}"
        need = lengths[mate]
        if need is not None and len(seq) != need:
            return False, f"spot {spot} mate {mate} length {len(seq)} != {need}"
        want_mate += 1
        if want_mate == len(mates):
            want_spot, want_mate = want_spot + 1, 0
    if want_mate or want_spot != last + 1:
        return False, f"stopped at spot {want_spot} mate {mates[want_mate]}, expected end {last}"
    return True, f"{last - first + 1} spots"


def read_ec(path, ntx=None):
    table = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            ec, tx = line.split("\t")
            e, members = int(ec), tuple(sorted(int(t) for t in tx.split(",")))
            if e in table:
                raise ValueError(f"{path}: ec {e} twice")
            if ntx is not None and (members[0] < 0 or members[-1] >= ntx):
                raise ValueError(f"{path}: ec {e} names a transcript out of range")
            table[e] = members
    return table


def read_bus(path):
    data = Path(path).read_bytes()
    magic, version, bclen, umilen, tlen = HEADER.unpack_from(data)
    if magic != b"BUS\0" or version != 1:
        raise ValueError(f"{path}: not a version-1 bus file")
    if HEADER.size + tlen > len(data):
        raise ValueError(f"{path}: header text runs past the end")
    start = HEADER.size + tlen
    body = data[start:]
    if len(body) % RECORD.size:
        raise ValueError(f"{path}: truncated record")
    meta = (version, bclen, umilen, data[HEADER.size:start])
    return meta, [RECORD.unpack_from(body, i) for i in range(0, len(body), RECORD.size)]


def write_bus(path, meta, records):
    version, bclen, umilen, text = meta
    with open(path, "wb") as f:
        f.write(HEADER.pack(b"BUS\0", version, bclen, umilen, len(text)) + text)
        for r in records:
            f.write(RECORD.pack(*r))


def records(path, meta_out):
    """Streams the records of one bus file in chunks; puts its (version, bclen, umilen, text) into meta_out."""
    with open(path, "rb") as f:
        head = f.read(HEADER.size)
        if len(head) != HEADER.size:
            raise ValueError(f"{path}: no header")
        magic, version, bclen, umilen, tlen = HEADER.unpack(head)
        if magic != b"BUS\0" or version != 1:
            raise ValueError(f"{path}: not a version-1 bus file")
        text = f.read(tlen)
        if len(text) != tlen:
            raise ValueError(f"{path}: header text runs past the end")
        meta_out.append((version, bclen, umilen, text))
        while body := f.read(RECORD.size * 32768):
            if len(body) % RECORD.size:
                raise ValueError(f"{path}: truncated record")
            yield from RECORD.iter_unpack(body)


def join(parts, out_bus, out_ec, out_tx):
    """parts: [(bus_path, ec_path, transcripts_path)], all blocks with one transcript list (order kept) and one layout.
    Records are streamed with remapped classes and flags kept, unsorted; the frozen bustools sort follows."""
    shared, index, meta, n = None, {}, None, 0
    with open(out_bus, "wb") as out:
        for bus, ec, tx in parts:
            names = Path(tx).read_text().split()
            if shared is None:
                shared = names
            elif names != shared:
                raise ValueError("blocks disagree on the transcript list")
            remap = {e: index.setdefault(members, len(index)) for e, members in read_ec(ec, len(shared)).items()}
            got = []
            for bc, umi, e, count, flags, pad in records(bus, got):
                if meta is None:
                    meta = got[0]
                    out.write(HEADER.pack(b"BUS\0", meta[0], meta[1], meta[2], len(meta[3])) + meta[3])
                elif got[0][:3] != meta[:3]:
                    raise ValueError("blocks disagree on barcode/UMI layout")
                if e not in remap:
                    raise ValueError(f"{bus}: ec {e} missing from its table")
                out.write(RECORD.pack(bc, umi, remap[e], count, flags, pad))
                n += 1
        if meta is None:
            raise ValueError("no records in any block")
    Path(out_ec).write_text("".join(f"{i}\t{','.join(map(str, m))}\n" for m, i in sorted(index.items(), key=lambda kv: kv[1])))
    Path(out_tx).write_text("\n".join(shared) + "\n")
    return n, len(index)


def molecules(bus, ec):
    """Reference de-duplication for tests: (barcode, UMI, transcript set) -> summed count."""
    table = read_ec(ec)
    _, records = read_bus(bus)
    out = {}
    for bc, umi, e, count, *_ in records:
        key = (bc, umi, table[e])
        out[key] = out.get(key, 0) + count
    return out


def selftest():
    import random

    rng = random.Random(11)
    ok = 0
    for rows in (1, 7, 27_280_171):
        for k in (1, 3, 8, 64):
            r = plan(rows, k)
            assert covers(r, rows), (rows, k)
            assert len(r) == min(k, rows)
    assert not covers([(1, 5), (5, 9)], 9) and not covers([(1, 4), (6, 9)], 9) and not covers([(1, 8)], 9)
    ok += 1
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        p = t / "obj"
        p.write_bytes(bytes(rng.randrange(256) for _ in range(5000)))
        good = hashlib.md5(p.read_bytes()).hexdigest()
        assert verify(p, 5000, good) and not verify(p, 4999, good) and not verify(p, 5000, "0" * 32)
        ok += 1
        lengths = {1: 28, 2: 90}
        rec = [(s, m, "A" * lengths[m]) for s in range(1, 6) for m in (1, 2)]
        f = (rec, lengths, 1, 5)
        assert spots(*f)[0]
        assert not spots(rec[:-1], lengths, 1, 5)[0]                       # omitted mate
        assert not spots(rec + [rec[-1]], lengths, 1, 5)[0]                # duplicated mate
        assert not spots(rec[:-1] + [(5, 2, "A" * 89)], lengths, 1, 5)[0]  # truncated
        assert not spots(list(reversed(rec)), lengths, 1, 5)[0]            # out of order
        assert not spots(rec[:4] + rec[6:], lengths, 1, 5)[0]              # whole spot missing
        assert not spots([], lengths, 1, 5)[0]                             # empty input
        assert not spots(rec[:-2], lengths, 1, 5)[0]                       # last spot missing
        assert not spots([(s, 3 - m, q) for s, m, q in rec], lengths, 1, 5)[0]  # mates swapped
        ok += 1
        ntx = 12
        names = [f"t{i}" for i in range(ntx)]
        sets = [tuple(sorted(rng.sample(range(ntx), rng.randint(1, 3)))) for _ in range(40)]
        reads = [(rng.randrange(50), rng.randrange(30), rng.choice(sets)) for _ in range(3000)]
        meta = (1, 16, 12, b"made-up")

        def emit(folder, chunk):
            folder.mkdir()
            local = {(i,): i for i in range(ntx)}  # singletons first, as kallisto lists them
            recs = []
            for bc, umi, s in chunk:
                recs.append((bc, umi, local.setdefault(s, len(local)), 1, 0, 0))
            rng.shuffle(recs)
            write_bus(folder / "output.bus", meta, recs)
            (folder / "matrix.ec").write_text("".join(f"{i}\t{','.join(map(str, s))}\n" for s, i in sorted(local.items(), key=lambda kv: kv[1])))
            (folder / "transcripts.txt").write_text("\n".join(names) + "\n")
            return folder / "output.bus", folder / "matrix.ec", folder / "transcripts.txt"

        whole = emit(t / "whole", reads)
        truth = molecules(whole[0], whole[1])
        assert any(v > 1 for v in truth.values())  # some molecules are read more than once, so they span blocks
        for k in (1, 2, 5, 17):
            parts = [emit(t / f"b{k}_{i}", reads[a - 1:b]) for i, (a, b) in enumerate(plan(len(reads), k))]
            n, _ = join(parts, t / f"j{k}.bus", t / f"j{k}.ec", t / f"j{k}.txt")
            assert n == len(reads)
            assert molecules(t / f"j{k}.bus", t / f"j{k}.ec") == truth, k
        ok += 1
        for broken in ("0\t99\n", "0\t1\n0\t2\n"):  # transcript out of range, ec twice
            (t / "bad.ec").write_text(broken)
            try:
                read_ec(t / "bad.ec", ntx)
                raise AssertionError("bad ec table accepted")
            except ValueError:
                pass
        bad = emit(t / "bad", reads[:10])
        (t / "bad" / "transcripts.txt").write_text("x\n")
        try:
            join([whole, bad], t / "x.bus", t / "x.ec", t / "x.txt")
            raise AssertionError("join accepted different transcript lists")
        except ValueError:
            pass
        ok += 1
    print(f"selftest: {ok} of 5 groups passed")


# ---------------------------------------------------------------- synthetic runner test (Linux: real programs)

def synthetic(out_path):
    """Made-up reads counted whole and in 1, 3 and 7 row blocks (joined), both layouts; gene matrices must be identical."""
    import importlib.util
    import json
    import random
    from collections import Counter
    from unittest import mock

    import scipy.io
    spec = importlib.util.spec_from_file_location("lead1216_stageb_count", Path(__file__).resolve().parent / "lead1216_stageb_count.py")
    cnt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cnt)
    old, base = cnt.old, cnt.base
    result = {"script_sha256": base.digest(__file__), "python": sys.version.split()[0], "passed": False, "gates": {}}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            with mock.patch.object(base, "FETCH", {"kb.tar.gz": base.FETCH["kb.tar.gz"]}):
                result["downloads"] = base.fetch(t)
            result["binaries"] = base.extract_binaries(t / "kb.tar.gz", t)
            files, log = old.small_case(t), {}
            base.run_tool([t / "kallisto", "index", "-k", str(base.K), "-t", "1", "-T", t / "kt", "-d", files[1], "-i", t / "s.idx",
                           files[2]], t, log)
            blocks, *_ = cnt.plan(files)
            reads = blocks["A"][0] + blocks["A"][1]  # the second part repeats molecules of the first
            table = [line.split() for line in files[3].read_text().splitlines()]
            gene_of = dict(map(tuple, table))
            windows = {}
            for (_, gene), (_, raw) in zip(table, base.read_fasta(files[2]), strict=True):
                text = base.usable_part(raw)
                windows.setdefault(gene, []).extend(text[i:i + 90] for i in range(0, len(text) - 89, 30))
            home = old.containing_genes(files[2], table, {w for x in windows.values() for w in x})
            shared = sorted(w for w, h in home.items() if len(h) > 1)
            amb = "TTTTGGGGCCCCAAAA"
            rng = random.Random(7)
            extra = [(amb, old.letters(900000 + i, 10) + "AC", "ambiguous", w) for i, w in enumerate(shared * 3)]
            reads = reads + extra
            rng.shuffle(reads)
            result["read_pairs"], result["ambiguous_pairs"] = len(reads), len(extra)

            def count(pairs, out, layout):
                out.mkdir()
                r = cnt.write_blocks([pairs], out, "R")[0]
                base.run_tool([t / "kallisto", "bus", "-i", t / "s.idx", "-o", out, "-x", cnt.LAYOUTS[layout], "--fr-stranded", "-t", "4",
                               *r], out, {})
                return out / "output.bus", out / "matrix.ec", out / "transcripts.txt"

            def matrix(bus, ec, tx, out):
                base.run_tool([t / "bustools", "sort", "-t", "1", "-T", out / "sort", "-o", out / "sorted.bus", bus], out, {})
                base.run_tool([t / "bustools", "count", "-o", out / "counts", "-g", files[3], "-e", ec, "-t", tx, "--genecounts", "--umi-gene",
                               out / "sorted.bus"], out, {})
                bars, genes = ((out / f"counts.{x}.txt").read_text().split() for x in ("barcodes", "genes"))
                m = scipy.io.mmread(out / "counts.mtx").tocoo()
                coords = list(zip(m.row.tolist(), m.col.tolist(), strict=True))
                if m.shape != (len(bars), len(genes)) or len(set(coords)) != len(coords) or len(set(bars)) != len(bars):
                    raise RuntimeError(f"{out}: matrix shape or coordinates invalid")
                if not all(float(x).is_integer() and x > 0 for x in m.data.tolist()):
                    raise RuntimeError(f"{out}: matrix entry not a positive integer")
                return {(bars[r], genes[c]): int(n) for (r, c), n in zip(coords, m.data.tolist(), strict=True)}

            def membership(bus, ec, tx):
                """Record multiplicity by (barcode, UMI, transcript names), and whether a used class spans two genes."""
                names = Path(tx).read_text().split()
                table = read_ec(ec, len(names))
                seen, cross = Counter(), False
                for bc, umi, e, n, *_ in records(bus, []):
                    members = frozenset(names[x] for x in table[e])
                    seen[(bc, umi, members)] += n
                    cross = cross or len({gene_of[x] for x in members}) > 1
                return seen, cross

            for layout, end in cnt.UMI_END.items():
                truth = Counter((b, g) for b, _, g in {(b, u[:end - 16], g) for b, u, g, _ in reads if b != amb})
                whole = t / f"{layout}_whole"
                wparts = count(reads, whole, layout)
                wseen, wcross = membership(*wparts)
                ref = matrix(*wparts, whole)
                gates = {"whole_equals_planted_truth": {k: n for k, n in ref.items() if k[0] != amb} == dict(truth)}
                for k in (1, 3, 7):
                    ranges = plan(len(reads), k)
                    parts = [count(reads[a - 1:b], t / f"{layout}_{k}_{i}", layout) for i, (a, b) in enumerate(ranges)]
                    j = t / f"{layout}_{k}_joined"
                    j.mkdir()
                    n, nec = join(parts, j / "j.bus", j / "j.ec", j / "j.txt")
                    jseen, multi = membership(j / "j.bus", j / "j.ec", j / "j.txt")
                    gates[f"blocks_{k}_records_identical_by_membership"] = jseen == wseen
                    got = matrix(j / "j.bus", j / "j.ec", j / "j.txt", j)
                    gates[f"blocks_{k}_cover_all_rows"] = covers(ranges, len(reads))
                    gates[f"blocks_{k}_matrix_identical"] = got == ref
                    gates[f"blocks_{k}_cross_gene_ec_used_by_a_record"] = multi and wcross
                    result.setdefault("records", {})[f"{layout}_{k}"] = n
                gates["cross_block_duplicates_present"] = any(
                    len({i for i, (a, b) in enumerate(plan(len(reads), 7)) for r in reads[a - 1:b] if (r[0], r[1][:end - 16], r[2]) == key}) > 1
                    for key in {(b, u[:end - 16], g) for b, u, g, _ in reads})
                result["gates"][layout] = gates
                result.setdefault("molecules", {})[layout] = sum(ref.values())
            result["passed"] = all(all(g.values()) for g in result["gates"].values())
    except Exception as error:  # the reason must reach the result file
        result["error"] = f"{type(error).__name__}: {error}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result.get(k) for k in ("passed", "gates", "error")}, indent=1))
    return result["passed"]


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif len(sys.argv) == 3 and sys.argv[1] == "synthetic":
        sys.exit(not synthetic(Path(sys.argv[2])))
    else:
        print(__doc__)
