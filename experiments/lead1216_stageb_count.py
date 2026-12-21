"""LEAD-1216 Stage B, order step 4 (PREREG Amendment 8 and M4): counting step for one library, and its synthetic two-whitelist test.

A library's read pairs are filtered by the exact barcodes of its own cells and streamed as one input to the frozen counting commands.
No barcode correction; cells without a molecule stay as zero rows; two layouts (V2: UMI of 10 bases, V3: 12).
Usage: lead1216_stageb_count.py selftest | lead1216_stageb_count.py synthetic OUT.json   (the second needs Linux: real programs)
"""
import contextlib
import importlib.util
import itertools
import json
import os
import queue
import random
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import scipy.io
import scipy.sparse

HERE = Path(__file__).resolve().parent
TEST_SHA = "dab85aaa108b883ed20e2603c55775cf950729cd031def496048710c4c23a4ec"
spec = importlib.util.spec_from_file_location("lead1216_ref_index_test", HERE / "lead1216_ref_index_test.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
base = old.base

UMI_END = {"v2": 26, "v3": 28}
LAYOUTS = {name: f"0,0,16:0,16,{end}:1,0,0" for name, end in UMI_END.items()}
BATCH = 5000  # read pairs written to the pipes at a time
GATES = ("1_shared_cells_identical_under_both_lists", "2_counts_equal_the_planted_truth", "3_no_cell_outside_the_list",
         "4_listed_cell_without_reads_is_a_zero_row", "5_molecule_in_two_blocks_counts_once",
         "6_same_barcode_in_two_libraries_stays_two_cells", "7_umi_tail_ignored_in_v2_only")


# ---------------------------------------------------------------- counting one library

def mate(name):
    return name.split()[0].removesuffix(b"/1").removesuffix(b"/2")


def kept(blocks, allowed, end, seen):
    """Read pairs whose first 16 bases are a listed barcode. blocks: (read 1, read 2) binary streams, all of one library."""
    for one, two in blocks:
        while True:
            a, b = ([f.readline() for _ in range(4)] for f in (one, two))
            if not a[0] and not b[0]:
                break
            if not a[3].endswith(b"\n") or not b[3].endswith(b"\n") or mate(a[0]) != mate(b[0]):
                raise RuntimeError("mates out of step, or reads cut short")
            if any(x[0][:1] != b"@" or x[2][:1] != b"+" or len(x[1].rstrip()) != len(x[3].rstrip()) for x in (a, b)):
                raise RuntimeError("broken read record")
            if len(a[1].rstrip()) < end:
                raise RuntimeError("read 1 is shorter than the layout")
            seen["read_pairs"] += 1
            if a[1][:16] in allowed:
                seen["read_pairs_kept"] += 1
                yield b"".join(a), b"".join(b)


def feed(reads, pipes, run):
    """Writes both mates at once; stops if the program ends before it has read everything."""
    queues, failed = [queue.Queue(4) for _ in pipes], []

    def write(path, waiting):
        try:
            with open(path, "wb") as f:
                while (data := waiting.get()) is not None:
                    f.write(data)
        except OSError as error:
            failed.append(error)

    def put(waiting, data):
        while True:
            if failed or run.poll() is not None:
                raise RuntimeError("the counting program ended before all reads were sent")
            with contextlib.suppress(queue.Full):
                return waiting.put(data, timeout=1)

    threads = [threading.Thread(target=write, args=x, daemon=True) for x in zip(pipes, queues, strict=True)]
    for t in threads:
        t.start()
    reads = iter(reads)
    while batch := list(itertools.islice(reads, BATCH)):
        for waiting, side in zip(queues, zip(*batch, strict=True), strict=True):
            put(waiting, b"".join(side))
    for waiting in queues:
        put(waiting, None)
    run.wait()
    for t in threads:
        t.join(10)
    if failed or any(t.is_alive() for t in threads):
        raise RuntimeError("the counting program did not read all reads")


def with_kallisto(tools, index, table):
    """The frozen commands (lead1216_ref_index_test.count_with), with pipes in place of read files."""
    def count(reads, layout, out, log):
        out.mkdir()
        pipes = [out / "r1.fifo", out / "r2.fifo"]
        for p in pipes:
            os.mkfifo(p)
        command = [tools / "kallisto", "bus", "-i", index, "-o", out, "-x", LAYOUTS[layout], "--fr-stranded", "-t", "1", *pipes]
        with open(out / "kallisto.log", "wb") as err:
            run = subprocess.Popen(list(map(str, command)), stdout=subprocess.DEVNULL, stderr=err)
            try:
                feed(reads, pipes, run)
            finally:
                run.kill()  # does nothing if it has ended
                code = run.wait()
                log["kallisto bus"] = {"exit_code": code, "log": (out / "kallisto.log").read_text(errors="replace")
                                       .replace(str(out), "<out>").splitlines()[-30:]}
        if code:
            raise RuntimeError("kallisto bus failed")
        log["reads_processed"] = json.loads((out / "run_info.json").read_text())["n_processed"]
        base.run_tool([tools / "bustools", "sort", "-t", "1", "-T", out / "sort", "-o", out / "sorted.bus", out / "output.bus"], out, log)
        base.run_tool([tools / "bustools", "count", "-o", out / "counts", "-g", table, "-e", out / "matrix.ec", "-t", out / "transcripts.txt",
                       "--genecounts", "--umi-gene", out / "sorted.bus"], out, log)
    return count


def library_matrix(out, library, allowed):
    """(cell names, genes, counts) with one row per listed barcode, zero rows included."""
    barcodes, genes = ((out / f"counts.{x}.txt").read_text().split() for x in ("barcodes", "genes"))
    m = scipy.io.mmread(out / "counts.mtx").tocoo()
    rows = sorted(x.decode() for x in allowed)
    place = {b: i for i, b in enumerate(rows)}
    if m.shape != (len(barcodes), len(genes)) or len(set(barcodes)) != len(barcodes) or len(set(genes)) != len(genes):
        raise RuntimeError("count matrix does not fit its names")
    if not set(barcodes) <= set(place):
        raise RuntimeError("counted cell outside the list")
    if not np.isfinite(m.data).all() or (m.data < 1).any() or (m.data != np.floor(m.data)).any():
        raise RuntimeError("count that is not a positive whole number")
    where = np.array([place[b] for b in barcodes], int)
    full = scipy.sparse.coo_matrix((m.data.astype(np.int64), (where[m.row], m.col)), shape=(len(rows), len(genes))).tocsr()
    if full.nnz != m.nnz:
        raise RuntimeError("count given twice")
    return [f"{b}_{library}" for b in rows], genes, full


def count_library(count, library, blocks, allowed, layout, out, log):
    seen = Counter()
    count(kept(blocks, allowed, UMI_END[layout], seen), layout, out, log)
    log.update(seen)
    if log.get("reads_processed", seen["read_pairs_kept"]) != seen["read_pairs_kept"]:
        raise RuntimeError("the counting program processed another number of reads than were kept")
    return library_matrix(out, library, allowed)


# ---------------------------------------------------------------- synthetic test

def bar(number):
    return old.letters(number * 5 + 4000, 16)  # last two letters of any two made-up cells differ by a planned amount


def plan(files):
    """Made-up reads: {library: two blocks of (barcode, UMI of 12, gene, text)}, the two lists, the near barcodes, the tail cell."""
    rng = random.Random(4)
    table = [line.split() for line in files[3].read_text().splitlines()]
    windows = {}
    for (_, gene), (_, raw) in zip(table, base.read_fasta(files[2]), strict=True):
        text = base.usable_part(raw)
        windows.setdefault(gene, []).extend(text[i:i + 90] for i in range(0, len(text) - 89, 30))
    home = old.containing_genes(files[2], table, {w for x in windows.values() for w in x})
    windows = {g: [w for w in x if home[w] == {g}] for g, x in windows.items()}
    if len(windows) != 6 or not all(windows.values()):
        raise RuntimeError("a made-up gene has no read of its own")
    small, large = {bar(i) for i in range(20)}, {bar(i) for i in range(10, 30)} | {bar(i) for i in range(100, 140)}
    empty, tail = bar(19), bar(10)
    near = {b[:-1] + "ACGT"["ACGT".index(b[-1]) ^ 2] for b in map(bar, range(8, 13))}
    if near & (small | large):
        raise RuntimeError("a near barcode is itself listed")
    number, blocks = itertools.count(), {}
    for library, cells, add in (("A", [bar(i) for i in range(30)], 0), ("B", [bar(i) for i in range(5, 15)], 2)):
        first, second = [], []
        for c, barcode in enumerate(cells + sorted(near)):
            for g, gene in enumerate(sorted(windows)):
                for _ in range(0 if barcode == empty else (c + g + add) % 4):
                    n = next(number)
                    read = (barcode, old.letters(n, 10) + "AC", gene)
                    first.append((*read, rng.choice(windows[gene])))
                    if n % 3 == 0:  # the same molecule again, in the other block
                        second.append((*read, rng.choice(windows[gene])))
        n = next(number)
        for ending in ("AA", "CC"):
            first.append((tail, old.letters(n, 10) + ending, "1", windows["1"][0]))
        rng.shuffle(first)
        rng.shuffle(second)
        blocks[library] = first, second
    return blocks, {"small": small, "large": large}, near, tail, empty


def truth(blocks, allowed, end, library):
    molecules = {(b, umi[:end - 16], gene) for block in blocks for b, umi, gene, _ in block if b in allowed}
    return Counter((f"{b}_{library}", gene) for b, _, gene in molecules)


def write_blocks(blocks, folder, library):
    paths = []
    for i, block in enumerate(blocks):
        pair = folder / f"{library}{i}_1.fastq", folder / f"{library}{i}_2.fastq"
        for path, side in zip(pair, (0, 1), strict=True):
            with open(path, "w", newline="\n") as f:
                for n, (barcode, umi, _, text) in enumerate(block):
                    letters = text if side else barcode + umi
                    f.write(f"@{library}{i}.{n} {n}/{side + 1}\n{letters}\n+\n{'F' * len(letters)}\n")
        paths.append(pair)
    return paths


def as_counts(result):
    names, genes, m = result
    m = m.tocoo()
    return {(names[r], genes[c]): int(n) for r, c, n in zip(m.row, m.col, m.data, strict=True)}


def of_cell(counts, cell):
    return {gene: n for (name, gene), n in counts.items() if name == cell}


def synthetic(count, files, folder, result):
    blocks, lists, near, tail, empty = plan(files)
    paths = {library: write_blocks(b, folder, library) for library, b in blocks.items()}
    result["read_pairs_sent"] = {library: sum(map(len, b)) for library, b in blocks.items()}
    result["listed_cells"] = {k: len(v) for k, v in lists.items()} | {"in both": len(lists["small"] & lists["large"])}
    result["gates"], result["logs"], got, right = {}, {}, {}, {}
    for layout, end in UMI_END.items():
        for library, name in (("A", "small"), ("A", "large"), ("B", "small")):
            key, log = f"{layout}_{library}_{name}", {}
            result["logs"][key] = log
            with contextlib.ExitStack() as stack:
                opened = [tuple(stack.enter_context(open(p, "rb")) for p in pair) for pair in paths[library]]
                got[key] = count_library(count, library, opened, {b.encode() for b in lists[name]}, layout, folder / key, log)
            if log["read_pairs_kept"] != sum(x[0] in lists[name] for block in blocks[library] for x in block):
                raise RuntimeError("filtered pair total differs from the plan")
            right[key] = truth(blocks[library], lists[name], end, library)
        a, b, c = (as_counts(got[f"{layout}_{x}"]) for x in ("A_small", "A_large", "B_small"))
        names = {k: got[f"{layout}_{k}"][0] for k in ("A_small", "A_large", "B_small")}
        shared = {f"{x}_A" for x in lists["small"] & lists["large"]}
        twice = {(f"{x}_A", gene) for x, _, gene, _ in blocks["A"][1] if x in lists["small"]}
        merged = {**a, **c}
        result["gates"][layout] = dict(zip(GATES, (
            len(shared) == 10 and any(k[0] in shared for k in a)
            and {k: n for k, n in a.items() if k[0] in shared} == {k: n for k, n in b.items() if k[0] in shared},
            all(as_counts(got[k]) == right[k] for k in right if k.startswith(layout)),
            all(set(names[k]) == {f"{x}_{k[0]}" for x in lists[k[2:]]} for k in names) and not near & {n[:16] for k in names for n in names[k]},
            all(f"{empty}_A" in names[k] and not any(x[0] == f"{empty}_A" for x in as_counts(got[f"{layout}_{k}"])) for k in ("A_small", "A_large")),
            bool(twice) and all(a.get(k) == right[f"{layout}_A_small"][k] for k in twice),
            len(merged) == len(a) + len(c) and {} != of_cell(a, f"{tail}_A") != of_cell(c, f"{tail}_B") != {},
            None), strict=True))
    v2, v3 = (as_counts(got[f"{x}_A_small"]) for x in UMI_END)
    only = {k: v3.get(k, 0) - v2.get(k, 0) for k in v2.keys() | v3.keys() if v3.get(k, 0) != v2.get(k, 0)}
    for layout in UMI_END:
        result["gates"][layout][GATES[6]] = only == {(f"{tail}_A", "1"): 1}
    result["molecules_counted"] = {k: sum(as_counts(v).values()) for k, v in got.items()}
    result["passed"] = all(ok for gates in result["gates"].values() for ok in gates.values())
    return result["passed"]


def run_synthetic(out_path):
    result = {"script_sha256": base.digest(__file__), "python": sys.version.split()[0], "layouts": LAYOUTS, "passed": False}
    try:
        if base.digest(old.__file__) != TEST_SHA or base.digest(base.__file__) != old.BASE_SHA:
            raise RuntimeError("dependency changed")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with mock.patch.object(base, "FETCH", {"kb.tar.gz": base.FETCH["kb.tar.gz"]}):
                result["downloads"] = base.fetch(tmp)
            result["binaries"] = base.extract_binaries(tmp / "kb.tar.gz", tmp)
            files, log = old.small_case(tmp), {}
            result["index_log"] = log
            base.run_tool([tmp / "kallisto", "index", "-k", str(base.K), "-t", "1", "-T", tmp / "kt", "-d", files[1], "-i", tmp / "s.idx",
                           files[2]], tmp, log)
            (tmp / "reads").mkdir()
            synthetic(with_kallisto(tmp, tmp / "s.idx", files[3]), files, tmp / "reads", result)
    except Exception as error:  # the reason must reach the result file
        result["error"] = f"{type(error).__name__}: {error}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result.get(k) for k in ("passed", "gates", "error")}, indent=1))
    return result["passed"]


# ---------------------------------------------------------------- self-test (stand-in counter, any system)

def stand_in(files, fault=None):
    def count(reads, layout, out, log):
        end = UMI_END["v3" if fault == "layout" else layout]
        box = out.parent / f"{out.name}_in"
        box.mkdir()
        hit = fault == "list matters" and out.name.endswith("large")
        with open(box / "r1.fastq", "wb") as r1, open(box / "r2.fastq", "wb") as r2:
            for a, b in reads:
                name, letters, *rest = a.split(b"\n")
                if fault == "blocks apart" and b"1." in name[:4]:  # second block counted on its own
                    letters = letters[:16] + letters[17:end] + b"T"
                r1.write(b"\n".join((name, letters[:end], *rest)))
                r2.write(b)
                if hit and letters[:16] == bar(10).encode():  # one molecule too many in a shared cell
                    hit = False
                    r1.write(b"\n".join((name, letters[:16] + b"T" * (end - 16), *rest)))
                    r2.write(b)
        old.stand_in(files, box, [])("s", out, log)
    return count


def selftest():
    assert base.digest(HERE / "lead1216_ref_index_test.py") == TEST_SHA
    assert LAYOUTS["v3"] == base.LAYOUT and mate(b"@S.1 1/1\n") == mate(b"@S.1 1/2\n") == mate(b"@S.1/2\n") != mate(b"@S.2/2\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = old.small_case(tmp)

        def outcome(name, counter):
            folder, result = tmp / name, {}
            folder.mkdir()
            return synthetic(counter, files, folder, result), result

        passed, good = outcome("good", stand_in(files))
        assert passed, good["gates"]
        assert outcome("again", stand_in(files))[1]["molecules_counted"] == good["molecules_counted"]
        for fault, gate in {"layout": 6, "blocks apart": 4, "list matters": 0}.items():
            passed, bad = outcome(fault, stand_in(files, fault))
            assert not passed and not all(g[GATES[gate]] for g in bad["gates"].values()), (fault, bad["gates"])
        real = kept

        def lose(blocks, allowed, end, seen):  # second block never reaches the counter
            return real(blocks[:1], allowed, end, seen)
        with mock.patch.dict(globals(), kept=lose):
            try:
                outcome("lose", stand_in(files))
            except RuntimeError as error:
                assert "differs from the plan" in str(error)
            else:
                raise AssertionError("lost block accepted")

        def rescue(blocks, allowed, end, seen):  # a filter that lets near barcodes through
            wide = allowed | {b[:-1] + x.encode() for b in allowed for x in "ACGT"}
            return real(blocks, wide, end, seen)
        with mock.patch.dict(globals(), kept=rescue):
            try:
                outcome("rescue", stand_in(files))
            except RuntimeError as error:
                assert "outside the list" in str(error)
            else:
                raise AssertionError("near barcode accepted")

        import io
        ok = b"@a/1\n" + b"A" * 28 + b"\n+\n" + b"F" * 28 + b"\n"
        two = ok.replace(b"/1", b"/2")
        assert len(list(kept([(io.BytesIO(ok), io.BytesIO(two))], {b"A" * 16}, 28, Counter()))) == 1
        assert not list(kept([(io.BytesIO(ok), io.BytesIO(two))], {b"C" * 16}, 28, Counter()))
        for a, b, end in ((ok, two.replace(b"@a", b"@b"), 28), (ok, b"", 28), (ok + ok, two, 28), (ok[:-5], two, 28), (ok, two, 29),
                          (ok.replace(b"+", b"-"), two, 28), (ok, two.replace(b"FF\n", b"\n"), 28), (ok[1:], two[1:], 28)):
            try:
                list(kept([(io.BytesIO(a), io.BytesIO(b))], {b"A" * 16}, end, Counter()))
            except RuntimeError:
                continue
            raise AssertionError("broken reads accepted")
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif len(sys.argv) == 3 and sys.argv[1] == "synthetic":
        sys.exit(not run_synthetic(Path(sys.argv[2])))
    else:
        sys.exit(__doc__)
