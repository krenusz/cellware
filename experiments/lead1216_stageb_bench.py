"""LEAD-1216 Stage B, order step 5 (PREREG Amendment 8): one library counted once, to measure time, memory and disk.

Library: E65-2019A_Motor_2 (SRR27942626, the smallest). The reads are streamed, checked against the archive's md5 and never stored.
The count matrix is checked, hashed and thrown away. Only totals reach the result file: no cell name, no value of a single gene.
Usage: lead1216_stageb_bench.py selftest | lead1216_stageb_bench.py run INDEX OUT.json   (run: only in its own GitHub job, once)
"""
import contextlib
import gzip
import hashlib
import http.client
import http.server
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
COUNT_SHA = "8d119cf0851aa4d9af5b95f088dff8b0924fb563aae3c7a39bbb8cff751e7567"
CELLS_SHA = "d0d8357f01bb714618523d9f0ea86e2bd80984319259e5c12a3cfa5a410e6db5"
INDEX_SHA = "2749b84c17243a8f29a0b21cf638a7e5ace08586527c07c01fbc78a9e2d238f4"
TABLE_SHA = "6c5630b9730d5ad29b2a57ee94d7592b9cc3cc1d38bd11f5a1234376e62ded60"
FASTA_SHA = "dfbcf4eb86ed349639f1f623ae717f81537a71194e7ffba32858d39216d6c871"
GENES = HERE / "results_lead1216/ref_genes_D_2026-12-20.txt"
GENES_SHA = "5ba3be4fbcc3dc9b47d27925e5ba5fdd3707a7cc750a3587e56500991244e520"
LIST_SHA = "abe477b8bcc4c74db7e505d4414912ae55139bd46195a327f7fe61c453c52a9d"  # the library's cell barcodes, joined by line ends
LIBRARY, LAYOUT, CELLS = "E65-2019A_Motor_2", "v3", 985
PAIRS = 27_280_171
READS = "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR279/026/SRR27942626/SRR27942626_"
MATES = ((READS + "1.fastq.gz", 855_283_192, "7df1a71ba5d6c07fd400a58c519c612d"),
         (READS + "2.fastq.gz", 1_567_437_074, "63e87e04ecda157ea64dbaaef09b9fc7"))
LARGEST = {"library": "E65-2019A_V1", "read_pairs": 715_614_185}
LIMITS = {"hours": 6, "disk_bytes": 14 * 10**9, "memory_bytes": 16 * 10**9}  # per job, as registered
JOB = "lead1216_stageb_bench"
SHARE = 0.9  # least share of the deposited cells with a molecule
RETRIES, PAUSE = 5, 5  # new connections per file, seconds before the first of them
SORT_CAP = 4 * 2**30  # memory bustools sort is said to use at most by default; above it, it writes parts to disk. Not enforced here
MARGIN = 0.8  # a library fits a limit only if its estimate is within this part of it
CELL_BYTES = 22_000_000  # most that the repeated cell check may transfer; the frozen script allows more

spec = importlib.util.spec_from_file_location("lead1216_stageb_count", HERE / "lead1216_stageb_count.py")
count = importlib.util.module_from_spec(spec)
spec.loader.exec_module(count)
base = count.base


class NoResult(RuntimeError):
    """Something outside the counting failed (network, file, program). No check has been decided."""


class CheckFailed(RuntimeError):
    """A registered check was decided and is not met."""


def reason(error, stage=""):
    """Text for the public result: own messages, fixed words of the frozen counting script, else only the kind of error."""
    text = str(error)
    if isinstance(error, (NoResult, CheckFailed)):
        return text
    fixed = f'"{text}"' in Path(count.__file__).read_text(encoding="utf-8")
    return f"{type(error).__name__}{f' in stage {stage}' if stage else ''}{f': {text}' if fixed else ''}"


# ---------------------------------------------------------------- reads, straight from the archive

class Mate:
    """One read file: download, md5 and unpacking at the same time. A dropped connection is continued at the same byte."""

    def __init__(self, url, size, md5):
        self.url, self.size, self.md5 = url, size, md5
        self.at, self.new_connections, self.waited, self.blocked = 0, 0, 0.0, 0.0
        self.sum, self.error = hashlib.md5(), None
        self.unpack = subprocess.Popen(["gzip", "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       bufsize=1 << 20)
        self.thread = threading.Thread(target=self.pump, daemon=True)
        self.thread.start()

    def request(self):
        ask = urllib.request.Request(self.url, headers={"User-Agent": "python-urllib"} | ({"Range": f"bytes={self.at}-"} if self.at else {}))
        reply = urllib.request.urlopen(ask, timeout=60)
        right = (206, f"bytes {self.at}-{self.size - 1}/{self.size}") if self.at else (200, None)
        if (reply.status, reply.headers.get("Content-Range")) != right or reply.headers.get("Content-Length") != str(self.size - self.at):
            reply.close()
            raise NoResult("the archive's answer does not fit the recorded file")
        return reply

    def take(self, reply):
        while self.at < self.size:
            start = time.monotonic()
            data = reply.read(1 << 20)
            self.waited += time.monotonic() - start
            if not data:
                raise ConnectionError("connection closed early")
            self.sum.update(data)
            self.at += len(data)
            start = time.monotonic()
            try:
                self.unpack.stdin.write(data)
            except (OSError, ValueError) as error:
                raise NoResult("unpacking ended early") from error
            self.blocked += time.monotonic() - start

    def pump(self):
        try:
            while self.at < self.size:
                try:
                    with self.request() as reply:
                        self.take(reply)
                except (OSError, http.client.HTTPException) as error:  # network only; NoResult passes through
                    if self.new_connections == RETRIES:
                        raise NoResult(f"download stopped: {type(error).__name__}") from error
                    self.new_connections += 1
                    time.sleep(PAUSE * self.new_connections)
        except Exception as error:  # kept for the main thread
            self.error = error if isinstance(error, NoResult) else NoResult(f"download stopped: {type(error).__name__}")
        finally:
            with contextlib.suppress(OSError):
                self.unpack.stdin.close()

    def stop(self):
        self.unpack.kill()  # does nothing if it has ended
        self.unpack.wait()
        self.thread.join(90)
        self.unpack.stdout.close()

    def check(self):
        """After the last read was taken: the whole file came, and it is the archive's file."""
        self.thread.join(90)
        if self.error:
            raise self.error
        if self.thread.is_alive() or self.unpack.stdout.read(1) or self.unpack.wait(90):
            raise NoResult("unpacking did not end cleanly")
        if self.at != self.size or self.sum.hexdigest() != self.md5:
            raise NoResult("read file differs from the archive's md5 or size")

    def report(self):
        return {"bytes": self.at, "new_connections": self.new_connections, "seconds_waiting_for_network": round(self.waited, 1),
                "seconds_waiting_for_the_counter": round(self.blocked, 1)}


# ---------------------------------------------------------------- what it costs

def memory_used():
    with contextlib.suppress(OSError):
        fields = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
        if "MemAvailable" in fields:
            return 1024 * (int(fields["MemTotal"].split()[0]) - int(fields["MemAvailable"].split()[0]))
    return None  # not Linux


class Meter:
    """Seconds, peak memory of the whole machine and peak extra disk, per stage."""

    def __init__(self, folder):
        self.folder, self.lock, self.stages, self.name, self.start = folder, threading.Lock(), {}, None, 0.0
        self.free, self.memory = shutil.disk_usage(folder).free, memory_used()
        self.ended = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def sample(self):
        with self.lock:
            if self.name:
                now = self.stages[self.name]
                now["disk_bytes"] = max(now["disk_bytes"], self.free - shutil.disk_usage(self.folder).free)
                if self.memory is not None:
                    now["memory_bytes"] = max(now["memory_bytes"] or 0, memory_used())

    def loop(self):
        while not self.ended.wait(0.5):
            self.sample()

    def stage(self, name):
        """Ends the running stage and starts the next; None: only ends it."""
        self.sample()
        with self.lock:
            now = time.monotonic()
            if self.name:
                self.stages[self.name]["seconds"] = round(now - self.start, 1)
            self.name, self.start = name, now
            if name:
                self.stages[name] = {"seconds": None, "disk_bytes": 0, "memory_bytes": None}
        self.sample()

    def close(self):
        self.stage(None)
        self.ended.set()
        self.thread.join()

    def report(self):
        return {"memory_bytes_before": self.memory, "disk_bytes_free_before": self.free, "stages": self.stages}


@contextlib.contextmanager
def timed_tools(meter, out, sizes):
    """Marks the stages of the frozen counting step and notes the size of its two large files. The commands stay as they are."""
    real = base.run_tool

    def run_tool(command, tmp, log):
        meter.stage(command[1])
        try:
            return real(command, tmp, log)
        finally:
            for name in ("output.bus", "sorted.bus"):
                if (out / name).exists():
                    sizes[name] = (out / name).stat().st_size
            meter.stage(f"after {command[1]}")
    with mock.patch.object(base, "run_tool", run_tool):
        yield


def projection(result):
    """The largest library, from this one; advice only. Straight-line in read pairs; disk also for a sort that no longer fits in memory."""
    by = LARGEST["read_pairs"] / result["log"]["read_pairs"]
    stages, before = result["cost"]["stages"], result["cost"]["memory_bytes_before"]
    work = {k: v for k, v in stages.items() if k != "setup"}
    seconds = stages["setup"]["seconds"] + by * sum(v["seconds"] for v in work.values())
    grown = {k: by * max(0, v["memory_bytes"] - before) for k, v in work.items()}
    if "sort" in grown:
        grown["sort"] = min(grown["sort"], SORT_CAP)
    size = result["file_bytes"]
    disk = max(stages["setup"]["disk_bytes"], by * max(v["disk_bytes"] for v in work.values()), by * (2 * size["output.bus"] + size["sorted.bus"]))
    out = {"library": LARGEST["library"], "times_the_read_pairs": round(by, 2), "hours": round(seconds / 3600, 2),
           "disk_bytes": round(disk + result["index_bytes"]),
           "memory_bytes": round(max(stages["setup"]["memory_bytes"], before + max(grown.values())))}
    return out | {"fits": {k: out[k] <= MARGIN * LIMITS[k] for k in LIMITS}, "limits": LIMITS, "margin": MARGIN,
                  "note": "advice only: split when in doubt. Disk assumes sort parts as large as the sort input; sort memory assumes the "
                          "program's default limit, not enforced; all else grows in a straight line"}


# ---------------------------------------------------------------- one library

def matrix_hash(genes, m):
    """Same reads, same lists, same index: same hash. Rows are in the order of the sorted barcodes."""
    m = m.copy()
    m.sort_indices()
    h = hashlib.sha256("\n".join(genes).encode())
    for x in (m.indptr, m.indices, m.data):
        h.update(x.astype("<i8").tobytes())
    return h.hexdigest()


def judged(real):
    """The checks inside the frozen matrix step are registered checks: a broken one is a decided fail."""
    def library_matrix(*args):
        try:
            return real(*args)
        except RuntimeError as error:
            raise CheckFailed(f"count matrix breaks a registered check: {reason(error)}") from error
    return library_matrix


def one_library(counter, mates, pairs, allowed, layout, wanted, meter, folder, result):
    """Counts one library from its two addresses and applies the registered checks. Returns the matrix (never saved).

    A check counts as decided only after both files and the number of read pairs are shown to be right."""
    out, log, sizes, streams, broken = folder / "counted", {}, {}, [], None
    result.update(file_bytes=sizes)
    meter.stage("stream")
    try:
        for m in mates:
            streams.append(Mate(*m))
        try:
            with timed_tools(meter, out, sizes), mock.patch.object(count, "library_matrix", judged(count.library_matrix)):
                names, genes, matrix = count.count_library(counter, LIBRARY, [tuple(s.unpack.stdout for s in streams)], allowed, layout, out, log)
        except CheckFailed as error:
            broken = error
        except Exception as error:  # a broken download shows up here as broken reads: name the first cause
            for s in streams:
                if s.error:
                    raise s.error from error
            raise NoResult(f"counting stopped: {reason(error, meter.name)}") from error
        for s in streams:
            s.check()
    finally:
        for s in streams:
            s.stop()
        result["reads"] = [s.report() for s in streams]
        result["log"] = {k: v["exit_code"] if isinstance(v, dict) else v for k, v in log.items()}  # no text of the programs
    if log["read_pairs"] != pairs:
        raise NoResult("number of read pairs differs from the archive's")
    if broken:
        raise broken
    if len(names) != len(allowed) or not wanted <= set(genes):
        raise CheckFailed("cells or genes missing from the matrix")
    on_list = matrix[:, [i for i, g in enumerate(genes) if g in wanted]]
    result["counts"] = {
        "cells": len(names), "genes": len(genes), "genes_of_list_D": on_list.shape[1], "molecules": int(matrix.sum()),
        "molecules_on_list_D": int(on_list.sum()), "share_of_cells_with_a_molecule": float((matrix.sum(axis=1) > 0).mean()),
        "share_of_cells_with_a_molecule_on_list_D": float((on_list.sum(axis=1) > 0).mean()), "sha256": matrix_hash(genes, matrix)}
    result["share_needed"] = SHARE
    if result["counts"]["share_of_cells_with_a_molecule"] < SHARE:
        raise CheckFailed("too few deposited cells have a molecule: by the registered rule Stage B stops")
    return names, genes, matrix


# ---------------------------------------------------------------- made-up library, sent by a small server on this machine

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        data = self.server.files[self.path[1:]]
        asked = self.headers.get("Range")
        at = int(asked.removeprefix("bytes=").removesuffix("-")) if asked and not self.server.blunt else 0
        with self.server.lock:
            cut = self.server.drops > 0
            self.server.drops -= cut
        self.send_response(206 if at else 200)
        if at:
            self.send_header("Content-Range", f"bytes {at}-{len(data) - 1}/{len(data)}")
        self.send_header("Content-Length", str(len(data) - at))
        self.end_headers()
        with contextlib.suppress(OSError):
            self.wfile.write(data[at:at + (len(data) - at) // 2] if cut else data[at:])


class Server(http.server.ThreadingHTTPServer):
    """files: {name: bytes}. drops: how many answers to cut half-way. blunt: ignores the asked range."""

    def __init__(self, files, drops=0, blunt=False):
        super().__init__(("127.0.0.1", 0), Handler)
        self.files, self.drops, self.blunt, self.lock = files, drops, blunt, threading.Lock()
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()

    def mates(self):
        return [(f"http://127.0.0.1:{self.server_port}/{k}", len(v), hashlib.md5(v).hexdigest()) for k, v in self.files.items()]


def made_up(files, folder):
    """(gz files, read pairs, the lists, the right counts) from the reads of the synthetic test."""
    blocks, lists, *_ = count.plan(files)
    one = [blocks["A"][0] + blocks["A"][1]]
    paths = count.write_blocks(one, folder, "A")[0]
    right = {k: count.truth(one, v, count.UMI_END[LAYOUT], LIBRARY) for k, v in lists.items()}
    return {p.name + ".gz": gzip.compress(p.read_bytes(), mtime=0) for p in paths}, len(one[0]), lists, right


def made_up_run(counter, files, folder, change=None, name="small", **server):
    """One made-up library through the whole path. change: (mates, pairs, wanted) -> the same, spoiled."""
    folder.mkdir()
    sent, pairs, lists, right = made_up(files, folder)
    wanted = {line.split()[1] for line in files[3].read_text().splitlines()}
    result, meter = {}, Meter(folder)
    with Server(sent, **server) as web:
        given = web.mates(), pairs, wanted
        mates, pairs, wanted = change(*given) if change else given
        try:
            got = one_library(counter, mates, pairs, {b.encode() for b in lists[name]}, LAYOUT, wanted, meter, folder, result)
            result["equals_the_planted_truth"] = count.as_counts(got) == right[name]
        except RuntimeError as error:
            result["error"] = f"{type(error).__name__}: {reason(error)}"
        finally:
            meter.close()
            result["cost"] = meter.report()
            web.shutdown()
    return result


# ---------------------------------------------------------------- the run

def cell_list(folder, result):
    """The library's own cells, read again by the frozen cell check with a lower transfer limit. Stays in the temporary folder."""
    if base.digest(HERE / "lead1216_stageb_cells.py") != CELLS_SHA:
        raise NoResult("cell check changed")
    code = f"import sys, lead1216_stageb_cells as c; c.CAP = {CELL_BYTES}; c.run(sys.argv[1])"
    run = subprocess.run([sys.executable, "-E", "-s", "-X", "utf8", "-c", code, folder / "cells"], cwd=HERE, capture_output=True, timeout=900)
    if run.returncode or not (folder / "cells/run.json").exists():
        raise NoResult("the cell list could not be read")
    seen = json.loads((folder / "cells/run.json").read_text())
    result["cell_check"] = {k: seen[k] for k in ("verdict", "bytes_transferred", "requests")}
    if seen["status"] != "complete" or seen["verdict"] != "pass" or seen["bytes_transferred"] > CELL_BYTES:
        raise NoResult("the repeated cell check did not pass")
    names = (folder / "cells/whitelists" / f"{LIBRARY}.txt").read_text().split()
    if len(set(names)) != CELLS or hashlib.sha256("\n".join(names).encode()).hexdigest() != LIST_SHA:
        raise NoResult("the cell list differs from the recorded one")
    return {b.encode() for b in names}


def tools_and_table(folder, result):
    """Programs and the transcript table, made again from the public files; the genome is deleted before counting."""
    result["downloads"] = base.fetch(folder)
    result["binaries"] = base.extract_binaries(folder / "kb.tar.gz", folder)
    base.write_transcripts(folder / "annotation.gtf.gz", folder / "genome.fna.gz", folder / "t.fa", folder / "t2g.txt")
    if base.digest(folder / "t.fa") != FASTA_SHA or base.digest(folder / "t2g.txt") != TABLE_SHA:
        raise NoResult("transcripts or table differ from the recorded ones")
    for name in ("annotation.gtf.gz", "genome.fna.gz", "kb.tar.gz", "t.fa"):
        (folder / name).unlink()
    return folder / "t2g.txt"


def rehearse(folder):
    """The made-up library through the real programs, before a real read is asked for."""
    (folder / "small").mkdir()
    files = count.old.small_case(folder / "small")
    base.run_tool([folder / "kallisto", "index", "-k", str(base.K), "-t", "1", "-T", folder / "small/kt", "-d", files[1],
                   "-i", folder / "small/s.idx", files[2]], folder, {})
    got = made_up_run(count.with_kallisto(folder, folder / "small/s.idx", files[3]), files, folder / "small/run", drops=1)
    if not got.get("equals_the_planted_truth") or not {"stream", "sort", "count"} <= set(got["cost"]["stages"]):
        raise NoResult(f"rehearsal on made-up reads failed: {got.get('error')}")
    return True


def public(result, allowed):
    """The text of the result file. It must hold no cell barcode."""
    text = json.dumps(result, indent=1) + "\n"
    if any(b.decode() in text for b in allowed) or re.search(r"[ACGT]{16}", text):
        safe = {"verdict": result.get("verdict"), "error": "result text held a barcode-like word and was dropped"}
        text = json.dumps(safe, indent=1) + "\n"
    return text


def run(index, out_path):
    if os.environ.get("GITHUB_JOB") != JOB or not sys.platform.startswith("linux"):
        sys.exit("runs only in its own GitHub job")
    if out_path.exists():
        sys.exit("result exists: the library is counted once")
    result = {"script_sha256": base.digest(__file__), "library": LIBRARY, "layout": count.LAYOUTS[LAYOUT], "python": sys.version.split()[0],
              "run": os.environ.get("GITHUB_RUN_ID"), "cores": os.cpu_count(), "verdict": "no result"}
    allowed, meter = set(), None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            meter = Meter(tmp)
            meter.stage("setup")
            try:
                for path, right in ((count.__file__, COUNT_SHA), (count.old.__file__, count.TEST_SHA), (base.__file__, count.old.BASE_SHA),
                                    (index, INDEX_SHA), (GENES, GENES_SHA)):
                    if base.digest(path) != right:
                        raise NoResult(f"{Path(path).name} is not the frozen one")
                result["index_bytes"] = Path(index).stat().st_size
                table = tools_and_table(tmp, result)
                result["rehearsal_passed"] = rehearse(tmp)
                allowed = cell_list(tmp, result)
                one_library(count.with_kallisto(tmp, index, table), MATES, PAIRS, allowed, LAYOUT, set(GENES.read_text().split()), meter, tmp,
                            result)
                result["verdict"] = "pass"
            except CheckFailed as error:
                result.update(verdict="fail", error=str(error))
            finally:
                meter.close()
                result["cost"] = meter.report()
        if result["verdict"] != "no result":
            result["largest_library"] = projection(result)
    except (Exception, SystemExit) as error:  # the reason must reach the result file; a decided verdict stays
        result["error"] = reason(error, meter.name if meter else "")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = public(result, allowed)
    with open(out_path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)
    return result["verdict"] == "pass"


# ---------------------------------------------------------------- self-test (stand-in counter, any system)

def selftest():
    assert base.digest(count.__file__) == COUNT_SHA and base.digest(HERE / "lead1216_stageb_cells.py") == CELLS_SHA
    assert base.digest(GENES) == GENES_SHA and len(set(GENES.read_text().split())) == 34_594
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(globals(), PAUSE=0):
        tmp = Path(tmp)
        files = count.old.small_case(tmp)
        numbers = iter(range(99))

        def go(change=None, **more):
            return made_up_run(count.stand_in(files), files, tmp / f"r{next(numbers)}", change, **more)

        good = go()
        assert good["equals_the_planted_truth"] and good["counts"]["share_of_cells_with_a_molecule"] == 0.95, good
        assert good["cost"]["stages"]["stream"]["seconds"] is not None
        again = go(drops=3)  # connection cut three times: continued, same counts
        assert again["counts"] == good["counts"] and sum(x["new_connections"] for x in again["reads"]) == 3, again
        for expect, change, more in (
                ("NoResult: download stopped", None, {"drops": 99}),
                ("NoResult: the archive's answer", None, {"drops": 1, "blunt": True}),
                ("NoResult: read file differs", lambda m, p, w: ([(*m[0][:2], "0" * 32), m[1]], p, w), {}),
                ("NoResult: the archive's answer", lambda m, p, w: ([m[0], (m[1][0], m[1][1] + 1, m[1][2])], p, w), {}),
                ("NoResult: number of read pairs", lambda m, p, w: (m, p + 1, w), {}),
                ("CheckFailed: cells or genes", lambda m, p, w: (m, p, w | {"0"}), {}),
                ("CheckFailed: too few", None, {"name": "large"})):
            bad = go(change, **more)
            assert bad.get("error", "").startswith(expect), (expect, bad.get("error"))
        with mock.patch.dict(count.UMI_END, v3=60):
            assert go()["error"] == "NoResult: counting stopped: RuntimeError in stage stream: read 1 is shorter than the layout"

        def spoiled(text, kind=RuntimeError):
            return mock.patch.object(count, "library_matrix", mock.Mock(side_effect=kind(text)))
        with spoiled("count that is not a positive whole number"):  # final, but only for the right files
            assert go()["error"] == "CheckFailed: count matrix breaks a registered check: RuntimeError: count that is not a positive whole number"
            assert go(lambda m, p, w: ([(*m[0][:2], "0" * 32), m[1]], p, w))["error"].startswith("NoResult: read file differs")
            assert go(lambda m, p, w: (m, p + 1, w))["error"].startswith("NoResult: number of read pairs")
        with spoiled("cell ACGT gene 5", ValueError):  # words of other programs do not get out
            assert go()["error"] == "NoResult: counting stopped: ValueError in stage stream"

        out, sizes, meter = tmp / "tool", {}, Meter(tmp)  # the marks around the programs
        out.mkdir()
        meter.stage("stream")
        with timed_tools(meter, out, sizes), mock.patch.object(subprocess, "run", return_value=mock.Mock(returncode=0, stderr="")):
            for step, name in (("sort", "output.bus"), ("count", "sorted.bus")):
                (out / name).write_bytes(b"x" * 64)
                base.run_tool(["bustools", step], tmp, {})
        meter.close()
        assert sizes == {"output.bus": 64, "sorted.bus": 64} and list(meter.stages) == ["stream", "sort", "after sort", "count", "after count"]

    cost = {"seconds": 100, "disk_bytes": 10**9, "memory_bytes": 3 * 10**9}
    made = {"index_bytes": 10**8, "log": {"read_pairs": LARGEST["read_pairs"] / 10}, "file_bytes": {"output.bus": 8 * 10**8, "sorted.bus": 4 * 10**8},
            "cost": {"memory_bytes_before": 2 * 10**9, "stages": {k: dict(cost) for k in ("setup", "stream", "sort", "count")}}}
    p = projection(made)
    assert (p["hours"], p["disk_bytes"], p["memory_bytes"]) == (0.86, 201 * 10**8, 12 * 10**9), p
    assert p["fits"] == {"hours": True, "disk_bytes": False, "memory_bytes": True}
    word = b"ACGTACGTACGTACGA"
    assert "dropped" in public({"error": f"cell {word.decode()}"}, {word}) and "dropped" in public({"x": "T" * 16}, set())
    assert json.loads(public({"library": LIBRARY}, {word})) == {"library": LIBRARY}
    with mock.patch.dict(os.environ, GITHUB_JOB="run"):
        try:
            run(Path("none"), Path("none.json"))
        except SystemExit as error:
            assert "own GitHub job" in str(error)
        else:
            raise AssertionError("ran outside its job")
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif len(sys.argv) == 4 and sys.argv[1] == "run":
        sys.exit(not run(Path(sys.argv[2]).resolve(), Path(sys.argv[3])))
    else:
        sys.exit(__doc__)
