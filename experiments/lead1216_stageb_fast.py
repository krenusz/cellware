"""LEAD-1216-B7 (draft Amendment 9): the Stage B speed test again with a faster setting, which must give the very same count matrix.

Runs lead1216_stageb_bench.py (pinned by hash) and replaces two things only: read files come as parallel byte ranges, put back in order,
and the mapping command gets 4 threads in place of 1. Passes only if the matrix hash equals the one of LEAD-1216-B6.
Usage: lead1216_stageb_fast.py selftest | lead1216_stageb_fast.py run INDEX OUT.json   (run: only in its own GitHub job, once)
"""
import concurrent.futures
import contextlib
import copy
import http.client
import importlib.util
import io
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH_SHA = "49b2f6a6643782e8b33403d33cb1626f14663bda1eec2ef2ba5d1fb1e2ad5e25"
MATRIX_SHA = "a493db657e0cba391a214443eff64ca0b81d7d81963d48cecb2d0af2a09c545f"  # LEAD-1216-B6, one thread, one connection per file
JOB = "lead1216_stageb_fast"
THREADS = 4
CONNECTIONS = {"1": 4, "2": 8}  # per read file, at most
PART = 16 * 2**20  # most bytes per range; a small file is cut into 9 or more parts, so that the made-up reads test the order too
REPEAT = 2000  # the made-up reads sent this many times, so that several threads have work

spec = importlib.util.spec_from_file_location("lead1216_stageb_bench", HERE / "lead1216_stageb_bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
count, base, NoResult, CheckFailed = bench.count, bench.base, bench.NoResult, bench.CheckFailed
real_rehearse, real_one_library, real_projection, real_public = bench.rehearse, bench.one_library, bench.projection, bench.public
real_with_kallisto, real_kept = count.with_kallisto, count.kept


# ---------------------------------------------------------------- reads as parallel byte ranges

class Mate(bench.Mate):
    """One read file. Parts are fetched side by side and used strictly in order; at most `connections` parts are held in memory."""

    def __init__(self, url, size, md5):
        self.connections = CONNECTIONS[url.removesuffix(".fastq.gz")[-1]]
        self.part_size = max(1, min(PART, size // 9))
        self.ending, self.lock = threading.Event(), threading.Lock()
        super().__init__(url, size, md5)

    def fill(self, data, start, end):
        """One request for what is still missing of bytes start to end (end not included)."""
        if self.ending.is_set():
            raise NoResult("download ended by the program")
        at = start + len(data)
        ask = urllib.request.Request(self.url, headers={"User-Agent": "python-urllib", "Range": f"bytes={at}-{end - 1}"})
        with urllib.request.urlopen(ask, timeout=60) as reply:
            if (reply.status, reply.headers.get("Content-Range"), reply.headers.get("Content-Length")) != (
                    206, f"bytes {at}-{end - 1}/{self.size}", str(end - at)):
                raise NoResult("the archive's answer does not fit the recorded file")
            while len(data) < end - start:
                if self.ending.is_set():
                    raise NoResult("download ended by the program")
                new = reply.read(min(1 << 20, end - start - len(data)))
                if not new:
                    raise ConnectionError("connection closed early")
                data += new

    def part(self, start, end):
        data, again = bytearray(), 0
        while len(data) < end - start:
            try:
                self.fill(data, start, end)
            except (OSError, http.client.HTTPException) as error:  # network only; NoResult passes through
                refused = isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code not in (408, 429)
                if again == bench.RETRIES or refused:
                    raise NoResult(f"download stopped: {type(error).__name__}") from error
                again += 1
                with self.lock:
                    self.new_connections += 1
                self.ending.wait(bench.PAUSE * again)
        return data

    def pump(self):
        starts, waiting = iter(range(0, self.size, self.part_size)), deque()
        pool = concurrent.futures.ThreadPoolExecutor(self.connections)

        def ask():
            if (start := next(starts, None)) is not None:
                waiting.append(pool.submit(self.part, start, min(start + self.part_size, self.size)))
        try:
            for _ in range(self.connections):
                ask()
            while waiting:
                begin = time.monotonic()
                data = waiting.popleft().result()
                self.waited += time.monotonic() - begin
                self.sum.update(data)
                self.at += len(data)
                begin = time.monotonic()
                try:
                    self.unpack.stdin.write(data)
                except (OSError, ValueError) as error:
                    raise NoResult("unpacking ended early") from error
                self.blocked += time.monotonic() - begin
                del data  # before the next part is asked for
                ask()
        except Exception as error:  # kept for the main thread
            self.error = error if isinstance(error, NoResult) else NoResult(f"download stopped: {type(error).__name__}")
        finally:
            self.ending.set()
            with contextlib.suppress(OSError):
                self.unpack.stdin.close()
            pool.shutdown(cancel_futures=True)

    def stop(self):
        self.ending.set()
        super().stop()


# ---------------------------------------------------------------- mapping with more threads

def with_kallisto(tools, index, table):
    """The frozen counter; only the number after -t of its one 'kallisto bus' command is replaced."""
    frozen = real_with_kallisto(tools, index, table)

    def popen(command, **more):
        if command[1] != "bus" or command.count("-t") != 1 or command[(i := command.index("-t")) + 1] != "1":
            raise NoResult("the mapping command is not the frozen one")
        return subprocess.Popen([*command[:i + 1], str(THREADS), *command[i + 2:]], **more)

    def counter(*args):
        with mock.patch.object(count, "subprocess", types.SimpleNamespace(Popen=popen, DEVNULL=subprocess.DEVNULL)):
            return frozen(*args)
    return counter


# ---------------------------------------------------------------- checks before and after the real library

def bulk(counter, files, folder):
    """The made-up reads of one block, sent many times: the molecules stay the same, but several threads get work."""
    blocks, lists, *_ = count.plan(files)
    one = [blocks["A"][0]]
    first, second = (p.read_bytes() for p in count.write_blocks(one, folder, "A")[0])
    for layout, end in count.UMI_END.items():
        log = {}
        got = count.count_library(counter, "A", ((io.BytesIO(first), io.BytesIO(second)) for _ in range(REPEAT)),
                                  {b.encode() for b in lists["small"]}, layout, folder / f"bulk_{layout}", log)
        if log["read_pairs"] != REPEAT * len(one[0]):
            raise NoResult("not all repeated made-up reads were read")
        if count.as_counts(got) != count.truth(one, lists["small"], end, "A"):
            raise CheckFailed(f"repeated made-up reads give wrong counts in layout {layout}")
    return log["read_pairs"]


def rehearse(folder, extra):
    """The rehearsal of the speed test, then the registered two-whitelist test and the repeated reads, all with the real programs.
    Counts that differ from the planted truth are a final fail; anything else that goes wrong is no result."""
    seen, real_made_up_run = {}, bench.made_up_run

    def noted(*args, **more):
        seen.update(real_made_up_run(*args, **more))
        return seen
    try:
        with mock.patch.object(bench, "made_up_run", noted):
            done = real_rehearse(folder)
    except NoResult as error:
        if seen.get("equals_the_planted_truth") is False or seen.get("error", "").startswith("CheckFailed"):
            raise CheckFailed(str(error)) from error
        raise
    both = folder / "both"
    both.mkdir()
    files, result = count.old.small_case(both), {}
    if base.digest(files[2]) != base.digest(folder / "small" / files[2].name):
        raise NoResult("made-up transcripts are not the ones of the small index")
    counter = count.with_kallisto(folder, folder / "small/s.idx", files[3])
    extra["two_whitelist_test_passed"] = count.synthetic(counter, files, both, result)
    if not extra["two_whitelist_test_passed"]:
        raise CheckFailed("the two-whitelist test failed on made-up reads")
    (folder / "bulk").mkdir()
    extra["repeated_read_pairs"] = bulk(counter, files, folder / "bulk")
    return done


@contextlib.contextmanager
def memory_trace(points, pause=2):
    """Notes (read pairs read, memory of the machine) while the reads are streamed."""
    seen, ended = [], threading.Event()

    def kept(blocks, allowed, end, counter):
        seen.append(counter)
        yield from real_kept(blocks, allowed, end, counter)
        seen.clear()

    def loop():
        while not ended.wait(pause):
            with contextlib.suppress(IndexError):
                if (pairs := seen[0]["read_pairs"]) and (memory := bench.memory_used()) is not None:
                    points.append((pairs, memory))
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    try:
        with mock.patch.object(count, "kept", kept):
            yield
    finally:
        ended.set()
        thread.join()


def one_library(counter, mates, pairs, allowed, layout, wanted, meter, folder, result, extra):
    """The frozen step with its checks; for the real library also: the very same matrix as in LEAD-1216-B6."""
    points = []
    with memory_trace(points):
        got = real_one_library(counter, mates, pairs, allowed, layout, wanted, meter, folder, result)
    if tuple(mates) == bench.MATES:
        extra["memory_points"] = points
        extra["same_matrix_as_before"] = result["counts"]["sha256"] == MATRIX_SHA
        if not extra["same_matrix_as_before"]:
            raise CheckFailed("the matrix differs from the one of the frozen setting: the fast setting is not used")
    return got


def projection(result, extra):
    """The estimate of the speed test, but while streaming only the measured growth of memory is multiplied, not what is there at the start."""
    points = extra.pop("memory_points", [])
    if not result.get("log", {}).get("read_pairs") or not points and "same_matrix_as_before" not in extra:
        return {"note": "no estimate: the real library was not counted", "full_count_may_be_proposed": False}
    result = copy.deepcopy(result)
    late = [p for p in points if p[0] >= 0.2 * result["log"]["read_pairs"]]
    if len(late) >= 5:
        x, y = np.array(late, float).T
        slope = max(0.0, float(np.polyfit(x - x[0], y, 1)[0]))
        before, stream = result["cost"]["memory_bytes_before"], result["cost"]["stages"]["stream"]
        end = max(*y, stream["memory_bytes"])
        by = bench.LARGEST["read_pairs"] / result["log"]["read_pairs"]
        whole = end + slope * (bench.LARGEST["read_pairs"] - result["log"]["read_pairs"])
        stream["memory_bytes"] = before + (whole - before) / by  # multiplied by `by` again in the frozen estimate
        extra["memory_while_streaming"] = {"points": len(late), "highest": int(end), "bytes_per_million_pairs": round(slope * 1e6)}
    out = real_projection(result)
    with mock.patch.object(bench, "round", lambda x, *digits: x, create=True):  # the limits are compared before rounding
        fits = all(real_projection(result)["fits"].values())
    return out | {"memory_growth_measured": len(late) >= 5,
                  "full_count_may_be_proposed": bool(fits and len(late) >= 5 and extra.get("same_matrix_as_before"))}


def patched(extra):
    return mock.patch.multiple(
        bench, JOB=JOB, Mate=Mate, Handler=Handler, rehearse=lambda folder: rehearse(folder, extra),
        one_library=lambda *args: one_library(*args, extra), projection=lambda result: projection(result, extra),
        public=lambda result, allowed: real_public(result | {"fast_setting": extra}, allowed))


def run(index, out_path):
    extra = {"script_sha256": base.digest(__file__), "threads": THREADS, "connections": CONNECTIONS, "part_bytes": PART}
    if base.digest(bench.__file__) != BENCH_SHA:
        sys.exit("the speed test script changed")
    with patched(extra), mock.patch.object(count, "with_kallisto", with_kallisto):
        return bench.run(index, out_path)


# ---------------------------------------------------------------- made-up server that knows closed ranges

class Handler(bench.Handler):
    def do_GET(self):
        web, data = self.server, self.server.files.get(self.path[1:])
        with web.lock:
            web.asked = getattr(web, "asked", 0) + 1
            web.now = getattr(web, "now", 0) + 1
            web.most = max(getattr(web, "most", 0), web.now)
            cut = web.drops > 0
            web.drops -= cut
        try:
            if data is None:
                return self.send_error(404)
            start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            part = data if web.blunt else data[start:end + 1]
            time.sleep(getattr(web, "slow", 0) * (start // 1000 % 3))  # parts finish out of order
            self.send_response(200 if web.blunt else 206)
            if not web.blunt:
                self.send_header("Content-Range", f"bytes {start}-{start + len(part) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            with contextlib.suppress(OSError):
                self.wfile.write(part[:len(part) // 2] if cut else part)
        finally:
            with web.lock:
                web.now -= 1


def fetch_one(web, name, size, md5):
    """(unpacked bytes or the error text, the reader)"""
    m = Mate(f"http://127.0.0.1:{web.server_port}/{name}", size, md5)
    try:
        data = m.unpack.stdout.read()
        m.check()
        return data, m
    except NoResult as error:
        return str(error), m
    finally:
        m.stop()


def whole_run(first_part):
    """The run itself on made-up reads: right hash passes, other hash fails, broken file gives no result."""
    import json
    import os
    with tempfile.TemporaryDirectory() as tmp, patched({}):
        tmp = Path(tmp)
        files = count.old.small_case(tmp)
        (tmp / "sent").mkdir()
        sent, pairs, lists, _ = bench.made_up(files, tmp / "sent")
        genes = tmp / "genes.txt"
        genes.write_text("\n".join({x.split()[1] for x in files[3].read_text().splitlines()}))
        system = types.SimpleNamespace(platform="linux", version="3 made-up", exit=sys.exit)
        with bench.Server(sent) as web, mock.patch.dict(os.environ, GITHUB_JOB=JOB), mock.patch.multiple(
                bench, sys=system, tools_and_table=lambda *a: files[3], cell_list=lambda *a: {b.encode() for b in lists["small"]},
                GENES=genes, GENES_SHA=base.digest(genes), INDEX_SHA=base.digest(files[2]), PAIRS=pairs), mock.patch.dict(
                globals(), REPEAT=3, real_rehearse=first_part, with_kallisto=lambda *a: count.stand_in(files),
                real_projection=lambda result: {"fits": {"hours": True}}), contextlib.redirect_stdout(io.StringIO()):
            mates = tuple(web.mates())

            def go(name, sha, mates):
                with mock.patch.dict(globals(), MATRIX_SHA=sha), mock.patch.object(bench, "MATES", mates):
                    ok = run(files[2], tmp / name)
                got = json.loads((tmp / name).read_text())
                assert ok == (got["verdict"] == "pass")
                return got
            first = go("a.json", "0", mates)
            assert (first["verdict"], first["fast_setting"]["same_matrix_as_before"]) == ("fail", False) and "matrix differs" in first["error"], first
            second = go("b.json", first["counts"]["sha256"], mates)
            assert second["verdict"] == "pass" and "error" not in second and second["fast_setting"]["same_matrix_as_before"], second
            assert second["fast_setting"]["two_whitelist_test_passed"] and second["fast_setting"]["threads"] == 4
            third = go("c.json", "0", ((*mates[0][:2], "0" * 32), mates[1]))
            assert third["verdict"] == "no result" and "read file differs" in third["error"], third
            web.shutdown()


def selftest():
    import gzip
    import hashlib
    import random
    assert base.digest(bench.__file__) == BENCH_SHA
    with patched({}), mock.patch.multiple(bench, JOB="lead1216_stageb_bench", projection=real_projection, public=real_public):
        bench.selftest()  # every case of the speed test (cut connections, wrong files, spoiled counts), now with the parallel reader

    text = random.Random(1).randbytes(60_000)
    data = gzip.compress(text, mtime=0)
    md5 = hashlib.md5(data).hexdigest()
    with mock.patch.object(bench, "Handler", Handler), mock.patch.object(bench, "PAUSE", 0), \
            bench.Server({"x_1.fastq.gz": data, "x_2.fastq.gz": data}, drops=4) as web:
        web.slow = 0.02
        for name, limit in (("x_1.fastq.gz", 4), ("x_2.fastq.gz", 8)):
            web.most = 0
            with mock.patch.dict(globals(), PART=1000):  # 61 parts
                got, m = fetch_one(web, name, len(data), md5)
            assert got == text and 2 <= web.most <= limit and m.at == len(data), (web.most, limit)
        assert web.drops == 0
        web.asked = 0
        got, m = fetch_one(web, "gone_1.fastq.gz", len(data), md5)  # a refusal is not repeated
        assert got == "download stopped: HTTPError" and web.asked <= 4 and m.new_connections == 0, (got, web.asked)
        web.shutdown()

    seen = []
    with mock.patch.object(subprocess, "Popen", lambda command, **more: seen.append((command, more))):
        def frozen(command):
            return mock.patch.dict(globals(), real_with_kallisto=lambda *a: lambda *b: count.subprocess.Popen(command, stdout=1))
        with frozen(["k", "bus", "-i", "x", "-t", "1", "r1", "r2"]):
            with_kallisto(0, 0, 0)()
        assert seen == [(["k", "bus", "-i", "x", "-t", "4", "r1", "r2"], {"stdout": 1})] and count.subprocess is subprocess
        for wrong in (["k", "bus", "-t", "2"], ["k", "index", "-t", "1"], ["k", "bus", "-t", "1", "-t", "1"]):
            try:
                with frozen(wrong):
                    with_kallisto(0, 0, 0)()
            except NoResult:
                continue
            raise AssertionError("changed command accepted")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = count.old.small_case(tmp)
        with mock.patch.dict(globals(), REPEAT=3):
            assert bulk(count.stand_in(files), files, tmp) % 3 == 0
            (tmp / "bad").mkdir()
            try:
                bulk(count.stand_in(files, "layout"), files, tmp / "bad")
            except CheckFailed as error:
                assert "layout v2" in str(error)
            else:
                raise AssertionError("wrong counts accepted")

    def first_part(folder):  # the frozen rehearsal without its programs
        (folder / "small").mkdir()
        return bool(count.old.small_case(folder / "small"))
    with tempfile.TemporaryDirectory() as tmp:
        made = count.old.small_case(Path(tmp))
        for spoil, right in ((None, True), ("layout", False)):
            extra, place = {}, Path(tmp) / f"r{right}"
            place.mkdir()
            with mock.patch.dict(globals(), REPEAT=3, real_rehearse=first_part), \
                    mock.patch.object(count, "with_kallisto", lambda *a, spoil=spoil: count.stand_in(made, spoil)):
                try:
                    assert rehearse(place, extra) and right
                except CheckFailed as error:
                    assert not right and "two-whitelist" in str(error), error
            assert extra["two_whitelist_test_passed"] == right and ("repeated_read_pairs" in extra) == right

    points = []
    with memory_trace(points, 0.01), mock.patch.object(bench, "memory_used", lambda: 7), mock.patch.dict(globals(), real_kept=lambda *a: iter("ab")):
        for _ in count.kept([], set(), 28, {"read_pairs": 5}):
            time.sleep(0.05)
    assert points and set(points) == {(5, 7)} and count.kept is real_kept

    def step(sha, mates):
        extra = {}

        def real(*args):
            args[-1]["counts"] = {"sha256": sha}
            return "matrix"
        with mock.patch.dict(globals(), real_one_library=real):
            try:
                return one_library(0, mates, 0, 0, 0, 0, 0, 0, {}, extra), extra.get("same_matrix_as_before")
            except CheckFailed:
                return "fail", extra["same_matrix_as_before"]
    assert step(MATRIX_SHA, bench.MATES) == ("matrix", True) and step("0", bench.MATES) == ("fail", False) and step("0", [1]) == ("matrix", None)

    total = bench.LARGEST["read_pairs"]
    stage = {"seconds": 100, "disk_bytes": 10**8, "memory_bytes": 2 * 10**9}
    made = {"index_bytes": 0, "log": {"read_pairs": total / 10}, "file_bytes": {"output.bus": 10**8, "sorted.bus": 10**8},
            "cost": {"memory_bytes_before": 2 * 10**9, "stages": {k: dict(stage) for k in ("setup", "stream", "sort", "count")}}}
    made["cost"]["stages"]["stream"]["memory_bytes"] = 4 * 10**9
    assert "not counted" in projection(made, {})["note"] and "not counted" in projection({}, {})["note"]
    old = projection(made, {"same_matrix_as_before": True})
    assert old["memory_bytes"] == 22 * 10**9 and not old["memory_growth_measured"]
    line = [(total / 10 * k / 20, 3 * 10**9 + 10**9 * k / 20) for k in range(1, 21)]  # 3 GB at the start, 1 GB more by the end: 13 GB at ten times
    new = projection(made, {"memory_points": line})
    assert abs(new["memory_bytes"] - 13 * 10**9) < 10**6 and new["memory_growth_measured"], new
    flat = projection(made, {"memory_points": [(x, 4 * 10**9) for x, _ in line]})
    assert abs(flat["memory_bytes"] - 4 * 10**9) < 10**6 and made["cost"]["stages"]["stream"]["memory_bytes"] == 4 * 10**9, flat
    assert new["full_count_may_be_proposed"] is False and new["fits"]["memory_bytes"] is False  # 13 GB is over 12.8
    done = {"same_matrix_as_before": True}
    good = [(x, 4 * 10**9) for x, _ in line]
    assert projection(made, done | {"memory_points": good})["full_count_may_be_proposed"]
    assert not projection(made, done | {"memory_points": good[-4:]})["full_count_may_be_proposed"]  # too few points
    assert not projection(made, {"same_matrix_as_before": False, "memory_points": good})["full_count_may_be_proposed"]
    slow = copy.deepcopy(made)
    slow["cost"]["stages"]["stream"]["seconds"] = (4.8 * 3600 + 5 - 100) / 10 - 200  # 5 s over the limit: 4.80 h when rounded
    late = projection(slow, done | {"memory_points": good})
    assert late["fits"]["hours"] and not late["full_count_may_be_proposed"], late

    for kind, seen, sort in ((CheckFailed, {"equals_the_planted_truth": False}, "None"), (CheckFailed, {"error": "CheckFailed: x"}, "x"),
                             (NoResult, {"error": "NoResult: x"}, "x"), (NoResult, {"equals_the_planted_truth": True}, "None")):
        def failing(folder, sort=sort):
            bench.made_up_run()
            raise NoResult(sort)
        with mock.patch.object(bench, "made_up_run", lambda seen=seen: seen), mock.patch.dict(globals(), real_rehearse=failing):
            try:
                rehearse(None, {})
            except (CheckFailed, NoResult) as error:
                assert type(error) is kind, (kind, seen)
            else:
                raise AssertionError("failed rehearsal accepted")
    whole_run(first_part)
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif len(sys.argv) == 4 and sys.argv[1] == "run":
        sys.exit(not run(Path(sys.argv[2]).resolve(), Path(sys.argv[3])))
    else:
        sys.exit(__doc__)
