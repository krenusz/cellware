"""LEAD-1216-B8 (draft Amendment 10): the fast setting of LEAD-1216-B7 with a steadier download, which must give the very same count matrix.

Runs lead1216_stageb_fast.py and lead1216_stageb_bench.py (both pinned by hash) and replaces three things only:
the 12 connections serve both read files, the file that is behind first, and are kept open between ranges; every network error is noted;
memory is noted at the start of each stage and per program, and the estimate for the largest library starts from there.
Usage: lead1216_stageb_fast2.py selftest | lead1216_stageb_fast2.py run INDEX OUT.json   (run: only in its own GitHub job, once)
"""
import concurrent.futures
import contextlib
import copy
import email.utils
import http.client
import importlib.util
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
FAST_SHA = "68bcbf4704f82bb4bd1bdec79d8ebb6c71b00d663e2d4bf0ffad81809206269c"
JOB = "lead1216_stageb_fast2"
LINES, LEAST_LINES = 12, 4  # connections for both files together, as in LEAD-1216-B7; one fewer per wave of "too many" answers
PART = 16 * 2**20  # bytes per range
AHEAD = 32  # parts held or on their way, both files together (512 MiB); shared by file size, so that both files reach equally far
QUIET = 20  # seconds without a byte before a connection is given up
SLOW = 100_000  # bytes a second, over QUIET seconds; a slower connection is given up, at most twice per part
ROW = 8  # failures in a row without a new byte that a part, and with it the run, survives
CLOSED = (ConnectionError, ssl.SSLEOFError, ssl.SSLZeroReturnError)  # the other side has closed the connection
PROGRAMS = ("kallisto", "bustools", "gzip")  # named in the public result; any other program is "other"
SPARE = 20  # failures in all: at most one per part and this many more

spec = importlib.util.spec_from_file_location("lead1216_stageb_fast", HERE / "lead1216_stageb_fast.py")
fast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast)
bench, count, base, NoResult, CheckFailed = fast.bench, fast.count, fast.base, fast.NoResult, fast.CheckFailed


class Busy(OSError):
    """The archive asks for patience."""

    def __init__(self, status, wait):
        super().__init__(status)
        self.status, self.wait = status, wait


def patience(header):
    """Seconds the archive asks for: a number or a date; 30 if it says nothing usable, 300 at most."""
    header = (header or "").strip()
    if header.isdecimal():
        return min(300, int(header))
    with contextlib.suppress(TypeError, ValueError, OverflowError):
        return min(300, max(0, email.utils.parsedate_to_datetime(header).timestamp() - time.time()))
    return 30


class TooSlow(OSError):
    """The connection still sends, but hardly anything."""


# ---------------------------------------------------------------- the connections, shared by both read files

class Part:
    def __init__(self, mate, start, end):
        self.mate, self.start, self.end = mate, start, end
        self.data, self.done = bytearray(), concurrent.futures.Future()
        self.row, self.slow, self.ready = 0, 0, 0.0


class Pool:
    def __init__(self, sizes):
        whole = sum(sizes)
        self.ahead = {s: max(2, round(AHEAD * s / whole)) for s in sizes}
        self.allowed = SPARE + sum(-(-s // part_size(s)) for s in sizes)
        self.turn, self.todo, self.ended, self.quiet_until = threading.Condition(), [], False, 0.0
        self.lines, self.busy, self.most_busy, self.failed = LINES, 0, 0, 0
        self.dead = None  # the error that ended the download of both files
        self.kinds, self.notes, self.minutes = Counter(), [], Counter()
        self.total = dict.fromkeys(("requests", "connections_opened", "bytes", "seconds_busy", "seconds_lost_in_failures", "seconds_paused"), 0)
        self.start = time.monotonic()
        self.threads = [threading.Thread(target=self.work, args=(i,), daemon=True) for i in range(LINES)]
        for t in self.threads:
            t.start()

    def add(self, part):
        with self.turn:
            if self.dead:
                part.done.set_exception(self.dead)
                return
            self.todo.append(part)
            self.turn.notify()

    def next(self, i):
        """The part furthest behind, measured as share of its file; None: this connection is no longer wanted."""
        with self.turn:
            while not self.ended and not self.dead and i < self.lines:
                now = time.monotonic()
                self.todo = [p for p in self.todo if not p.mate.ending.is_set()]
                ready = [p for p in self.todo if p.ready <= now]
                if ready and now >= self.quiet_until:
                    part = min(ready, key=lambda p: p.start / p.mate.size)
                    self.todo.remove(part)
                    self.busy += 1
                    self.most_busy = max(self.most_busy, self.busy)
                    return part
                self.turn.wait(0.2)
        return None

    def work(self, i):
        line = None
        while part := self.next(i):
            begin, had, state, error = time.monotonic(), len(part.data), {"step": "connecting", "used_before": line is not None}, None
            try:
                if line is None:
                    line = connect(part.mate.url)
                    with self.turn:
                        self.total["connections_opened"] += 1
                state["step"] = "asking"
                stays_open = self.ask(line, part, state)
            except Exception as e:
                error, stays_open = e, False
            if line and not stays_open:
                line.close()
                line = None
            self.settle(part, error, state, len(part.data) - had, begin)
            part = None  # its bytes are not held here while waiting
        if line:
            line.close()

    def ask(self, line, part, state):
        """One request for what is still missing of the part. True: the connection can be used again."""
        size, at, last = part.mate.size, part.start + len(part.data), part.end - 1
        with self.turn:
            while not self.over(part) and time.monotonic() < self.quiet_until:  # a pause may have begun while connecting
                self.turn.wait(0.2)
            if self.over(part):
                raise NoResult("download ended by the program")
            self.total["requests"] += 1
            state["asked"] = time.monotonic()
        line.request("GET", urlsplit(part.mate.url).path, headers={"User-Agent": "python-urllib", "Range": f"bytes={at}-{last}"})
        reply = line.getresponse()
        if reply.status in (408, 429) or reply.status >= 500:
            raise Busy(reply.status, patience(reply.headers.get("Retry-After")))
        if reply.status >= 300:
            raise NoResult(f"download stopped: HTTP {reply.status}")
        if (reply.status, reply.headers.get("Content-Range"), reply.headers.get("Content-Length")) != (
                206, f"bytes {at}-{last}/{size}", str(last + 1 - at)):
            raise NoResult("the archive's answer does not fit the recorded file")
        state["step"] = "reading"
        since, before = time.monotonic(), len(part.data)
        while (missing := part.end - part.start - len(part.data)) > 0:
            if self.over(part):
                raise NoResult("download ended by the program")
            new = reply.read1(min(1 << 16, missing))  # what has come, without waiting for more
            if not new:
                raise ConnectionError("connection closed early")
            part.data += new
            if (now := time.monotonic()) - since >= QUIET:
                if len(part.data) - before < SLOW * (now - since) and part.slow < 2:
                    raise TooSlow
                since, before = now, len(part.data)
        reply.read()  # nothing is left; marks the answer as finished
        return not reply.will_close

    def over(self, part):
        return bool(self.ended or self.dead or part.mate.ending.is_set())

    def end(self, error):
        """Nothing more is asked for either file; whoever waits for a part is told why."""
        self.dead = self.dead or error
        for part in self.todo:
            part.done.set_exception(self.dead)
        self.todo = []

    def settle(self, part, error, state, got, begin):
        """Books the request; hands the part over, puts it back, or gives up."""
        now = time.monotonic()
        with self.turn:
            busy, self.busy = self.busy, self.busy - 1
            self.total["seconds_busy"] += now - begin
            self.total["bytes"] += got
            self.minutes[int((now - self.start) // 60)] += got
            if len(part.data) == part.end - part.start:  # whole, even if the connection broke right after
                part.done.set_result(part.data)
            elif self.over(part):
                part.done.set_exception(self.dead or NoResult("download ended by the program"))
            elif isinstance(error, (OSError, http.client.HTTPException)):  # network only
                self.trouble(part, error, state, got, begin, now, busy)
            else:
                self.end(error if isinstance(error, NoResult) else NoResult(f"download stopped: {type(error).__name__}"))
                part.done.set_exception(self.dead)
            self.turn.notify_all()

    def trouble(self, part, error, state, got, begin, now, busy):
        kind = f"HTTP {error.status}" if isinstance(error, Busy) else type(error).__name__
        idle = state["used_before"] and state["step"] == "asking" and isinstance(error, CLOSED)
        self.kinds[f"{kind} while {state['step']}{' on a connection used before' if idle else ''}"] += 1
        self.total["seconds_lost_in_failures"] += 0 if got else now - begin
        if len(self.notes) < 300:
            self.notes.append([round(now - self.start), kind, state["step"], busy, got, round(now - begin, 1)])
        if idle:  # the archive had closed a connection at rest: nothing is wrong, ask again; the worker opens a new one
            self.todo.append(part)
            return
        part.mate.new_connections += 1
        if got:
            part.row = 0
        if isinstance(error, TooSlow):
            part.slow += 1
            self.todo.append(part)
            return
        self.failed += 1
        part.row = 0 if got else part.row + 1
        if part.row > ROW or self.failed > self.allowed:
            self.end(NoResult(f"download stopped: {kind}"))
            part.done.set_exception(self.dead)
            return
        pause = min(30, 2 ** max(0, part.row - 1)) * bench.PAUSE / 5
        if isinstance(error, Busy) and error.status in (429, 503):
            pause = max(pause, error.wait * bench.PAUSE / 5)
            if state.get("asked", begin) >= self.quiet_until:  # answers to requests sent before the last pause belong to the same wave
                self.lines = max(LEAST_LINES, self.lines - 1)
            self.quiet_until = max(self.quiet_until, now + pause)
        part.ready = now + pause
        self.total["seconds_paused"] += pause
        self.todo.append(part)

    def close(self):
        with self.turn:
            self.ended = True
            self.turn.notify_all()
        for t in self.threads:
            t.join(2 * QUIET)

    def report(self):
        with self.turn:
            out = {k: round(v, 1) for k, v in self.total.items()}
            seconds = time.monotonic() - self.start
            return out | {"seconds": round(seconds, 1), "connections_at_the_end": self.lines, "most_at_once": self.most_busy,
                          "connections_busy_on_average": round(self.total["seconds_busy"] / max(seconds, 1e-9), 2), "failures": self.failed,
                          "failures_allowed": self.allowed, "kinds": dict(self.kinds),
                          "bytes_by_minute": [self.minutes[m] for m in range(max(self.minutes, default=-1) + 1)],
                          "notes": list(self.notes), "notes_hold": "second, kind, step, connections busy, bytes got, seconds in the request"}


def part_size(size):
    return max(1, min(PART, size // 9))  # a small file is cut into 9 or more parts, so that the made-up reads test the order too


def connect(url):
    where = urlsplit(url)
    line = {"https": http.client.HTTPSConnection, "http": http.client.HTTPConnection}[where.scheme](where.netloc, timeout=QUIET)
    line.connect()
    return line


POOL = None  # the pool of the library being read


@contextlib.contextmanager
def connections(mates):
    global POOL
    POOL = pool = Pool([m[1] for m in mates])
    try:
        yield pool
    finally:
        POOL = None
        pool.close()


class Mate(bench.Mate):
    """One read file. Its parts come from the shared connections and are used strictly in order."""

    def __init__(self, url, size, md5):
        self.pool, self.ending = POOL, threading.Event()
        self.ahead, self.most_held = POOL.ahead[size], 0
        super().__init__(url, size, md5)

    def pump(self):
        step = part_size(self.size)
        starts, waiting = iter(range(0, self.size, step)), deque()

        def ask():
            if (start := next(starts, None)) is not None:
                waiting.append(Part(self, start, min(start + step, self.size)))
                self.pool.add(waiting[-1])
                self.most_held = max(self.most_held, len(waiting))
        try:
            for _ in range(self.ahead):
                ask()
            while waiting:
                begin = time.monotonic()
                data = self.result(waiting.popleft())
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

    def result(self, part):
        while not self.ending.is_set():
            with contextlib.suppress(concurrent.futures.TimeoutError):
                return part.done.result(1)
        raise NoResult("download ended by the program")

    def stop(self):
        self.ending.set()
        super().stop()


# ---------------------------------------------------------------- memory: where each stage starts, and which program holds it

def programs():
    """{program: highest own memory so far, in bytes, as sampled} of the programs started by this one; for this one the memory held now."""
    seen = {}
    with contextlib.suppress(OSError):
        ids = {x for f in Path("/proc/self/task").glob("*/children") for x in f.read_text().split()}
        for number, field in [("self", "VmRSS"), *((x, "VmHWM") for x in ids)]:
            with contextlib.suppress(OSError, KeyError):  # ended meanwhile
                lines = dict(x.split(":", 1) for x in Path(f"/proc/{number}/status").read_text().splitlines() if ":" in x)
                name = "this script" if number == "self" else lines["Name"].strip()
                name = name if number == "self" or name in PROGRAMS else "other"
                seen[name] = max(seen.get(name, 0), 1024 * int(lines[field].split()[0]))
    return seen


class Meter(bench.Meter):
    def loop(self):
        while not self.ended.wait(0.2):
            self.sample()

    def sample(self):
        super().sample()
        seen = programs()
        with self.lock:
            if self.name:
                held = self.stages[self.name].setdefault("programs", {})
                for name, memory in seen.items():
                    held[name] = max(held.get(name, 0), memory)

    def stage(self, name):
        first = bench.memory_used()
        super().stage(name)
        if name:
            with self.lock:
                self.stages[name]["memory_bytes_at_start"] = first


def one_library(counter, mates, pairs, allowed, layout, wanted, meter, folder, result, extra):
    """The step of LEAD-1216-B7, hash gate included, with the shared connections."""
    with connections(mates) as pool:
        try:
            return fast.one_library(counter, mates, pairs, allowed, layout, wanted, meter, folder, result, extra)
        finally:
            if tuple(mates) == bench.MATES:
                extra["network"] = pool.report()


def projection(result, extra):
    """The largest library in a straight line. Hours and disk as before. Memory: each stage starts where it was seen to start, and only
    its own growth is multiplied; while streaming, the growth per read pair. An estimate, not a bound."""
    points = extra.pop("memory_points", [])
    pairs = result.get("log", {}).get("read_pairs")
    if not pairs or "same_matrix_as_before" not in extra:
        return {"note": "no estimate: the real library was not counted", "long_run_may_be_proposed": False}
    by, stages = bench.LARGEST["read_pairs"] / pairs, result["cost"]["stages"]
    memory = {"setup": stages["setup"]["memory_bytes"]}
    late = [p for p in points if p[0] >= 0.2 * pairs]
    if len(late) >= 5:
        x, y = np.array(late, float).T
        slope = max(0.0, float(np.polyfit(x - x[0], y, 1)[0]))
        memory["stream"] = max(*y, stages["stream"]["memory_bytes"]) + slope * (bench.LARGEST["read_pairs"] - pairs)
        extra["memory_while_streaming"] = {"points": len(late), "highest": int(max(y)), "bytes_per_million_pairs": round(slope * 1e6)}
    for name, s in stages.items():
        if name not in memory and name != "stream":
            memory[name] = s["memory_bytes_at_start"] + by * max(0, s["memory_bytes"] - s["memory_bytes_at_start"])
    if "sort" in memory:  # its working space is said to be 4 GiB at most by default, not enforced; more goes to disk
        first, top = stages["sort"]["memory_bytes_at_start"], stages["sort"]["memory_bytes"]
        memory["sort"] = max(top, min(memory["sort"], first + bench.SORT_CAP))
    with mock.patch.object(bench, "round", lambda x, *digits: x, create=True):  # the limits are compared before rounding
        whole = bench.projection(copy.deepcopy(result)) | {"memory_bytes": max(memory.values())}
    fits = {k: bool(whole[k] <= bench.MARGIN * v) for k, v in bench.LIMITS.items()}
    seconds = sum(s["seconds"] for name, s in stages.items() if name != "setup")
    return whole | {
        "times_the_read_pairs": round(by, 2), "hours": round(whole["hours"], 2), "disk_bytes": round(whole["disk_bytes"]),
        "memory_bytes": round(whole["memory_bytes"]), "fits": fits, "memory_by_stage": {k: round(v) for k, v in memory.items()},
        "read_pairs_a_second_all_stages": round(pairs / seconds), "memory_growth_measured": len(late) >= 5,
        "long_run_may_be_proposed": bool(all(fits.values()) and len(late) >= 5 and extra["same_matrix_as_before"]),
        "full_count_may_be_proposed": False,
        "note": "an estimate from one short run, not a bound: a long run must confirm it before the full count is proposed"}


real_projection = bench.projection


def patched(extra):
    def estimate(result):
        with mock.patch.object(bench, "projection", real_projection):
            return projection(result, extra)
    return mock.patch.multiple(
        bench, JOB=JOB, Mate=Mate, Meter=Meter, Handler=Handler, rehearse=lambda folder: fast.rehearse(folder, extra),
        one_library=lambda *args: one_library(*args, extra), projection=estimate,
        public=lambda result, allowed: fast.real_public(result | {"fast_setting": extra}, allowed))


def run(index, out_path):
    extra = {"script_sha256": base.digest(__file__), "threads": fast.THREADS, "connections": LINES, "part_bytes": PART, "parts_ahead": AHEAD}
    if base.digest(fast.__file__) != FAST_SHA or base.digest(bench.__file__) != fast.BENCH_SHA:
        sys.exit("a script this one runs has changed")
    with patched(extra), mock.patch.object(count, "with_kallisto", fast.with_kallisto):
        return bench.run(index, out_path)


# ---------------------------------------------------------------- made-up server that keeps connections open

class Handler(bench.Handler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def handle(self):
        with contextlib.suppress(ConnectionError):  # the other side has gone
            super().handle()

    def setup(self):
        super().setup()
        with self.server.lock:
            self.server.opened = getattr(self.server, "opened", 0) + 1

    def do_GET(self):
        web, data = self.server, self.server.files.get(self.path[1:])
        with web.lock:
            web.asked = getattr(web, "asked", 0) + 1
            web.now = getattr(web, "now", 0) + 1
            web.most = max(getattr(web, "most", 0), web.now)
            cut = web.drops > 0
            web.drops -= cut
            refuse = getattr(web, "refuse", [])
            status = refuse.pop() if refuse else 0
        try:
            if data is None:
                return self.send_error(404)
            if status:
                self.send_response(status)
                self.send_header("Retry-After", "1")
                self.send_header("Content-Length", "0")
                return self.end_headers()
            start, end = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            part = data if web.blunt else data[start:end + 1]
            time.sleep(getattr(web, "slow", 0) * (start // 1000 % 3))  # parts finish out of order
            self.send_response(200 if web.blunt else 206)
            if not web.blunt:
                self.send_header("Content-Range", f"bytes {start}-{start + len(part) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.close_connection = cut or getattr(web, "hang_up", False)  # hang_up: closed after a whole answer, without a word
            with contextlib.suppress(OSError):
                if getattr(web, "drip", False) and start == 0:  # the first part comes byte by byte
                    for i in range(len(part)):
                        self.wfile.write(part[i:i + 1])
                        time.sleep(0.01)
                else:
                    self.wfile.write(part[:len(part) // 2] if cut else part)
        finally:
            with web.lock:
                web.now -= 1


def fetch_both(web):
    """Both files at once: ({name: unpacked bytes or the error text}, the readers, the report)"""
    given, got = web.mates(), {}
    with connections(given) as pool:
        mates = [Mate(*m) for m in given]

        def take(m):
            name = m.url.rsplit("/", 1)[1]
            try:
                data = m.unpack.stdout.read()
                m.check()
                got[name] = data
            except NoResult as error:
                got[name] = str(error)
        threads = [threading.Thread(target=take, args=(m,)) for m in mates]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for m in mates:
            m.stop()
        report = pool.report()
    assert not any(t.is_alive() for t in pool.threads)
    return got, mates, report


def selftest():
    import gzip
    import random
    assert base.digest(fast.__file__) == FAST_SHA and base.digest(bench.__file__) == fast.BENCH_SHA
    with patched({}), mock.patch.multiple(bench, JOB="lead1216_stageb_bench", projection=real_projection, public=fast.real_public):
        bench.selftest()  # every case of the speed test (cut connections, wrong files, spoiled counts), now with the shared connections

    dice = random.Random(1)
    texts = [dice.randbytes(n) for n in (40_000, 80_000)]
    files = {f"x_{i}.fastq.gz": gzip.compress(t, mtime=0) for i, t in enumerate(texts, 1)}
    right = dict(zip(files, texts, strict=True))

    def go(pause=0, more=None, drops=0, **state):
        with mock.patch.dict(globals(), {"PART": 1000} | (more or {})), mock.patch.object(bench, "PAUSE", pause), \
                mock.patch.object(bench, "Handler", Handler), mock.patch.object(bench.Server, "request_queue_size", 64), \
                bench.Server(files, drops=drops) as web:
            vars(web).update(state)
            got, mates, report = fetch_both(web)
            web.shutdown()
            assert report["most_at_once"] <= LINES
            assert web.most <= LINES or web.opened > LINES  # the server may still be ending a connection that was already replaced
            return got, mates, report, web
    got, mates, report, web = go(slow=0.01)
    assert got == right and report["requests"] == web.asked == 41 + 81 and report["failures"] == 0 and not report["kinds"], report
    assert web.opened == report["connections_opened"] <= LINES < web.asked and 2 <= report["most_at_once"] <= LINES, report
    assert [m.ahead for m in mates] == [11, 21] and all(m.most_held <= m.ahead for m in mates)
    assert report["bytes"] == sum(map(len, files.values())) == sum(report["bytes_by_minute"])

    got, mates, report, web = go(drops=9)
    assert got == right and report["failures"] == 9 == sum(m.new_connections for m in mates) == len(report["notes"]), report
    assert all(k.endswith("while reading") for k in report["kinds"]) and report["bytes"] == sum(map(len, files.values())), report

    got, mates, report, web = go(hang_up=True)  # every connection is closed after one answer: not an error, nothing is lost
    assert got == right and report["failures"] == 0 == sum(m.new_connections for m in mates) and web.opened > LINES, report

    got, mates, report, web = go(pause=0.5, refuse=[503, 429])
    assert got == right and report["connections_at_the_end"] in (10, 11), report  # one wave or two
    assert report["kinds"] == {"HTTP 503 while asking": 1, "HTTP 429 while asking": 1} and report["seconds_paused"] >= 0.2, report
    got, _, report, web = go(pause=0.25, refuse=[503] * 40)
    assert got == right and LEAST_LINES < report["connections_at_the_end"] < LINES - 2 and report["failures"] == 40, report
    got, _, report, web = go(refuse=[500] * 999)
    assert set(got.values()) == {"download stopped: HTTP 500"} and web.asked < 300, (got, web.asked)  # both files stop
    got, _, report, web = go(refuse=[403] * 999)  # a refusal is not repeated
    assert set(got.values()) == {"download stopped: HTTP 403"} and web.asked <= LINES and report["failures"] == 0, (got, web.asked)

    got, mates, report, web = go(more={"QUIET": 1}, drip=True)
    assert got == right and report["kinds"] == {"TooSlow while reading": 2} and report["failures"] == 0, report

    soon = email.utils.formatdate(time.time() + 100, usegmt=True)
    assert [patience(x) for x in ("7", "999", None, "soon", "Mon, 01 Jan 2024 00:00:00 GMT")] == [7, 300, 30, 30, 0] and 95 < patience(soon) < 101

    with mock.patch.object(threading.Thread, "start"):  # the file that is behind comes first; a pause is kept; 12 connections at most
        pool = Pool([1000, 3000])
    small, large = (mock.Mock(url="http://x/y", size=s, ending=threading.Event(), new_connections=0) for s in (1000, 3000))
    parts = [Part(large, 600, 700), Part(small, 300, 400), Part(small, 100, 200)]
    parts[2].ready = time.monotonic() + 0.3
    for p in parts:
        pool.add(p)
    assert [pool.next(0) for _ in parts] == parts and time.monotonic() >= parts[2].ready
    assert pool.next(LINES) is None
    for n in range(12):  # two answers per wave: one connection fewer per wave, never below the least
        begin, pool.quiet_until = time.monotonic(), 0
        for _ in range(2):
            pool.settle(Part(small, 0, 9), Busy(429, 30), {"step": "asking", "used_before": True}, 0, begin)
        assert pool.lines == max(LEAST_LINES, LINES - 1 - n), pool.lines
    pool.failed = small.new_connections = 0
    whole = Part(small, 0, 9)  # the connection breaks after the last byte: nothing is asked again
    whole.data += bytes(9)
    pool.settle(whole, ConnectionError(), {"step": "reading", "used_before": False}, 9, time.monotonic())
    assert whole.done.result(0) == bytes(9) and pool.failed == 0 and not pool.kinds["ConnectionError while reading"]
    line = mock.Mock(**{"request.side_effect": InterruptedError})  # a pause that begins while connecting is kept
    pool.quiet_until = until = time.monotonic() + 0.3
    state = {}
    with contextlib.suppress(InterruptedError):
        pool.ask(line, Part(small, 0, 9), state)
    assert state["asked"] >= until and line.request.call_count == 1
    row = Part(small, 0, 9)
    pool.todo.clear()
    pool.settle(row, TimeoutError(), {"step": "reading", "used_before": True}, 5, time.monotonic())
    assert row.row == 0 and pool.failed == 1  # new bytes came: the count starts again
    row.row = 3
    pool.settle(row, TooSlow(), {"step": "reading", "used_before": True}, 5, time.monotonic())
    assert row.row == 0 and pool.failed == 1 and row.slow == 1  # also when a slow connection is replaced
    pool.todo.clear()
    waiting = Part(large, 0, 9)
    pool.add(waiting)
    for n in range(1, ROW + 2):
        assert not row.done.done()
        pool.settle(row, TimeoutError(), {"step": "asking", "used_before": True}, 0, time.monotonic())
        assert row.row == n
        pool.todo = [p for p in pool.todo if p is not row]
    late = Part(large, 9, 18)
    pool.add(late)
    assert {str(p.done.exception(0)) for p in (row, waiting, late)} == {"download stopped: TimeoutError"} and pool.next(0) is None
    assert pool.failed == ROW + 2 == small.new_connections - 1  # the slow one is no failure

    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(bench, "memory_used", lambda: 7), \
            mock.patch.dict(globals(), programs=lambda: {"kallisto": 5}):
        meter = Meter(tmp)
        meter.stage("stream")
        meter.stage("sort")
        meter.close()
        assert meter.stages["sort"]["memory_bytes_at_start"] == 7 and meter.stages["stream"]["programs"] == {"kallisto": 5}, meter.stages
    if sys.platform.startswith("linux"):
        child = subprocess.Popen(["sleep", "5"])
        time.sleep(0.3)
        seen = programs()
        child.kill()
        child.wait()
        assert set(seen) == {"this script", "other"} and seen["this script"] > 10**6 and seen["other"] > 10**4, seen

    total, giga = bench.LARGEST["read_pairs"], 10**9
    made = {"index_bytes": 0, "log": {"read_pairs": total / 10}, "file_bytes": {"output.bus": 10**8, "sorted.bus": 10**8},
            "cost": {"memory_bytes_before": 2 * giga, "stages": {
                name: {"seconds": 100, "disk_bytes": 10**8, "memory_bytes": top * giga, "memory_bytes_at_start": first * giga}
                for name, first, top in (("setup", 2, 7), ("stream", 2, 4), ("sort", 3, 6), ("count", 3, 3.5))}}}
    done = {"same_matrix_as_before": True}
    line = [(total / 10 * k / 20, 3 * giga + giga * k / 20) for k in range(1, 21)]  # 1 GB more over the library: 13 GB at ten times
    flat = [(x, 4 * giga) for x, _ in line]
    est = projection(made, done | {"memory_points": line})
    assert abs(est["memory_by_stage"]["stream"] - 13 * giga) < 10**6 and not est["fits"]["memory_bytes"] and not est["long_run_may_be_proposed"], est
    est = projection(made, done | {"memory_points": flat})
    assert est["memory_by_stage"] == {"setup": 7 * giga, "stream": 4 * giga, "sort": 3 * giga + bench.SORT_CAP, "count": 8 * giga}, est
    assert est["memory_bytes"] == 8 * giga and est["long_run_may_be_proposed"] and est["full_count_may_be_proposed"] is False, est
    assert est["read_pairs_a_second_all_stages"] == round(total / 10 / 300) and est["hours"] == round(3100 / 3600, 2), est
    assert not projection(made, done | {"memory_points": flat[-4:]})["long_run_may_be_proposed"]  # too few points
    assert not projection(made, {"same_matrix_as_before": False, "memory_points": flat})["long_run_may_be_proposed"]
    assert "not counted" in projection(made, {})["note"] and "not counted" in projection({}, {})["note"]
    late = copy.deepcopy(made)
    late["cost"]["stages"]["stream"]["seconds"] = (4.8 * 3600 + 5 - 100) / 10 - 200  # 5 s over the limit: 4.80 h when rounded
    est = projection(late, done | {"memory_points": flat})
    assert est["hours"] == 4.8 and not est["fits"]["hours"] and not est["long_run_may_be_proposed"], est

    def first_part(folder):  # the frozen rehearsal without its programs
        (folder / "small").mkdir()
        return bool(count.old.small_case(folder / "small"))
    with mock.patch.multiple(fast, run=run, patched=patched, JOB=JOB), mock.patch.dict(globals(), projection=lambda *a: {}):
        fast.whole_run(first_part)  # right hash passes, other hash fails, broken file gives no result
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
    elif len(sys.argv) == 4 and sys.argv[1] == "run":
        sys.exit(not run(Path(sys.argv[2]).resolve(), Path(sys.argv[3])))
    else:
        sys.exit(__doc__)
