"""LEAD-1216 B9, Amendment 11. Usage: lead1216_stageb_b9.py RUN INDEX OUT.json

Only for a separately approved Linux job. Pin the toolkit and mate lengths before dispatch.
One verified local object serves both passes. No remote ranges or alternate source.

Offline Linux checks: lead1216_stageb_b9.py smoke [SYNTHETIC.sra TOOLKIT.tar.gz]
See smoke() for the exact fixture and limitations.
"""

import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple
from unittest import mock

HERE = Path(__file__).resolve().parent
RUN = "SRR27942626"
KEPT = 10_606_424
JOB = "lead1216_stageb_b9"
LOCATOR = f"https://locate.ncbi.nlm.nih.gov/sdl/2/retrieve?acc={RUN}"
OBJECT = f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{RUN}/{RUN}"
PACKAGE = "sratoolkit.3.4.1-ubuntu64"
TOOLKIT = f"https://ftp-trace.ncbi.nlm.nih.gov/sra/sdk/3.4.1/{PACKAGE}.tar.gz"
TOOLKIT_SHA256 = None
BLOCK_COUNT = 3
MATE_LENGTHS = None  # {1: exact length, 2: exact length} from the registration
FAST2_SHA = "49883ed2c6c8fb931ba8d2f566ab46b5623d44bde73605fdfae51a4ab58b96fe"
BLOCKS_SHA = "8d4a255000aef6a2cc77cce8c334aaa70738a79767e6981e6cf4b2f2a02002c1"
# EXPERIMENT_LOG.md:17219,17270. Allow a B6 counting footprint in addition to three
# full BUS copies (input, spill, output). The two counting passes run sequentially.
COUNT_OVERHEAD = 280_000_000
LARGEST_OBJECT_BYTES = 37_000_000_000
STAGE_SECONDS = 3600
EXIT_SECONDS = 10
CONFIG = (
    '/repository/remote/disabled = "true"\n'
    '/repository/user/cache-disabled = "true"\n'
    '/repository/site/disabled = "true"\n'
)


def sibling(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


blocks = sibling("lead1216_stageb_blocks")
fast2 = sibling("lead1216_stageb_fast2")
fast, bench, count, base = fast2.fast, fast2.bench, fast2.count, fast2.base
CheckFailed, NoResult = bench.CheckFailed, bench.NoResult


class Refusal(NoResult):
    """Only fixed, public B9 reasons may be raised here."""


class Disagreement(CheckFailed):
    """Only fixed, public B9 check names may be raised here."""


def script_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def preflight(run):
    if run != RUN:
        raise SystemExit(f"B9 accepts only {RUN}")
    if not re.fullmatch("[0-9a-f]{64}", TOOLKIT_SHA256 or ""):
        raise SystemExit("Pin TOOLKIT_SHA256 for the Linux 3.4.1 package before running")
    if not isinstance(BLOCK_COUNT, int) or not 2 <= BLOCK_COUNT <= bench.PAIRS:
        raise SystemExit("Freeze BLOCK_COUNT before dispatch")
    if (
        not MATE_LENGTHS
        or set(MATE_LENGTHS) != {1, 2}
        or any(type(n) is not int or n <= 0 for n in MATE_LENGTHS.values())
        or MATE_LENGTHS[1] < count.UMI_END[bench.LAYOUT]
    ):
        raise SystemExit("Pin both registered MATE_LENGTHS before dispatch")
    if sys.platform != "linux" or os.environ.get("GITHUB_JOB") != JOB:
        raise SystemExit("B9 runs only in its own Linux job")


class Frozen(NamedTuple):
    url: str
    size: int
    md5: str
    modified: str


def locate():
    with urllib.request.urlopen(LOCATOR, timeout=60) as response:
        (bundle,) = json.load(response)["result"]
    if bundle["bundle"] != RUN or bundle["status"] != 200:
        raise Refusal("locator did not resolve B9")
    (item,) = (f for f in bundle["files"] if f["type"] == "sra" and f["name"] == RUN + ".sra")
    obj = Frozen(OBJECT, int(item["size"]), item["md5"].lower(), item["modificationDate"])
    if obj.size <= 0 or not re.fullmatch("[a-f0-9]{32}", obj.md5) or not obj.modified:
        raise Refusal("incomplete locator metadata")
    return obj


def download(url, path):
    with urllib.request.urlopen(url, timeout=60) as response:
        if response.status != 200 or response.geturl() != url:
            raise Refusal("expected one complete response from the frozen source")
        with path.open("xb") as target:
            shutil.copyfileobj(response, target, blocks.CHUNK)
        length = response.headers.get("Content-Length")
        if length is not None and path.stat().st_size != int(length):
            raise Refusal("interrupted transfer")


def check_space(tmp, meter, obj, result):
    free = shutil.disk_usage(tmp).free
    used = result["index_bytes"] + max(0, meter.free - free)
    workspace = 3 * KEPT * blocks.RECORD.size + COUNT_OVERHEAD
    result.update(workspace_bytes=workspace, disk_bytes_required=used + obj.size + workspace)
    if obj.size + workspace > min(free, bench.LIMITS["disk_bytes"] - used):
        raise Refusal("object plus working space needs a separate disk plan")


def freeze(tmp, meter, result):
    meter.stage("locator")
    obj = locate()
    identity = json.dumps(obj, separators=(",", ":")).encode()
    result.update(
        object_bytes=obj.size,
        object_md5=obj.md5,
        identity_sha256=hashlib.sha256(identity).hexdigest(),
    )
    check_space(tmp, meter, obj, result)
    return obj


def acquire(tmp, meter, result, obj):
    meter.stage("download")
    check_space(tmp, meter, obj, result)
    path = tmp / (RUN + ".sra")
    download(obj.url, path)
    meter.stage("verify")
    if not blocks.verify(path, obj.size, obj.md5):
        raise Disagreement("complete object differs from locator")
    path.chmod(0o400)
    return path


def install(tmp):
    archive = tmp / "toolkit.tar.gz"
    download(TOOLKIT, archive)
    binary = unpack(tmp, archive)
    archive.unlink()
    return binary


def unpack(tmp, archive):
    if not TOOLKIT_SHA256 or base.digest(archive) != TOOLKIT_SHA256:
        raise Refusal("unverified toolkit")
    with tarfile.open(archive, "r:gz") as package:
        package.extractall(tmp, filter="data")
    config = tmp / "vdb"
    config.mkdir()
    (config / "local.kfg").write_text(CONFIG, encoding="ascii")
    return tmp / PACKAGE / "bin/fastq-dump"


def check_scripts():
    for path, expected in (
        (blocks.__file__, BLOCKS_SHA),
        (fast2.__file__, FAST2_SHA),
        (fast.__file__, fast2.FAST_SHA),
        (bench.__file__, fast.BENCH_SHA),
        (count.__file__, bench.COUNT_SHA),
        (count.old.__file__, count.TEST_SHA),
        (base.__file__, count.old.BASE_SHA),
    ):
        if script_digest(path) != expected:
            raise Refusal("frozen script changed")


def setup(tmp, index):
    for path, expected in ((index, bench.INDEX_SHA), (bench.GENES, bench.GENES_SHA)):
        if base.digest(path) != expected:
            raise Refusal("frozen input changed")
    binary = install(tmp)
    table = bench.tools_and_table(tmp, {})
    with deadline(), mock.patch.object(count, "with_kallisto", fast.with_kallisto):
        fast.rehearse(tmp, {})
    return binary, table, bench.cell_list(tmp, {}), set(bench.GENES.read_text().split())


@contextmanager
def deadline():
    """Linux main thread only. Interrupt reads, FIFO backpressure and child waits alike."""

    def expired(_number, _frame):
        raise TimeoutError("stage deadline")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, STAGE_SECONDS)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=EXIT_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=EXIT_SECONDS)


@contextmanager
def stream(command, tmp, env=None):
    proc = subprocess.Popen(
        command, cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    try:
        # Covers the frozen counter too. Its finally kills the mapper on interruption.
        with deadline():
            try:
                yield proc.stdout
            except CheckFailed:
                # Distinguish a failed extraction from malformed but complete output.
                while proc.stdout.read(blocks.CHUNK):
                    pass
                if proc.wait(timeout=EXIT_SECONDS):
                    raise Refusal("extraction failed") from None
                raise
            if proc.wait(timeout=EXIT_SECONDS):
                raise Refusal("extraction failed")
    finally:
        try:
            stop(proc)
        finally:
            proc.stdout.close()


def extract(binary, path, first, last, *, total=None):
    # Leave the last interval open to EOF so an extra spot cannot be hidden by -X.
    tmp = path.parent
    config = tmp / "vdb"
    env = {"HOME": str(tmp), "VDB_CONFIG": str(config), "NCBI_SETTINGS": str(config / "local.kfg")}
    command = [
        binary,
        "--stdout",
        "--split-spot",
        "--defline-seq",
        "@$ac.$si/$ri",
        "--defline-qual",
        "+",
        "-N",
        str(first),
    ]
    if last < (bench.PAIRS if total is None else total):
        command.extend(["-X", str(last)])
    command.append(path)
    return stream(command, tmp, env)


HEADER = re.compile(rb"@" + RUN.encode() + rb"\.(\d+)/([12])\n")


def batches(source, first, last, *, lengths=None):
    """Check original IDs before passing paired FASTQ buffers to the frozen filter."""
    for start in range(first, last + 1, count.BATCH):
        end = min(last, start + count.BATCH - 1)
        mates = (io.BytesIO(), io.BytesIO())

        def records(start=start, end=end, mates=mates):
            for _ in range(start, end + 1):
                for output in mates:
                    header = source.readline()
                    match = HEADER.fullmatch(header)
                    seq, plus, quality = source.readline(), source.readline(), source.readline()
                    if (
                        not match
                        or plus != b"+\n"
                        or not seq.endswith(b"\n")
                        or not quality.endswith(b"\n")
                        or len(seq) != len(quality)
                    ):
                        raise Disagreement("invalid spot record")
                    yield int(match[1]), int(match[2]), seq[:-1]
                    output.write(header + seq + plus + quality)

        if not blocks.spots(records(), lengths or MATE_LENGTHS, start, end)[0]:
            raise Disagreement("spot coverage, mate order or length")
        for mate in mates:
            mate.seek(0)
        yield mates
    if source.read(1):
        raise Disagreement("extra spot")


def files(folder):
    return tuple(folder / name for name in ("output.bus", "matrix.ec", "transcripts.txt"))


def map_parts(counter, binary, path, ranges, allowed, root, seen):
    """Capture the frozen sort/count calls. Replay once on the final, joined files."""
    parts = []
    for i, (first, last) in enumerate(ranges):
        out = root / str(i)
        before = seen["read_pairs_kept"]
        log = {}
        with extract(binary, path, first, last) as source:
            reads = count.kept(
                batches(source, first, last), allowed, count.UMI_END[bench.LAYOUT], seen
            )
            with mock.patch.object(base, "run_tool") as deferred:
                counter(reads, bench.LAYOUT, out, log)
        if seen["read_pairs"] != last or log["reads_processed"] != seen["read_pairs_kept"] - before:
            raise Disagreement("processed pair total differs")
        commands = [call.args[0] for call in deferred.call_args_list]
        if [cmd[1] for cmd in commands] != ["sort", "count"]:
            raise Refusal("unexpected counting commands")
        parts.append(files(out))
    return parts, commands


def check_matrix(out, allowed, wanted, totals):
    names, features, matrix = bench.judged(count.library_matrix)(out, bench.LIBRARY, allowed)
    if len(names) != len(allowed) or not wanted <= set(features):
        raise Disagreement("incomplete matrix")
    subset = matrix[:, [i for i, name in enumerate(features) if name in wanted]]
    share = float((matrix.sum(axis=1) > 0).mean())
    totals.update(
        cells=len(names),
        features=len(features),
        features_on_list=subset.shape[1],
        molecules=int(matrix.sum()),
        molecules_on_list=int(subset.sum()),
        share_with_counts=share,
        share_on_list=float((subset.sum(axis=1) > 0).mean()),
        sha256=bench.matrix_hash(features, matrix),
    )
    if share < bench.SHARE:
        raise Disagreement("matrix coverage below minimum")
    if totals["sha256"] != fast.MATRIX_SHA:
        raise Disagreement("matrix hash differs")


def measure(tmp, index, path, inputs, ranges, meter, totals, prefix):
    binary, table, allowed, wanted = inputs
    counter = fast.with_kallisto(tmp, index, table)
    seen, points = Counter(), []
    meter.stage(prefix + "stream")
    with tempfile.TemporaryDirectory(dir=tmp) as work:
        root = Path(work)
        with fast.memory_trace(points):
            parts, commands = map_parts(counter, binary, path, ranges, allowed, root, seen)
        totals.update(read_pairs=seen["read_pairs"], read_pairs_kept=seen["read_pairs_kept"])
        if seen["read_pairs"] != bench.PAIRS or seen["read_pairs_kept"] != KEPT:
            raise Disagreement("pair totals differ")
        out = parts[-1][0].parent
        if len(parts) > 1:
            meter.stage("join")
            joined = files(root)
            try:
                totals["records"], totals["classes"] = blocks.join(parts, *joined)
            except ValueError as error:
                raise Disagreement("inconsistent block outputs") from error
            meter.sample()
            for source, target in zip(joined, files(out), strict=True):
                source.replace(target)
            for bus, _, _ in parts[:-1]:
                shutil.rmtree(bus.parent)
        for command in commands:
            meter.stage(prefix + command[1])
            with deadline():
                base.run_tool(command, out, {})
        sizes = {name: (out / name).stat().st_size for name in ("output.bus", "sorted.bus")}
        meter.stage(prefix + "matrix")
        check_matrix(out, allowed, wanted, totals)
    return sizes, points


def estimate(result, sizes, points):
    """Project one blocked count, including setup, transfer, verification and joining."""
    cost = result["cost"]
    stages = {k: v for k, v in cost["stages"].items() if not k.startswith("whole_")}
    measured = {
        "index_bytes": result["index_bytes"],
        "file_bytes": sizes,
        "log": {"read_pairs": result["blocks"]["read_pairs"]},
        "cost": cost | {"stages": stages},
    }
    extra = {"same_matrix_as_before": True, "memory_points": points}
    projected = fast2.projection(measured, extra)
    pairs = measured["log"]["read_pairs"]
    late = [y for x, y in points if x >= 0.2 * pairs]
    projected["memory_while_streaming"] = extra.get(
        "memory_while_streaming", {"points": len(late), "highest": max(late, default=0)}
    )
    # Sampled peaks already include the object. Correct the independent spill scenario
    # without adding the object a second time to those peaks. Compare before rounding.
    ratio = bench.LARGEST["read_pairs"] / pairs
    retained = max(LARGEST_OBJECT_BYTES, ratio * result["object_bytes"])
    spill = ratio * (2 * sizes["output.bus"] + sizes["sorted.bus"])
    required = result["index_bytes"] + retained + spill
    projected["object_bytes"] = round(retained)
    projected["sort_workspace_bytes"] = round(spill)
    projected["disk_bytes"] = max(projected["disk_bytes"], round(required))
    if required > bench.MARGIN * bench.LIMITS["disk_bytes"]:
        projected["fits"]["disk_bytes"] = False
        projected["long_run_may_be_proposed"] = False
    return {key: value for key, value in projected.items() if key not in ("library", "note")}


def experiment(tmp, index, result, meter, allowed):
    ranges = blocks.plan(bench.PAIRS, BLOCK_COUNT)
    if not blocks.covers(ranges, bench.PAIRS) or len(ranges) != BLOCK_COUNT:
        raise Disagreement("invalid block coverage")
    result.update(
        script_sha256=base.digest(__file__),
        toolkit_sha256=TOOLKIT_SHA256,
        index_bytes=index.stat().st_size,
        block_count=len(ranges),
    )
    obj = freeze(tmp, meter, result)
    meter.stage("setup")
    inputs = setup(tmp, index)
    allowed.update(inputs[2])
    path = acquire(tmp, meter, result, obj)
    whole = result["whole"] = {}
    measure(tmp, index, path, inputs, [(1, bench.PAIRS)], meter, whole, "whole_")
    totals = result["blocks"] = {}
    return measure(tmp, index, path, inputs, ranges, meter, totals, "")


def reason(error):
    if isinstance(error, (Refusal, Disagreement)):
        return str(error)
    if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
        return "timeout"
    if isinstance(error, CheckFailed):
        return "registered check failed"
    if isinstance(error, (ConnectionError, urllib.error.URLError)):
        return "network failure"
    if isinstance(error, OSError):
        return "runner I/O failure"
    if isinstance(error, (KeyError, ValueError, TypeError)):
        return "invalid input or metadata"
    return "program failure"


def evaluate(tmp, index, allowed):
    result = {"status": "no result"}
    meter = None
    try:
        meter = fast2.Meter(tmp)
        try:
            sizes, points = experiment(tmp, index, result, meter, allowed)
        except (Exception, SystemExit) as error:  # noqa: BLE001
            result.update(reason=reason(error), stage=meter.name or "preflight")
            if isinstance(error, CheckFailed):
                result["status"] = "final fail"
            return result
        finally:
            meter.close()
            result["cost"] = meter.report()
        result["estimate"] = estimate(result, sizes, points)
        result["status"] = "pass"
    except (Exception, SystemExit) as error:  # noqa: BLE001
        result.setdefault("reason", reason(error))
        result.setdefault("stage", "resources" if meter else "preflight")
    return result


def run(run_id, index, output):
    preflight(run_id)
    allowed = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as target:
        try:
            check_scripts()
        except (Refusal, OSError) as error:
            result = {"status": "no result", "stage": "preflight", "reason": reason(error)}
        else:
            with tempfile.TemporaryDirectory() as tmp:
                result = evaluate(Path(tmp), index, allowed)
        public = bench.public(result, allowed)
        if "status" not in json.loads(public):
            target.write('{"status":"no result","reason":"publication guard"}\n')
            return False
        target.write(public)
    return result["status"] == "pass"


SMOKE_LENGTHS = {1: 28, 2: 40}
SMOKE_PAIRS = 7


def smoke_record(spot, mate):
    length = SMOKE_LENGTHS[mate]
    sequence = b"A" * spot + (b"C" if mate == 1 else b"G") * (length - spot)
    return f"@{RUN}.{spot}/{mate}\n".encode() + sequence + b"\n+\n" + b"I" * length + b"\n"


def smoke_ranges(tmp, binary=None):
    intervals = blocks.plan(SMOKE_PAIRS, BLOCK_COUNT)
    if not blocks.covers(intervals, SMOKE_PAIRS):
        raise Disagreement("smoke intervals")
    for first, last in [(1, SMOKE_PAIRS), *intervals]:
        expected = [(smoke_record(i, 1), smoke_record(i, 2)) for i in range(first, last + 1)]
        if binary is None:
            fixture = tmp / "synthetic.fastq"
            fixture.write_bytes(b"".join(record for pair in expected for record in pair))
            reader = stream(["/bin/cat", fixture], tmp)
        else:
            reader = extract(binary, tmp / (RUN + ".sra"), first, last, total=SMOKE_PAIRS)
        with reader as source:
            buffers = batches(source, first, last, lengths=SMOKE_LENGTHS)
            allowed = {one.splitlines()[1][:16] for one, _ in expected}
            got = list(count.kept(buffers, allowed, SMOKE_LENGTHS[1], Counter()))
        if got != expected:
            raise Disagreement("smoke output differs")


def smoke(fixture=None, archive=None):
    """Offline Linux smoke test for a separately approved job. No counting or downloads.

    With no arguments, pipe made-up FASTQ through cat to test subprocess handling,
    parsing, coverage and filtering for one whole pass and three intervals. This does
    not exercise the toolkit or prove its header syntax or range semantics.

    With a synthetic SRA and pinned local toolkit archive, run actual fastq-dump on a
    copy named like B9. Check accession, spot and mate IDs, boundaries, sequence and
    quality against smoke_record() for spots 1..7. No verified way to build that SRA
    with Toolkit 3.4.1 is known here. This command does not create an SRA.
    """
    if sys.platform != "linux":
        raise SystemExit("smoke requires Linux")
    if (fixture is None) != (archive is None):
        raise SystemExit(__doc__)
    check_scripts()
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        binary = None
        if fixture is not None:
            binary = unpack(tmp, Path(archive))
            shutil.copyfile(fixture, tmp / (RUN + ".sra"))
        smoke_ranges(tmp, binary)
    print("synthetic SRA extraction passed" if binary else "FASTQ passed, toolkit untested")


if __name__ == "__main__":
    if sys.argv[1:2] == ["smoke"] and len(sys.argv) in (2, 4):
        smoke(*sys.argv[2:])
    elif len(sys.argv) == 4:
        sys.exit(not run(sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3])))
    else:
        sys.exit(__doc__)
