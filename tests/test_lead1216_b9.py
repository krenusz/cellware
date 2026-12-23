"""Offline B9 checks. All transfers, reads, tool processes and files are stand-ins."""

import hashlib
import importlib.util
import io
import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import scipy.sparse

SCRIPT = Path(__file__).resolve().parents[1] / "experiments/lead1216_stageb_b9.py"
SPEC = importlib.util.spec_from_file_location("lead1216_stageb_b9", SCRIPT)
b9 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(b9)
BODY = b"made up archive"
MD5 = hashlib.md5(BODY).hexdigest()
BAR = b"A" * 16
ALLOWED = {BAR}
LENGTHS = {1: 28, 2: 5}


def record(spot, mate, short=False):
    seq = (b"A" if mate == 1 else b"C") * (LENGTHS[mate] - int(short))
    return f"@{b9.RUN}.{spot}/{mate}\n".encode() + seq + b"\n+\n" + b"I" * len(seq) + b"\n"


def pair(spot):
    return record(spot, 1) + record(spot, 2)


def response(url, body):
    stream = io.BytesIO(body)
    stream.status = 200
    stream.headers = {"Content-Length": str(len(body))}
    stream.geturl = lambda: url
    return stream


def locator(**changes):
    item = {
        "type": "sra",
        "name": b9.RUN + ".sra",
        "size": len(BODY),
        "md5": MD5,
        "modificationDate": "2000-01-01T00:00:00Z",
    }
    bundle = {"status": 200, "bundle": b9.RUN, "files": [item | changes]}
    return response(b9.LOCATOR, json.dumps({"result": [bundle]}).encode())


def stages():
    return {
        k: {"seconds": 1, "disk_bytes": 10, "memory_bytes_at_start": 50, "memory_bytes": 60}
        for k in ("setup", "download", "verify", "whole_stream", "stream", "join", "sort", "count")
    }


class Offline(unittest.TestCase):
    def swap(self, owner, name, *args, **kwargs):
        change = patch.object(owner, name, *args, **kwargs)
        self.addCleanup(change.stop)
        return change.start()

    def setUp(self):
        self.web = self.swap(b9.urllib.request, "urlopen", side_effect=AssertionError)
        self.swap(b9.subprocess, "Popen", side_effect=AssertionError)
        self.signals = self.swap(b9, "signal")
        self.meter = self.swap(b9.fast2, "Meter").return_value
        self.meter.free = 1000
        self.meter.name = None
        self.meter.stage.side_effect = lambda name: setattr(self.meter, "name", name)
        self.cost = {"stages": stages(), "memory_bytes_before": 50}
        self.meter.report.return_value = self.cost
        self.tmp, self.index = MagicMock(), MagicMock()
        self.index.stat.return_value.st_size = 12
        self.swap(b9, "COUNT_OVERHEAD", 50)
        self.swap(b9, "MATE_LENGTHS", LENGTHS)
        self.swap(b9.bench, "PAIRS", 4)
        self.swap(b9, "KEPT", 4)
        self.swap(b9.bench, "LARGEST", {"library": "private", "read_pairs": 40})
        self.allowed = set()
        self.swap(b9.base, "digest", return_value="1" * 64)
        self.swap(b9, "setup", return_value=("fake", "table", ALLOWED, {"x"}))
        self.swap(b9.shutil, "disk_usage", return_value=SimpleNamespace(free=1000))

    def evaluate(self):
        return b9.evaluate(self.tmp, self.index, self.allowed)

    def test_normalized_script_pins(self):
        b9.check_scripts()
        lf = Path(b9.blocks.__file__).read_bytes().replace(b"\r\n", b"\n")
        for content in (lf, lf.replace(b"\n", b"\r\n")):
            with patch.object(Path, "read_bytes", return_value=content):
                self.assertEqual(b9.script_digest(b9.blocks.__file__), b9.BLOCKS_SHA)
        with (
            patch.object(Path, "read_bytes", return_value=lf + b"changed"),
            self.assertRaisesRegex(b9.NoResult, "frozen script"),
        ):
            b9.check_scripts()

    def transfer(self, payload=BODY, **metadata):
        self.web.side_effect = [locator(**metadata), response(b9.OBJECT, payload)]
        path = self.tmp.__truediv__.return_value
        path.stat.return_value.st_size = len(payload)
        target = path.open.return_value.__enter__.return_value
        self.swap(b9.blocks, "Path", return_value=path)
        self.swap(b9.blocks, "open", return_value=io.BytesIO(payload), create=True)
        return target

    def test_refusals_before_network(self):
        with self.assertRaisesRegex(SystemExit, "only"):
            b9.preflight("other")
        with self.assertRaisesRegex(SystemExit, "TOOLKIT_SHA256"):
            b9.preflight(b9.RUN)
        self.swap(b9, "TOOLKIT_SHA256", "1" * 64)
        with patch.object(b9, "BLOCK_COUNT", 1), self.assertRaisesRegex(SystemExit, "BLOCK"):
            b9.preflight(b9.RUN)
        with patch.object(b9, "MATE_LENGTHS", None), self.assertRaisesRegex(SystemExit, "MATE"):
            b9.preflight(b9.RUN)
        self.web.assert_not_called()

    def test_toolkit_hash_before_unpack(self):
        self.swap(b9, "TOOLKIT_SHA256", "0" * 64)
        self.web.side_effect = [response(b9.TOOLKIT, BODY)]
        self.tmp.__truediv__.return_value.stat.return_value.st_size = len(BODY)
        with patch.object(b9.tarfile, "open") as unpack, self.assertRaises(b9.NoResult):
            b9.install(self.tmp)
        unpack.assert_not_called()

    def test_complete_wrong_size_and_digest(self):
        for payload in (BODY[:-1], b"!" + BODY[1:]):
            with self.subTest(payload=payload):
                target = self.transfer(payload)
                result = self.evaluate()
                self.assertEqual(result["status"], "final fail")
                self.assertEqual(result["object_md5"], MD5)
                self.assertEqual(result["object_bytes"], len(BODY))
                target.write.assert_called_with(payload)
                self.assertNotIn("whole", result)

    def test_reserve_before_download(self):
        # 4 kept * 32 bytes * 3 copies + 50 overhead = 434, plus index = 446.
        for free, limit in ((448, 1000), (1000, 460)):
            with (
                self.subTest(free=free, limit=limit),
                patch.dict(b9.bench.LIMITS, disk_bytes=limit),
            ):
                self.meter.free = free
                b9.shutil.disk_usage.return_value.free = free
                self.web.reset_mock()
                self.transfer()
                result = self.evaluate()
                self.assertEqual(result["status"], "no result")
                self.assertIn("working space", result["reason"])
                self.assertEqual(result["disk_bytes_required"], 446 + len(BODY))
                self.assertEqual(self.web.call_count, 1)
                b9.setup.assert_not_called()

    def test_setup_can_consume_reserved_space(self):
        b9.shutil.disk_usage.side_effect = [SimpleNamespace(free=n) for n in (1000, 440)]
        self.transfer()
        result = self.evaluate()
        self.assertEqual(result["stage"], "download")
        self.assertIn("working space", result["reason"])
        self.assertEqual(self.web.call_count, 1)

    def test_no_result_before_count(self):
        cut = response(b9.OBJECT, BODY)
        cut.headers["Content-Length"] = "100"
        self.tmp.__truediv__.return_value.stat.return_value.st_size = len(BODY)
        for replies in (
            [TimeoutError("private")],
            [locator(), ConnectionResetError()],
            [locator(), cut],
            [locator(size=1001)],
            [locator(md5="bad")],
            [locator(name="other.sra")],
        ):
            self.web.side_effect = replies
            result = self.evaluate()
            self.assertEqual(result["status"], "no result")
            self.assertNotIn("private", json.dumps(result))
            self.assertNotIn("whole", result)

    def test_spot_failures(self):
        good = pair(1) + pair(2)
        for data in (
            b"",
            pair(2),
            pair(1),
            pair(1) * 2,
            good + pair(3),
            pair(2) + pair(1),
            record(1, 2) + record(1, 1) + pair(2),
            pair(1) + record(2, 1),
            good[:-1],
            good.replace(b"+", b"!"),
            record(1, 1, True) + record(1, 2) + pair(2),
            pair(1) + record(2, 1) + record(2, 2, True),
        ):
            with self.subTest(data=data), self.assertRaises(b9.CheckFailed):
                list(b9.batches(io.BytesIO(data), 1, 2))

    def test_extractor_error_takes_priority(self):
        child = MagicMock()
        child.stdout = io.BytesIO(pair(1))
        child.wait.return_value = 1
        popen = self.swap(b9.subprocess, "Popen")
        popen.return_value = child
        with self.assertRaises(b9.NoResult), b9.extract("fake", Path("fake.sra"), 1, 2) as source:
            list(b9.batches(source, 1, 2))
        command = popen.call_args.args[0]
        self.assertEqual(command[-5:-1], ["-N", "1", "-X", "2"])

    def test_deadline_interrupts_blocked_reader_and_reaps_extractor(self):
        child = MagicMock()
        child.poll.return_value = None
        child.wait.side_effect = [b9.subprocess.TimeoutExpired("fixture", 1), -9]
        self.swap(b9.subprocess, "Popen", return_value=child)
        with (
            self.assertRaises(TimeoutError),
            b9.extract("fake", Path("fake.sra"), 1, 2) as source,
        ):
            handler = self.signals.signal.call_args.args[1]
            source.readline.side_effect = lambda: handler(None, None)
            list(b9.batches(source, 1, 2))
        self.signals.setitimer.assert_any_call(self.signals.ITIMER_REAL, b9.STAGE_SECONDS)
        self.signals.setitimer.assert_called_with(self.signals.ITIMER_REAL, 0)
        child.terminate.assert_called_once()
        child.kill.assert_called_once()
        child.wait.assert_called_with(timeout=b9.EXIT_SECONDS)
        child.stdout.close.assert_called_once()

    def test_smoke_without_toolkit(self):
        fixture = self.tmp.__truediv__.return_value
        reader = self.swap(
            b9, "stream", side_effect=lambda *_: io.BytesIO(fixture.write_bytes.call_args.args[0])
        )
        b9.smoke_ranges(self.tmp)
        self.assertEqual(reader.call_count, 4)
        self.web.assert_not_called()

    def test_smoke_with_synthetic_archive_checks_actual_range_requests(self):
        def made_up(binary, path, first, last, *, total):
            self.assertEqual(total, 7)
            return io.BytesIO(
                b"".join(
                    b9.smoke_record(i, mate) for i in range(first, last + 1) for mate in (1, 2)
                )
            )

        reader = self.swap(b9, "extract", side_effect=made_up)
        b9.smoke_ranges(self.tmp, "fake")
        self.assertEqual(
            [c.args[2:] for c in reader.call_args_list], [(1, 7), (1, 3), (4, 5), (6, 7)]
        )
        reader.side_effect = [io.BytesIO(b"@other.1/1\n")]
        with self.assertRaises(b9.CheckFailed):
            b9.smoke_ranges(self.tmp, "fake")
        self.web.assert_not_called()

    def simulate(self):
        self.transfer()
        self.swap(b9.tempfile, "TemporaryDirectory", return_value=nullcontext("fake"))
        self.swap(b9.shutil, "rmtree")
        self.swap(b9, "Path", return_value=MagicMock())
        self.join = self.swap(b9.blocks, "join", return_value=(4, 1))
        self.tools = self.swap(b9.base, "run_tool")
        self.processed_offset = 0

        def counter(reads, layout, out, log):
            log["reads_processed"] = len(list(reads)) + self.processed_offset
            for name in ("sort", "count"):
                b9.base.run_tool(["fake", name], out, {})

        self.swap(b9.fast, "with_kallisto", return_value=counter)

        def extraction(binary, path, start, end):
            return io.BytesIO(b"".join(pair(i) for i in range(start, end + 1)))

        self.extract = self.swap(b9, "extract", side_effect=extraction)
        self.matrix = self.swap(
            b9.count,
            "library_matrix",
            return_value=(["private"], ["x"], scipy.sparse.csr_matrix([[1]])),
        )
        self.hash = self.swap(b9.bench, "matrix_hash", return_value=b9.fast.MATRIX_SHA)
        self.swap(b9.fast, "memory_trace", return_value=nullcontext())

    def test_whole_and_blocks(self):
        self.simulate()
        # Use a numeric size for the two in-memory BUS stand-ins.
        b9.Path.return_value.__truediv__.return_value.stat.return_value.st_size = 1
        self.swap(b9, "estimate", return_value={"long_run_may_be_proposed": False})
        result = self.evaluate()
        self.assertEqual(result["status"], "pass")
        for key in ("whole", "blocks"):
            self.assertEqual(result[key]["read_pairs_kept"], 4)
            self.assertEqual(result[key]["sha256"], b9.fast.MATRIX_SHA)
        self.assertEqual(
            [c.args[2:] for c in self.extract.call_args_list], [(1, 4), (1, 2), (3, 3), (4, 4)]
        )
        self.join.assert_called_once()
        self.assertEqual([c.args[0][1] for c in self.tools.call_args_list], ["sort", "count"] * 2)
        rendered = b9.bench.public(result, ALLOWED)
        for secret in ("private", BAR.decode(), '"x"'):
            self.assertNotIn(secret, rendered)

    def test_bad_coverage(self):
        self.swap(b9.blocks, "plan", return_value=[(1, 2), (2, 4)])
        self.assertEqual(self.evaluate()["status"], "final fail")
        self.web.assert_not_called()

    def test_bad_retained_total(self):
        self.simulate()
        self.swap(b9, "KEPT", 3)
        self.assertEqual(self.evaluate()["status"], "final fail")

    def test_short_successful_extraction_rejects_route(self):
        self.simulate()
        self.extract.side_effect = [io.BytesIO(pair(1))]
        self.assertEqual(self.evaluate()["status"], "final fail")
        self.tools.assert_not_called()

    def test_last_block_reads_through_eof(self):
        child = MagicMock()
        child.stdout = io.BytesIO(pair(3) + pair(4) + pair(5))
        child.wait.return_value = 0
        popen = self.swap(b9.subprocess, "Popen")
        popen.return_value = child
        with (
            self.assertRaises(b9.CheckFailed),
            b9.extract("fake", Path("fake.sra"), 3, 4) as source,
        ):
            list(b9.batches(source, 3, 4))
        self.assertNotIn("-X", popen.call_args.args[0])

    def test_matrix_coverage(self):
        self.simulate()
        self.matrix.return_value = (["private"], ["x"], scipy.sparse.csr_matrix([[0]]))
        self.assertEqual(self.evaluate()["status"], "final fail")

    def test_missing_required_column(self):
        self.simulate()
        self.matrix.return_value = (["private"], ["y"], scipy.sparse.csr_matrix([[1]]))
        self.assertEqual(self.evaluate()["status"], "final fail")

    def test_bad_processed_total(self):
        self.simulate()
        self.processed_offset = 1
        self.assertEqual(self.evaluate()["status"], "final fail")

    def test_matrix_disagreement(self):
        self.simulate()
        self.hash.side_effect = [b9.fast.MATRIX_SHA, "0" * 64]
        self.assertEqual(self.evaluate()["status"], "final fail")
        self.assertEqual(self.hash.call_count, 2)

    def test_whole_hash_disagreement(self):
        self.simulate()
        self.hash.return_value = "0" * 64
        result = self.evaluate()
        self.assertEqual(result["status"], "final fail")
        self.assertEqual(result["reason"], "matrix hash differs")
        self.assertEqual(result["stage"], "whole_matrix")
        self.join.assert_not_called()

    def test_matrix_check(self):
        self.simulate()
        self.matrix.side_effect = RuntimeError("private")
        self.assertEqual(self.evaluate()["status"], "final fail")

    def test_join_disagreement(self):
        self.simulate()
        self.join.side_effect = ValueError("private")
        self.assertEqual(self.evaluate()["status"], "final fail")

    def test_runner_failure(self):
        self.simulate()
        self.tools.side_effect = OSError("private")
        result = self.evaluate()
        self.assertEqual(result["status"], "no result")
        self.assertEqual(result["reason"], "runner I/O failure")
        self.assertEqual(result["stage"], "whole_sort")
        self.assertNotIn("private", json.dumps(result))

    def test_publication_uses_real_whitelist_even_on_failure(self):
        self.simulate()
        b9.Path.return_value = self.tmp
        self.swap(b9, "preflight")
        self.swap(b9, "check_scripts")
        self.tools.side_effect = TimeoutError("private")
        guard = self.swap(b9.bench, "public", wraps=b9.bench.public)
        output = MagicMock()
        self.assertFalse(b9.run(b9.RUN, self.index, output))
        guard.assert_called_once()
        self.assertEqual(guard.call_args.args[1], ALLOWED)
        text = output.open.return_value.__enter__.return_value.write.call_args.args[0]
        self.assertEqual(json.loads(text)["reason"], "timeout")
        self.assertNotIn("private", text)
        self.assertNotIn(BAR.decode(), text)

    def test_publication_guard_preserves_status_and_drops_private_text(self):
        self.swap(b9, "preflight")
        self.swap(b9.tempfile, "TemporaryDirectory", return_value=nullcontext("fake"))

        def contaminated(tmp, index, allowed):
            allowed.add(b"private")
            return {"status": "pass", "reason": "private"}

        self.swap(b9, "evaluate", side_effect=contaminated)
        output = MagicMock()
        self.assertFalse(b9.run(b9.RUN, self.index, output))
        text = output.open.return_value.__enter__.return_value.write.call_args.args[0]
        self.assertEqual(json.loads(text), {"status": "no result", "reason": "publication guard"})

    def test_retained_object_and_spill_gate(self):
        result = {
            "index_bytes": 1,
            "object_bytes": 20,
            "blocks": {"read_pairs": 4},
            "cost": self.cost,
        }
        sizes = {"output.bus": 5, "sorted.bus": 3}
        points = [(i, 60) for i in range(5, 11)]
        est = b9.estimate(result, sizes, points)
        self.assertEqual(est["disk_bytes"], 37_000_000_000 + 130 + 1)
        self.assertFalse(est["long_run_may_be_proposed"])
        with (
            patch.object(b9, "LARGEST_OBJECT_BYTES", 0),
            patch.dict(b9.bench.LIMITS, disk_bytes=400),
        ):
            est = b9.estimate(result, sizes, points)
            self.assertEqual(est["disk_bytes"], 331)
            self.assertFalse(est["fits"]["disk_bytes"])
            self.assertFalse(est["long_run_may_be_proposed"])

    def test_projection(self):
        self.swap(b9, "LARGEST_OBJECT_BYTES", 0)
        result = {
            "index_bytes": 1,
            "object_bytes": 1,
            "blocks": {"read_pairs": 4},
            "cost": self.cost,
        }
        sizes = {"output.bus": 1, "sorted.bus": 1}
        points = [(i / 10, 60) for i in range(10, 41)]
        stages_used = self.cost["stages"]
        stages_used["whole_stream"]["seconds"] = 10**5
        ok = b9.estimate(result, sizes, points)
        self.assertTrue(ok["long_run_may_be_proposed"])
        self.assertFalse(ok["full_count_may_be_proposed"])
        self.assertNotIn("library", ok)
        trace = ok["memory_while_streaming"]
        self.assertEqual((trace["points"], trace["highest"]), (31, 60))
        self.assertIn("bytes_per_million_pairs", trace)
        sparse = b9.estimate(result, sizes, points[:4])
        self.assertEqual(sparse["memory_while_streaming"]["points"], 4)
        self.assertFalse(sparse["memory_growth_measured"])
        self.assertFalse(sparse["long_run_may_be_proposed"])
        for stage, field, value, limit in (
            ("verify", "seconds", (4.8 * 3600 + 1) / 10 - 5, "hours"),
            ("join", "disk_bytes", 1_120_000_000, "disk_bytes"),
            ("join", "memory_bytes", 1_300_000_000, "memory_bytes"),
        ):
            with self.subTest(limit=limit), patch.dict(stages_used[stage], {field: value}):
                est = b9.estimate(result, sizes, points)
                self.assertFalse(est["fits"][limit])
                self.assertFalse(est["long_run_may_be_proposed"])
                if limit == "hours":
                    self.assertEqual(est["hours"], 4.8)


if __name__ == "__main__":
    unittest.main()
