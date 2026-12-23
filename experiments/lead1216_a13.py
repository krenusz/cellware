"""Synthetic A13. Run python lead1216_a13.py followed by one line below.

pilot-n2 LAYOUT OUTDIR
calibrate LAYOUT OUTDIR ARM START STOP
freeze LAYOUT OUTDIR
validate LAYOUT OUTDIR CUTOFF_SHA256 ARM START STOP
summarise-validation LAYOUT OUTDIR CUTOFF_SHA256
power-pilot LAYOUT OUTDIR CUTOFF_SHA256 VALIDATION_SHA256 J
power LAYOUT OUTDIR CUTOFF_SHA256 VALIDATION_SHA256 J START STOP
summarise-power LAYOUT OUTDIR CUTOFF_SHA256 VALIDATION_SHA256

Exclusive STOP, aligned blocks of 100. Keep prerequisites in OUTDIR.
Use file hashes printed by freeze and summarise-validation.
"""

import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lead1216_a12 as a12  # noqa: E402
import lead1216_core as lc  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import beta  # noqa: E402

NULLS = [f"N{i}" for i in range(7)]
GRID = [0.5, 0.75, 1.0, 1.125, 1.25, 1.5, 2.0]
BASE = {
    "pilot-n2": 28261216,
    "calibrate": 29261216,
    "validate": 30261216,
    "power-pilot": 31261216,
    "power": 32261216,
}
SIZE = dict(zip(BASE, [50, 4000, 6000, 50, 1000], strict=True))
WINDOW = dict(sweeps=4200, burn=200, prod=200, ref0=3701, pseudo=list(range(401, 1200, 10)))
CONFIG = dict(parent=a12.CONFIG, grid=GRID, window=WINDOW, offset=10, fold_seed=0, block=100)
OLD = Path(__file__).parent / "results_lead1216/a12"
K = 3841


def require(ok, reason):
    if not ok:
        raise ValueError("refused: " + reason)


def seed(step, arm, i):
    require(0 <= i < SIZE[step], "set outside phase")
    if step == "pilot-n2":
        require(arm == "N2", "wrong pilot arm")
        j = 0
    elif step.startswith("power"):
        j = int(arm)
        require(0 <= j < len(GRID) and str(j) == arm, "invalid grid index")
    else:
        j = NULLS.index(arm)
    return BASE[step] + 10000 * j + i


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def header(lay):
    require(lay.sha == a12.LAYOUT_SHA256 and a12.LAM == 1, "layout or penalty mismatch")
    code = hashlib.sha256()
    for name in (__file__, a12.__file__, lc.__file__):
        code.update(Path(name).read_bytes().replace(b"\r\n", b"\n"))
    return dict(
        layout_sha256=lay.sha,
        code_sha256=code.hexdigest(),
        config_sha256=digest(CONFIG),
        seeds_sha256=digest([BASE, SIZE, 10000, NULLS, GRID]),
    )


def encode(x):
    if isinstance(x, dict):
        return {k: encode(v) for k, v in x.items()}
    if isinstance(x, list):
        return [encode(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def save(path, head, **values):
    data = encode(dict(head, filename=path.name, **values))
    data["sha256"] = digest(data)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as out:
        tmp = Path(out.name)
        try:
            out.write(json.dumps(data, allow_nan=False).encode())
            out.flush()
            os.fsync(out.fileno())
        finally:
            out.close()
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(paths):
    return [dict(filename=p.name, sha256=file_sha(p)) for p in paths]


def read(path, head, pin=None):
    raw = path.read_bytes()
    if pin is not None:
        require(hashlib.sha256(raw).hexdigest() == pin, f"{path.name} file digest mismatch")
    data = json.loads(raw)
    checksum = data.pop("sha256", None)
    require(checksum == digest(data), f"{path.name} checksum mismatch")
    require(data.get("filename") == path.name, "foreign filename")
    for k, v in head.items():
        require(data.get(k) == v, f"{path.name} mismatched {k}")
    return dict(data, sha256=checksum)


def check_inputs(data, step, known):
    """Recorded inputs are exactly the expected files, in order, with the known digests."""
    head = (
        [f"pilot_{a}.json" for a in NULLS]
        if step == "calibrate"
        else ["cutoff.json", "pilot_N2.json"]
    )
    names = head + [f"{step}_{a}_{b}.json" for a in NULLS for b in range(0, SIZE[step], 100)]
    got = data.get("inputs")
    require(type(got) is list and [x.get("filename") for x in got] == names, "input manifest names")
    require(
        all(
            type(x.get("sha256")) is str and re.fullmatch("[0-9a-f]{64}", x["sha256"]) for x in got
        ),
        "input digest format",
    )
    have = {x["filename"]: x["sha256"] for x in got}
    require(all(have[k] == v for k, v in known.items()), "input digest mismatch")


def generator(arm):
    if arm in NULLS:
        return patch.dict(a12.ARMS, {})
    return patch.dict(a12.ARMS, {arm: dict(a12.ARMS["N1"], W=GRID[int(arm)])})


class LongPilot(lc.PilotSet):
    def __init__(self, m, S):
        super().__init__(m, S, **WINDOW)


def pilot_one(args):
    lay, arm, s = args
    with generator(arm), patch.object(lc, "PilotSet", LongPilot):
        return a12.pilot_set(lay, arm, s)


def analyse(lay, lab):
    cl = lc.Clones(lay.cc, lab, lay.X, a12.K0)
    absent = []
    try:
        g = a12.gains(cl, lay.animal, 10, "animal", lc.folds(np.arange(cl.nc), 5, 0), absent)
        r = lc.g_test(g)
        if all(math.isfinite(r[k]) for k in ("G", "t", "p")):
            return dict(r, failed=False, absent=absent)
        raise a12.FoldProblem("nonfinite test statistic")
    except (RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        if (
            isinstance(exc, RuntimeError)
            and not isinstance(exc, a12.FoldProblem)
            and not str(exc).startswith("pseudo-likelihood fit did not converge:")
        ):
            raise
        return dict(failed=True, absent=absent, why=str(exc)[:160])


def score(args):
    lay, step, arm, i = args
    s = seed(step, arm, i)
    with generator(arm):
        lab = a12.simulate(lay, arm, s)
    return dict(analyse(lay, lab), set=i, seed=s)


def reject(r, c):
    return not r["failed"] and r["G"] > 0 and r["t"] > c


def quantile(values, permille):
    n = len(values)
    return sorted(values)[min(n, ((n + 1) * permille + 999) // 1000) - 1] if n else None


def calibration(rows):
    require(len(rows) == 4000, "expected 4000 calibration rows")
    good = [r for r in rows if not r["failed"]]
    scores = [r["t"] if r["G"] > 0 else -math.inf for r in good] + [math.inf] * (4000 - len(good))
    c = sorted(scores)[K - 1]
    q = {
        str(p / 10): quantile([r["t"] for r in good], p)
        for p in (10, 50, 250, 500, 750, 900, 950, 960, 975, 990)
    }
    return dict(
        c=c,
        failed=4000 - len(good),
        valid=len(good),
        quantiles_pct=q,
        median_t=q["50.0"],
        positive=sum(r["G"] > 0 for r in good) / len(good) if good else None,
        passed=math.isfinite(c) and len(good) >= 3960,
    )


def freeze(groups):
    arms = {a: calibration(groups[a]) for a in NULLS}
    c = max(0, *(v["c"] for v in arms.values()))
    for a, v in arms.items():
        x = sum(reject(r, c) for r in groups[a])
        v.update(rate=x / 4000, rate_with_failures=(x + v["failed"]) / 4000)
    return dict(arms=arms, cutoff=c, k=K, passed=all(v["passed"] for v in arms.values()))


def impossible(rows, c):
    f = sum(r["failed"] for r in rows)
    return f > 60 or f + sum(reject(r, c) for r in rows) > 271


def report(rows, c, power=False):
    n = len(rows)
    good = [r for r in rows if not r["failed"]]
    f = n - len(good)
    x = sum(reject(r, c) for r in good) + (0 if power else f)
    rate = x / n if n else None
    d = dict(n=n, x=x, failed=f, rate=rate, mcse=math.sqrt(rate * (1 - rate) / n) if n else None)

    def upper(p):
        return float(beta.ppf(p, x + 1, n - x)) if x < n else 1.0

    def lower(p):
        return float(beta.ppf(p, x, n - x + 1)) if x else 0.0

    if not power:
        u = upper(0.95)
        return dict(
            d,
            upper=u,
            bound_ok=u <= 0.05,
            failures_ok=f <= 60,
            passed=n == 6000 and u <= 0.05 and f <= 60,
        )
    for k in ("G", "t"):
        d["median_" + k] = float(np.median([r[k] for r in good])) if good else None
    return dict(
        d,
        interval=[lower(0.025), upper(0.975)],
        lower=lower(0.05),
        passed=n == 1000 and f <= 10,
        theoretical=sum(r["p"] < 0.05 and r["G"] > 0 for r in good) / n if n else None,
    )


def power_map(points):
    valid = [i for i, v in enumerate(points) if v["passed"]]
    complete = len(valid) == len(GRID)

    def minimum(key):
        if not complete:
            return "unresolved"
        return next(
            (GRID[i] for i in valid if points[i][key] >= 0.8), "80% not reached on the tested grid"
        )

    drops = [
        [GRID[i], GRID[j]]
        for i, j in zip(valid, valid[1:], strict=False)
        if points[i]["rate"] > points[j]["rate"]
    ]
    return dict(
        grid=GRID,
        points=points,
        complete=complete,
        s80=minimum("rate"),
        lower80=minimum("lower"),
        decreases=drops,
    )


def pilot_path(root, arm):
    return root / f"pilot_{arm}.json"


def gate(root, h, arm):
    if arm in NULLS and arm != "N2":
        d = a12.load(
            str(pilot_path(OLD, arm)),
            dict(layout_sha256=h["layout_sha256"], config=a12.CONFIG, code_sha256=a12.core_sha()),
            "pilot",
        )
    else:
        d = read(pilot_path(root, arm), h)
        phase = "pilot-n2" if arm == "N2" else "power-pilot"
        require(d["seeds"] == [seed(phase, arm, i) for i in range(50)], "pilot seed mismatch")
    require(d["arm"] == arm, "pilot arm mismatch")
    return all(d["gate"][key] is True for key in ("pass", "check1_pass", "check2_pass"))


def check_rows(rows, step, arm, start):
    require(len(rows) == 100, "incomplete block")
    for i, r in enumerate(rows, start):
        require(
            r["set"] == i and r["seed"] == seed(step, arm, i) and type(r["failed"]) is bool,
            "invalid set, seed or failure flag",
        )
        if not r["failed"]:
            require(all(math.isfinite(r[k]) for k in ("G", "t", "p")), "nonfinite statistic")


def pilot_file(root, a):
    return pilot_path(OLD if a in NULLS and a != "N2" else root, a)


def block_path(root, step, a, b):
    return root / f"{step}_{a}_{b}.json"


def parts(root, h, step):
    result = {}
    for path in root.glob(f"{step}_*.json"):
        d = read(path, h)
        a, b = d["arm"], d["start"]
        require(
            type(b) is int
            and b % 100 == 0
            and b >= 0
            and path == block_path(root, step, a, b)
            and (a, b) not in result,
            "invalid or duplicate block",
        )
        check_rows(d["rows"], step, a, b)
        if step != "validate":
            require(
                d["pilot_sha256"] == file_sha(pilot_file(root, a)), f"{a} pilot digest mismatch"
            )
        result[a, b] = d["rows"]
    return result


def collect(data, step, arm):
    rows = []
    for b in range(0, SIZE[step], 100):
        require((arm, b) in data, f"missing block {arm} {b}")
        rows.extend(data[arm, b])
    return rows


def prefix(data, a, c):
    rows = []
    for b in sorted(b for arm, b in data if arm == a):
        require(not impossible(rows, c), f"{a} block after stop")
        if b != len(rows):
            return rows, True
        rows.extend(data[a, b])
    return rows, False


def validation_report(data, c):
    arms = {}
    for a in NULLS:
        rows, gap = prefix(data, a, c)
        require(not gap, f"gap in {a} after set {len(rows)}")
        r = report(rows, c)
        stopped = impossible(rows, c)
        status = (
            "failed"
            if stopped
            else "passed"
            if r["passed"]
            else "incomplete"
            if rows
            else "not run"
        )
        arms[a] = dict(r, status=status)
    if not any(v["status"] == "failed" for v in arms.values()):
        for a, v in arms.items():
            require(v["passed"], f"missing arm or incomplete: {a} at {v['n']}")
    return arms


def run_range(root, h, lay, step, a, start, stop, c):
    require(
        0 <= start < stop <= SIZE[step] and start % 100 == stop % 100 == 0,
        "invalid block boundaries",
    )
    current = parts(root, h, step)
    require(all((a, b) not in current for b in range(start, stop, 100)), "overlapping range")
    rows = []
    if step == "validate":
        for arm in NULLS:
            prior, gap = prefix(current, arm, c)
            require(not gap, f"gap in {arm}")
            if arm == a:
                require(not impossible(prior, c), f"{a} already stopped")
                require(len(prior) == start, f"missing prefix for {a}")
                rows = prior
    else:
        h = dict(h, pilot_sha256=file_sha(pilot_file(root, a)))
    for b in range(start, stop, 100):
        block = a12.pmap(score, [(lay, step, a, i) for i in range(b, b + 100)])
        check_rows(block, step, a, b)
        save(block_path(root, step, a, b), h, arm=a, start=b, rows=block)
        print(step, a, b + 100, flush=True)
        rows.extend(block)
        if step == "validate" and impossible(rows, c):
            break


def main(argv):
    step, path, folder, *args = argv
    lay = a12.Layout(path)
    h = header(lay)
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    cutoff = root / "cutoff.json"
    validation = root / "validation.json"
    c = 0.0
    if step != "pilot-n2":
        require(gate(root, h, "N2"), "N2 pilot failed")
        h = dict(h, n2_sha256=file_sha(pilot_path(root, "N2")))
    if step not in ("pilot-n2", "calibrate", "freeze"):
        require(bool(args), "missing cutoff digest")
        pin = args.pop(0)
        frozen = read(cutoff, h, pin)
        require(frozen["passed"] and math.isfinite(frozen["cutoff"]), "failed calibration")
        known = {f"pilot_{a}.json": file_sha(pilot_file(root, a)) for a in NULLS}
        check_inputs(frozen, "calibrate", known)
        c = frozen["cutoff"]
        h = dict(h, cutoff_sha256=pin)
    if "power" in step:
        require(bool(args), "missing validation digest")
        pin = args.pop(0)
        v = read(validation, h, pin)
        require(v["passed"], "validation failed")
        known = {"cutoff.json": h["cutoff_sha256"], "pilot_N2.json": h["n2_sha256"]}
        check_inputs(v, "validate", known)
        h = dict(h, validation_sha256=pin)
    if step in ("pilot-n2", "power-pilot"):
        a = "N2" if step == "pilot-n2" else args[0]
        out = pilot_path(root, a)
        require(not out.exists(), "pilot already exists")
        seeds = [seed(step, a, i) for i in range(50)]
        ps = a12.pmap(pilot_one, [(lay, a, s) for s in seeds])
        g = lc.pilot_gate(
            ps, lc.label_total_mask(lc.Design(a12.K0, lay.X.shape[1]), len(a12.CELLS))
        )
        save(out, h, arm=a, seeds=seeds, gate=g)
    elif step in ("calibrate", "validate", "power"):
        a, left, right = args
        seed(step, a, 0)
        if step != "validate" and a != "N2":
            require(gate(root, h, a), f"{a} pilot failed")
        require(
            not {"calibrate": cutoff, "validate": validation, "power": root / "power.json"}[
                step
            ].exists(),
            "phase already closed",
        )
        run_range(root, h, lay, step, a, int(left), int(right), c)
    elif step == "freeze":
        for a in NULLS:
            if a != "N2":
                require(gate(root, h, a), f"{a} pilot failed")
        data = parts(root, h, "calibrate")
        paths = [pilot_file(root, a) for a in NULLS] + [
            block_path(root, "calibrate", *k) for k in sorted(data)
        ]
        save(
            cutoff,
            h,
            inputs=manifest(paths),
            **freeze({a: collect(data, "calibrate", a) for a in NULLS}),
        )
        print(file_sha(cutoff))
    elif step == "summarise-validation":
        data = parts(root, h, "validate")
        arms = validation_report(data, c)
        paths = [cutoff, pilot_path(root, "N2")] + [
            block_path(root, "validate", *k) for k in sorted(data)
        ]
        save(
            validation,
            h,
            inputs=manifest(paths),
            arms=arms,
            passed=all(v["passed"] for v in arms.values()),
        )
        print(json.dumps(arms))
        print(file_sha(validation))
    elif step == "summarise-power":
        data = parts(root, h, "power")
        points = []
        paths = [cutoff, validation, pilot_path(root, "N2")]
        for a in map(str, range(7)):
            passed = gate(root, h, a)
            paths.append(pilot_path(root, a))
            if not passed:
                require(not any(k[0] == a for k in data), "blocks after failed power pilot")
            rows = collect(data, "power", a) if passed else []
            points.append(dict(report(rows, c, True), pilot_pass=passed))
        summary = power_map(points)
        paths.extend(block_path(root, "power", *k) for k in sorted(data))
        save(root / "power.json", h, inputs=manifest(paths), **summary)
        print(json.dumps(summary))
    else:
        raise ValueError("unknown step")


if __name__ == "__main__":
    main(sys.argv[1:])
