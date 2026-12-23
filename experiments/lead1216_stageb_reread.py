"""LEAD-1216-B5b: one repeat of the read check for E80temporal, then the final layout of the 26 libraries.

Uses the registered lead1216_stageb_layout.py unchanged. Steps: selftest | read OUT | final OUT. Totals only are printed or saved.
"""
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lead1216_stageb_layout as lay  # noqa: E402

LAYOUT_SHA = "60966deee1a9011ed9bbe1f36f118437d215cf09c5ffd69a07f69a1430e4fc44"
LIB = "E80temporal"


def logged(get, log):
    def inner(url, first, last, size):
        row = {"bytes_requested": last - first + 1, "error": None}
        log.append(row)
        try:
            return get(url, first, last, size)
        except Exception as e:
            row["error"] = type(e).__name__
            row["detail"] = str(e)[:200]
            raise
    return inner


def reread(get=lay.get_range):
    log = []
    try:
        res = lay.look(LIB, None, get=logged(get, log))
    except Exception as e:  # not handled by the registered script: recorded, not retried
        res = {"call": f"unresolved: {type(e).__name__}"}
    return {"library": LIB, "result": res, "requests": log}


def settle(listed, read):
    """Amendment 8, layout resolution: the registered rule first, then the 26-base rule."""
    a, b = listed["call"], read["call"]
    if a == b and a in ("V2", "V3"):
        return a
    s = listed["share"]
    whole = read.get("records") == lay.N and read.get("min_length") == read.get("max_length") == 26
    return "V2" if s["V2"] >= 0.90 and s["V3"] < 0.50 and whole else "stop"


def final(lists, reads, again):
    if set(lists) != set(lay.RUNS) or set(reads) != set(lay.RUNS) or again["library"] != LIB:
        raise ValueError("not the 26 libraries")
    reads = reads | {LIB: again["result"]}
    got = {k: settle(lists[k], reads[k]) for k in lay.RUNS}
    return {"verdict": "stop" if "stop" in got.values() else "pass", "layout": got}


def selftest():
    v2, v3 = {"call": "V2", "share": {"V2": 1.0, "V3": 0.1}}, {"call": "V3", "share": {"V2": 0.01, "V3": 1.0}}
    short = {"call": "documentation needed", "records": lay.N, "min_length": 26, "max_length": 26}
    assert settle(v2, short) == "V2" and settle(v3, {"call": "V3"}) == "V3"
    assert settle(v3, short) == "stop" and settle(v2, {"call": "V3"}) == "stop"
    assert settle(v2, short | {"min_length": 25}) == "stop" and settle(v2, short | {"max_length": 27}) == "stop"
    assert settle(v2, short | {"records": lay.N - 1}) == "stop" and settle(v2, {"call": "unresolved: x"}) == "stop"
    assert settle({"call": "unclear", "share": {"V2": 0.89, "V3": 0.1}}, short) == "stop"

    def dead(*a):
        raise TimeoutError("down")

    r = reread(dead)
    assert r["result"]["call"].startswith("unresolved") and {q["error"] for q in r["requests"]} == {"TimeoutError"}
    assert sum(q["bytes_requested"] for q in r["requests"]) <= lay.CAP

    def odd(*a):
        raise RuntimeError("odd")

    assert reread(odd)["result"]["call"] == "unresolved: RuntimeError"
    ls, rs = {k: v3 for k in lay.RUNS} | {LIB: v2}, {k: {"call": "V3"} for k in lay.RUNS}
    assert final(ls, rs, {"library": LIB, "result": short})["verdict"] == "pass"
    assert final(ls, rs, r)["verdict"] == "stop"
    print("selftest ok")


def main(step, out):
    if hashlib.sha256((HERE / "lead1216_stageb_layout.py").read_bytes()).hexdigest() != LAYOUT_SHA:
        raise SystemExit("the registered script changed")
    out = pathlib.Path(out)

    def load(n):
        return json.loads((out / f"{n}.json").read_text())

    if step == "read":
        res, name = reread(), "reread"
    else:
        res, name = final(load("lists")["libraries"], load("reads")["libraries"], load("reread")), "final"
    res = {"script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()} | res
    with open(out / f"{name}.json", "x", encoding="ascii", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main(*sys.argv[1:])
