"""Advisory pre-acquisition check of a candidate metadata card (SPEC_PREACQ_CHECK.md).
Reads only the card JSON. Exit 0 unless --strict (exit 1 on FAIL or UNKNOWN)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from power import mean_power, rho_power  # noqa: E402

PASS, FAIL, UNKNOWN = "PASS", "FAIL", "UNKNOWN"
DEFAULT_SPLIT = {"train": 0.4, "A": 0.2, "B": 0.2, "C": 0.2}
MIN_ELIGIBLE, MIN_POWER_, MIN_SIDE = 75, 0.8, 30


def _miss(v):
    return v is None


NOVELTY = ("unchecked", "novel", "not_found", "partly", "published")


def parse_look(look):
    """Return (set of partitions, error or None)."""
    if look is None:
        look = "A+B"
    if not isinstance(look, str):
        return None, f"look {look!r} invalid"
    toks = look.split("+")
    if any(t not in ("A", "B", "C") for t in toks):
        return None, f"look {look!r} has an unknown token"
    if len(set(toks)) != len(toks):
        return None, f"look {look!r} has duplicates"
    return set(toks), None


def split_error(split):
    if not isinstance(split, dict) or set(split) != {"train", "A", "B", "C"}:
        return "split keys must be train/A/B/C"
    if any(not _num(v) or not 0 <= v <= 1 for v in split.values()):
        return "split fractions must be numbers in [0,1]"
    if split["train"] <= 0:
        return "train fraction must be > 0"
    if any(split[p] <= 0 for p in "ABC"):
        return "A, B and C fractions must be > 0 (a reserve must stay sealed)"
    if abs(sum(split.values()) - 1.0) > 1e-9:
        return f"split sums to {sum(split.values())}"
    return None


def get_split(card):
    return card["split"] if "split" in card else DEFAULT_SPLIT


BOOLS = ("unit_independent", "endpoint_from_tree", "invariant_lineage", "variation_beyond_lineage_shown",
         "comparison_arms", "public_files_verified", "sample_map", "binary_split")


def bad_bools(card):
    return [k for k in BOOLS if card.get(k) is not None and not isinstance(card[k], bool)]


def look_units(card):
    split = get_split(card)
    parts, err = parse_look(card.get("look"))
    n = card.get("eligible_units")
    if _miss(n) or err or split_error(split):
        return None
    return math.floor(n * sum(split[p] for p in parts) + 1e-9)


def n_required(power_fn, cap=1_000_000):
    """Smallest n with power_fn(n) >= MIN_POWER_ (binary search; power is monotone in n)."""
    if power_fn(cap) < MIN_POWER_:
        return None
    lo, hi = 4, cap
    while lo < hi:
        mid = (lo + hi) // 2
        if power_fn(mid) >= MIN_POWER_:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


RULES = {
    "eligible_units": _int, "units_per_arm_min": _int, "binary_split_min_side": _int,
    "r_min": lambda v: _num(v) and 0 < v < 1, "shrink": lambda v: _num(v) and 0 < v <= 1,
    "effect": _num, "sd": lambda v: _num(v) and v > 0,
    "train_effect": lambda v: _num(v) and v > 0, "mde80": lambda v: _num(v) and v > 0,
}


def invalid_values(card):
    return [k for k, ok in RULES.items() if card.get(k) is not None and not ok(card[k])]


def arms_error(arms, lu):
    if not isinstance(arms, list) or len(arms) < 2 or any(
            not isinstance(a, int) or isinstance(a, bool) or a < 1 for a in arms):
        return "arm_units must be a list of >=2 ints each >= 1"
    if lu is not None and sum(arms) > lu:
        return f"arm_units sum {sum(arms)} exceeds look_units {lu}"
    return None


def run_checks(card):
    bad = invalid_values(card)
    if bad:  # invalid fields are treated as unknown downstream; the FAIL below keeps the verdict FAIL
        card = {k: (None if k in bad else v) for k, v in card.items()}
        for k in bad:
            card.setdefault(k, None)
        out, lu, pw = _run_checks(card)
        out.insert(0, ("values", FAIL, f"invalid value for {', '.join(bad)}"))
        return out, lu, pw
    return _run_checks(card)


def _run_checks(card):
    out = []
    add = lambda name, v, why: out.append((name, v, why))  # noqa: E731
    g = card.get

    bb = bad_bools(card)
    if bb:
        add("types", FAIL, f"invalid type for {', '.join(bb)} (need true/false)")
    # 1 scope
    if g("unit_independent") is False:
        add("scope", FAIL, "unit not independent")
    elif not g("claim") or not g("unit") or g("unit_independent") is None:
        add("scope", UNKNOWN, "claim, unit or unit_independent missing")
    else:
        add("scope", PASS, "claim and unit present")
    # 2 novelty
    nov = g("novelty")
    if nov is not None and nov not in NOVELTY:
        add("novelty", FAIL, f"novelty {nov!r} invalid")
    elif nov == "published":
        add("novelty", FAIL, "published")
    elif nov in (None, "unchecked"):
        add("novelty", UNKNOWN, "novelty not checked")
    else:
        add("novelty", PASS, f"novelty {nov}")
    # 3 availability
    pf, sm = g("public_files_verified"), g("sample_map")
    if pf is False or sm is False:
        add("availability", FAIL, "files or sample map not available")
    elif pf is True and sm is True:
        add("availability", PASS, "files verified, sample map present")
    else:
        add("availability", UNKNOWN, "files/sample map unverified")
    # 4 endpoint
    et, inv, var = g("endpoint_from_tree"), g("invariant_lineage"), g("variation_beyond_lineage_shown")
    if et is True:
        add("endpoint", FAIL, "endpoint derived from the tree")
    elif inv is True and var is not True:
        add("endpoint", FAIL, "invariant lineage, variation beyond lineage not shown")
    elif _miss(et) or _miss(inv):
        add("endpoint", UNKNOWN, "endpoint_from_tree or invariant_lineage missing")
    else:
        add("endpoint", PASS, "endpoint not from tree, lineage not blocking")
    # 5 replication (H22)
    ca = g("comparison_arms")
    if ca is True:
        u = g("units_per_arm_min")
        if _miss(u):
            add("replication", UNKNOWN, "units_per_arm_min missing")
        elif u < 3:
            add("replication", FAIL, f"units per arm {u} < 3")
        else:
            add("replication", PASS, f"units per arm {u}")
    elif ca is False:
        add("replication", PASS, "no treatment comparison")
    else:
        add("replication", UNKNOWN, "comparison_arms missing")
    # 5b arm_units (any comparison card)
    if ca is True and g("arm_units") is None:
        add("arms", UNKNOWN, "arm_units missing")
    elif g("arm_units") is not None and ca is True:
        e = arms_error(g("arm_units"), look_units(card))
        add("arms", FAIL if e else PASS, e or "arm_units ok")
    # 6 look arithmetic (H13)
    split = get_split(card)
    look = g("look") or "A+B"
    n = g("eligible_units")
    lu = look_units(card)
    parts, lerr = parse_look(look)
    serr = split_error(split)
    if serr:
        add("look", FAIL, serr)
    elif lerr:
        add("look", FAIL, lerr)
    elif parts == {"A", "B", "C"}:
        add("look", FAIL, "look covers A+B+C: no sealed partition")
    elif _miss(n):
        add("look", UNKNOWN, "eligible_units missing")
    elif any(math.floor(n * split[p] + 1e-9) < 1 for p in split):
        add("look", FAIL, f"a partition has zero units at eligible_units {n}")
    elif n < MIN_ELIGIBLE:
        add("look", FAIL, f"eligible_units {n} < {MIN_ELIGIBLE} (S0 minimum); look_units={lu}")
    else:
        add("look", PASS, f"look_units={lu}")
    # 7 power (decision 18: r_min is pre-shrink, test target is r_min*shrink)
    kind = g("effect_kind")
    pw = None
    if "r_min" in card and g("r_min") is None and kind == "rho" or "shrink" in card and g("shrink") is None:
        add("power", UNKNOWN, "r_min or shrink explicitly null")
    elif lu is None or kind is None:
        add("power", UNKNOWN, "look_units or effect_kind missing")
    elif g("shrink", 0.5) != 0.5 or g("r_min", 0.25) > 0.25:
        add("power", FAIL, "decision-18 override: shrink must be 0.5 and r_min <= 0.25")
    elif kind == "rho" and g("r_min", 0.25) * g("shrink", 0.5) >= 1:
        add("power", FAIL, "r_min*shrink >= 1")
    elif kind == "rho":
        r = g("r_min", 0.25) * g("shrink", 0.5)
        try:
            pw = rho_power(r, lu)
            nreq = n_required(lambda n: rho_power(r, n))
            add("power", PASS if pw >= MIN_POWER_ else FAIL,
                f"rho_power({r}, {lu})={pw:.3f}, need >=0.8; n_required={nreq}")
        except Exception as e:  # noqa: BLE001
            pw = None
            add("power", FAIL, f"power error: {e}")
    elif kind == "mean":
        eff, sd, sh = g("effect"), g("sd"), g("shrink", 0.5)
        arms = g("arm_units")
        if _miss(eff) or _miss(sd) or lu < 2:
            add("power", UNKNOWN, "effect or sd missing")
        elif arms is None:
            add("power", UNKNOWN, "arm_units missing")
        elif arms_error(arms, lu):
            add("power", FAIL, arms_error(arms, lu))
        else:
            try:
                tot = sum(arms)
                pw = mean_power(eff * sh, sd, {i: a for i, a in enumerate(arms)})
                nreq = n_required(lambda n: mean_power(eff * sh, sd, {i: n * a / tot for i, a in enumerate(arms)}))
                add("power", PASS if pw >= MIN_POWER_ else FAIL,
                    f"mean_power={pw:.3f} (effect*{sh}), need >=0.8; n_required={nreq}")
            except Exception as e:  # noqa: BLE001
                pw = None
                add("power", FAIL, f"power error: {e}")
    else:
        add("power", UNKNOWN, f"effect_kind {kind!r} unknown")
    # 8 information
    b = g("binary_split_min_side")
    bs = g("binary_split")
    if bs is False:
        add("information", PASS, "no binary split")
    elif bs is None:
        add("information", UNKNOWN, "binary_split missing")
    elif b is None:
        add("information", UNKNOWN, "binary split, min side missing")
    elif lu is not None and b > lu / 2:
        add("information", FAIL, f"min side {b} exceeds look_units/2 = {lu / 2}")
    elif b < MIN_SIDE:
        add("information", FAIL, f"min side {b} < {MIN_SIDE}")
    else:
        add("information", PASS, f"min side {b}")
    # 9 H26
    te, md = g("train_effect"), g("mde80")
    if _miss(te) or _miss(md):
        add("H26", UNKNOWN, "train_effect or mde80 missing")
    elif md <= 0.5 * te:
        add("H26", PASS, f"mde80 {md} <= 0.5*train_effect {te}")
    else:
        add("H26", FAIL, f"mde80 {md} > 0.5*train_effect {te}")
    return out, lu, pw


def verdict(checks):
    vs = [c[1] for c in checks]
    return FAIL if FAIL in vs else UNKNOWN if UNKNOWN in vs else PASS


def evaluate(card):
    checks, lu, pw = run_checks(card)
    return {"id": card.get("id"), "verdict": verdict(checks), "look_units": lu, "power": pw,
            "n_required": next((int(c[2].split("n_required=")[1]) for c in checks
                                if c[0] == "power" and "n_required=" in c[2] and not c[2].endswith("None")), None),
            "checks": [{"check": a, "result": b, "reason": c} for a, b, c in checks]}


def selftest():
    here = os.path.dirname(os.path.abspath(__file__))
    cases = json.load(open(os.path.join(here, "preacq_cases.json"), encoding="utf-8"))
    bad = 0
    for c in cases:
        exp = c["expected"]
        r = evaluate(c["card"])
        ok = r["verdict"] == exp
        bad += not ok
        print(f"{c['card']['id']}: {r['verdict']} (expected {exp}) look_units={r['look_units']} power={r['power']} n_required={r['n_required']} {'ok' if ok else 'MISMATCH'}")
    assert look_units({"eligible_units": 1107, "look": "A+B"}) == 442
    print("split arithmetic 1107 -> 442 ok")
    print(f"selftest {'PASS' if not bad else 'FAIL'} ({len(cases) - bad}/{len(cases)})")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("card", nargs="?")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(1 if selftest() else 0)
    if not a.card:
        ap.error("card required")
    d = json.load(open(a.card, encoding="utf-8"))
    results = [evaluate(c) for c in (d if isinstance(d, list) else [d])]
    if a.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(f"[{r['id']}] {r['verdict']}  look_units={r['look_units']}")
            for c in r["checks"]:
                print(f"  {c['result']:7s} {c['check']}: {c['reason']}")
    if a.strict and any(r["verdict"] != PASS for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
