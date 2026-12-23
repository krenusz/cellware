"""Candidate screen (CANDIDATE_PROCEDURE.md, draft 2026-12-22). Advisory, metadata cards only, stdlib + power.py.
  candidate_screen.py cards.json   walk each card through the gates, stop at the first failure, rank the rest
  candidate_screen.py --tally [round]  count what stopped past candidates (candidate_deaths.tsv)
  candidate_screen.py --backtest   confirmed results against the fixed-size bar and the effect-aware bar
  candidate_screen.py --selftest
An answer counts only with its source in card["src"][gate]; otherwise it is UNKNOWN,
pass or fail. SHORTLIST means "worth simulating", not selected and not approved: H26 and a simulated power run still come before any look."""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from power import rho_power, z_power  # noqa: E402
from preacquisition_check import evaluate, run_checks  # noqa: E402

GATES = ("OWN", "FILES", "READOUT", "NOVEL", "UNITS", "RIVAL", "POWER", "ENDER")
CHECK = {
    "OWN": "run dedup.py and coverage_check.py; name the chapter question it answers",
    "FILES": "list the deposit: file names, sizes, sample map, unit ids (no download)",
    "READOUT": "quote the methods. Prediction: early state and later outcome measured separately per unit. "
    "Composition: types of all members of one clone",
    "NOVEL": "read the source abstract and claims, then the H25 searches",
    "UNITS": "count independent units at the planned look, and per arm if arms are compared",
    "RIVAL": "name the simplest dull explanation and the comparison that separates it",
    "POWER": "from used data with the same readout, take the gain over the dull explanation (not the raw effect), "
    "halve it, compute power at the planned look; new data also needs a preacquisition_check card",
    "ENDER": "list the facts that could still end it, cheapest test first, and run those tests",
}
MIN_POWER, SHRINK, MIN_ARM, MIN_SIDE = 0.8, 0.5, 3, 30
BASIS = ("train", "used_same_readout")  # an assumed or published effect is not a basis
FISHER_SD = {"pearson": 1.0, "spearman": 1.03}


def _pos(v, integer=False):
    ok = isinstance(v, int if integer else (int, float)) and not isinstance(v, bool)
    return ok and math.isfinite(v) and v > 0


def power_at_half(card):
    """Power at half the gain over the dull explanation. An approximation; H17 simulation replaces it."""
    n, eff, kind = card.get("look_units"), card.get("effect"), card.get("effect_kind")
    if not _pos(n, True) or not _pos(eff):
        return None
    if kind in FISHER_SD and eff < 1 and n > 3 and card.get("effect_is_partial") is True:
        # a difference between two correlations is not a partial correlation: no power from this formula
        return rho_power(eff * SHRINK, n, fisher_sd=FISHER_SD[kind])
    if kind == "mean" and _pos(card.get("sd")) and card.get("arms_compared"):
        a = card.get("units_per_arm")  # the smaller arm, for both arms
        return z_power(eff * SHRINK, card["sd"] * math.sqrt(2 / a)) if _pos(a, True) else None
    if kind == "mean" and _pos(card.get("sd")):
        return z_power(eff * SHRINK, card["sd"] / math.sqrt(n))
    return None


def _flags(card, good, bad=()):
    vals = [card.get(k) for k in good] + [None if card.get(k) is None else not card[k] for k in bad]
    if any(v is False for v in vals):
        return "FAIL"
    return "PASS" if all(v is True for v in vals) else "UNKNOWN"


def gate(card, g):
    if g == "OWN":
        v = _flags(card, ("in_scope",), ("near_repeat",))
    elif g == "FILES":
        v = _flags(card, ("public_per_unit", "sample_map"))
    elif g == "READOUT":
        v = _flags(card, ("readout_per_unit",), ("outcome_built_from_predictor",))
    elif g == "NOVEL":
        nov = card.get("novelty")
        v = "FAIL" if nov == "published" else "PASS" if nov in ("not_found", "partly") else "UNKNOWN"
    elif g == "UNITS":
        arms, n, side = card.get("arms_compared"), card.get("look_units"), card.get("min_side")
        binary = card.get("binary_outcome")
        known = _pos(n, True) and arms is not None and binary is not None
        v = _flags(card, ("units_independent",))
        v = "UNKNOWN" if v == "PASS" and not known else v
        if arms and v != "FAIL":
            a = card.get("units_per_arm")
            v = "UNKNOWN" if not _pos(a, True) else "FAIL" if a < MIN_ARM else v
        if binary and v != "FAIL":
            v = "UNKNOWN" if not _pos(side, True) else "FAIL" if side < MIN_SIDE else v
    elif g == "RIVAL":
        v = _flags(card, ("rival_separable",))
    elif g == "POWER":
        p = power_at_half(card)
        ok = p is not None and card.get("effect_basis") in BASIS and card.get("effect_over_rival") is True
        v = "UNKNOWN" if not ok else "PASS" if p >= MIN_POWER else "FAIL"
        if card.get("data_in_hand") is not True:  # new data: the existing pre-download rules (H13, decision 18) hold
            pre = evaluate(card["preacq"])["verdict"] if card.get("preacq") else "UNKNOWN"
            v = "FAIL" if "FAIL" in (v, pre) else "UNKNOWN" if "UNKNOWN" in (v, pre) else "PASS"
    else:
        en = card.get("enders")
        v = "UNKNOWN"
        if en:  # an empty list means nobody looked
            st = [e.get("status") for e in en]
            v = "FAIL" if "failed" in st else "PASS" if all(s == "cleared" for s in st) else "UNKNOWN"
    if not (card.get("src") or {}).get(g):
        return "UNKNOWN"
    return v


def fetch(card):
    """May new data be fetched? Size rule and pre-download checks without H26 (H26 needs a used-data effect and belongs
    to selection), then the QS7-P1 simulation (card["acq_sim"], sourced). Says nothing about selection or a look."""
    if card.get("data_in_hand") is True:
        return "IN HAND"
    src, floor = card.get("src") or {}, "UNKNOWN"
    if card.get("preacq") and src.get("UNITS"):  # decision 18 applies whatever effect kind the card itself uses
        rho = dict(card["preacq"], effect_kind="rho", r_min=0.25, shrink=0.5)
        floor = next((c[1] for c in run_checks(rho)[0] if c[0] == "power"), "UNKNOWN")
    pre = [c[1] for c in run_checks(card["preacq"])[0] if c[0] != "H26"] if card.get("preacq") else ["UNKNOWN"]
    sim = card.get("acq_sim") if src.get("ACQ_SIM") else None
    vs = pre + [floor, sim if sim in ("PASS", "FAIL") else "UNKNOWN"]
    return "NO" if "FAIL" in vs else "UNKNOWN" if "UNKNOWN" in vs else "OK"


def screen(card):
    """A FAIL at any gate stops the card. Otherwise the first UNKNOWN is the next check. Never UNKNOWN -> PASS."""
    res = {g: gate(card, g) for g in GATES}
    fail = next((g for g in GATES if res[g] == "FAIL"), None)
    unk = [g for g in GATES if res[g] == "UNKNOWN"]
    verdict = "STOP" if fail else "CHECK" if unk else "SHORTLIST"
    nxt = fail or (unk[0] if unk else None)
    return {"id": card["id"], "verdict": verdict, "at": nxt, "unknown": len(unk), "power": power_at_half(card),
            "value": card.get("value", 0), "fetch": fetch(card), "todo": None if fail or not unk else CHECK[nxt], "gates": res}


def rank(rows):
    order = {"SHORTLIST": 0, "CHECK": 1, "STOP": 2}
    return sorted(rows, key=lambda r: (order[r["verdict"]], -r["value"], r["unknown"], -(r["power"] or 0), r["id"]))


def tally(rows):
    known = [r for r in rows if r["gate"] != "UNKNOWN"]
    by = Counter(r["gate"] for r in known)
    late = Counter(r["gate"] for r in known if r["found"] == "T")
    return by, late, len(rows) - len(known)


# Confirmed looks with a rank correlation on record (DISCOVERIES 33): train rho, look units. Raw effect, not a gain.
CONFIRMED_RHO = (("C8 T1", 0.46, 153), ("C8 T3", 0.66, 105))
FIXED_BAR = 0.125  # decision 18: r_min 0.25 at 0.5 shrink


def card_ok(**kw):
    c = dict(id="x", in_scope=True, near_repeat=False, public_per_unit=True, sample_map=True,
             readout_per_unit=True, outcome_built_from_predictor=False, novelty="not_found", arms_compared=False,
             look_units=200, units_independent=True, binary_outcome=False, rival_separable=True, effect=0.46,
             effect_kind="spearman", effect_is_partial=True, effect_basis="train", effect_over_rival=True, data_in_hand=True,
             enders=[{"status": "cleared"}],
             value=2, src={g: "s" for g in GATES})
    c.update(kw)
    return c


def selftest():
    def v(**kw):
        r = screen(card_ok(**kw))
        return r["verdict"], r["at"]
    assert v() == ("SHORTLIST", None)
    for g, kw in {"OWN": {"near_repeat": True}, "FILES": {"public_per_unit": False},
                  "READOUT": {"outcome_built_from_predictor": True}, "NOVEL": {"novelty": "published"},
                  "UNITS": {"arms_compared": True, "units_per_arm": 2}, "RIVAL": {"rival_separable": False},
                  "POWER": {"look_units": 60}, "ENDER": {"enders": [{"status": "failed"}]}}.items():
        assert v(**kw) == ("STOP", g), g
    for g, kw in {"OWN": {"in_scope": None}, "FILES": {"sample_map": None}, "NOVEL": {"novelty": "unchecked"},
                  "READOUT": {"readout_per_unit": None}, "UNITS": {"arms_compared": None},
                  "RIVAL": {"rival_separable": None}, "POWER": {"effect_basis": "assumed"},
                  "ENDER": {"enders": []}}.items():
        assert v(**kw) == ("CHECK", g), g
    for g in GATES:  # an answer without a source is not an answer
        assert v(src={k: "s" for k in GATES if k != g}) == ("CHECK", g), g
    for g, kw in (("UNITS", {"binary_outcome": None}), ("UNITS", {"units_independent": None}),
                  ("POWER", {"effect_over_rival": None}), ("POWER", {"data_in_hand": False}),
                  ("ENDER", {"enders": [{"status": "open"}]})):
        assert v(**kw) == ("CHECK", g), kw
    assert v(near_repeat=True, src={}) == ("CHECK", "OWN")  # an unsourced fail does not stop a card
    assert v(units_independent=False) == ("STOP", "UNITS")
    assert v(effect_is_partial=None) == ("CHECK", "POWER")
    one = card_ok(effect_kind="mean", sd=1.0)
    two = dict(one, arms_compared=True, units_per_arm=100)
    assert power_at_half(two) < power_at_half(one)
    small = {"id": "s", "eligible_units": 60, "look": "A+B"}
    assert v(data_in_hand=False, preacq=small) == ("STOP", "POWER")
    assert fetch(card_ok()) == "IN HAND" and fetch({"id": "n"}) == "UNKNOWN"
    assert fetch({"id": "n", "preacq": small}) == "NO"
    mean = dict(small, eligible_units=300, effect_kind="mean", effect=2.0, sd=1.0, arm_units=[60, 60])
    assert dict((c[0], c[1]) for c in run_checks(mean)[0])["power"] == "PASS"  # a big mean effect passes there
    assert fetch({"id": "n", "preacq": mean, "src": {"UNITS": "s"}}) == "NO"  # but not the decision-18 floor
    names = [c[0] for c in run_checks(small)[0]]
    assert names.count("H26") == 1  # the one check left out of fetch must exist under this name
    real, globals()["run_checks"] = run_checks, lambda c: ([("power", "PASS"), ("H26", "UNKNOWN")], 0, 0)
    try:
        ok = {"id": "n", "preacq": {"x": 1}, "acq_sim": "PASS", "src": {"ACQ_SIM": "s", "UNITS": "s"}}
        assert fetch(ok) == "OK" and fetch(dict(ok, src={"ACQ_SIM": "s"})) == "UNKNOWN" and fetch(dict(ok, acq_sim="FAIL")) == "NO"
    finally:
        globals()["run_checks"] = real
    assert v(binary_outcome=True, min_side=12) == ("STOP", "UNITS")
    assert v(novelty=None, look_units=60) == ("STOP", "POWER")  # a later failure beats an earlier unknown
    assert v(effect=float("nan")) == ("CHECK", "POWER") and v(look_units=True)[0] == "CHECK"
    trio = ({"id": "a", "value": 1}, {"id": "b", "value": 3, "novelty": None}, {"id": "c"})
    r = rank([screen(card_ok(**k)) for k in trio])
    assert [x["id"] for x in r] == ["c", "a", "b"]
    print("selftest PASS")


def main(a):
    if a == ["--selftest"]:
        return selftest()
    if a[:1] == ["--tally"]:
        with open(HERE / "candidate_deaths.tsv", encoding="utf8") as f:
            rows = [r for r in csv.DictReader(f, delimiter="\t") if len(a) < 2 or r["round"] == a[1]]
        by, late, unk = tally(rows)
        for g in GATES:
            print(f"{g:8} stopped {by[g]:3}   found only after a train or simulation run {late[g]:3}")
        print(f"total {sum(by.values())}, late {sum(late.values())}, reason not recorded {unk}")
        return None
    if a == ["--backtest"]:
        for nm, eff, n in CONFIRMED_RHO:
            print(f"{nm}: {n} units, train rho {eff}: fixed bar {rho_power(FIXED_BAR, n, fisher_sd=1.03):.3f}, "
                  f"half the train effect {rho_power(eff * SHRINK, n, fisher_sd=1.03):.3f} (need {MIN_POWER})")
        return None
    cards = json.loads(Path(a[0]).read_text(encoding="utf8"))
    for i, r in enumerate(rank([screen(c) for c in cards]), 1):
        p = "" if r["power"] is None else f" power {r['power']:.2f}"
        print(f"{i}. {r['id']}: {r['verdict']}{' at ' + r['at'] if r['at'] else ''}, value {r['value']}, "
              f"unknown {r['unknown']}{p}, fetch {r['fetch']}" + (f"\n   next: {r['todo']}" if r["todo"] else ""))
    return None


if __name__ == "__main__":
    main(sys.argv[1:])
