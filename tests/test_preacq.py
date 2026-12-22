"""Preacquisition check: regression cases (no data)."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import preacquisition_check as pc  # noqa: E402

CASES = json.load(
    open(
        os.path.join(os.path.dirname(__file__), "..", "experiments", "preacq_cases.json"),
        encoding="utf-8",
    )
)


def test_cases():
    for c in CASES:
        assert pc.evaluate(c["card"])["verdict"] == c["expected"], c["card"]["id"]


def test_split_arithmetic():
    assert pc.look_units({"eligible_units": 1107, "look": "A+B"}) == 442
    assert pc.look_units({"eligible_units": 3000, "look": "A+B"}) == 1200


def test_unknown_not_pass():
    c = dict(CASES[5]["card"], novelty=None)
    assert pc.evaluate(c)["verdict"] == "UNKNOWN"


def test_never_pass_when_null():
    assert pc.evaluate({})["verdict"] != "PASS"


def test_case1_power_and_n_required():
    r = pc.evaluate(CASES[0]["card"])
    assert r["look_units"] == 442 and r["power"] < 0.8 and r["n_required"] > 442
