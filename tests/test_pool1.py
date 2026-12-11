"""POOL1 script: import, argparse and function presence only (no data)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import pool1  # noqa: E402


def test_functions_exist():
    for name in (
        "selftest",
        "train",
        "power",
        "build_merge_map",
        "apply_map",
        "rank_within",
        "reliability",
        "reliability_ci",
        "toy_reliability_check",
        "run_arm_c",
        "StratSim",
        "patched_sim",
    ):
        assert hasattr(pool1, name), name


def test_source_functions_exist():
    import c7s3_carrier
    import c7s6_hspc
    import c7s7_confirm
    import partitions
    import power
    import qs4d3_size as q

    for name in (
        "partial_spearman",
        "sim",
        "calibrate",
        "null_dist",
        "arms",
        "stage_train",
        "fisher_cut",
        "boot_ci",
    ):
        assert hasattr(q, name), name
    assert (
        hasattr(c7s3_carrier, "fit_model")
        and hasattr(c7s6_hspc, "_fold")
        and hasattr(c7s6_hspc, "cv_gain")
    )
    assert hasattr(c7s7_confirm, "select_hspc") and hasattr(c7s7_confirm, "_hspc_features")
    assert hasattr(partitions, "train_only") and hasattr(power, "sim_power")


def test_argparse():
    ap = pool1.build_parser()
    for st in ("selftest", "train", "power"):
        assert ap.parse_args([st]).stage == st
    with pytest.raises(SystemExit):
        ap.parse_args(["look"])


def test_merge_and_rank_synthetic():
    labels = ["1|a"] * 10 + ["1|b"] * 5 + ["1|c"] * 4 + ["2|a"] * 4
    m = pool1.build_merge_map(labels)
    assert m["1|a"] == "1|a" and m["1|b"] == "1|merged" and m["2|a"] == "2|ALL"
    assert pool1.apply_map(["2|zzz"], m)[0] == "2|ALL"
    r = pool1.rank_within([3, 1, 2, 9, 8], ["x", "x", "x", "y", "y"])
    assert list(r) == [1.0, 0.0, 0.5, 1.0, 0.0]


def test_stratum_labels_carry_experiment():
    assert len(pool1.stratum_labels(["1|I", "3|unknown"])) == 2
    with pytest.raises(ValueError):
        pool1.stratum_labels(["I"])
    import inspect

    import c7s7_confirm

    assert '"|"' in inspect.getsource(c7s7_confirm._hspc_obs)


def test_pooled_critical_value_is_one_sided_5pct():
    assert round(pool1.Z_ONE_SIDED_05, 3) == 1.645


def _stub(tmp_path, monkeypatch, **stages):
    import json as _j

    monkeypatch.setattr(pool1, "OUT", str(tmp_path))
    for k, v in stages.items():
        (tmp_path / f"pool1_{k}.json").write_text(_j.dumps({"verdict": v}), encoding="utf-8")


def test_chain_selftest_fail_exits_cleanly(tmp_path, monkeypatch):
    _stub(tmp_path, monkeypatch, selftest="fail: estimator unfit")
    pool1.main(["train"])
    pool1.main(["power"])
    assert not (tmp_path / "pool1_power.json").exists()


def test_chain_train_stop_exits_cleanly(tmp_path, monkeypatch):
    _stub(tmp_path, monkeypatch, selftest="pass", train="stop: R_lo < 0.6")
    pool1.main(["power"])
    assert not (tmp_path / "pool1_power.json").exists()


def test_reliability_recovers_truncated_toy():
    import numpy as np
    import pool1 as P

    out = P.toy_reliability_check([133, 33, 20, 53, 26], np.random.default_rng(11), reps=8)
    assert out["ok"], out
