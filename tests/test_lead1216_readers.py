"""LEAD-1216 R1: cortical_clone registration and refusal tests (no network, no data)."""

import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

EXP = os.path.join(os.path.dirname(__file__), "..", "experiments")
sys.path.insert(0, EXP)

import lead1216_s1 as L  # noqa: E402
import sealed  # noqa: E402
import test_oracle as O  # noqa: E402


def test_registered_counts_only():
    assert "lead1216_r1" in O.PARTITION_COUNTS
    assert "lead1216_r1" not in O.PARTITION_TESTS, "no look may exist for R1"
    note = sealed.HELDOUT_READERS["lead1216_s1.py"]
    assert "oracle_counts" in note and "TrainMask" in note


def test_label_columns_refused_outside_train_mask():
    import h5py

    buf = io.BytesIO()
    with h5py.File(buf, "w") as h:
        for col in ("predictions", L.COL_CLONE):
            g = h.create_group("obs/" + col)
            g["categories"], g["codes"] = np.array([b"x", b"y"]), np.array([0, 1, 0], dtype="int8")
        for bad in (
            lambda: L.read_col(h, "predictions"),
            lambda: L.read_col_rows(h, "predictions", np.array([True] * 3)),
            lambda: L.read_col_rows(h, "predictions", None),
        ):
            with pytest.raises(PermissionError):
                bad()
        tm = L.TrainMask(["a", "b", "c"], {"a": "train", "b": "A", "c": "train"})
        assert list(L.read_col_rows(h, "predictions", tm)) == [
            "x",
            "x",
        ]  # only the train rows are decoded
        with pytest.raises(PermissionError):
            L.read_col(h, L.COL_CLONE)  # clone ids are not an open column any more
        assert list(L.read_col_rows(h, L.COL_CLONE, tm)) == ["x", "x"]


def test_oracle_counts_rejects_other_partitions():
    for part in ("C", "train", "ABC"):
        with pytest.raises(ValueError):
            L.oracle_counts(part)


def test_eligible_rule_and_barcode_pattern():
    cells = pd.DataFrame(
        {
            "clone": ["a"] * 3 + ["b"] * 2 + ["c"] * 4 + ["zz"] * 5,
            "lib": "L1",
            "species": ["h"] * 3 + ["h"] * 2 + ["h", "m", "m", "m"] + ["h"] * 5,
        }
    )
    el, n_in, n_matched = L.eligible_clones(cells, {"a", "b", "c"})
    assert (
        set(el["clone"]) == {"a", "c"} and n_in == 9 and n_matched == 3
    )  # b has 2 cells; zz is outside the index
    assert dict(zip(el["clone"], el["species"], strict=True)) == {"a": "h", "c": "mixed"}
    assert L.barcode_pattern("ACGTACGTACGT-1_HM2D_L1", ["HM2D_L1"]) == "<bc12>-<n>_<lib>"


# ---- refusal tests for every reader path (synthetic frames, no network) ----
REFUSED = ("A", "B", "C", "all", "ABC")


def _h5(ids, with_species=True):
    import h5py

    buf = io.BytesIO()
    h = h5py.File(buf, "w")
    cats = sorted(set(ids))
    g = h.create_group("obs/" + L.COL_CLONE)
    g["categories"], g["codes"] = (
        np.array([c.encode() for c in cats]),
        np.array([cats.index(i) for i in ids], dtype="int8"),
    )
    if with_species:
        g = h.create_group("obs/species")
        g["categories"], g["codes"] = (
            np.array([b"human", b"macaque"]),
            np.array([i % 2 for i in range(len(ids))], dtype="int8"),
        )
    h["obs"].attrs["_index"] = "_index"
    h["obs/_index"] = np.array(
        [f"ACGTACGTACGTACG{i % 4 and 'A' or 'C'}-1-L-{i}".encode() for i in range(len(ids))]
    )
    return h


PART = {"t1": "train", "a1": "A", "b1": "B", "c1": "C"}
IDS = ["t1", "a1", "b1", "c1", "t1"]


def test_train_mask_refuses_sealed_parts():
    for part in REFUSED:
        with pytest.raises(ValueError):
            L.TrainMask(IDS, PART, part=part)


def test_read_col_refuses_ids_and_species_whole_column():
    h = _h5(IDS)
    for k in (L.COL_CLONE, "species", L.COL_PRED, "unknown_barcode_col"):
        with pytest.raises(PermissionError):
            L.read_col(h, k)


def test_read_col_rows_train_only_for_ids_and_species():
    h = _h5(IDS)
    tm = L.TrainMask(IDS, PART)
    assert list(L.read_col_rows(h, L.COL_CLONE, tm)) == ["t1", "t1"]
    assert len(L.read_col_rows(h, "species", tm)) == 2  # A/B/C rows stay encoded
    for bad in (None, tm.mask, "A", "all"):
        with pytest.raises(PermissionError):
            L.read_col_rows(h, L.COL_CLONE, bad)


def test_read_index_needs_train_mask_and_returns_train_ids():
    h = _h5(IDS)
    for part in REFUSED:
        with pytest.raises(ValueError):
            L.read_index(h, L.TrainMask(IDS, PART), part=part)
    for bad in (None, np.array([True] * 5), "all"):
        with pytest.raises(PermissionError):
            L.read_index(h, bad)
    assert len(L.read_index(h, L.TrainMask(IDS, PART))) == 2


def test_mask_builders_refuse_other_partitions():
    h = _h5(IDS)
    for part in REFUSED:
        with pytest.raises(ValueError):
            L.build_train_mask(h, PART, part=part)
        with pytest.raises(ValueError):
            L.build_unit_train_mask(h, PART, part=part)
    tm = L.build_train_mask(h, PART)
    assert list(tm.mask) == [True, False, False, False, True]


def test_barcode_sets_and_matcher_refuse_sealed_and_all_cells():
    ids = [
        f"{b}-1-L-{i}"
        for i, b in enumerate(
            [
                "AAAAAAAAAAAAAAAA",
                "CCCCCCCCCCCCCCCC",
                "GGGGGGGGGGGGGGGG",
                "TTTTTTTTTTTTTTTT",
                "ACACACACACACACAC",
            ]
        )
    ]
    libs, sp = ["L"] * 5, ["human", "human", "macaque", "human", "human"]
    tm = L.TrainMask(IDS, PART)
    for part in REFUSED:
        with pytest.raises(ValueError):
            L.train_barcode_sets(ids, libs, sp, tm, part=part)
        with pytest.raises(ValueError):
            L.match_barcodes(["A" * 16], {"human": set()}, part=part)
    for bad in (None, np.array([True] * 5)):
        with pytest.raises(PermissionError):
            L.train_barcode_sets(ids, libs, sp, bad)
    with pytest.raises(ValueError):
        L.train_barcode_sets(ids[:3], libs[:3], sp[:3], tm)  # not aligned to the whole-file mask
    sets = L.train_barcode_sets(ids, libs, sp, tm)
    assert sets == {
        "L": {"human": {"AAAAAAAAAAAAAAAA", "ACACACACACACACAC"}}
    }  # sealed barcodes never enter the set
    out = L.match_barcodes(["AAAAAAAAAAAAAAAA", "CCCCCCCCCCCCCCCC", "ACACACACACACACAC"], sets["L"])
    assert out == {"human": 2, "no_train_cell": 1}
    with pytest.raises(ValueError):
        L.match_barcodes(["A" * 16], {"human": ["AAAAAAAAAAAAAAAA"]})


def test_oracle_counts_is_the_only_all_rows_reader():
    for part in REFUSED[:0] + ("C", "train", "ABC", "all"):
        with pytest.raises(ValueError):
            L.oracle_counts(part)


# ---- Amendment 4 stage 1: anchored donor-token join ----------------------------------------------
def test_donor_key_parser_anchored():
    import lead1216_s1 as L

    assert L.parse_donor_key("ACGTGW16#161-F") == ("ACGT", "GW16", "161-F")
    assert L.parse_donor_key("ACGTPCD12#E5-M") == (
        "ACGT",
        "PCD12",
        "E5-M",
    )  # E elsewhere is untouched
    assert L.rewrite_key("ACGTPCD12#E5-M") == "ACGTE12#E5-M"
    assert L.rewrite_key("ACGTGW16#161-F") == "ACGTGW16#161-F"
    assert L.rewrite_key("ACGTE7#9-F") == "ACGTE7#9-F"
    assert L.inverse_key(L.rewrite_key("ACGTPCD12#E5-M")) == "ACGTPCD12#E5-M"
    for bad in (
        "ACGTPCDx#1",
        "ACGTPCD12",
        "ACGT PCD12#1",
        "acgtPCD12#1",
        "PCD12#1",
        "ACGTXPCD12#1",
    ):
        assert L.parse_donor_key(bad) is None
        with pytest.raises(ValueError):
            L.rewrite_key(bad)


def test_join_checks_synthetic_and_refusal():
    import lead1216_s1 as L

    keys = {"AAAAPCD1#x": "macaque", "AAAAGW16#y": "human"}
    cells = pd.DataFrame(
        {
            "clone": [k for k in keys for _ in range(3)],
            "lib": "l1",
            "species": [v for v in keys.values() for _ in range(3)],
        }
    )
    cidx = pd.DataFrame({"clone": ["AAAAE1#x", "AAAAGW16#y"], "batch": "b", "stage": "s"})
    r = L.join_checks(cells, cidx, lambda k: "A", ("A",))
    assert r["L1_parse"]["verdict"] == "PASS" and r["L2"]["all_pass"]
    assert (
        r["L3"]["cells_joined_through_rewrite"] == 3
        and r["L4"]["eligible_macaque_clones"]["A"] == 1
    )
    bad = cells.assign(clone=cells["clone"].str.replace("PCD1", "PCDx"))
    assert L.join_checks(bad, cidx, lambda k: "A", ("A",))["L1_parse"]["verdict"] == "STOP"
    for part in ("C", "train", "ABC", "all"):
        with pytest.raises(ValueError):
            L.oracle_join_counts(part)


def test_build_train_mask_donor_rewrite_opt_in():
    ids = ["AAAAPCD1#x", "CCCCPCD1#x", "GGGGPCD1#x", "TTTTPCD1#x", "ACACPCD1#x", "AAAAGW16#y"]
    part = {
        "AAAAE1#x": "train",
        "CCCCE1#x": "A",
        "GGGGE1#x": "B",
        "TTTTE1#x": "C",
        "AAAAGW16#y": "train",
    }  # ACACE1#x: unmatched
    with _h5(ids) as h:
        assert list(L.build_train_mask(h, part, donor_rewrite=True).mask) == [
            True,
            False,
            False,
            False,
            False,
            True,
        ]
        assert list(L.build_train_mask(h, part).mask) == [
            False,
            False,
            False,
            False,
            False,
            True,
        ]  # default unchanged
        assert list(L.build_train_mask(h, part.get, donor_rewrite=True).mask) == [
            True,
            False,
            False,
            False,
            False,
            True,
        ]
        with pytest.raises(ValueError):
            L.build_train_mask(h, part, part="A", donor_rewrite=True)
    with _h5(ids[:1] + ["not-a-key"]) as h:
        with pytest.raises(ValueError):
            L.build_train_mask(h, part, donor_rewrite=True)


def test_map_hash_is_part_of_join_verdict():
    def base():
        return {"L1_parse": {"verdict": "PASS"}, "L2": {"all_pass": True}}

    r = L.apply_map_hash(base(), True)
    assert r["all_pass"] and r["L2"]["all_pass"]
    for bad in (False, None):
        r = L.apply_map_hash(base(), bad)
        assert not r["all_pass"] and not r["L2"]["all_pass"]
    assert not L.apply_map_hash({"L1_parse": {"verdict": "STOP"}}, True)["all_pass"]
