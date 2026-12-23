"""Offline tests for the deterministic macaque reference search (synthetic records only)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import macref_search as m


def sample(
    acc, *chars, title="E60 cortex, 10x", org="Macaca mulatta", src="transcriptomic single cell"
):
    return {
        "acc": [acc],
        "title": [title],
        "organism_ch1": [org],
        "characteristics_ch1": list(chars),
        "library_source": [src],
        "library_strategy": ["RNA-Seq"],
    }


SERIES = {"title": ["x"], "supplementary_file": ["a/GSE1_counts.mtx.gz", "a/GSE1_cell_meta.tsv.gz"]}


def run(samples, series=SERIES, acc="GSE1", gsms=frozenset(), people=frozenset()):
    return m.classify_series(acc, series, samples, gsms, people)


def test_explicit_animals_pass():
    r = run([sample("G1", "donor id: A"), sample("G2", "donor id: B")])
    assert (r["verdict"], r["n_animals"], r["ages"]) == ("PASS", 2, ["E60"])


@pytest.mark.parametrize(
    "samples",
    [
        [sample("G1", title="E60 cortex, bio rep 1"), sample("G2", title="E60 cortex, bio rep 2")],
        [sample("G1", "replicate: 1"), sample("G2", "replicate: 2")],
        [sample("G1", "donor id: A"), sample("G2")],
        [sample("G1", "donor age: 1"), sample("G2", "donor age: 2")],
    ],
)
def test_weaker_donor_evidence_never_passes(samples):
    r = run(samples)
    assert r["gates"]["donor"] == "UNRESOLVED" and r["verdict"] == "UNRESOLVED"


def test_one_animal_fails():
    assert run([sample("G1", "animal: A"), sample("G2", "animal: A")])["gates"]["donor"] == "FAIL"


def test_culture_other_species_and_adult_fail():
    assert run([sample("G1", title="E60 cortical organoid")])["gates"]["in_vivo"] == "FAIL"
    assert run([sample("G1", org="Homo sapiens")])["gates"]["organism"] == "FAIL"
    assert run([sample("G1", "age: adult", title="cortex 10x")])["gates"]["prenatal"] == "FAIL"


def test_query_series_and_shared_samples_fail():
    s = [sample("G1", "donor: A"), sample("G2", "donor: B")]
    assert run(s, acc=m.QUERY_SERIES)["gates"]["independent"] == "FAIL"
    assert run(s, gsms={"G2"})["gates"]["independent"] == "FAIL"


def test_order_is_independent_of_input_order():
    rows = [
        run([sample("G1", "donor: A"), sample("G2", f"donor: {d}")], acc=a)
        for a, d in (("GSE9", "B"), ("GSE2", "B"), ("GSE5", "A"))
    ]
    want = [r["accession"] for r in sorted(rows, key=m.rank_key)]
    assert want == ["GSE2", "GSE9", "GSE5"]
    assert want == [r["accession"] for r in sorted(rows[::-1], key=m.rank_key)]


def test_offline_cache_refuses_network_and_detects_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "_http", lambda url, missing_ok: (200, b"abc"))
    c = m.Cache(tmp_path, offline=False)
    assert c.get("u") == "abc"
    off = m.Cache(tmp_path, offline=True)
    assert off.get("u") == "abc"
    with pytest.raises(RuntimeError, match="not in cache"):
        off.get("v")
    (tmp_path / "raw" / off.man["u"]["file"]).write_bytes(b"abd")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        off.get("u")


def test_array_series_fails_without_a_sample_fetch():
    assert not m.needs_samples({"type": ["Methylation profiling by array"]})
    assert m.needs_samples({"type": ["Expression profiling by high throughput sequencing"]})
    assert m.needs_samples({})  # a missing type is never a reason to exclude
    assert run(None, series={"type": ["Expression profiling by array"]})["verdict"] == "FAIL"


@pytest.mark.parametrize("title", ["E80_rep_1 brain", "E80PFC", "pcd80 cortex", "Brain_E80_1"])
def test_ages_joined_to_other_text_are_read(title):
    r = run([sample("G1", title=title)])
    assert r["gates"]["prenatal"] == "PASS" and r["ages"][0].endswith("80")


def test_age_pattern_ignores_accession_like_text():
    assert run([sample("G1", title="cortex sample GSE80 SITE80")])["gates"]["prenatal"] != "PASS"


# ---------- version 3: no exclusion without positive evidence, stricter animal check ----------
AB = ("A", "B")


@pytest.mark.parametrize(
    "values",
    [("unknown", "A"), ("pooled", "B"), ("N/A", "A"), ("not available", "B"), ("-", "A")],
)
def test_placeholder_animals_never_pass(values):
    g = run([sample(f"G{i}", f"donor id: {v}") for i, v in enumerate(values)])["gates"]
    assert g["donor"] == "UNRESOLVED"


def test_repeated_animals_are_counted_once():
    r = run([sample(f"G{i}", f"donor id: {v}") for i, v in enumerate("ABAB")])
    assert (r["gates"]["donor"], r["n_animals"]) == ("PASS", 2)


@pytest.mark.parametrize(
    "a, b",
    [
        (("donor id: A", "animal: M1"), ("donor id: B", "animal: M1")),  # fields disagree
        (("donor id: A", "donor id: C"), ("donor id: B",)),  # one sample, two animals
        (("donor id: RH-01",), ("donor id: rh01",)),  # spelling variants
        (("donor id: A rep1",), ("donor id: A rep2",)),  # replicate labels
        (("donor id: A", "sex: male"), ("donor id: A", "sex: female")),  # one animal, two sexes
    ],
)
def test_conflicting_animal_records_are_unresolved(a, b):
    assert run([sample("G1", *a), sample("G2", *b)])["gates"]["donor"] == "UNRESOLVED"


def test_partly_filled_second_animal_field_must_agree():
    s = [sample(f"G{i}", f"donor id: {d}", *x) for i, (d, x) in
         enumerate((("A", ["animal: M1"]), ("B", ["animal: M1"]), ("C", [])))]  # fmt: skip
    assert run(s)["donor_evidence"] == "animal fields disagree"
    s[1] = sample("G1", "donor id: B", "animal: M2")
    assert run(s)["gates"]["donor"] == "PASS"


def test_unknown_series_type_is_never_excluded():
    assert m.needs_samples({"type": ["Some new type"]})
    assert m.needs_samples({"type": ["Expression profiling by array", "Some new type"]})


def test_unlabelled_sample_outside_the_pool_blocks_a_donor_pass():
    s = [sample("G1", "donor id: A"), sample("G2", "donor id: B"), sample("G3", title="sample 3")]
    assert run(s)["gates"]["donor"] == "UNRESOLVED"


def test_missing_words_never_exclude():
    s = [sample(f"G{i}", f"donor id: {d}", title="E60 lib", src="transcriptomic") for i, d in
         enumerate(AB)]  # fmt: skip
    r = run(s)
    assert r["gates"]["tissue"] == r["gates"]["single_cell_rna"] == "UNRESOLVED"
    assert r["verdict"] == "UNRESOLVED"


def test_named_evidence_still_excludes():
    liver = run([sample("G1", "tissue: liver", title="E60 lib")])
    assert liver["gates"]["tissue"] == "FAIL"
    chip = sample("G1", title="E60 cortex", src="genomic") | {"library_strategy": ["ChIP-Seq"]}
    assert run([chip])["gates"]["single_cell_rna"] == "FAIL"
    bulk = run([sample("G1", title="E60 cortex bulk", src="transcriptomic")])
    assert bulk["gates"]["single_cell_rna"] == "FAIL"


@pytest.mark.parametrize(
    "ages, want",
    [
        (("E60",), "PASS"),
        (("E80", "E92"), "PASS"),
        (("E40", "E90"), "UNRESOLVED"),
        (("E118", "E158"), "FAIL"),
        (("E118", ""), "UNRESOLVED"),
        (("PCW12",), "UNRESOLVED"),
    ],
)
def test_window_gate(ages, want):
    assert m.window_gate([sample("G", title=f"{a} cortex") for a in ages]) == want


def cxg(stage="adult stage", tissue="primary visual cortex", kind="tissue", donors=AB, types=AB):
    d = {
        "organism": [{"label": "Macaca mulatta"}],
        "published_at": "2025-01-01",
        "development_stage": [{"label": stage}],
        "tissue": [{"label": tissue, "tissue_type": kind}],
        "donor_id": list(donors),
        "cell_type": list(types),
        "dataset_id": "d",
    }
    return m.classify_cxg([d], "2026-12-19")[0]


def test_cellxgene_excludes_only_on_named_evidence():
    assert cxg()["gates"]["prenatal"] == "FAIL"
    assert cxg("late embryonic stage")["gates"]["prenatal"] == "PASS"
    assert cxg("unknown")["verdict"] == "UNRESOLVED"
    assert cxg("unknown", tissue="odd label")["gates"]["tissue"] == "UNRESOLVED"
    assert cxg(tissue="lung")["gates"]["tissue"] == "FAIL"
    assert cxg(kind="odd kind")["gates"]["in_vivo"] == "UNRESOLVED"
    r = cxg("late embryonic stage", donors=("A-1", "a1", "unknown", "B"))
    assert (r["n_animals"], r["gates"]["donor"], r["verdict"]) == (2, "UNRESOLVED", "UNRESOLVED")
