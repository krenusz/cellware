"""End-to-end tests of the research guards (experiments/program.md H1-H22).

Each test builds a throwaway git repo that holds the REAL oracle, sealed-file check, power rule and
scope-guard hook, plus synthetic stubs for the data side. Nothing here reads real data: the stub
test function only writes a marker file, which proves whether the oracle let a look through.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "hooks"))

import power  # noqa: E402
import scope_guard  # noqa: E402

TEST = "celltag_c9s2_atac"
MARKER = "<!-- scope-guard: sections below need Pre-flight and Serves -->"
SEALED_NAME = "toy_sealed_k7.csv"
# Closed-chapter scripts that keep their own power arithmetic (their looks map to past commits).
LEGACY_POWER = {
    "c4s2a_morph_confirm.py",
    "c6s4_fit.py",
    "c6s7_checks.py",
    "c6s7_sort.py",
    "c6s7a_sort.py",
    "c6s7k_ppost.py",
    "c6s7l_axis.py",
    "c6s8a_power.py",
    "c6s8d_size.py",
    "c7s2a_diag.py",
    "c7s5_reprog.py",
    "c7s7_confirm.py",
    "c8s0_scan.py",
    "c8s1_confirm.py",
    "c9s0_scan.py",
    "c9s1_confirm.py",
    "kin_corr_e19.py",
}


def prereg(exp="T1", date="2026-11-14", serves="C9-S2", preflight=True, practice=True, extra=""):
    lines = [f"## {exp}: toy test (pre-registered {date})", f"Serves: {serves} toy question."]
    if preflight:
        lines.append(
            "Pre-flight: (1) unit ok (2) readout ok (3) used data (4) power (5) none (6) ok (7) ok"
        )
    if practice:
        lines.append("Practice: statistic list ticked.")
    lines.append(f"Script: c9s2_confirm.py {extra}")
    return "\n".join(lines) + "\n\n"


def selection(**over):
    sel = {
        "test": TEST,
        "higher_is_better": True,
        "candidates": {"a": 0.2, "b": 0.1},
        "chosen": "a",
        "power": {
            "sd": 1.0,
            "effect": 0.5,
            "alpha": 0.025,
            "one_sided": True,
            "min_power": 0.8,
            "sources": {"effect": "train CV", "sd": "train CV"},
        },
        "readout_gate": {"pass": True, "sides": {"neu": 60, "mono": 181}},
    }
    sel.update(over)
    return sel


def git(root, *args, check=True):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=check)


class Box:
    """A throwaway repo with the real guards and synthetic data stubs."""

    def __init__(self, root):
        self.root = root
        self.exp = root / "experiments"
        (self.exp / "hooks").mkdir(parents=True)
        (self.exp / "selection").mkdir()
        (self.exp / "lit" / "novelty").mkdir(parents=True)
        for name in ("test_oracle.py", "check_sealed.py", "power.py", "RULES_DIGEST.md"):
            shutil.copy(EXP / name, self.exp / name)
        shutil.copy(EXP / "hooks" / "scope_guard.py", self.exp / "hooks" / "scope_guard.py")
        (root / ".githooks").mkdir()
        hook = root / ".githooks" / "commit-msg"
        shutil.copy(REPO / ".githooks" / "commit-msg", hook)
        hook.chmod(hook.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        data = root / "data" / "toy"
        data.mkdir(parents=True)
        (data / SEALED_NAME).write_text("unit,outcome\nu1,1\n", encoding="utf-8")
        sha = hashlib.sha256((data / SEALED_NAME).read_bytes()).hexdigest()
        self.write(
            "fit_cytokine.py",
            "CONDS5 = []\n\n\ndef load_counts(*a, **k):\n    return {}\n\n\n"
            "def pooled_pairs_r(*a, **k):\n    return 0.0\n",
        )
        self.write(
            "sealed.py",
            f'DATASETS = {{"toy": "sealed"}}\n'
            f'SEALED_FILES = {{"data/toy/{SEALED_NAME}": '
            f'("{sha}", ["c9s2_confirm.py"], "sealed")}}\n'
            'HELDOUT_READERS = {"test_oracle.py", "c9s2_confirm.py"}\n',
        )
        self.write("partitions.py", 'PARTITIONED = {"celltag_lsk": {}}\nSEALED = ("A", "B", "C")\n')
        self.write(
            "c9s2_confirm.py",
            "import json\nimport os\n\nHERE = os.path.dirname(os.path.abspath(__file__))\n"
            f'FILE = "{SEALED_NAME}"\n\n\n'
            "def counts_lsk(part):\n"
            '    return json.load(open(os.path.join(HERE, "toy_counts.json")))\n\n\n'
            "def test_lsk(part):\n"
            '    open(os.path.join(HERE, "LOOKED_" + part), "w").write("x")\n'
            '    return {"rho": 0.3}\n',
        )
        self.write("toy_counts.json", json.dumps({"clones": 100}))
        # stub coverage script; the real check is tested below
        self.write("coverage_check.py", "print('Coverage check: stub OK')\n")
        self.write(
            "EXPERIMENT_LOG.md",
            "# log\n\n## E1: old (pre-registered 2026-11-01)\n\n" + MARKER + "\n\n",
        )
        self.append_log(prereg())
        self.focus(step="C9-S2")
        self.write("selection/T1.json", json.dumps(selection()))
        git(root, "init", "-q")
        git(root, "config", "user.email", "guard@example.invalid")
        git(root, "config", "user.name", "guard test")
        git(root, "config", "core.autocrlf", "false")
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", "sandbox")
        git(root, "config", "core.hooksPath", ".githooks")  # the real commit-msg hook, from here on

    def write(self, rel, text):
        (self.exp / rel).write_text(text, encoding="utf-8", newline="\n")

    def append_log(self, text):
        with open(self.exp / "EXPERIMENT_LOG.md", "a", encoding="utf-8", newline="\n") as f:
            f.write(text)

    def novelty(self, step, text=None):
        """A valid H25 novelty file for a step, unless text is given."""
        self.write(
            f"lit/novelty/{step}.md",
            text
            or (
                f"# {step} novelty\n- Searched: OpenAlex, web\n- Source paper: abstract read\n"
                "- Finding: x\n  - Verdict: not found\n"
                "  - Classic search: field words; source references\n"
            ),
        )

    def focus(self, **over):
        f = {"step": "C9-S2", "question": "toy question.", "next_steps": ["n"], "parked": ["p"]}
        f.update(over)
        self.write("FOCUS.json", json.dumps(f))

    def commit(self, msg="change"):
        git(self.root, "add", "-A")
        return git(self.root, "commit", "-q", "-m", msg, check=False)

    def look(self, part="A", exp="T1", last_ok=None):
        cmd = [
            sys.executable,
            "experiments/test_oracle.py",
            "look",
            TEST,
            "--exp",
            exp,
            "--partition",
            part,
        ]
        if last_ok:
            cmd += ["--last-ok", last_ok]
        return subprocess.run(cmd, cwd=self.root, capture_output=True, text=True)

    def looked(self):
        return sorted(p.name for p in self.exp.glob("LOOKED_*"))

    def ledger_rows(self):
        p = self.exp / "test_ledger.tsv"
        return len(p.read_text(encoding="utf-8").splitlines()) - 1 if p.exists() else 0

    def hook(self, mode, payload):
        return subprocess.run(
            [sys.executable, "-I", "experiments/hooks/scope_guard.py", mode],
            cwd=self.root,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
        )


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path / "cellware")  # the hook only acts on paths that contain "cellware"


def refused(box, res, needle):
    assert res.returncode != 0, res.stdout
    assert needle in res.stderr, res.stderr
    assert box.looked() == [], "the sealed test function ran"
    assert box.ledger_rows() == 0, "a refused look was written to the ledger"


# --- oracle: a look goes through only when every gate passes -------------------------------------


def test_oracle_allows_a_complete_look(box):
    res = box.look("A")
    assert res.returncode == 0, res.stderr
    assert box.looked() == ["LOOKED_A"]
    assert box.ledger_rows() == 1


def test_oracle_refuses_without_preregistration(box):
    refused(box, box.look("A", exp="T9"), "no '## T9:")


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"preflight": False}, "Pre-flight"),
        ({"practice": False}, "Practice"),
    ],
)
def test_oracle_refuses_incomplete_preregistration(box, kwargs, needle):
    box.append_log(prereg(exp="T2", **kwargs))
    box.write("selection/T2.json", json.dumps(selection()))
    assert box.commit("add T2").returncode != 0  # the commit hook refuses it first
    git(
        box.root, "commit", "-q", "--no-verify", "-m", "force T2"
    )  # sandbox only: bypass to reach the oracle
    refused(box, box.look("A", exp="T2"), needle)


def test_oracle_practice_line_not_needed_before_cutoff(box):
    box.append_log(prereg(exp="T0", date="2026-11-11", practice=False))
    sel = selection()
    del sel["readout_gate"], sel["power"]["sources"]  # not required before the cutoff either
    box.write("selection/T0.json", json.dumps(sel))
    assert box.commit("add T0").returncode == 0
    assert box.look("A", exp="T0").returncode == 0


# decision 16: a look pre-registration from 2026-11-27 quotes its novelty verdict
LOOK_NOVELTY = '\nNovelty verdict: experiments/lit/novelty/T3.md "Verdict: not found"'


@pytest.mark.parametrize(
    ("named", "needle"),
    [
        (None, "names no 'Power sd:'"),
        ("A CI se", "differs from the pre-registered"),
        ("train CV\nPower sd: A CI se", "two different 'Power sd:' lines"),
    ],
)
def test_oracle_refuses_sd_source_not_named_or_mismatched(box, named, needle):
    # decision 14 (Bence 2026-11-27: "Adopt both"): from 2026-11-27 the pre-registration names the
    # sd source and the selection file's power.sources.sd must match it
    extra = "\nCompute: local toy." + (f"\nPower sd: {named}" if named else "") + LOOK_NOVELTY
    box.write("lit/novelty/T3.md", "- Finding: x\n  - Verdict: not found\n")
    box.append_log(prereg(exp="T3", date="2026-11-27", extra=extra))
    box.write("selection/T3.json", json.dumps(selection()))
    assert box.commit("add T3").returncode == 0
    refused(box, box.look("A", exp="T3"), needle)


def test_oracle_allows_matching_sd_source(box):
    extra = "\nCompute: local toy.\nPower sd: train CV" + LOOK_NOVELTY
    box.write("lit/novelty/T3.md", "- Finding: x\n  - Verdict: not found\n")
    box.append_log(prereg(exp="T3", date="2026-11-27", extra=extra))
    box.write("selection/T3.json", json.dumps(selection()))
    assert box.commit("add T3").returncode == 0
    assert box.look("A", exp="T3").returncode == 0


def test_oracle_refuses_without_selection_file(box):
    (box.exp / "selection" / "T1.json").unlink()
    box.commit("drop selection")
    refused(box, box.look("A"), "H12")


def test_oracle_refuses_uncommitted_selection(box):
    box.write("selection/T1.json", json.dumps(selection(chosen="b")))
    refused(box, box.look("A"), "must be committed")


def test_oracle_refuses_when_chosen_is_not_best_train_fit(box):
    box.write("selection/T1.json", json.dumps(selection(chosen="b")))
    box.commit("pick b")
    refused(box, box.look("A"), "not the best train fit")


def test_oracle_refuses_low_power_and_keeps_partition(box):
    box.write("toy_counts.json", json.dumps({"clones": 4}))
    box.commit("small partition")
    refused(box, box.look("A"), "partition NOT spent")
    box.write("toy_counts.json", json.dumps({"clones": 100}))
    box.commit("full partition")
    assert box.look("A").returncode == 0  # the refused look did not spend A


def test_oracle_floors_min_power_at_08(box):
    sel = selection()
    sel["power"]["min_power"] = 0.1
    box.write("selection/T1.json", json.dumps(sel))
    box.write("toy_counts.json", json.dumps({"clones": 4}))
    box.commit("min_power 0.1")
    refused(box, box.look("A"), "partition NOT spent")


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        (lambda s: s["power"].pop("sources"), "power.sources"),
        (lambda s: s.pop("readout_gate"), "readout_gate"),
        (lambda s: s["readout_gate"].update(sides={"neu": 12, "mono": 181}), "below 30"),
        (lambda s: s["readout_gate"].update({"pass": False}), "pass is not true"),
        (lambda s: s["power"].update(alpha=0.2), "alpha"),
    ],
)
def test_oracle_refuses_weak_power_or_readout_block(box, change, needle):
    sel = selection()
    change(sel)
    box.write("selection/T1.json", json.dumps(sel))
    box.commit("weak block")
    refused(box, box.look("A"), needle)


def test_oracle_refuses_uncommitted_experiment_code(box):
    with open(box.exp / "c9s2_confirm.py", "a", encoding="utf-8") as f:
        f.write("# edited after pre-registration\n")
    refused(box, box.look("A"), "commit experiment code first")


def test_oracle_refuses_changed_sealed_file(box):
    (box.root / "data" / "toy" / SEALED_NAME).write_text("unit,outcome\nu1,0\n", encoding="utf-8")
    refused(box, box.look("A"), "changed since sealing")


def test_oracle_refuses_when_another_script_names_a_sealed_file(box):
    box.write("z9_peek.py", f'PATH = "data/toy/{SEALED_NAME}"\n')
    box.commit("peek")
    refused(box, box.look("A"), "names sealed file")


def test_oracle_refuses_heldout_access_outside_readers(box):
    box.write("z9_rogue.py", "x = load(include_heldout=True)\n")
    box.commit("rogue")
    refused(box, box.look("A"), "held-out access outside approved readers")


def test_oracle_refuses_unregistered_data_directory(box):
    (box.root / "data" / "new_set").mkdir()
    refused(box, box.look("A"), "no DATASETS entry")


def test_partition_is_spent_once_and_last_needs_ok(box):
    assert box.look("A").returncode == 0
    again = box.look("A")
    assert again.returncode != 0 and "already spent" in again.stderr
    assert box.look("B").returncode == 0
    last = box.look("C")
    assert last.returncode != 0 and "LAST sealed partition" in last.stderr
    assert box.looked() == ["LOOKED_A", "LOOKED_B"]
    assert box.ledger_rows() == 2
    assert box.look("C", last_ok="ok spend the last one").returncode == 0
    assert box.ledger_rows() == 3


def _count(box, *extra):
    cmd = [sys.executable, "experiments/test_oracle.py", "count", "--partition", "A"]
    cmd += ["--test", TEST, *extra]
    return subprocess.run(cmd, cwd=box.root, capture_output=True, text=True)


def test_count_test_refuses_without_preregistration(box):
    # decision 13 (Bence 2026-11-27: "Keep + guard test"): count --test needs a pre-registered --exp
    for extra in ((), ("--exp", "T9")):
        res = _count(box, *extra)
        assert res.returncode != 0 and "refused: count --test" in (res.stderr + res.stdout)
    assert box.looked() == [] and box.ledger_rows() == 0


def test_count_test_returns_counts_only(box):
    res = _count(box, "--exp", "T1")
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["counts"] == {"clones": 100}
    assert box.looked() == [], "count --test ran the sealed test function"
    assert box.ledger_rows() == 0, "count --test wrote a ledger row"


def test_union_look_refused_when_part_of_it_is_spent(box):
    assert box.look("A").returncode == 0
    res = box.look("AB")  # a union that contains a spent partition
    assert res.returncode != 0 and "already spent" in res.stderr
    assert box.ledger_rows() == 1


# --- commit-msg hook, through a real `git commit` ------------------------------------------------


def test_commit_refuses_focus_change_without_bence_quote(box):
    box.focus(next_steps=["other"])
    res = box.commit("update focus")
    assert res.returncode != 0 and "Bence" in res.stderr
    assert box.commit('update focus\n\nBence: "ok"').returncode == 0


def test_commit_refuses_new_chapter_without_value_and_literature(box):
    box.write("RETRO_2026-11-14.md", "# Retro 2026-11-14: C9 close\nCoverage check: stub OK\n")
    box.novelty("C10-S1")
    box.focus(step="C10-S1")
    res = box.commit('open chapter 10\n\nBence: "go"')
    assert res.returncode != 0 and "H20" in res.stderr
    box.focus(step="C10-S1", value="adds x", literature="top 5 read")
    res = box.commit('open chapter 10\n\nBence: "go"')
    assert res.returncode != 0 and "headline_unit" in res.stderr  # H19 amendment 2026-11-19
    box.focus(step="C10-S1", value="adds x", literature="top 5 read", headline_unit="systems: 4")
    assert box.commit('open chapter 10\n\nBence: "go"').returncode == 0


def test_commit_allows_same_chapter_step_and_pause_after_close_retro(box):
    box.novelty("C9-S3")
    box.focus(step="C9-S3")
    assert box.commit('next step\n\nBence: "go"').returncode == 0
    box.focus(step="PAUSED")
    res = box.commit('pause\n\nBence: "pause"')
    assert res.returncode != 0 and "H23" in res.stderr
    box.write("RETRO_2026-11-14.md", "# Retro 2026-11-14: C9 close\nCoverage check: stub OK\n")
    assert box.commit('pause\n\nBence: "pause"').returncode == 0


def test_commit_refuses_leaving_chapter_without_close_retro(box):
    box.write(
        "RETRO_2026-11-13.md", "# Retro 2026-11-13: C8 closed, C9 opened\nCoverage check: stub OK\n"
    )  # names C9, not its close
    box.novelty("C10-S1")
    box.focus(step="C10-S1", value="adds x", literature="top 5 read", headline_unit="systems: 4")
    res = box.commit('open chapter 10\n\nBence: "go"')
    assert res.returncode != 0 and "H23" in res.stderr
    box.write(
        "RETRO_2026-11-14.md",
        "# Retro 2026-11-14: C9 close (S2 look, write-up)\nCoverage check: stub OK\n",
    )
    assert box.commit('open chapter 10\n\nBence: "go"').returncode == 0


def test_commit_refuses_new_step_without_novelty_check(box):
    box.focus(step="C9-S3")
    res = box.commit('next hypothesis\n\nBence: "go"')
    assert res.returncode != 0 and "H25" in res.stderr
    no_verdict = "# C9-S3\n- Searched: web\n- Source paper: read\n- Finding: x\n"
    box.novelty("C9-S3", no_verdict)
    res = box.commit('next hypothesis\n\nBence: "go"')
    assert res.returncode != 0 and "Verdict" in res.stderr
    box.novelty("C9-S3")
    assert box.commit('next hypothesis\n\nBence: "go"').returncode == 0


def test_commit_refuses_published_finding_without_bence_ok(box):
    pub = "# C9-S3\n- Searched: web\n- Source paper: read\n- Finding: x\n  - Verdict: published\n"
    box.novelty("C9-S3", pub)
    box.focus(step="C9-S3")
    res = box.commit('next hypothesis\n\nBence: "go"')
    assert res.returncode != 0 and "Published but proceeding" in res.stderr
    box.novelty("C9-S3", pub + 'Published but proceeding: Bence: "yes, replicate it"\n')
    assert box.commit('next hypothesis\n\nBence: "go"').returncode == 0


def test_novelty_gate_needs_classic_search_for_open_verdicts():
    """H25 amendment 2026-11-19: a finding not marked published needs a 'Classic search:' line."""
    sys.path.insert(0, str(EXP / "hooks"))
    import scope_guard as sg

    base = "# C9-S3\n- Searched: web\n- Source paper: read\n- Finding: x\n  - Verdict: not found\n"
    errs = sg.novelty_gate_errors({"step": "C9-S2"}, {"step": "C9-S3"}, read=lambda p: base)
    assert any("Classic search" in e for e in errs)
    ok = base + "  - Classic search: field words, no date; source references top 20\n"
    assert sg.novelty_gate_errors({"step": "C9-S2"}, {"step": "C9-S3"}, read=lambda p: ok) == []


def test_look_prereg_quotes_novelty_verdict():
    """Decision 16: a look pre-registration ('Power sd:') quotes its novelty Verdict line."""
    sys.path.insert(0, str(EXP / "hooks"))
    import scope_guard as sg

    nov = "- Finding: x\n  - Verdict: partly published (src)\n"
    read = lambda p: nov if p == "experiments/lit/novelty/X.md" else None  # noqa: E731
    look = "Serves: C9-S2\nPower sd: train CV\n"
    assert "decision 16" in sg.novelty_verdict_error("L1", "2026-11-27", look, read)
    ok = look + 'Novelty verdict: experiments/lit/novelty/X.md "Verdict: partly published (src)"\n'
    assert sg.novelty_verdict_error("L1", "2026-11-27", ok, read) is None
    wrong = look + 'Novelty verdict: experiments/lit/novelty/X.md "Verdict: not found"\n'
    assert "every Verdict line" in sg.novelty_verdict_error("L1", "2026-11-27", wrong, read)
    cut = look + 'Novelty verdict: experiments/lit/novelty/X.md "Verdict: partly"\n'
    assert "every Verdict line" in sg.novelty_verdict_error("L1", "2026-11-27", cut, read)
    two = nov + "- Finding: y\n  - Verdict: not found\n"
    read2 = lambda p: two  # noqa: E731
    assert "every Verdict line" in sg.novelty_verdict_error("L1", "2026-11-27", ok, read2)
    both = ok.rstrip("\n") + ' "Verdict: not found"\n'
    assert sg.novelty_verdict_error("L1", "2026-11-27", both, read2) is None
    na = "Serves: C9-S2\nPower sd: not applicable (train only)\n"
    assert sg.novelty_verdict_error("P1", "2026-11-27", na, read) is None
    missing = look + 'Novelty verdict: experiments/lit/novelty/Y.md "Verdict: not found"\n'
    assert "does not exist" in sg.novelty_verdict_error("L1", "2026-11-27", missing, read)
    assert sg.novelty_verdict_error("T1", "2026-11-27", "Serves: C9-S2\n", read) is None  # no look
    assert sg.novelty_verdict_error("L0", "2026-11-26", look, read) is None  # before adoption


def test_novelty_gate_skips_bookkeeping_steps():
    sys.path.insert(0, str(EXP / "hooks"))
    import scope_guard as sg

    none = lambda p: None  # noqa: E731
    for step in ("PAUSED", "C16-close", "C14 CLOSED", "C9-S2"):
        assert sg.novelty_gate_errors({"step": "C9-S2"}, {"step": step}, read=none) == []
    assert sg.novelty_gate_errors({"step": "C9-S2"}, {"step": "C9-S3"}, read=none)


def test_chapter_of_reads_closed_and_step_labels():
    sys.path.insert(0, str(EXP / "hooks"))
    import scope_guard as sg

    assert sg.chapter_of("C14 CLOSED") == "C14" and sg.chapter_of("C14-S4") == "C14"
    assert sg.chapter_of("PAUSED") == "PAUSED"
    assert sg.retro_gate_errors({"step": "C14-S4"}, {"step": "C14 CLOSED"}, []) == []
    assert (
        sg.retro_gate_errors({"step": "C14-S4"}, {"step": "C15-S0"}, ["# Retro: C14 close\n"]) == []
    )


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"preflight": False}, "Pre-flight"),
        ({"practice": False}, "Practice"),
        ({"serves": "C3-S1"}, "Serves"),
    ],
)
def test_commit_refuses_incomplete_preregistration(box, kwargs, needle):
    box.append_log(prereg(exp="T2", **kwargs))
    res = box.commit("add T2")
    assert res.returncode != 0 and needle in res.stderr


def test_commit_allows_complete_and_bence_ok_preregistrations(box):
    box.append_log(prereg(exp="T2"))
    assert box.commit("add T2").returncode == 0
    box.append_log(prereg(exp="T3", serves="C3-S1", extra="Bence OK: 'do it'"))
    assert box.commit("add T3").returncode == 0


def test_commit_refuses_preregistration_without_compute_line(box):
    box.append_log(prereg(exp="T4", date="2026-11-18"))
    res = box.commit("add T4")
    assert res.returncode != 0 and "Compute" in res.stderr
    text = (box.exp / "EXPERIMENT_LOG.md").read_text(encoding="utf-8")
    compute = "\nCompute: Actions run (sweeps/t4.txt).\n\n"
    box.write("EXPERIMENT_LOG.md", text.rstrip("\n") + compute)
    assert box.commit("add T4").returncode == 0


def test_allowed_scripts_match_with_or_without_py_suffix():
    sys.path.insert(0, str(EXP / "hooks"))
    import scope_guard as sg

    f = {"step": "X", "allowed_scripts": ["c14s0_gate.py", "c13s0_format"]}
    assert sg.allowed_script("c14s0_gate", f) and sg.allowed_script("c13s0_format", f)


def test_commit_refuses_log_without_marker(box):
    text = (box.exp / "EXPERIMENT_LOG.md").read_text(encoding="utf-8").replace(MARKER, "")
    box.write("EXPERIMENT_LOG.md", text)
    res = box.commit("drop marker")
    assert res.returncode != 0 and "marker" in res.stderr


# --- Claude Code hooks ---------------------------------------------------------------------------


def test_pretool_blocks_script_outside_focus(box):
    box.write("z9_rogue.py", "print(1)\n")
    cmd = "cd cellware && python experiments/z9_rogue.py"
    out = box.hook("claude-pre", {"tool_name": "Bash", "tool_input": {"command": cmd}}).stdout
    assert '"deny"' in out and "z9_rogue" in out


def test_pretool_allows_script_named_in_current_preregistration(box):
    cmd = "cd cellware && python experiments/c9s2_confirm.py"
    out = box.hook("claude-pre", {"tool_name": "Bash", "tool_input": {"command": cmd}}).stdout
    assert out.strip() == ""


def test_pretool_blocks_new_experiment_script_without_preregistration(box):
    path = str(box.exp / "z9_new.py")
    out = box.hook("claude-pre", {"tool_name": "Write", "tool_input": {"file_path": path}}).stdout
    assert '"deny"' in out


def test_prompt_hook_injects_focus_and_rule_digest(box):
    out = box.hook("claude-prompt", {"prompt": "cellware status?"}).stdout
    ctx = json.loads(out)["hookSpecificOutput"]["additionalContext"]
    assert "C9-S2" in ctx and "H21" in ctx and "Self-challenge" in ctx
    assert box.hook("claude-prompt", {"prompt": "what is for dinner"}).stdout.strip() == ""


# --- the power rule ------------------------------------------------------------------------------


def test_power_known_values():
    z = power.z_crit(0.025, True)
    assert abs(z - 1.959964) < 1e-5
    assert abs(power.z_power(z, 1.0) - 0.5) < 1e-9
    assert abs(power.z_power(z + 0.841621, 1.0) - 0.8) < 1e-5
    assert abs(power.z_crit(0.05, False) - z) < 1e-9
    assert abs(power.contrast_se(2.0, {"a": 16, "b": 16}) - 2.0 * (2 / 16) ** 0.5) < 1e-12
    assert abs(power.contrast_se(1.0, {"a": 4}, {"a": 2.0}) - 1.0) < 1e-12
    assert power.rho_power(0.3, 3) == 0.0
    assert power.rho_power(0.3, 200) > power.rho_power(0.3, 50) > power.rho_power(0.1, 50)
    assert power.sim_power([3.0, 3.0, 0.0, 0.0], 1.0) == 0.5


@pytest.mark.parametrize("alpha", [0.0, 0.051, 0.5, -0.1])
def test_power_rejects_alpha_outside_range(alpha):
    with pytest.raises(ValueError):
        power.z_crit(alpha, True)


def test_power_gate_refuses_empty_group_and_bad_blocks():
    assert power.gate(selection(), {"a": 100, "b": 1})[1]
    assert power.gate({}, {"a": 100})[1] == "no power block (H14)"
    pw, msg = power.gate(selection(), {"a": 100}, strict=True)
    assert msg is None and pw > 0.99
    not_binary = selection(readout_gate={"pass": True, "binary_split": False})
    assert "why_not_binary" in power.gate(not_binary, {"a": 100}, strict=True)[1]


def test_existing_selection_files_still_pass_the_power_block_check():
    files = sorted((EXP / "selection").glob("*.json"))
    assert files
    for f in files:
        sel = json.loads(f.read_text(encoding="utf-8"))
        if "power" in sel:
            assert power.block_errors(sel, strict=False) == [], f.name


def test_new_scripts_take_power_from_power_py():
    own = re.compile(r"norm\.(ppf|cdf|sf)\(|NormalDist")
    offenders = sorted(
        p.name
        for p in EXP.glob("*.py")
        if p.name not in LEGACY_POWER | {"power.py"}
        and own.search(p.read_text(encoding="utf-8", errors="replace"))
    )
    assert offenders == [], (
        f"use experiments/power.py instead of a private power formula: {offenders}"
    )


# --- the rule text itself ------------------------------------------------------------------------


def test_every_rule_is_in_program_and_digest():
    program = (EXP / "program.md").read_text(encoding="utf-8")
    digest = (EXP / "RULES_DIGEST.md").read_text(encoding="utf-8")
    for n in range(1, 23):
        assert re.search(rf"\*\*H{n} ", program), f"H{n} missing from program.md"
        assert re.search(rf"\bH{n}\b", digest), f"H{n} missing from RULES_DIGEST.md"
    assert len(digest) < 4000, "the digest is injected every turn; keep it short"
    for heading in ("## Practice checklist", "## Result reports: self-challenge block"):
        assert heading in program


def test_repo_wiring():
    hook = (REPO / ".githooks" / "commit-msg").read_text(encoding="utf-8")
    assert "scope_guard.py commit-msg" in hook
    assert scope_guard.MARKER in (EXP / "EXPERIMENT_LOG.md").read_text(encoding="utf-8")
    assert scope_guard.PRACTICE_FROM == power.STRICT_FROM
    assert os.path.exists(scope_guard.DIGEST)


# --- the real experiment code, checked statically (no data directory needed) ---------------------


def test_real_experiment_code_passes_the_static_sealed_check(tmp_path):
    """No script outside the approved readers may hold a sealed-reader call (H2, H3, H11).
    A withdrawn test loses its reader functions with its HELDOUT_READERS entry (C9-S1)."""
    import check_sealed

    problems = check_sealed.check(py_dir=str(EXP), data_dir=str(tmp_path))
    assert problems == [], "\n".join(problems)


def test_balanced_split_gives_equal_matched_sealed_partitions():
    import collections

    import partitions as pt

    sizes = {f"u{i}": 1000 - 7 * i for i in range(32)}
    strata = {u: ("x" if i % 3 else "y") for i, u in enumerate(sizes)}
    m = pt.balanced_split(sizes, "salt-test", strata)
    n = collections.Counter(m.values())
    assert max(n["A"], n["B"], n["C"]) - min(n["A"], n["B"], n["C"]) <= 1
    assert abs(n["train"] - 0.4 * len(sizes)) <= 2
    tot = {p: sum(sizes[u] for u in m if m[u] == p) / n[p] for p in "ABC"}
    assert max(tot.values()) - min(tot.values()) < 0.05 * max(tot.values())
    assert m == pt.balanced_split(sizes, "salt-test", strata)


# --- coverage check (Bence 2026-11-22): backtest on the day's known misses ---


def _cov_rows():
    import coverage_check as cc

    return cc.parse_registry((EXP / "COVERAGE.tsv").read_text(encoding="utf-8"))


def _cov(rows, heads=(), nov=None):
    import coverage_check as cc
    import partitions as pt

    nov = dict(nov or {})
    for r in rows:  # keep the registry's own file links satisfied unless a test overrides them
        for s in [x for x in r["nfiles"].split(";") if x]:
            nov.setdefault(s, "- Finding: x\n  - Verdict: published\n")
    spent = cc.spent_looks((EXP / "test_ledger.tsv").read_text(encoding="utf-8"))
    return cc.check(rows, list(heads), spent, nov, pt.PARTITIONED)


def _row(**kw):
    base = {
        "id": "X",
        "steps": "",
        "dataset": "ext:toy",
        "family": "data_gate",
        "genre": "gate",
        "status": "open",
        "novelty": "unchecked",
        "related": "",
        "nfiles": "",
        "ref": "",
        "question": "q",
    }
    return {**base, **kw}


def test_coverage_registry_is_clean():
    import coverage_check as cc

    rows, heads, spent, errs = cc.run()
    assert errs == [], "\n".join(errs)
    assert len(heads) > 100


def test_coverage_flags_a_published_question_left_open():
    """C12: a look offered although the audit said published in kind."""
    rows = [r if r["id"] != "C12" else {**r, "status": "open"} for r in _cov_rows()]
    assert any(e.startswith("E4 C12") for e in _cov(rows))


def test_coverage_flags_a_softer_novelty_note():
    """C12-S2: the note said 'partly published' while the audit said published."""
    nov = {"C12-S2": "- Finding: x\n  - Verdict: partly published\n"}
    assert any("E3 C12" in e and "softer" in e for e in _cov(_cov_rows(), nov=nov))


def test_coverage_flags_a_near_repeat_without_related():
    """CAND-E: the design study on the cortical set must name the failed sealed test C17-TCORT."""
    rows = [
        r if r["id"] != "CAND-E" else {**r, "related": "", "status": "open"} for r in _cov_rows()
    ]
    assert any(e.startswith("E5 CAND-E") and "C17-TCORT" in e for e in _cov(rows))


def test_coverage_flags_a_duplicate_of_a_closed_chapter():
    """C5-S2 type: a memory step offered again on the parked chromatin set."""
    rows = _cov_rows() + [_row(id="DUP", dataset="raj_atac", family="memory_decay", genre="model")]
    assert any(e.startswith("E5 DUP") and "C5" in e for e in _cov(rows))


def test_coverage_flags_a_dont_repropose_reoffer():
    """Time-since-split on the dated tree was ruled out; a re-offer fails even with 'related'."""
    extra = _row(
        id="TSS2",
        dataset="dtt_founder",
        family="memory_decay",
        genre="model",
        related="DNR-TSS C17-STAGE",
    )
    rows = _cov_rows() + [extra]
    assert any(e.startswith("E6 TSS2") and "DNR-TSS" in e for e in _cov(rows))


def test_coverage_flags_an_unregistered_log_step():
    assert any(e.startswith("E1 log heading C99-S1") for e in _cov(_cov_rows(), heads=["C99-S1"]))


def test_retro_needs_the_current_coverage_line():
    line = "Coverage check: abc123 OK"
    ok = lambda: (line, True)  # noqa: E731
    fail = lambda: ("Coverage check: abc FAIL 2", False)  # noqa: E731
    errs = scope_guard.retro_coverage_errors
    assert errs(["experiments/RETRO_x.md"], lambda p: "no line", ok)
    assert errs(["experiments/RETRO_x.md"], lambda p: f"...{line}...", ok) == []
    assert errs(["experiments/RETRO_x.md"], lambda p: line, fail)
    assert errs(["experiments/other.md"], lambda p: "", ok) == []


def test_commit_refuses_retro_without_coverage_line(box):
    box.write("RETRO_2026-11-30.md", "# Retro 2026-11-30: block\n")
    res = box.commit("retro")
    assert res.returncode != 0 and "Coverage check" in res.stderr
    box.write("RETRO_2026-11-30.md", "# Retro 2026-11-30: block\nCoverage check: stub OK\n")
    assert box.commit("retro").returncode == 0


def test_coverage_flags_a_new_step_under_an_old_chapter():
    """C12-S2 would have mapped silently to a chapter-wide pattern; explicit ids make it fail."""
    assert any(e.startswith("E1 log heading C12-S3") for e in _cov(_cov_rows(), heads=["C12-S3"]))


def test_coverage_flags_a_reoffer_on_an_external_set():
    """A failed external gate (the neural sets) must count as prior coverage."""
    extra = _row(id="NEU", dataset="ext:itracer", family="state_predicts_fate", genre="model")
    rows = _cov_rows() + [extra]
    assert any(e.startswith("E5 NEU") and "C17-GATES" in e for e in _cov(rows))


def test_coverage_flags_an_unlinked_shared_identifier():
    """RG1201: an accession already on record came back as a new row with no link to the old one."""
    import coverage_check as cc

    old = _row(id="OLD", status="failed_gate", question="deposit E-MTAB-99999")
    new = _row(id="NEW", status="parked", ref="E-MTAB-99999")
    assert any(e.startswith("E9 NEW / OLD") for e in cc.identifier_errors([old, new]))
    assert cc.identifier_errors([old, {**new, "related": "OLD: same deposit"}]) == []


def test_coverage_requires_an_identifier_on_a_live_external_row():
    """A title-only row cannot be matched against earlier reviews."""
    import coverage_check as cc

    assert any(e.startswith("E10 X") for e in cc.identifier_errors([_row()]))
    assert cc.identifier_errors([_row(question="doi 10.1000/abc.1.")]) == []
    assert cc.identifier_errors([_row(status="failed_gate")]) == []
    assert cc.identifier_errors([_row(id="P28", status="parked")]) == []
    # an accession inside a row id is not an identifier
    assert any(e.startswith("E10 X") for e in cc.identifier_errors([_row(related="P-GSE12345")]))
