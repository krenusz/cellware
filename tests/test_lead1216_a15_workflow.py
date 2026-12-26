"""The A14 workflow as Amendment 15 left it (the pilot-stage check is frozen in the A14 tests)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"
ROUTE = "sweeps/lead1216_a14_2026_12_25.txt"
ARMS = [f"N{i}" for i in range(7)]


def workflow(name):
    return yaml.load((WORKFLOWS / name).read_text(encoding="utf8"), Loader=yaml.BaseLoader)


def test_closed_workflow():
    routes = workflow("sweep.yml")["jobs"]
    call = routes["lead1216_a14"]
    assert call["uses"] == "./.github/workflows/lead1216_a14.yml"
    assert f"inputs.sweep == '{ROUTE}'" in call["if"]
    for job in ("run", "collect"):
        assert f"inputs.sweep != '{ROUTE}'" in routes[job]["if"]
    config = workflow("lead1216_a14.yml")
    # Later stages download the results of earlier runs, which needs actions: read.
    assert config["permissions"] == call["permissions"] == {"contents": "read", "actions": "read"}
    out = config["env"]["OUT"]
    assert f"[{out}/A14/power.json] false" in (ROOT / ROUTE).read_text(encoding="utf8")
    jobs = config["jobs"]
    validate = [f"validate_n{i}" for i in range(7)]
    stages = ["pilot", "calibrate", *validate, "power-pilot", "power"]
    assert set(jobs) == {"select", "finish", *stages}
    assert jobs["finish"]["needs"] == ["select", *stages]
    assert jobs["pilot"]["strategy"]["matrix"] == {"arm": ARMS, "part": ["0", "1"]}
    for job in ("pilot", "calibrate", "power-pilot", "power", "finish"):
        steps = jobs[job]["steps"]
        assert "--dispatch-token" in " ".join(step.get("run", "") for step in steps)
        assert steps[-1]["uses"] == "actions/upload-artifact@v4"
        assert steps[-1]["if"] == "always()"
    assert jobs["finish"]["steps"][-1]["with"]["name"] == "results"
