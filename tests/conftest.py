"""Expected failures in test files whose bytes are frozen by a closed record."""

import pytest

# experiments/lead1216_a15_attempt.json pins tests/test_lead1216_a14.py by hash, so that file
# cannot be edited. This test describes the workflow at its first stage (pilot). The closed
# workflow at its last stage is checked in tests/test_lead1216_a15_workflow.py.
FROZEN = {"tests/test_lead1216_a14.py::test_registered_workflow"}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.nodeid in FROZEN:
            item.add_marker(pytest.mark.xfail(reason="superseded stage, file frozen", strict=True))
