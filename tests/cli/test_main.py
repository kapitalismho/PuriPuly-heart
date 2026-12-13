from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from puripuly_heart.cli import commands
from puripuly_heart.cli import main as cli


@pytest.mark.parametrize(
    ("status", "terminal", "expected"),
    [
        ("running", False, 7),
        ("pending", False, 7),
        ("action_required", False, 5),
        ("action_required", True, 5),
        ("applied", True, 0),
        ("noop", True, 0),
        ("degraded", True, 4),
        ("partial", True, 4),
        ("rejected", True, 4),
        ("persistence_failed", True, 4),
        ("failed", True, 4),
        ("cancelled", True, 6),
        ("interrupted", True, 6),
    ],
)
def test_operation_wait_preserves_receipt_and_reports_exit(
    monkeypatch, capsys, status, terminal, expected
):
    record = SimpleNamespace(instance_id="session")
    receipt = {
        "status": status,
        "terminal": terminal,
        "instance_id": record.instance_id,
        "operation_id": "operation",
    }
    monkeypatch.setattr(commands, "_instance", lambda _path: record)

    async def fake_request(actual_record, method, arguments=None, *, timeout):
        assert actual_record is record
        assert method == "wait"
        assert arguments["operation_id"] == "operation"
        return receipt

    monkeypatch.setattr(commands, "request", fake_request)

    assert cli.main(["operation", "wait", "operation"]) == expected

    output = capsys.readouterr()
    assert output.err == ""
    assert json.loads(output.out) == {"output_version": 1, **receipt}


@pytest.mark.parametrize("status", ["accepted", "running", "pending", "unknown"])
def test_operation_wait_rejects_invalid_terminal_status(monkeypatch, capsys, status):
    monkeypatch.setattr(commands, "_instance", lambda _path: SimpleNamespace(instance_id="session"))

    async def fake_request(_record, method, arguments=None, *, timeout):
        return {"status": status, "terminal": True, "operation_id": "operation"}

    monkeypatch.setattr(commands, "request", fake_request)

    assert cli.main(["operation", "wait", "operation"]) == 3
    output = capsys.readouterr()
    assert json.loads(output.out) == {
        "output_version": 1,
        "status": status,
        "terminal": True,
        "operation_id": "operation",
    }
    assert json.loads(output.err)["error"]["code"] == "malformed_response"
