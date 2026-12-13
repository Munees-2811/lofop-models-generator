"""``lofop-studio --self-test``: the headless check the Windows build runs."""

import json

import pytest

pytest.importorskip("torch")


def test_self_test_writes_a_passing_report(qtbot, tmp_path):
    from lmg.app import main

    report = tmp_path / "report.json"
    assert main(["--self-test", str(report)]) == 0
    result = json.loads(report.read_text())
    assert result["ok"] is True, result.get("traceback")
    assert len(result["pages"]) == 5
    assert result["worker"]["lofop"] and result["worker"]["torch"]
    assert set(result["gpu"]) == {"cuda", "badge", "reason"}
