"""Training telemetry: series, ETA, persistence."""

import pytest

from lmg.telemetry import Telemetry, format_duration


def batch(epoch, index, batches=4, loss=1.0):
    return {"epoch": epoch, "batch": index, "batches": batches,
            "losses": {"total": loss, "box": loss / 2, "cls": loss / 4, "dfl": float("nan")},
            "lr": 0.01, "images": 8, "seconds": 0.5, "memory_mb": 900.0}


def test_batches_and_epochs():
    t = Telemetry(epochs=2)
    for index in range(4):
        t.on_batch(batch(0, index))
    assert t.step_x == [0.25, 0.5, 0.75, 1.0]
    assert t.losses["dfl"] == [None] * 4          # NaN becomes a gap
    assert t.losses["quality"] == [None] * 4      # absent terms too
    assert t.throughput[-1] == pytest.approx(16.0)
    assert t.progress() == pytest.approx(0.5)
    assert t.eta_seconds() == pytest.approx(4 * 0.5)
    t.on_epoch({"epoch": 0, "loss": 0.9, "metrics": {"map50_95": 0.3, "map50": 0.5}})
    t.on_epoch({"epoch": 1, "loss": 0.8, "metrics": {"map50_95": 0.2}})
    assert t.best() == 0.3 and t.best("map50") == 0.5
    assert t.metrics["precision"] == [None, None]


def test_save_and_load_continue_the_curves(tmp_path):
    t = Telemetry(epochs=3)
    t.on_batch(batch(0, 0))
    t.on_epoch({"epoch": 0, "loss": 1.0, "metrics": {"map50_95": 0.1,
                                                     "per_class_ap50": {0: 0.2}}})
    loaded = Telemetry.load(t.save(tmp_path / "telemetry.json"))
    assert loaded.step_x == t.step_x and loaded.metrics == t.metrics
    assert loaded.last_metrics["per_class_ap50"] == {"0": 0.2}


@pytest.mark.parametrize("seconds, text", [(None, "—"), (59, "0m 59s"), (125, "2m 05s"),
                                           (3 * 3600 + 60, "3h 01m")])
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text
