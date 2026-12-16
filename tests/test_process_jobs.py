"""Worker-process jobs: results, failures, cancel, progress."""

import pytest

import jobs_helpers
from lmg.workers.process import ProcessJob


def run(qtbot, job, timeout=120_000):
    job.start()
    assert job.wait(timeout)
    return job


def test_result_and_progress(qtbot):
    seen, results = [], []
    job = ProcessJob(jobs_helpers.double, 21)
    job.progress.connect(seen.append)
    job.finished.connect(results.append)
    run(qtbot, job)
    assert results == [42] and job.state == "finished"
    assert "working" in seen and {"step": 1} in seen


def test_worker_log_records_arrive_once(qtbot):
    """An export's LOFOP log lines reach the app once, not once per handler."""
    job = ProcessJob(jobs_helpers.log_through_lofop)
    seen = []
    job.progress.connect(seen.append)
    run(qtbot, job)
    assert seen.count("Exported ONNX model to x.onnx") == 1
    assert seen.count("ONNX verification passed (max diff 1.00e-05)") == 1


def test_forwarding_alone_still_forwards_and_cleans_up():
    """Outside a worker, Forwarding attaches its handler and removes it again."""
    import logging

    from lmg.data import Forwarding, LogForward

    seen = []
    log = logging.getLogger("lofop")
    with Forwarding("lofop", seen.append):
        logging.getLogger("lofop.deploy").info("hello")
    assert seen == ["hello"]
    assert not any(isinstance(h, LogForward) for h in log.handlers)


def test_failure_carries_the_message_and_traceback(qtbot):
    errors = []
    job = ProcessJob(jobs_helpers.boom)
    job.failed.connect(errors.append)
    run(qtbot, job)
    assert errors == ["ValueError: bad input"]
    assert "Traceback" in job.details


def test_a_dying_worker_is_reported(qtbot):
    errors = []
    job = ProcessJob(jobs_helpers.die)
    job.failed.connect(errors.append)
    run(qtbot, job)
    assert errors and "exit code 3" in errors[0]


def test_cancel_stops_the_process(qtbot):
    events = []
    job = ProcessJob(jobs_helpers.slow)
    job.cancelled.connect(lambda: events.append("cancelled"))
    job.finished.connect(lambda _: events.append("finished"))
    job.start()
    qtbot.waitUntil(lambda: job.process.is_alive(), timeout=30_000)
    job.cancel()
    assert events == ["cancelled"] and not job.running
    assert not job.process.is_alive()
    job.cancel()  # a second cancel is a no-op
    assert events == ["cancelled"]


def test_cancel_all(qtbot):
    jobs = [ProcessJob(jobs_helpers.slow).start() for _ in range(2)]
    ProcessJob.cancel_all()
    assert all(job.state == "cancelled" for job in jobs)
    assert not any(job.process.is_alive() for job in jobs)


@pytest.mark.parametrize("text, size", [("241 MB", 241 * 1024 ** 2), ("18 GB", 18 * 1024 ** 3),
                                        ("1.5 kb", 1536), ("", 0), ("big", 0)])
def test_parse_size(text, size):
    from lmg.tasks import parse_size

    assert parse_size(text) == size
