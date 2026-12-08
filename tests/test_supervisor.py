"""The crash supervisor with synthetic jobs: worker segfaults, OOM-style kills, exits, hangs and exceptions."""

import pytest

import _jobs
from kitscenes_map_converter.supervisor import (CRASH_HOOK_ENV, CrashLimitExceeded, WorkerStartError, describe_exit,
                                                run_jobs)


def _run(jobs, fn=_jobs.square, **kw):
    done, failed, logs = {}, {}, []
    info = run_jobs(jobs, fn, on_done=done.__setitem__, on_fail=failed.__setitem__, log=logs.append,
                    **{"workers": 2, **kw})
    return done, failed, info, logs


JOBS = [(f"s{i}", (i,)) for i in range(6)]


def test_all_done():
    calls = []
    done, failed, info, _ = _run(JOBS, workers=3, after=lambda: calls.append(1))
    assert len(calls) == 6  # after each result, once it was handed over
    assert not failed and not info["crashes"]
    assert {k: v["square"] for k, v in done.items()} == {f"s{i}": i * i for i in range(6)}
    assert info["worker_max_rss_mb"] > 0


@pytest.mark.parametrize("mode, reason", [("segv", "SIGSEGV"), ("kill", "SIGKILL"), ("exit", "exit code 3")])
def test_crash_every_attempt_is_a_failed_scene(monkeypatch, mode, reason):
    monkeypatch.setenv(CRASH_HOOK_ENV, f"s2={mode}")
    done, failed, info, logs = _run(JOBS, retries=2)
    assert set(done) == {f"s{i}" for i in range(6)} - {"s2"}  # the run went on
    assert list(failed) == ["s2"] and failed["s2"].startswith("WorkerCrash") and reason in failed["s2"]
    assert [c["attempt"] for c in info["crashes"]["s2"]] == [1, 2, 3]
    assert all(reason in c["reason"] for c in info["crashes"]["s2"])
    assert sum("retrying it alone" in line for line in logs) == 2


def test_crash_then_success_on_retry(monkeypatch):
    monkeypatch.setenv(CRASH_HOOK_ENV, "s1=kill@1,s4=segv@2")
    done, failed, info, _ = _run(JOBS, retries=2)
    assert not failed and set(done) == {f"s{i}" for i in range(6)}
    assert done["s4"]["square"] == 16
    assert [c["attempt"] for c in info["crashes"]["s1"]] == [1]
    assert [c["attempt"] for c in info["crashes"]["s4"]] == [1, 2]


def test_no_retries(monkeypatch):
    monkeypatch.setenv(CRASH_HOOK_ENV, "s0=segv@1")
    done, failed, info, _ = _run(JOBS, retries=0)
    assert list(failed) == ["s0"] and len(done) == 5 and len(info["crashes"]["s0"]) == 1


def test_timeout(monkeypatch):
    monkeypatch.setenv(CRASH_HOOK_ENV, "s3=hang@1")
    done, failed, info, _ = _run(JOBS, retries=1, timeout=3)
    assert not failed and len(done) == 6
    assert "timed out after 3 s" in info["crashes"]["s3"][0]["reason"]


def test_exceptions_are_not_retried(monkeypatch):
    monkeypatch.setenv(CRASH_HOOK_ENV, "s5=raise")
    done, failed, info, _ = _run(JOBS, retries=2)
    assert failed == {"s5": "RuntimeError: test hook: s5 attempt 1"} and not info["crashes"]
    done, failed, info, _ = _run([("a", (1,)), ("b", (2,))], fn=_jobs.fails)
    assert failed == {"a": "ValueError: bad input 1", "b": "ValueError: bad input 2"} and not done


def test_crash_limit(monkeypatch):
    monkeypatch.setenv(CRASH_HOOK_ENV, "s0=segv,s1=segv,s2=segv")
    with pytest.raises(CrashLimitExceeded, match="2 scenes crashed"):
        _run(JOBS, retries=0, max_crashes=2)


def test_worker_that_cannot_start(monkeypatch):
    monkeypatch.setenv(_jobs.BREAK_IMPORT_ENV, "1")
    with pytest.raises(WorkerStartError, match="not a scene's fault"):
        _run(JOBS)


def test_describe_exit():
    assert describe_exit(-11) == "killed by SIGSEGV (segmentation fault)"
    assert "out of memory" in describe_exit(-9)
    assert describe_exit(3) == "exit code 3"
