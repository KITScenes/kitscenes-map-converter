"""Crash-supervised worker processes: a scene whose worker dies does not stop the export.

The per-scene work runs in worker processes (``spawn``), one scene per worker at a time. A worker that dies (a
segfault in lanelet2's native code, the kernel's OOM killer, ``os._exit``) or runs past the timeout is replaced
by a new one; its scene is tried again, alone (no other scene runs next to a retry, so it has the memory of all
workers), up to *retries* times, then reported as failed with the reasons of every attempt. A Python exception
of the work function is not retried (it is deterministic) and is reported as an error at once. A worker that
dies before it is ready (an import error, a broken environment) is not a scene's fault: :class:`WorkerStartError`
stops the run. More than *max_crashes* scenes that crash on every attempt stop it too
(:class:`CrashLimitExceeded`: that is no longer one bad scene; AFMN's jobs stop at 10 as well).

Test hook: the environment variable ``KITSCENES_MAP_CONVERTER_TEST_CRASH`` = ``<job id>=<mode>[@<n>],...`` makes the
worker of that job crash before the work, on its first *n* attempts (default: every attempt). Modes: ``segv``
(SIGSEGV), ``kill`` (SIGKILL, as the OOM killer), ``exit`` (``os._exit(3)``), ``hang`` (sleeps; for the timeout),
``raise`` (a ``RuntimeError``).
"""

from __future__ import annotations

import os
import signal
import time
from collections import deque
from multiprocessing import get_context
from multiprocessing.connection import wait
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

CRASH_HOOK_ENV = "KITSCENES_MAP_CONVERTER_TEST_CRASH"
#: How long a new worker may take to import its modules and report ready (s).
START_TIMEOUT_S = 300.0


class WorkerStartError(RuntimeError):
    """A worker process died or hung before it was ready (not a scene's fault)."""


class CrashLimitExceeded(RuntimeError):
    """More scenes than allowed crashed their workers on every attempt."""


def describe_exit(code: Optional[int]) -> str:
    """A worker's exit code in words: ``killed by SIGSEGV (segmentation fault)``, ``exit code 3``."""
    if code is None:
        return "no exit code"
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        hint = {"SIGSEGV": "segmentation fault", "SIGKILL": "out of memory, or killed by hand",
                "SIGABRT": "abort", "SIGBUS": "bus error", "SIGFPE": "floating-point exception"}.get(name)
        return f"killed by {name}" + (f" ({hint})" if hint else "")
    return f"exit code {code}"


def _parent_death_signal() -> None:
    """Linux: the worker gets SIGKILL when the main process dies (a ``kill -9`` of the run leaves no workers)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))  # PR_SET_PDEATHSIG
    except Exception:  # not Linux / no libc: the worker ends when its pipe closes
        pass


def _test_hook(job_id: str, attempt: int) -> None:
    spec = os.environ.get(CRASH_HOOK_ENV)
    if not spec:
        return
    for item in spec.split(","):
        jid, _, mode = item.strip().partition("=")
        mode, _, n = mode.partition("@")
        if jid != job_id or (n and attempt > int(n)):
            continue
        if mode == "segv":
            os.kill(os.getpid(), signal.SIGSEGV)
        elif mode == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        elif mode == "exit":
            os._exit(3)
        elif mode == "hang":
            time.sleep(1e6)
        elif mode == "raise":
            raise RuntimeError(f"test hook: {job_id} attempt {attempt}")
        time.sleep(5)  # a signal is delivered at once; never run the job after a crash mode


def _max_rss_mb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KiB on Linux


def _worker_main(conn, fn: Callable) -> None:
    _parent_death_signal()
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is the main process's to handle
    conn.send(("ready", os.getpid()))
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        job_id, args, attempt = msg
        try:
            _test_hook(job_id, attempt)
            out = ("ok", job_id, fn(*args), _max_rss_mb())
        except Exception as err:  # reported, not retried
            out = ("error", job_id, f"{type(err).__name__}: {err}", _max_rss_mb())
        try:
            conn.send(out)
        except (BrokenPipeError, EOFError, OSError):
            return
        except Exception as err:  # the result does not pickle
            conn.send(("error", job_id, f"{type(err).__name__} (sending the result): {err}", _max_rss_mb()))


class _Worker:
    def __init__(self, ctx, fn: Callable):
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(child, fn), daemon=True)
        self.proc.start()
        child.close()
        self.job: Optional[Tuple[str, tuple, int]] = None
        self.deadline: Optional[float] = None
        self.started: Optional[float] = None
        self._wait_ready()

    def _wait_ready(self) -> None:
        end = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < end:
            if self.conn.poll(0.2):
                try:
                    tag, _ = self.conn.recv()
                except (EOFError, OSError):
                    break
                if tag == "ready":
                    return
            if not self.proc.is_alive():
                break
        self.kill()
        raise WorkerStartError(f"a worker process did not start ({describe_exit(self.proc.exitcode)}); not a "
                               "scene's fault: check the environment (imports, memory limit)")

    def kill(self) -> Optional[int]:
        if self.proc.is_alive():
            self.proc.kill()
        self.proc.join(10)
        try:
            self.conn.close()
        except OSError:
            pass
        return self.proc.exitcode

    def stop(self) -> None:
        try:
            self.conn.send(None)
        except (BrokenPipeError, EOFError, OSError):
            pass
        self.proc.join(5)
        self.kill()


def run_jobs(jobs: Sequence[Tuple[str, tuple]], fn: Callable, *, workers: int, on_done: Callable[[str, Any], None],
             on_fail: Callable[[str, str], None], retries: int = 2, timeout: Optional[float] = None,
             max_crashes: int = 10, log: Callable[[str], None] = print,
             after: Optional[Callable[[], None]] = None) -> dict:
    """Run ``fn(*args)`` for every ``(job_id, args)`` of *jobs* in *workers* supervised processes.

    ``on_done(job_id, result)`` / ``on_fail(job_id, reason)`` are called in the main process as the jobs finish
    (completion order; jobs are started in the given order); ``after()`` once the result is let go (e.g. writing
    what is complete, without the record in memory). Returns ``{"crashes": {job_id: [{"attempt",
    "reason"}]}, "worker_max_rss_mb": float}``. *fn* must be importable by name (a module-level function).
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    ctx = get_context("spawn")
    pending = deque((jid, args, 1) for jid, args in jobs)
    retry: deque = deque()
    crashes: Dict[str, List[dict]] = {}
    crashed_scenes: List[str] = []
    peak = 0.0
    pool: List[_Worker] = []

    def give(w: _Worker, job) -> None:
        w.job, w.started = job, time.monotonic()
        w.deadline = w.started + timeout if timeout else None
        w.conn.send(job)

    def replace(w: _Worker) -> _Worker:
        w.kill()
        new = _Worker(ctx, fn)
        pool[pool.index(w)] = new
        return new

    def crashed(w: _Worker, reason: str) -> None:
        jid, args, attempt = w.job
        w.job = None
        replace(w)
        crashes.setdefault(jid, []).append({"attempt": attempt, "reason": reason})
        if attempt <= retries:
            log(f"  CRASH {jid} (attempt {attempt}): worker {reason}; retrying it alone")
            retry.append((jid, args, attempt + 1))
            return
        reasons = "; ".join(f"attempt {c['attempt']}: {c['reason']}" for c in crashes[jid])
        crashed_scenes.append(jid)
        on_fail(jid, f"WorkerCrash: the worker died on every attempt ({reasons})")
        if after is not None:
            after()
        if max_crashes and len(crashed_scenes) >= max_crashes:
            raise CrashLimitExceeded(
                f"{len(crashed_scenes)} scenes crashed their workers on every attempt ({', '.join(crashed_scenes)}): "
                "no longer a single bad scene; investigate (memory limit? lanelet2 build?) before going on. The "
                "finished scenes are cached: the same command resumes; --skip-failed leaves the failed ones out")

    try:
        for _ in range(workers):
            pool.append(_Worker(ctx, fn))
        while pending or retry or any(w.job for w in pool):
            for w in list(pool):  # an idle worker that died is replaced before it gets a job
                if w.job is None and not w.proc.is_alive():
                    replace(w)
            busy = [w for w in pool if w.job]
            if retry:
                if not busy:  # a retry runs alone
                    give(pool[0], retry.popleft())
            else:
                for w in pool:
                    if w.job is None and pending:
                        give(w, pending.popleft())
            busy = [w for w in pool if w.job]
            now = time.monotonic()
            deadlines = [w.deadline for w in busy if w.deadline is not None]
            wait_s = max(0.0, min(deadlines) - now) if deadlines else None
            ready = set(wait([w.conn for w in busy] + [w.proc.sentinel for w in busy], timeout=wait_s))
            now = time.monotonic()
            for w in busy:
                if w.conn in ready or w.proc.sentinel in ready:
                    try:
                        msg = w.conn.recv() if w.conn.poll() else None
                    except (EOFError, OSError):
                        msg = None
                    if msg is None:
                        if w.proc.is_alive():  # data is not complete yet; the pipe is still open
                            w.proc.join(1)
                        if not w.proc.is_alive():
                            crashed(w, describe_exit(w.proc.exitcode))
                        continue
                    tag, jid, payload, rss = msg
                    peak = max(peak, float(rss))
                    w.job = None
                    if tag == "ok":
                        on_done(jid, payload)
                    else:
                        on_fail(jid, payload)
                    del msg, payload  # a scene's record: not kept past its callback
                    if after is not None:
                        after()
                elif w.deadline is not None and now >= w.deadline:
                    w.kill()
                    crashed(w, f"timed out after {timeout:g} s (killed)")
    finally:
        for w in pool:
            if w.job is None:
                w.stop()
            else:
                w.kill()
    return {"crashes": crashes, "worker_max_rss_mb": round(peak, 1)}
