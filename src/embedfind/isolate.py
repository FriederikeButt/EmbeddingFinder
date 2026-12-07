"""Run a whole attempt in one child process under a hard CPU limit.

Why: a limit on the solver call alone does not cover model building, verify() and everything else, and buffered output
hides where a run hangs.

``run_isolated(func, *args, cpu_seconds=..., progress=..., **kwargs)``
  * starts ``python -u -m embedfind._isolate_child`` in its own process group (session), with RLIMIT_CPU =
    ``cpu_seconds`` (soft; hard = soft + 5 s; never above an inherited hard limit, e.g. from ``ulimit -t``) set before
    the interpreter starts, so imports, model building, solving, decoding and verification all count;
  * OMP / OpenBLAS / MKL threads = 1;
  * the child calls ``func(*args, **kwargs)`` (``func`` must be importable: a module-level function); if
    ``progress_kw`` is given, the child passes a callback under that keyword that writes one JSON line per call to its
    unbuffered stdout; the parent forwards each line to ``progress`` as a dict;
  * CPU watchdog: every ``poll`` s the parent sums the CPU time of all live processes in the child's process
    group (``ps -A -o pgid=,time=``) and kills the group above ``cpu_seconds + grace`` (default 5 s).  Reason: macOS does not enforce
    RLIMIT_CPU for every load (measured: a tight loop of ``time.process_time()`` calls, mostly system
    time, ran 66 CPU s under a 2 s limit; ordinary Python and numpy loops were killed at 2.0 s).  The watchdog also
    covers live grandchildren (SAT solvers);
  * wall-clock backstop: the process group is killed after ``wall_factor * cpu_seconds + 60`` s;
  * the result (or the exception text) comes back by pickle through a temporary file.
CPU seconds = rusage of the waited-for children (the child and its own waited-for children, e.g. SAT solvers).

Returns ``IsolatedResult(status, value, cpu_seconds, returncode, log, error)`` with status
"ok" | "error" (exception in the child) | "cpu_limit" (killed by RLIMIT_CPU or the CPU watchdog) | "wall_limit" |
"killed" (other signal).
"""
from __future__ import annotations

import json
import os
import pickle
import resource
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

__all__ = ["run_isolated", "IsolatedResult", "PROGRESS_PREFIX", "group_cpu"]

PROGRESS_PREFIX = "@@EFP "


@dataclass
class IsolatedResult:
    status: str
    value: Any
    cpu_seconds: float
    returncode: Optional[int]
    log: List[str] = field(default_factory=list)
    error: Optional[str] = None


def _children_cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def _parse_cputime(s: str) -> float:
    """ps 'time' field: [[dd-]hh:]mm:ss[.ss] -> seconds"""
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = [float(x) for x in s.split(":")]
    sec = 0.0
    for x in parts:
        sec = sec * 60 + x
    return days * 86400 + sec


def group_cpu(pgid: int) -> Optional[float]:
    """CPU seconds (user + system) of the live processes in process group ``pgid``, by ``ps``; None if ps fails"""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pgid=,time="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    tot = 0.0
    for line in out.splitlines():
        t = line.split()
        if len(t) == 2 and t[0] == str(pgid):
            try:
                tot += _parse_cputime(t[1])
            except ValueError:
                pass
    return tot


def _limit_fn(lim: int):
    def pre():
        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        hi = lim + 5 if hard == resource.RLIM_INFINITY else min(lim + 5, hard)
        resource.setrlimit(resource.RLIMIT_CPU, (min(lim, hi), hi))
    return pre


def run_isolated(func: Callable, *args, cpu_seconds: float, progress: Optional[Callable] = None,
                 progress_kw: Optional[str] = None, wall_factor: float = 2.0, echo: bool = False,
                 poll: float = 2.0, grace: float = 5.0, **kwargs) -> IsolatedResult:
    mod, qual = func.__module__, func.__qualname__
    if "<" in qual:
        raise ValueError("run_isolated needs a module-level function, got %s.%s" % (mod, qual))
    lim = max(1, int(-(-float(cpu_seconds) // 1)))
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = "1"
    fd_in, f_in = tempfile.mkstemp(suffix=".job.pkl")
    fd_out, f_out = tempfile.mkstemp(suffix=".res.pkl")
    os.close(fd_out)
    with os.fdopen(fd_in, "wb") as f:
        pickle.dump(dict(module=mod, qualname=qual, args=args, kwargs=kwargs, progress_kw=progress_kw), f)
    c0 = _children_cpu()
    log: List[str] = []
    proc = subprocess.Popen([sys.executable, "-u", "-m", "embedfind._isolate_child", f_in, f_out], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            preexec_fn=_limit_fn(lim), start_new_session=True)
    pidfile = os.environ.get("EMBEDFIND_CHILD_PIDFILE")
    if pidfile:                       # a job records every isolated child so that jobs.stop can kill it
        try:
            with open(pidfile, "a") as f:
                f.write("%d\n" % proc.pid)
        except OSError:
            pass
    walled, cpu_killed = [False], [False]
    stop = threading.Event()

    def kill_group():
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass

    def wall_kill():
        walled[0] = True
        kill_group()

    def watchdog():
        while not stop.wait(poll):
            c = group_cpu(proc.pid)
            if c is not None and c > lim + grace:
                cpu_killed[0] = True
                kill_group()
                return
    timer = threading.Timer(wall_factor * lim + 60, wall_kill)
    timer.daemon = True
    timer.start()
    wd = threading.Thread(target=watchdog, daemon=True)
    wd.start()
    try:
        for line in proc.stdout:
            line = line.rstrip("\n")
            if line.startswith(PROGRESS_PREFIX):
                if progress is not None:
                    try:
                        progress(json.loads(line[len(PROGRESS_PREFIX):]))
                    except ValueError:
                        log.append(line)
            else:
                log.append(line)
                if echo:
                    print(line, flush=True)
        rc = proc.wait()
    except BaseException:
        kill_group()
        proc.wait()
        raise
    finally:
        timer.cancel()
        stop.set()
        try:
            os.unlink(f_in)
        except OSError:
            pass
    cpu = _children_cpu() - c0
    value, error, status = None, None, None
    try:
        if os.path.getsize(f_out) > 0:
            with open(f_out, "rb") as f:
                kind, payload = pickle.load(f)
            if kind == "ok":
                value, status = payload, "ok"
            else:
                error, status = payload, "error"
    finally:
        os.unlink(f_out)
    if status is None:
        if cpu_killed[0] or (rc in (-signal.SIGXCPU, -signal.SIGKILL) and cpu >= 0.9 * lim):
            status = "cpu_limit"
        elif walled[0]:
            status = "wall_limit"
        else:
            status = "killed"
        error = "child ended without a result (returncode %s)" % rc
    return IsolatedResult(status=status, value=value, cpu_seconds=round(cpu, 3), returncode=rc, log=log, error=error)


# ------------------------------------------------------------------------------------------------ self-test helpers
def _selftest_echo(x, progress=None):
    """returns x; sends two progress lines (used by tests)"""
    if progress is not None:
        progress({"step": 1})
        progress({"step": 2})
    print("plain output line", flush=True)
    return x


def _selftest_busy():
    """pure-Python busy loop (used by tests: killed by RLIMIT_CPU)"""
    x = 0
    while True:
        x += 1


def _selftest_busy_syscalls():
    """tight loop of process_time() calls, mostly system time (used by tests: macOS does not enforce RLIMIT_CPU here,
    the CPU watchdog must kill it)"""
    import time
    while True:
        time.process_time()


def _selftest_raise():
    raise ValueError("boom")
