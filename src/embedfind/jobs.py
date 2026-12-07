"""Jobs for the GUI and the command line.  No streamlit import; unit-tested.

A job is a folder with ``job.json``.  ``launch(dir)`` starts ``python -u -m embedfind run-job DIR`` in its own process
group (session) under RLIMIT_CPU, single-threaded BLAS, stdout/stderr to ``log.txt``.  The job process writes
``progress.jsonl`` (one line per attempt, a heartbeat about every 2 s with the CPU used), ``result.json`` and, for a found
or verified embedding, ``figure.png`` / ``figure.pdf``, ``embedding.json``, ``logicals.txt``, ``escape_X.stim``,
``escape_Z.stim``.  Every isolated child (``run_isolated``) records its pid in ``child_pids`` so that ``stop`` reaches it
(the search runs in its own session).  ``stop(dir)``: SIGTERM to all groups, SIGKILL after 3 s.

job.json keys: kind ("search" | "verify" | "selftest_busy"), host ({"name"} or {"spec"}), inner ({"name"} or
{"spec"}), copies, distance, detectors, method, symmetry, resources {roles, bell_candidates, max_bell, max_ghz},
spectators {max_zero_fixed, prefer_plus}, budget (CPU s), per_instance (CPU s), seed, plot (bool); verify jobs:
embedding (schema-/1 or /2 dict) and optional distance; cpu_limit (optional override of the job process limit).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from typing import List, Optional

__all__ = ["jobs_root", "new_job", "launch", "poll", "stop", "list_jobs", "job_cpu_limit"]


def jobs_root() -> str:
    return os.environ.get("EMBEDFIND_JOBS") or os.path.expanduser("~/.embedfind/jobs")


def new_job(spec: dict, root: Optional[str] = None, name: Optional[str] = None) -> str:
    """create a job folder with job.json; returns the folder"""
    root = root or jobs_root()
    os.makedirs(root, exist_ok=True)
    name = name or time.strftime("%Y%m%d-%H%M%S") + "-%s" % spec.get("kind", "search")
    d = os.path.join(root, name)
    k = 1
    while os.path.exists(d):
        k += 1
        d = os.path.join(root, "%s-%d" % (name, k))
    os.makedirs(d)
    with open(os.path.join(d, "job.json"), "w") as f:
        json.dump(spec, f, indent=1)
    return d


def job_cpu_limit(spec: dict) -> int:
    if spec.get("cpu_limit"):
        return int(spec["cpu_limit"])
    if spec.get("kind") == "verify":
        return 60
    b = float(spec.get("budget", 120))
    return int(b + max(30.0, 0.1 * b) + 60)          # the search child has its own limit; + plotting / verification


def _limit_fn(lim: int):
    import resource

    def pre():
        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        hi = lim + 5 if hard == resource.RLIM_INFINITY else min(lim + 5, hard)
        resource.setrlimit(resource.RLIMIT_CPU, (min(lim, hi), hi))
    return pre


def launch(job_dir: str) -> int:
    """start the job process; returns its pid (= its process group id)"""
    spec = json.load(open(os.path.join(job_dir, "job.json")))
    lim = job_cpu_limit(spec)
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = "1"
    env["EMBEDFIND_CHILD_PIDFILE"] = os.path.join(job_dir, "child_pids")
    env["MPLBACKEND"] = "Agg"
    log = open(os.path.join(job_dir, "log.txt"), "a")
    proc = subprocess.Popen([sys.executable, "-u", "-m", "embedfind", "run-job", job_dir], env=env, stdout=log,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, preexec_fn=_limit_fn(lim),
                            start_new_session=True)
    log.close()
    with open(os.path.join(job_dir, "state.json"), "w") as f:
        json.dump(dict(pid=proc.pid, started=time.time(), cpu_limit=lim), f)
    _CHILDREN[job_dir] = proc
    return proc.pid


_CHILDREN = {}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _pids(job_dir) -> List[int]:
    out = []
    st = os.path.join(job_dir, "state.json")
    if os.path.exists(st):
        out.append(int(json.load(open(st))["pid"]))
    cp = os.path.join(job_dir, "child_pids")
    if os.path.exists(cp):
        out += [int(x) for x in open(cp).read().split() if x.strip()]
    return out


def poll(job_dir: str) -> dict:
    """state: "new" | "running" | "done" | "failed" | "stopped"; progress lines, result (if any), log tail"""
    out = dict(dir=job_dir, state="new", progress=[], result=None, log_tail=[])
    pj = os.path.join(job_dir, "progress.jsonl")
    if os.path.exists(pj):
        for line in open(pj):
            try:
                out["progress"].append(json.loads(line))
            except ValueError:
                pass
    lf = os.path.join(job_dir, "log.txt")
    if os.path.exists(lf):
        out["log_tail"] = open(lf, errors="replace").read().splitlines()[-30:]
    rf = os.path.join(job_dir, "result.json")
    st = os.path.join(job_dir, "state.json")
    proc = _CHILDREN.get(job_dir)
    if proc is not None:
        proc.poll()                    # reap a finished child of this process
    if os.path.exists(rf):
        out["result"] = json.load(open(rf))
        out["state"] = "done"
    elif os.path.exists(os.path.join(job_dir, "stopped")):
        out["state"] = "stopped"
    elif os.path.exists(st):
        pid = int(json.load(open(st))["pid"])
        running = (proc.returncode is None) if proc is not None else _alive(pid)
        out["state"] = "running" if running else "failed"
        if not running and proc is not None:
            out["returncode"] = proc.returncode
    hb = [p for p in out["progress"] if p.get("event") == "heartbeat"]
    out["cpu"] = hb[-1]["cpu"] if hb else 0.0
    return out


def stop(job_dir: str, grace: float = 3.0) -> dict:
    """SIGTERM to the job's process group and every recorded child group; SIGKILL after ``grace`` s"""
    open(os.path.join(job_dir, "stopped"), "w").close()
    pids = _pids(job_dir)
    t0 = time.time()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in pids:
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        if sig == signal.SIGTERM:
            while time.time() - t0 < grace and any(_alive(p) for p in pids):
                proc = _CHILDREN.get(job_dir)
                if proc is not None:
                    proc.poll()
                time.sleep(0.1)
    proc = _CHILDREN.get(job_dir)
    if proc is not None:
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    return dict(stopped=True, seconds=round(time.time() - t0, 2), alive=[p for p in pids if _alive(p)])


def list_jobs(root: Optional[str] = None) -> List[dict]:
    root = root or jobs_root()
    if not os.path.isdir(root):
        return []
    out = []
    for name in sorted(os.listdir(root), reverse=True):
        d = os.path.join(root, name)
        if os.path.exists(os.path.join(d, "job.json")):
            p = poll(d)
            spec = json.load(open(os.path.join(d, "job.json")))
            out.append(dict(name=name, dir=d, state=p["state"], kind=spec.get("kind"),
                            status=(p["result"] or {}).get("status"), cpu=p["cpu"]))
    return out
