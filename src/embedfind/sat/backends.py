"""Solver backends with CPU-time limits and measured CPU time.

  "pysat:<name>"   PySAT solver (default cadical195) in a child process (``_pysat_child``) under RLIMIT_CPU.  An
                   in-process interrupt timer does not work: the C solver holds the GIL (measured).
  "kissat"         external binary ($EMBEDFIND_KISSAT, else PATH, else ~/.embedfind/kissat);
                   RLIMIT_CPU on the child plus a wall-clock backstop;
                   exit codes 10 = SAT, 20 = UNSAT.
Outcomes: "sat", "unsat", "timeout" (never raised).  CPU seconds: child rusage (both backends).
"""
from __future__ import annotations

import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple

__all__ = ["solve_cnf", "kissat_path", "available_solvers"]


def kissat_path() -> Optional[str]:
    p = os.environ.get("EMBEDFIND_KISSAT")
    if p and os.path.exists(p):
        return p
    p = shutil.which("kissat")
    if p:
        return p
    p = os.path.expanduser("~/.embedfind/kissat")
    return p if os.path.exists(p) else None


def available_solvers() -> List[str]:
    out = ["pysat:cadical195", "pysat:glucose4", "pysat:minisat22"]
    if kissat_path():
        out.append("kissat")
    return out


def _children_cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def _set_cpu_limit(lim: int) -> None:
    """RLIMIT_CPU for the child; never above an inherited hard limit (raising it is not allowed)."""
    _, hard = resource.getrlimit(resource.RLIMIT_CPU)
    hi = lim + 5 if hard == resource.RLIM_INFINITY else min(lim + 5, hard)
    resource.setrlimit(resource.RLIMIT_CPU, (min(lim, hi), hi))


def _run_child(cmd, clauses, nv: int, cpu_limit: Optional[float], env) -> Tuple[str, Optional[List[int]], float]:
    """Write DIMACS, run ``cmd + [file]`` under RLIMIT_CPU (hard kernel limit) plus a wall-clock backstop."""
    fd, cnf = tempfile.mkstemp(suffix=".cnf")
    with os.fdopen(fd, "w") as f:
        f.write("p cnf %d %d\n" % (nv, len(clauses)))
        for c in clauses:
            f.write(" ".join(map(str, c)) + " 0\n")
    lim = int(max(1, math.ceil(cpu_limit))) if cpu_limit is not None else None
    c0 = _children_cpu()
    try:
        pre = (lambda: _set_cpu_limit(lim)) if lim else None
        pr = subprocess.run(cmd + [cnf], capture_output=True, text=True, env=env,
                            timeout=(5 * lim + 60) if lim else None, preexec_fn=pre)
        rc = pr.returncode
        model = [int(t) for l in pr.stdout.splitlines() if l.startswith("v") for t in l.split()[1:]]
    except subprocess.TimeoutExpired:
        rc, model = 0, None
    finally:
        os.unlink(cnf)
    cpu = _children_cpu() - c0
    if rc == 10:
        return "sat", [l for l in model if l != 0], cpu
    if rc == 20:
        return "unsat", None, cpu
    return "timeout", None, cpu


def solve_cnf(clauses, nv: int, solver: str = "pysat:cadical195", cpu_limit: Optional[float] = None,
              seed: int = 0) -> Tuple[str, Optional[List[int]], float]:
    """Returns (outcome, model or None, cpu_seconds)."""
    if solver.startswith("pysat"):
        name = solver.split(":", 1)[1] if ":" in solver else "cadical195"
        pkg_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = dict(os.environ)
        env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [sys.executable, "-m", "embedfind.sat._pysat_child", name]
        return _run_child(cmd, clauses, nv, cpu_limit, env)
    if solver == "kissat":
        exe = kissat_path()
        if exe is None:
            raise RuntimeError("kissat binary not found (set EMBEDFIND_KISSAT)")
        return _run_child([exe, "-q", "--seed=%d" % seed], clauses, nv, cpu_limit, None)
    raise ValueError("unknown solver %r" % solver)
