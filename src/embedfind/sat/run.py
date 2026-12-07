"""One SAT attempt: build the model, solve with a CPU limit, decode, verify exactly.  Returns an Attempt (and the
verified embedding when the outcome is "sat" and verify() passes).  d >= 4: lazy cuts (sat/lazy.py) in one child
process under RLIMIT_CPU.  A decoded solution that fails verify() is recorded
as outcome "sat" with stats["verified"] = False (it would indicate a model bug) and is never returned as found."""
from __future__ import annotations

import time
from typing import Optional, Tuple

from ..options import Attempt, Resources
from ..verify import verify
from .model import build_model

__all__ = ["sat_attempt"]


def sat_attempt(host, inner, m: int = 1, *, d: int = 3, detectors: str = "checks+spectators", readouts=None,
                r="complete", placement="free", region=None, resources: Resources = Resources(),
                max_zero_fixed: Optional[int] = None, instance=None, ghz_slots=None, fix_roles=None, fix_pairs=None,
                solver: str = "pysat:cadical195", cpu_limit: Optional[float] = None, seed: int = 0,
                label: str = "sat") -> Tuple[Attempt, object, object]:
    t0 = time.process_time()
    M = build_model(host, inner, m, d=d, detectors=detectors, readouts=readouts, r=r, placement=placement,
                    region=region, resources=resources, max_zero_fixed=max_zero_fixed,
                    sym=[instance] if instance is not None else None, ghz_slots=ghz_slots, fix_roles=fix_roles,
                    fix_pairs=fix_pairs)
    t_build = time.process_time() - t0
    lazy_stats = None
    if d >= 4:
        from .lazy import lazy_solve
        outcome, model, cpu, lazy_stats = lazy_solve(M, d, solver=solver, cpu_limit=cpu_limit)
    else:
        outcome, model, cpu = M.solve(solver=solver, cpu_limit=cpu_limit, seed=seed)
    inst = dict(instance.to_dict()) if instance is not None else {}
    inst.update(placement="free" if isinstance(placement, str) else "fixed", region=region is not None)
    stats = dict(nvars=M.nvars, nclauses=M.nclauses, build_cpu=round(t_build, 3), solve_cpu=round(cpu, 3),
                 solver=solver, seed=seed, r_X=M.params["r_X"], r_Z=M.params["r_Z"], params=M.params)
    if lazy_stats is not None:
        stats["lazy"] = lazy_stats
    emb = rep = None
    if outcome == "sat":
        emb = M.decode(model, meta=dict(method=label, solver=solver, seed=seed, instance=inst))
        if d >= 3:
            emb.distance, emb.detectors = d, detectors
        rep = verify(emb, distance=d if d >= 3 else None, detectors=detectors if d >= 3 else None)
        if d < 3:
            # pipeline control at d = 2: the verifier checks C1 and the identities; escape >= 2 instead of >= inner.d
            esc = rep.escape[detectors]
            ok2 = rep.c1["ok"] and all(v is None or v >= 2 for v in esc)
            stats["verified"] = bool(ok2)
        else:
            stats["verified"] = bool(rep.ok)
        if not stats["verified"]:
            emb = None
    att = Attempt(method=label, instance=inst, outcome=outcome, complete=M.complete, restrictions=list(M.restrictions),
                  cpu_seconds=round(t_build + cpu, 3), stats=stats)
    return att, emb, rep
