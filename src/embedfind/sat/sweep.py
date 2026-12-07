"""SAT sweep over symmetric-ansatz instances.

Instances are tried in the deterministic order of :func:`embedfind.symmetry.instances`, each with its own CPU limit
(enforced in a child process), until the first solution that passes ``verify()`` or until the total budget is spent.
An UNSAT or timeout of an instance only says "not in this ansatz"; it is recorded as an Attempt and nothing more.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ..options import Attempt
from .run import sat_attempt

__all__ = ["sat_sweep"]


def sat_sweep(host, inner, m: int = 1, insts: Optional[Sequence] = None, *, per_instance_cpu: float = 300,
              total_cpu: float = 600, max_instances: Optional[int] = None, **kw) -> Tuple[object, object,
                                                                                           List[Attempt]]:
    """Returns (embedding or None, report or None, attempts).  ``kw`` goes to :func:`sat_attempt` (detectors, r,
    resources, max_zero_fixed, solver, ...).  ``insts`` defaults to ``symmetry.instances(host, inner, m)``."""
    if insts is None:
        from ..symmetry import instances
        insts = instances(host, inner, m)
    attempts: List[Attempt] = []
    used = 0.0
    for k, ins in enumerate(insts):
        if max_instances is not None and k >= max_instances:
            break
        left = total_cpu - used
        if left <= 1:
            break
        att, emb, rep = sat_attempt(host, inner, m, instance=ins, cpu_limit=min(per_instance_cpu, left),
                                    label="sat-sweep", **kw)
        attempts.append(att)
        used += att.cpu_seconds
        if emb is not None:
            return emb, rep, attempts
    return None, None, attempts
