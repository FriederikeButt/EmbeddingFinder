"""Placement scores and placement annealing (lift score, joint score, free placement, growing by one copy; on int
bit vectors).

V_t = {g in rowspace H_t : g|S in Q_t^m} (no outside constraints: an upper bound for the detectors D_t).
rank(V_t|S_c) = dim span{column functional of qubit q mod U : q in S_c}, U = span of the Q^perp functionals (exact).
joint score (mc_task default) = 2 sum_{t, c} rank(V_t|S_c) + 3 sum_t rank(V_t|S).  Guidance only.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from .. import gf2
from ..gf2 import IntBasis, toint

__all__ = ["PlacementScore", "anneal_placement"]


class PlacementScore:
    def __init__(self, host, inner, m: int):
        QXm, QZm, _, _ = inner.multi(m)
        self.m, self.nq, self.n = m, inner.n, host.n
        self.sides = []
        for H, Q in ((host.HX, QXm), (host.HZ, QZm)):
            self.sides.append(([toint(H[:, i]) for i in range(host.n)], gf2.nullspace(Q)))
        self.full = 2 * (inner.dim_QX + inner.dim_QZ) * m + 3 * (inner.dim_QX + inner.dim_QZ) * m

    def ranks(self, place: Dict[int, int]):
        out = []
        for ccol, Qp in self.sides:
            U = IntBasis()
            for w in Qp:
                v = 0
                for qb, pos in place.items():
                    if w[pos]:
                        v ^= ccol[qb]
                U.add(v)
            red = {qb: U.reduce(ccol[qb]) for qb in place}
            per = []
            for c in range(self.m):
                per.append(len(IntBasis(red[qb] for qb, pos in place.items() if pos // self.nq == c).piv))
            joint = len(IntBasis(red.values()).piv)
            out.append((per, joint))
        return out

    def __call__(self, place: Dict[int, int]) -> float:
        return float(sum(2 * sum(per) + 3 * joint for per, joint in self.ranks(place)))


def anneal_placement(score: PlacementScore, rng, iters: int = 4000, restarts: int = 6, fixed: Optional[dict] = None,
                     forbidden=(), deadline: Optional[float] = None, clock=None) -> List[tuple]:
    """Free placement annealing of the positions not in ``fixed`` ({qubit: position}, kept) on qubits not in
    ``forbidden``.  Returns [(score, place)] sorted best first.  T: 2 -> 0.1 geometric."""
    import time
    clock = clock or time.process_time
    fixed = dict(fixed or {})
    n, N = score.n, score.m * score.nq
    free_pos = [p for p in range(N) if p not in set(fixed.values())]
    avail = [q for q in range(n) if q not in fixed and q not in set(forbidden)]
    found = []
    for _ in range(restarts):
        qs = [int(t) for t in rng.choice(avail, len(free_pos), replace=False)]
        pl = dict(fixed)
        pl.update({q: p for q, p in zip(qs, free_pos)})
        s = score(pl)
        best = (s, dict(pl))
        T = 2.0
        for _it in range(iters):
            if deadline is not None and clock() > deadline:
                break
            pl2 = dict(pl)
            inv = {v: k for k, v in pl2.items()}
            if rng.random() < 0.3 and len(free_pos) >= 2:
                a, b = rng.choice(free_pos, 2, replace=False)
                qa, qb = inv[int(a)], inv[int(b)]
                pl2[qa], pl2[qb] = int(b), int(a)
            else:
                a = int(free_pos[rng.integers(len(free_pos))])
                x = int(avail[rng.integers(len(avail))])
                if x in pl2:
                    continue
                del pl2[inv[a]]
                pl2[x] = a
            s2 = score(pl2)
            if s2 >= s or rng.random() < math.exp((s2 - s) / T):
                pl, s = pl2, s2
                if s > best[0]:
                    best = (s, dict(pl2))
            T = max(0.1, T * (0.05 ** (1.0 / iters)))
        found.append(best)
    found.sort(key=lambda t: -t[0])
    return found
