"""Symmetric placement annealing and the X<->Z dual map.

Symmetric placement (for any instance (g, σ) of ``symmetry.instances``): the placement π must satisfy π(σ(v)) = g(π(v)).  Every σ-cycle C = (v, σv, …) of length L
is sent to a host g-cycle of length exactly L with an offset o: π(σ^k v) = g^(k+o)(q_C).  Distinct σ-cycles use
distinct host g-cycles.  The annealer varies (host cycle, offset) per σ-cycle and maximises the lift score
(``PlacementScore``); T 2 -> 0.1 geometric.  The code region is then g-invariant, so phase A of ``anneal`` can
run with the group <g>.  Non-dual g only (a dual g would swap |0> and |+> labels in phase A, not implemented).

Dual map: for a host X<->Z automorphism g (dual) and an inner X<->Z automorphism τ of Q (Steane: identity; usc13: the
fold), the image of an embedding E is  copies'[c][τ(p)] = g(copies[c][p]), |0>' = g(|+>), |+>' = g(|0>), Bell' =
g(Bell), X-GHZ' = g(Z-GHZ), Z-GHZ' = g(X-GHZ).  It swaps (esc_Z, esc_X) and (f_X, f_Z).  Always re-verified.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..symmetry import cycles_of

__all__ = ["sym_placement", "dual_map", "dual_tools"]


def sym_placement(score, g, sigma, rng, iters: int = 3000, restarts: int = 4, deadline: Optional[float] = None,
                  clock=None) -> List[Tuple[float, Dict[int, int]]]:
    """[(score, place {host qubit: position})] best first; [] if σ's cycle type does not fit g"""
    import time
    clock = clock or time.process_time
    g = [int(x) for x in g]
    sig_cycles = cycles_of(list(sigma))
    host_cycles: Dict[int, List[List[int]]] = {}
    for c in cycles_of(g):
        host_cycles.setdefault(len(c), []).append(c)
    need: Dict[int, int] = {}
    for c in sig_cycles:
        need[len(c)] = need.get(len(c), 0) + 1
    if any(len(host_cycles.get(L, [])) < k for L, k in need.items()):
        return []

    def build(assign):
        pl = {}
        for (cyc, (hk, off)) in zip(sig_cycles, assign):
            hc = host_cycles[len(cyc)][hk]
            L = len(cyc)
            for k, v in enumerate(cyc):
                pl[hc[(k + off) % L]] = v
        return pl

    def rand_assign():
        used: Dict[int, set] = {}
        out = []
        for cyc in sig_cycles:
            L = len(cyc)
            free = [i for i in range(len(host_cycles[L])) if i not in used.setdefault(L, set())]
            hk = int(free[rng.integers(len(free))])
            used[L].add(hk)
            out.append((hk, int(rng.integers(L))))
        return out

    found = []
    for _ in range(restarts):
        a = rand_assign()
        s = score(build(a))
        best = (s, list(a))
        T = 2.0
        for _it in range(iters):
            if deadline is not None and clock() > deadline:
                break
            a2 = list(a)
            j = int(rng.integers(len(sig_cycles)))
            L = len(sig_cycles[j])
            if rng.random() < 0.5 and L > 1:
                a2[j] = (a2[j][0], int(rng.integers(L)))
            else:
                used = {a2[i][0] for i in range(len(a2)) if len(sig_cycles[i]) == L and i != j}
                free = [i for i in range(len(host_cycles[L])) if i not in used]
                k = int(free[rng.integers(len(free))])
                if any(a2[i][0] == k and len(sig_cycles[i]) == L for i in range(len(a2)) if i != j):
                    continue
                a2[j] = (k, int(rng.integers(L)))
            s2 = score(build(a2))
            if s2 >= s or rng.random() < math.exp((s2 - s) / T):
                a, s = a2, s2
                if s > best[0]:
                    best = (s, list(a2))
            T = max(0.1, T * (0.05 ** (1.0 / max(1, iters))))
        found.append((best[0], build(best[1])))
        if deadline is not None and clock() > deadline:
            break
    found.sort(key=lambda t: -t[0])
    return found


def dual_tools(host, inner):
    """(host dual permutation g, inner dual permutation τ) or None if either does not exist.  g: the first dual element
    of ``symmetry.host_group``; τ: identity for self-dual Q with X̄ ≡ Z̄, else the first X<->Z automorphism of Q (for
    k = 1 every such τ maps the X̄ class to the Z̄ class)."""
    from .. import gf2
    from ..codes.inner import inner_automorphisms
    from ..symmetry import host_group
    G = [a for a in host_group(host) if a.dual]
    if not G:
        return None
    Q = inner
    selfdual = Q.dim_QX == Q.dim_QZ and gf2.rank(np.vstack([Q.QX, Q.QZ])) == Q.dim_QX
    d = Q.LX[0] ^ Q.LZ[0]
    if selfdual and (not d.any() or gf2.in_span(d, Q.QX)):
        tau = tuple(range(Q.n))
    else:
        duals = inner_automorphisms(Q.QX, Q.QZ, dual=True, limit=1)
        if not duals:
            return None
        tau = duals[0]
    return [int(x) for x in G[0].perm], tau


def dual_map(emb, g: Sequence[int], tau: Sequence[int]):
    """the X<->Z dual image of ``emb`` (see module docstring); not verified here"""
    from ..embedding import Embedding
    gm = lambda q: int(g[q])
    nq = emb.inner.n
    copies = []
    for cp in emb.copies:
        new = [None] * nq
        for p, q in enumerate(cp):
            new[int(tau[p])] = gm(q)
        copies.append(new)
    meta = dict(emb.meta)
    meta["dual_map"] = "host X<->Z automorphism + inner X<->Z map, roles |0>/|+> and GHZ types swapped"
    e2 = Embedding(emb.host, emb.inner, copies, zero=[gm(q) for q in emb.plus], plus=[gm(q) for q in emb.zero],
                   bell=[(gm(a), gm(b)) for a, b in emb.bell], ghz_x=[tuple(map(gm, t)) for t in emb.ghz_z],
                   ghz_z=[tuple(map(gm, t)) for t in emb.ghz_x], meta=meta, distance=emb.distance,
                   detectors=emb.detectors)
    return e2
