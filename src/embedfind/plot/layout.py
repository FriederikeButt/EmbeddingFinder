"""Qubit and check positions for figures.  No matplotlib here.

BB torus layout: choose monomials
A_i ≠ A_j, B_g ≠ B_h, u = A_i − A_j, v = B_g − B_h; if (s, t) -> s u + t v (0 <= s < S = ord u, 0 <= t < T = lm / S)
is a bijection onto G = Z_l x Z_m, put X check γ at cell (2s, 2t), L(γ − A_j) at (2s+1, 2t), R(γ − B_h) at (2s, 2t+1)
and the Z check at (2s+1, 2t+1).  Then every X check has L(γ − A_j), L(γ − A_i) left/right and R(γ − B_h), R(γ − B_g)
above/below (on the torus; asserted).  Preference: untwisted wrap (T v = 0), then the squarest grid.
Tricycle: three sector panels side by side, each G laid out as an l x (m n) grid.  Quadcycle: six sector
panels in two rows (I II III / IV V VI).  Generic: index order on a sqrt(n) grid.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, Tuple

import numpy as np

__all__ = ["layout", "bb_torus_layout", "bb72_paper_layout", "tricycle_layout", "quadcycle_layout", "grid_layout"]


def bb72_paper_layout(host) -> Dict[str, object]:
    """BB72 with paper names: L(i, j) at (2j+1, 2i), R(i, j) at (2j, 2i+1), Z check (i, j) at (2j, 2i), X check (i, j) at
    (2j+1, 2i+1), so that L00..L55 and R00..R55 read row by row; every check is next to 4 of its 6 qubits (asserted)"""
    qpos, xpos, zpos = {}, {}, {}
    for q in range(host.n):
        side, (i, j) = host.paper_coords(q)
        qpos[q] = (2 * j + 1, 2 * i) if side == "L" else (2 * j, 2 * i + 1)
    for r in range(host.HX.shape[0]):
        i, j = host.paper_check_coords("X", r)
        xpos[r] = (2 * j + 1, 2 * i + 1)
        i, j = host.paper_check_coords("Z", r)
        zpos[r] = (2 * j, 2 * i)
    at = {p: q for q, p in qpos.items()}
    for pts, H in ((xpos, host.HX), (zpos, host.HZ)):
        for r, (c, rr) in pts.items():
            nb = [at[((c + dx) % 12, (rr + dy) % 12)] for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            assert len(set(nb)) == 4 and all(H[r, q] for q in nb)
    return dict(kind="bb_torus", qubits=qpos, xchecks=xpos, zchecks=zpos, size=(12, 12), params=dict(naming="paper"))


def bb_torus_layout(host) -> Dict[str, object]:
    if getattr(host, "naming", None) == "paper":
        return bb72_paper_layout(host)
    l, m = host.l, host.m
    A, B = list(host.A), list(host.B)
    add = lambda p, q: ((p[0] + q[0]) % l, (p[1] + q[1]) % m)
    neg = lambda p: ((-p[0]) % l, (-p[1]) % m)
    mul = lambda k, p: ((k * p[0]) % l, (k * p[1]) % m)

    def order(p):
        k, q = 1, p
        while q != (0, 0):
            q, k = add(q, p), k + 1
        return k
    cands = []
    for (i, j), (g, h) in itertools.product(itertools.permutations(range(len(A)), 2),
                                            itertools.permutations(range(len(B)), 2)):
        u, v = add(A[i], neg(A[j])), add(B[g], neg(B[h]))
        S = order(u)
        if (l * m) % S:
            continue
        T = l * m // S
        cells = {add(mul(s, u), mul(t, v)): (s, t) for s in range(S) for t in range(T)}
        if len(cells) != l * m:
            continue
        twist = mul(T, v) != (0, 0)
        cands.append(((twist, abs(math.log(S / T)), i, j, g, h), (i, j, g, h, u, v, S, T, cells)))
    for _, c in sorted(cands, key=lambda t: t[0]):
        L = _build(host, *c)
        if L is not None:
            return L
    return grid_layout(host)


def _build(host, i, j, g, h, u, v, S, T, cells):
    """the layout for one parameter choice, or None if some X check is not next to 4 of its qubits"""
    l, m = host.l, host.m
    A, B = list(host.A), list(host.B)
    add = lambda p, q: ((p[0] + q[0]) % l, (p[1] + q[1]) % m)
    neg = lambda p: ((-p[0]) % l, (-p[1]) % m)
    mul = lambda k, p: ((k * p[0]) % l, (k * p[1]) % m)
    nG = l * m
    qpos, xpos, zpos = {}, {}, {}
    for gam, (s, t) in cells.items():
        r = gam[0] * m + gam[1]
        xpos[r] = (2 * s, 2 * t)
        lq = add(gam, neg(A[j]))
        rq = add(gam, neg(B[h]))
        qpos[lq[0] * m + lq[1]] = (2 * s + 1, 2 * t)
        qpos[nG + rq[0] * m + rq[1]] = (2 * s, 2 * t + 1)
        zg = add(lq, neg(B[h]))
        zpos[zg[0] * m + zg[1]] = (2 * s + 1, 2 * t + 1)
    W, H = 2 * S, 2 * T
    shift = None
    if mul(T, v) != (0, 0):                       # twisted wrap: crossing the top edge shifts by k u
        shift = next(k for k in range(S) if mul(k, u) == mul(T, v))
    assert len(qpos) == 2 * nG and len(xpos) == nG and len(zpos) == nG

    def torus_adjacent(p, q):
        for dy_wrap, dx_extra in ((0, 0), (H, 2 * (shift or 0)), (-H, -2 * (shift or 0))):
            dx = (q[0] + dx_extra - p[0]) % W
            dy = q[1] + dy_wrap - p[1]
            if (min(dx, W - dx), abs(dy)) in ((1, 0),) or (min(dx, W - dx) == 0 and abs(dy) == 1):
                return True
        return False
    for r in range(nG):                            # each X check is next to 4 of its qubits
        sup = np.flatnonzero(host.HX[r])
        if sum(torus_adjacent(xpos[r], qpos[int(q)]) for q in sup) < 4:
            return None
    return dict(kind="bb_torus", qubits=qpos, xchecks=xpos, zchecks=zpos, size=(W, H),
                params=dict(i=i, j=j, g=g, h=h, u=u, v=v, S=S, T=T, twist=shift))


def tricycle_layout(host) -> Dict[str, object]:
    l, m, n = host.G
    qpos = {}
    gap = 1
    for q in range(host.n):
        s, (i, j, k) = host.coords(q)
        qpos[q] = (s * (m * n + gap) + j * n + k, i)
    return dict(kind="tricycle_sectors", qubits=qpos, xchecks={}, zchecks={}, size=(3 * (m * n) + 2 * gap, l),
                params=dict(G=(l, m, n)))


def quadcycle_layout(host) -> Dict[str, object]:
    """six sector panels (I II III / IV V VI), each G as an l x (m n) grid, one empty cell between panels"""
    l, m, n = host.G
    qpos = {}
    gap = 1
    for q in range(host.n):
        s, (i, j, k) = host.coords(q)
        r, c = divmod(s, 3)
        qpos[q] = (c * (m * n + gap) + j * n + k, r * (l + gap) + i)
    return dict(kind="quadcycle_sectors", qubits=qpos, xchecks={}, zchecks={}, size=(3 * (m * n) + 2 * gap, 2 * l + gap),
                params=dict(G=(l, m, n)))


def grid_layout(host) -> Dict[str, object]:
    w = int(math.ceil(math.sqrt(host.n)))
    qpos = {q: (q % w, q // w) for q in range(host.n)}
    return dict(kind="grid", qubits=qpos, xchecks={}, zchecks={}, size=(w, int(math.ceil(host.n / w))), params={})


def layout(host) -> Dict[str, object]:
    """qubit positions for figures: BB torus, tricycle / quadcycle sector panels, else a grid. Returns a dict with
    ``kind``, ``size`` and ``qubits`` ({qubit: (x, y)})"""
    kind = getattr(host, "kind", "matrices")
    if hasattr(host, "A") and hasattr(host, "l"):
        return bb_torus_layout(host)
    if kind == "quadcycle":
        return quadcycle_layout(host)
    if hasattr(host, "G") and hasattr(host, "c"):
        return tricycle_layout(host)
    return grid_layout(host)
