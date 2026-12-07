"""Annealing additions for d_t >= 4:

* targeted move ``tmove(st, rng, F, allow_place)``: a focus qubit f is drawn from F (supports of the current harmful
  errors, ``Evaluator.witnesses``; with frad = 2 also their Tanner neighbours); the move is a flip / merge / split /
  replace / GHZ move or (if placement moves are allowed) a code-qubit move that involves f;
* ``pswap``: two code qubits exchange their inner positions; ``place2``: a code qubit moves onto a Bell qubit (the
  partner becomes |0> or |+>);
* all-ones prune: if the all-ones vector lies in rs H_X and rs H_Z and the inner
  code is self-dual with X̄ = Z̄ = all-ones (mod Q), then escape(Z errors) <= #|+> + #Z-GHZ and escape(X errors)
  <= #|0> + #X-GHZ for every m, so states below the target distance are skipped without evaluation (search only; it
  never changes a result).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .. import gf2
from .state import B, GX, GZ, O, P, S, copy_state

__all__ = ["tanner_neighbours", "tmove", "pswap", "place2", "prune_applies", "prune_ok"]


def tanner_neighbours(host) -> Dict[int, List[int]]:
    """qubits sharing an X or Z check with i (including i)"""
    out = {}
    for i in range(host.n):
        nb = {i}
        for H in (host.HX, host.HZ):
            for r in np.flatnonzero(H[:, i]):
                nb.update(int(q) for q in np.flatnonzero(H[r]))
        out[i] = sorted(nb)
    return out


def _partner(st, i):
    for a, b in st["pairs"]:
        if a == i:
            return b
        if b == i:
            return a
    return None


def _ghz_of(st, i):
    for u, (typ, tri) in enumerate(st["ghz"]):
        if i in tri:
            return u
    return None


def _rk(rng):
    return P if rng.random() < 0.5 else O


def _place_to(s, a, k, rng):
    """code qubit a moves onto outside qubit k (single or Bell member); a takes k's single label or a random one"""
    kind = s["kind"]
    if kind[k] in (P, O):
        newa = kind[k]
    elif kind[k] == B:
        p = _partner(s, k)
        s["pairs"].remove((min(k, p), max(k, p)))
        kind[p] = _rk(rng)
        newa = _rk(rng)
    else:
        return None
    s["place"][k] = s["place"].pop(a)
    kind[a] = newa
    kind[k] = S
    return s


def pswap(st, rng):
    s = copy_state(st)
    Sq = list(s["place"])
    a, b = (int(v) for v in rng.choice(Sq, 2, replace=False))
    s["place"][a], s["place"][b] = s["place"][b], s["place"][a]
    return s


def place2(st, rng):
    bq = [i for i, k in enumerate(st["kind"]) if k == B]
    if not bq:
        return None
    s = copy_state(st)
    Sq = list(s["place"])
    return _place_to(s, int(Sq[rng.integers(len(Sq))]), int(bq[rng.integers(len(bq))]), rng)


def tmove(st, rng, F, allow_place: bool = True, ghz: bool = True):
    """targeted move involving a focus qubit f drawn from F (anneal_cp.tmove); None if not applicable"""
    s = copy_state(st)
    kind = s["kind"]
    f = int(F[rng.integers(len(F))])
    singles = [i for i, k in enumerate(kind) if k in (P, O) and i != f]
    kf = kind[f]
    r = rng.random()
    if kf in (P, O):
        if r < 0.3:
            kind[f] = P if kf == O else O
        elif r < 0.5 and singles:
            k = int(singles[rng.integers(len(singles))])
            kind[f] = kind[k] = B
            s["pairs"].append((min(f, k), max(f, k)))
        elif r < 0.7 and s["pairs"]:
            a, b = s["pairs"][rng.integers(len(s["pairs"]))]
            keep, drop = (a, b) if rng.random() < 0.5 else (b, a)
            s["pairs"].remove((a, b))
            s["pairs"].append((min(keep, f), max(keep, f)))
            kind[drop] = kf
            kind[f] = B
        elif r < 0.85:
            if not allow_place:
                return None
            Sq = list(s["place"])
            return _place_to(s, int(Sq[rng.integers(len(Sq))]), f, rng)
        elif s["ghz"] and ghz:
            u = int(rng.integers(len(s["ghz"])))
            typ, tri = s["ghz"][u]
            tri = list(tri)
            drop = tri.pop(int(rng.integers(3)))
            kind[drop] = kf
            kind[f] = GZ if typ == "Z" else GX
            s["ghz"][u] = (typ, tuple(sorted(tri + [f])))
        else:
            return None
    elif kf == B:
        p = _partner(s, f)
        if r < 0.3:
            s["pairs"].remove((min(f, p), max(f, p)))
            kind[f], kind[p] = _rk(rng), _rk(rng)
        elif r < 0.6 and singles:
            k = int(singles[rng.integers(len(singles))])
            s["pairs"].remove((min(f, p), max(f, p)))
            s["pairs"].append((min(p, k), max(p, k)))
            kind[f] = kind[k]
            kind[k] = B
        elif r < 0.8 and len(s["pairs"]) >= 2:
            others = [q for q in s["pairs"] if f not in q]
            c, d = others[int(rng.integers(len(others)))]
            s["pairs"].remove((min(f, p), max(f, p)))
            s["pairs"].remove((c, d))
            if rng.random() < 0.5:
                c, d = d, c
            s["pairs"].append((min(f, c), max(f, c)))
            s["pairs"].append((min(p, d), max(p, d)))
        elif r < 0.9 and singles and ghz:
            k = int(singles[rng.integers(len(singles))])
            s["pairs"].remove((min(f, p), max(f, p)))
            typ = "Z" if rng.random() < 0.5 else "X"
            for i in (f, p, k):
                kind[i] = GZ if typ == "Z" else GX
            s["ghz"].append((typ, tuple(sorted((f, p, k)))))
        else:
            if not allow_place:
                return None
            Sq = list(s["place"])
            return _place_to(s, int(Sq[rng.integers(len(Sq))]), f, rng)
    elif kf == S:
        if not allow_place:
            return None
        if r < 0.5:
            outs = [i for i, k in enumerate(kind) if k in (P, O, B)]
            k = int(outs[rng.integers(len(outs))])
            return _place_to(s, f, k, rng)
        Sq = [q for q in s["place"] if q != f]
        b = int(Sq[rng.integers(len(Sq))])
        s["place"][f], s["place"][b] = s["place"][b], s["place"][f]
    else:                                   # GHZ member
        u = _ghz_of(s, f)
        typ, tri = s["ghz"][u]
        if r < 0.4:
            s["ghz"].pop(u)
            rest = [i for i in tri if i != f]
            kind[rest[0]] = kind[rest[1]] = B
            s["pairs"].append((min(rest), max(rest)))
            kind[f] = _rk(rng)
        elif r < 0.6:
            typ = "X" if typ == "Z" else "Z"
            for i in tri:
                kind[i] = GZ if typ == "Z" else GX
            s["ghz"][u] = (typ, tri)
        elif singles:
            k = int(singles[rng.integers(len(singles))])
            rest = [i for i in tri if i != f]
            kind[f] = kind[k]
            kind[k] = GZ if typ == "Z" else GX
            s["ghz"][u] = (typ, tuple(sorted(rest + [k])))
        else:
            return None
    return s


def prune_applies(host, inner) -> bool:
    """exact test of the corollary's conditions: all-ones in rs H_X and rs H_Z; inner self-dual (rs Q_X = rs Q_Z) with
    X̄ and Z̄ equal to the all-ones vector modulo Q"""
    one_h = np.ones(host.n, np.uint8)
    if not (gf2.in_span(one_h, host.HX) and gf2.in_span(one_h, host.HZ)):
        return False
    Q = inner
    if not (Q.dim_QX == Q.dim_QZ and gf2.rank(np.vstack([Q.QX, Q.QZ])) == Q.dim_QX):
        return False
    one_q = np.ones(Q.n, np.uint8)
    for L in (Q.LX[0], Q.LZ[0]):
        d = L ^ one_q
        if d.any() and not gf2.in_span(d, Q.QX):
            return False
    return True


def prune_ok(st, need: int) -> bool:
    kind = st["kind"]
    nP = sum(1 for k in kind if k == P)
    nO = sum(1 for k in kind if k == O)
    nZ = sum(1 for t, _ in st["ghz"] if t == "Z")
    nX = sum(1 for t, _ in st["ghz"] if t == "X")
    return nP + nZ >= need and nO + nX >= need


def edge_state(host, place, rng):
    """start labelling (port of the idea of tcc_multi/seed_t.py mode "edge", host-generic): code qubits from
    ``place``; for every X or Z host check (random order) whose support outside the code region is exactly two free
    qubits, those two become a Bell pair; every other outside qubit |0> or |+> at random"""
    n = host.n
    kind = [None] * n
    for q in place:
        kind[q] = S
    pairs = []
    rows = [r for H in (host.HX, host.HZ) for r in H]
    for k in rng.permutation(len(rows)):
        out = [int(q) for q in np.flatnonzero(rows[k]) if kind[q] is None]
        sup_in = any(kind[q] == S for q in np.flatnonzero(rows[k]))
        if sup_in and len(out) == 2 and len([q for q in np.flatnonzero(rows[k]) if kind[q] != S]) == 2:
            a, b = sorted(out)
            kind[a] = kind[b] = B
            pairs.append((a, b))
    for i in range(n):
        if kind[i] is None:
            kind[i] = P if rng.random() < 0.5 else O
    return dict(kind=kind, pairs=pairs, ghz=[], place=dict(place))
